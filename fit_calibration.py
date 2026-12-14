"""Fit kinematic calibration parameters to recorded crosshair points (XY only, scipy least squares).

Fitted: yaw, shoulder, elbow zero offsets (deg), paper offsets near_edge_x, left_edge_y, paper_z
        (+ L2, L3 with FIT_LINKS; + wrist zero with FIT_WRIST). a4 and d5 stay fixed.
        The IK/FK equations are unchanged.
  FIT_LINKS = False (default): L2, L3 stay at the config (CAD) values. With every point at one
  height, paper_z, L2, L3 and the shoulder zero are nearly interchangeable (|corr| ~0.99, paper_z
  +-3 mm); fixing the links separates them. A link-length error then shows up as a residual that
  grows with reach: see the residual-vs-reach printout and plot.
Residual: paper-frame XY of FK(measured angles, trial parameters) minus the target crosshair.
  XY alone cannot separate L2, L3 and the shoulder/elbow zeros well: every point lies on the paper,
  so in the arm's vertical plane XY only measures horizontal reach. FIT_Z (on by default) adds the
  FK tip height minus ONE FITTED CONSTANT paper_z (the pen touched the paper at every point), which
  pins them. The Z residual never uses the config paper Z or a saved surface: the paper height is a
  parameter here, and is written to config paper.Z. No tilt is fitted (touch_off.py does that).
Held-out points are not fitted; they only report accuracy.

Zero offsets: deg = ref_deg + sign * (ticks - ref_tick) * 360/4096, so a fitted offset delta
(true angle = reported angle + delta) is written as ref_deg += delta. A round-trip test with
synthetic data checks this before every fit, using the driver's own ticks_to_deg.
"""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from robot.driver import Arm
from robot.kinematics import fk, ik, base_to_paper, paper_to_base, load_config, ROOT, PAPER_LONG, PAPER_SHORT
from robot import config_edit

# ---------------- settings ----------------
POINTS_FILE = "data/calib_points_20261123_000821.csv"                # None = newest data/calib_points_*.csv
HOLDOUT_POINTS = [(100, 60), (180, 60), (140, 100), (100, 140), (180, 140)]
FIT_WRIST = False                 # also fit the wrist zero offset
FIT_LINKS = False                 # False: L2, L3 fixed at config (CAD); True: fit them too (poorly separated)
FIT_Z = True                      # also fit the tip height against a fitted constant paper_z; see top
Z_WEIGHT = 1.0                    # weight of the height residual relative to XY (per mm)
WRITE = True                     # True: back up config.yaml, then write the fitted values
MAX_CHANGE = {"zero": 5.0, "link": 3.0, "edge": 10.0, "paper_z": 6.0}   # WRITE refuses larger (deg/mm)
PLOT = True
ARROW_SCALE = 5                   # error arrows drawn this many times longer than the error
CORR_FLAG = 0.95                  # flag parameter pairs with |correlation| above this
# ------------------------------------------

ORDER = ["yaw", "shoulder", "elbow", "wrist"]
SHEET = (PAPER_LONG, PAPER_SHORT)          # config paper long_mm / short_mm (plot outline only)
# NOTE: no paper rotation parameter. Rotating the sheet about any point equals a yaw-zero change plus
# a translation of the sheet, so a rotation and the yaw zero are not separately identifiable; the
# yaw zero offset (with the two edge offsets) absorbs any sheet rotation.


class _Joints:
    """Shim so the driver's real Arm.ticks_to_deg can run without hardware."""
    def __init__(self, cfg):
        self.joints = cfg["joints"]


def to_deg(cfg, joint, ticks):
    return Arm.ticks_to_deg(_Joints(cfg), joint, ticks)


def load_points(path, cfg):
    """-> targets (N, 2), joint ticks per joint (N, 4) or None, recorded angles (N, 4)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path}: no points")
    tgt = np.array([[float(r["X_target_mm"]), float(r["Y_target_mm"])] for r in rows])
    ang = np.array([[float(r[f"{n}_deg"]) for n in ORDER] for r in rows])
    ticks = None
    if all(f"id{i}_ticks" in rows[0] for j in cfg["joints"].values() for i in j["ids"]):
        ticks = np.array([[np.mean([float(r[f"id{i}_ticks"]) for i in cfg["joints"][n]["ids"]])
                           for n in ORDER] for r in rows])      # shoulder: mean of ID2, ID3
    return tgt, ticks, ang


class Model:
    """Parameter vector <-> named values; residuals for a set of points."""
    def __init__(self, cfg, fit_wrist, fit_z=False, fit_links=False):
        self.cfg = cfg
        self.fit_z = fit_z
        self.fit_links = fit_links
        self.zero_joints = ["yaw", "shoulder", "elbow"] + (["wrist"] if fit_wrist else [])
        L, P = cfg["links"], cfg["paper"]
        self.L_cfg = (float(L["L2"]), float(L["L3"]))
        self.z_cfg = float(P["Z"])
        self.names = ([f"{n} zero (deg)" for n in self.zero_joints]
                      + (["L2 (mm)", "L3 (mm)"] if fit_links else [])
                      + ["near_edge_x (mm)", "left_edge_y (mm)"]
                      + (["paper_z (mm)"] if fit_z else []))
        self.kinds = (["zero"] * len(self.zero_joints) + (["link", "link"] if fit_links else [])
                      + ["edge", "edge"] + (["paper_z"] if fit_z else []))
        self.x0 = np.array([0.0] * len(self.zero_joints) + (list(self.L_cfg) if fit_links else [])
                           + [float(P["near_edge_x"]), float(P["left_edge_y"])]
                           + ([self.z_cfg] if fit_z else []))
        self.a4, self.d5 = float(L["a4"]), float(L["d5"])

    def unpack(self, p):
        k = len(self.zero_joints)
        delta = {n: 0.0 for n in ORDER}
        delta.update(dict(zip(self.zero_joints, p[:k])))
        if self.fit_links:
            L2, L3 = p[k:k + 2]
            k += 2
        else:
            L2, L3 = self.L_cfg
        nx, ly = p[k:k + 2]
        pz = p[k + 2] if self.fit_z else self.z_cfg
        return delta, L2, L3, nx, ly, pz

    def pack(self, delta, L2, L3, nx, ly, pz):
        return np.array([delta[n] for n in self.zero_joints] + ([L2, L3] if self.fit_links else [])
                        + [nx, ly] + ([pz] if self.fit_z else []))

    def angles(self, p, ticks, ang):
        """Joint angles under trial zero offsets: from raw ticks with the current config (+ delta),
        or, for files without ticks, recorded angles + delta."""
        delta = self.unpack(p)[0]
        if ticks is not None:
            base = np.array([[to_deg(self.cfg, n, t) for n, t in zip(ORDER, row)] for row in ticks])
        else:
            base = ang
        return base + np.array([delta[n] for n in ORDER])

    def tips(self, p, ticks, ang, with_h=False):
        """-> (N, 2) paper XY, or (N, 3) with the tip height above paper_z (fitted constant)."""
        _, L2, L3, nx, ly, pz = self.unpack(p)
        out = []
        for th in self.angles(p, ticks, ang):
            x0, y0, z0 = fk(*th, L2=L2, L3=L3, A4=self.a4, D5=self.d5)[0]
            X, Y, _ = base_to_paper(x0, y0, z0, near_edge_x=nx, left_edge_y=ly)
            out.append((X, Y, z0 - pz) if with_h else (X, Y))
        return np.array(out)

    def residuals(self, p, tgt, ticks, ang):
        if not self.fit_z:
            return (self.tips(p, ticks, ang) - tgt).ravel()
        t = self.tips(p, ticks, ang, with_h=True)
        return np.column_stack([t[:, :2] - tgt, Z_WEIGHT * t[:, 2]]).ravel()


def fit(model, tgt, ticks, ang):
    res = least_squares(model.residuals, model.x0, args=(tgt, ticks, ang), method="lm", x_scale="jac")
    J = res.jac
    m, n = J.shape
    dof = max(1, m - n)
    s2 = 2 * res.cost / dof
    JtJ = J.T @ J
    cond = np.linalg.cond(JtJ)
    cov = np.linalg.pinv(JtJ) * s2
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    d = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
    corr = cov / np.outer(d, d)
    return res, se, corr, cond


def round_trip_test(cfg, fit_wrist, fit_z, fit_links):
    """Synthetic points from known 'true' parameters -> fit -> write-convention check.
    (With FIT_LINKS = False the true links equal the config, so recovery must still be exact.)"""
    rng = np.random.default_rng(1)
    model = Model(cfg, fit_wrist, fit_z, fit_links)
    true_delta = {"yaw": 0.8, "shoulder": -1.3, "elbow": 0.9, "wrist": 0.6 if fit_wrist else 0.0}
    P = cfg["paper"]
    L2t, L3t = (model.L_cfg[0] + 0.6, model.L_cfg[1] - 0.4) if fit_links else model.L_cfg
    true = model.pack(true_delta, L2t, L3t, float(P["near_edge_x"]) + 1.5, float(P["left_edge_y"]) - 1.0,
                      model.z_cfg - 2.5)
    tgt_nom = np.array([(X, Y) for X in (20, 100, 180, 260) for Y in (20, 100, 180)], float)
    ticks, tgt = [], []
    J = cfg["joints"]
    for X, Y in tgt_nom:
        delta, L2, L3, nx, ly, pz = model.unpack(true)
        th = np.array(ik(*paper_to_base(X, Y, pz)))
        if fit_z:                                   # true pose: tip exactly on the surface in the true model
            def on_surface(q):
                t = th.copy(); t[:3] += q
                x0, y0, z0 = fk(*t, L2=L2, L3=L3, A4=model.a4, D5=model.d5)[0]
                Xp, Yp, _ = base_to_paper(x0, y0, z0, near_edge_x=nx, left_edge_y=ly)
                return [Xp - X, Yp - Y, z0 - pz]
            th[:3] += least_squares(on_surface, [0.0, 0.0, 0.0]).x
        else:
            th += rng.normal(0, 1.0, 4)             # some true pose near there
        x0, y0, z0 = fk(*th, L2=L2, L3=L3, A4=model.a4, D5=model.d5)[0]
        tgt.append(base_to_paper(x0, y0, z0, near_edge_x=nx, left_edge_y=ly)[:2])
        # ticks the servos would report: true angle = (ref_deg + delta) + sign * (ticks - ref_tick) * k
        ticks.append([J[n]["ref_tick"] + J[n]["sign"] * (a - J[n]["ref_deg"] - delta[n]) * 4096 / 360.0
                      for n, a in zip(ORDER, th)])
    tgt, ticks = np.array(tgt), np.array(ticks)
    res, *_ = fit(model, tgt, ticks, None)
    ok_par = np.allclose(res.x, true, atol=1e-4)
    # write convention: ref_deg += delta, then the driver's conversion + fitted links must hit the targets
    delta, L2, L3, nx, ly, pz = model.unpack(res.x)
    cfg2 = {"joints": {n: dict(J[n], ref_deg=J[n]["ref_deg"] + delta[n]) for n in J}}
    err = []
    for row, t in zip(ticks, tgt):
        th = [to_deg(cfg2, n, tk) for n, tk in zip(ORDER, row)]
        x0, y0, z0 = fk(*th, L2=L2, L3=L3, A4=model.a4, D5=model.d5)[0]
        err.append(np.hypot(*(np.array(base_to_paper(x0, y0, z0, near_edge_x=nx, left_edge_y=ly)[:2]) - t)))
    ok_rt = max(err) < 1e-6
    print(f"Round-trip test (synthetic, ref_deg += delta): parameters recovered {'OK' if ok_par else 'NO'}, "
          f"max tip error after rewrite {max(err):.1e} mm -> {'PASSED' if ok_par and ok_rt else 'FAILED'}")
    if not (ok_par and ok_rt):
        for nm, a, b in zip(model.names, true, res.x):
            print(f"   {nm:18} true {a:10.4f} fitted {b:10.4f}")
        raise SystemExit("round-trip test failed; not fitting")


def reach_terms(model, p, tgt, ticks, ang):
    """-> reach (mm, base axis to the target, horizontal), radial XY error (+ = tip too far out), Z error."""
    _, _, _, nx, ly, _ = model.unpack(p)
    t = model.tips(p, ticks, ang, with_h=True)
    out = []
    for (X, Y), (Xm, Ym, h) in zip(tgt, t):
        bx, by = nx + Y, ly - X                          # target in the base frame (paper -> base)
        r = np.hypot(bx, by)
        u = np.array([bx, by]) / r                       # radial unit vector, base frame
        e = np.array([nx + Ym - bx, ly - Xm - by])       # tip - target, base frame
        out.append((r, float(e @ u), h))
    return np.array(out)


def reach_report(model, p, tgt, ticks, ang, hold, bins=5):
    """Radial and Z residual binned by reach, plus the linear trend: a wrong L2/L3 shows up as a
    residual that grows with reach, a wrong zero mostly as an offset."""
    R = reach_terms(model, p, tgt, ticks, ang)
    r, rad, z = R[:, 0], R[:, 1], R[:, 2]
    edges = np.linspace(r.min(), r.max() + 1e-9, bins + 1)
    print("\n  residual vs reach (after fit; radial + = tip too far from the base):")
    print(f"  {'reach (mm)':>16} {'n':>3} {'radial mean':>12} {'Z mean':>8}")
    for a, b in zip(edges, edges[1:]):
        m = (r >= a) & (r < b)
        if m.any():
            print(f"  {a:7.0f}..{b:<7.0f} {m.sum():3d} {rad[m].mean():+12.3f} {z[m].mean():+8.3f}")
    sr = np.polyfit(r, rad, 1)[0] * 100
    sz = np.polyfit(r, z, 1)[0] * 100
    print(f"  trend across reach: radial {sr:+.3f} mm per 100 mm, Z {sz:+.3f} mm per 100 mm"
          + ("   <- a clear trend suggests L2/L3 differ from the config" if max(abs(sr), abs(sz)) > 0.15 else ""))
    return R


def stats(e):
    return (float(np.sqrt(np.mean(e ** 2))), float(np.max(e))) if len(e) else (float("nan"), float("nan"))


def run_check(args, title):
    print(f"\n--- {title}")
    r = subprocess.run([sys.executable] + args, cwd=ROOT, capture_output=True, text=True)
    out = [ln for ln in (r.stdout + r.stderr).splitlines() if "PWM Limit OK" not in ln]
    print("\n".join(out))
    return r.returncode


def main():
    cfg = load_config()
    path = Path(POINTS_FILE) if POINTS_FILE else None
    if path is None:
        files = sorted((ROOT / "data").glob("calib_points_*.csv"), key=lambda p: p.stat().st_mtime)
        if not files:
            raise SystemExit("no data/calib_points_*.csv; run record_points.py first")
        path = files[-1]
    elif not path.is_absolute():
        path = path if path.exists() else ROOT / "data" / path
    print(f"Points: {path.name}")

    round_trip_test(cfg, FIT_WRIST, FIT_Z, FIT_LINKS)

    tgt, ticks, ang = load_points(path, cfg)
    if ticks is None:
        print("NOTE: no raw ticks in this file; using the recorded angles (assumes the config's ref_deg "
              "has not changed since recording)")
    hold = np.array([any(np.hypot(X - a, Y - b) < 1.0 for a, b in HOLDOUT_POINTS) for X, Y in tgt])
    fitm = ~hold
    model = Model(cfg, FIT_WRIST, FIT_Z, FIT_LINKS)
    print(f"FIT_Z = {FIT_Z}, FIT_LINKS = {FIT_LINKS}" + ("" if FIT_LINKS else
          f" (L2, L3 fixed at {model.L_cfg[0]:g}, {model.L_cfg[1]:g})") + f", FIT_WRIST = {FIT_WRIST}")
    if 2 * fitm.sum() <= len(model.x0):
        raise SystemExit(f"only {fitm.sum()} fitted points for {len(model.x0)} parameters")
    sel = lambda a, m: None if a is None else a[m]
    res, se, corr, cond = fit(model, tgt[fitm], sel(ticks, fitm), ang[fitm])

    before = np.hypot(*(model.tips(model.x0, ticks, ang) - tgt).T)
    after = np.hypot(*(model.tips(res.x, ticks, ang) - tgt).T)
    print(f"\n{fitm.sum()} fitted points, {hold.sum()} held out; solver: {res.message}")
    print(f"  {'':10} {'before rms':>11} {'max':>7} {'after rms':>11} {'max':>7}   (mm, paper XY)")
    for label, m in (("fitted", fitm), ("held out", hold)):
        b, a = stats(before[m]), stats(after[m])
        print(f"  {label:10} {b[0]:11.2f} {b[1]:7.2f} {a[0]:11.2f} {a[1]:7.2f}")
    hb = np.abs(model.tips(model.x0, ticks, ang, with_h=True)[:, 2])
    ha = np.abs(model.tips(res.x, ticks, ang, with_h=True)[:, 2])
    for label, m in (("Z fitted", fitm), ("Z held out", hold)):
        b, a = stats(hb[m]), stats(ha[m])
        print(f"  {label:10} {b[0]:11.2f} {b[1]:7.2f} {a[0]:11.2f} {a[1]:7.2f}")
    print(f"  (Z = FK tip height minus paper_z: before vs config Z {model.z_cfg:g}, after vs the fitted "
          f"{model.unpack(res.x)[5]:.3f}; {'fitted' if FIT_Z else 'NOT fitted, FIT_Z = False'})")

    print(f"\n  {'parameter':18} {'before':>10} {'after':>10} {'change':>9} {'std err':>9}")
    for nm, a, b, s in zip(model.names, model.x0, res.x, se):
        print(f"  {nm:18} {a:10.4f} {b:10.4f} {b - a:+9.4f} {s:9.4f}")

    print(f"\n  correlation matrix (condition number of J^T J: {cond:.2e})")
    short = [nm.split(" (")[0].replace(" zero", "0") for nm in model.names]
    print("  " + " " * 12 + "".join(f"{s[:9]:>10}" for s in short))
    for i, s in enumerate(short):
        print(f"  {s[:12]:12}" + "".join(f"{corr[i, j]:10.3f}" for j in range(len(short))))
    flagged = [(short[i], short[j], corr[i, j]) for i in range(len(short)) for j in range(i + 1, len(short))
               if abs(corr[i, j]) > CORR_FLAG]
    for a, b, c in flagged:
        print(f"  !!! {a} and {b} correlated {c:+.3f}: poorly separated by this data")
    if not flagged:
        print(f"  no pair above |{CORR_FLAG}|")

    reach_report(model, res.x, tgt, ticks, ang, hold)

    print("\n  per point (mm):  target      before   after")
    for (X, Y), b, a, h in zip(tgt, before, after, hold):
        print(f"   ({X:5.0f},{Y:5.0f}) {'held' if h else '    '} {b:7.2f} {a:7.2f}")

    if WRITE:
        too_big = [f"{nm} {b - a:+.3f} (limit {MAX_CHANGE[k]:g})" for nm, a, b, k
                   in zip(model.names, model.x0, res.x, model.kinds) if abs(b - a) > MAX_CHANGE[k]]
        if too_big:
            print("\nWRITE REFUSED, changes larger than MAX_CHANGE: " + "; ".join(too_big))
            print("  (usually a poorly separated fit: see the correlation flags; try FIT_Z = True)")
            raise SystemExit(1)
        run_check(["-m", "robot.workspace"], "workspace check BEFORE writing")
        bak = config_edit.backup()
        delta, L2, L3, nx, ly, pz = model.unpack(res.x)
        text = config_edit.read()
        if FIT_LINKS:                                   # otherwise L2, L3 stay as they are
            text = config_edit.set_scalar(text, ["links", "L2"], round(float(L2), 4))
            text = config_edit.set_scalar(text, ["links", "L3"], round(float(L3), 4))
        for n in model.zero_joints:
            text = config_edit.set_scalar(text, ["joints", n, "ref_deg"],
                                          round(float(cfg["joints"][n]["ref_deg"] + delta[n]), 4))
        text = config_edit.set_scalar(text, ["paper", "near_edge_x"], round(float(nx), 4))
        text = config_edit.set_scalar(text, ["paper", "left_edge_y"], round(float(ly), 4))
        if FIT_Z:
            text = config_edit.set_scalar(text, ["paper", "Z"], round(float(pz), 4))
        config_edit.write(text)
        print(f"\nWROTE config.yaml (backup: {bak.name})")
        if cfg["paper"].get("surface"):
            print("  NOTE: config still has paper.surface, which overrides paper.Z for motion and was measured "
                  "with the old calibration: rerun touch_off.py")
        rc1 = run_check(["robot/kinematics.py"], "kinematics self-test with the new config")
        rc2 = run_check(["-m", "robot.workspace"], "workspace check AFTER writing")
        print("\nself-test " + ("PASSED" if rc1 == 0 else "FAILED") + ", workspace check "
              + ("PASSED" if rc2 == 0 else "FAILED (compare with the check before writing)"))
    else:
        print("\nWRITE = False: config.yaml not changed")

    if PLOT:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(19, 6), gridspec_kw={"width_ratios": [1, 1, 0.8]})
        R = reach_terms(model, res.x, tgt, ticks, ang)
        ax = axes[2]
        for m, mk, lab in ((fitm, "o", "fitted"), (hold, "s", "held out")):
            ax.plot(R[m, 0], R[m, 1], mk, color="C0", label=f"radial XY ({lab})")
            ax.plot(R[m, 0], R[m, 2], mk, color="C1", mfc="none", label=f"Z ({lab})")
        for col, k in (("C0", 1), ("C1", 2)):
            c = np.polyfit(R[:, 0], R[:, k], 1)
            xs = np.array([R[:, 0].min(), R[:, 0].max()])
            ax.plot(xs, np.polyval(c, xs), "-", color=col, lw=1)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xlabel("reach: base axis to point (mm)")
        ax.set_ylabel("residual after fit (mm)")
        ax.set_title("residual vs reach (a slope = link length error)", fontsize=9)
        ax.legend(fontsize=7)
        for ax, p, title in ((axes[0], model.x0, "before"), (axes[1], res.x, "after")):
            tips = model.tips(p, ticks, ang)
            e = np.hypot(*(tips - tgt).T)
            ax.add_patch(plt.Rectangle((0, 0), *SHEET, fill=False, color="0.6"))
            for m, col, lab in ((fitm, "C0", "fitted"), (hold, "C3", "held out")):
                ax.quiver(tgt[m, 0], tgt[m, 1], (tips - tgt)[m, 0] * ARROW_SCALE, (tips - tgt)[m, 1] * ARROW_SCALE,
                          angles="xy", scale_units="xy", scale=1, color=col, width=0.004, label=lab)
                ax.plot(tgt[m, 0], tgt[m, 1], "+", color=col)
            ax.set_title(f"{title}: rms {np.sqrt(np.mean(e[fitm] ** 2)):.2f} mm fitted, "
                         f"{np.sqrt(np.mean(e[hold] ** 2)) if hold.any() else float('nan'):.2f} mm held out "
                         f"(arrows x{ARROW_SCALE})", fontsize=9)
            ax.set_aspect("equal")
            ax.set_xlim(-15, SHEET[0] + 15)
            ax.set_ylim(-15, SHEET[1] + 15)
            ax.set_xlabel("paper X (mm)")
            ax.legend(fontsize=8, loc="upper right")
        axes[0].set_ylabel("paper Y (mm)  (robot at the bottom)")
        fig.suptitle(path.name, fontsize=9)
        fig.tight_layout()
        print("\nPlot open: close the plot window to end the program (Code Runner can't start another run until then).")
        plt.show()


if __name__ == "__main__":
    main()

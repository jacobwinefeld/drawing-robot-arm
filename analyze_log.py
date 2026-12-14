"""Analyze motion_tests.py CSV logs (path phase), and compare several runs side by side.

Per file (path phase only):
  joint error, ticks: RMS and max, whole path and constant-velocity portions (commanded tip speed
      within 5 % of the cruise speed); shoulder measured as the average of ID2 and ID3
  tip: RMS and max of xy_err_mm and h_err_mm
  closed paths: end gap = measured tip at the path start vs at the end of settle (or path end)
  squares, per side (detected from the commanded path): mean lag along the path, and max sideways
      deviation off the side's line within 15 mm after the corner
PLOT: commanded vs measured XY, per-joint error with ff_fric / ff_vel / i_term, d_shoulder,
      tip height with the phases shaded.
"""
import csv
import math
from pathlib import Path

import numpy as np

from robot.kinematics import load_config, ROOT

# ---------------- settings ----------------
LOG_FILES = []                    # paths (relative to data/ or absolute); [] = newest CSV in data/
PLOT = True
# ------------------------------------------

ORDER = ["yaw", "shoulder", "elbow", "wrist"]
TICKS_PER_DEG = 4096 / 360.0
CV_TOL = 0.05                     # constant velocity: |tip speed - cruise| < 5 % of cruise
CORNER_TURN_DEG = 45              # side detection: a new side starts when the heading turns this much
AFTER_CORNER_MM = 15              # sideways deviation window after each corner
CLOSED_MM = 1.0                   # commanded start and end closer than this -> closed path


def load(path):
    """-> (meta lines, {column: np.array or list of str})."""
    meta, rows = [], []
    with open(path, newline="") as f:
        lines = [ln for ln in f if not (ln.startswith("#") and meta.append(ln[1:].strip()) is None)]
    rd = csv.reader(lines)
    head = next(rd)
    rows = list(rd)
    cols = {}
    for k, name in enumerate(head):
        vals = [r[k] if k < len(r) else "" for r in rows]
        try:
            cols[name] = np.array([float(v) for v in vals])
        except ValueError:
            cols[name] = vals
    return meta, cols


def path_mask(c):
    ph = c.get("phase")
    if ph is None:
        return np.ones(len(c["t_s"]), bool)                       # very old logs: path only
    ph = np.array(ph)
    if (ph == "path").any():
        return ph == "path"
    return np.isin(ph, ["square", "line"])                        # logs from before the "path" label


def joint_err_ticks(c, sign_sh):
    """{joint: cmd - meas in ticks}; shoulder meas = average of ID2 and ID3."""
    out = {}
    for n in ORDER:
        meas = c[f"meas_{n}_deg"].copy()
        if n == "shoulder" and "d_id2_id3_ticks" in c:
            meas = meas + sign_sh * (-c["d_id2_id3_ticks"] / 2) / TICKS_PER_DEG   # ID2 -> pair average
        out[n] = (c[f"cmd_{n}_deg"] - meas) * TICKS_PER_DEG
    return out


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def amax(x):
    return float(np.max(np.abs(x))) if len(x) else float("nan")


def detect_sides(P):
    """Commanded XY points -> list of (i_start, i_end) index ranges, one per straight side."""
    sides, start, u_side = [], 0, None
    for k in range(1, len(P)):
        d = P[k] - P[k - 1]
        L = np.linalg.norm(d)
        if L < 1e-4:                                              # standing still (ramps at corners)
            continue
        u = d / L
        if u_side is None:
            u_side = u
        elif math.degrees(math.acos(np.clip(np.dot(u, u_side), -1, 1))) > CORNER_TURN_DEG:
            sides.append((start, k - 1))
            start, u_side = k - 1, u
    sides.append((start, len(P) - 1))
    return [s for s in sides if np.linalg.norm(P[s[1]] - P[s[0]]) > 1.0]


def analyze(path, cfg):
    meta, c = load(path)
    sign_sh = cfg["joints"]["shoulder"]["sign"]
    need = ["cmd_tip_X_mm", "meas_tip_X_mm", "xy_err_mm"] + [f"cmd_{n}_deg" for n in ORDER]
    missing = [k for k in need if k not in c]
    if missing:
        raise ValueError(f"log predates the paper-frame columns (missing {', '.join(missing[:3])})")
    m = path_mask(c)
    if not m.any():
        raise ValueError("no path-phase rows")
    t = c["t_s"][m]
    P = np.column_stack([c["cmd_tip_X_mm"][m], c["cmd_tip_Y_mm"][m]])
    M = np.column_stack([c["meas_tip_X_mm"][m], c["meas_tip_Y_mm"][m]])
    r = {"file": Path(path).name, "meta": meta, "duration_s": float(t[-1] - t[0]), "rows": int(m.sum())}

    # constant-velocity portion, from the commanded tip speed
    speed = np.hypot(*np.gradient(P, t, axis=0).T) if len(t) > 2 else np.zeros(len(t))
    cruise = float(np.percentile(speed, 95)) if len(speed) else 0.0
    cv = np.abs(speed - cruise) < CV_TOL * cruise if cruise > 0 else np.zeros(len(t), bool)
    r["cruise_mm_s"], r["cv_frac"] = cruise, float(cv.mean()) if len(cv) else 0.0

    err = joint_err_ticks(c, sign_sh)
    for n in ORDER:
        e = err[n][m]
        r[f"{n} rms err (ticks)"], r[f"{n} max err (ticks)"] = rms(e), amax(e)
        r[f"{n} rms err cv (ticks)"], r[f"{n} max err cv (ticks)"] = rms(e[cv]), amax(e[cv])
    r["tip xy rms (mm)"], r["tip xy max (mm)"] = rms(c["xy_err_mm"][m]), amax(c["xy_err_mm"][m])
    r["tip h rms (mm)"], r["tip h max (mm)"] = rms(c["h_err_mm"][m]), amax(c["h_err_mm"][m])

    # closed path end gap
    r["closed"] = bool(np.linalg.norm(P[-1] - P[0]) < CLOSED_MM)
    if r["closed"]:
        ph = np.array(c.get("phase", [""] * len(c["t_s"])))
        end_idx = np.nonzero(ph == "settle")[0]
        k_end = end_idx[-1] if len(end_idx) else np.nonzero(m)[0][-1]
        start_xy = M[0]
        end_xy = np.array([c["meas_tip_X_mm"][k_end], c["meas_tip_Y_mm"][k_end]])
        r["end gap (mm)"] = float(np.linalg.norm(end_xy - start_xy))
        r["end gap at"] = "settle end" if len(end_idx) else "path end"

    # squares: per side lag and post-corner sideways deviation
    r["sides"] = []
    if "square" in r["file"] or any("TEST=square" in x for x in meta):
        s_cmd = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        for a, b in detect_sides(P):
            u = (P[b] - P[a]) / np.linalg.norm(P[b] - P[a])
            nrm = np.array([-u[1], u[0]])
            e = M[a:b + 1] - P[a:b + 1]
            lag = -float(np.mean(e @ u))                          # + = measured tip behind the command
            win = (s_cmd[a:b + 1] - s_cmd[a]) <= AFTER_CORNER_MM
            side_dev = np.abs((M[a:b + 1] - P[a]) @ nrm)[win]     # distance off the side's line
            r["sides"].append({"lag": lag, "dev": float(side_dev.max()) if len(side_dev) else float("nan"),
                               "dir": u})
    return r, c


def print_report(r):
    print(f"\n=== {r['file']}")
    for x in r["meta"]:
        print(f"    # {x}")
    print(f"  path phase: {r['rows']} rows, {r['duration_s']:.2f} s, cruise {r['cruise_mm_s']:.1f} mm/s, "
          f"constant-velocity {100 * r['cv_frac']:.0f} % of samples")
    print(f"  {'joint':9} {'rms':>7} {'max':>7} | {'rms cv':>7} {'max cv':>7}   (ticks, cmd - meas)")
    for n in ORDER:
        print(f"  {n:9} {r[f'{n} rms err (ticks)']:7.2f} {r[f'{n} max err (ticks)']:7.2f} | "
              f"{r[f'{n} rms err cv (ticks)']:7.2f} {r[f'{n} max err cv (ticks)']:7.2f}")
    print(f"  tip xy err  rms {r['tip xy rms (mm)']:.2f} mm, max {r['tip xy max (mm)']:.2f} mm")
    print(f"  tip h err   rms {r['tip h rms (mm)']:.2f} mm, max {r['tip h max (mm)']:.2f} mm")
    if r["closed"]:
        print(f"  end gap {r['end gap (mm)']:.2f} mm (path start vs {r['end gap at']})")
    for k, sd in enumerate(r["sides"], 1):
        print(f"  side {k} (dir {sd['dir'][0]:+.2f} {sd['dir'][1]:+.2f}): mean lag {sd['lag']:+.2f} mm, "
              f"max sideways {sd['dev']:.2f} mm within {AFTER_CORNER_MM} mm after the corner")


def print_table(results):
    labels = [chr(ord("A") + k) for k in range(len(results))]
    print("\n=== comparison")
    for lab, r in zip(labels, results):
        print(f"  {lab}: {r['file']}")
    keys = ([f"{n} rms err (ticks)" for n in ORDER] + [f"{n} max err (ticks)" for n in ORDER]
            + [f"{n} rms err cv (ticks)" for n in ORDER]
            + ["tip xy rms (mm)", "tip xy max (mm)", "tip h rms (mm)", "tip h max (mm)", "end gap (mm)",
               "duration_s"])
    w = 28
    print(f"  {'':{w}}" + "".join(f"{lab:>9}" for lab in labels))
    for k in keys:
        vals = [r.get(k, float("nan")) for r in results]
        print(f"  {k:{w}}" + "".join(f"{v:9.2f}" for v in vals))
    n_sides = max(len(r["sides"]) for r in results)
    for s in range(n_sides):
        for what, key in (("lag (mm)", "lag"), ("sideways (mm)", "dev")):
            vals = [r["sides"][s][key] if s < len(r["sides"]) else float("nan") for r in results]
            print(f"  {f'side {s + 1} {what}':{w}}" + "".join(f"{v:9.2f}" for v in vals))


def plot(r, c, cfg):
    import matplotlib.pyplot as plt
    m = path_mask(c)
    ph = np.array(c.get("phase", ["path"] * len(c["t_s"])))
    t = c["t_s"]
    pm = m | (ph == "settle")                                     # path + settle for the error plots
    fig = plt.figure(figsize=(15, 9))
    fig.suptitle(r["file"], fontsize=9)
    gs = fig.add_gridspec(3, 4)

    ax = fig.add_subplot(gs[0:2, 0:2])
    ax.plot(c["cmd_tip_X_mm"][m], c["cmd_tip_Y_mm"][m], "k--", lw=1, label="commanded")
    ax.plot(c["meas_tip_X_mm"][pm], c["meas_tip_Y_mm"][pm], "C0", lw=1.2, label="measured")
    ax.set_aspect("equal")
    ax.set_xlabel("paper X (mm)")
    ax.set_ylabel("paper Y (mm)")
    ax.set_title("path, paper frame")
    ax.legend(fontsize=8)

    def shade(axis):
        runs, k0 = [], 0
        for k in range(1, len(ph) + 1):
            if k == len(ph) or ph[k] != ph[k0]:
                runs.append((ph[k0], t[k0], t[k - 1]))
                k0 = k
        for j, (name, a, b) in enumerate(runs):
            axis.axvspan(a, b, color=f"C{j % 10}", alpha=0.12, lw=0)
            axis.text((a + b) / 2, 1.0, name, transform=axis.get_xaxis_transform(), ha="center",
                      va="bottom", fontsize=7)

    ax = fig.add_subplot(gs[0, 2:4])
    ax.plot(t, c["cmd_tip_h_mm"], "k--", lw=1, label="commanded")
    ax.plot(t, c["meas_tip_h_mm"], "C0", lw=1, label="measured")
    shade(ax)
    ax.set_ylabel("tip height (mm)")
    ax.legend(fontsize=7, loc="upper right")

    ax = fig.add_subplot(gs[1, 2:4])
    if "d_id2_id3_ticks" in c:
        ax.plot(t, c["d_id2_id3_ticks"], "C3", lw=1)
        shade(ax)
    ax.set_ylabel("d = ID2 - ID3 (ticks)")
    ax.set_xlabel("t (s)")

    err = joint_err_ticks(c, cfg["joints"]["shoulder"]["sign"])
    for k, n in enumerate(ORDER):
        ax = fig.add_subplot(gs[2, k])
        ax.plot(t[pm], err[n][pm] / TICKS_PER_DEG, "k", lw=1, label="err")
        for term, col in (("ff_fric", "C1"), ("ff_vel", "C2"), ("i_term", "C4")):
            key = f"{n}_{term}_deg"
            if key in c:
                ax.plot(t[pm], c[key][pm], col, lw=1, label=term)
        ax.set_title(n, fontsize=9)
        ax.set_xlabel("t (s)")
        if k == 0:
            ax.set_ylabel("deg (err = cmd - meas)")
            ax.legend(fontsize=7)
    fig.tight_layout()


def main():
    cfg = load_config()
    def resolve(f):
        f = Path(f)
        for cand in (f, ROOT / f, ROOT / "data" / f):
            if cand.exists():
                return cand
        return f
    files = [resolve(f) for f in LOG_FILES]
    if not files:
        csvs = sorted((ROOT / "data").glob("*.csv"), key=lambda p: p.stat().st_mtime)
        if not csvs:
            raise SystemExit("no CSV files in data/")
        files = [csvs[-1]]
    results = []
    for f in files:
        try:
            r, c = analyze(f, cfg)
        except Exception as e:
            print(f"\n=== {f.name}: skipped ({e})")
            continue
        print_report(r)
        results.append((r, c))
    if len(results) > 1:
        print_table([r for r, _ in results])
    if PLOT and results:
        import matplotlib.pyplot as plt
        for r, c in results:
            plot(r, c, cfg)
        plt.show()


if __name__ == "__main__":
    main()

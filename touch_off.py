"""Touch-off: find the drawing-surface height at several points, then fit a plane and a quadratic.

Live (FROM_FILE = None): torque ON (motion and compensation from motion_tests.py). At each point:
rise to HOVER, move over the point, descend to START_HEIGHT, then a two-stage search:
  coarse: step down COARSE_STEP until you press c
  fine:   rise to (coarse contact + FINE_BACKOFF), step down STEP until you press c again;
          that second contact is recorded (commanded and FK-measured height)
At every step, after HOLD s, the commanded and measured heights are printed. Then type + Enter:
    (just Enter) = no contact, step down    c = contact (pen just marks / flexure moves)
    r = redo this point (lift and start it again)
Nothing is ever commanded below MIN_HEIGHT; reaching it without contact lifts, warns, offers a redo.
Every contact (and no-contact) is saved to data/touchoff_<timestamp>.csv after each point, whatever
WRITE is. The surface fit uses FIT_ON (measured by default), in absolute base-frame z.
From file (FROM_FILE = a touchoff CSV): no robot; load it, print the fits, WRITE if set.
Start / end: the same staged unpark from rest and park as motion_tests.py (config PARK_AT_END; on Ctrl+C too).
Heights are mm above the surface currently in config (the flat paper Z if none is saved); an
existing surface only changes where the search starts."""
import csv
import math
from pathlib import Path
import select
import sys
import time
from datetime import datetime

import numpy as np

from robot import draw as mt         # the shared motion code
from robot import params
from robot.driver import Arm
from robot.compensation import Compensator
from robot.kinematics import fk, base_to_paper, surface_z, surface_desc, surface_terms, ROOT, PAPER_LONG, PAPER_SHORT
from robot import config_edit

# ---------------- settings ----------------
POINTS = [(20, 20), (140, 20), (260, 20), (20, 100), (140, 100), (260, 100),
          (20, 180), (140, 180), (260, 180)]          # paper frame (mm)
FROM_FILE = "data/touchoff_20261126_184740.csv"          # None: measure live; or a data/touchoff_*.csv to refit without the robot
START_HEIGHT = 8          # mm above the current surface where the coarse search starts
COARSE_STEP = 1.0         # mm per step, coarse search
FINE_BACKOFF = 0.25       # mm: after the coarse contact, rise to (that height + this)
STEP = 0.25               # mm per step, fine search (its contact is the one recorded)
HOLD = 1.0                # s held at each step before asking
MIN_HEIGHT = -2.0         # mm: never commanded below this; no contact there -> lift, warn, offer redo
STEP_TIME = 0.3           # s for each step-down move
MOVE_TIME = 3.0           # s, joint move between points at HOVER (touch-off only; unpark / park use config)
DESCEND_TIME = 1.5        # s, HOVER -> START_HEIGHT
LIFT_TIME = 1.0           # s, contact -> HOVER
N_AVG = 10                # loops averaged for the contact heights
SKIP_UNREACHABLE = True   # True: skip points that fail the joint-limit pre-check; False: abort
FIT_ON = "measured"       # contact height used for the surface fit: "measured" (FK) or "commanded"
SURFACE_MODEL = "quadratic"   # "plane" or "quadratic": the model saved with WRITE
WRITE = True             # True: back up config.yaml, then save paper.surface
OVERRIDES = {"LOG": False}  # config.yaml params changed for touch-off only (it writes its own CSV)
# HOVER, USE_FF_FRIC / USE_FF_VEL / USE_I, PARK_AT_END and the unpark / park settings: config.yaml params
# ------------------------------------------

SHEET = (PAPER_LONG, PAPER_SHORT)          # config paper long_mm / short_mm
ORDER = mt.ORDER
P = None                  # params (config.yaml params + OVERRIDES), set in main()


def quiet(*_):
    pass


def wait_key(arm, min_s, prompt, status=None):
    """Hold (compensation running) for min_s, print status() if given, then hold until a line is typed."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < min_s:
        ls = time.monotonic()
        mt.hold_step(arm)
        mt.observe(arm, ls - t0, "touch", quiet, False)
        mt.pace(ls)
    if status:
        print(status())
    print(prompt, end="", flush=True)
    while True:
        ls = time.monotonic()
        mt.hold_step(arm)
        mt.observe(arm, ls - t0, "touch", quiet, False)
        if select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            return "q" if line == "" else line.strip().lower()
        mt.pace(ls)


def step_heights():
    """Every height the search can command: START_HEIGHT + FINE_BACKOFF down to MIN_HEIGHT on a STEP grid."""
    hs = list(np.arange(START_HEIGHT + FINE_BACKOFF, MIN_HEIGHT, -STEP))
    return hs + [MIN_HEIGHT]


def step_status(arm, X, Y):
    """-> one line: commanded and FK-measured height above the reference surface, and the difference."""
    z_cmd, z_meas = contact_heights(arm)
    zs = surface_z(X, Y)
    return (f"  cmd h {z_cmd - zs:+6.2f} mm | meas h {z_meas - zs:+6.2f} mm | "
            f"meas - cmd {z_meas - z_cmd:+5.2f} mm")


def contact_heights(arm):
    """Hold N_AVG loops; -> (z_cmd, z_meas) base frame. Measured uses the ID2/ID3 average."""
    zs = []
    for _ in range(N_AVG):
        ls = time.monotonic()
        mt.hold_step(arm)
        d = arm.state_deg_avg(arm.read_state())
        zs.append(fk(*[d[n] for n in ORDER])[0][2])
        mt.pace(ls)
    return float(fk(*mt.last_cmd)[0][2]), float(np.mean(zs))


def precheck(arm, now):
    """Joint limits for every pose the run can command, before torque. -> list of OK points."""
    ok, bad = [], []
    heights = [P.HOVER] + step_heights()
    for X, Y in POINTS:
        try:
            for h in heights:
                mt.check_angles(arm, mt.paper_ik(X, Y, h), f"({X}, {Y}) at {h:+.2f} mm")
        except (mt.AbortCheck, ValueError) as e:
            bad.append(((X, Y), str(e)))
            continue
        ok.append((X, Y))
    for (X, Y), why in bad:
        print(f"  {'SKIP' if SKIP_UNREACHABLE else 'FAIL'} ({X}, {Y}): {why}")
    if bad and not SKIP_UNREACHABLE:
        raise mt.AbortCheck(f"{len(bad)} point(s) outside the joint limits (SKIP_UNREACHABLE = False)")
    if len(ok) < 3:
        raise mt.AbortCheck(f"only {len(ok)} reachable points; a plane needs 3")
    first = mt.paper_ik(*ok[0], P.HOVER)
    begin = mt.plan_begin(arm, now, True, first)                # unpark straight to the 1st point, or rise
    prev = begin["end"]
    for X, Y in ok:                                             # joint moves between hover poses
        tgt = mt.paper_ik(X, Y, P.HOVER)
        mt.check_approach(arm, prev, tgt, f"move to ({X}, {Y})")
        prev = tgt
    if P.PARK_AT_END:
        try:
            p = mt.plan_park(arm, prev)                         # from the last point at HOVER
            print(f"  Park OK from the last point: "
                  + ("straight to above rest" if p["via"] == "direct" else "home_hover -> above rest")
                  + f" (min clearance {p['clear']:.1f} mm)")
        except (mt.AbortCheck, ValueError) as e:
            print(f"  WARNING: parking will not be possible ({e}); the end falls back to hold + torque off")
    return ok, begin


COLS = ["X_mm", "Y_mm", "status", "h_cmd_mm", "h_meas_mm", "z_cmd_mm", "z_meas_mm",
        "coarse_h_cmd_mm", "reference_surface", "timestamp"]


def save(path, rows):
    """rows: dicts with COLS keys. h = mm above the reference surface, z = base-frame height."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)


def load(path):
    """touchoff CSV -> contact results (also reads the older touch_off_*.csv layout)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    res = [{"X": float(r["X_mm"]), "Y": float(r["Y_mm"]), "z_cmd": float(r["z_cmd_mm"]),
            "z_meas": float(r["z_meas_mm"])} for r in rows if r["status"] == "contact"]
    print(f"Loaded {path.name}: {len(res)} contact point(s) of {len(rows)} row(s)")
    return res


def fit_surfaces(pts, z):
    """-> {model: (coeffs, residuals)} for plane and (with >= 6 points) quadratic."""
    out = {}
    for model, need in (("plane", 3), ("quadratic", 6)):
        if len(pts) < need:
            continue
        A = np.array([surface_terms(X, Y, model) for X, Y in pts])
        if np.linalg.matrix_rank(A) < A.shape[1]:
            print(f"  ({model}: not determined by these points, e.g. too few distinct X or Y values; skipped)")
            continue
        c, *_ = np.linalg.lstsq(A, z, rcond=None)
        out[model] = (c, z - A @ c)
    return out


def report_fit(results):
    pts = [(r["X"], r["Y"]) for r in results]
    z = np.array([r["z_cmd"] if FIT_ON == "commanded" else r["z_meas"] for r in results])
    fits = fit_surfaces(pts, z)
    print(f"\nSurface fit on the {FIT_ON} contact height ({len(pts)} points, base-frame z, mm)")
    print(f"  {'point':>12} {'z cmd':>9} {'z meas':>9} " + "".join(f"{m + ' res':>15}" for m in fits))
    for k, r in enumerate(results):
        print(f"  ({r['X']:4.0f},{r['Y']:4.0f}) {r['z_cmd']:9.3f} {r['z_meas']:9.3f} "
              + "".join(f"{fits[m][1][k]:+15.3f}" for m in fits))
    for m, (c, res) in fits.items():
        dof = len(pts) - len(c)
        print(f"  {m:9}: rms residual {np.sqrt(np.mean(res ** 2)):.3f} mm ({dof} spare points)  "
              f"coeffs {', '.join(f'{v:.6g}' for v in c)}")
    if "plane" in fits:
        a, b, cy = fits["plane"][0]
        print(f"  plane tilt: {b * SHEET[0]:+.2f} mm across the sheet in X ({SHEET[0]:g}), "
              f"{cy * SHEET[1]:+.2f} mm in Y ({SHEET[1]:g}); height at the sheet center "
              f"{a + b * SHEET[0] / 2 + cy * SHEET[1] / 2:.2f} mm")
    if "quadratic" in fits and len(pts) - 6 < 3:
        print("  (quadratic: only a few spare points, its residual says little about its accuracy)")
    return fits


def write_surface(fits):
    if SURFACE_MODEL not in fits:
        print(f"WRITE skipped: no {SURFACE_MODEL} fit (too few points)")
        return
    c = fits[SURFACE_MODEL][0]
    bak = config_edit.backup()
    text = config_edit.set_block(config_edit.read(), ["paper"], "surface", [
        f"model: {SURFACE_MODEL}                      # touch_off.py, z = a + b*X + c*Y"
        + (" + d*X^2 + e*Y^2 + f*X*Y" if SURFACE_MODEL == "quadratic" else ""),
        "coeffs: [" + ", ".join(f"{v:.8g}" for v in c) + "]   # base-frame z (mm), X/Y paper frame (mm)",
        f"fitted_on: {FIT_ON}",
        f"date: '{datetime.now():%Y-%m-%d %H:%M}'"])
    config_edit.write(text)
    print(f"WROTE paper.surface ({SURFACE_MODEL}) to config.yaml (backup: {bak.name})")


def search(arm, X, Y, h, step, stage):
    """Step down from h by `step` (never below MIN_HEIGHT) until c. -> ("contact", h) / ("redo", h)
    / ("none", h). The commanded and measured heights are printed after every HOLD."""
    print(f"  {stage}: start at h {h:+.2f}, steps of {step:g} mm")
    while True:
        key = wait_key(arm, HOLD, f"  [{stage}] Enter = no contact, c = contact, r = redo: ",
                       status=lambda: step_status(arm, X, Y))
        if key == "c":
            return "contact", h
        if key == "r":
            return "redo", h
        if key == "q":
            raise KeyboardInterrupt
        if key != "":
            print(f"  unknown key {key!r}")
            continue
        if h <= MIN_HEIGHT + 1e-9:                          # at the floor, still no contact
            return "none", h
        h = max(h - step, MIN_HEIGHT)                       # never below MIN_HEIGHT
        print(f"  step to h {h:+.2f}")
        mt.vertical(arm, h, STEP_TIME, "step", quiet)


def stamp():
    return datetime.now().isoformat(timespec="seconds")


def run(arm, out, rows, results):
    mt.bind_limits(arm)                           # wrist range for PEN_LEAN_MAX
    print(f"Reference surface (heights below are above it): {surface_desc()}")
    print(mt.surface_report())
    print(f"Compensation: USE_FF_FRIC={P.USE_FF_FRIC} USE_FF_VEL={P.USE_FF_VEL} USE_I={P.USE_I}; "
          f"fit on the {FIT_ON} height")
    now = mt.measured(arm)
    mt.HOME_XY = tuple(float(v) for v in arm.cfg["home_hover"])
    pts, begin = precheck(arm, now)
    print(f"Pre-check OK: {len(pts)} point(s): " + " ".join(f"({X},{Y})" for X, Y in pts))

    if arm.any_torque_on():
        arm.torque_off(warn=True)
    arm.set_time_profile(False)                              # streaming, velocity-based, profile 0
    mt.comp = Compensator(arm.cfg, P.USE_FF_FRIC, P.USE_FF_VEL, P.USE_I, joints=ORDER)
    held = arm.torque_on(profile_velocity=0, profile_accel=0)
    mt.last_cmd = [held[n] for n in ORDER]
    mt.comp_reset()
    print("Torque ON. Ctrl+C to stop.\n")
    if begin["mode"] == "unpark":
        print("Unparking from rest ...")
        mt.unpark(arm, quiet, begin.get("target"))

    for k, (X, Y) in enumerate(pts, 1):
        while True:                                          # redo loop
            print(f"Point {k} of {len(pts)}: ({X}, {Y})")
            mt.vertical(arm, P.HOVER, mt.P.RISE_TIME, "rise", quiet, rise_only=True)
            mt.goto_if_needed(arm, mt.paper_ik(X, Y, P.HOVER), MOVE_TIME, quiet, "move")
            mt.vertical(arm, START_HEIGHT, DESCEND_TIME, "descend", quiet)
            status, h = search(arm, X, Y, START_HEIGHT, COARSE_STEP, "coarse")
            h_coarse = h
            if status == "contact":
                h_fine = min(h + FINE_BACKOFF, START_HEIGHT + FINE_BACKOFF)
                print(f"  coarse contact at h {h:+.2f}: rise to h {h_fine:+.2f} for the fine search")
                mt.vertical(arm, h_fine, STEP_TIME, "step", quiet)
                status, h = search(arm, X, Y, h_fine, STEP, "fine")
            if status == "contact":
                z_cmd, z_meas = contact_heights(arm)
                zs = surface_z(X, Y)
                print(f"  CONTACT: cmd h {z_cmd - zs:+.2f}, meas h {z_meas - zs:+.2f} mm "
                      f"(z cmd {z_cmd:.3f}, z meas {z_meas:.3f}; the fit uses the {FIT_ON} height)")
                results.append({"X": X, "Y": Y, "z_cmd": z_cmd, "z_meas": z_meas})
                rows.append({"X_mm": X, "Y_mm": Y, "status": "contact", "h_cmd_mm": round(z_cmd - zs, 4),
                             "h_meas_mm": round(z_meas - zs, 4), "z_cmd_mm": round(z_cmd, 4),
                             "z_meas_mm": round(z_meas, 4), "coarse_h_cmd_mm": round(h_coarse, 3),
                             "reference_surface": surface_desc(), "timestamp": stamp()})
            elif status == "none":
                rows.append({"X_mm": X, "Y_mm": Y, "status": "no contact", "h_cmd_mm": round(h, 3),
                             "reference_surface": surface_desc(), "timestamp": stamp()})
            mt.vertical(arm, P.HOVER, LIFT_TIME, "lift", quiet)
            save(out, rows)
            if status == "none":
                print(f"  !!! NO CONTACT at ({X}, {Y}) down to MIN_HEIGHT {MIN_HEIGHT:+.2f} mm: lifted. "
                      f"Check the pen / paper (or lower MIN_HEIGHT).")
                ans = wait_key(arm, 0, "  Redo this point? [y/N]: ")
                if ans == "y":
                    status = "redo"
            if status != "redo":
                break
            print("  redo")
    print("All points done." + (" Parking." if P.PARK_AT_END else " Holding at hover."))


def main():
    global P
    P = params.load(OVERRIDES)                           # config.yaml params + OVERRIDES (printed)
    mt.use(P, "touch_off")                               # robot/draw.py machinery runs with them
    if MIN_HEIGHT >= START_HEIGHT:
        raise SystemExit("MIN_HEIGHT must be below START_HEIGHT")
    if FIT_ON not in ("commanded", "measured") or SURFACE_MODEL not in ("plane", "quadratic"):
        raise SystemExit("FIT_ON must be 'commanded'/'measured', SURFACE_MODEL 'plane'/'quadratic'")
    if FROM_FILE:                            # refit a saved file, no robot
        path = Path(FROM_FILE)
        for cand in (path, ROOT / path, ROOT / "data" / path):
            if cand.exists():
                path = cand
                break
        else:
            raise SystemExit(f"FROM_FILE {FROM_FILE} not found")
        results = load(path)
        finish(results)
        return
    out = ROOT / "data" / f"touchoff_{datetime.now():%Y%m%d_%H%M%S}.csv"
    rows, results = [], []
    with Arm() as arm:                       # leaving: 3 s support-the-arm warning (if still on), torque off
        want_park = True
        try:
            run(arm, out, rows, results)
        except mt.AbortCheck as e:
            print(f"\nABORTED: {e}")
        except KeyboardInterrupt:
            print("\nStopped")
        except Exception as e:
            print(f"\nERROR: {e!r}")
            want_park = not isinstance(e, (mt.ArmError, OSError))
        finally:
            if arm.torque_is_on and P.PARK_AT_END and want_park and mt.last_cmd is not None:
                mt.park(arm)                 # torque off on success
            if arm.torque_is_on:
                try:
                    arm.hold_command()
                except Exception as e:
                    print(f"(could not re-send hold goal: {e})")
    if rows:
        save(out, rows)
        print(f"Touch-off data ({len(results)} contact point(s)): {out}")
    finish(results)


def finish(results):
    """Fits (plane + quadratic) and, with WRITE, the chosen model to config."""
    if len(results) >= 3:
        fits = report_fit(results)
        if WRITE:
            write_surface(fits)
        else:
            print("WRITE = False: config.yaml not changed")
    elif results:
        print(f"Only {len(results)} contact point(s): need 3 for a plane")


if __name__ == "__main__":
    main()

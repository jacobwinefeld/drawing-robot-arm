"""Joint-limit check over the whole drawable area with the CURRENT config.yaml (no motion).
For paper X 15..264, Y 15..200 (10 mm grid) at several heights above surface_z(X, Y): IK must exist,
every angle must be inside the config limits and, if the servos answer (torque untouched,
read only), inside each servo's position limit registers.
Run:  python3 -m robot.workspace   (exit code 1 on any failure)."""
import sys

import numpy as np

from .kinematics import ik, paper_to_base, surface_z, load_config, surface_desc

X_RANGE, Y_RANGE, STEP = (15.0, 264.0), (15.0, 200.0), 10.0
HEIGHTS = (-1.0, 0.0, 5.0, 30.0)              # mm above the surface (30 = motion_tests HOVER)
ORDER = ["yaw", "shoulder", "elbow", "wrist"]


def axis(lo, hi):
    return np.unique(np.append(np.arange(lo, hi, STEP), hi))


def check(reg_limits=None, heights=HEIGHTS, cfg=None):
    """-> (n_checked, list of failure strings, {(X, Y): first failure reason})."""
    cfg = cfg or load_config()
    J = cfg["joints"]

    def ticks(n, deg):
        j = J[n]
        return round(j["ref_tick"] + j["sign"] * (deg - j["ref_deg"]) * 4096 / 360.0)
    fails, n, where = [], 0, {}
    for X in axis(*X_RANGE):
        for Y in axis(*Y_RANGE):
            for h in heights:
                n += 1
                try:
                    th = ik(*paper_to_base(X, Y, surface_z(X, Y) + h))
                except ValueError as e:
                    fails.append(f"({X:.0f}, {Y:.0f}) h {h:+g}: {e}")
                    where.setdefault((X, Y), "unreachable")
                    continue
                for name, a in zip(ORDER, th):
                    j = J[name]
                    if not j["min_deg"] <= a <= j["max_deg"]:
                        fails.append(f"({X:.0f}, {Y:.0f}) h {h:+g}: {name} {a:.2f} deg outside "
                                     f"[{j['min_deg']}, {j['max_deg']}]")
                        where.setdefault((X, Y), f"{name} config limit")
                    elif reg_limits:
                        t = ticks(name, a)
                        for i in j["ids"]:
                            lo, hi = reg_limits[i]
                            if not lo <= t <= hi:
                                fails.append(f"({X:.0f}, {Y:.0f}) h {h:+g}: {name} {t} ticks outside "
                                             f"ID{i} [{lo}, {hi}]")
                                where.setdefault((X, Y), f"ID{i} register limit")
    return n, fails, where


def sheet_map(where):
    """ASCII map of the sheet (robot at the bottom): '.' every height OK, letter = first failure."""
    codes, legend = {}, []
    for r in where.values():
        if r not in codes:
            codes[r] = "abcdefghij"[len(codes)]
            legend.append(f"{codes[r]} = {r}")
    xs, ys = axis(*X_RANGE), axis(*Y_RANGE)
    out = [f"  Y\\X {xs[0]:.0f} .. {xs[-1]:.0f} (10 mm cells, robot side at the bottom)"]
    for Y in ys[::-1]:
        out.append(f"  {Y:5.0f} " + "".join(codes.get(where.get((X, Y)), ".") for X in xs))
    return "\n".join(out + ["  " + "   ".join(legend)] if legend else out)


def main():
    reg = None
    try:
        from .driver import Arm
        arm = Arm()
        reg = arm.reg_limits
        arm.close()
        src = "config limits + servo position-limit registers"
    except Exception as e:
        src = f"config limits only (servos not reachable: {e})"
    n, fails, where = check(reg)
    print(f"Workspace check, surface {surface_desc()}, heights {HEIGHTS} mm, {src}: "
          f"{n - len(fails)}/{n} poses OK")
    if fails:
        print(sheet_map(where))
        for f in fails[:3]:
            print("  e.g.", f)
    print("WORKSPACE CHECK " + ("PASSED" if not fails else f"FAILED ({len(fails)})"))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())

"""Pure kinematics for the 4-DOF drawing arm (no hardware). Angles in degrees, lengths in mm.

Frames (Craig modified DH, row i = Rotx(alpha) * Transx(a) * Rotz(theta) * Transz(d)):
    i   alpha   a    d    theta
    1   0       0    0    th1     yaw
    2   90      0    0    th2     shoulder
    3   0       L2   0    th3     elbow
    4   0       L3   0    th4     wrist
    5   90      a4   d5   0       pen tip
Paper frame (the printed calibration grid sheet): origin at the paper's near-left corner (against
the L-stops, seen from the robot), X along the long edge (config paper.long_mm, letter 279.4 mm) to the
robot's right, Y along the short edge (paper.short_mm, letter 215.9 mm) away from the robot.
PAPER_LONG / PAPER_SHORT are that sheet size (letter if the config doesn't give one).
    paper -> base: x0 = NEAR_EDGE_X + Y, y0 = LEFT_EDGE_Y - X, z0 = Z
    base -> paper: X = LEFT_EDGE_Y - y0, Y = x0 - NEAR_EDGE_X
Surface: surface_z(X, Y) is the base-frame z of the drawing surface at a paper point, from the
touch-off fit saved in config paper.surface (plane or quadratic), else the flat paper Z.
"""
from pathlib import Path
import math
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent      # project root (DrawingArm_163A)
CONFIG_PATH = ROOT / "config.yaml"


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


_cfg = load_config()
L2 = float(_cfg["links"]["L2"])
L3 = float(_cfg["links"]["L3"])
A4 = float(_cfg["links"]["a4"])
D5 = float(_cfg["links"]["d5"])
NEAR_EDGE_X = float(_cfg["paper"]["near_edge_x"])   # 95
LEFT_EDGE_Y = float(_cfg["paper"]["left_edge_y"])   # 140.2
PAPER_Z = float(_cfg["paper"]["Z"])
LETTER = (279.4, 215.9)                             # default sheet size (mm)
PAPER_LONG = float(_cfg["paper"].get("long_mm", LETTER[0]))     # sheet size along X (mm)
PAPER_SHORT = float(_cfg["paper"].get("short_mm", LETTER[1]))   # sheet size along Y (mm)
if not (PAPER_LONG > 0 and PAPER_SHORT > 0):
    raise ValueError(f"config paper long_mm / short_mm must be > 0 (got {PAPER_LONG}, {PAPER_SHORT})")


_SURF = _cfg["paper"].get("surface")
SURFACE_MODEL = _SURF["model"] if _SURF else "flat"
_SURF_C = [float(c) for c in _SURF["coeffs"]] if _SURF else None
if _SURF and len(_SURF_C) != {"plane": 3, "quadratic": 6}.get(SURFACE_MODEL, -1):
    raise ValueError(f"config paper.surface: model {SURFACE_MODEL!r} with {len(_SURF_C)} coeffs")


def surface_terms(X, Y, model):
    """Regressors of the surface models: plane [1, X, Y], quadratic adds [X^2, Y^2, X*Y]."""
    t = [1.0, X, Y]
    return t + [X * X, Y * Y, X * Y] if model == "quadratic" else t


def surface_z(X, Y):
    """Base-frame z of the drawing surface at paper point (X, Y): the fitted touch-off surface,
    or the flat PAPER_Z if none is saved."""
    if _SURF_C is None:
        return PAPER_Z
    return sum(c * t for c, t in zip(_SURF_C, surface_terms(X, Y, SURFACE_MODEL)))


def surface_coeffs():
    """-> (model, coeffs) of the active surface: ("flat", [PAPER_Z]) if no touch-off fit is saved."""
    return (SURFACE_MODEL, list(_SURF_C)) if _SURF_C is not None else ("flat", [PAPER_Z])


def surface_desc():
    if _SURF_C is None:
        return f"flat (paper Z = {PAPER_Z:g} mm)"
    names = ["", "*X", "*Y", "*X^2", "*Y^2", "*X*Y"]
    return f"{SURFACE_MODEL}: z = " + " ".join(f"{c:+.6g}{n}" for c, n in zip(_SURF_C, names))


def paper_to_base(X, Y, Z=PAPER_Z, near_edge_x=None, left_edge_y=None):
    """Paper point (X, Y, Z) -> base frame (x0, y0, z0). Edge offsets default to config."""
    nx = NEAR_EDGE_X if near_edge_x is None else near_edge_x
    ly = LEFT_EDGE_Y if left_edge_y is None else left_edge_y
    return nx + Y, ly - X, Z


def base_to_paper(x0, y0, z0=PAPER_Z, near_edge_x=None, left_edge_y=None):
    """Base point (x0, y0, z0) -> paper frame (X, Y, Z); Z stays a base-frame height."""
    nx = NEAR_EDGE_X if near_edge_x is None else near_edge_x
    ly = LEFT_EDGE_Y if left_edge_y is None else left_edge_y
    return ly - y0, x0 - nx, z0


def ik(Xp, Yp, Zp):
    """Base-frame pen tip -> (th1, th2, th3, th4) in degrees. Elbow up, pen vertical."""
    th1 = math.atan2(Yp, Xp)
    r = math.hypot(Xp, Yp)
    r_w = r - A4                                   # wrist axis horizontal reach
    z_w = Zp + D5                                  # wrist axis height
    c = (r_w**2 + z_w**2 - L2**2 - L3**2) / (2 * L2 * L3)
    if not -1.0 <= c <= 1.0:
        raise ValueError(f"unreachable: ({Xp:.2f}, {Yp:.2f}, {Zp:.2f}) gives cos(th3) = {c:.4f}")
    th3 = -math.acos(c)                            # elbow up
    th2 = math.atan2(z_w, r_w) - math.atan2(L3 * math.sin(th3), L2 + L3 * math.cos(th3))
    th4 = -(th2 + th3)                             # keep the pen vertical
    return tuple(math.degrees(a) for a in (th1, th2, th3, th4))


def ik_tilt(Xp, Yp, Zp, tilt_deg):
    """Base-frame pen tip with the pen tilted by tilt_deg = th2 + th3 + th4 (0 = vertical, as ik()) ->
    (th1, th2, th3, th4) in degrees, elbow up. ValueError if out of reach."""
    th1 = math.atan2(Yp, Xp)
    r = math.hypot(Xp, Yp)
    p = math.radians(tilt_deg)
    r_w = r - (A4 * math.cos(p) + D5 * math.sin(p))          # wrist axis: tip minus the rotated pen offset
    z_w = Zp - (A4 * math.sin(p) - D5 * math.cos(p))
    c = (r_w**2 + z_w**2 - L2**2 - L3**2) / (2 * L2 * L3)
    if not -1.0 <= c <= 1.0:
        raise ValueError(f"unreachable: ({Xp:.2f}, {Yp:.2f}, {Zp:.2f}) tilt {tilt_deg:.1f} gives cos(th3) = {c:.4f}")
    th3 = -math.acos(c)
    th2 = math.atan2(z_w, r_w) - math.atan2(L3 * math.sin(th3), L2 + L3 * math.cos(th3))
    return tuple(math.degrees(a) for a in (th1, th2, th3, p - th2 - th3))


def ik_wrist(Xp, Yp, Zp, th4_deg, branch=-1):
    """Base-frame pen tip with the wrist joint fixed at th4_deg -> (th1, th2, th3, th4) in degrees.
    The forearm + pen is then one rigid link (elbow -> tip); branch -1 / +1 picks the elbow solution
    (-1 = elbow up for the usual poses). ValueError if out of reach."""
    th1 = math.atan2(Yp, Xp)
    r = math.hypot(Xp, Yp)
    w = math.radians(th4_deg)
    vx = L3 + A4 * math.cos(w) + D5 * math.sin(w)              # elbow -> tip in the forearm frame
    vy = A4 * math.sin(w) - D5 * math.cos(w)
    ell, beta = math.hypot(vx, vy), math.atan2(vy, vx)
    c = (r**2 + Zp**2 - L2**2 - ell**2) / (2 * L2 * ell)
    if not -1.0 <= c <= 1.0:
        raise ValueError(f"unreachable: ({Xp:.2f}, {Yp:.2f}, {Zp:.2f}) wrist {th4_deg:.1f} gives cos = {c:.4f}")
    g = branch * math.acos(c)
    th2 = math.atan2(Zp, r) - math.atan2(ell * math.sin(g), L2 + ell * math.cos(g))
    return (math.degrees(th1), math.degrees(th2), math.degrees(g - beta), th4_deg)


def _dh(alpha_deg, a, theta_deg, d):
    """Craig modified DH: Rotx(alpha) * Transx(a) * Rotz(theta) * Transz(d)."""
    ca, sa = math.cos(math.radians(alpha_deg)), math.sin(math.radians(alpha_deg))
    ct, st = math.cos(math.radians(theta_deg)), math.sin(math.radians(theta_deg))
    return np.array([[ct,      -st,      0,   a],
                     [st * ca,  ct * ca, -sa, -sa * d],
                     [st * sa,  ct * sa,  ca,  ca * d],
                     [0,        0,        0,   1]])


def fk(th1, th2, th3, th4, L2=None, L3=None, A4=None, D5=None):
    """Joint angles (deg) -> (tip xyz, pen direction = z column of the final frame), base frame.
    Link lengths default to config (the calibration fit passes trial values)."""
    L2 = globals()["L2"] if L2 is None else L2
    L3 = globals()["L3"] if L3 is None else L3
    A4 = globals()["A4"] if A4 is None else A4
    D5 = globals()["D5"] if D5 is None else D5
    rows = [(0, 0, th1, 0), (90, 0, th2, 0), (0, L2, th3, 0), (0, L3, th4, 0), (90, A4, 0, D5)]
    T = np.eye(4)
    for alpha, a, theta, d in rows:
        T = T @ _dh(alpha, a, theta, d)
    return T[:3, 3].copy(), T[:3, 2].copy()


def wrist_axis(th1, th2, th3, th4):
    """Base-frame position of the wrist axis (frame 4 origin, end of L3) for the clearance checks."""
    rows = [(0, 0, th1, 0), (90, 0, th2, 0), (0, L2, th3, 0), (0, L3, th4, 0)]
    T = np.eye(4)
    for alpha, a, theta, d in rows:
        T = T @ _dh(alpha, a, theta, d)
    return T[:3, 3].copy()


if __name__ == "__main__":
    # Self-test: fk(ik(p)) round trip over a grid of paper points.
    X_RANGE = (15.0, PAPER_LONG - 15.4)     # paper X sampled (long edge, config paper.long_mm)
    Y_RANGE = (15.0, PAPER_SHORT - 15.9)    # paper Y sampled (short edge, config paper.short_mm)
    STEP = 10.0                         # grid spacing, mm (range ends always included)
    TOL = 1e-6                          # mm, and on the pen direction components

    def axis(lo, hi):
        return np.unique(np.append(np.arange(lo, hi, STEP), hi))

    # paper <-> base transforms must invert each other
    for X, Y in [(0, 0), (PAPER_LONG, PAPER_SHORT), (PAPER_LONG / 2, PAPER_SHORT / 2)]:
        bx, by, bz = paper_to_base(X, Y)
        assert np.allclose(base_to_paper(bx, by, bz), (X, Y, PAPER_Z)), "paper/base transforms disagree"

    limits = {n: (j["min_deg"], j["max_deg"]) for n, j in _cfg["joints"].items()}
    names = ["yaw", "shoulder", "elbow", "wrist"]
    n_ok = n_unreach = n_out_of_limits = 0
    worst_pos = worst_dir = 0.0
    failures = []
    xs, ys = axis(*X_RANGE), axis(*Y_RANGE)
    for X in xs:
        for Y in ys:
            p = np.array(paper_to_base(X, Y, surface_z(X, Y)))
            try:
                th = ik(*p)
            except ValueError:
                n_unreach += 1
                continue
            tip, pen = fk(*th)
            e_pos = float(np.linalg.norm(tip - p))
            e_dir = float(np.max(np.abs(pen - np.array([0.0, 0.0, -1.0]))))
            worst_pos, worst_dir = max(worst_pos, e_pos), max(worst_dir, e_dir)
            if e_pos > TOL or e_dir > TOL:
                failures.append((X, Y, e_pos, e_dir))
            else:
                n_ok += 1
            if any(not (limits[n][0] <= a <= limits[n][1]) for n, a in zip(names, th)):
                n_out_of_limits += 1

    print(f"paper grid X {X_RANGE[0]:g}..{X_RANGE[1]:g}, Y {Y_RANGE[0]:g}..{Y_RANGE[1]:g} step {STEP:g} "
          f"({len(xs)}x{len(ys)} points): {n_ok} passed, {len(failures)} failed, {n_unreach} unreachable")
    print(f"worst position error {worst_pos:.2e} mm, worst pen-direction error {worst_dir:.2e}")
    print(f"(info) {n_out_of_limits} reachable points fall outside the config joint limits")
    for X, Y, e_pos, e_dir in failures[:10]:
        print(f"  FAIL paper ({X:.1f}, {Y:.1f}): pos err {e_pos:.2e}, dir err {e_dir:.2e}")
    if failures or n_ok == 0:
        raise SystemExit("SELF-TEST FAILED")
    print("SELF-TEST PASSED")
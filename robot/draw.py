"""Reusable motion code for the drawing arm (used by motion_tests.py, touch_off.py and run_drawing.py).

What is here: stroke execution (lead-in / lead-out, trapezoidal ramps with corner stops, settle,
streaming), hover travel, descend and lift, the touch-off surface height lookup (paper_ik / tip_paper
measure every height above surface_z), unpark and park, the pre-checks, host compensation and logging.

No settings live here. Every value comes from one params object (robot/params.py: config.yaml `params`
updated by the calling script's OVERRIDES), handed over with use(params, run_name) before anything else.
Stroke timing: trapezoidal ramps per piece with corner stops at CORNER_DEG (USE_CORNER_SPEED: a speed cap at
every corner from its angle, CORNER_DEV_MM, full stops only above STOP_DEG), plus the curvature speed
limit min(SPEED, sqrt(LAT_ACCEL * R)) (planner/timing.py). The motion state (last_cmd, the compensator, the log) is also kept here, so every script
that streams goals goes through the same send() / observe() and the same safety rules:
  - goals are interpolated only from the last COMMANDED pose (last_cmd), never from a measurement;
  - measured angles are for printing and logging only;
  - every move is pre-checked (IK + joint limits) before torque comes on.
"""
import math
import signal
import time

import numpy as np

from robot.driver import ArmError
from robot.kinematics import (ik, ik_wrist, fk, paper_to_base, base_to_paper, surface_z, surface_coeffs, wrist_axis,
                              PAPER_LONG, PAPER_SHORT, ROOT)
from robot.compensation import Compensator, find_reversals, fade_at, pct_to_deg
from planner.timing import time_law, with_leads, limits_profile

# ---------------- parameters ----------------
# No settings are defined here: every value comes from one params object (robot/params.py: config.yaml
# `params` updated by the script's OVERRIDES), handed over with use() before anything else is called.
P = None                          # robot.params.Params
RUN_NAME = "draw"                 # name used in log headers and segment prints (the script's TEST)
KEEP_SAMPLES = False              # keep (time, read_state()) of every recorded loop in `samples` (nudge stats)


def use(params, run_name="draw", keep_samples=False):
    """Set the params object (and the run name / sample keeping) used by everything below."""
    global P, RUN_NAME, KEEP_SAMPLES
    P, RUN_NAME, KEEP_SAMPLES = params, run_name, keep_samples


ORDER = ["yaw", "shoulder", "elbow", "wrist"]
HOME_XY = (140.0, 108.0)          # set from config home_hover by the caller
VEL_H = 0.005                     # s, half-width of the central difference for the commanded velocity


def _sigterm(*_): raise KeyboardInterrupt   # play-button Stop -> same cleanup as Ctrl-C
signal.signal(signal.SIGTERM, _sigterm)


class AbortCheck(Exception):
    pass


def check_settings():
    """Setting combinations that cannot run (raised before any torque)."""
    if P.SMOOTH_MS < 0 or P.SEG_MM < 0:
        raise AbortCheck("SMOOTH_MS and SEG_MM must be >= 0")
    if P.COMP and (P.SMOOTH_MS or P.SEG_MM):
        raise AbortCheck(f"compensation (USE_FF_FRIC/USE_FF_VEL/USE_I) only runs in streaming mode: "
                         f"set SMOOTH_MS = 0 and SEG_MM = 0 (now {P.SMOOTH_MS} / {P.SEG_MM})")
    if P.USE_RAMPS and P.SEG_MM:
        raise AbortCheck("USE_RAMPS needs streaming (SEG_MM = 0)")
    if P.UNPARK_MODE not in ("cartesian", "combined", "staged"):
        raise AbortCheck(f"UNPARK_MODE {P.UNPARK_MODE!r}: use cartesian, combined or staged")
    if P.USE_RAMPS and (P.ACCEL <= 0 or P.SPEED <= 0):
        raise AbortCheck("ACCEL and SPEED must be > 0")
    if P.USE_FRIC_FADE and (P.FRIC_FADE_S <= 0 or P.REV_MIN_DPS < 0):
        raise AbortCheck("USE_FRIC_FADE needs FRIC_FADE_S > 0 and REV_MIN_DPS >= 0")
    if P.FRIC_SCALE < 0:
        raise AbortCheck("FRIC_SCALE must be >= 0")
    if P.USE_CORNER_SPEED and (P.CORNER_DEV_MM <= 0 or not 0 < P.STOP_DEG <= 180):
        raise AbortCheck("USE_CORNER_SPEED needs CORNER_DEV_MM > 0 and 0 < STOP_DEG <= 180")
    if P.USE_LEAD and (P.LEAD_IN_MM <= 0 or P.LEAD_OUT_MM < 0 or P.LEAD_DZ < 0):
        raise AbortCheck("USE_LEAD needs LEAD_IN_MM > 0, LEAD_OUT_MM >= 0 (0 = straight lift), LEAD_DZ >= 0")


def flags_line():
    return (f"Flags: USE_FF_FRIC={P.USE_FF_FRIC} USE_FF_VEL={P.USE_FF_VEL} USE_I={P.USE_I} "
            f"USE_RAMPS={P.USE_RAMPS} USE_SETTLE={P.USE_SETTLE} USE_LEAD={P.USE_LEAD} "
            f"USE_FRIC_FADE={P.USE_FRIC_FADE} (FRIC_FADE_S={P.FRIC_FADE_S} FRIC_SCALE={P.FRIC_SCALE}); " + corner_line())


SURFACE_PROBES = ((140, 100), (20, 180))   # paper points where the surface height is printed


def surface_report():
    """One line: active surface model, its coefficients and surface_z at SURFACE_PROBES."""
    model, c = surface_coeffs()
    probes = ", ".join(f"surface_z({X}, {Y}) = {surface_z(X, Y):.3f}" for X, Y in SURFACE_PROBES)
    return f"Surface: {model}, coeffs [{' '.join(f'{v:.8g}' for v in c)}]; {probes} mm (base z)"


# ---------------- paths (paper frame) ----------------
def polyline(points):
    """-> (total length, point_at(s)) for arc length s along the polyline."""
    pts = [np.array(p, float) for p in points]
    segs = [(a, b, float(np.linalg.norm(b - a))) for a, b in zip(pts, pts[1:])]
    total = sum(L for _, _, L in segs)

    def point_at(s):
        s = min(max(s, 0.0), total)
        for a, b, L in segs:
            if s <= L or L == 0:
                return a + (b - a) * (s / L if L else 0.0)
            s -= L
        return pts[-1]
    return total, point_at


def corner_rule():
    """(full-stop angle,) for time_law: STOP_DEG with USE_CORNER_SPEED, else the old CORNER_DEG."""
    return (P.STOP_DEG if P.USE_CORNER_SPEED else P.CORNER_DEG,)


def corner_dev():
    """CORNER_DEV_MM with USE_CORNER_SPEED (junction-deviation corner speed), else None (old rule)."""
    return P.CORNER_DEV_MM if P.USE_CORNER_SPEED else None


def corner_line():
    return (f"corner rule: speed from the turn angle (CORNER_DEV_MM {P.CORNER_DEV_MM:g}, full stop above STOP_DEG "
            f"{P.STOP_DEG:g})" if P.USE_CORNER_SPEED else f"corner rule: old (stop at turns > CORNER_DEG {P.CORNER_DEG:g})")


def lead_plan(points):
    """USE_LEAD: extended 3D stroke (X, Y, h) -> dict with T, xyh_at(t), touchdown / liftoff times."""
    P3, s_touch, s_leave = with_leads(points, P.TRACE_HEIGHT, P.LEAD_IN_MM, P.LEAD_DZ, P.LEAD_OUT_MM)
    T, f = time_law(P3, P.SPEED, P.ACCEL, *corner_rule(), lat_accel=P.LAT_ACCEL, corner_dev=corner_dev())
    t_touch, t_leave = f.time_at_s(s_touch), f.time_at_s(s_leave)
    if P.LEAD_OUT_MM <= 0:
        t_leave = T                               # no lead-out: on the paper to the end (then a straight lift)
    return {"P3": P3, "T": T, "xyh_at": f, "t_touch": t_touch, "t_leave": t_leave,
            "v_touch": f.speed_at_time(t_touch), "v_leave": f.speed_at_time(t_leave),
            "length": f.s_at_time(T)}


def rises_in_lead(sp):
    """True if the stroke's own motion ends LEAD_DZ above the trace height (a lead-out with LEAD_OUT_MM > 0);
    False: it ends on the paper and the next lift / hop goes straight up from there."""
    return bool(sp["lead"]) and P.LEAD_OUT_MM > 0


def lead_phase(lp):
    """Log label along the extended stroke: lead_in, path, lead_out."""
    return lambda t: "lead_in" if t < lp["t_touch"] else ("lead_out" if t > lp["t_leave"] else "path")


def path_timing(points, length, point_at):
    """-> (T, xy_at_time(t)). USE_RAMPS: trapezoid per piece with the curvature limit; else constant SPEED."""
    if P.USE_RAMPS:
        return time_law(points, P.SPEED, P.ACCEL, *corner_rule(), lat_accel=P.LAT_ACCEL, corner_dev=corner_dev())
    return length / P.SPEED, lambda t: point_at(P.SPEED * t)


WRIST_RANGE = None                # (lo, hi) deg the wrist may use: config limits and (after bind_limits) the
#                                   servo's limit registers; PEN_LEAN_MAX keeps the wrist inside it
LEAN_MARGIN = 1.0                 # deg kept inside WRIST_RANGE when the pen leans (room for compensation)
lean_seen = {"max": 0.0, "n": 0}  # largest pen lean paper_ik has returned, and how many lean poses (pre-check notes)


def bind_limits(arm):
    """Wrist range for PEN_LEAN_MAX from the arm: config angle limits and every wrist servo's position
    limit registers (an offline arm has only the config limits)."""
    global WRIST_RANGE
    j = arm.joints["wrist"]
    lo, hi = float(j["min_deg"]), float(j["max_deg"])
    for i in j["ids"] if hasattr(arm, "reg_limits") else []:
        a, b = sorted(arm.ticks_to_deg("wrist", t) for t in arm.reg_limits[i])
        lo, hi = max(lo, a), min(hi, b)
    WRIST_RANGE = (lo, hi)
    return WRIST_RANGE


def paper_ik(X, Y, height):
    """IK for paper point (X, Y) at `height` mm above the surface there. Pen vertical; with PEN_LEAN_MAX > 0
    and a pen-vertical wrist angle outside WRIST_RANGE (minus LEAN_MARGIN), the wrist is held at that edge
    instead and the pen leans (tip still exactly at the target), up to PEN_LEAN_MAX deg from vertical.
    A pose that would need more lean stays pen-vertical (and the limit check rejects it as before)."""
    return ik_lean(*paper_to_base(X, Y, surface_z(X, Y) + height))


def ik_lean(*p):
    """Base-frame pen tip -> joint angles: ik() (pen vertical), or the PEN_LEAN_MAX lean pose (see paper_ik).
    ValueError if out of reach."""
    q = list(ik(*p))
    if P.PEN_LEAN_MAX > 0 and WRIST_RANGE:
        lo, hi = WRIST_RANGE[0] + LEAN_MARGIN, WRIST_RANGE[1] - LEAN_MARGIN
        if not lo <= q[3] <= hi:
            try:
                ql = list(ik_wrist(*p, min(max(q[3], lo), hi)))
            except ValueError:
                return q
            lean = abs(ql[1] + ql[2] + ql[3])               # th2 + th3 + th4 = pen tilt (0 = vertical)
            if lean <= P.PEN_LEAN_MAX:
                lean_seen["max"] = max(lean_seen["max"], lean)
                lean_seen["n"] += 1
                return ql
    return q


def tip_paper(q):
    """Joint angles -> FK tip in the paper frame: (X, Y, height above the surface there)."""
    X, Y, z0 = base_to_paper(*fk(*q)[0])
    return X, Y, z0 - surface_z(X, Y)


def segment_plan(length):
    """SEG_MM > 0: n equal segments of length <= SEG_MM -> (n, seg_len_mm, T_s, profile_ms)."""
    n = max(1, math.ceil(length / P.SEG_MM))
    seg = length / n
    T = seg / P.SPEED
    return n, seg, T, round(T * 1000)


# ---------------- pre-checks (no motion) ----------------
def check_angles(arm, th, what):
    for n, a in zip(ORDER, th):
        try:
            arm.check_goal(n, a)
        except ArmError as e:
            raise AbortCheck(f"{what}: {e}")


def check_approach(arm, start, target, what):
    """Joint-space cosine move: every sample within limits; warn if the tip dips below the paper."""
    check_angles(arm, target, what + " target")
    low = min(tip_paper([a + (b - a) * s for a, b in zip(start, target)])[2]
              for s in np.linspace(0, 1, 50))
    if low < 0:
        print(f"  WARNING: during {what} the tip passes {-low:.1f} mm below the surface")


def plan_vertical(arm, q0, h_to, T, what):
    """Straight vertical Cartesian move of the tip from FK(q0) to h_to mm above the surface at that XY,
    IK at every
    step, cosine-eased over T s. Returns (angles_at(t), end_angles), or None if already there.
    IK gives the pen-vertical (or PEN_LEAN_MAX lean) elbow-up pose; if q0 differs from it (e.g. right after torque on
    from a hand-placed pose) the difference is blended out over the move, so the first goal equals q0
    exactly (no jump). Every sample is checked here, before anything moves."""
    x0, y0, z0 = fk(*q0)[0]
    zs = surface_z(*base_to_paper(x0, y0)[:2])                      # surface under the tip
    z_to = zs + h_to
    if abs(z_to - z0) < 0.1:
        return None
    try:
        q_ik0 = ik_lean(x0, y0, z0)
    except ValueError as e:
        raise AbortCheck(f"{what}: start tip has no IK solution: {e}")
    off = [a - b for a, b in zip(q0, q_ik0)]
    worst = max(abs(o) for o in off)
    if worst > P.MAX_RISE_BLEND:
        raise AbortCheck(f"{what}: pose is {worst:.1f} deg from the pen-vertical IK pose "
                         f"(limit {P.MAX_RISE_BLEND}); place the arm closer to pen-vertical first")

    def at_s(s):
        q = ik_lean(x0, y0, z0 + (z_to - z0) * s)
        return [a + (1 - s) * o for a, o in zip(q, off)]

    for s in np.linspace(0, 1, 41):
        try:
            check_angles(arm, at_s(s), f"{what} at {z0 + (z_to - z0) * s - zs:+.1f} mm")
        except ValueError as e:
            raise AbortCheck(f"{what}: {e}")
    end = list(ik_lean(x0, y0, z_to))

    def angles_at(t):
        if t >= T:
            return list(end)
        return at_s((1 - math.cos(math.pi * t / T)) / 2)
    return angles_at, end


def plan_rise(arm, q0):
    """Rise straight up to HOVER; None if the tip is already at/above HOVER (never moves down)."""
    if tip_paper(q0)[2] >= P.HOVER - 0.1:
        return None
    return plan_vertical(arm, q0, P.HOVER, P.RISE_TIME, "rise")


def check_path(arm, length, point_at, height):
    n_bad, first = 0, None
    for s in np.append(np.arange(0.0, length, 1.0), length):          # every 1 mm + the end
        X, Y = point_at(s)
        try:
            th = paper_ik(X, Y, height)
            check_angles(arm, th, "")
        except (ValueError, AbortCheck) as e:
            n_bad += 1
            first = first or f"paper ({X:.1f}, {Y:.1f}) at s={s:.0f} mm:{str(e).lstrip(':')}"
    if n_bad:
        raise AbortCheck(f"path has {n_bad} bad samples; first: {first}")


def check_lead_path(arm, lp):
    """Every 0.5 mm of the extended stroke (leads included), each at its own height."""
    n_bad, first = 0, None
    for s in np.append(np.arange(0.0, lp["length"], 0.5), lp["length"]):   # whole extended path
        X, Y, h = lp["xyh_at"](lp["xyh_at"].time_at_s(s))
        try:
            check_angles(arm, paper_ik(X, Y, h), "")
        except (ValueError, AbortCheck) as e:
            n_bad += 1
            first = first or f"({X:.1f}, {Y:.1f}) h {h:+.2f} at s={s:.1f} mm:{str(e).lstrip(':')}"
    if n_bad:
        raise AbortCheck(f"extended path (with leads) has {n_bad} bad samples; first: {first}")


# ---------------- rest pose, unpark, park ----------------
def rest_pose(arm):
    """Rest pose [yaw, shoulder, elbow, wrist] deg from config rest_pose_ticks (driver's ticks_to_deg)."""
    t = arm.cfg["rest_pose_ticks"]
    return [arm.ticks_to_deg(n, t[n]) for n in ORDER]


def home_hover():
    """home_hover paper point at HOVER, via IK."""
    X, Y = HOME_XY
    return paper_ik(X, Y, P.HOVER)


def at_rest(arm, q):
    return all(abs(a - r) <= P.REST_TOL for a, r in zip(q, rest_pose(arm)))


def surface_clamped(X, Y):
    """surface_z at (X, Y) clamped to the sheet (the table around the sheet is taken as level with its edge)."""
    return surface_z(min(max(X, 0.0), PAPER_LONG), min(max(Y, 0.0), PAPER_SHORT))


def clearance(q):
    """min height (mm) of the pen tip and the wrist axis above the surface. The surface is evaluated at
    the point's XY clamped to the sheet (the table around the sheet is taken as level with its edge)."""
    hs = []
    for p in (fk(*q)[0], wrist_axis(*q)):
        X, Y, _ = base_to_paper(*p)
        hs.append(p[2] - surface_z(min(max(X, 0.0), PAPER_LONG), min(max(Y, 0.0), PAPER_SHORT)))
    return min(hs)


def check_clear_move(arm, a, b, what):
    """Joint-space move a -> b: every one of CLEAR_SAMPLES + 1 samples inside the joint limits and with
    the pen tip and wrist axis at least CLEAR_MM above the surface. -> min clearance (mm)."""
    worst = None
    for s in np.linspace(0, 1, P.CLEAR_SAMPLES + 1):
        q = [x + (y - x) * s for x, y in zip(a, b)]
        check_angles(arm, q, f"{what} at {100 * s:.0f} %")
        c = clearance(q)
        if worst is None or c < worst[0]:
            worst = (c, s)
    if worst[0] < P.CLEAR_MM:
        raise AbortCheck(f"{what}: pen tip / wrist axis only {worst[0]:.1f} mm above the surface at "
                         f"{100 * worst[1]:.0f} % of the move (need CLEAR_MM = {P.CLEAR_MM} mm)")
    return worst[0]


def check_joint_move(arm, a, b, what, n=40):
    for s in np.linspace(0, 1, n + 1):
        check_angles(arm, [x + (y - x) * s for x, y in zip(a, b)], f"{what} at {100 * s:.0f} %")


SAFE_STEP_MM = 5                  # unpark / park: next safe height tried if a joint move dips too low
SAFE_TRIES = 7


def safe_heights():
    """Heights (mm above the surface) tried for the clearance-checked joint moves of unpark / park:
    HOVER if it is clearly above CLEAR_MM, else just above CLEAR_MM; then SAFE_STEP_MM higher each try."""
    h0 = max(P.HOVER, P.CLEAR_MM + 1.0)
    return [h0 + SAFE_STEP_MM * k for k in range(SAFE_TRIES)]


def _clear_to_xy(arm, a, X, Y, what, exact=None):
    """Joint move a -> pose above (X, Y): the lowest safe height whose move passes the clearance check.
    exact: the pose to use at HOVER itself (no FK -> IK round-off). -> (pose, height, min clearance);
    AbortCheck (last failure) if none passes."""
    err = None
    for h in safe_heights():
        try:
            q = list(exact) if (exact is not None and abs(h - P.HOVER) < 1e-9) else paper_ik(X, Y, h)
            return q, h, check_clear_move(arm, a, q, what)
        except (AbortCheck, ValueError) as e:
            err = e
    raise AbortCheck(f"{what}: no clear joint path at {safe_heights()[0]:g}..{safe_heights()[-1]:g} mm ({err})")


def shaped_move(q_from, q_to, lead, shoulder):
    """One joint move q_from -> q_to, u in [0, 1] -> angles. shoulder "first": the shoulder runs over the
    whole move, the other joints start after `lead` (unpark: the arm leaves the table before yaw / elbow
    / wrist speed up). shoulder "last": the other joints finish at 1 - lead, the shoulder at 1 (park).
    Every joint is cosine-eased over its own window."""
    def ease(x):
        x = min(max(x, 0.0), 1.0)
        return (1 - math.cos(math.pi * x)) / 2

    def at(u):
        out = []
        for j, (a, b) in enumerate(zip(q_from, q_to)):
            if j == 1 or lead <= 0:
                s = ease(u)
            elif shoulder == "first":
                s = ease((u - lead) / (1 - lead))
            else:
                s = ease(u / (1 - lead))
            out.append(a + (b - a) * s if u < 1 else b)
        return out
    return at


def check_shaped_move(arm, at, floor, what):
    """Every one of 2 * CLEAR_SAMPLES + 1 samples of at(u) inside the joint limits, pen tip and wrist axis
    >= min(CLEAR_MM, floor) above the surface (floor: the clearance at the rest-side end, so the move never
    goes lower than the arm already is there). -> min clearance (mm)."""
    need = min(P.CLEAR_MM, floor)
    worst = None
    for u in np.linspace(0, 1, 2 * P.CLEAR_SAMPLES + 1):
        q = at(u)
        check_angles(arm, q, f"{what} at {100 * u:.0f} %")
        c = clearance(q)
        if worst is None or c < worst[0]:
            worst = (c, u)
    if worst[0] < need - 1e-6:
        raise AbortCheck(f"{what}: pen tip / wrist axis only {worst[0]:.1f} mm above the surface at "
                         f"{100 * worst[1]:.0f} % of the move (need {need:.1f} mm)")
    return worst[0]


def _combined_to_xy(arm, q0, X, Y, what, exact=None):
    """Combined unpark move q0 -> above (X, Y) at the lowest safe height. -> (pose, h, clearance, at)."""
    err = None
    for h in safe_heights():
        try:
            q = list(exact) if (exact is not None and abs(h - P.HOVER) < 1e-9) else paper_ik(X, Y, h)
            at = shaped_move(q0, q, P.UNPARK_LEAD, "first")
            return q, h, check_shaped_move(arm, at, clearance(q0), what), at
        except (AbortCheck, ValueError) as e:
            err = e
    raise AbortCheck(f"{what}: no clear combined move at {safe_heights()[0]:g}..{safe_heights()[-1]:g} mm ({err})")


TIP_SAMPLES = 800                 # cartesian unpark / park: path samples (IK, limits, clearance)


def plan_tip_move(arm, q_from, q_to, rise, what):
    """Pen tip planned in space from FK(q_from) to FK(q_to), all joints together (IK at every step):
    XY in a straight line, the wrist joint linear from its start to its end angle (so it never goes past
    either end: no wrist-limit overshoot, and the pen tilt follows the arm), and the
    height above the surface (sheet-clamped, as in clearance()): from the rest-side end it first rises
    UNPARK_LIFT_MM above the rest height (lift-off margin for the shoulder lag) by UNPARK_RISE_FRAC of the
    path, then eases to the hover end's height by twice that (rise "early" = unpark; "late" = park,
    time-reversed). Timed as fast as
    JOINT_SPEED_MAX / JOINT_ACCEL_MAX and TRAVEL_SPEED / TRAVEL_ACCEL allow (rest to rest).
    Checked: every sample inside the joint limits, joint steps continuous (one IK branch, matching both end
    poses), pen tip and wrist axis never more than 1 mm below the lower of the two end clearances.
    -> {"at": angles_at(t), "T", "s_of": s(t), "clear", "peak_dps"}; AbortCheck if not possible."""
    p0, p1 = fk(*q_from)[0], fk(*q_to)[0]
    w0, w1 = q_from[3], q_to[3]

    def h_above(p):                               # tip height above the (sheet-clamped) surface under it
        X, Y, _ = base_to_paper(*p)
        return p[2] - surface_clamped(X, Y)
    h0, h1 = h_above(p0), h_above(p1)
    F = min(max(float(P.UNPARK_RISE_FRAC), 1e-3), 1.0)

    def ease(x):
        x = min(max(x, 0.0), 1.0)
        return (1 - math.cos(math.pi * x)) / 2

    F = min(F, 0.5)
    lift = max(float(P.UNPARK_LIFT_MM), 0.0)
    LU = 0.08 if lift > 0 else 0.0                # lift-off runs over 2 * LU of the path; XY starts at LU
    rest_first = rise == "early"
    pr, pf = (p0, p1) if rest_first else (p1, p0)  # rest-side / far (hover) end
    wr, wf = (w0, w1) if rest_first else (w1, w0)
    hr, hf = (h0, h1) if rest_first else (h1, h0)

    def q_at(u):
        """Unpark: vertical lift-off of `lift` mm at the rest point (only the arm rises: shoulder lag can't
        take the tip lower), then XY and wrist (eased in and out) to the far end, the height rising to h_top by F of
        that part and easing to the far end's height by 2F. Park: the same, time-reversed."""
        if u <= 0:
            return list(q_from)
        if u >= 1:
            return list(q_to)
        v = u if rest_first else 1.0 - u
        w = max(0.0, (v - LU) / (1 - LU))         # main part: XY / wrist start once half the lift is done
        m = ease(w) if LU > 0 else w              # (eased in: the direction turns smoothly, no corner)
        h_top = max(hr + lift, hf)
        h = (hr + lift * ease(v / (2 * LU)) if LU > 0 else hr) \
            + (h_top - hr - lift) * ease(w / F) + (hf - h_top) * ease((w - F) / F)
        x, y = pr[:2] + (pf[:2] - pr[:2]) * m
        X, Y, _ = base_to_paper(x, y)
        return list(ik_wrist(x, y, surface_clamped(X, Y) + h, wr + (wf - wr) * m, branch))

    try:
        branch = None                             # the elbow solution both end poses are on
        for br in (-1, 1):
            if all(max(abs(a - b) for a, b in zip(q_end, ik_wrist(*p, q_end[3], br))) < 0.05
                   for q_end, p in ((q_from, p0), (q_to, p1))):
                branch = br
                break
        if branch is None:
            raise AbortCheck(f"{what}: the two end poses are on different elbow solutions")
        u_grid = np.linspace(0.0, 1.0, TIP_SAMPLES + 1)
        Q = np.array([q_at(u) for u in u_grid])
    except ValueError as e:
        raise AbortCheck(f"{what}: {e}")
    if np.max(np.abs(np.diff(Q, axis=0))) > 5.0:
        raise AbortCheck(f"{what}: joint path jumps (IK branch change)")
    floor = min(clearance(q_from), clearance(q_to)) - 1.0
    worst = None
    for u, q in zip(u_grid, Q):
        check_angles(arm, q, f"{what} at {100 * u:.0f} %")
        c = clearance(q)
        if worst is None or c < worst[0]:
            worst = (c, u)
    if worst[0] < floor:
        raise AbortCheck(f"{what}: pen tip / wrist axis {worst[0]:.1f} mm above the surface at {100 * worst[1]:.0f} % "
                         f"(the ends are at {floor + 1:.1f} mm or more)")
    # timing along the joint-space arc length sigma (deg): q' = dq/dsigma, q'' = d2q/dsigma2. The joint
    # acceleration is q' * sigma_dd + q'' * sigma_d^2, so half of JOINT_ACCEL_MAX goes to speeding up /
    # slowing down along the path and half to its curvature (corners force a slow-down, like LAT_ACCEL).
    step = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    sig = np.concatenate([[0.0], np.cumsum(np.maximum(step, 1e-9))])
    d1 = np.gradient(Q, sig, axis=0)
    d2 = np.gradient(d1, sig, axis=0)
    tips = np.array([fk(*q)[0] for q in Q])
    dp = np.linalg.norm(np.gradient(tips, sig, axis=0), axis=1)          # mm per deg of sigma
    dp2 = np.linalg.norm(np.gradient(np.gradient(tips, sig, axis=0), sig, axis=0), axis=1)
    eps = 1e-9
    q1 = np.max(np.abs(d1), axis=1)
    q2 = np.max(np.abs(d2), axis=1)
    a_half, at_half = 0.5 * P.JOINT_ACCEL_MAX, 0.5 * P.TRAVEL_ACCEL
    v_lim = np.minimum.reduce([P.JOINT_SPEED_MAX / np.maximum(q1, eps), P.TRAVEL_SPEED / np.maximum(dp, eps),
                               np.sqrt(a_half / np.maximum(q2, eps)), np.sqrt(at_half / np.maximum(dp2, eps))])
    a_lim = np.minimum(a_half / np.maximum(q1, eps), at_half / np.maximum(dp, eps))
    T, sig_of, v_of = limits_profile(sig, v_lim, a_lim)

    def s_of(t):                                  # time -> path fraction u
        return float(np.interp(sig_of(t), sig, u_grid))
    peak = float(max(q1[min(int(np.searchsorted(sig, sig_of(t))), TIP_SAMPLES)] * v_of(t)
                     for t in np.linspace(0, T, 101)))

    def at(t):
        return q_at(1.0 if t >= T else s_of(t))
    return {"at": at, "T": T, "s_of": s_of, "clear": worst[0], "peak_dps": peak}


def plan_unpark(arm, q0, target=None):
    """Staged unpark from q0 (at rest): a) shoulder alone +UNPARK_LIFT_DEG, b) clearance-checked joint
    move straight to above `target`'s XY (the test's first approach pose at HOVER) at the lowest safe
    height (HOVER when HOVER > CLEAR_MM), c) if that height is above HOVER, straight down to HOVER.
    If no safe height works, or there is no target, b) goes to home_hover instead (the test's approach
    continues from there). -> {"lifted", "route", "descend", "via", "clear", "safe_h"}; AbortCheck if no route."""
    def with_descent(q, h, c, via, combined=None):
        d = plan_vertical(arm, q, P.HOVER, P.RISE_TIME, "unpark c (descent to HOVER)") if h > P.HOVER + 0.1 else None
        return {"lifted": None if combined else lifted, "route": [q], "descend": d, "via": via, "clear": c,
                "safe_h": h, "combined": combined, "tip": None}
    lifted = None
    if P.UNPARK_MODE == "cartesian":              # pen tip planned in space, all joints together
        try:
            if target is not None:
                name, q1, what = "direct", list(target), "the first approach"
            else:
                name, q1, what = "home_hover", home_hover(), "home_hover"
            tm = plan_tip_move(arm, q0, q1, "early", f"unpark (cartesian, to {what})")
            return {"lifted": None, "route": [q1], "descend": None, "via": name, "clear": tm["clear"],
                    "safe_h": P.HOVER, "combined": None, "tip": tm}
        except (AbortCheck, ValueError) as e:
            print(f"  NOTE: cartesian unpark fails ({e}); trying the combined joint move")
    if P.UNPARK_MODE in ("cartesian", "combined"):   # one move, all joints, shoulder leading
        try:                                      # to the first approach, or home_hover if there is none
            if target is not None:
                name, xy, exact, what = "direct", tip_paper(target)[:2], target, "the first approach"
            else:
                name, xy, exact, what = "home_hover", HOME_XY, home_hover(), "home_hover"
            q, h, c, at = _combined_to_xy(arm, q0, *xy, f"unpark (combined, to {what})", exact)
            return with_descent(q, h, c, name, combined=at)
        except (AbortCheck, ValueError) as e:
            print(f"  NOTE: combined unpark fails ({e}); using the staged unpark")
    lifted = list(q0)
    lifted[1] += P.UNPARK_LIFT_DEG
    check_joint_move(arm, q0, lifted, "unpark a (shoulder lift)")
    if target is not None:
        X, Y, _ = tip_paper(target)
        try:
            return with_descent(*_clear_to_xy(arm, lifted, X, Y, "unpark b (direct to the first approach)",
                                              exact=target), "direct")
        except AbortCheck as e:
            print(f"  NOTE: direct unpark path fails ({e}); using the route through home_hover")
    try:
        home = home_hover()
    except ValueError as e:
        raise AbortCheck(f"home_hover {HOME_XY}: {e}")
    return with_descent(*_clear_to_xy(arm, lifted, *HOME_XY, "unpark b (to home_hover)", exact=home), "home_hover")


def plan_begin(arm, q0, need_rise, target=None):
    """How the test starts from q0: {"mode": "unpark" | "rise" | "none", "end": pose, "unpark": plan}.
    target: the test's first approach pose at HOVER (None for tests without one: hold, nudge)."""
    if at_rest(arm, q0):
        up = plan_unpark(arm, q0, target)
        to = "the first approach" if up["via"] == "direct" else f"home_hover {HOME_XY}"
        down = f" at {up['safe_h']:g} mm, then straight down to HOVER {P.HOVER:g} mm" if up["descend"] else ""
        if up["tip"]:
            how = (f"one cartesian move ({up['tip']['T']:.1f} s, all joints together, peak "
                   f"{up['tip']['peak_dps']:.0f} deg/s): pen tip straight to {to} at HOVER {P.HOVER:g} mm")
        elif up["combined"]:
            how = f"one combined move (all joints, shoulder leading by {P.UNPARK_LEAD:g}) to {to}"
        else:
            how = f"staged unpark (shoulder +{P.UNPARK_LIFT_DEG:g} deg, then straight to {to}"
        print(f"  Start: at rest -> {how}{down}; min clearance {up['clear']:.1f} mm"
              + ("" if (up["combined"] or up["tip"]) else ")"))
        end = up["descend"][1] if up["descend"] else up["route"][-1]
        return {"mode": "unpark", "end": end, "target": target, "via": up["via"], "descend": bool(up["descend"]),
                "combined": bool(up["combined"]), "tip_T": up["tip"]["T"] if up["tip"] else None}
    if need_rise:
        r = plan_rise(arm, q0)                      # aborts if not near pen-vertical
        print("  Start: " + ("Cartesian rise to HOVER" if r else "already at HOVER"))
        return {"mode": "rise", "end": r[1] if r else list(q0), "rise": r is not None}
    return {"mode": "none", "end": list(q0)}


def unpark(arm, report, target=None):
    """Run the staged unpark from last_cmd (re-planned and re-checked from the command)."""
    up = plan_unpark(arm, last_cmd, target)
    if up["tip"]:
        stream(arm, up["tip"]["at"], up["tip"]["T"], "unpark", report, record=True)
    elif up["combined"]:
        at, T = up["combined"], P.MOVE_TIME
        stream(arm, lambda t: at(t / T), T, "unpark", report, record=True)
    else:
        goto(arm, up["lifted"], P.UNPARK_LIFT_TIME, report, "unpark", record=True)
        for q in up["route"]:
            goto(arm, q, P.MOVE_TIME, report, "unpark", record=True)
    if up["descend"]:
        vertical(arm, P.HOVER, P.RISE_TIME, "unpark", report, record=True)


def goto_if_needed(arm, target, T, report, label, record=False):
    """goto, unless the command is already there (e.g. unpark went straight to this approach pose)."""
    if max(abs(a - b) for a, b in zip(last_cmd, target)) < 1e-6:
        print(f"[{label}] already there; skipped.")
        return
    goto(arm, target, T, report, label, record)


def plan_park(arm, q_end, quiet=False):
    """Park plan from q_end: rise straight up to the lowest safe height (HOVER when HOVER > CLEAR_MM;
    never moves down), clearance-checked joint move straight to "above rest" (rest pose, shoulder
    +UNPARK_LIFT_DEG); if no safe height works, via home_hover (old route). Then the shoulder alone
    down to park_shoulder_ticks. -> dict; AbortCheck if no route."""
    above = rest_pose(arm)
    above[1] += P.UNPARK_LIFT_DEG
    park_q = list(above)
    park_q[1] = arm.ticks_to_deg("shoulder", arm.cfg["park_shoulder_ticks"])
    check_joint_move(arm, above, park_q, "park c (shoulder lower)")
    h_now = tip_paper(q_end)[2]

    def rise_to(h):
        if h_now >= h - 0.1:
            return None, list(q_end)
        r = plan_vertical(arm, q_end, h, P.RISE_TIME, "rise")
        return r, (r[1] if r else list(q_end))
    err = None
    if P.UNPARK_MODE == "cartesian":              # rise to HOVER if below it, then the tip planned in space
        try:
            r, start = rise_to(P.HOVER)
            tm = plan_tip_move(arm, start, park_q, "late", "park (cartesian)")
            return {"rise": r, "route": [], "via": "cartesian", "clear": tm["clear"], "park_q": park_q,
                    "safe_h": P.HOVER, "combined": None, "tip": tm}
        except (AbortCheck, ValueError) as e:
            err = e
            if not quiet:
                print(f"  NOTE: cartesian park fails ({e}); trying the combined joint move")
    if P.UNPARK_MODE in ("cartesian", "combined"):   # one move, all joints, shoulder finishing last
        floor = clearance(park_q)
        for h in safe_heights():
            try:
                r, start = rise_to(h)
                at = shaped_move(start, park_q, P.UNPARK_LEAD, "last")
                c = check_shaped_move(arm, at, floor, "park (combined)")
                return {"rise": r, "route": [], "via": "combined", "clear": c, "park_q": park_q, "safe_h": h,
                        "combined": at}
            except (AbortCheck, ValueError) as e:
                err = e
        if not quiet:
            print(f"  NOTE: combined park fails ({err}); using the staged park")
    for h in safe_heights():
        try:
            r, start = rise_to(h)
            c = check_clear_move(arm, start, above, "park b (direct to above rest)")
            return {"rise": r, "route": [above], "via": "direct", "clear": c, "park_q": park_q, "safe_h": h}
        except (AbortCheck, ValueError) as e:
            err = e
    if not quiet:
        print(f"  NOTE: direct park path fails ({err}); using the route through home_hover")
    for h in safe_heights():
        try:
            r, start = rise_to(h)
            home = home_hover() if abs(h - P.HOVER) < 1e-9 else paper_ik(*HOME_XY, h)
            check_approach(arm, start, home, "park a (to home_hover)")
            c = check_clear_move(arm, home, above, "park b (home_hover -> above rest)")
            return {"rise": r, "route": [home, above], "via": "home_hover", "clear": c, "park_q": park_q,
                    "safe_h": h}
        except (AbortCheck, ValueError) as e:
            err = e
    raise AbortCheck(f"park: no clear route at {safe_heights()[0]:g}..{safe_heights()[-1]:g} mm ({err})")


def precheck_park(arm, q_end, what):
    """Pre-check (before torque on) of the park from the test's expected end pose. -> plan or None."""
    if not P.PARK_AT_END:
        return None
    try:
        p = plan_park(arm, q_end)
        route = {"combined": "one combined move to the park pose", "direct": "straight to above rest",
                 "cartesian": f"one cartesian move to the park pose ({p['tip']['T']:.1f} s)" if p.get("tip") else ""
                 }.get(p["via"], "home_hover -> above rest")
        rise = f"rise to {p['safe_h']:g} mm -> " if p["rise"] else ""
        print(f"  Park OK from {what}: {rise}{route} (min clearance "
              f"{p['clear']:.1f} mm)" + ("" if (p.get("combined") or p.get("tip")) else " -> lower shoulder")
              + f" -> shoulder at {arm.cfg['park_shoulder_ticks']} ticks")
        return p
    except (AbortCheck, ValueError) as e:
        print(f"  WARNING: parking will not be possible ({e}); the end falls back to hold + torque off")
        return None


PARK_ABORT_PRESSES = 3           # Ctrl+C presses within PARK_ABORT_WINDOW s that cancel a running park
PARK_ABORT_WINDOW = 2.0


class _ParkGuard:
    """While parking: Ctrl+C (SIGINT) and the play-button Stop (SIGTERM) are ignored with a note, so a
    stray press can't drop the arm; PARK_ABORT_PRESSES presses within PARK_ABORT_WINDOW s cancel the park."""
    def __enter__(self):
        self.presses = []
        self.old = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        for sig in self.old:
            signal.signal(sig, self._on_signal)
        return self

    def _on_signal(self, *_):
        now = time.monotonic()
        self.presses = [t for t in self.presses if now - t < PARK_ABORT_WINDOW] + [now]
        if len(self.presses) >= PARK_ABORT_PRESSES:
            raise KeyboardInterrupt
        print(f"\n(parking: Ctrl+C ignored; press it {PARK_ABORT_PRESSES} times within "
              f"{PARK_ABORT_WINDOW:g} s to cancel the park and drop torque after the 3 s warning)")

    def __exit__(self, *exc):
        for sig, h in self.old.items():
            signal.signal(sig, h)
        return False


def park(arm):
    """Park from last_cmd; True if parked and torque is off. Any failed check or move -> False
    (the caller then holds the last command and does the normal 3 s warning + torque off).
    Ctrl+C during the park is ignored (see _ParkGuard)."""
    report = Reporter()
    try:
        with _ParkGuard():
            arm.recover_bus()                   # Ctrl-C usually lands mid-read: clear the stuck busy flag
            p = plan_park(arm, last_cmd)
            park_q, r = p["park_q"], p["rise"]
            how = {"combined": "one combined move to the park pose",
                   "cartesian": "one cartesian move to the park pose",
                   "direct": "above rest -> lower shoulder"}.get(p["via"], "home_hover -> above rest -> lower shoulder")
            print("\nParking: " + ("rise -> " if r else "") + how + " -> torque off")
            if r:
                stream(arm, r[0], P.RISE_TIME, "park", report, record=True)
            if p.get("tip"):
                tm, F = p["tip"], P.UNPARK_RISE_FRAC

                def move(t):
                    u = tm["s_of"](t)
                    if u >= 1 - F:              # the descent onto the table: integrator off, offset faded out
                        comp.i_frozen = True
                        comp.i_scale = max(0.0, 1.0 - (u - (1 - F)) / F)
                    return tm["at"](t)
                stream(arm, move, tm["T"], "park", report, record=True)
            elif p.get("combined"):
                at, T = p["combined"], P.MOVE_TIME

                def move(t):
                    u = min(max(t / T, 0.0), 1.0)
                    if u >= 0.5:                # second half (onto the table): integrator off, its offset faded out
                        comp.i_frozen = True
                        comp.i_scale = 1.0 - (u - 0.5) / 0.5
                    return at(u)
                stream(arm, move, T, "park", report, record=True)
            else:
                for q in p["route"]:
                    goto(arm, q, P.MOVE_TIME, report, "park", record=True)
                # c: integrator off (no integration, its offset faded out during the move), shoulder alone
                comp.i_frozen = True
                start, T = list(last_cmd), P.UNPARK_LIFT_TIME

                def lower(t):
                    u = min(max(t / T, 0.0), 1.0)
                    comp.i_scale = 1.0 - u
                    s = (1 - math.cos(math.pi * u)) / 2 if t < T else 1.0
                    return [a + (b - a) * s for a, b in zip(start, park_q)]
                stream(arm, lower, T, "park", report, record=True)
            hold(arm, report, P.PARK_HOLD, record=True, label="park")
            arm.torque_off(warn=False)
            print("Parked; torque off.")
            return True
    except AbortCheck as e:
        print(f"PARK SKIPPED: {e}")
    except KeyboardInterrupt:
        print("Park cancelled (Ctrl+C x3)")
    except Exception as e:
        print(f"PARK FAILED: {e!r}")
    return False


# ---------------- camera pose (run_drawing USE_CAMERA_POSE, motion_tests "camera_pose") ----------------
CAMERA_YAW_TICKS = 2048           # yaw neutral (raw goal position)
CAMERA_CLEAR_MM = 10              # the pen tip stays at least this far above the surface on the way there
CAMERA_PATH_SAMPLES = 50          # FK samples along the straight joint-space path (>= 20)
CAMERA_RISE_STEP = 5              # mm: rise heights tried (above CAMERA_CLEAR_MM) if the direct path is too low
CAMERA_RISE_TRIES = 8


def camera_pose_q(arm, pose_ticks):
    """Camera pose from raw goal ticks {"shoulder": t, "elbow": t} (yaw at CAMERA_YAW_TICKS) with the driver's
    ticks_to_deg (same offsets and signs as every other goal). Wrist: pen perpendicular to the page, the
    drawing rule th4 = -(th2 + th3), from those shoulder / elbow angles.
    -> (q [yaw, shoulder, elbow, wrist] deg, {joint: goal ticks}); the shoulder ticks go to all its IDs."""
    q = [arm.ticks_to_deg("yaw", CAMERA_YAW_TICKS),
         arm.ticks_to_deg("shoulder", pose_ticks["shoulder"]),
         arm.ticks_to_deg("elbow", pose_ticks["elbow"])]
    q.append(-(q[1] + q[2]))
    ticks = {n: arm.deg_to_ticks(n, a) for n, a in zip(ORDER, q)}
    for n, want in (("yaw", CAMERA_YAW_TICKS), ("shoulder", pose_ticks["shoulder"]), ("elbow", pose_ticks["elbow"])):
        if ticks[n] != int(want):
            raise AbortCheck(f"camera pose: {n} {want} ticks -> {q[ORDER.index(n)]:.4f} deg -> {ticks[n]} ticks "
                             f"(conversion does not round-trip)")
    return q, ticks


def comp_max_offset(arm, joint):
    """Largest compensation offset (deg) send() can add to a goal held at (or arriving at) a pose: friction
    feedforward at full strength (tanh -> 1 at any speed above v0_dps) plus the integrator at its clamp.
    The velocity term is left out (the move ends at rest)."""
    if not P.COMP:
        return 0.0
    j = arm.joints[joint]
    fric = pct_to_deg(j["friction_pct"], j["p_gain"]) * P.FRIC_SCALE if P.USE_FF_FRIC else 0.0
    i_max = j["i_clamp_ticks"] * 360.0 / 4096 if P.USE_I else 0.0
    return fric + i_max


def camera_limits(arm, q, ticks):
    """Print every software limit next to the camera pose (and its compensation room); AbortCheck naming the
    limit, its file and the overshoot if any of them blocks the pose. Never widens or clamps anything.
    -> list of warnings (compensation offsets the driver could clamp; the commanded pose itself is unchanged)."""
    blocks, warns = [], []
    print("  Camera pose limits (pose value vs every software limit on the path to the servos):")
    for n, a in zip(ORDER, q):
        j = arm.joints[n]
        lo, hi = float(j["min_deg"]), float(j["max_deg"])
        m = min(a - lo, hi - a)
        room = [(m, f"config.yaml joints.{n} [{lo:g}, {hi:g}]")]     # (deg left for compensation, which limit)
        line = (f"    {n:8} {a:+8.3f} deg = {ticks[n]:4d} ticks | config.yaml joints.{n} min_deg/max_deg "
                f"[{lo:g}, {hi:g}] (driver check_goal): margin {a - lo:.2f} / {hi - a:.2f} deg")
        if a < lo or a > hi:
            blocks.append(f"{n} {a:.3f} deg is {lo - a if a < lo else a - hi:.3f} deg "
                          f"{'below min_deg' if a < lo else 'above max_deg'} {lo if a < lo else hi:g} in config.yaml "
                          f"joints.{n} (robot/driver.py Arm.check_goal refuses the goal)")
        regs = getattr(arm, "reg_limits", None)
        if regs:
            for i in j["ids"]:
                rlo, rhi = regs[i]
                line += f"\n             ID{i} limit registers [{rlo}, {rhi}] ticks: margin {ticks[n] - rlo} / {rhi - ticks[n]} ticks"
                room.append((min(ticks[n] - rlo, rhi - ticks[n]) * 360.0 / 4096,
                             f"ID{i}'s position limit registers [{rlo}, {rhi}] ticks (servo EEPROM)"))
                if not rlo <= ticks[n] <= rhi:
                    blocks.append(f"{n} {ticks[n]} ticks is outside ID{i}'s position limit registers [{rlo}, {rhi}] "
                                  f"by {rlo - ticks[n] if ticks[n] < rlo else ticks[n] - rhi} ticks (servo EEPROM, "
                                  f"checked by robot/driver.py Arm.check_goal)")
        else:
            line += "\n             servo limit registers: not read (offline)"
        off = comp_max_offset(arm, n)
        if off > 0:
            line += f"\n             compensation offset up to {off:.2f} deg (friction + integrator clamp)"
            for r, which in room:
                if off > r:
                    warns.append(f"{n}: robot/driver.py Arm.write_deg clamps goal + compensation offset to {which}; "
                                 f"the pose is {r:.2f} deg inside it, the offset can reach {off:.2f} deg -> the SENT goal "
                                 f"can be clamped by up to {off - r:.2f} deg toward the limit side (the commanded pose "
                                 f"itself is unchanged; widening that limit by {off - r:.2f} deg removes it)")
        print(line)
    print("    (not applied to this move: PEN_LEAN_MAX / WRIST_RANGE (IK only), torque_on's +-1 deg start check)")
    if blocks:
        raise AbortCheck("camera pose blocked by a software limit (nothing changed):\n    " + "\n    ".join(blocks))
    for w in warns:
        print(f"  WARNING camera pose: {w}")
    return warns


def _tip_height(q):
    """Pen tip height (mm) above the surface under it (sheet-clamped, as clearance())."""
    p = fk(*q)[0]
    X, Y, _ = base_to_paper(*p)
    return p[2] - surface_clamped(X, Y)


def check_camera_path(arm, a, b, what):
    """Straight joint-space path a -> b (what goto() streams): CAMERA_PATH_SAMPLES + 1 samples inside the
    joint limits, FK pen tip >= CAMERA_CLEAR_MM above the surface. -> (lowest tip height, at fraction)."""
    worst = None
    for s in np.linspace(0, 1, max(CAMERA_PATH_SAMPLES, 20) + 1):
        q = [x + (y - x) * s for x, y in zip(a, b)]
        check_angles(arm, q, f"{what} at {100 * s:.0f} %")
        h = _tip_height(q)
        if worst is None or h < worst[0]:
            worst = (h, s)
    if worst[0] < CAMERA_CLEAR_MM:
        raise AbortCheck(f"{what}: pen tip {worst[0]:.1f} mm above the surface at {100 * worst[1]:.0f} % "
                         f"(need {CAMERA_CLEAR_MM} mm)")
    return worst


def plan_camera(arm, q_hover, pose_ticks, quiet=False):
    """Camera pose plan from q_hover (the pose at HOVER after the last stroke). Limits checked and printed
    (camera_limits); then the straight joint-space path q_hover -> camera pose is FK-checked (>= 20
    samples, pen tip >= CAMERA_CLEAR_MM above the surface). If it fails: go up first (vertical Cartesian
    rise, RISE_TIME) to the lowest of CAMERA_CLEAR_MM + 5, + 10, ... whose path passes, then over.
    The way back is the same path reversed. -> dict; AbortCheck if nothing passes."""
    q_cam, ticks = camera_pose_q(arm, pose_ticks)
    if not quiet:
        tip = fk(*q_cam)[0]
        X, Y, _ = base_to_paper(*tip)
        print(f"  Camera pose: " + "  ".join(f"{n} {a:+.3f}" for n, a in zip(ORDER, q_cam)) + " deg")
        print(f"    raw goal ticks: " + "  ".join(f"ID{i} {ticks[n]}" for n in ORDER for i in arm.joints[n]["ids"])
              + "  (shoulder: one goal to all its IDs, as every move)")
        print(f"    FK pen tip: base ({tip[0]:.1f}, {tip[1]:.1f}, {tip[2]:.1f}) mm = paper ({X:.1f}, {Y:.1f}), "
              f"{_tip_height(q_cam):.1f} mm above the surface; pen tilt {q_cam[1] + q_cam[2] + q_cam[3]:+.3f} deg")
        warns = camera_limits(arm, q_cam, ticks)
    else:
        warns = []
        check_angles(arm, q_cam, "camera pose")
    err = None
    try:
        low = check_camera_path(arm, q_hover, q_cam, "camera move (direct)")
        out = {"q": q_cam, "ticks": ticks, "rise": None, "up": list(q_hover), "low": low, "warns": warns}
    except AbortCheck as e:
        err, out = e, None
        h0 = max(P.HOVER, CAMERA_CLEAR_MM)
        for k in range(1, CAMERA_RISE_TRIES + 1):
            h = h0 + CAMERA_RISE_STEP * k
            try:
                r = plan_vertical(arm, q_hover, h, P.RISE_TIME, f"camera rise to {h:g} mm")
                up = r[1] if r else list(q_hover)
                low = check_camera_path(arm, up, q_cam, f"camera move from {h:g} mm")
                out = {"q": q_cam, "ticks": ticks, "rise": r, "rise_h": h, "up": up, "low": low, "warns": warns}
                break
            except (AbortCheck, ValueError) as e2:
                err = e2
    if out is None:
        raise AbortCheck(f"camera move: no path keeps the pen tip {CAMERA_CLEAR_MM} mm above the surface ({err})")
    if not quiet:
        how = "direct joint move" if out["rise"] is None else \
            f"direct path too low ({err}); rise straight up to {out['rise_h']:g} mm first, then the joint move"
        print(f"    route: {how}; lowest pen tip on the joint move {out['low'][0]:.1f} mm "
              f"(at {100 * out['low'][1]:.0f} %); back the same way")
    return out


def camera_pose(arm, report, pose_ticks, hold_s):
    """Run the camera pose from last_cmd (re-planned and re-checked from the command): rise to HOVER if below,
    rise further if planned, joint move (goto, MOVE_TIME) to the pose, hold hold_s, back the same way.
    The caller parks afterwards as usual."""
    vertical(arm, P.HOVER, P.RISE_TIME, "camera", report, rise_only=True, record=True)
    cp = plan_camera(arm, last_cmd, pose_ticks, quiet=True)
    if cp["rise"]:
        stream(arm, cp["rise"][0], P.RISE_TIME, "camera", report, record=True)
    up = list(last_cmd)
    print(f"[camera] moving to the camera pose ({P.MOVE_TIME:g} s)")
    goto(arm, cp["q"], P.MOVE_TIME, report, "camera", record=True)
    print(f"[camera] holding {hold_s:g} s")
    hold(arm, report, hold_s, record=True, label="camera")
    print("[camera] back")
    goto(arm, up, P.MOVE_TIME, report, "camera", record=True)


def run_safely(arm, body):
    """body(arm) with the standard ending: on normal end, Ctrl+C or a safe error, park (PARK_AT_END);
    bus / port errors or a failed park -> hold the last command (the 3 s warning + torque off follow
    when the caller leaves `with Arm()`)."""
    want_park = True
    try:
        body(arm)
    except AbortCheck as e:
        print(f"\nABORTED: {e}")
    except KeyboardInterrupt:
        print("\nCtrl+C")
    except Exception as e:
        print(f"\nERROR: {e!r}")
        want_park = not isinstance(e, (ArmError, OSError))     # bus / port trouble: don't move
    finally:
        if arm.torque_is_on and P.PARK_AT_END and want_park and last_cmd is not None:
            park(arm)                                          # torque off on success
        if arm.torque_is_on:
            try:
                arm.hold_command()                    # re-send the last COMMANDED goal
                print("Holding last commanded position.")
            except Exception as e:
                print(f"(could not re-send hold goal: {e})")


# ---------------- streaming ----------------
class Reporter:
    def __init__(self):
        self.t_last = time.monotonic()
        self.loops = 0

    def __call__(self, cmd, meas, label):
        self.loops += 1
        now = time.monotonic()
        if now - self.t_last < P.REPORT_PERIOD:
            return
        hz = self.loops / (now - self.t_last)
        self.t_last, self.loops = now, 0
        pc = tip_paper(cmd)
        pm = tip_paper(meas)
        err = math.dist(pc, pm)
        print(f"[{label:>8}] {hz:5.1f} Hz | cmd " + " ".join(f"{a:+7.2f}" for a in cmd)
              + " | meas " + " ".join(f"{a:+7.2f}" for a in meas))
        print(f"{'':11}tip cmd X {pc[0]:7.1f} Y {pc[1]:7.1f} h {pc[2]:6.1f} | "
              f"meas X {pm[0]:7.1f} Y {pm[1]:7.1f} h {pm[2]:6.1f} | diff {err:5.2f} mm")


def measured(arm, state=None):
    """Measured joint angles: for printing and diagnostics ONLY, never fed back into commands.
    Pass a read_state() result to reuse it instead of reading the bus again."""
    d = arm.read_deg(arm.state_ticks(state) if state else None)
    return [d[n] for n in ORDER]


LOG_IDS = []                      # servo IDs logged per row (set in start_motion(); includes ID3)


# Commanded joint angles [yaw, shoulder, elbow, wrist]. Set from the measurement exactly once,
# at torque on (the pose torque_on() holds); after that only changed by sending goals.
last_cmd = None


ZERO_V = [0.0] * 4
comp = None                       # Compensator (built at torque on; terms computed even when COMP is off)
prev_cmd = prev_meas = None       # last_cmd and the shoulder-averaged measurement at the previous read
_last_step_t = None               # time of the previous compensator step (dt is measured, not assumed)
last_v = list(ZERO_V)             # commanded joint velocity of the last step (deg/s)
last_terms = None                 # {joint: {ff_fric, ff_vel, i_term, err_deg}} of the last step
last_offsets = {n: 0.0 for n in ORDER}
last_sent = None                  # [deg] actually sent (with offsets, after clamping)
ONES = [1.0] * 4
fric_fade = list(ONES)            # reversal fade per joint for the NEXT compensator step (set by stream())
last_fade = list(ONES)            # fade used by the last step (logged)
FADE_DT = 0.004                   # s, planned-velocity sample step for the reversal search
last_reversals = None             # {joint: [times]} of the last streamed segment (USE_FRIC_FADE)


def comp_step(v):
    """One compensator update: err = (command in force at the previous read) - (that read)."""
    global _last_step_t, last_v, last_terms, last_offsets, last_fade
    now = time.monotonic()
    dt = 0.0 if _last_step_t is None else now - _last_step_t
    _last_step_t = now
    c = prev_cmd if prev_meas is not None else last_cmd
    m = prev_meas if prev_meas is not None else last_cmd      # no read yet -> zero error
    gain = {n: f * P.FRIC_SCALE for n, f in zip(ORDER, fric_fade)}   # FRIC_SCALE 1 + fade 1 = unchanged
    last_offsets, last_terms = comp.step(dict(zip(ORDER, c)), dict(zip(ORDER, v)), dict(zip(ORDER, m)), dt,
                                         fric_gain=gain)
    last_v = list(v)
    last_fade = list(fric_fade)


def comp_reset():
    """At every torque_on: zero the integrator and forget the previous read."""
    global prev_cmd, prev_meas, _last_step_t, last_v, last_terms, last_sent
    comp.reset()
    prev_cmd = prev_meas = _last_step_t = last_terms = None
    last_v = list(ZERO_V)
    last_sent = list(last_cmd)


def send(arm, cmd, v=None):
    """The ONLY place goals go out. cmd = ideal joint angles; v = commanded joint velocity (deg/s).
    With COMP the compensator offset is added (clamped in the driver); last_cmd stays the ideal cmd."""
    global last_cmd, last_sent
    comp_step(ZERO_V if v is None else v)
    sent = arm.write_deg(dict(zip(ORDER, cmd)), last_offsets if P.COMP else None)
    last_cmd = list(cmd)
    last_sent = [sent[n] for n in ORDER]


# ---------------- logging ----------------
path_log = []                     # rows recorded (record=True loops, LOG = True)
LOG_T0 = None                     # t_s = 0 at the first recorded row
samples = []                      # (time, read_state()) for every recorded loop (KEEP_SAMPLES), nudge stats
GAINS = {}                        # {id: (p, i, d)} read back after torque on, for the log name
GAIN_IDS = []                     # ids per joint in ORDER (set in start_motion())
LOG_EXTRA_COLS = []               # extra columns appended to every row (e.g. ["stroke"] in run_drawing)
log_extra = []                    # their current values (the caller updates them as it goes)

LOG_JOINT_COLS = ["v_cmd_dps", "ff_fric_deg", "ff_vel_deg", "i_term_deg", "offset_deg",
                  "goal_sent_deg", "err_deg"]
HEADER_INFO = {}                  # gains, PWM limits, compensation values (filled in start_motion())


def tag(v):
    return f"{v:g}".replace(".", "p").replace("-", "m")


def gain_tag(only_joint=None):
    """Gains read back from the servos (first ID of each joint).
    only_joint (1-4): only that joint -> p3600_d0 (nudge).
    else: p850_d0 if every joint matches, else per joint -> yaw-p850-d0_sh-p3600-d0_..."""
    if not GAINS:
        return "pNA_dNA"
    g = [GAINS[ids[0]] for ids in GAIN_IDS]                      # (p, i, d) per joint in ORDER
    if only_joint:
        p, _, d = g[only_joint - 1]
        return f"p{p}_d{d}"
    if len({(p, d) for p, _, d in g}) == 1:
        return f"p{g[0][0]}_d{g[0][2]}"
    short = {"yaw": "yaw", "shoulder": "sh", "elbow": "el", "wrist": "wr"}
    return "_".join(f"{short[n]}-p{p}-d{d}" for n, (p, _, d) in zip(ORDER, g))


def flag_tag():
    return "".join(f"_{k}{int(v)}" for k, v in (("fric", P.USE_FF_FRIC), ("vel", P.USE_FF_VEL), ("i", P.USE_I),
                                                ("ramp", P.USE_RAMPS), ("settle", P.USE_SETTLE), ("lead", P.USE_LEAD)))[1:] \
        + f"_lat{tag(P.LAT_ACCEL)}" \
        + (f"_li{tag(P.LEAD_IN_MM)}_lo{tag(P.LEAD_OUT_MM)}" if P.USE_LEAD else "") \
        + (f"_fade1-{tag(P.FRIC_FADE_S)}" if P.USE_FRIC_FADE else "_fade0") + f"_fsc{tag(P.FRIC_SCALE)}" \
        + (f"_cs{tag(P.CORNER_DEV_MM)}-{tag(P.STOP_DEG)}" if P.USE_CORNER_SPEED else f"_cd{tag(P.CORNER_DEG)}")


def header_line(extra=""):
    """First line of the CSV ('#' comment): flags, settings, gains, PWM limits, compensation values."""
    flags = (f"USE_FF_FRIC={int(P.USE_FF_FRIC)} USE_FF_VEL={int(P.USE_FF_VEL)} USE_I={int(P.USE_I)} "
             f"USE_RAMPS={int(P.USE_RAMPS)} USE_SETTLE={int(P.USE_SETTLE)} USE_LEAD={int(P.USE_LEAD)} "
             f"LEAD_IN_MM={P.LEAD_IN_MM} LEAD_OUT_MM={P.LEAD_OUT_MM} LEAD_DZ={P.LEAD_DZ} LAT_ACCEL={P.LAT_ACCEL} "
             f"USE_FRIC_FADE={int(P.USE_FRIC_FADE)} FRIC_FADE_S={P.FRIC_FADE_S} FRIC_SCALE={P.FRIC_SCALE}")
    sets = (f"TEST={RUN_NAME} SPEED={P.SPEED} ACCEL={P.ACCEL} CORNER_DEG={P.CORNER_DEG} "
            f"USE_CORNER_SPEED={int(P.USE_CORNER_SPEED)} CORNER_DEV_MM={P.CORNER_DEV_MM} STOP_DEG={P.STOP_DEG} SETTLE_MM={P.SETTLE_MM} "
            f"SETTLE_TIMEOUT={P.SETTLE_TIMEOUT} TRACE_HEIGHT={P.TRACE_HEIGHT} SMOOTH_MS={P.SMOOTH_MS} SEG_MM={P.SEG_MM}"
            + extra)
    model, c = surface_coeffs()
    parts = ([flags, sets] + [f"{k}: {v}" for k, v in HEADER_INFO.items()]
             + [f"surface: {model} coeffs {' '.join(f'{v:.8g}' for v in c)}",
                "params: " + P.header(),
                "overrides: " + (" ".join(f"{k}={v}" for k, v in P.overrides.items()) or "none")])
    return "# " + " | ".join(parts).replace(",", ";")


def log_columns():
    return (["t_s"] + [f"cmd_{n}_deg" for n in ORDER] + [f"meas_{n}_deg" for n in ORDER]
            + ["cmd_tip_X_mm", "cmd_tip_Y_mm", "meas_tip_X_mm", "meas_tip_Y_mm"]
            + ["cmd_tip_h_mm", "meas_tip_h_mm", "h_err_mm", "xy_err_mm"]
            + [f"id{i}_{k}" for i in LOG_IDS for k in ("load_pct", "pwm_pct", "vel_raw")]
            + ["d_id2_id3_ticks", "phase"]
            + [f"{n}_{k}" for n in ORDER for k in LOG_JOINT_COLS]
            + ["cmd_tip_speed_mm_s"]
            + [f"{n}_fric_fade" for n in ORDER]
            + list(LOG_EXTRA_COLS))


def save_log(name, header_extra=""):
    """Write path_log to data/<name> (header line + columns). -> path, or None if nothing recorded."""
    if not path_log:
        return None
    import csv
    out = ROOT / "data" / name
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        f.write(header_line(header_extra) + "\n")
        w = csv.writer(f)
        w.writerow(log_columns())
        w.writerows(path_log)
    return out


def observe(arm, t, label, report, record):
    """Read + report (+ log) once; used every loop by streaming, segment and hold phases.
    Returns the measured angles (first ID per joint, diagnostics only)."""
    global LOG_T0, prev_cmd, prev_meas
    state = arm.read_state()                                      # one sync read: pos, vel, load, PWM
    now = time.monotonic()
    meas = measured(arm, state)
    avg = arm.state_deg_avg(state)                                # shoulder = mean of ID2 and ID3
    prev_cmd, prev_meas = list(last_cmd), [avg[n] for n in ORDER] # used by the NEXT compensator step
    report(last_cmd, meas, label)
    if record and KEEP_SAMPLES:
        samples.append((now, state))
    if record and P.LOG:
        if LOG_T0 is None:
            LOG_T0 = now
        t = now - LOG_T0                                          # one time base across all phases
        Xc, Yc, h_cmd = tip_paper(last_cmd)                       # paper frame + height above paper
        Xm, Ym, h_meas = tip_paper(meas)
        path_log.append([round(t, 4)] + [round(a, 3) for a in last_cmd + meas]
                        + [round(v, 3) for v in (Xc, Yc, Xm, Ym)]
                        + [round(h_cmd, 3), round(h_meas, 3), round(h_meas - h_cmd, 3),
                           round(math.hypot(Xm - Xc, Ym - Yc), 3)]
                        + [v for i in LOG_IDS for v in (round(state[i]["load_pct"], 1),
                                                        round(state[i]["pwm_pct"], 2), state[i]["vel"])]
                        + [state[2]["pos"] - state[3]["pos"], label]
                        + [round(x, 4) for k, n in enumerate(ORDER) for x in (
                            last_v[k],
                            last_terms[n]["ff_fric"] if last_terms else 0.0,
                            last_terms[n]["ff_vel"] if last_terms else 0.0,
                            last_terms[n]["i_term"] if last_terms else 0.0,
                            last_offsets[n] if P.COMP else 0.0,
                            last_sent[k],
                            last_terms[n]["err_deg"] if last_terms else 0.0)]
                        + [round(cmd_tip_speed(), 3)]
                        + [round(f, 3) for f in last_fade]
                        + list(log_extra))
    return meas


def cmd_tip_speed(h=1e-3):
    """Commanded tip speed (mm/s, 3D) from the commanded joint velocity last_v at last_cmd."""
    if not any(last_v):
        return 0.0
    a = fk(*[q - v * h for q, v in zip(last_cmd, last_v)])[0]
    b = fk(*[q + v * h for q, v in zip(last_cmd, last_v)])[0]
    return math.dist(a, b) / (2 * h)


def pace(loop_start):
    time.sleep(max(0.0, 1.0 / P.MAX_LOOP_HZ - (time.monotonic() - loop_start)))


def cmd_velocity(angles_at, t, T):
    """Commanded joint velocity (deg/s) from the trajectory itself: central difference with
    h = VEL_H, t +- h clamped to [0, T] (divided by the clamped span). 0 once t >= T (command stopped)."""
    if t >= T:
        return list(ZERO_V)
    lo, hi = max(0.0, t - VEL_H), min(T, t + VEL_H)
    a, b = angles_at(lo), angles_at(hi)
    return [(y - x) / (hi - lo) for x, y in zip(a, b)]


def plan_fade(angles_at, T):
    """USE_FRIC_FADE: every joint's reversal times over this planned segment, from the commanded velocity
    (cmd_velocity, as streamed) sampled every FADE_DT s. -> {joint: sorted times}, or None when off."""
    if not P.USE_FRIC_FADE:
        return None
    n = max(1, int(math.ceil(T / FADE_DT)))
    ts = [T * k / n for k in range(n)] + [T]                  # cmd_velocity is 0 at T (command stopped)
    vs = [cmd_velocity(angles_at, t, T) for t in ts]
    return {name: find_reversals(ts, [v[k] for v in vs], P.REV_MIN_DPS, P.FRIC_FADE_S)
            for k, name in enumerate(ORDER)}


def reversal_line(revs):
    return "  ".join(f"{n} {len(revs[n])}" for n in ORDER)


_PLAN = object()


def stream(arm, angles_at, T, label, report, record=False, revs=_PLAN):
    """Send angles_at(t) for t in [0, T] every loop; last_cmd follows every goal sent.
    USE_FRIC_FADE: the reversals of this segment are found first (or passed in as revs, planned
    earlier from the same angles_at / T), and each step's friction term is faded around them."""
    global fric_fade, last_reversals
    if revs is _PLAN:
        revs = plan_fade(angles_at, T)
    last_reversals = revs
    t0 = time.monotonic()
    try:
        while True:
            loop_start = time.monotonic()
            t = loop_start - t0
            tc = min(t, T)
            if revs is not None:
                fric_fade = [fade_at(tc, revs[n], P.FRIC_FADE_S) for n in ORDER]
            send(arm, angles_at(tc), cmd_velocity(angles_at, t, T))
            observe(arm, t, label(tc) if callable(label) else label, report, record)
            if t >= T:
                return
            pace(loop_start)
    finally:
        fric_fade = list(ONES)


def goto(arm, target, T, report, label="goto", record=False):
    """Cosine-eased joint move from the last COMMANDED pose (not a fresh measurement) to target."""
    start = list(last_cmd)
    target = list(target)

    def at(t):
        if t >= T:
            return list(target)                   # exact endpoint (no float round-off)
        s = (1 - math.cos(math.pi * t / T)) / 2
        return [a + (b - a) * s for a, b in zip(start, target)]
    stream(arm, at, T, label, report, record)


def hold_step(arm):
    """Hold last_cmd for one loop. COMP: re-send it with the current offset (integrator keeps
    running, v = 0). Otherwise nothing is sent (terms are still updated for the log)."""
    if P.COMP:
        send(arm, last_cmd, ZERO_V)
    else:
        comp_step(ZERO_V)


def hold(arm, report, seconds=None, record=False, label="hold"):
    """Keep last_cmd as the goal; keep reporting. seconds=None -> until Ctrl+C."""
    t0 = time.monotonic()
    while seconds is None or time.monotonic() - t0 < seconds:
        loop_start = time.monotonic()
        hold_step(arm)
        observe(arm, loop_start - t0, label, report, record)
        pace(loop_start)


def settle(arm, report):
    """Keep commanding the last path point (v = 0, integrator running) until FK(measured) is within
    SETTLE_MM of the commanded tip in paper XY, or SETTLE_TIMEOUT passes. Logged as "settle"."""
    Xc, Yc, _ = tip_paper(last_cmd)
    t0 = time.monotonic()
    while True:
        loop_start = time.monotonic()
        hold_step(arm)
        meas = observe(arm, loop_start - t0, "settle", report, True)
        Xm, Ym, _ = tip_paper(meas)
        err = math.hypot(Xm - Xc, Ym - Yc)
        t = time.monotonic() - t0
        if err <= P.SETTLE_MM or t >= P.SETTLE_TIMEOUT:
            break
        pace(loop_start)
    how = "settled" if err <= P.SETTLE_MM else f"TIMEOUT ({P.SETTLE_TIMEOUT:g} s)"
    print(f"[  settle] {how} after {t:.3f} s, final xy error {err:.2f} mm")


def vertical(arm, h_to, T, label, report, rise_only=False, record=False):
    """Cartesian straight-up/down move from FK(last_cmd), re-planned and re-checked from the command."""
    plan = plan_rise(arm, last_cmd) if rise_only else plan_vertical(arm, last_cmd, h_to, T, label)
    if plan is None:
        print(f"[{label}] already at height; skipped.")
        return
    stream(arm, plan[0], T, label, report, record)


def lead_motion(lp):
    """USE_LEAD stroke -> (angles_at, T) of the extended stroke (lead_in -> path -> lead_out)."""
    f = lp["xyh_at"]
    return (lambda t: paper_ik(*f(t))), lp["T"]


def path_motion(length, point_at, height, points):
    """Streamed path without leads -> (angles_at, T)."""
    T, xy_at = path_timing(points, length, point_at)
    return (lambda t: paper_ik(*xy_at(t), height)), T


def trace_lead(arm, lp, report, pre=None):
    """USE_LEAD: stream the extended stroke (lead_in -> path -> lead_out), every point IK'd at its own
    height above the surface; logged with the phase of each sample. pre: (angles_at, T, revs) planned
    earlier (draw_stroke plans it before the descent)."""
    at, T, revs = pre or (*lead_motion(lp), _PLAN)
    stream(arm, at, T, lead_phase(lp), report, record=True, revs=revs)


def trace(arm, length, point_at, height, report, points, pre=None):
    """Follow the path (`points`, the polyline behind length / point_at) at SPEED; starts exactly
    where the descent left last_cmd. pre: as for trace_lead."""
    if P.SEG_MM <= 0:
        at, T, revs = pre or (*path_motion(length, point_at, height, points), _PLAN)
        stream(arm, at, T, "path", report, record=True, revs=revs)
        return
    n, seg, T, ms = segment_plan(length)
    print(f"[{RUN_NAME}] {n} segments of {seg:.2f} mm, {T * 1000:.0f} ms each "
          f"(profile {ms} ms / accel {round(0.2 * ms)} ms)")
    arm.set_profile(ms, round(0.2 * ms))
    try:
        t0 = time.monotonic()
        sent = -1
        while True:
            loop_start = time.monotonic()
            t = loop_start - t0
            k = min(int(t // T), n - 1)            # current segment
            if k > sent:                           # at the segment's start: send its END waypoint
                send(arm, paper_ik(*point_at((k + 1) * seg), height))
                sent = k
            observe(arm, t, "path", report, True)
            if t >= n * T:
                return
            pace(loop_start)
    finally:
        try:
            arm.set_profile(P.SMOOTH_MS, P.SMOOTH_MS // 4)   # restore the normal smoothing
        except Exception as e:
            print(f"(could not restore SMOOTH_MS profile: {e})")


# ---------------- strokes ----------------
def plan_stroke(points):
    """Stroke (list of paper XY) -> plan dict (no checks). Keys: points, kind ("line" | "dot"), length,
    point_at, lead (lead_plan or None), first_xy / last_xy (where the pen is at HOVER before / after),
    descend_h (height descended to), T (stroke time, leads included)."""
    pts = [tuple(float(v) for v in p) for p in points]
    distinct = [pts[0]] + [p for a, p in zip(pts, pts[1:]) if math.dist(a, p) > 1e-9]
    if len(distinct) < 2:
        return {"points": pts[:1], "kind": "dot", "length": 0.0, "point_at": lambda s: np.array(pts[0]),
                "lead": None, "first_xy": pts[0], "last_xy": pts[0], "descend_h": P.TRACE_HEIGHT,
                "T": P.DOT_HOLD}
    length, point_at = polyline(pts)
    sp = {"points": pts, "kind": "line", "length": length, "point_at": point_at, "lead": None}
    if P.USE_LEAD:
        lp = lead_plan(pts)
        sp.update(lead=lp, first_xy=tuple(lp["P3"][0][:2]), last_xy=tuple(lp["P3"][-1][:2]),
                  descend_h=P.TRACE_HEIGHT + P.LEAD_DZ, T=lp["T"])
    else:
        T = path_timing(pts, length, point_at)[0] if P.SEG_MM <= 0 else length / P.SPEED
        sp.update(first_xy=tuple(point_at(0.0)), last_xy=tuple(point_at(length)), descend_h=P.TRACE_HEIGHT, T=T)
    return sp


def check_stroke(arm, sp):
    """Pre-check one stroke from HOVER above first_xy back to HOVER above last_xy: every given point at
    TRACE_HEIGHT, the path every 1 mm (leads every 0.5 mm), the descent and the lift. AbortCheck if bad.
    -> (pose at HOVER before, pose at HOVER after)."""
    for k, (X, Y) in enumerate(sp["points"]):
        try:
            check_angles(arm, paper_ik(X, Y, P.TRACE_HEIGHT), f"point {k} ({X:.1f}, {Y:.1f})")
        except ValueError as e:
            raise AbortCheck(f"point {k} ({X:.1f}, {Y:.1f}): no IK solution: {e}")
    try:
        before = paper_ik(*sp["first_xy"], P.HOVER)
        after = paper_ik(*sp["last_xy"], P.HOVER)
    except ValueError as e:
        raise AbortCheck(f"stroke start / end at HOVER: {e}")
    plan_vertical(arm, before, sp["descend_h"], P.DESCEND_TIME, "descent")
    if sp["kind"] == "dot":
        end = paper_ik(*sp["points"][0], P.TRACE_HEIGHT)
    elif sp["lead"]:
        check_lead_path(arm, sp["lead"])
        Xe, Ye, he = sp["lead"]["P3"][-1]
        end = paper_ik(Xe, Ye, he)
    else:
        check_path(arm, sp["length"], sp["point_at"], P.TRACE_HEIGHT)
        end = paper_ik(*sp["point_at"](sp["length"]), P.TRACE_HEIGHT)
    plan_vertical(arm, end, P.HOVER, P.LIFT_TIME, "lift")
    return before, after


def draw_stroke(arm, sp, report, start="hover", end="hover"):
    """Descend, trace (lead-in -> path -> lead-out, or the path then settle), lift. Every phase is logged.
    start "hover": from HOVER above first_xy, descend. start "hop": from the previous piece's hop pose
    (LEAD_DZ above the trace height): leads -> straight line at that height to the lead-in start;
    no leads -> back down onto the path (HOP_MOVE_TIME).
    end "hover": lift to HOVER. end "hop": short lift to LEAD_DZ above the trace height (the lead-out
    already ends there), then HOP_PAUSE; the next piece starts with start="hop".
    start / end "arc" (leads with a lead-out only): the caller moves between strokes with arc_hop; the stroke
    starts at its lead-in start / stays at its lead-out end (no descent, no lift)."""
    if ("arc" in (start, end)) and not (sp["lead"] and rises_in_lead(sp)):
        raise AbortCheck("arc hop needs leads with LEAD_OUT_MM > 0")
    hop_h = P.TRACE_HEIGHT + P.LEAD_DZ
    pre = None                                    # the stroke's own motion + reversals, planned before it starts
    if sp["lead"] or (sp["kind"] != "dot" and P.SEG_MM <= 0):
        at, T = (lead_motion(sp["lead"]) if sp["lead"]
                 else path_motion(sp["length"], sp["point_at"], P.TRACE_HEIGHT, sp["points"]))
        pre = (at, T, plan_fade(at, T))
        if pre[2] is not None:
            print(f"[reversal] stroke reversals per joint: {reversal_line(pre[2])}")
    if start == "hop":
        if sp["lead"]:
            travel(arm, sp["first_xy"], report, label="hop", height=hop_h)
        else:
            vertical(arm, P.TRACE_HEIGHT, P.HOP_MOVE_TIME, "hop", report, record=True)
    if sp["lead"]:                                # lead-out replaces settle
        if start not in ("hop", "arc"):
            vertical(arm, hop_h, P.DESCEND_TIME, "descend", report, record=True)
        trace_lead(arm, sp["lead"], report, pre)
    elif sp["kind"] == "dot":
        if start != "hop":
            vertical(arm, P.TRACE_HEIGHT, P.DESCEND_TIME, "descend", report, record=True)
        hold(arm, report, P.DOT_HOLD, record=True, label="path")
    else:
        if start != "hop":
            vertical(arm, P.TRACE_HEIGHT, P.DESCEND_TIME, "descend", report, record=True)
        trace(arm, sp["length"], sp["point_at"], P.TRACE_HEIGHT, report, sp["points"], pre)
        if P.USE_SETTLE:
            settle(arm, report)
    if end == "hop":
        if not rises_in_lead(sp):                 # no leads, or LEAD_OUT_MM = 0: straight up to the hop height
            vertical(arm, hop_h, P.HOP_MOVE_TIME, "hop", report, record=True)
        hold(arm, report, P.HOP_PAUSE, record=True, label="hop")
    elif end != "arc":
        vertical(arm, P.HOVER, P.LIFT_TIME, "lift", report, record=True)


def split_stroke(points, max_mm):
    """Stroke longer than max_mm -> pieces of about equal length (consecutive pieces share the cut
    point, so drawing resumes exactly where it stopped). max_mm <= 0 or short stroke -> [points]."""
    pts = [tuple(float(v) for v in p) for p in points]
    if max_mm <= 0 or len(pts) < 2:
        return [pts]
    L = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
    n = math.ceil(L / max_mm - 1e-9)
    if n <= 1:
        return [pts]
    cuts = [L * k / n for k in range(1, n)]
    pieces, cur, s = [], [pts[0]], 0.0
    for a, b in zip(pts, pts[1:]):
        seg = math.dist(a, b)
        while cuts and seg > 0 and cuts[0] <= s + seg + 1e-12:
            u = (cuts.pop(0) - s) / seg
            c = (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
            if math.dist(c, cur[-1]) > 1e-9:
                cur.append(c)
            pieces.append(cur)
            cur = [c]
        if math.dist(b, cur[-1]) > 1e-9:
            cur.append(b)
        s += seg
    pieces.append(cur)
    return pieces


def check_hop(arm, sp_prev, sp_next):
    """Pre-check the hop between two pieces of a split stroke. -> its time (s, pause included)."""
    hop_h = P.TRACE_HEIGHT + P.LEAD_DZ
    if sp_next["lead"]:
        up = 0.0
        if not rises_in_lead(sp_prev):            # LEAD_OUT_MM = 0: straight up to the hop height first
            plan_vertical(arm, paper_ik(*sp_prev["last_xy"], P.TRACE_HEIGHT), hop_h, P.HOP_MOVE_TIME, "hop lift")
            up = P.HOP_MOVE_TIME
        return up + P.HOP_PAUSE + check_travel(arm, sp_prev["last_xy"], sp_next["first_xy"], "hop", height=hop_h)
    q = paper_ik(*sp_prev["last_xy"], P.TRACE_HEIGHT)
    plan = plan_vertical(arm, q, hop_h, P.HOP_MOVE_TIME, "hop lift")
    if plan:
        plan_vertical(arm, plan[1], P.TRACE_HEIGHT, P.HOP_MOVE_TIME, "hop descent")
    return 2 * P.HOP_MOVE_TIME + P.HOP_PAUSE


# ---------------- hover travel ----------------
def travel_law(xy_from, xy_to):
    """-> (T, xy_at(t)) for a straight line at HOVER, trapezoid at TRAVEL_SPEED / TRAVEL_ACCEL.
    (0, None) if the points coincide."""
    if math.dist(xy_from, xy_to) < 1e-6:
        return 0.0, None
    return time_law([xy_from, xy_to], P.TRAVEL_SPEED, P.TRAVEL_ACCEL, 180)


def check_travel(arm, xy_from, xy_to, what="travel", height=None):
    """Every 1 mm of the line at `height` (default HOVER) inside the joint limits. -> its time (s)."""
    height = P.HOVER if height is None else height
    T, f = travel_law(xy_from, xy_to)
    if not f:
        return 0.0
    L = math.dist(xy_from, xy_to)
    for s in np.append(np.arange(0.0, L, 1.0), L):
        X, Y = f(f.time_at_s(s))
        try:
            check_angles(arm, paper_ik(X, Y, height), f"{what} at ({X:.1f}, {Y:.1f})")
        except ValueError as e:
            raise AbortCheck(f"{what} at ({X:.1f}, {Y:.1f}): no IK solution: {e}")
    return T


def _min_jerk(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def arc_hop_law(xy_from, xy_to, h_end, h_peak, t_up, t_down):
    """Low hop between two nearby strokes, from the lead-out end to the next lead-in start (both at h_end): straight
    up to h_peak in t_up (XY still, so a pen still pressed in from the fast lead-out can't drag), across in a
    straight line at h_peak (travel_law: TRAVEL_SPEED / TRAVEL_ACCEL), straight down in t_down (XY still); every
    part starts and ends at rest (minimum jerk), so the pen doesn't bounce into the lead-in. -> (T, xyh_at(t))."""
    T_tr, f = travel_law(xy_from, xy_to)
    T = t_up + T_tr + t_down
    p0, p1 = np.array(xy_from, float), np.array(xy_to, float)
    dz = h_peak - h_end

    def at(t):
        t = min(max(t, 0.0), T)
        if t < t_up:
            return float(p0[0]), float(p0[1]), h_end + dz * _min_jerk(t / t_up)
        if t < t_up + T_tr:
            X, Y = f(t - t_up)
            return float(X), float(Y), h_peak
        return float(p1[0]), float(p1[1]), h_peak - dz * _min_jerk((t - t_up - T_tr) / t_down)
    return T, at


def check_arc_hop(arm, xy_from, xy_to, h_end, h_peak, t_up, t_down, what="hop"):
    """Every ~0.5 mm of a hop (and its rise / drop) inside the joint limits. -> its time (s)."""
    T, at = arc_hop_law(xy_from, xy_to, h_end, h_peak, t_up, t_down)
    for t in np.linspace(0.0, T, max(7, int(math.dist(xy_from, xy_to) / 0.5) + 2)):
        X, Y, h = at(t)
        try:
            check_angles(arm, paper_ik(X, Y, h), f"{what} at ({X:.1f}, {Y:.1f}, h {h:.2f})")
        except ValueError as e:
            raise AbortCheck(f"{what} at ({X:.1f}, {Y:.1f}): no IK solution: {e}")
    return T


def arc_hop(arm, xy_to, report, h_peak, t_up, t_down, label="hop"):
    """Hop (arc_hop_law) from the commanded tip (a lead-out end, LEAD_DZ above the trace height) to xy_to at
    the same height (the next lead-in start). IK every loop, logged; re-checked from the command."""
    h_end = P.TRACE_HEIGHT + P.LEAD_DZ
    X0, Y0, _ = tip_paper(last_cmd)
    check_arc_hop(arm, (X0, Y0), xy_to, h_end, h_peak, t_up, t_down, label)
    T, f = arc_hop_law((X0, Y0), xy_to, h_end, h_peak, t_up, t_down)
    q0 = list(last_cmd)
    off = [a - b for a, b in zip(q0, paper_ik(X0, Y0, h_end))]  # ~0 (last_cmd is the lead-out end); blended out

    def at(t):
        s = min(max(t / T, 0.0), 1.0) if T > 0 else 1.0
        q = paper_ik(*f(t))
        return q if t >= T else [a + (1 - s) * o for a, o in zip(q, off)]
    stream(arm, at, T, label, report, record=True)


def travel(arm, xy_to, report, label="travel", height=None):
    """Straight Cartesian line at `height` (default HOVER) from the commanded tip to xy_to (IK every
    loop, logged). For HOVER: starts by rising to HOVER if the commanded tip is below it."""
    if height is None:
        height = P.HOVER
        if tip_paper(last_cmd)[2] < P.HOVER - 0.1:
            vertical(arm, P.HOVER, P.RISE_TIME, "rise", report, rise_only=True, record=True)
    X0, Y0, _ = tip_paper(last_cmd)
    T, f = travel_law((X0, Y0), xy_to)
    if not f:
        return
    check_travel(arm, (X0, Y0), xy_to, label, height)         # re-checked from the command
    q0 = list(last_cmd)
    off = [a - b for a, b in zip(q0, paper_ik(X0, Y0, height))]  # ~0 (last_cmd is an IK pose); blended out

    def at(t):
        s = min(max(t / T, 0.0), 1.0) if T > 0 else 1.0
        q = paper_ik(*f(t), height)
        return q if t >= T else [a + (1 - s) * o for a, o in zip(q, off)]
    stream(arm, at, T, label, report, record=True)


# ---------------- torque on ----------------
def print_profiles(arm):
    prof = arm.read_profiles()
    mode = "time-based (ms)" if P.TIME_BASED else "velocity-based"
    for i, (dm, vel, acc) in prof.items():
        print(f"  ID{i} Drive Mode 0x{dm:02X} (reverse={dm & 1}, time-based={dm >> 2 & 1}) "
              f"Profile Velocity {vel}  Profile Accel {acc}   [{mode}]")
    s = [prof[i] for i in arm.joints["shoulder"]["ids"]]
    if any((p[0] & 0x04, p[1], p[2]) != (s[0][0] & 0x04, s[0][1], s[0][2]) for p in s[1:]):
        raise ArmError(f"shoulder pair profile settings differ: {s}")


def start_motion(arm):
    """Servo setup (torque off first: Drive Mode is EEPROM), compensator, torque on holding the current
    pose (the one and only measurement -> command), gains / PWM printout and the log header info.
    -> PWM limit per ID in %."""
    global last_cmd, comp
    if arm.any_torque_on():
        arm.torque_off(warn=True)
    arm.set_time_profile(P.TIME_BASED)              # bit2 only; bit0 (ID3 reverse) untouched

    comp = Compensator(arm.cfg, P.USE_FF_FRIC, P.USE_FF_VEL, P.USE_I, joints=ORDER)
    LOG_IDS[:] = arm.ids                          # per-servo log columns, ID3 separately
    GAIN_IDS[:] = [arm.joints[n]["ids"] for n in ORDER]
    held = arm.torque_on(profile_velocity=P.SMOOTH_MS, profile_accel=P.SMOOTH_MS // 4)  # goal = current first
    last_cmd = [held[n] for n in ORDER]           # the one and only measurement -> command
    comp_reset()                                  # integrator = 0 at every torque on
    print_profiles(arm)
    GAINS.update(arm.read_gains())
    print("  Gains (P, I, D): " + "  ".join(f"ID{i} {g}" for i, g in GAINS.items()))
    limits, goal_pwm = arm.read_pwm_limits(), arm.read_goal_pwm()   # PWM Limit set from config at connect
    pwm_limit = {i: raw * 100.0 / 885 for i, raw in limits.items()}
    print("  PWM Limit / Goal PWM: " + "  ".join(f"ID{i} {limits[i]}/{goal_pwm[i]} ({pwm_limit[i]:.1f} %)"
                                               for i in arm.ids))
    jc = {n: arm.joints[n] for n in ORDER}
    HEADER_INFO.update({
        "gains P/I/D": " ".join(f"ID{i}={g[0]}/{g[1]}/{g[2]}" for i, g in GAINS.items()),
        "PWM limit %": " ".join(f"ID{i}={pwm_limit[i]:.1f}" for i in arm.ids),
        "comp": " ".join(f"{n}(fric={jc[n]['friction_pct']}% kv={jc[n]['kv_pct_per_dps']}%/dps "
                         f"ki={jc[n]['ki_per_s']} clamp={jc[n]['i_clamp_ticks']}t "
                         f"db={jc[n]['i_deadband_ticks']}t)" for n in ORDER)
                + f" v0_dps={arm.cfg['compensation']['v0_dps']}"})
    if P.COMP:
        print("  Compensation offsets per 1 % PWM: " + "  ".join(
            f"{n} {comp.par[n]['fric_deg'] / jc[n]['friction_pct']:.3f} deg" for n in ORDER))
    print("Torque ON. Ctrl+C to stop.\n")
    return pwm_limit


def print_params(P_, what):
    """Startup printout: surface check (and the params source)."""
    print(surface_report())
    print("Params: config.yaml params" + (f" + {what} OVERRIDES ({len(P_.overrides)})" if P_.overrides else
                                         f" ({what} OVERRIDES empty)"))

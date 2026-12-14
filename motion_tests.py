"""Motion tests for the drawing arm.
Smoothing: SMOOTH_MS > 0 puts every servo in time-based profile mode (Drive Mode bit2) and lets each
streamed goal ramp over SMOOTH_MS ms; SEG_MM > 0 sends one waypoint per segment instead of streaming.
Every target and the whole path sequence is checked with IK + joint limits BEFORE torque comes on.
Start: if the arm is at its rest pose (config rest_pose_ticks, within REST_TOL), a staged unpark lifts the
shoulder alone, then moves to home_hover; else a pen-vertical pose rises straight up; else abort.
End (PARK_AT_END), and on Ctrl+C / error when safe: park = rise -> home_hover -> above rest -> lower the
shoulder alone to park_shoulder_ticks (integrator off) -> torque off. If parking isn't possible:
hold the last commanded pose, 3 s support-the-arm warning, torque off, port closed.
Host compensation (USE_FF_FRIC / USE_FF_VEL / USE_I, streaming only): an offset from
robot/compensation.py is added to every goal sent, in every phase; last_cmd stays the ideal command.
USE_RAMPS: trapezoidal path timing (planner/timing.py). USE_SETTLE: wait at the path end before lift.
USE_LEAD: the stroke is extended by a lead-in (LEAD_IN_MM before the start, descending LEAD_DZ onto the
paper) and a lead-out (LEAD_OUT_MM past the end, rising LEAD_DZ; 0 = straight lift), and the trapezoidal time law runs over
the whole extended path, so the pen accelerates and decelerates in the air. Settle is skipped.
The motion machinery itself (streaming, strokes, unpark / park, logging) is in robot/draw.py; every
robot-wide setting is in config.yaml `params` (this file's OVERRIDES changes them for this script only).
camera_pose: unpark (or rise) to HOVER, the camera pose from run_drawing.py (CAMERA_POSE_TICKS, CAMERA_HOLD_S;
the same robot/draw.py camera_pose function, same limit printout and path check), hold, back, park, torque off.
USE_CAMERA_POSE: the tests that end with a park (nudge, square, line; PARK_AT_END) do the same camera pose
after their last move, before the park. hold / ik_point hold until Ctrl+C and park then: no camera pose.
This file holds the test, its geometry and the test sequences."""
import math
import time

from robot.driver import Arm

# Paper frame (all points below): origin at the paper's near-left corner, X along the long edge
# (config paper.long_mm) to the robot's right, Y along the short edge (paper.short_mm) away from the robot, mm.
# Every height (HOVER, TRACE_HEIGHT, descent, lift, logged h) is mm above the drawing surface
# surface_z(X, Y) at that point: the touch-off fit in config paper.surface, else the flat paper Z.

# ---------------- settings ----------------
# Only the test and its geometry are set here. Every robot-wide value (heights incl. POINT_HEIGHT and
# TRACE_HEIGHT, speeds, USE_* flags, leads, settle, move times, park, ...) is in config.yaml `params`;
# change one for this script only with OVERRIDES, e.g. {"SPEED": 15, "USE_LEAD": False}.
TEST = "line"                     # "hold" | "nudge" | "ik_point" | "square" | "line" | "camera_pose"
NUDGE_JOINT = 2                   # 1 yaw, 2 shoulder, 3 elbow, 4 wrist
NUDGE_DEG = 10                     # degrees added to that joint
NUDGE_TIME = 0.5                  # s for each out / back move; 0 = true step (one goal write, no interpolation)
NUDGE_HOLD = 1.5                  # s held at the target, and again after returning
NUDGE_CYCLES = 6                  # out-and-back repetitions
SETTLE_TICKS = 2                  # settled = |error| stays within this many ticks
POINT = (140, 200)            # ik_point target, paper frame (mm); height: config POINT_HEIGHT
SQUARE_CENTER = (220, 40)    # paper frame (mm)
SQUARE_SIZE = 17                  # side length (mm)
LINE_START = (17, 26)           # paper frame (mm)
LINE_END = (290, 202)            # paper frame (mm)
OVERRIDES = {"TRACE_HEIGHT": 0, "USE_CAMERA_POSE": True}                    # config.yaml params overridden for this script only (unknown key = error)
USE_CAMERA_POSE = False           # True: nudge / square / line go to the camera pose at the end, before parking
                                  #   (needs PARK_AT_END; also settable in OVERRIDES)
# ------------------------------------------

from robot import draw as D                       # the shared motion code (robot/draw.py)
from robot import params
from robot.draw import AbortCheck, ORDER, check_angles, check_approach, paper_ik, plan_vertical
from run_drawing import CAMERA_POSE_TICKS, CAMERA_HOLD_S   # camera_pose: the same pose and hold as run_drawing

P = None                                          # params (config.yaml params + OVERRIDES), set in main()


# ---------------- paths (paper frame) ----------------
def path_points():
    if TEST == "square":
        cx, cy = SQUARE_CENTER
        h = SQUARE_SIZE / 2
        return [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h),
                (cx - h, cy + h), (cx - h, cy - h)]                   # closes at its start
    return [LINE_START, LINE_END]


def build_path():
    return D.polyline(path_points())


# ---------------- log ----------------
def save_log():
    """Write the log to data/<test>_sm.._<settings>_p<P>_d<D>_<timestamp>.csv."""
    from datetime import datetime
    if TEST == "nudge":
        mid = (f"j{NUDGE_JOINT}_deg{D.tag(NUDGE_DEG)}_t{D.tag(NUDGE_TIME)}"
               f"_hold{D.tag(NUDGE_HOLD)}_x{NUDGE_CYCLES}")
    elif TEST == "camera_pose":
        mid = f"sh{CAMERA_POSE_TICKS['shoulder']}_el{CAMERA_POSE_TICKS['elbow']}_hold{D.tag(CAMERA_HOLD_S)}"
    elif TEST == "ik_point":
        mid = (f"pt{D.tag(POINT[0])}-{D.tag(POINT[1])}"
               f"_h{'hover' + D.tag(P.HOVER) if P.POINT_HEIGHT is None else D.tag(P.POINT_HEIGHT)}")
    else:
        mid = f"seg{D.tag(P.SEG_MM)}_v{D.tag(P.SPEED)}_h{D.tag(P.TRACE_HEIGHT)}"
    gains = D.gain_tag(NUDGE_JOINT if TEST == "nudge" else None)
    name = (f"{TEST}_sm{D.tag(P.SMOOTH_MS)}_{mid}_{D.flag_tag()}_{gains}"
            f"_{datetime.now():%Y%m%d_%H%M%S}.csv")
    return D.save_log(name)


# ---------------- nudge ----------------
def nudge_move(arm, target, report, label):
    """NUDGE_TIME > 0: cosine move from last_cmd; NUDGE_TIME == 0: true step, one goal write."""
    if NUDGE_TIME <= 0:
        D.send(arm, target)
    else:
        D.goto(arm, target, NUDGE_TIME, report, label, record=True)


def nudge_stats(arm, label, start, target, t_move, t_hold, t_end, pwm_limit):
    """Per-ID response of the nudged joint over one move + hold, from the recorded samples
    (measurements used for diagnostics only). Error = present position - final target, ticks."""
    name = ORDER[NUDGE_JOINT - 1]
    j = NUDGE_JOINT - 1
    deg_per_tick = 360.0 / 4096
    for i in arm.joints[name]["ids"]:
        tgt = arm.deg_to_ticks(name, target[j])
        sgn = 1 if tgt >= arm.deg_to_ticks(name, start[j]) else -1      # direction of travel, ticks
        win = [(ts, st[i]) for ts, st in D.samples if t_move <= ts <= t_end]
        if not win:
            print(f"  [{label}] ID{i}: no samples")
            continue
        err = [s["pos"] - tgt for _, s in win]
        overshoot = max(0, max(sgn * e for e in err))
        hold_err = [e for (ts, _), e in zip(win, err) if ts >= t_hold]
        tail_from = t_end - min(0.5, max(t_end - t_hold, 0.0) / 2)
        tail = [e for (ts, _), e in zip(win, err) if ts >= tail_from] or err[-1:]
        steady = sum(tail) / len(tail)

        def settling(ref):
            """Time from the move start until |err - ref| stays <= SETTLE_TICKS to the end."""
            out = [k for k, e in enumerate(err) if abs(e - ref) > SETTLE_TICKS]
            if not out:
                return f"{win[0][0] - t_move:.3f} s"
            if out[-1] + 1 < len(win):
                return f"{win[out[-1] + 1][0] - t_move:.3f} s"
            return "not settled"
        settle = f"{settling(0)} (to the steady value: {settling(steady)})"
        signs = [1 if e > 0 else -1 for e in hold_err if e != 0]
        crossings = sum(a != b for a, b in zip(signs, signs[1:]))
        peak_pwm = max(abs(s["pwm_pct"]) for _, s in win)
        print(f"  [{label}] ID{i}: steady err {steady:+.1f} ticks ({steady * deg_per_tick:+.2f} deg) | "
              f"overshoot {overshoot} ticks ({overshoot * deg_per_tick:.2f} deg) | settling {settle} | "
              f"hold zero crossings {crossings} | peak PWM {peak_pwm:.1f} %")
        if peak_pwm >= pwm_limit[i] - 100.0 / 885:                  # within one PWM unit of the limit
            print(f"  !!! ID{i} hit its PWM Limit ({pwm_limit[i]:.1f} %): response is saturated, "
                  f"not set by P/D alone")


# ---------------- camera pose at the end ----------------
CAMERA_END_TESTS = ("nudge", "square", "line")   # tests that end with a park (hold / ik_point park after Ctrl+C)


def camera_at_end():
    """USE_CAMERA_POSE (or OVERRIDES["USE_CAMERA_POSE"]) for a test that ends with a park."""
    on = bool(OVERRIDES.get("USE_CAMERA_POSE", USE_CAMERA_POSE))
    if on and TEST not in CAMERA_END_TESTS + ("camera_pose",):
        print(f"  NOTE: USE_CAMERA_POSE ignored for TEST {TEST!r} (it holds until Ctrl+C, then parks)")
    elif on and TEST in CAMERA_END_TESTS and not P.PARK_AT_END:
        print("  NOTE: USE_CAMERA_POSE needs PARK_AT_END (the camera pose comes right before the park); ignored")
    return on and TEST in CAMERA_END_TESTS and P.PARK_AT_END


def precheck_end(arm, plan, q_end, what):
    """Pre-check the end of a test: the camera pose from q_end if camera_at_end(), then the park (from the
    camera return pose in that case)."""
    if camera_at_end():
        plan["camera"] = D.plan_camera(arm, q_end, CAMERA_POSE_TICKS)   # limits printed, path FK-checked
        print(f"  Camera pose at the end: hold {CAMERA_HOLD_S:g} s, back, then park")
        q_end, what = plan["camera"]["up"], "the camera return pose"
    D.precheck_park(arm, q_end, what)


# ---------------- main ----------------
def main():
    global P
    over = {k: v for k, v in OVERRIDES.items() if k != "USE_CAMERA_POSE"}   # not a config param: handled here
    P = params.load(over)                         # prints each override: KEY: config -> override
    if "USE_CAMERA_POSE" in OVERRIDES:
        print(f"USE_CAMERA_POSE: {USE_CAMERA_POSE} -> {OVERRIDES['USE_CAMERA_POSE']}")
    D.use(P, TEST, keep_samples=(TEST == "nudge"))   # nudge stats need the raw samples
    try:
        _main()
    finally:                                      # save whatever was logged, even after Ctrl+C
        out = save_log() if P.LOG else None
        if out:
            print(f"Path log ({len(D.path_log)} rows): {out}")
        elif P.LOG:
            print("Path log: nothing recorded (path phase not reached).")


def _main():
    with Arm() as arm:
        D.run_safely(arm, run)
        # leaving `with`: 3 s support-the-arm warning (if torque on), torque off, port closed


def run(arm):
    print(f"TEST={TEST}  HOVER={P.HOVER}  TRACE_HEIGHT={P.TRACE_HEIGHT}  SPEED={P.SPEED}  "
          f"MOVE_TIME={P.MOVE_TIME}  SMOOTH_MS={P.SMOOTH_MS}  SEG_MM={P.SEG_MM}")

    D.print_params(P, "motion_tests")             # surface model, coeffs, z at two points (all heights above it)
    now = D.measured(arm)
    print("Current angles: " + " ".join(f"{n} {a:+.2f}" for n, a in zip(ORDER, now)))

    # ---- pre-check everything this test will command, before any torque ----
    D.check_settings()
    D.bind_limits(arm)                            # wrist range for PEN_LEAN_MAX
    print(D.flags_line())
    plan = {}
    if TEST not in CAMERA_END_TESTS:
        camera_at_end()                           # prints a note if USE_CAMERA_POSE is ignored here
    D.HOME_XY = tuple(float(v) for v in arm.cfg["home_hover"])

    def begin_plan(arm, q, need_rise, target=None):
        plan["begin"] = D.plan_begin(arm, q, need_rise, target)
        return plan["begin"]["end"]

    if TEST == "nudge":
        if NUDGE_JOINT not in (1, 2, 3, 4):
            raise AbortCheck("NUDGE_JOINT must be 1-4")
        if NUDGE_TIME < 0 or NUDGE_HOLD < 0:
            raise AbortCheck("NUDGE_TIME and NUDGE_HOLD must be >= 0")
        if not isinstance(NUDGE_CYCLES, int) or NUDGE_CYCLES < 1:
            raise AbortCheck("NUDGE_CYCLES must be an integer >= 1")
        print(f"Nudge: joint {NUDGE_JOINT} ({ORDER[NUDGE_JOINT - 1]}) {NUDGE_DEG:+g} deg, "
              + ("TRUE STEP (one goal write)" if NUDGE_TIME == 0 else f"{NUDGE_TIME:g} s moves")
              + f", hold {NUDGE_HOLD:g} s, {NUDGE_CYCLES} cycle(s)")
        if NUDGE_TIME == 0 and P.SMOOTH_MS == 0:
            print("  NOTE: step with SMOOTH_MS = 0: no profile, the servo moves at full speed")
        base = begin_plan(arm, now, False)          # no target: nudges start from home_hover after an unpark
        tgt = list(base)
        tgt[NUDGE_JOINT - 1] += NUDGE_DEG
        check_approach(arm, base, tgt, "nudge")
        check_angles(arm, base, "nudge return (start pose)")
        precheck_end(arm, plan, base, "the nudge start pose")
    elif TEST == "ik_point":
        try:
            tgt = paper_ik(*POINT, P.HOVER)
        except ValueError as e:
            raise AbortCheck(f"POINT {POINT}: {e}")
        start = begin_plan(arm, now, True, tgt)     # unpark goes straight to the point at HOVER
        check_approach(arm, start, tgt, "approach")
        plan["target"] = tgt
        D.precheck_park(arm, tgt, f"({POINT[0]:g}, {POINT[1]:g}) at HOVER")
        if P.POINT_HEIGHT is not None:                       # Cartesian descent, every step checked
            plan_vertical(arm, tgt, P.POINT_HEIGHT, P.DESCEND_TIME, "descent to POINT_HEIGHT")
            if P.POINT_HEIGHT < 0:
                print(f"  NOTE: POINT_HEIGHT {P.POINT_HEIGHT} mm is below the surface (pen pressure)")
        print(f"Sequence OK: rise -> approach ({POINT[0]:g}, {POINT[1]:g}) @ {P.HOVER} mm"
              + (f" -> descend to {P.POINT_HEIGHT:g} mm" if P.POINT_HEIGHT is not None else "")
              + " -> hold until Ctrl+C")
    elif TEST in ("square", "line"):
        length, point_at = build_path()
        X0, Y0 = point_at(0.0)
        X1, Y1 = point_at(length)
        try:
            approach = paper_ik(X0, Y0, P.HOVER)
            path_end = paper_ik(X1, Y1, P.TRACE_HEIGHT)
        except ValueError as e:
            raise AbortCheck(f"path start/end: {e}")
        if P.USE_LEAD and P.SEG_MM <= 0:                                       # first approach = lead start
            P3 = D.lead_plan(path_points())["P3"]
            first_xy, last_xy = P3[0][:2], P3[-1][:2]
        else:
            first_xy, last_xy = (X0, Y0), (X1, Y1)
        try:
            first_hover = paper_ik(*first_xy, P.HOVER)
            last_hover = paper_ik(*last_xy, P.HOVER)
        except ValueError as e:
            raise AbortCheck(f"path start/end at HOVER: {e}")
        start = begin_plan(arm, now, True, first_hover)                    # 1. unpark / rise
        check_approach(arm, start, approach, "approach")                   # 2. goto start @ HOVER
        plan_vertical(arm, approach, P.TRACE_HEIGHT, P.DESCEND_TIME, "descent")  # 3.
        D.check_path(arm, length, point_at, P.TRACE_HEIGHT)                  # 4. path, every 1 mm
        plan_vertical(arm, path_end, P.HOVER, P.LIFT_TIME, "lift")   # 5. lift
        if P.TRACE_HEIGHT < 0:
            print(f"  NOTE: TRACE_HEIGHT {P.TRACE_HEIGHT} mm is below the paper (pen pressure)")
        if P.SEG_MM > 0:
            n, seg, T, ms = D.segment_plan(length)
            if not 1 <= ms <= 32767:
                raise AbortCheck(f"segment time {ms} ms outside 1..32767 (adjust SEG_MM / SPEED)")
            for k in range(1, n + 1):                                      # every waypoint sent
                X, Y = point_at(k * seg)
                try:
                    check_angles(arm, paper_ik(X, Y, P.TRACE_HEIGHT), f"waypoint {k} ({X:.1f}, {Y:.1f})")
                except ValueError as e:
                    raise AbortCheck(f"waypoint {k} ({X:.1f}, {Y:.1f}): {e}")
        if P.USE_LEAD:
            if P.SEG_MM > 0:
                raise AbortCheck("USE_LEAD needs streaming (SEG_MM = 0)")
            if P.ACCEL <= 0:
                raise AbortCheck("ACCEL must be > 0")
            lp = D.lead_plan(path_points())
            Xs, Ys, _ = lp["P3"][0]
            Xe, Ye, he = lp["P3"][-1]
            try:
                approach = paper_ik(Xs, Ys, P.HOVER)                        # 2'. approach the lead start
                lead_end = paper_ik(Xe, Ye, he)
            except ValueError as e:
                raise AbortCheck(f"lead start/end: {e}")
            check_approach(arm, start, approach, "approach (lead start)")
            plan_vertical(arm, approach, P.TRACE_HEIGHT + P.LEAD_DZ, P.DESCEND_TIME, "descent to the lead start")
            D.check_lead_path(arm, lp)                                     # whole extended path
            plan_vertical(arm, lead_end, P.HOVER, P.LIFT_TIME, "lift from the lead end")
            plan["lead"] = lp
            v_full = math.sqrt(2 * P.ACCEL * P.LEAD_IN_MM)
            print(f"  Leads: in {P.LEAD_IN_MM:g} mm, out {P.LEAD_OUT_MM:g} mm, {P.LEAD_DZ:g} mm up; touchdown at {lp['v_touch']:.1f} mm/s, "
                  f"liftoff at {lp['v_leave']:.1f} mm/s (SPEED {P.SPEED:g})"
                  + ("" if v_full >= P.SPEED - 1e-9 else
                     f"\n  NOTE: not full speed at touchdown: needs LEAD_IN_MM >= SPEED^2/(2*ACCEL) = "
                     f"{P.SPEED ** 2 / (2 * P.ACCEL):.2f} mm (or a higher ACCEL)"))
            if not P.USE_RAMPS:
                print("  NOTE: USE_LEAD uses the trapezoidal time law even though USE_RAMPS is False")
        plan.update(length=length, point_at=point_at, approach=approach)
        T_path = (plan["lead"]["T"] if P.USE_LEAD else
                  D.path_timing(path_points(), length, point_at)[0] if P.SEG_MM <= 0 else length / P.SPEED)
        if P.USE_LEAD:
            print(f"Sequence OK: rise -> approach lead start @ {P.HOVER} mm -> descend to "
                  f"{P.TRACE_HEIGHT + P.LEAD_DZ:g} mm -> lead-in -> {length:.1f} mm path -> lead-out "
                  f"({T_path:.1f} s in all, ramps) -> lift to {P.HOVER} mm (no settle)")
        else:
            print(f"Sequence OK: rise -> approach @ {P.HOVER} mm -> descend to {P.TRACE_HEIGHT} mm -> "
                  f"{length:.1f} mm path ({T_path:.1f} s{', ramps' if P.USE_RAMPS else ''})"
                  + (f" -> settle (<= {P.SETTLE_TIMEOUT:g} s)" if P.USE_SETTLE else "") + f" -> lift to {P.HOVER} mm")
        precheck_end(arm, plan, last_hover, "the path end at HOVER")
    elif TEST == "hold":
        D.precheck_park(arm, begin_plan(arm, now, False), "the hold pose")   # no target: home_hover
    elif TEST == "camera_pose":                     # unpark (to home_hover) / rise -> camera pose -> park
        start = begin_plan(arm, now, True)
        plan["camera"] = D.plan_camera(arm, start, CAMERA_POSE_TICKS)   # limits printed, path FK-checked
        D.precheck_park(arm, plan["camera"]["up"], "the camera return pose")
        print(f"Sequence OK: unpark / rise to HOVER {P.HOVER:g} mm -> camera pose (hold {CAMERA_HOLD_S:g} s) "
              f"-> back -> park -> torque off")
    else:
        raise AbortCheck(f"unknown TEST {TEST!r}")

    # ---- servo setup, torque on (robot/draw.py) ----
    pwm_limit = D.start_motion(arm)
    report = D.Reporter()
    if plan.get("begin", {}).get("mode") == "unpark":
        D.unpark(arm, report, plan["begin"]["target"])

    if TEST == "nudge":
        home = list(D.last_cmd)                   # exact commanded start pose
        tgt = list(home)
        tgt[NUDGE_JOINT - 1] += NUDGE_DEG
        check_angles(arm, tgt, "nudge target")    # re-check from the commanded pose
        for c in range(1, NUDGE_CYCLES + 1):
            for leg, a, b in (("out", home, tgt), ("back", tgt, home)):
                label = f"{leg}{c}"
                t_move = time.monotonic()
                nudge_move(arm, b, report, label)
                t_hold = time.monotonic()
                D.hold(arm, report, NUDGE_HOLD, record=True, label=f"h-{label}")
                t_end = time.monotonic()
                nudge_stats(arm, label, a, b, t_move, t_hold, t_end, pwm_limit)
        assert D.last_cmd == home, "nudge did not return to the commanded start pose"
    elif TEST == "ik_point":                          # every phase is logged
        D.vertical(arm, P.HOVER, P.RISE_TIME, "rise", report, rise_only=True, record=True)
        D.goto_if_needed(arm, plan["target"], P.MOVE_TIME, report, "approach", record=True)
        if P.POINT_HEIGHT is not None:
            D.vertical(arm, P.POINT_HEIGHT, P.DESCEND_TIME, "descend", report, record=True)
    elif TEST in ("square", "line"):                  # every phase is logged
        D.vertical(arm, P.HOVER, P.RISE_TIME, "rise", report, rise_only=True, record=True)
        D.goto_if_needed(arm, plan["approach"], P.MOVE_TIME, report, "approach", record=True)
        D.hold(arm, report, 1.0, record=True, label="hold")
        sp = {"points": path_points(), "kind": "line", "length": plan["length"],
              "point_at": plan["point_at"], "lead": plan.get("lead") if P.USE_LEAD else None}
        D.draw_stroke(arm, sp, report)                # descend, trace (+ settle), lift
    elif TEST == "camera_pose":
        D.camera_pose(arm, report, CAMERA_POSE_TICKS, CAMERA_HOLD_S)   # the same function as run_drawing
    if plan.get("camera") and TEST in CAMERA_END_TESTS:
        D.camera_pose(arm, report, CAMERA_POSE_TICKS, CAMERA_HOLD_S)   # then run_safely parks
    if P.PARK_AT_END and TEST not in ("hold", "ik_point"):
        return                                    # run_safely parks
    print("Done; holding. Ctrl+C to stop" + (" (then park)." if P.PARK_AT_END else "."))
    D.hold(arm, report, record=(TEST in ("hold", "ik_point")))   # these log the final hold; saved on Ctrl+C


if __name__ == "__main__":
    main()

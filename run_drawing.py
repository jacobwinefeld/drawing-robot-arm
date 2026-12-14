"""Draw a set of strokes from a JSON file (a list of strokes, each a list of [x, y] in paper mm).

Everything is checked before torque comes on: every point (IK + joint limits at TRACE_HEIGHT), every
stroke path (1 mm; leads 0.5 mm), each descent / lift, the hover travel between strokes, the hops of
split strokes, the unpark and the park. Any bad stroke -> abort with the list. Then it prints the stroke
count, pen-down and travel length and an estimated time. DRY_RUN = True stops there (no torque, no
motion; without the robot connected it checks against the config.yaml joint limits only).

Run: unpark (or rise) -> for each stroke: travel at HOVER to its start, descend, draw (lead-in /
lead-out or path + settle; speed limited on curves by LAT_ACCEL), lift to HOVER -> park. Ctrl+C at any
point: rise to HOVER and park (never torque off mid-stroke).
MAX_STROKE_MM > 0 (config): longer strokes are split into about equal pieces; between pieces the pen
does a short hop (LEAD_DZ above the trace height, HOP_PAUSE) and resumes exactly where it stopped.
USE_ROTATE_START (config): each closed stroke is started where yaw, shoulder and elbow are all moving
(planner/rotate_start.py; same path and direction, order unchanged). DRY_RUN always saves a preview PNG of
the whole drawing to data/preview_<strokes file>_<time>.png (pen-down strokes, travel moves dashed, closed-stroke
starts marked).
All motion / pen settings are in config.yaml `params`; OVERRIDES below changes them for this script only.
The log has motion_tests' columns plus a "stroke" column (1-based; empty during unpark / park). At the
end an accuracy + timing summary is printed and saved next to the log (robot/accuracy.py).
Preflight (before anything moves): IK + joint limits at every stroke point, every lead-in / lead-out point
and every hover point (above each stroke start / end and along the hover travel); each joint's min / max
angle over the whole drawing and its margin to the limits are printed; any failing point aborts.
Sheet size: config.yaml paper long_mm / short_mm (letter if missing).
USE_CAMERA_POSE (or OVERRIDES["USE_CAMERA_POSE"]): after the last stroke, at HOVER, a joint move (MOVE_TIME)
to CAMERA_POSE_TICKS, held CAMERA_HOLD_S, back the same way, then the usual park (robot/draw.py
plan_camera / camera_pose: every software limit printed next to the pose, the path FK-checked).
Corner speed (config USE_CORNER_SPEED, CORNER_DEV_MM, STOP_DEG; set in OVERRIDES below): corners are passed at a
speed from their angle (junction deviation), full stops only above STOP_DEG; False = the old CORNER_DEG stops.
plan_file(strokes, overrides) plans a whole drawing exactly like a run, without hardware, and returns the estimate
with a per-phase breakdown (drawing_to_strokes.py uses it; check_estimate.py compares it with real logs).
"""
import copy
import json
import math
import sys
from contextlib import contextmanager

import numpy as np
from datetime import datetime
from pathlib import Path

from robot import draw as D
from robot import params
from robot.accuracy import summarize, summary_path
from robot.draw import AbortCheck, ORDER
from robot.driver import Arm
from robot.kinematics import PAPER_LONG, PAPER_SHORT, ROOT
from planner.rotate_start import rotate_closed, is_closed

# ---------------- settings ----------------
STROKES_FILE = "portrait/traces/<drawing>/<run>/strokes.json"   # or pass it on the command line; list of strokes, each a list of [x, y] (paper frame, mm)
OFFSET_X, OFFSET_Y = 0, 0              # mm added to every point
STROKE_LIMIT = None                   # None: all strokes; N: only the first N
DRY_RUN = False                        # True: check and estimate only, no torque, no motion
OVERRIDES = {}     # config.yaml params changed for this script only
                               # full stop only at turns sharper than this
# Stroke speed per region: each stroke's timing (SPEED, ACCEL, LAT_ACCEL, CORNER_DEV_MM, STOP_DEG) from
# LABEL_OVERRIDES[its label] on top of config + OVERRIDES. Labels come from <strokes file stem>_labels.json next to
# the strokes file (drawing_to_strokes writes strokes_labels.json: face / hair / clothing / fill). No labels file, or
# a label not listed: config + OVERRIDES. {} = off. Pen up / down, travel and heights are never per label.
LABEL_OVERRIDES = {                                                                   # current setting (~1.7x slower than "demo")
    "fill": {"SPEED": 12, "ACCEL": 120, "LAT_ACCEL": 60, "CORNER_DEV_MM": 0.05},       # demo: 20/200/100/0.05
    "face": {"SPEED": 18, "ACCEL": 120, "LAT_ACCEL": 60, "CORNER_DEV_MM": 0.05},       # demo: 30/200/100/0.05
    "hair": {"SPEED": 24, "ACCEL": 450, "LAT_ACCEL": 450, "CORNER_DEV_MM": 0.2},       # demo: 40/800/800/0.4
    "clothing": {"SPEED": 18, "ACCEL": 240, "LAT_ACCEL": 180, "CORNER_DEV_MM": 0.1},   # demo: 30/400/300/0.15
}
LABEL_KEYS = ("SPEED", "ACCEL", "LAT_ACCEL", "CORNER_DEV_MM", "STOP_DEG")   # settable per label
# Hops: between two consecutive strokes whose labels are both in HOP_LABELS and whose lead-out end / next lead-in
# start are at most HOP_MAX_MM apart, the pen doesn't lift to HOVER: from the lead-out end (TRACE_HEIGHT + LEAD_DZ)
# straight up to HOP_PEAK_MM above the paper in HOP_UP_S, across (TRAVEL_SPEED / TRAVEL_ACCEL), straight down to
# the next lead-in start in HOP_DOWN_S; one streamed move, each part from rest to rest. No hold at HOVER.
# Needs labels (as LABEL_OVERRIDES) and leads with LEAD_OUT_MM > 0. () = off.
HOP_LABELS = ("hair", "face", "clothing")   # hops only between two strokes that both have one of these labels
HOP_MAX_MM = 8.0                      # longest hop (mm between lead-out end and the next lead-in start)
HOP_PEAK_MM = 1.5                     # top of the arc, mm above the paper (the hop starts / ends LEAD_DZ above the
                                      #   trace height, 0.25 mm with TRACE_HEIGHT -2.25 / LEAD_DZ 2.5)
HOP_UP_S = 0.06                       # s, rise from the lead-out end (XY still: the pen leaves the paper first)
HOP_DOWN_S = 0.09                    # s, drop onto the next lead-in start (XY still, ends at rest: no bounce)
USE_CAMERA_POSE = False               # True: after the last stroke, before parking, hold the camera pose
CAMERA_POSE_TICKS = {"shoulder": 930, "elbow": 290}   # raw goal ticks (yaw neutral 2048; wrist keeps the pen
                                      #   perpendicular: -(shoulder + elbow)); motion_tests "camera_pose" uses these too
CAMERA_HOLD_S = 10                    # s held at the camera pose
# Estimate only (no effect on motion): measured time each streamed phase takes beyond its planned length (the
# last 16 ms loop that crosses T, plus planning between phases), from logged drawings on letter and
# 9 x 12 in sheets (predicted vs actual per phase).
PHASE_OVERHEAD_S = {"start": 0.0, "hold": 0.018, "descend": 0.029, "stroke": 0.024, "lift": 0.032,
                    "travel": 0.025, "hop": 0.08, "camera": 0.16, "park": 0.0}
# ------------------------------------------

P = None                              # params (config.yaml params + OVERRIDES), set in main()
LABELS = None                         # per stroke (aligned with the loaded strokes): label, or None = no labels


# ---------------- strokes ----------------
def strokes_path(name=None):
    p = Path(STROKES_FILE if name is None else name)
    for cand in (p, ROOT / p, ROOT / "data" / p):
        if cand.exists():
            return cand
    raise SystemExit(f"strokes file {p} not found (looked in ., {ROOT}, {ROOT / 'data'})")


def load_strokes(path):
    """-> list of strokes, each a list of (X, Y) with the offset applied. Empty strokes are dropped."""
    data = json.loads(path.read_text())
    if not isinstance(data, list):
        raise SystemExit(f"{path.name}: expected a list of strokes, got {type(data).__name__}")
    out = []
    for k, s in enumerate(data, 1):
        try:
            pts = [(float(p[0]) + OFFSET_X, float(p[1]) + OFFSET_Y) for p in s]
            if any(len(p) != 2 for p in s):
                raise ValueError
        except (TypeError, ValueError, IndexError):
            raise SystemExit(f"{path.name}: stroke {k} is not a list of [x, y] pairs")
        if not pts:
            print(f"  NOTE: stroke {k} is empty; skipped")
            continue
        out.append(pts)
    if STROKE_LIMIT is not None:
        out = out[:int(STROKE_LIMIT)]
    if not out:
        raise SystemExit("no strokes to draw")
    return out


def labels_path(path):
    return Path(path).with_name(Path(path).stem + "_labels.json")


def load_labels(path):
    """Labels of the strokes in `path` from <stem>_labels.json, aligned like load_strokes (empty strokes skipped,
    STROKE_LIMIT). -> list, or None (LABEL_OVERRIDES off, no labels file, or a count mismatch: printed)."""
    if not LABEL_OVERRIDES:
        return None
    lp = labels_path(path)
    if not lp.exists():
        print(f"  NOTE: no {lp.name}: every stroke at config speeds (LABEL_OVERRIDES not used)")
        return None
    data, labs = json.loads(Path(path).read_text()), json.loads(lp.read_text())
    if len(labs) != len(data):
        print(f"  NOTE: {lp.name} has {len(labs)} labels for {len(data)} strokes: LABEL_OVERRIDES not used")
        return None
    out = [lab for s, lab in zip(data, labs) if len(s)]
    return out[:int(STROKE_LIMIT)] if STROKE_LIMIT is not None else out


def label_params(k):
    """Params for stroke k (1-based): P with LABEL_OVERRIDES[its label], or P itself."""
    if not LABELS or not LABEL_OVERRIDES:
        return P
    lab = LABELS[k - 1]
    over = LABEL_OVERRIDES.get(lab)
    if not over:
        return P
    cache = P.__dict__.setdefault("_by_label", {})
    if lab not in cache:
        bad = [x for x in over if x not in LABEL_KEYS]
        if bad:
            raise SystemExit(f"LABEL_OVERRIDES[{lab!r}]: {bad} can't be set per label (only {', '.join(LABEL_KEYS)})")
        if any(v <= 0 for v in over.values()):
            raise SystemExit(f"LABEL_OVERRIDES[{lab!r}]: values must be > 0")
        q = copy.copy(P)
        q.__dict__.update(over)
        cache[lab] = q
    return cache[lab]


@contextmanager
def stroke_params(k):
    """Plan / draw stroke k with its label's params (robot/draw.py reads D.P)."""
    q = label_params(k)
    old = D.P
    D.P = q
    try:
        yield
    finally:
        D.P = old


def arc_ok(a, b):
    """True if the move from plan a to the next plan b is an arc hop (see HOP_LABELS)."""
    if not (HOP_LABELS and LABELS) or a is None or b is None:
        return False
    if b["piece"] != 1 or a["piece"] != a["npieces"] or not (a["lead"] and b["lead"] and D.rises_in_lead(a)):
        return False
    return (LABELS[a["stroke"] - 1] in HOP_LABELS and LABELS[b["stroke"] - 1] in HOP_LABELS
            and math.dist(a["last_xy"], b["first_xy"]) <= HOP_MAX_MM)


def arc_args():
    return P.TRACE_HEIGHT + P.LEAD_DZ, HOP_PEAK_MM, HOP_UP_S, HOP_DOWN_S


def label_lines():
    """-> lines describing the per-label stroke settings in use (empty when off)."""
    if not LABELS:
        return []
    out = []
    for lab in sorted(set(LABELS), key=lambda x: -LABELS.count(x)):
        q = label_params(LABELS.index(lab) + 1)
        out.append(f"    {lab}: {LABELS.count(lab)} stroke(s), " + " ".join(f"{x}={getattr(q, x)}" for x in LABEL_KEYS)
                   + ("" if lab in LABEL_OVERRIDES else " (config)"))
    return out


def rotate_starts(strokes, stem):
    """USE_ROTATE_START: closed strokes re-started where every big joint is moving (after loading and the
    offset, before planning). Prints each rotation; the DRY_RUN preview marks the closed-stroke starts. -> strokes."""
    if not P.USE_ROTATE_START:
        return strokes
    if P.CLOSED_TOL_MM < 0 or P.ROTATE_WINDOW_MM < 0 or P.ROTATE_CORNER_MM < 0:
        raise SystemExit("CLOSED_TOL_MM, ROTATE_WINDOW_MM and ROTATE_CORNER_MM must be >= 0")
    out, rows, closed = [], [], result.setdefault("closed", [])
    ik_fn = lambda X, Y: D.paper_ik(X, Y, P.TRACE_HEIGHT)
    for k, pts in enumerate(strokes, 1):
        new, info = rotate_closed(pts, ik_fn, P.CLOSED_TOL_MM, P.ROTATE_WINDOW_MM, P.CORNER_DEG, P.ROTATE_CORNER_MM)
        out.append(new)
        if info is None:
            continue
        closed.append((k, new, info))
        if info.get("error"):
            print(f"  NOTE: closed stroke {k} not rotated (IK: {info['error']})")
        elif info["rotated"]:
            rows.append(f"    stroke {k}: start ({info['old'][0]:.1f}, {info['old'][1]:.1f}) -> "
                        f"({info['new'][0]:.1f}, {info['new'][1]:.1f}) mm  (score {info['score_old']:.2f} -> "
                        f"{info['score_new']:.2f})")
    print(f"Rotated starts: {len(rows)} of {len(closed)} closed stroke(s) rotated "
          f"({len(strokes) - len(closed)} open, unchanged)" + (":" if rows else ""))
    for r in rows:
        print(r)
    if DRY_RUN and closed:
        print(f"  Closed-stroke starts (no start within ROTATE_CORNER_MM {P.ROTATE_CORNER_MM:g} mm of a corner "
              f"> CORNER_DEG {P.CORNER_DEG:g} deg):")
        for k, pts, info in closed:
            how = ("IK error, unchanged" if info.get("error") else
                   "no candidate left: middle of the longest corner-free stretch" if info["fallback"] else
                   "changed by the corner exclusion" if info["corner_changed"] else "corner exclusion: no change")
            print(f"    stroke {k}: start ({info['new'][0]:.1f}, {info['new'][1]:.1f}) mm"
                  f"{'' if info.get('rotated') else ' (original)'}; {info.get('corners', 0)} corner(s); {how}")
    return out


def preview(strokes, closed, stem, est=None):
    """DRY_RUN PNG of the whole drawing, in drawing order: pen-down strokes solid (closed ones blue), travel
    between strokes dashed, the very first point a green dot. Closed-stroke starts (USE_ROTATE_START) marked
    with a dot and a direction arrow (red = rotated, orange = kept; x = old start)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.add_patch(plt.Rectangle((0, 0), PAPER_LONG, PAPER_SHORT, fill=False, lw=0.8, ec="0.6"))
    for a, b in zip(strokes, strokes[1:]):                              # travel moves
        ax.plot([a[-1][0], b[0][0]], [a[-1][1], b[0][1]], ls=(0, (3, 3)), lw=0.5, color="tab:green", alpha=0.6)
    for pts in strokes:
        xs, ys = zip(*pts)
        if len(pts) == 1:
            ax.plot(xs, ys, ".", color="k", ms=3)
        else:
            ax.plot(xs, ys, lw=0.8, color="tab:blue" if is_closed(pts, P.CLOSED_TOL_MM) else "k")
    ax.plot([strokes[0][0][0]], [strokes[0][0][1]], "o", color="tab:green", ms=6, zorder=4)
    xs = [x for pts in strokes for x, _ in pts]
    ys = [y for pts in strokes for _, y in pts]
    a = 0.04 * max(max(xs) - min(xs), 50)
    for k, pts, info in closed:
        (x0, y0) = pts[0]
        j = next((i for i in range(1, len(pts)) if math.dist(pts[i], pts[0]) > 1e-6), 1)
        dx, dy = pts[j][0] - x0, pts[j][1] - y0
        L = math.hypot(dx, dy) or 1.0
        col = "tab:red" if info.get("rotated") else "tab:orange"
        ax.plot([x0], [y0], "o", color=col, ms=5, zorder=3)
        ax.annotate("", xy=(x0 + a * dx / L, y0 + a * dy / L), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="->", color=col, lw=1.4), zorder=3)
        if info.get("rotated"):
            ax.plot([info["old"][0]], [info["old"][1]], "x", color="0.3", ms=5, zorder=3)
        ax.text(x0 + 1.5, y0 + 1.5, str(k), fontsize=7, color=col)
    pad = 8 + 0.05 * max(max(xs) - min(xs), max(ys) - min(ys))        # zoomed to the drawing
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("paper X (mm)")
    ax.set_ylabel("paper Y (mm)")
    title = f"{stem}: {len(strokes)} strokes"
    if est:
        title += (f", pen-down {est['pen_len']:.0f} mm, travel {est['travel_len']:.0f} mm, "
                  f"est. {est['total'] / 60:.1f} min")
    title += "\nblack/blue = pen down (blue = closed), dashed green = travel, green dot = first point"
    if closed:
        title += "; closed starts: red = rotated, orange = kept, x = old start"
    ax.set_title(title, fontsize=9)
    out = ROOT / "data" / f"preview_{stem}_{datetime.now():%Y%m%d_%H%M%S}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def split_all(strokes):
    """-> list of (stroke number, piece number, pieces in that stroke, points); prints the split count."""
    items, n_split = [], 0
    for k, pts in enumerate(strokes, 1):
        pieces = D.split_stroke(pts, P.MAX_STROKE_MM)
        n_split += len(pieces) > 1
        items += [(k, j, len(pieces), pc) for j, pc in enumerate(pieces, 1)]
    if P.MAX_STROKE_MM > 0:
        print(f"Split {n_split} of {len(strokes)} stroke(s) longer than MAX_STROKE_MM = {P.MAX_STROKE_MM:g} mm "
              f"-> {len(items)} pieces")
    return items


class OfflineLimits:
    """DRY_RUN without the robot: config.yaml angle limits only (the servos' limit registers can't be read)."""
    ticks_to_deg = Arm.ticks_to_deg
    deg_to_ticks = Arm.deg_to_ticks

    def __init__(self):
        from robot.kinematics import load_config
        self.cfg = load_config()
        self.joints = self.cfg["joints"]

    def check_goal(self, joint, deg):
        j = self.joints[joint]
        if not (j["min_deg"] <= deg <= j["max_deg"]):
            raise D.ArmError(f"{joint} goal {deg:.2f} deg outside config limits [{j['min_deg']}, {j['max_deg']}]")


# ---------------- pre-check + estimate ----------------
def joint_limits(arm):
    """{joint: (lo, hi)} deg the goals may use: config limits, narrowed by every servo's limit registers
    when the robot is connected (what check_goal enforces)."""
    out = {}
    for n in ORDER:
        j = arm.joints[n]
        lo, hi = float(j["min_deg"]), float(j["max_deg"])
        for i in j["ids"] if hasattr(arm, "reg_limits") else []:
            a, b = sorted(arm.ticks_to_deg(n, t) for t in arm.reg_limits[i])
            lo, hi = max(lo, a), min(hi, b)
        out[n] = (lo, hi)
    return out


def preflight_joints(arm, items, sps):
    """IK + joint limits at every stroke point (TRACE_HEIGHT), every lead-in / lead-out point (every 0.5 mm,
    at its own height), every hover point (HOVER above each piece's start and end, and every 1 mm of the
    hover travel between strokes). Prints each joint's min / max over the whole drawing and the margin to its
    limits. AbortCheck if any point fails (IK or limits)."""
    n = {"stroke": 0, "lead": 0, "hover": 0}
    lo_q, hi_q = [math.inf] * 4, [-math.inf] * 4
    where_lo, where_hi = [None] * 4, [None] * 4
    fails = []

    def test(kind, k, X, Y, h):
        n[kind] += 1
        where = f"stroke {k} {kind} ({X:.1f}, {Y:.1f}) h {h:+.2f}"
        try:
            q = D.paper_ik(X, Y, h)
        except ValueError as e:
            fails.append(f"{where}: no IK solution ({e})")
            return
        for j, a in enumerate(q):
            if a < lo_q[j]:
                lo_q[j], where_lo[j] = a, where
            if a > hi_q[j]:
                hi_q[j], where_hi[j] = a, where
        try:
            D.check_angles(arm, q, where)
        except AbortCheck as e:
            fails.append(str(e))

    prev = None
    for (k, j, npc, pts), sp in zip(items, sps):
        for X, Y in pts:
            test("stroke", k, X, Y, P.TRACE_HEIGHT)
        if sp is None:
            continue
        lp = sp["lead"]
        if lp:
            f = lp["xyh_at"]
            for s in np.append(np.arange(0.0, lp["length"], 0.5), lp["length"]):
                t = f.time_at_s(s)
                if t < lp["t_touch"] or t > lp["t_leave"]:
                    test("lead", k, *f(t))
        if j == 1:                                             # hover travel into this stroke
            if prev is not None:
                a, b = prev["last_xy"], sp["first_xy"]
                L = math.dist(a, b)
                for s in np.append(np.arange(0.0, L, 1.0), L) if L > 0 else []:
                    u = s / L
                    test("hover", k, a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, P.HOVER)
            test("hover", k, *sp["first_xy"], P.HOVER)
        if j == npc:
            test("hover", k, *sp["last_xy"], P.HOVER)
        prev = sp
    lim = joint_limits(arm)
    src = "config + servo registers" if hasattr(arm, "reg_limits") else "config.yaml only (offline)"
    print(f"Preflight: {n['stroke']} stroke points, {n['lead']} lead-in/out points, {n['hover']} hover points "
          f"(IK + joint limits, {src})")
    print(f"  {'joint':8} {'min':>9} {'max':>9}   {'limits':>16}   {'margin low':>10} {'margin high':>11}")
    for j, name in enumerate(ORDER):
        lo, hi = lim[name]
        if lo_q[j] == math.inf:
            print(f"  {name:8} (no IK solutions)")
            continue
        print(f"  {name:8} {lo_q[j]:+9.2f} {hi_q[j]:+9.2f}   [{lo:+7.2f}, {hi:+7.2f}]   "
              f"{lo_q[j] - lo:10.2f} {hi - hi_q[j]:11.2f}")
    for j, name in enumerate(ORDER):
        if lo_q[j] != math.inf and min(lo_q[j] - lim[name][0], lim[name][1] - hi_q[j]) < 5:
            tight = where_lo[j] if lo_q[j] - lim[name][0] < lim[name][1] - hi_q[j] else where_hi[j]
            print(f"  NOTE: {name} within 5 deg of a limit at {tight}")
    if fails:
        raise AbortCheck(f"preflight: {len(fails)} point(s) fail IK / joint limits, nothing moved; first ones:\n    "
                         + "\n    ".join(fails[:10]))


def precheck(arm, strokes, now, camera=None):
    """Plan and check everything (no motion). -> plan dict; AbortCheck listing every bad stroke."""
    D.check_settings()
    D.bind_limits(arm)                            # wrist range for PEN_LEAN_MAX
    if P.SEG_MM:
        raise AbortCheck("run_drawing streams every goal: set SEG_MM = 0")
    if P.USE_LEAD and P.ACCEL <= 0:
        raise AbortCheck("ACCEL must be > 0")
    if P.TRAVEL_SPEED <= 0 or P.TRAVEL_ACCEL <= 0 or P.LAT_ACCEL <= 0:
        raise AbortCheck("TRAVEL_SPEED, TRAVEL_ACCEL and LAT_ACCEL must be > 0")
    D.HOME_XY = tuple(float(v) for v in arm.cfg["home_hover"])
    plans, bad = [], {}
    off_sheet = sum(not (0 <= X <= PAPER_LONG and 0 <= Y <= PAPER_SHORT) for s in strokes for X, Y in s)
    items = split_all(strokes)
    sps0 = []
    for k, j, n, pts in items:
        try:
            with stroke_params(k):
                sps0.append(D.plan_stroke(pts))
        except ValueError:
            sps0.append(None)
    preflight_joints(arm, items, sps0)
    for (k, j, n, pts), sp0 in zip(items, sps0):
        try:
            if sp0 is None:
                raise ValueError("could not plan the stroke")
            sp = sp0
            sp["before"], sp["after"] = D.check_stroke(arm, sp)
        except (AbortCheck, ValueError) as e:
            first = strokes[k - 1][0]
            bad.setdefault(k, f"stroke {k} ({len(strokes[k - 1])} points, starts ({first[0]:.1f}, {first[1]:.1f}))"
                              + (f", piece {j} of {n}" if n > 1 else "") + f": {e}")
            sp = None
        if sp:
            sp.update(stroke=k, piece=j, npieces=n)
        plans.append(sp)
    trans = []                                           # (kind, time) into each plan after the first
    for a, b in zip(plans, plans[1:]):
        if a is None or b is None:
            trans.append(("travel", 0.0))
            continue
        try:
            if arc_ok(a, b):
                try:
                    trans.append(("arc", D.check_arc_hop(arm, a["last_xy"], b["first_xy"], *arc_args(),
                                                         f"hop to stroke {b['stroke']}")))
                    continue
                except (AbortCheck, ValueError):
                    pass                                 # out of reach: the usual lift / travel / descent
            if b["piece"] > 1:
                trans.append(("hop", D.check_hop(arm, a, b)))
            else:
                trans.append(("travel", D.check_travel(arm, a["last_xy"], b["first_xy"],
                                                       f"travel to stroke {b['stroke']}")))
        except (AbortCheck, ValueError) as e:
            bad.setdefault(b["stroke"], f"stroke {b['stroke']}: {e}")
            trans.append(("travel", 0.0))
    if off_sheet:
        print(f"  WARNING: {off_sheet} point(s) are outside the sheet (0..{PAPER_LONG} x 0..{PAPER_SHORT} mm); "
              f"the surface height there is extrapolated")
    if bad:
        raise AbortCheck(f"{len(bad)} bad stroke(s), nothing moved:\n    "
                         + "\n    ".join(bad[k] for k in sorted(bad)))
    if D.lean_seen["n"]:
        print(f"  NOTE: pen leans up to {D.lean_seen['max']:.1f} deg (PEN_LEAN_MAX {P.PEN_LEAN_MAX:g}) where a vertical "
              f"pen would need the wrist past {D.WRIST_RANGE[0]:.1f}..{D.WRIST_RANGE[1]:.1f} deg")
    if P.TRACE_HEIGHT < 0:
        print(f"  NOTE: TRACE_HEIGHT {P.TRACE_HEIGHT} mm is below the surface (pen pressure)")
    if any(p["piece"] > 1 for p in plans) and P.TRACE_HEIGHT + P.LEAD_DZ <= 0:
        print(f"  NOTE: hops between pieces run at TRACE_HEIGHT + LEAD_DZ = {P.TRACE_HEIGHT + P.LEAD_DZ:g} mm "
              f"above the surface: the pen may stay in contact (raise LEAD_DZ for a clear hop)")

    plan = {"strokes": plans, "trans": trans}
    first, last = plans[0]["before"], plans[-1]["after"]
    if now is not None:
        plan["begin"] = D.plan_begin(arm, now, True, first)
        if plan["begin"]["mode"] != "unpark":
            D.check_approach(arm, plan["begin"]["end"], first, "approach to the first stroke")
    else:
        print("  (offline: start pose unknown; the estimate assumes a direct unpark from rest)")
        plan["begin"] = None
    plan["camera"] = None
    if use_camera() if camera is None else camera:
        plan["camera"] = D.plan_camera(arm, last, CAMERA_POSE_TICKS)
        print(f"  Camera pose: hold {CAMERA_HOLD_S:g} s, then back to {'HOVER' if not plan['camera']['rise'] else str(plan['camera']['rise_h']) + ' mm'} "
              f"and park")
        last, what = plan["camera"]["up"], "the camera return pose"
    else:
        what = "the last stroke end at HOVER"
    plan["park"] = D.precheck_park(arm, last, what)
    return plan


def timing_plan(arm, strokes, now, camera=False):
    """The same plan dict as precheck() for estimate(), without the per-point safety checks (IK and joint limits
    along every stroke, lead, descent, lift and travel), which never change the times. Only the start, camera and
    park moves are planned (they need IK of the first / last stroke at HOVER). For fast estimates; a real run
    always goes through precheck()."""
    D.HOME_XY = tuple(float(v) for v in arm.cfg["home_hover"])
    items = split_all(strokes)
    plans = []
    for k, j, n, pts in items:
        with stroke_params(k):
            sp = D.plan_stroke(pts)
        sp.update(stroke=k, piece=j, npieces=n)
        plans.append(sp)
    hop_h = P.TRACE_HEIGHT + P.LEAD_DZ
    trans = []
    for a, b in zip(plans, plans[1:]):
        if arc_ok(a, b):                                   # same time as D.check_arc_hop
            trans.append(("arc", D.arc_hop_law(a["last_xy"], b["first_xy"], *arc_args())[0]))
        elif b["piece"] > 1:                               # same times as D.check_hop
            if b["lead"]:
                up = 0.0 if D.rises_in_lead(a) else P.HOP_MOVE_TIME
                trans.append(("hop", up + P.HOP_PAUSE + D.travel_law(a["last_xy"], b["first_xy"])[0]))
            else:
                trans.append(("hop", 2 * P.HOP_MOVE_TIME + P.HOP_PAUSE))
        else:                                              # same time as D.check_travel
            trans.append(("travel", D.travel_law(a["last_xy"], b["first_xy"])[0]))
    first = D.paper_ik(*plans[0]["first_xy"], P.HOVER)
    last = D.paper_ik(*plans[-1]["last_xy"], P.HOVER)
    plan = {"strokes": plans, "trans": trans}
    with __import__("contextlib").redirect_stdout(__import__("io").StringIO()):
        plan["begin"] = D.plan_begin(arm, now, True, first) if now is not None else None
        plan["camera"] = D.plan_camera(arm, last, CAMERA_POSE_TICKS, quiet=True) if camera else None
        plan["park"] = D.precheck_park(arm, plan["camera"]["up"] if camera else last, "the end")
    return plan


def use_camera():
    """USE_CAMERA_POSE, or OVERRIDES["USE_CAMERA_POSE"] when given."""
    return bool(OVERRIDES.get("USE_CAMERA_POSE", USE_CAMERA_POSE))


PHASES = ("start", "hold", "descend", "lead_in", "pen_down", "lead_out", "settle", "lift", "travel", "hop",
          "camera", "park")


def estimate(plan):
    """-> dict of estimated times (s) and lengths (mm), from the same timings the run uses, plus "phases": the
    time per phase (PHASES; each streamed phase gets its PHASE_OVERHEAD_S). Phase names follow the log's
    phase labels: hold (PRE_DESCEND_HOLD), descend, lead_in, pen_down (= "path"), lead_out, lift, travel."""
    sps, trans = plan["strokes"], plan["trans"]
    O = PHASE_OVERHEAD_S
    ph = dict.fromkeys(PHASES, 0.0)
    b = plan["begin"]
    if b and b.get("tip_T"):
        start = b["tip_T"]
    elif b is None or b["mode"] == "unpark":
        start = (0 if b and b.get("combined") else P.UNPARK_LIFT_TIME) + P.MOVE_TIME \
            + (P.MOVE_TIME if b and b.get("via") == "home_hover" else 0) \
            + (P.RISE_TIME if b and b.get("descend") else 0)          # down from the safe height to HOVER
    else:
        start = (P.RISE_TIME if b.get("rise") else 0) + P.MOVE_TIME
    ph["start"] = start + O["start"]

    def settle_t(sp):
        return P.SETTLE_TIMEOUT if (sp["kind"] == "line" and not sp["lead"] and P.USE_SETTLE) else 0.0

    lifts = []
    gap_before = []                                     # per stroke: time from leaving the previous one
    for k, sp in enumerate(sps):
        lp = sp["lead"]
        if lp:
            ph["lead_in"] += lp["t_touch"]
            ph["pen_down"] += lp["t_leave"] - lp["t_touch"]
            ph["lead_out"] += lp["T"] - lp["t_leave"] + O["stroke"]
        else:
            ph["pen_down"] += sp["T"] + O["stroke"]
        ph["settle"] += settle_t(sp)
        kind, T = ("travel", 0.0) if k == 0 else trans[k - 1]
        if kind == "hop":
            gap = T + O["hop"]
            ph["hop"] += gap
        elif kind == "arc":                             # one streamed move, no lift / hold / descent
            gap = T + O["travel"]
            ph["hop"] += gap
        else:
            down = P.PRE_DESCEND_HOLD + O["hold"] + P.DESCEND_TIME + O["descend"]
            ph["hold"] += P.PRE_DESCEND_HOLD + O["hold"]
            ph["descend"] += P.DESCEND_TIME + O["descend"]
            tr = T + (O["travel"] if T > 0 else 0.0)
            ph["travel"] += tr if k > 0 else 0.0
            gap = down + (P.LIFT_TIME + O["lift"] + tr if k > 0 else 0.0)
        if k > 0:
            prev = sps[k - 1]
            out = (prev["lead"]["T"] - prev["lead"]["t_leave"] + O["stroke"]) if prev["lead"] else settle_t(prev)
            lifts.append(out + gap + (lp["t_touch"] if lp else 0.0))
    n_lift = 1 + sum(kind == "travel" for kind, _ in trans)       # every stroke end at HOVER (the last one too)
    ph["lift"] = n_lift * (P.LIFT_TIME + O["lift"])
    p = plan["park"]
    if p and p.get("tip"):
        park = p["tip"]["T"] + (P.RISE_TIME if p["rise"] else 0) + P.PARK_HOLD
    elif p and p.get("combined"):
        park = P.MOVE_TIME + (P.RISE_TIME if p["rise"] else 0) + P.PARK_HOLD
    else:
        park = ((len(p["route"]) * P.MOVE_TIME + (P.RISE_TIME if p["rise"] else 0)) if p else P.MOVE_TIME) \
            + P.UNPARK_LIFT_TIME + P.PARK_HOLD
    ph["park"] = park + O["park"]
    cam = plan.get("camera")
    ph["camera"] = ((P.RISE_TIME if cam["rise"] else 0) + 2 * P.MOVE_TIME + CAMERA_HOLD_S + O["camera"]) if cam else 0.0
    total = sum(ph.values())
    pen_len = sum(sp["length"] for sp in sps)
    tr_len = sum(math.dist(a["last_xy"], b["first_xy"]) for a, b, (kind, _) in zip(sps, sps[1:], trans)
                 if kind == "travel")
    return {"start": ph["start"], "pen_down": ph["pen_down"], "travel": ph["travel"], "park": ph["park"],
            "camera": ph["camera"], "total": total, "phases": ph,
            "lifts": lifts, "pen_len": pen_len, "travel_len": tr_len, "n_strokes": len({sp["stroke"] for sp in sps}),
            "hops": sum(kind == "hop" for kind, _ in trans), "arcs": sum(kind == "arc" for kind, _ in trans)}


def plan_file(strokes=None, overrides=None, camera=None, quiet=True, assume_rest=True, checks=True, labels=None):
    """Plan the whole drawing exactly as a run would, without any hardware, and estimate its time.
    strokes: a strokes file (name or path, found like STROKES_FILE; OFFSET / STROKE_LIMIT applied) or a list of
    strokes (paper mm, used as given); None = STROKES_FILE. overrides: config params for this plan (None = this
    file's OVERRIDES; may hold USE_CAMERA_POSE). camera: True / False overrides USE_CAMERA_POSE.
    assume_rest: the arm starts at the rest pose (unpark planned from there), as a real run normally does.
    checks False: timing_plan() instead of precheck() - the same times, about 20x faster, but nothing is checked.
    Same steps as a run: rotate_starts, split, plan_stroke, checks (config.yaml limits only), begin / camera / park,
    estimate(). labels: per-stroke labels for LABEL_OVERRIDES when strokes is a list (a file: its _labels.json).
    -> estimate dict (total, phases, ...). AbortCheck / SystemExit if the drawing cannot be planned."""
    import contextlib
    import io
    global P, LABELS
    over = dict(OVERRIDES if overrides is None else overrides)
    cam = over.pop("USE_CAMERA_POSE", USE_CAMERA_POSE if overrides is not None else use_camera())
    if camera is not None:
        cam = camera
    sink = io.StringIO() if quiet else None
    with contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext():
        P = params.load(over, quiet=True)
        D.use(P, "drawing")
        if strokes is None or isinstance(strokes, (str, Path)):
            path = strokes_path(strokes)
            strokes, stem = load_strokes(path), path.stem
            LABELS = load_labels(path)
        else:
            if labels is not None and len(labels) != len(strokes):
                raise SystemExit(f"plan_file: {len(labels)} labels for {len(strokes)} strokes")
            LABELS = ([lab for s, lab in zip(strokes, labels) if len(s)] if labels is not None and LABEL_OVERRIDES
                      else None)
            strokes = [[(float(x), float(y)) for x, y in s] for s in strokes if len(s)]
            stem = "strokes"
        result.pop("closed", None)
        strokes = rotate_starts(strokes, stem)
        arm = OfflineLimits()
        now = D.rest_pose(arm) if assume_rest else None
        plan = (precheck(arm, strokes, now, camera=bool(cam)) if checks
                else timing_plan(arm, strokes, now, camera=bool(cam)))
        est = estimate(plan)
    est["camera_on"] = bool(cam)
    return est


def log_phases(csv_path):
    """Measured time per phase from a run_drawing log: each run of rows with the same phase label lasts until
    the next run starts. -> ({phase: s} in PHASES names, total s)."""
    import csv
    with open(csv_path) as f:
        rows = list(csv.reader(f))
    hdr, data = rows[1], rows[2:]
    ti, pi = hdr.index("t_s"), hdr.index("phase")
    names = {"unpark": "start", "path": "pen_down"}
    out = {}
    for i, r in enumerate(data):
        t1 = float(data[i + 1][ti]) if i + 1 < len(data) else float(r[ti])
        k = names.get(r[pi], r[pi])
        out[k] = out.get(k, 0.0) + t1 - float(r[ti])
    return out, float(data[-1][ti]) - float(data[0][ti])


def print_phases(est, actual=None, label="estimate"):
    """Per-phase table (s); with actual = {phase: s}: predicted vs actual and the difference."""
    ph = est["phases"]
    rows = [k for k in PHASES if ph[k] or (actual and actual.get(k))]
    if actual:
        print(f"  {'phase':10} {'predicted':>10} {'actual':>10} {'diff':>8}")
        for k in rows:
            a = actual.get(k, 0.0)
            print(f"  {k:10} {ph[k]:10.1f} {a:10.1f} {ph[k] - a:+8.1f}")
        tot = sum(actual.values())
        print(f"  {'total':10} {est['total']:10.1f} {tot:10.1f} {est['total'] - tot:+8.1f}  "
              f"({100 * (est['total'] - tot) / tot:+.1f} %)")
    else:
        print(f"  {label}: " + ", ".join(f"{k} {ph[k]:.1f}" for k in rows) + f"; total {est['total']:.1f} s "
              f"({est['total'] / 60:.1f} min)")


def print_summary(strokes, plan, est):
    n_pts = sum(len(s) for s in strokes)
    dots = sum(sp["kind"] == "dot" for sp in plan["strokes"])
    print(f"\n{len(strokes)} stroke(s), {n_pts} points" + (f" ({dots} single-point dot(s))" if dots else "")
          + (f", {len(plan['strokes'])} pieces after splitting ({est['hops']} hops)" if est["hops"] else ""))
    if est.get("arcs"):
        print(f"  arc hops: {est['arcs']} ({'/'.join(HOP_LABELS)} strokes <= {HOP_MAX_MM:g} mm apart; peak "
              f"{HOP_PEAK_MM:g} mm above the paper, up {HOP_UP_S:g} s / down {HOP_DOWN_S:g} s)")
    print(f"  pen-down length {est['pen_len']:.1f} mm, travel length {est['travel_len']:.1f} mm "
          f"(at HOVER {P.HOVER:g} mm, between strokes)")
    avg_lift = sum(est["lifts"]) / len(est["lifts"]) if est["lifts"] else 0.0
    print(f"  estimated time {est['total']:.1f} s ({est['total'] / 60:.1f} min): start {est['start']:.1f} s, "
          f"pen down {est['pen_down']:.1f} s, travel {est['travel']:.1f} s, "
          + (f"camera pose {est['camera']:.1f} s, " if est["camera"] else "") + f"park {est['park']:.1f} s; "
          f"{avg_lift:.2f} s per pen lift")
    print_phases(est, label="per phase (s)")
    print(f"  {D.corner_line()}")
    print(f"  (SPEED {P.SPEED:g} mm/s, ACCEL {P.ACCEL:g}, LAT_ACCEL {P.LAT_ACCEL:g}, TRAVEL_SPEED "
          f"{P.TRAVEL_SPEED:g} mm/s, descend {P.DESCEND_TIME:g} s, lift {P.LIFT_TIME:g} s, "
          f"hold {P.PRE_DESCEND_HOLD:g} s per stroke)")


# ---------------- run ----------------
result = {}                                   # filled during the run, for the end summary


def run(arm, strokes):
    print(f"Strokes: {result['file'].name}  offset ({OFFSET_X:g}, {OFFSET_Y:g}) mm"
          + (f"  limit {STROKE_LIMIT}" if STROKE_LIMIT is not None else "")
          + ("  DRY_RUN" if DRY_RUN else ""))
    print(f"HOVER={P.HOVER}  TRACE_HEIGHT={P.TRACE_HEIGHT}  SPEED={P.SPEED}  ACCEL={P.ACCEL}  "
          f"LAT_ACCEL={P.LAT_ACCEL}  MOVE_TIME={P.MOVE_TIME}  MAX_STROKE_MM={P.MAX_STROKE_MM}")
    D.print_params(P, "run_drawing")              # surface model, coeffs, z at two points
    print(D.flags_line())
    if LABELS:
        print("Stroke speeds per label (LABEL_OVERRIDES; pen up / down and travel from config):")
        print("\n".join(label_lines()))
    now = D.measured(arm) if isinstance(arm, Arm) else None
    if now is not None:
        print("Current angles: " + " ".join(f"{n} {a:+.2f}" for n, a in zip(ORDER, now)))
    plan = precheck(arm, strokes, now)
    est = estimate(plan)
    print_summary(strokes, plan, est)
    result["est"] = est
    if DRY_RUN:
        print("\nDRY_RUN = True: checked and estimated only; nothing moved.")
        return

    D.LOG_EXTRA_COLS[:] = ["stroke"]
    D.log_extra[:] = [""]
    D.start_motion(arm)
    report = D.Reporter()
    sps = plan["strokes"]
    if plan["begin"]["mode"] == "unpark":
        D.unpark(arm, report, sps[0]["before"])
    D.log_extra[:] = [1]
    D.vertical(arm, P.HOVER, P.RISE_TIME, "rise", report, rise_only=True, record=True)
    D.goto_if_needed(arm, sps[0]["before"], P.MOVE_TIME, report, "approach", record=True)
    trans = plan["trans"]
    for k, sp in enumerate(sps):
        D.log_extra[:] = [sp["stroke"]]
        arc_in = k > 0 and trans[k - 1][0] == "arc"
        arc_out = k + 1 < len(sps) and trans[k][0] == "arc"
        start = "arc" if arc_in else ("hop" if sp["piece"] > 1 else "hover")
        end = "arc" if arc_out else ("hop" if sp["piece"] < sp["npieces"] else "hover")
        if sp["piece"] == 1:
            print(f"--- stroke {sp['stroke']} of {len(strokes)} ({len(strokes[sp['stroke'] - 1])} points"
                  + (f", {sp['npieces']} pieces" if sp["npieces"] > 1 else "") + ")")
        if start == "arc":
            D.arc_hop(arm, sp["first_xy"], report, HOP_PEAK_MM, HOP_UP_S, HOP_DOWN_S)
        elif start == "hover":
            if k > 0:
                D.travel(arm, sp["first_xy"], report)
            D.hold(arm, report, P.PRE_DESCEND_HOLD, record=True, label="hold")
        with stroke_params(sp["stroke"]):
            D.draw_stroke(arm, sp, report, start=start, end=end)
        if end in ("hover", "arc"):
            result["done"] = sp["stroke"]
    D.log_extra[:] = [""]
    print("All strokes drawn.")
    if plan.get("camera"):
        D.camera_pose(arm, report, CAMERA_POSE_TICKS, CAMERA_HOLD_S)


def save_log():
    stem = result["file"].stem
    name = (f"drawing_{stem}_v{D.tag(P.SPEED)}_h{D.tag(P.TRACE_HEIGHT)}_{D.flag_tag()}_{D.gain_tag()}"
            f"_{datetime.now():%Y%m%d_%H%M%S}.csv")
    extra = (f" STROKES_FILE={result['file'].name} OFFSET=({OFFSET_X} {OFFSET_Y}) STROKE_LIMIT={STROKE_LIMIT}")
    if LABELS and HOP_LABELS:
        extra += f" ARC_HOPS: {'/'.join(HOP_LABELS)} max={HOP_MAX_MM} peak={HOP_PEAK_MM} up={HOP_UP_S} down={HOP_DOWN_S}"
    if LABELS:
        extra += " LABEL_OVERRIDES: " + " ".join(f"{lab}:" + "/".join(f"{k}={v}" for k, v in o.items())
                                                 for lab, o in LABEL_OVERRIDES.items() if lab in LABELS)
    return D.save_log(name, extra)


def main():
    global P, LABELS
    over = {k: v for k, v in OVERRIDES.items() if k != "USE_CAMERA_POSE"}   # not a config param: handled here
    P = params.load(over)                         # prints each override: KEY: config -> override
    if "USE_CAMERA_POSE" in OVERRIDES:
        print(f"USE_CAMERA_POSE: {USE_CAMERA_POSE} -> {OVERRIDES['USE_CAMERA_POSE']}")
    D.use(P, "drawing")
    path = strokes_path(sys.argv[1] if len(sys.argv) > 1 else None)   # python3 run_drawing.py [strokes.json]
    strokes = rotate_starts(load_strokes(path), path.stem)
    LABELS = load_labels(path)
    result.update(file=path, strokes=strokes)
    if DRY_RUN:
        try:
            arm = Arm()
        except Exception as e:
            print(f"(robot not connected: {e}; checking against config.yaml limits only)")
            arm = OfflineLimits()
        try:
            run(arm, strokes)
        except AbortCheck as e:
            print(f"\nABORTED: {e}")
        finally:
            if isinstance(arm, Arm):
                arm.close()
            print(f"Preview: {preview(strokes, result.get('closed', []), path.stem, result.get('est'))}")
        return
    try:
        with Arm() as arm:
            D.run_safely(arm, lambda a: run(a, strokes))     # Ctrl+C / error: rise to HOVER, park
            # leaving `with`: 3 s support-the-arm warning (if torque is still on), torque off, port closed
    finally:
        out = save_log() if P.LOG else None
        if out:
            print(f"Log ({len(D.path_log)} rows): {out}")
            cols = {c: [row[k] for row in D.path_log] for k, c in enumerate(D.log_columns())}
            text = summarize(cols, out.name)
            if "est" in result:
                e = result["est"]
                avg = sum(e["lifts"]) / len(e["lifts"]) if e["lifts"] else 0.0
                text += (f"\nEstimate was: total {e['total']:.1f} s, pen down {e['pen_down']:.1f} s, "
                         f"travel {e['travel']:.1f} s, {avg:.2f} s per pen lift; "
                         f"{result.get('done', 0)} of {len(strokes)} stroke(s) finished")
            print("\n" + text)
            summary_path(out).write_text(text + "\n")
            print(f"Summary: {summary_path(out)}")
        elif P.LOG:
            print("Log: nothing recorded.")
        else:
            print("LOG is off: no log and no accuracy summary.")


if __name__ == "__main__":
    main()

"""Rotated starts for closed strokes: begin each closed stroke where every big joint is already moving.

A stroke is closed when its first and last points are within CLOSED_TOL_MM. For a closed stroke:
  1. it is resampled to 1 mm along its path (for the score only; the drawn geometry keeps its points);
  2. IK at every sample; for yaw, shoulder and elbow |d theta / ds| by central differences around the loop;
  3. each joint's |d theta / ds| is divided by its maximum along the stroke;
  4. score at a sample = the minimum over the three joints, then the minimum of that over the next
     ROTATE_WINDOW_MM of path (so every joint keeps moving for the first couple of millimetres);
  5. samples within corner_mm (path distance) of a corner vertex (direction change > corner_deg) are not
     candidates; if none are left, the start is the middle of the longest corner-free stretch;
  6. the candidate with the highest score becomes the new start. The stroke is rebuilt from there in the same
     direction through the original points and closes back on the new start exactly.
Open strokes, stroke order and drawing direction are never changed. If the original start already has the
highest score, the stroke is left as it is.

    new_pts, info = rotate_closed(points, ik_fn, closed_tol, window, corner_deg, corner_mm)
    # ik_fn(X, Y) -> joint angles (deg)
"""
import math

STEP_MM = 1.0
JOINTS = (0, 1, 2)                 # yaw, shoulder, elbow (the wrist follows them)


def is_closed(points, tol):
    return len(points) >= 3 and math.dist(points[0], points[-1]) <= tol


def _loop(points):
    """Closed stroke -> loop vertices (the last point dropped when it repeats the first exactly) and the
    cumulative arc length at each vertex, plus the total loop length (the closing segment included)."""
    v = list(points[:-1]) if math.dist(points[0], points[-1]) < 1e-9 else list(points)
    cum = [0.0]
    for a, b in zip(v, v[1:]):
        cum.append(cum[-1] + math.dist(a, b))
    total = cum[-1] + math.dist(v[-1], v[0])
    return v, cum, total


def _point_at(v, cum, total, s):
    """Point at arc length s (mod total) along the loop."""
    s %= total
    k = max(i for i in range(len(cum)) if cum[i] <= s)
    a, b = v[k], v[(k + 1) % len(v)]
    seg = (cum[k + 1] if k + 1 < len(cum) else total) - cum[k]
    u = 0.0 if seg <= 0 else (s - cum[k]) / seg
    return (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)


def corners(points, corner_deg):
    """Arc-length positions (around the loop, from the stroke start) of the vertices where the path
    direction changes by more than corner_deg (the start / end vertex included, as the loop closes there)."""
    v, cum, total = _loop(points)
    n = len(v)
    out = []
    for i in range(n):
        a, b, c = v[i - 1], v[i], v[(i + 1) % n]
        d1, d2 = (b[0] - a[0], b[1] - a[1]), (c[0] - b[0], c[1] - b[1])
        l1, l2 = math.hypot(*d1), math.hypot(*d2)
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        cosang = max(-1.0, min(1.0, (d1[0] * d2[0] + d1[1] * d2[1]) / (l1 * l2)))
        if math.degrees(math.acos(cosang)) > corner_deg:
            out.append(cum[i])
    return sorted(out), total


def _loop_dist(a, b, total):
    d = abs(a - b) % total
    return min(d, total - d)


def scores(points, ik_fn, window):
    """-> (h, list of sample points, windowed score per sample) for a closed stroke (1 mm resampling)."""
    v, cum, total = _loop(points)
    n = max(3, int(round(total / STEP_MM)))
    h = total / n
    samples = [_point_at(v, cum, total, k * h) for k in range(n)]
    q = [ik_fn(*p) for p in samples]
    norm = []
    for j in JOINTS:
        d = [abs(q[(k + 1) % n][j] - q[k - 1][j]) / (2 * h) for k in range(n)]
        m = max(d)
        norm.append([x / m for x in d] if m > 1e-12 else [1.0] * n)     # a joint that never moves can't limit it
    score = [min(norm[j][k] for j in range(len(JOINTS))) for k in range(n)]
    w = max(0, int(math.ceil(window / h - 1e-9)))
    win = [min(score[(k + i) % n] for i in range(w + 1)) for k in range(n)]
    return h, samples, win


def rebuild(points, s_new):
    """Closed stroke started at arc length s_new instead, same direction, closing on the new start exactly."""
    v, cum, total = _loop(points)
    p0 = _point_at(v, cum, total, s_new)
    order = [i for i in range(len(v)) if cum[i] > s_new] + [i for i in range(len(v)) if cum[i] <= s_new]
    out = [p0] + [v[i] for i in order if math.dist(v[i], p0) > 1e-6]
    return out + [p0]


def _choose(win, allowed):
    """Best candidate index (the original start, index 0, kept on a tie) or None if there is none."""
    cand = [k for k in range(len(win)) if allowed[k]]
    if not cand:
        return None
    best = max(cand, key=lambda k: win[k])
    return 0 if allowed[0] and win[best] <= win[0] + 1e-12 else best


def rotate_closed(points, ik_fn, closed_tol, window, corner_deg=None, corner_mm=0.0):
    """-> (points, info). info None for an open stroke; else {"rotated", "old", "new", "score_old", "score_new",
    "corners", "corner_changed" (the exclusion moved the start), "fallback" (no candidate left: middle of the
    longest corner-free stretch)}. ValueError from ik_fn (out of reach) leaves the stroke unchanged (info["error"])."""
    if not is_closed(points, closed_tol):
        return points, None
    try:
        h, samples, win = scores(points, ik_fn, window)
    except ValueError as e:
        return points, {"rotated": False, "old": tuple(points[0]), "new": tuple(points[0]), "error": str(e),
                        "corners": 0, "corner_changed": False, "fallback": False}
    n = len(win)
    cs, total = corners(points, corner_deg) if corner_deg is not None else ([], 0.0)
    allowed = [all(_loop_dist(k * h, c, total) > corner_mm for c in cs) for k in range(n)]
    free = _choose(win, [True] * n)                       # without the corner exclusion
    k = _choose(win, allowed)
    fallback = k is None
    if fallback:                                          # middle of the longest corner-free stretch
        gaps = [((cs[(i + 1) % len(cs)] - cs[i]) % total or total, cs[i]) for i in range(len(cs))]
        g, c0 = max(gaps)
        s_new = (c0 + g / 2) % total
        k = int(round(s_new / h)) % n
    else:
        s_new = k * h
    info = {"old": tuple(points[0]), "score_old": win[0], "score_new": win[k], "corners": len(cs),
            "corner_changed": fallback or k != free, "fallback": fallback}
    if s_new == 0:
        info.update(rotated=False, new=tuple(points[0]))
        return points, info
    new = rebuild(points, s_new)
    info.update(rotated=True, new=new[0])
    return new, info


if __name__ == "__main__":
    import sys
    failed = 0

    def check(name, ok, detail=""):
        global failed
        print(f"  {'PASS' if ok else 'FAIL'}  {name} {detail}")
        failed += not ok

    sq = [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)]
    check("closed / open detection", is_closed(sq, 0.5) and not is_closed(sq[:-1], 0.5)
          and is_closed([(0, 0), (5, 0), (5, 5), (0.3, 0.2)], 0.5) and not is_closed([(1, 1)], 0.5))
    r = rebuild(sq, 15.0)                        # halfway up the right side
    check("rebuild: starts at the new point, same direction, closes exactly",
          r == [(10.0, 5.0), (10, 10), (0, 10), (0, 0), (10, 0), (10.0, 5.0)], f"({r})")
    r = rebuild(sq, 10.0)                        # exactly on a corner: no duplicate point
    check("rebuild on a vertex: no repeated point", r == [(10.0, 0.0), (10, 10), (0, 10), (0, 0), (10.0, 0.0)], f"({r})")
    _, c1, t1 = _loop(sq)
    _, c2, t2 = _loop(rebuild(sq, 7.3))
    check("rebuild keeps the loop length", abs(t1 - t2) < 1e-9, f"({t1:.6f} vs {t2:.6f})")

    # toy IK: joint 0 moves only with x, joint 1 only with y, joint 2 with both -> on a circle joint 0 is still
    # where the path is vertical (x' = 0) and joint 1 where it is horizontal: the best start is between them
    ik = lambda X, Y: (X, Y, X + Y, 0.0)
    circ = [(50 + 20 * math.cos(2 * math.pi * k / 120), 50 + 20 * math.sin(2 * math.pi * k / 120)) for k in range(121)]
    circ[-1] = circ[0]
    new, info = rotate_closed(circ, ik, 0.5, 2.0)
    ang = math.degrees(math.atan2(new[0][1] - 50, new[0][0] - 50)) % 360
    near = min(abs(ang - a) for a in (45, 135, 225, 315))
    check("circle: start moved off the stalled joint (to ~45 deg between the axes)", info["rotated"]
          and near < 12 and info["score_new"] > 0.5, f"(start at {ang:.1f} deg, score {info['score_old']:.2f} -> "
                                                     f"{info['score_new']:.2f})")
    d0 = (new[1][0] - new[0][0], new[1][1] - new[0][1])
    t = (-(new[0][1] - 50), new[0][0] - 50)      # counter-clockwise tangent at the new start
    check("circle: same direction (counter-clockwise)", d0[0] * t[0] + d0[1] * t[1] > 0)
    check("circle: closes on the new start", new[-1] == new[0])
    s_old = sum(math.dist(a, b) for a, b in zip(circ, circ[1:]))
    s_new = sum(math.dist(a, b) for a, b in zip(new, new[1:]))
    check("circle: same path length", abs(s_old - s_new) < 1e-9, f"({s_old:.6f} vs {s_new:.6f})")
    # corner exclusion: square with the toy IK; corners at 0, 10, 20, 30 mm of its 40 mm loop
    cs, tot = corners(sq, 20)
    check("square corners found (start vertex included)", cs == [0.0, 10.0, 20.0, 30.0] and tot == 40, f"({cs})")
    check("a 64-gon circle has no corners at 20 deg", corners(circ, 20)[0] == [])
    new, info = rotate_closed(sq, ik, 0.5, 2.0, 20, 3.0)
    s0 = (new[0][0], new[0][1])
    d_corner = min(math.dist(s0, c) for c in [(0, 0), (10, 0), (10, 10), (0, 10)])
    check("square: chosen start is more than 3 mm from every corner", info["rotated"] and d_corner > 3 - 1e-9
          and not info["fallback"], f"(start {s0}, {d_corner:.2f} mm from the nearest corner)")
    new, info = rotate_closed(sq, ik, 0.5, 2.0, 20, 5.0)       # 5 mm: every point is within 5 mm of a corner
    check("no candidates left -> middle of the longest corner-free stretch", info["fallback"]
          and new[0] in [(5.0, 0.0), (10.0, 5.0), (5.0, 10.0), (0.0, 5.0)] and info["corner_changed"], f"({new[0]})")
    tri = [(0, 0), (40, 0), (0, 30), (0, 0)]                    # sides 40, 50 (hypotenuse), 30 mm
    new, info = rotate_closed(tri, ik, 0.5, 2.0, 20, 60.0)
    check("fallback picks the longest stretch (middle of the 50 mm side)", info["fallback"]
          and math.dist(new[0], (20.0, 15.0)) < 1e-9, f"({new[0]})")
    line = [(0, 0), (30, 0), (30, 5)]
    check("open stroke never changed", rotate_closed(line, ik, 0.5, 2.0) == (line, None))

    print("ROTATE START TESTS " + ("PASSED" if not failed else f"FAILED ({failed})"))
    sys.exit(1 if failed else 0)

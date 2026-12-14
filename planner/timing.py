"""Time laws for polylines (paper frame, mm): acceleration-limited timing for drawing strokes.

time_law(points, speed, accel, corner_deg) splits the polyline at every vertex where the direction
turns by more than corner_deg. Each piece gets a trapezoidal speed profile, 0 -> speed at `accel`,
cruise, then back to 0; a piece too short to reach `speed` gets a triangular profile. Vertices that
turn by less than corner_deg are passed through at speed. Returns (T, point_at_time).

Curvature limit (lat_accel given): along each piece the path is resampled every ~0.25 mm, the curvature
at each sample comes from the circle through it and its two neighbours, smoothed over ~3 mm of path
(SMOOTH_MM), and the speed is limited to min(speed, sqrt(lat_accel * R)) (straight: R = infinity).
A forward and a backward pass build the speed profile so `accel` holds when slowing into and speeding
out of tight sections (constant acceleration between samples). A piece where the limit never binds
keeps the exact trapezoid above.

Corner speed (corner_dev given, the new rule): the polyline is split only where it turns by more than
corner_deg (pass STOP_DEG); at every other vertex the speed is capped at the junction-deviation speed
sqrt(accel * corner_dev * c / (1 - c)), c = cos(turn / 2), so the sharper the turn the slower, and the
forward / backward accel passes plan the slow-down and speed-up around it (with the curvature limit).

Points may carry extra coordinates (e.g. (X, Y, h) with a height): arc length, speed and corner
angles are measured in XY only (the first two coordinates), and the extra coordinates are
interpolated along. with_leads() builds such a 3D stroke with a lead-in and lead-out, so the
trapezoid's acceleration and deceleration happen in the air.
"""
import bisect
import math

import numpy as np


def _clean(points):
    """Points as float arrays, consecutive duplicates removed."""
    pts = [np.asarray(p, float) for p in points]
    out = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(_xy(p) - _xy(out[-1])) > 1e-9:          # XY length (no pure vertical moves)
            out.append(p)
    return out


def _xy(p):
    return p[:2]


def turn_deg(a, b, c):
    """Direction change at vertex b of a -> b -> c in XY, degrees (0 = straight on)."""
    u, v = _xy(b) - _xy(a), _xy(c) - _xy(b)
    cosang = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    return math.degrees(math.acos(min(1.0, max(-1.0, cosang))))


def split_at_corners(points, corner_deg):
    """-> list of pieces (each a list of points); consecutive pieces share their corner vertex."""
    pts = _clean(points)
    pieces = [[pts[0]]]
    for k in range(1, len(pts)):
        pieces[-1].append(pts[k])
        if k < len(pts) - 1 and turn_deg(pts[k - 1], pts[k], pts[k + 1]) > corner_deg:
            pieces.append([pts[k]])
    return pieces


def arc(points):
    """-> (length, point_at(s)) for XY arc length s along the polyline (extra coordinates interpolated)."""
    pts = _clean(points)
    segs = [(a, b, float(np.linalg.norm(_xy(b) - _xy(a)))) for a, b in zip(pts, pts[1:])]
    cum = np.cumsum([0.0] + [L for _, _, L in segs])
    total = float(cum[-1])

    def point_at(s):
        if not segs:
            return pts[0].copy()
        s = min(max(s, 0.0), total)
        k = min(bisect.bisect_right(cum, s) - 1, len(segs) - 1)
        a, b, L = segs[k]
        return a + (b - a) * ((s - cum[k]) / L)
    return total, point_at


def trapezoid(L, vmax, accel):
    """Rest-to-rest profile over distance L -> (T, s(t), v(t), peak speed)."""
    if L <= 0:
        return 0.0, (lambda t: 0.0), (lambda t: 0.0), 0.0
    d_acc = vmax * vmax / (2 * accel)
    if 2 * d_acc <= L:                                     # trapezoid: reaches vmax
        vp, ta, tc = vmax, vmax / accel, (L - 2 * d_acc) / vmax
    else:                                                  # triangle: too short to reach vmax
        vp = math.sqrt(accel * L)
        ta, tc = vp / accel, 0.0
    T = 2 * ta + tc

    def s(t):
        t = min(max(t, 0.0), T)
        if t < ta:
            return 0.5 * accel * t * t
        if t < ta + tc:
            return 0.5 * accel * ta * ta + vp * (t - ta)
        td = T - t
        return L - 0.5 * accel * td * td

    def v(t):
        if t <= 0 or t >= T:
            return 0.0
        if t < ta:
            return accel * t
        if t < ta + tc:
            return vp
        return accel * (T - t)
    return T, s, v, vp


RESAMPLE_MM = 0.25                   # curvature sample spacing (max)
SMOOTH_MM = 3.0                      # curvature moving-average window along the path


def curvature_vlim(L, point_at, speed, lat_accel):
    """Curvature speed limit along one piece -> (s_grid, v_lim): samples every <= RESAMPLE_MM, curvature from
    the circle through each sample and its neighbours, smoothed over SMOOTH_MM, v_lim = min(speed,
    sqrt(lat_accel * R)) (lat_accel None: v_lim = speed everywhere)."""
    n = max(2, math.ceil(L / RESAMPLE_MM))
    s_grid = np.linspace(0.0, L, n + 1)
    if not lat_accel:
        return s_grid, np.full(n + 1, float(speed))
    P = np.array([_xy(point_at(s)) for s in s_grid])
    kappa = np.zeros(n + 1)
    a, b, c = P[:-2], P[1:-1], P[2:]
    ab, bc, ca = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1))
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    den = ab * bc * ca
    kappa[1:-1] = np.where(den > 1e-12, 2.0 * cross / np.maximum(den, 1e-12), 0.0)
    kappa[0], kappa[-1] = kappa[1], kappa[-2]
    w = max(1, int(round(SMOOTH_MM / (L / n))))
    if w > 1:
        kernel = np.ones(w) / w
        pad = np.pad(kappa, (w // 2, w - 1 - w // 2), mode="edge")
        kappa = np.convolve(pad, kernel, mode="valid")
    with np.errstate(divide="ignore"):
        return s_grid, np.minimum(speed, np.sqrt(lat_accel / np.maximum(kappa, 1e-300)))


def junction_speed(turn, accel, dev):
    """Junction-deviation corner speed (the usual GRBL / Marlin rule) for a direction change of `turn` deg:
    the fastest speed whose centripetal acceleration `accel` stays within a circle that deviates `dev` mm from
    the corner vertex. v^2 = accel * dev * c / (1 - c), c = cos(turn / 2) (= sin of half the inner angle).
    Straight on (turn 0) -> infinity; the sharper the turn, the slower."""
    c = math.cos(math.radians(turn) / 2)
    if c >= 1.0 - 1e-12:
        return math.inf
    return math.sqrt(max(accel * dev * c / (1.0 - c), 0.0))


def junction_profile(L, point_at, speed, accel, lat_accel, junctions):
    """Speed profile over one piece (rest to rest): curvature limit (lat_accel, may be None) plus a speed cap
    at each vertex junctions = [(s, v_max)]. -> (T, s(t), v(t), peak speed)."""
    s_c, v_c = curvature_vlim(L, point_at, speed, lat_accel)
    js = np.array([s for s, _ in junctions], float)
    s_grid = np.unique(np.concatenate([s_c, js]))
    v_lim = np.interp(s_grid, s_c, v_c)
    for s, vj in junctions:
        k = int(np.argmin(np.abs(s_grid - s)))
        v_lim[k] = min(v_lim[k], vj)
    T, s_of, v_of = limits_profile(s_grid, v_lim, np.full(len(s_grid), float(accel)))
    peak = max(v_of(t) for t in np.linspace(0, T, 200)) if T > 0 else 0.0
    return T, s_of, v_of, peak


def curvature_profile(L, point_at, speed, accel, lat_accel):
    """Speed profile over one piece (rest to rest) with the curvature limit. -> None if the limit
    never binds (use the trapezoid), else (T, s(t), v(t), peak speed)."""
    n = max(2, math.ceil(L / RESAMPLE_MM))
    s_grid = np.linspace(0.0, L, n + 1)
    P = np.array([_xy(point_at(s)) for s in s_grid])
    kappa = np.zeros(n + 1)
    a, b, c = P[:-2], P[1:-1], P[2:]                       # circle through each sample and its neighbours
    ab, bc, ca = (np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1))
    cross = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])   # 2 * triangle area
    den = ab * bc * ca
    kappa[1:-1] = np.where(den > 1e-12, 2.0 * cross / np.maximum(den, 1e-12), 0.0)  # 1/R = 4 area / (abc)
    kappa[0], kappa[-1] = kappa[1], kappa[-2]
    w = max(1, int(round(SMOOTH_MM / (L / n))))            # samples in the smoothing window
    if w > 1:
        kernel = np.ones(w) / w
        pad = np.pad(kappa, (w // 2, w - 1 - w // 2), mode="edge")
        kappa = np.convolve(pad, kernel, mode="valid")
    with np.errstate(divide="ignore"):
        v_lim = np.minimum(speed, np.sqrt(lat_accel / np.maximum(kappa, 1e-300)))
    if np.all(v_lim >= speed - 1e-9):
        return None
    ds = L / n
    v = v_lim.copy()
    v[0] = v[-1] = 0.0
    for i in range(1, n + 1):                              # forward: accelerate at most `accel`
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * accel * ds))
    for i in range(n - 1, -1, -1):                         # backward: brake at most `accel`
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * accel * ds))
    dt = 2 * ds / np.maximum(v[:-1] + v[1:], 1e-12)        # constant acceleration in each interval
    t_grid = np.concatenate([[0.0], np.cumsum(dt)])
    acc = (v[1:] ** 2 - v[:-1] ** 2) / (2 * ds)
    T = float(t_grid[-1])

    def _k(t):
        return min(max(int(np.searchsorted(t_grid, t, side="right")) - 1, 0), n - 1)

    def s_of(t):
        t = min(max(t, 0.0), T)
        k = _k(t)
        tau = t - t_grid[k]
        return float(min(s_grid[k] + v[k] * tau + 0.5 * acc[k] * tau * tau, s_grid[k + 1]))

    def v_of(t):
        if t <= 0 or t >= T:
            return 0.0
        k = _k(t)
        return float(max(v[k] + acc[k] * (t - t_grid[k]), 0.0))
    return T, s_of, v_of, float(v.max())


def limits_profile(s_grid, v_lim, a_lim):
    """Fastest rest-to-rest motion along a path parameter s (any units) sampled at s_grid, with a speed
    limit v_lim[i] and an acceleration limit a_lim[i] (both in s units) at each sample: forward and
    backward pass, constant acceleration between samples. -> (T, s(t), v(t))."""
    s_grid = np.asarray(s_grid, float)
    n = len(s_grid) - 1
    ds = np.diff(s_grid)
    v = np.minimum(np.asarray(v_lim, float), 1e12)
    a_lim = np.asarray(a_lim, float)
    v[0] = v[-1] = 0.0
    for i in range(1, n + 1):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * a_lim[i - 1] * ds[i - 1]))
    for i in range(n - 1, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * a_lim[i] * ds[i]))
    dt = 2 * ds / np.maximum(v[:-1] + v[1:], 1e-12)
    t_grid = np.concatenate([[0.0], np.cumsum(dt)])
    acc = (v[1:] ** 2 - v[:-1] ** 2) / (2 * np.maximum(ds, 1e-15))
    T = float(t_grid[-1])

    def _k(t):
        return min(max(int(np.searchsorted(t_grid, t, side="right")) - 1, 0), n - 1)

    def s_of(t):
        t = min(max(t, 0.0), T)
        k = _k(t)
        tau = t - t_grid[k]
        return float(min(s_grid[k] + v[k] * tau + 0.5 * acc[k] * tau * tau, s_grid[k + 1]))

    def v_of(t):
        if t <= 0 or t >= T:
            return 0.0
        k = _k(t)
        return float(max(v[k] + acc[k] * (t - t_grid[k]), 0.0))
    return T, s_of, v_of


def piece_junctions(pts, accel, dev):
    """Inner vertices of one piece -> [(arc length s, junction speed)] where the speed cap is finite."""
    out, s = [], 0.0
    for k in range(1, len(pts) - 1):
        s += float(np.linalg.norm(_xy(pts[k]) - _xy(pts[k - 1])))
        v = junction_speed(turn_deg(pts[k - 1], pts[k], pts[k + 1]), accel, dev)
        if v < math.inf:
            out.append((s, v))
    return out


def time_law(points, speed, accel, corner_deg, lat_accel=None, corner_dev=None):
    """Polyline -> (T, point_at_time). point_at_time(t) for t in [0, T] (clamped outside).
    point_at_time.pieces lists (t_start, t_end, length_mm, peak_speed) per piece.
    lat_accel (mm/s^2): curvature speed limit sqrt(lat_accel * R) inside each piece (None = off).
    corner_dev None (old rule): full stop at every vertex turning more than corner_deg, other vertices at speed.
    corner_dev (mm, new rule): full stop only above corner_deg (pass STOP_DEG); every other vertex is capped at
    its junction-deviation speed junction_speed(turn, accel, corner_dev), the accel ramps planned around it."""
    if speed <= 0 or accel <= 0:
        raise ValueError("speed and accel must be > 0")
    if lat_accel is not None and lat_accel <= 0:
        raise ValueError("lat_accel must be > 0")
    if corner_dev is not None and corner_dev <= 0:
        raise ValueError("corner_dev must be > 0")
    pieces = []
    t0 = s0 = 0.0
    for pts in split_at_corners(points, corner_deg):
        L, point_at = arc(pts)
        junctions = piece_junctions(_clean(pts), accel, corner_dev) if (corner_dev and L > 0) else []
        if junctions and any(v < speed for _, v in junctions):
            prof = junction_profile(L, point_at, speed, accel, lat_accel, junctions)
        else:
            prof = curvature_profile(L, point_at, speed, accel, lat_accel) if (lat_accel and L > 0) else None
        T, s, v, vp = prof if prof else trapezoid(L, speed, accel)
        pieces.append((t0, T, s, point_at, L, vp, s0, v))
        t0 += T
        s0 += L
    total = t0
    starts = [p[0] for p in pieces]

    def _piece(t):
        t = min(max(t, 0.0), total)
        return t, pieces[max(0, bisect.bisect_right(starts, t) - 1)]

    def point_at_time(t):
        t, (ts, T, s, point_at, *_) = _piece(t)
        return point_at(s(t - ts))

    def s_at_time(t):
        """XY arc length travelled at time t."""
        t, (ts, T, s, point_at, L, vp, s0, v) = _piece(t)
        return s0 + s(t - ts)

    def speed_at_time(t):
        t, (ts, T, s, point_at, L, vp, s0, v) = _piece(t)
        return v(t - ts)

    def time_at_s(target):
        """First time the XY arc length reaches `target` (bisection; s_at_time is monotonic)."""
        lo, hi = 0.0, total
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if s_at_time(mid) < target else (lo, mid)
        return hi
    point_at_time.pieces = [(ts, ts + T, L, vp) for ts, T, _, _, L, vp, _, _ in pieces]
    point_at_time.s_at_time = s_at_time
    point_at_time.speed_at_time = speed_at_time
    point_at_time.time_at_s = time_at_s
    return total, point_at_time


def unit(a, b):
    d = np.asarray(b, float)[:2] - np.asarray(a, float)[:2]
    return d / np.linalg.norm(d)


def with_leads(points, trace_h, lead_mm, lead_dz, lead_out_mm=None):
    """2D stroke -> (3D points (X, Y, h), s_touch, s_leave).
    Lead-in: from lead_mm before the start (back along the start direction) at trace_h + lead_dz,
    descending linearly to trace_h exactly at the stroke start. Lead-out: lead_out_mm (None = lead_mm)
    past the end along the final tangent, rising linearly to trace_h + lead_dz; lead_out_mm <= 0: no
    lead-out (the extended stroke ends on the stroke end at trace_h; the caller lifts straight up).
    s_touch / s_leave are the XY arc lengths where the pen reaches / leaves trace_h."""
    lead_out_mm = lead_mm if lead_out_mm is None else lead_out_mm
    pts = [np.asarray(p, float) for p in _clean(points)]
    if len(pts) < 2:
        raise ValueError("a stroke needs at least two distinct points")
    u0, u1 = unit(pts[0], pts[1]), unit(pts[-2], pts[-1])
    start = pts[0] - lead_mm * u0
    out = [(*start, trace_h + lead_dz)] + [(*p, trace_h) for p in pts]
    if lead_out_mm > 0:
        out.append((*(pts[-1] + lead_out_mm * u1), trace_h + lead_dz))
    stroke_len = sum(float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:]))
    return out, lead_mm, lead_mm + stroke_len


if __name__ == "__main__":
    # quick checks
    sq = [(0, 0), (80, 0), (80, 80), (0, 80), (0, 0)]
    T, f = time_law(sq, 25, 100, 20)
    d_acc = 25 ** 2 / 200
    T_side = 2 * 25 / 100 + (80 - 2 * d_acc) / 25
    print(f"square 80 mm, 25 mm/s, 100 mm/s^2: T = {T:.3f} s (expected {4 * T_side:.3f}), "
          f"{len(f.pieces)} pieces")
    assert abs(T - 4 * T_side) < 1e-9 and len(f.pieces) == 4
    assert np.allclose(f(0), (0, 0)) and np.allclose(f(T), (0, 0)) and np.allclose(f(T_side), (80, 0))
    T2, f2 = time_law([(0, 0), (4, 0)], 25, 100, 20)       # too short for 25 mm/s: triangle
    print(f"4 mm line: T = {T2:.3f} s, peak {f2.pieces[0][3]:.1f} mm/s (triangle, expected {2 * math.sqrt(4 / 100):.3f} s)")
    assert abs(T2 - 2 * math.sqrt(4 / 100)) < 1e-9
    T3, f3 = time_law([(0, 0), (50, 0), (100, 5)], 25, 100, 20)   # 5.7 deg bend: one piece
    assert len(f3.pieces) == 1
    # leads: lead-in / lead-out belong to the first / last piece (no corner stop at touchdown)
    P3, s_touch, s_leave = with_leads(sq, 0.0, 2.0, 2.0)
    T4, f4 = time_law(P3, 25, 100, 20)
    assert len(f4.pieces) == 4, f4.pieces
    t_touch, t_leave = f4.time_at_s(s_touch), f4.time_at_s(s_leave)
    assert np.allclose(f4(t_touch), (0, 0, 0), atol=1e-6) and np.allclose(f4(0), (-2, 0, 2))
    assert np.allclose(f4(T4), (0, -2, 2)) and np.allclose(f4(t_leave), (0, 0, 0), atol=1e-6)
    print(f"square with 2 mm leads: T = {T4:.3f} s, touchdown at {f4.speed_at_time(t_touch):.1f} mm/s, "
          f"liftoff at {f4.speed_at_time(t_leave):.1f} mm/s")
    # separate lead-in / lead-out lengths; lead-out 0 = ends on the stroke end at trace height
    P7, st7, sl7 = with_leads(sq, 0.0, 1.5, 2.0, 0.3)
    assert np.allclose(P7[0], (-1.5, 0, 2)) and np.allclose(P7[-1], (0, -0.3, 2)) and st7 == 1.5 and sl7 == 321.5
    P8, st8, sl8 = with_leads(sq, 0.0, 1.5, 2.0, 0.0)
    assert np.allclose(P8[-1], (0, 0, 0)) and len(P8) == len(P7) - 1 and sl8 == 321.5
    T8, f8 = time_law(P8, 25, 100, 20)
    assert np.allclose(f8(T8), (0, 0, 0)) and abs(f8.time_at_s(sl8) - T8) < 1e-6
    assert with_leads(sq, 0.0, 2.0, 2.0) == with_leads(sq, 0.0, 2.0, 2.0, 2.0)
    print("lead-in 1.5 / lead-out 0.3 mm and lead-out 0 (straight lift) OK")
    # curvature limit: straight square unchanged; a 20 mm radius circle runs at sqrt(50 * 20) = 31.6 > 25
    T5, f5 = time_law(sq, 25, 100, 20, lat_accel=50)
    assert T5 == T, (T5, T)
    circ = [(10 * math.cos(a), 10 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64)]   # R = 10 mm
    T6, f6 = time_law(circ, 25, 100, 20, lat_accel=50)
    v_cap = math.sqrt(50 * 10)
    mid = [f6.speed_at_time(t) for t in np.linspace(0.3 * T6, 0.7 * T6, 50)]
    assert max(mid) <= v_cap * 1.03 and min(mid) >= v_cap * 0.9, (min(mid), max(mid), v_cap)
    assert np.allclose(f6(T6), circ[-1], atol=1e-6)
    ts = np.linspace(0, T6, 400)                            # accel respected (finite differences)
    vs = np.array([f6.speed_at_time(t) for t in ts])
    assert np.all(np.abs(np.diff(vs)) / (ts[1] - ts[0]) <= 100 * 1.05)
    print(f"R 10 mm circle, 25 mm/s, LAT_ACCEL 50: cruise {np.mean(mid):.2f} mm/s (cap {v_cap:.2f}), "
          f"T = {T6:.2f} s vs {T6_nolim:.2f} s without the limit" if (T6_nolim := time_law(circ, 25, 100, 20)[0]) else "")
    # corner speed (new rule): square corners (90 deg < STOP_DEG 100) are passed at the junction speed, not stopped
    vj = junction_speed(90, 100, 0.05)
    T9, f9 = time_law(sq, 25, 100, 100, corner_dev=0.05)
    t_c = f9.time_at_s(80)
    assert len(f9.pieces) == 1 and abs(f9.speed_at_time(t_c) - vj) < 0.05 * vj, (f9.speed_at_time(t_c), vj)
    assert T9 < T and np.allclose(f9(T9), (0, 0), atol=1e-6)
    T10, f10 = time_law([(0, 0), (10, 0), (0, 0.1)], 25, 100, 100, corner_dev=0.05)   # ~180 deg: full stop
    assert len(f10.pieces) == 2
    assert junction_speed(0, 100, 0.05) == math.inf and junction_speed(10, 100, 0.05) > junction_speed(60, 100, 0.05)
    print(f"corner speed: square 80 mm T = {T9:.3f} s (old rule {T:.3f} s), 90 deg corner at {vj:.2f} mm/s; "
          f"junction speed 10/20/60 deg: {junction_speed(10, 100, 0.05):.1f} / {junction_speed(20, 100, 0.05):.1f} / "
          f"{junction_speed(60, 100, 0.05):.1f} mm/s")
    print("TIMING CHECKS PASSED")

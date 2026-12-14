"""AI line drawing (PNG from ChatGPT) -> robot strokes.json, trimmed to a time budget.

Run with the play button (settings below), or:  python3 portrait/drawing_to_strokes.py [drawing.png ...]
Outputs in OUT_DIR/<drawing name>/<YYYYmmdd_HHMMSS>[_RUN_TAG]/ (OUTPUT_MODE "new", like photo_to_strokes.py;
latest.txt names the newest) or straight in OUT_DIR/<drawing name>/ (OUTPUT_MODE "overwrite"):
  strokes.json         list of strokes, each a list of [x, y] paper mm (the face_strokes.json format)
  strokes_labels.json  region per stroke (face / hair / clothing / fill)
  preview.png          true-scale render on the page (pen width PEN_MM), turned for viewing (head up; landscape
                       drawings stay landscape)
  preview_order.png    same with travel moves (red) and stroke starts (green)
  compare.png          original drawing | traced result rotated back, side by side
  pupils_<PUPIL_FILL>.png   true-scale zoom of both pupils
  EXTRA_PREVIEWS: also smoothing_compare.png, smoothing_crops.png (eyes, mouth, hair patch), smoothing_turns.png
                       (old final step vs the corner-keeping smoothing) and pupils_<option>.png / pupils_all.png
  stats.txt            counts, lengths, time estimate per phase, speed report, what was removed
PUPIL_TEST: also pupil_test.json (project root, for run_drawing; a copy in the run folder) + previews in
OUT_DIR/pupil_test/<run folder>/.

Pipeline (image px, y down, until placement):
  1 binarize       grayscale, Otsu: ink = dark
  2 fills          pixels deeper than FILL_MIN_R_MM are solid fills; pupils (GEOMETRIC_PUPILS) become exact
                   circles filled by PUPIL_FILL with one shared highlight, other fills concentric loops
  3 lines          the rest is skeletonized and traced into polylines (straight through junctions)
  4 cleanup        smooth, join ends (JOIN_MM / JOIN_ANGLE_DEG; hair also joins at HAIR_JOIN_MM, any angle),
                   drop short strokes; final step SMOOTH_CORNERS: real corners (> REAL_CORNER_DEG within
                   REAL_CORNER_MM) kept sharp, each section between them a smoothing spline, resampled at
                   SMOOTH_STEP_MM, joined back into the same stroke (stroke count unchanged)
  5 place          rotate ROTATE_DEG, fit into DRAW_BOX (paper mm); pupils placed, other lines clipped out
  6 time fitting   run_drawing.plan_file (the planner and estimate run_drawing uses, no hardware) with
                   EST_OVERRIDES; lowest score (region weight x sqrt(length)) removed until <= TARGET_MIN
  7 order          ORDER_GROUPS in turn (pupils = face), nearest neighbour, 2-opt until converged + or-opt
Face region: an ellipse from the two pupils (the two largest round fills).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import cv2

# ---------------------------------------------------------------- settings
DRAWINGS = "portrait/ai_drawings"     # files or folders, relative to the project root (or pass them on the command line)
OUT_DIR = "portrait/traces"           # results go to OUT_DIR/<drawing name>/ ...
OUTPUT_MODE = "new"                   # ... "new": in a new OUT_DIR/<drawing name>/<YYYYmmdd_HHMMSS>[_RUN_TAG]/ folder
                                      #   (never reused; OUT_DIR/<drawing name>/latest.txt names the newest);
                                      #   "overwrite": straight into OUT_DIR/<drawing name>/ (replaces the last run)
RUN_TAG = ""                          # optional label appended to the run folder name

PAPER = "letter"                      # sheet: "letter" (8.5 x 11 in) or "canvas" (9 x 12 in): sets PAPER_LONG / SHORT
                                      #   and DRAW_BOX from PAPERS; None: use those two settings as given
PAPERS = {"letter": (279.4, 215.9, (10, 10, 269.4, 205.9)),   # long, short (mm), DRAW_BOX (MARGIN_MM more inside:
          "canvas": (304.8, 228.6, (25, 25, 279.8, 197.7))}  #   letter lines >= 15 mm from every edge); the canvas
                                                             #   box passes run_drawing's checks
DRAW_BOX = (25, 25, 255, 185)         # x0, y0, x1, y1 paper mm (PAPER None)
ROTATE_DEG = 90                       # top of the head toward small X, the robot's left (drawings taller than wide);
                                      #   -90: toward +X
ROTATE_DEG_LANDSCAPE = 0              # drawings wider than tall (group pictures): fill the sheet directly
MARGIN_MM = 5
PEN_MM = 0.5                          # real line width (scans: about 0.45-0.5 mm)

# time: run_drawing.plan_file plans the strokes exactly as run_drawing would (no hardware) for the estimate and
# the trimming to TARGET_MIN; the same estimate run_drawing prints
TARGET_MIN = 6                 # drawing time budget (min): "config" = config.yaml portrait.target_min; a number
                                      #   or None here overrides it. None = no limit: nothing trimmed, only what the
                                      #   robot cannot draw (specks, fragments under the minimum sizes) is removed
EST_OVERRIDES = {}                    # config.yaml params for the estimate, like run_drawing's OVERRIDES ({} = config);
                                      #   "run_drawing" = run_drawing.py's own OVERRIDES and USE_CAMERA_POSE
EST_CAMERA = False                    # include the camera pose in the estimate (ignored with "run_drawing")
SPEED_REPORT = []                     # extra estimates of the final strokes, e.g. [("SPEED 35", {"SPEED": 35})]
                                      #   (on top of EST_OVERRIDES), printed at the end; [] = none
EXTRA_PREVIEWS = False                # True: also the smoothing before / after images and every PUPIL_FILL option
ORDER_GROUPS = ["face", "hair", "clothing"]   # drawn group by group (pupils count as face); 2-opt + or-opt inside

# line cleanup
SMOOTH_MM = 1.2
JOIN_MM = 2.0                         # join ends this close if the direction change is < JOIN_ANGLE_DEG
JOIN_ANGLE_DEG = 50
HAIR_JOIN_MM = 1.2                    # in the hair, ends this close are joined at any angle (pen stays down)
MIN_STROKE_MM = 3.0                   # face and clothing
HAIR_MIN_MM = 6.0                     # hair
TEXTURE_MIN_MM = 4.0                  # strokes inside dense texture (beard)
TEXTURE_DENSITY = 0.30                # ink fraction in a TEXTURE_WIN_MM window that marks texture
TEXTURE_WIN_MM = 4.0
LOW_HAIR_MIN_MM = 15.0                # hair strokes below the eyes shorter than this are dropped (side wisps)
EDGE_WISP_MM = 10.0                   # short face strokes on the face contour below the eyes are dropped (wisps)
EDGE_BRIDGE_MM = 6.0                  # face-contour ends this close (and direction change < EDGE_BRIDGE_DEG) are bridged
EDGE_BRIDGE_DEG = 50
HOOK_MM = 0.0                         # face-contour stroke ends that turn > HOOK_DEG within this length are trimmed
HOOK_DEG = 50
SPUR_MM = 0.0                         # skeleton dead-end branches shorter than this are cut before tracing ...
EDGE_SPUR_MM = 0.0                    # ... and on the face contour below the eyes (hair wisps crossing the jaw),
CONTOUR_DEG = 25                      #     unless the branch runs within this angle of the face contour
SPOT_MM = 0.0                         # drop any stroke whose bounding box diagonal is under this (skin spots, moles)
SIMPLIFY_MM = 0.15                    # old final step (SMOOTH_CORNERS False): Douglas-Peucker tolerance ...
RESAMPLE_MM = 1.0                     # ... then resample at this step (also the feature curves' step)
SMOOTH_CORNERS = True                 # final step: smooth between real corners (below); False: the old step above
REAL_CORNER_DEG = 60                  # a real corner: direction change over this ...
REAL_CORNER_MM = 1.5                  # ... within this much path (kept sharp; each section between is smoothed)
SMOOTH_TOL_MM = 0.04                  # smoothing spline: RMS distance allowed from the traced line
                                      #   (0.04: worst stroke ~0.25 mm off, half the pen; larger = fewer turns)
SMOOTH_STEP_MM = 0.5                  # resample step after smoothing
TURN_DEG, TURN_MM = 20, 1.0           # reported: places turning more than TURN_DEG within TURN_MM (before / after)

# fills
FILL_MIN_R_MM = 1.6                   # ink deeper than this (distance to paper, mm) is a solid fill (pupils)
FILL_MIN_MM2 = 2.0                    # smaller fills are ignored
FILL_PITCH_MM = 0.6

# region weights for time fitting
W_FACE, W_HAIR, W_CLOTHING = 1.6, 0.75, 0.9
W_SILHOUETTE = 2.0                    # x weight for hair strokes along the hair mass outline (the head shape)
MASS_DENSITY = 0.12                   # ink fraction (TEXTURE_WIN_MM window) that counts as hair mass
SILHOUETTE_BAND_MM = 2.5
SCORE_CAP_MM = 40                     # score = weight x sqrt(min(length, cap)): long strokes survive everywhere

# layout (the analysis above always runs at the reference scale of ANALYSIS_BOX, so every cleanup threshold
# behaves the same whatever the final size; only the final placement uses DRAW_BOX)
ANALYSIS_BOX = (30, 30, 250, 180)     # the inner box the cleanup thresholds were tuned in (letter page, margins included)
PAPER_LONG, PAPER_SHORT = 279.4, 215.9  # sheet size along X, Y (PAPER None; previews / margins)
FIT = "content"                       # "content": fit the strokes themselves (no empty image border); "frame": fit
                                      #   the whole image frame
BOTTOM_CROP = 0.0                     # fraction of the image height cut off the bottom (shirt), 0 = none
HEAD_SCALE = 1.0                      # > 1 enlarges the head (above the chin) relative to the body
NECK_BLEND = 0.5                      # x pupil distance below the chin over which the enlargement fades out

# pupils: replaced by exact circles, filled (PUPIL_FILL) leaving the highlight white
GEOMETRIC_PUPILS = True
PUPIL_FILL = "spiral_center"          # "spiral_center": one inward spiral about the pupil center, detoured around the
                                      #   highlight (best on paper) | "spiral": turns blending from the pupil edge in
                                      #   to a full circle around the highlight (tried: its crowded turns on the near
                                      #   side over-ink and shrink the highlight) | "rings": concentric rings to the center | "rings_zigzag":
                                      #   PUPIL_EDGE_RINGS rings, then a diagonal zigzag of straight lines
PUPIL_PITCH_MM = 0.3                  # ring / line / spiral spacing (pen 0.5 mm, so neighbours overlap)
PUPIL_EDGE_RINGS = 2                  # rings_zigzag: rings around the edge before the zigzag
ZIGZAG_DEG = 45                       # rings_zigzag: line direction (paper frame; diagonal, not along X or Y)
SPIRAL_END_R_MM = 0.5                 # spiral / spiral_center without a highlight: ends at this radius
HIGHLIGHT = True                      # keep the white highlight if it is big enough to survive the pen
HIGHLIGHT_MIN_R_MM = 0.9              # highlight hole radius at least this (paper mm), before pen clearance;
                                      #   one highlight for both eyes: same relative offset and radius in each pupil
PUPIL_CLEAR_MM = 0.3                  # other lines stop this far outside the pupil edge (pen overlap closes it)
PUPIL_MASK_PAD = 1.0                  # x line half-width masked around the pupil before tracing (no lid dips)
PUPIL_SNAP_MM = 0.0                   # lower-lid points within this of the pupil edge are pulled onto it (no dips)
LID_STRAIGHTEN = "none"               # "none" | "both" | "low_y" | "high_y": eyes whose lower lid gets its dip
LID_DIP_MM = 1.5                      #   under the pupil (points within this of the pupil edge) replaced by a straight line
EYE_MIN_MM = 4.0                      # after clipping, pieces shorter than this within 3 pupil radii are dropped
# face features: MediaPipe face landmarks found on the drawing itself (lightly blurred) give the eyes, irises,
# eyebrows, nose, lips and face outline (falls back to the pupil-pair ellipse if no face is found)
USE_LANDMARKS = True
MAX_FACES = 6                         # faces looked for (group drawings); features / pupils handled for each
FACE_REF_IPD_MM = 30                  # face rules' mm sizes (lash cut, short bits, outline clearance, beard window, edge
                                      #   wisps) are for faces with eyes at least this far apart (reference scale);
                                      #   smaller faces (group drawings) scale them by eye distance / this
EYE_WRINKLES_MAX = 1                  # wrinkle lines kept around each eye (outside the eye itself; the
                                      #   strongest by width x length); the rest are dropped (crow's feet)
SMILE_TRIM = 0.15                     # nose-to-mouth lines lose this fraction of their length at each end (white space
                                      #   at the nose and the mouth); 0 = as drawn
TANGLE_MM = 2.0                       # group drawings: strokes mostly in dense ink that turn sharply (> REAL_CORNER_DEG)
                                      #   at least once per this much path are tangles (merged fine strands): dropped
KEEP_GLASSES = True                   # lines running most of the way around an eye at lens distance are glasses: kept
KEEP_EARS = True                      # ear lines (beside the face oval, eye to nose height, not dense hair) are
                                      #   kept whole: never dropped, trimmed or treated as floating hair
LANDMARK_BLUR_PX = 3                  # gaussian blur (px) before detection: line drawings detect much better blurred
KEEP_FEATURES = True                  # strokes mostly inside the feature zone (eyes, brows, nose, mouth, glasses, the
FEATURE_PAD = 0.15                    #   wrinkles between; their hull padded by this x eye distance) are kept: never
FEATURE_MIN_MM = 0.5                  #   dropped by the length / texture / eye rules or trimmed (shorter than this:
FEATURE_TOL_MM = 0.02                 #   dropped), smoothed with this tolerance (nearly exact)
PUPIL_EYE_SHAPE = False               # True: the pupil fill takes the whole dark shape inside the eye opening (landmark eye
                                      #   outline), for eyes drawn as a dark almond (heavy lids / shading), not just the iris;
                                      #   or a list of (x, y) drawing px: only the eyes at those points
IRIS_FROM_LANDMARKS = True            # pupil = the landmark iris circle refined on the drawn iris edge, cut by the lids
SYMMETRIC_TRIM = True                 # other face strokes with a mirror twin (across the face) within MIRROR_MM are
MIRROR_MM = 2.5                       #   kept or removed together
FACE_CONTOUR = True                   # the face outline (temple - jaw - chin - temple, and the hairline across the top)
CONTOUR_SEARCH = 0.10                 #   is found along the landmark face oval (search +- this x eye distance, a
CONTOUR_SMOOTH = 3.0                  #   smooth path on the ink), drawn as one smoothing-spline stroke (RMS tolerance
CONTOUR_TOL_MM = 0.08                 #   CONTOUR_TOL_MM; offset changes cost CONTOUR_SMOOTH px per px) and kept;
CONTOUR_CLEAR_MM = 0.6                #   traced pieces within CONTOUR_CLEAR_MM of it are removed (no doubles)
CONTOUR_HAIRLINE = True               #   False: the top (forehead / hairline) part is not drawn
CONTOUR_JOIN_MM = 1.5                 # a stroke continuing a face-outline stroke end to end (ends within this, bend at
CONTOUR_JOIN_DEG = 60                 #   most this) is joined onto it: jaw -> neck / profile drawn as one stroke
NECK_NOT_HAIR = True                  # "hair" lines below the mouth on average (none above halfway eyes -> mouth), from
NECK_HAIR_FRAC = 0.3                  #   within 0.2 x eye distance of the face outline, not in dense hair (< this fraction where
HAIR_BELOW = True                     # "clothing" lines (below the face) lying mostly in dense hair (>= HAIR_BELOW_FRAC of
HAIR_BELOW_FRAC = 0.5                 #   their points where ink lines pack > 3.5 per 3 mm) are hair (long hair on the
                                      #   shoulders): drawn with the hair, at hair speed; also "clothing" lines that touch
HAIR_BELOW_TOUCH_MM = 1.0             #   hair (within this) and are curly (turning >= HAIR_BELOW_TURN_DEG per mm on
HAIR_BELOW_TURN_DEG = 6.0             #   average: curls, not clothing lines with a few corners), spreading strand by strand
NECK_LEN_MM = 8.0                     #   ink lines pack > 3.5 per 3 mm), >= NECK_LEN_MM: jaw / neck lines, drawn as face
BROW_MODE = "hatch"                   # "fill": each brow a clean solid shape (its ink closed, filled with inward offsets at
                                      #   BROW_PITCH_MM); "hatch": hair strokes (below); "trace": as traced
BROW_PITCH_MM = 0.45
BROW_HATCH = True                     # eyebrows redrawn as short hair strokes along the drawn hair direction, evenly
BROW_SPACING_MM = 0.45                #   this far apart over all the drawn brow ink, linked into back-and-forth strokes
BROW_HAIR_MM = 3.0                    #   longest single hair
HAIR_THORNS = True                    # hair: two strokes meeting at a sharp tip (end directions within THORN_DEG, ends
THORN_DEG = 50                        #   within HAIR_JOIN_MM) are one thorn, drawn pen-down and kept / removed whole;
                                      #   other hair ends join only when they continue straight on
HAIR_PREDROP = False                  # False: hair is not dropped by length before trimming (HAIR_MIN_MM, LOW_HAIR_MIN_MM,
HAIR_SPECK_MM = 2.0                   #   texture), only specks under this; the connected trimming decides
WIDTH_POW = 1.0                       # hair score x (drawn line width / median width)^WIDTH_POW (heavier = more important)
HAIR_CONNECTED_TRIM = True            # a hair stroke is removed only if every remaining hair stays connected (HAIR_GAP_MM,
                                      #   through other strokes) to the face, clothing or a hair group >= HAIR_LOCK_MM
KEEP_HEAD_OUTLINE = True              # strokes along the head outline (hair edge, ears) and the hairline are kept:
OUTLINE_CLOSE_MM = 2.5                #   the outline = the ink closed by this, above the chin; strokes with >= half
OUTLINE_NEAR_MM = 1.2                 #   their length within this of it
KEEP_NECK = True                      # neck lines (from the jaw down, near vertical, >= NECK_MIN x eye distance) are kept
NECK_MIN = 0.25
CREASE_LIGHT = 0.8                    # feature-zone lines outside the actual eyes / nose / mouth (creases, under-eye and
CREASE_POW = 2.0                      #   smile lines, wrinkles) drawn thinner than this x the eyes' line width are not
EYE_CORE_PAD = 0.06                   #   protected: trimmed by score x (width / face width)^CREASE_POW (also every other
                                      #   face line); eyes / nose / mouth = landmarks padded by this x eye distance
FAINT_MM = 0.36                       # face lines drawn thinner than this (mm, measured on the drawing) are dropped
                                      #   (single portraits always; a group drawing only with a time limit):
                                      #   creases, forehead lines; never the eyes / nose / mouth, outlines, neck, brows,
                                      #   or dense texture (beards)
FOREHEAD_LINES = False                # False: face lines above the brows (inside the face) are dropped
EYE_SPUR_MM = 1.2                     # side branches up to this long on the eyes (lashes) are cut before tracing
LASH_MM = 1.8                         # bits on the eyes shorter than this and thinner than 0.5 mm (lashes) are dropped
NONPUPIL_FILLS = "lines"              # other solid areas (glasses hinges, earrings): "lines" traced as lines, "fill"
JOIN_HAIR_MM = 0.75                   # after ordering: a hair stroke starting within this of the previous hair stroke's
                                      #   end is joined to it (one pen-down stroke, the gap drawn); 0 = off
HAIR_GAP_MM = 1.2                     # hair strokes not connected (within this gap, through other strokes) to the face,
HAIR_LOCK_MM = 60                     #   clothing or a hair group at least this long are dropped (no floating hair)
PUPIL_TEST = False                     # also write pupil_test.json (project root): the PUPIL_TEST_MODES fills
PUPIL_TEST_MODES = ("spiral_center", "spiral")   # in this order along +X
PUPIL_TEST_R_MM = 4.7                 #   side by side at this pupil radius, each with a short eye outline, letter
PUPIL_TEST_CENTER = (140, 108)        #   paper, middle of the workspace (paper mm), PUPIL_TEST_GAP_MM apart along X
PUPIL_TEST_GAP_MM = 30

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))         # run_drawing (the planner) lives in the project root


# ---------------------------------------------------------------- geometry helpers
def length(p):
    p = np.asarray(p, float)
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0


def is_closed(p):
    return len(p) > 2 and np.allclose(p[0], p[-1])


def resample(p, step):
    p = np.asarray(p, float)
    if len(p) < 2:
        return p.copy()
    d = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0], np.cumsum(d)])
    if s[-1] <= 0:
        return p[:1].copy()
    n = max(1, int(round(s[-1] / step)))
    t = np.linspace(0, s[-1], n + 1)
    out = np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])
    if is_closed(p):
        out[-1] = out[0]
    return out


def smooth(p, win, closed):
    q = resample(p, win / 6)
    h = 3
    if len(q) < 2 * h + 2:
        return q
    if closed:
        core = q[:-1]
        n = len(core)
        ext = np.vstack([core[-h:], core, core[:h]])
        c = np.cumsum(np.vstack([[0, 0], ext]), axis=0)
        out = (c[2 * h + 1:] - c[:-2 * h - 1]) / (2 * h + 1)
        return np.vstack([out[:n], out[:1]])
    n = len(q)
    c = np.cumsum(np.vstack([[0, 0], q]), axis=0)
    i = np.arange(n)
    hh = np.minimum(h, np.minimum(i, n - 1 - i))
    return (c[i + hh + 1] - c[i - hh]) / (2 * hh + 1)[:, None]


def end_dir(p, at_end, span):
    q = p if at_end else p[::-1]
    d = np.hypot(*np.diff(q, axis=0).T)
    s = np.cumsum(d[::-1])
    k = int(np.searchsorted(s, span))
    v = q[-1] - q[max(0, len(q) - 2 - k)]
    return v / max(np.linalg.norm(v), 1e-9)


# ---------------------------------------------------------------- smoothing between real corners
def _angles(u, v):
    """Angle (deg) between row vectors u and v."""
    den = np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
    return np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", u, v) / den, -1.0, 1.0)))


def turn_angles(q, half_n, closed):
    """Evenly sampled polyline q -> direction change (deg) at each sample: angle between the chord from half_n
    samples back and the chord half_n samples ahead. NaN where the window runs off an open end."""
    n = len(q)
    out = np.full(n, np.nan)
    if closed:
        core = q[:-1]
        m = len(core)
        if m < 2 * half_n + 1:
            return out
        i = np.arange(m)
        ang = _angles(core - core[(i - half_n) % m], core[(i + half_n) % m] - core)
        out[:-1], out[-1] = ang, ang[0]
        return out
    if n < 2 * half_n + 1:
        return out
    a, b, c = q[:n - 2 * half_n], q[half_n:n - half_n], q[2 * half_n:]
    out[half_n:n - half_n] = _angles(b - a, c - b)
    return out


def turn_places(ang, thr, closed):
    """-> sample index of the sharpest point of every contiguous run where ang > thr (a closed run may wrap)."""
    over = np.nan_to_num(ang[:-1] if closed else ang, nan=0.0) > thr
    m = len(over)
    if not over.any():
        return []
    if over.all():
        return [int(np.nanargmax(ang))]
    shift = int(np.argmin(over)) if closed else 0      # closed: start the scan outside a run
    idx = (np.arange(m) + shift) % m
    places, run = [], []
    for k in idx:
        if over[k]:
            run.append(k)
        elif run:
            places.append(max(run, key=lambda j: ang[j]))
            run = []
    if run:
        places.append(max(run, key=lambda j: ang[j]))
    return places


def smooth_section(sec, tol, step):
    """Smoothing spline through one section (ends kept exactly) -> resampled at `step`."""
    from scipy.interpolate import splprep, splev
    L = length(sec)
    if len(sec) < 8 or L < 3 * step:
        return resample(sec, step)
    try:
        tck, _ = splprep(sec.T, s=len(sec) * tol ** 2, k=3)
    except Exception:
        return resample(sec, step)
    u = np.linspace(0, 1, max(20, int(L / step * 8)))
    pts = np.column_stack(splev(u, tck))
    pts += (1 - u)[:, None] * (sec[0] - pts[0]) + u[:, None] * (sec[-1] - pts[-1])   # pin both ends
    return resample(pts, step)


def smooth_closed(q, tol, step):
    """Closed section without corners -> periodic smoothing spline, resampled at `step` (still closed)."""
    from scipy.interpolate import splprep, splev
    L = length(q)
    if len(q) < 10 or L < 4 * step:
        return resample(q, step)
    try:
        tck, _ = splprep(q.T, s=len(q) * tol ** 2, k=3, per=1)
    except Exception:
        return resample(q, step)
    pts = np.column_stack(splev(np.linspace(0, 1, max(40, int(L / step * 8))), tck))
    pts[-1] = pts[0]
    return resample(pts, step)


def smooth_keep_corners(p, unit_mm, tol_mm=None):
    """SMOOTH_CORNERS: one stroke (units of unit_mm mm) -> the same stroke smoothed between its real corners
    (direction change > REAL_CORNER_DEG within REAL_CORNER_MM of path, kept sharp), each section a smoothing
    spline (SMOOTH_TOL_MM), resampled at SMOOTH_STEP_MM and joined again into one stroke. -> (points, corners)."""
    closed = is_closed(p)
    dstep = 0.1 / unit_mm
    q = resample(p, dstep)
    tol, step = (SMOOTH_TOL_MM if tol_mm is None else tol_mm) / unit_mm, SMOOTH_STEP_MM / unit_mm
    if len(q) < 8:
        return resample(p, step), 0
    half_n = max(1, int(round(REAL_CORNER_MM / 2 / 0.1)))
    corners = sorted(turn_places(turn_angles(q, half_n, closed), REAL_CORNER_DEG, closed))
    if closed:
        core = q[:-1]
        if not corners:
            return smooth_closed(q, tol, step), 0
        core = np.roll(core, -corners[0], axis=0)
        cs = [c - corners[0] for c in corners] + [len(core)]
        loop = np.vstack([core, core[:1]])
        secs = [loop[a:b + 1] for a, b in zip(cs, cs[1:])]
    else:
        cs = [0] + [c for c in corners if 0 < c < len(q) - 1] + [len(q) - 1]
        secs = [q[a:b + 1] for a, b in zip(cs, cs[1:])]
    out = smooth_section(secs[0], tol, step)
    for sec in secs[1:]:
        out = np.vstack([out, smooth_section(sec, tol, step)[1:]])
    if closed:
        out[-1] = out[0]
    return out, len(corners)


def old_simplify(p, px):
    """The old final step: Douglas-Peucker (SIMPLIFY_MM) + resample at RESAMPLE_MM."""
    ap = cv2.approxPolyDP(p.astype(np.float32).reshape(-1, 1, 2), px(SIMPLIFY_MM), False)[:, 0, :]
    return resample(ap.astype(float), px(RESAMPLE_MM))


def turn_report(strokes):
    """Places where the path turns more than TURN_DEG within TURN_MM, and real corners (> REAL_CORNER_DEG within
    REAL_CORNER_MM), over a list of strokes in paper mm. -> (n turns, n real corners, n turns not at a real
    corner, [(X, Y) of those])."""
    step = 0.05
    n_t = n_c = 0
    loose = []
    for s in strokes:
        s = np.asarray(s, float)
        if len(s) < 2 or length(s) < 2 * step:
            continue
        closed = is_closed(s)
        q = resample(s, step)
        t_idx = turn_places(turn_angles(q, max(1, int(round(TURN_MM / 2 / step))), closed), TURN_DEG, closed)
        c_idx = turn_places(turn_angles(q, max(1, int(round(REAL_CORNER_MM / 2 / step))), closed),
                            REAL_CORNER_DEG, closed)
        n_t += len(t_idx)
        n_c += len(c_idx)
        near = int(round(1.0 / step))                  # a turn within 1 mm of path of a real corner is that corner
        m = len(q) - 1 if closed else len(q)
        for i in t_idx:
            dist = [min(abs(i - c), m - abs(i - c)) if closed else abs(i - c) for c in c_idx]
            if not dist or min(dist) > near:
                loose.append(tuple(q[i]))
    return n_t, n_c, len(loose), loose


# ---------------------------------------------------------------- pupil fills (paper mm)
def ring_pts(c, rk, th0, step=0.05):
    n = max(24, int(math.ceil(2 * math.pi * rk / step)))
    th = th0 + np.linspace(0, 2 * math.pi, n + 1)
    return c + rk * np.column_stack([np.cos(th), np.sin(th)])


def band_s(pts, c, band):
    """Signed distance of points along the band's up vector u from the pupil center."""
    return (np.asarray(pts, float) - c) @ band[0]


def band_clamp(pts, c, band, off=0.0):
    """Lid-clipped pupil: points moved along u into [lo + off, hi - off] (band None: unchanged). A circle sampled
    and clamped this way is the outline of circle ∩ band (arcs + the lid chords)."""
    if band is None:
        return pts
    u, lo, hi = band
    s_ = band_s(pts, c, band)
    lo2, hi2 = lo + off, hi - off
    if lo2 > hi2:
        lo2 = hi2 = (lo + hi) / 2
    return pts + (np.clip(s_, lo2, hi2) - s_)[:, None] * u


def region_test(c, r_max, band=None, off=0.0):
    """-> inside(pts): within r_max of c and (band) within the band shrunk by off."""
    def inside(pts):
        ok = np.hypot(*(np.asarray(pts) - c).T) <= r_max + 1e-6
        if band is not None:
            s_ = band_s(pts, c, band)
            ok &= (s_ >= band[1] + off - 1e-6) & (s_ <= band[2] - off + 1e-6)
        return ok
    return inside


def hole_arc(a, b, hc, R, inside, step=0.05):
    """Arc along the highlight edge (radius R around hc) from a's angle to b's, the shorter side that stays
    inside the pupil region (inside(pts) all True). -> points, or None if neither side fits."""
    ta = math.atan2(a[1] - hc[1], a[0] - hc[0])
    tb = math.atan2(b[1] - hc[1], b[0] - hc[0])
    ccw = (tb - ta) % (2 * math.pi)
    for dt in sorted([ccw, ccw - 2 * math.pi], key=abs):
        n = max(2, int(math.ceil(abs(dt) * R / step)))
        th = ta + dt * np.linspace(0, 1, n + 1)
        pts = hc + (R + 1e-3) * np.column_stack([np.cos(th), np.sin(th)])
        if np.all(inside(pts)):
            return pts
    return None


def route_around(path, inside, hc, excl):
    """Dense polyline -> list of polylines. Every run inside the highlight disk (hc, excl = highlight radius + half
    the pen) is replaced by the arc along the disk edge (hole_arc), so the line goes around the highlight and the
    stroke continues; where no arc fits the path is split (pen lift); runs at either end are cut off."""
    if hc is None or excl <= 0:
        return [path]
    in_hole = np.hypot(*(path - hc).T) < excl
    if not in_hole.any():
        return [path]
    out, cur, i, n = [], [], 0, len(path)
    while i < n:
        if not in_hole[i]:
            cur.append(path[i])
            i += 1
            continue
        j = i
        while j < n and in_hole[j]:
            j += 1
        arc = None if (i == 0 or j == n) else hole_arc(path[i - 1], path[j], hc, excl, inside)
        if arc is None:
            if len(cur) > 1:
                out.append(np.array(cur))
            cur = []
        else:
            cur.extend(arc)
        i = j
    if len(cur) > 1:
        out.append(np.array(cur))
    return out


def pupil_rings_zigzag(c, r, hc, hr, pitch, pen, band=None):
    """PUPIL_EDGE_RINGS rings at `pitch` inside the edge, then parallel straight lines at `pitch` (ZIGZAG_DEG,
    diagonal) joined end to end; everything routed around the highlight. One stroke when the route allows.
    band (u, lo, hi): the region is the circle cut by the lid chords lo <= (p - c).u <= hi (rings follow the
    chords, lines stop at them)."""
    excl = hr + pen / 2 if hc is not None else 0.0
    a = math.radians(ZIGZAG_DEG)
    d, nrm = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    th0 = math.atan2(-nrm[1], -nrm[0])              # rings end where the first (shortest) line starts
    offs = [pen / 2 + k * pitch for k in range(max(1, PUPIL_EDGE_RINGS))]
    parts = [band_clamp(ring_pts(c, r - o, th0), c, band, o) for o in offs if r - o > 0]
    oz = offs[-1] + pitch                           # zigzag region: circle and band shrunk by oz
    r_z = r - oz
    if r_z > 0:
        n = int(math.floor(2 * r_z / pitch + 1e-9))
        lines = []
        for o in (np.arange(n + 1) - n / 2) * pitch:
            h = math.sqrt(max(r_z ** 2 - o ** 2, 0.0))
            t0, t1 = -h, h
            if band is not None:                    # s(t) = o (nrm.u) + t (d.u) within [lo + oz, hi - oz]
                u, lo, hi = band
                du, s0 = float(d @ u), float(o * (nrm @ u))
                lo2, hi2 = lo + oz, hi - oz
                if abs(du) < 1e-9:
                    if not lo2 <= s0 <= hi2:
                        continue
                else:
                    ta, tb = sorted(((lo2 - s0) / du, (hi2 - s0) / du))
                    t0, t1 = max(t0, ta), min(t1, tb)
            if t1 - t0 > 1e-3:
                lines.append((c + o * nrm + t0 * d, c + o * nrm + t1 * d))
        for i, (p0, p1) in enumerate(lines):
            parts.append(np.array([p0, p1] if i % 2 == 0 else [p1, p0]))
    path = resample(np.vstack(parts), 0.05)
    inside = region_test(c, r - offs[0], band, offs[0])
    return [resample(q, 0.1) for q in route_around(path, inside, hc, excl)]


def spiral_between(q, th, R, ri, pitch, inner_ring=True, step=0.02):
    """One stroke filling between an outer outline and a circle (center q, radius ri): the outline is R[i] from q
    at angle th[i] (uniform over a turn, star-shaped about q). Turns blend linearly from the outline (u = 0) to the
    circle (u = 1) along each ray, so no turn crosses another or the circle; the gap between turns is
    (R - ri) / N <= pitch. A full turn at the outline first, then the spiral, then (inner_ring) a full turn on
    the circle. -> points, or None if the circle doesn't fit inside the outline."""
    gap = R - ri
    if gap.min() <= 0.05:
        return None
    N = max(1, int(math.ceil(gap.max() / pitch)))
    tt = np.concatenate([th, [th[0] + 2 * math.pi]])
    RR = np.concatenate([R, [R[0]]])
    turns = N + 1 + (1 if inner_ring else 0)
    L = 2 * math.pi * float(np.mean(R) + ri) / 2 * turns + 2 * math.pi * float(np.mean(R))
    t = np.linspace(0, turns, max(200, int(L / step)))
    a = th[0] + 2 * math.pi * (t % 1.0)
    u = np.clip((t - 1.0) / N, 0.0, 1.0)
    rad = (1 - u) * np.interp(a, tt, RR, period=2 * math.pi) + u * ri
    return q + rad[:, None] * np.column_stack([np.cos(a), np.sin(a)])


def pupil_spiral_hl(c, r, hc, hr, pitch, pen, band=None):
    """PUPIL_FILL "spiral": one continuous stroke about the highlight: a full turn at the pupil edge, turns blending
    in to the highlight edge, a full turn around the highlight (clean round hole, nothing crosses it). No
    highlight: about the center down to SPIRAL_END_R_MM. band: turns that cross a lid chord follow the chord."""
    r0 = r - pen / 2
    q = np.asarray(c, float) if hc is None else np.asarray(hc, float)
    ri = SPIRAL_END_R_MM if hc is None else hr + pen / 2
    th = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    e = np.column_stack([np.cos(th), np.sin(th)])
    d = q - c
    b = e @ d
    disc = b * b - (d @ d - r0 * r0)
    if disc.min() < 0:
        return pupil_spiral(c, r, hc, hr, pitch, pen, band)
    path = spiral_between(q, th, -b + np.sqrt(disc), ri, pitch, inner_ring=hc is not None)
    if path is None:
        return pupil_spiral(c, r, hc, hr, pitch, pen, band)
    path = resample(band_clamp(path, c, band, pen / 2), 0.05)
    excl = hr + pen / 2 - 0.02 if hc is not None else 0.0      # the last ring sits on the edge: not a detour
    return [resample(x, 0.1) for x in route_around(path, region_test(c, r0, band, pen / 2), hc, excl)]


def pupil_spiral(c, r, hc, hr, pitch, pen, band=None):
    """One continuous stroke: a full turn at the edge, then an inward spiral at `pitch` to SPIRAL_END_R_MM, routed
    around the highlight. band: turns that cross a lid chord follow the chord (pen/2 inside it)."""
    excl = hr + pen / 2 if hc is not None else 0.0
    r0 = r - pen / 2
    turns = max(0.0, (r0 - SPIRAL_END_R_MM) / pitch)
    L = math.pi * (r0 + SPIRAL_END_R_MM) * turns
    th = np.linspace(0, 2 * math.pi * turns, max(50, int(L / 0.02)))
    rr = r0 - pitch * th / (2 * math.pi)
    ring = ring_pts(c, r0, 0.0)[:-1]                 # one full turn at the edge first (clean edge), same stroke
    path = np.vstack([ring, c + rr[:, None] * np.column_stack([np.cos(th), np.sin(th)])])
    path = resample(band_clamp(path, c, band, pen / 2), 0.05)
    return [resample(q, 0.1) for q in route_around(path, region_test(c, r0, band, pen / 2), hc, excl)]


class PupilRegion:
    """The drawn pupil shape in paper mm (a closed outline, e.g. the iris circle cut by curved lids), rasterized at
    RES px / mm: depth(pts) = distance inside the outline (negative outside), contours(off) = the outline moved
    `off` mm inward."""
    RES = 40

    def __init__(self, poly):
        poly = np.asarray(poly, float)
        self.o = poly.min(0) - 1.5
        size = np.ceil((poly.max(0) + 1.5 - self.o) * self.RES).astype(int) + 1
        m = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillPoly(m, [np.round((poly - self.o) * self.RES).astype(np.int32)], 1)
        self.mask = m
        self.din = cv2.distanceTransform(m, cv2.DIST_L2, 5) / self.RES
        self.dout = cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) / self.RES
        self.poly = poly

    def depth(self, pts):
        q = np.round((np.asarray(pts, float) - self.o) * self.RES).astype(int)
        q[:, 0] = np.clip(q[:, 0], 0, self.mask.shape[1] - 1)
        q[:, 1] = np.clip(q[:, 1], 0, self.mask.shape[0] - 1)
        return self.din[q[:, 1], q[:, 0]] - self.dout[q[:, 1], q[:, 0]]

    def contours(self, off):
        m = (self.din >= off).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = []
        for c in sorted(cs, key=cv2.contourArea, reverse=True):
            if len(c) >= 3:
                q = c[:, 0, :].astype(float) / self.RES + self.o
                out.append(np.vstack([q, q[:1]]))
        return out


def _rotate_to(loop, e):
    """Closed loop started at its point nearest e."""
    j = int(np.argmin(np.hypot(*(loop[:-1] - e).T)))
    return np.vstack([loop[j:-1], loop[:j + 1]])


def region_fill(reg, hc, hr, pitch, pen, mode):
    """PUPIL_FILL inside a PupilRegion (paper mm): rings = the outline moved inward (pen/2, + pitch, ...);
    rings_zigzag = PUPIL_EDGE_RINGS of them, then ZIGZAG_DEG lines at `pitch` stopping pitch inside the last ring;
    spiral = an inward spiral about the region's deepest point, kept inside the region. Routed around the
    highlight; links that would leave the region lift the pen."""
    excl = hr + pen / 2 if hc is not None else 0.0
    inside = lambda pts: reg.depth(pts) >= pen / 2 - 0.03
    parts = []
    if mode in ("rings", "rings_zigzag"):
        k = 0
        while mode == "rings" or k < max(1, PUPIL_EDGE_RINGS):
            cs = reg.contours(pen / 2 + k * pitch)
            if not cs:
                break
            parts.append(cs[0])
            k += 1
        if mode == "rings_zigzag":
            oz = pen / 2 + (k - 1) * pitch + pitch
            a = math.radians(ZIGZAG_DEG)
            d, nrm = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            ctr = reg.poly.mean(0)
            R = float(np.max(np.hypot(*(reg.poly - ctr).T))) + 0.1
            segs = []
            for o in np.arange(-R, R + 1e-9, pitch):
                t = np.arange(-R, R, 0.02)
                q = ctr + o * nrm + t[:, None] * d
                ok = reg.depth(q) >= oz
                if not ok.any():
                    continue
                idx = np.flatnonzero(ok)
                runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
                for rr in runs:
                    if len(rr) >= 2:
                        segs.append((q[rr[0]], q[rr[-1]]))
            for i, (p0, p1) in enumerate(segs):
                parts.append(np.array([p0, p1] if i % 2 == 0 else [p1, p0]))
    elif mode == "spiral":                          # spiral blending from the outline to the highlight edge
        j = np.unravel_index(int(np.argmax(reg.din)), reg.din.shape)
        q = np.asarray(hc, float) if hc is not None else np.array([j[1], j[0]], float) / reg.RES + reg.o
        ri = hr + pen / 2 if hc is not None else SPIRAL_END_R_MM
        th = np.linspace(0, 2 * math.pi, 720, endpoint=False)
        e = np.column_stack([np.cos(th), np.sin(th)])
        ts = np.arange(0, float(np.max(np.hypot(*(reg.poly - q).T))) + 0.5, 0.01)
        ok = reg.depth((q + ts[None, :, None] * e[:, None, :]).reshape(-1, 2)).reshape(len(th), len(ts)) >= pen / 2
        first_out = np.where((~ok).any(1), np.argmax(~ok, axis=1), len(ts) - 1)
        R = ts[np.maximum(first_out - 1, 0)]
        path = spiral_between(q, th, R, ri, pitch, inner_ring=hc is not None) if ok[:, 0].all() else None
        if path is None:
            return region_fill(reg, hc, hr, pitch, pen, "spiral_center")
        parts = [path]
        excl = hr + pen / 2 - 0.02 if hc is not None else 0.0
    else:                                           # spiral_center: spiral about the deepest point
        j = np.unravel_index(int(np.argmax(reg.din)), reg.din.shape)
        ctr = np.array([j[1], j[0]], float) / reg.RES + reg.o
        R = float(np.max(np.hypot(*(reg.poly - ctr).T)))
        turns = max(0.0, (R - SPIRAL_END_R_MM) / pitch)
        th = np.linspace(0, 2 * math.pi * turns, max(50, int(math.pi * (R + SPIRAL_END_R_MM) * turns / 0.02)))
        rr = R - pitch * th / (2 * math.pi)
        sp = ctr + rr[:, None] * np.column_stack([np.cos(th), np.sin(th)])
        cs = reg.contours(pen / 2)
        parts = ([cs[0]] if cs else []) + [sp[reg.depth(sp) >= pen / 2]] if (reg.depth(sp) >= pen / 2).any() else []
    # chain: rings start near the previous end; a link leaving the region lifts the pen
    out, cur = [], None
    for q in parts:
        if len(q) < 2:
            continue
        if cur is not None:
            e = cur[-1]
            if np.allclose(q[0], q[-1]):
                q = _rotate_to(q, e)
            link = np.linspace(e, q[0], 12)
            if np.all(reg.depth(link) >= 0):
                cur = np.vstack([cur, q])
                continue
            out.append(cur)
        cur = q
    if cur is not None:
        out.append(cur)
    res = []
    for q in out:
        res += [resample(x, 0.1) for x in route_around(resample(q, 0.05), inside, hc, excl)]
    return res


def pupil_fill(c, r, hc, hr, mode=None, band=None):
    """Pupil circle (center c, radius r, paper mm) with highlight (hc, hr; hc None = none), optionally cut by the
    lids (band = (u, lo, hi), see iris_geometry) -> strokes."""
    mode = mode or PUPIL_FILL
    if isinstance(band, PupilRegion):
        if mode not in PUPIL_MODES:
            raise ValueError(f"PUPIL_FILL {mode!r}: use {', '.join(PUPIL_MODES)}")
        return region_fill(band, hc, hr, PUPIL_PITCH_MM, PEN_MM, mode)
    if mode == "rings":
        return pupil_stroke(c, r, hc, hr, PUPIL_PITCH_MM, PEN_MM, band)
    if mode == "rings_zigzag":
        return pupil_rings_zigzag(c, r, hc, hr, PUPIL_PITCH_MM, PEN_MM, band)
    if mode == "spiral":
        return pupil_spiral_hl(c, r, hc, hr, PUPIL_PITCH_MM, PEN_MM, band)
    if mode == "spiral_center":
        return pupil_spiral(c, r, hc, hr, PUPIL_PITCH_MM, PEN_MM, band)
    raise ValueError(f"PUPIL_FILL {mode!r}: use {', '.join(PUPIL_MODES)}")


PUPIL_MODES = ("rings", "rings_zigzag", "spiral", "spiral_center")


# ---------------------------------------------------------------- 1-3: image -> raw strokes
LOOK_PX = 13                          # px looked back / ahead when choosing the straightest branch at a junction


def trace_skeleton(sk, max_turn_deg=60):
    """One-pixel skeleton -> polylines (x, y); straight-ahead continuation through junctions."""
    ys, xs = np.nonzero(sk)
    pix = set(zip(ys.tolist(), xs.tolist()))
    N = {p: [q for q in ((p[0] + dy, p[1] + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx) if q in pix]
         for p in pix}
    used = set()
    key = lambda a, b: (a, b) if a < b else (b, a)
    cos_min = math.cos(math.radians(max_turn_deg))

    def walk(a, b):
        path = [a, b]
        used.add(key(a, b))
        while True:
            prev, cur = path[-2], path[-1]
            for q in N[cur]:
                if q in N[prev]:
                    used.add(key(prev, q))
            cand = [q for q in N[cur] if key(cur, q) not in used and q != prev]
            if len(cand) > 1:
                cand = [q for q in cand if q not in N[prev]] or cand
            if not cand:
                break
            if len(cand) > 1:
                ref = path[max(0, len(path) - 1 - LOOK_PX)]
                d = np.array([cur[0] - ref[0], cur[1] - ref[1]], float)
                d /= max(np.linalg.norm(d), 1e-9)
                score = []
                for q in cand:                       # look ahead along each branch, not just one pixel
                    a_, b_ = cur, q
                    for _ in range(LOOK_PX):
                        nx = [r for r in N[b_] if r != a_ and r not in N[a_] and key(b_, r) not in used]
                        if len(nx) != 1:
                            break
                        a_, b_ = b_, nx[0]
                    v = np.array([b_[0] - cur[0], b_[1] - cur[1]], float)
                    score.append(float(d @ v) / max(np.linalg.norm(v), 1e-9))
                k = int(np.argmax(score))
                if score[k] < cos_min:
                    break
                q = cand[k]
            else:
                q = cand[0]
            used.add(key(cur, q))
            path.append(q)
            if q == path[0]:
                break
        return path

    lines = []
    for p in sorted(pix, key=lambda p: (len(N[p]) != 1, len(N[p]) < 3, p)):
        for q in N[p]:
            if key(p, q) not in used:
                lines.append(walk(p, q))
    return [np.array([[x, y] for y, x in ln], float) for ln in lines if len(ln) >= 2]


def prune_spurs(sk, limit_px, passes=3):
    """Cut dead-end branches (end point -> junction) shorter than limit_px(y, x) px; repeated `passes` times."""
    sk = sk.copy()
    off = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    H, W = sk.shape
    def nb(p):
        return [(p[0] + dy, p[1] + dx) for dy, dx in off
                if 0 <= p[0] + dy < H and 0 <= p[1] + dx < W and sk[p[0] + dy, p[1] + dx]]
    cut = 0
    for _ in range(passes):
        ys, xs = np.nonzero(sk)
        ends = [(y, x) for y, x in zip(ys.tolist(), xs.tolist()) if len(nb((y, x))) == 1]
        changed = False
        for e in ends:
            if not sk[e]:
                continue
            path, prev, cur, L = [e], None, e, 0.0
            hit_junction = False
            while True:
                n = [q for q in nb(cur) if q != prev and q not in path[-3:]]
                if len(n) != 1:
                    hit_junction = len(n) > 1
                    break
                prev, cur = cur, n[0]
                if len(nb(cur)) > 2:
                    hit_junction = True
                    break
                L += math.hypot(cur[0] - prev[0], cur[1] - prev[1])
                path.append(cur)
                if L > 400:
                    break
            lim = limit_px(*e, path)
            if hit_junction and L < lim:
                for p in path:
                    sk[p] = False
                cut += 1
                changed = True
        if not changed:
            break
    return sk, cut


def concentric_fill(mask, pitch_px):
    """Solid region -> one stroke: offset loops from the outside in, linked inside the region."""
    loops = []
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    first = True
    while m.any():
        cs, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            c = c[:, 0, :].astype(float)
            if len(c) >= 3:
                loops.append(np.vstack([c, c[:1]]))
            elif first or len(c):
                loops.append(c)
        first = False
        step = max(1, int(round(pitch_px)))
        m = cv2.erode(m, k, iterations=step)
    if not loops:
        return []
    # link loops greedily: from the end of one loop to the nearest point of the next, rotating that loop
    out = [loops[0]]
    rest = loops[1:]
    while rest:
        e = out[-1][-1]
        best = min(range(len(rest)), key=lambda i: np.min(np.hypot(*(rest[i] - e).T)))
        L = rest.pop(best)
        j = int(np.argmin(np.hypot(*(L - e).T)))
        if is_closed(L):
            L = np.vstack([L[j:-1], L[:j + 1]])
        out.append(L)
    return [np.vstack(out)]


def find_fills(ink, dist, hw, px_per_mm):
    """-> list of (region mask, centroid, area mm2, roundness)."""
    core = dist > FILL_MIN_R_MM * px_per_mm
    n, lab, st, cen = cv2.connectedComponentsWithStats(core.astype(np.uint8), 8)
    fills = []
    for i in range(1, n):
        comp = (lab == i).astype(np.uint8)
        r = int(math.ceil(dist[lab == i].max())) + 1
        reg = cv2.dilate(comp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) & ink
        # keep only the part of the dilation connected to the core and actually deep enough
        reg &= (dist > hw * 1.2).astype(np.uint8)
        area = reg.sum() / px_per_mm ** 2
        if area < FILL_MIN_MM2:
            continue
        cs, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        per = cv2.arcLength(c, True)
        round_ = 4 * math.pi * cv2.contourArea(c) / max(per ** 2, 1e-9)
        fills.append((reg.astype(bool), cen[i], area, round_))
    return fills


def face_ellipse(fills, shape):
    """Ellipse (cx, cy, a, b) from the two pupils: the two largest round fills at about the same height."""
    H, W = shape
    cands = sorted([f for f in fills if f[3] > 0.4], key=lambda f: -f[2])[:6]
    best = None
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            (_, c1, a1, _), (_, c2, a2, _) = cands[i], cands[j]
            dx, dy = abs(c1[0] - c2[0]), abs(c1[1] - c2[1])
            if dx > 0.12 * W and dy < 0.3 * dx and min(a1, a2) > 0.4 * max(a1, a2):
                s = a1 + a2
                if best is None or s > best[0]:
                    best = (s, c1, c2)
    if best is None:
        print("  no pupil pair found: face region = central fallback")
        return (W / 2, 0.45 * H, 0.27 * W, 0.22 * H), None
    _, c1, c2 = best
    ipd = math.hypot(*(c1 - c2))
    cx, ey = (c1[0] + c2[0]) / 2, (c1[1] + c2[1]) / 2
    return (cx, ey + 0.45 * ipd, 1.05 * ipd, 1.4 * ipd), (c1, c2)


def _detect(lm_opts, rgb, x0=0, y0=0):
    import mediapipe as mp
    from mediapipe.tasks.python import vision
    with vision.FaceLandmarker.create_from_options(lm_opts) as lm:
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    h, w = rgb.shape[:2]
    return [np.array([[q.x * w + x0, q.y * h + y0] for q in f], float) for f in res.face_landmarks]


FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
                  "face_landmarker.task")


def face_model():
    """models/face_landmarker.task (MediaPipe), downloaded on first use (model files are not in the repo)."""
    p = ROOT / "models" / "face_landmarker.task"
    if not p.exists():
        import urllib.request
        p.parent.mkdir(exist_ok=True)
        print(f"  downloading face_landmarker.task -> {p.parent}/")
        urllib.request.urlretrieve(FACE_MODEL_URL, p)
    return p


def face_landmarks(gray, extra_passes=False):
    """MediaPipe face landmarks on the drawing, blurred LANDMARK_BLUR_PX: list (up to MAX_FACES) of 478 x 2 px arrays,
    largest face first; None if no face. extra_passes (group drawings): detection on a line drawing is unstable, so
    more passes are merged in (blur 5 and 8 px, and overlapping left / middle / right tiles); a face whose center is
    within 0.4 face widths of one already found is the same face (the first one is kept)."""
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(face_model())),
                                        running_mode=vision.RunningMode.IMAGE, num_faces=MAX_FACES)
    blur = lambda b: cv2.cvtColor(cv2.GaussianBlur(gray, (0, 0), b) if b else gray, cv2.COLOR_GRAY2RGB)
    faces = _detect(opts, blur(LANDMARK_BLUR_PX))
    if extra_passes:
        H, W = gray.shape
        tw = int(W * 0.55)
        passes = [(blur(5), 0, 0), (blur(8), 0, 0)]
        b3 = blur(LANDMARK_BLUR_PX)
        for x0 in (0, (W - tw) // 2, W - tw):
            passes.append((b3[:, x0:x0 + tw], x0, 0))
        for img, x0, y0 in passes:
            for F in _detect(opts, img, x0, y0):
                c, w_ = F.mean(0), float(np.ptp(F[:, 0]))
                if all(np.hypot(*(c - G.mean(0))) > 0.4 * max(w_, float(np.ptp(G[:, 0]))) for G in faces):
                    faces.append(F)
        faces = faces[:MAX_FACES]
    if not faces:
        return None
    return sorted(faces, key=lambda F: -float(np.ptp(F[:, 0]) * np.ptp(F[:, 1])))


def debug_faces(gray, faces, path):
    """Every face's landmarks in its own color (eyes / brows / nose / lips / oval joined), numbered."""
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
    img = cv2.cvtColor((gray * 0.5 + 127).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cols = [(0, 0, 230), (0, 160, 0), (230, 0, 0), (0, 150, 230), (200, 0, 200), (0, 200, 200)]
    conns = (C.FACE_LANDMARKS_LEFT_EYE + C.FACE_LANDMARKS_RIGHT_EYE + C.FACE_LANDMARKS_LEFT_EYEBROW +
             C.FACE_LANDMARKS_RIGHT_EYEBROW + C.FACE_LANDMARKS_NOSE + C.FACE_LANDMARKS_LIPS + C.FACE_LANDMARKS_FACE_OVAL +
             C.FACE_LANDMARKS_LEFT_IRIS + C.FACE_LANDMARKS_RIGHT_IRIS)
    for k, F in enumerate(faces):
        col = cols[k % len(cols)]
        for q in F:
            cv2.circle(img, tuple(int(v) for v in q), 1, col, -1)
        for c in conns:
            cv2.line(img, tuple(F[c.start].astype(int)), tuple(F[c.end].astype(int)), col, 1, cv2.LINE_AA)
        x, y = F[:, 0].min(), F[:, 1].min()
        cv2.putText(img, str(k + 1), (int(x), max(15, int(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def landmark_ids(*names):
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
    out = set()
    for n in names:
        for c in getattr(C, n):
            out |= {c.start, c.end}
    return sorted(out)


def eye_loop(F, name):
    """Landmark ids of one eye contour (FACE_LANDMARKS_LEFT_EYE / _RIGHT_EYE) in loop order."""
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
    nb = {}
    for c in getattr(C, name):
        nb.setdefault(c.start, []).append(c.end)
        nb.setdefault(c.end, []).append(c.start)
    start = min(nb)
    out, prev = [start], None
    while True:
        nxt = [q for q in nb[out[-1]] if q != prev and q not in out[1:]]
        if not nxt or nxt[0] == start:
            return out
        prev = out[-1]
        out.append(nxt[0])


def oval_order():
    """Landmark ids of the face oval in loop order."""
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
    nb = {}
    for c in C.FACE_LANDMARKS_FACE_OVAL:
        nb.setdefault(c.start, []).append(c.end)
        nb.setdefault(c.end, []).append(c.start)
    start = 10                                        # top of the forehead
    out, prev = [start], None
    while True:
        nxt = [q for q in nb[out[-1]] if q != prev]
        if not nxt or nxt[0] == start:
            return out
        prev = out[-1]
        out.append(nxt[0])


def face_contour(L, sk, px_mm, eye_y, ipd, texture=None, top_ok=None, fs=1.0):
    """The drawn face outline near the landmark oval. Along the oval (closed loop, resampled every 2 px) every
    sample looks along its normal +- CONTOUR_SEARCH x ipd for skeleton pixels; dynamic programming picks one
    offset per sample (cost: distance to the nearest skeleton pixel + CONTOUR_SMOOTH x offset change), so the path
    follows one drawn line and cannot jump onto a hair strand. Samples farther than 2 px from any ink are gaps.
    -> list of polylines (px), each smoothed (spline) and longer than 4 mm."""
    from scipy.interpolate import splprep, splev
    loop = L[oval_order()]
    loop = resample(np.vstack([loop, loop[:1]]), 2.0)[:-1]
    n = len(loop)
    tang = np.roll(loop, -1, 0) - np.roll(loop, 1, 0)
    tang /= np.linalg.norm(tang, axis=1)[:, None]
    nrm = np.column_stack([tang[:, 1], -tang[:, 0]])
    if (nrm * (loop - loop.mean(0))).sum() < 0:
        nrm = -nrm                                     # outward
    K = max(3, int(round(CONTOUR_SEARCH * ipd)))
    offs = np.arange(-K, K + 1)
    dsk = cv2.distanceTransform((~sk).astype(np.uint8), cv2.DIST_L2, 3)
    H_, W_ = sk.shape
    P = loop[:, None, :] + offs[None, :, None] * nrm[:, None, :]
    ix = np.clip(np.round(P[..., 0]).astype(int), 0, W_ - 1)
    iy = np.clip(np.round(P[..., 1]).astype(int), 0, H_ - 1)
    cost = np.minimum(dsk[iy, ix], 6.0)
    acc = cost[0].copy()
    back = np.zeros((n, len(offs)), int)
    jump = CONTOUR_SMOOTH * np.abs(offs[:, None] - offs[None, :])
    for i in range(1, n):
        tot = acc[None, :] + jump                      # [new, old]
        back[i] = np.argmin(tot, 1)
        acc = tot[np.arange(len(offs)), back[i]] + cost[i]
    k = int(np.argmin(acc))
    path = [k]
    for i in range(n - 1, 0, -1):
        k = back[i, k]
        path.append(k)
    path = path[::-1]
    pts = P[np.arange(n), path]
    on = cost[np.arange(n), path] <= 2.0
    if top_ok is not None:                             # above the brows only on real hair (a hairline), not on wrinkles
        brow_y = L[landmark_ids("FACE_LANDMARKS_LEFT_EYEBROW", "FACE_LANDMARKS_RIGHT_EYEBROW")][:, 1].min()
        ti = np.clip(np.round(pts).astype(int), 0, [W_ - 1, H_ - 1])
        on &= (pts[:, 1] >= brow_y) | top_ok[ti[:, 1], ti[:, 0]]
    if texture is not None:                            # through a beard / dense texture: the outline is hidden there
        ti = np.clip(np.round(pts).astype(int), 0, [W_ - 1, H_ - 1])
        on &= ~texture[ti[:, 1], ti[:, 0]]
    if not CONTOUR_HAIRLINE:
        on &= loop[:, 1] > eye_y                       # only below the eyes
    # runs of on-ink samples (the loop is closed: a run may wrap)
    if on.all():
        runs = [np.arange(n + 1) % n]
    else:
        sh = int(np.argmin(on))
        idx = (np.arange(n) + sh) % n
        runs, cur = [], []
        for i in idx:
            if on[i]:
                cur.append(i)
            elif cur:
                runs.append(np.array(cur)); cur = []
        if cur:
            runs.append(np.array(cur))
        # bridge gaps shorter than 3 mm (a hair strand crossing the outline)
        merged = []
        for r_ in runs:
            if merged and np.hypot(*(pts[r_[0]] - pts[merged[-1][-1]])) * px_mm < 3.0 * fs:
                merged[-1] = np.concatenate([merged[-1], r_])
            else:
                merged.append(r_)
        runs = merged
    out = []
    for r_ in runs:
        q = pts[r_]
        if length(q) * px_mm < 4.0 * fs or len(q) < 6:
            continue
        if fs < 1 and len(q) >= 12:                    # small faces: drop detours onto a crossing strand
            try:
                tck0, u0 = splprep(q.T, s=len(q) * (0.6 / px_mm) ** 2, k=3)
                res = np.hypot(*(q - np.column_stack(splev(u0, tck0))).T)
                if (res < 0.35 / px_mm).sum() >= 6:
                    q = q[res < 0.35 / px_mm]
            except Exception:
                pass
        try:
            tck, _ = splprep(q.T, s=len(q) * (CONTOUR_TOL_MM / px_mm) ** 2, k=3)
            q = np.column_stack(splev(np.linspace(0, 1, max(20, int(length(q) / 1.0))), tck))
        except Exception:
            pass
        out.append(q)
    return out


def brow_fill(L, ink, px_mm):
    """Both eyebrows as solid shapes -> (strokes px, brow mask): the brow ink (pieces mostly inside the landmark
    brow outline) closed by 0.8 mm, filled with inward offsets every BROW_PITCH_MM from half a pen inside the edge,
    chained into one stroke per brow where the link stays inside."""
    H, W = ink.shape
    strokes, mask_all = [], np.zeros((H, W), np.uint8)
    pen, pitch = PEN_MM / px_mm, BROW_PITCH_MM / px_mm
    for name in ("FACE_LANDMARKS_LEFT_EYEBROW", "FACE_LANDMARKS_RIGHT_EYEBROW"):
        pts = L[landmark_ids(name)]
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [cv2.convexHull(pts.astype(np.float32)).astype(np.int32)], 1)
        pad = int(round(0.5 * (pts[:, 1].max() - pts[:, 1].min()))) + 2
        mp_ = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2))
        core = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (pad // 3) + 1,) * 2)).astype(bool)
        M = (mp_ & ink).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(M, 8)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] * px_mm ** 2 > 0.3 and core[lab == i].mean() >= 0.5]
        M = np.isin(lab, keep).astype(np.uint8)
        if not M.any():
            continue
        k = int(round(0.8 / px_mm)) | 1
        M = cv2.morphologyEx(M, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        M = (cv2.GaussianBlur(M.astype(np.float32), (0, 0), 0.5 / px_mm) > 0.5).astype(np.uint8)   # smooth edge
        mask_all |= cv2.dilate(M, np.ones((5, 5), np.uint8))
        din = cv2.distanceTransform(M, cv2.DIST_L2, 5)
        rings, lev = [], pen / 2
        while True:
            cs, _ = cv2.findContours((din >= lev).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cs = [c[:, 0, :].astype(float) for c in cs if len(c) >= 4 and cv2.contourArea(c) > 1]
            if not cs:
                break
            rings += [np.vstack([c, c[:1]]) for c in cs]
            lev += pitch
        if not rings:                                     # thinner than the pen: its centre line
            from skimage.morphology import skeletonize
            ys, xs = np.nonzero(skeletonize(M.astype(bool)))
            if len(xs) > 1:
                o = np.argsort(xs)
                rings = [np.column_stack([xs[o], ys[o]]).astype(float)]
        cur = None
        for r_ in rings:
            if cur is not None:
                j = int(np.argmin(np.hypot(*(r_[:-1] - cur[-1]).T))) if len(r_) > 2 else 0
                r2 = np.vstack([r_[j:-1], r_[:j + 1]]) if len(r_) > 2 else r_
                li = np.clip(np.round(np.linspace(cur[-1], r2[0], 10)).astype(int), 0, [W - 1, H - 1])
                if M[li[:, 1], li[:, 0]].all():
                    cur = np.vstack([cur, r2])
                    continue
                strokes.append(cur)
                cur = r2
            else:
                cur = r_
        if cur is not None:
            strokes.append(cur)
    return strokes, mask_all


def brow_hatch(L, ink, gray, px_mm):
    """Both eyebrows (landmark outline, padded) -> (strokes px, brow mask). Hairs are streamlines of the drawn
    ink's local direction (structure tensor), seeded every BROW_SPACING_MM along the ink, kept BROW_SPACING_MM
    apart, at most BROW_HAIR_MM long, linked inner -> outer into zigzag strokes where the link stays on ink."""
    from scipy.spatial import cKDTree
    H, W = ink.shape
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.2)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    sig = 3.0
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), sig) for a in (gx * gx, gy * gy, gx * gy))
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2      # along the strokes (perpendicular to the gradient)
    step, sp, maxlen = 1.0, BROW_SPACING_MM / px_mm, BROW_HAIR_MM / px_mm
    strokes, mask_all = [], np.zeros((H, W), np.uint8)
    dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)       # thick lines (glasses frames) are not brow
    hw0 = float(np.median(dt[dt > 0])) if (dt > 0).any() else 1.0
    thick = cv2.dilate((dt > max(2.0, 2.2 * hw0)).astype(np.uint8), np.ones((int(4 * hw0) | 1,) * 2, np.uint8))
    ink0 = ink
    for name in ("FACE_LANDMARKS_LEFT_EYEBROW", "FACE_LANDMARKS_RIGHT_EYEBROW"):
        pts = L[landmark_ids(name)]
        hull = cv2.convexHull(pts.astype(np.float32)).astype(np.int32)
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [hull], 1)
        pad = int(round(0.5 * (pts[:, 1].max() - pts[:, 1].min()))) + 2
        mp_ = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
        ink = ink0 & (1 - (thick & (1 - m)))        # thick lines outside the brow outline (a glasses rim) are not brow
        M = (mp_ & ink).astype(bool)
        # keep ink pieces that are mostly brow: >= 50 % inside the slightly padded landmark outline (not the glasses
        # frame, a lid or a hair strand passing by)
        core = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (pad // 3) + 1,) * 2)).astype(bool)
        n, lab, st, _ = cv2.connectedComponentsWithStats(M.astype(np.uint8), 8)
        keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] * px_mm ** 2 > 0.3
                and core[lab == i].mean() >= 0.5]
        M = np.isin(lab, keep)
        if not M.any():
            continue
        mask_all |= cv2.dilate(M.astype(np.uint8), np.ones((5, 5), np.uint8))
        ys, xs = np.nonzero(M)
        axis = np.array([xs.max() - xs.min(), ys.max() - ys.min()], float)
        a_dir = np.array([1.0, 0.0]) if axis[0] >= axis[1] else np.array([0.0, 1.0])
        inner = L[landmark_ids("FACE_LANDMARKS_NOSE")].mean(0)
        seeds = np.column_stack([xs, ys])[::3].astype(float)
        seeds = seeds[np.argsort(np.abs((seeds - inner) @ a_dir))]             # inner end first
        hairs, placed = [], np.empty((0, 2))
        for sd in seeds:
            if len(placed) and cKDTree(placed).query(sd)[0] < sp:
                continue
            line = [sd]
            for sgn in (1, -1):
                q, prev_d, seg = sd.copy(), None, []
                for _ in range(int(maxlen / 2 / step)):
                    t = theta[int(q[1]), int(q[0])]
                    d = np.array([math.cos(t), math.sin(t)]) * sgn
                    if prev_d is not None and d @ prev_d < 0:
                        d = -d
                    q = q + d * step
                    ix, iy = int(round(q[0])), int(round(q[1]))
                    if not (0 <= ix < W and 0 <= iy < H) or not M[iy, ix]:
                        break
                    if len(placed) and cKDTree(placed).query(q)[0] < 0.6 * sp:
                        break
                    seg.append(q.copy())
                    prev_d = d
                line = (seg[::-1] + line) if sgn == -1 else (line + seg)
            line = np.array(line)
            if length(line) * px_mm >= 0.6:
                hairs.append(line)
                placed = np.vstack([placed, resample(line, 1.0)])
        # link: from the inner end, always on to the nearest free hair end (link <= 1.5 mm and on the brow ink)
        dil = cv2.dilate(M.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        free = list(range(len(hairs)))
        while free:
            k = min(free, key=lambda i: abs(float(np.mean(hairs[i], 0) @ a_dir - inner @ a_dir)))
            free.remove(k)
            cur = hairs[k]
            while free:
                e = cur[-1]
                cands = []
                for i in free:
                    for rev in (False, True):
                        h_ = hairs[i][::-1] if rev else hairs[i]
                        cands.append((float(np.hypot(*(h_[0] - e))), i, rev))
                d_, i, rev = min(cands)
                h_ = hairs[i][::-1] if rev else hairs[i]
                li = np.clip(np.round(np.linspace(e, h_[0], 10)).astype(int), 0, [W - 1, H - 1])
                if d_ * px_mm > 1.5 or not dil[li[:, 1], li[:, 0]].all():
                    break
                cur = np.vstack([cur, h_])
                free.remove(i)
            strokes.append(cur)
    return strokes, mask_all


NOSE_WINGS = [48, 64, 98, 102, 129, 219, 240, 278, 294, 327, 331, 358, 439, 460]   # alae (nostril wings)


def glasses_strokes(items, ir, ipd):
    """Indices of glasses frame strokes around one face's eyes: for each eye, face strokes with >= 60 % of their
    points at 0.28 - 0.9 x ipd from the iris; if together they cover >= 300 deg around it, they are its lens rim."""
    out = set()
    for c, _ in ir:
        cand, bins = [], np.zeros(36, bool)
        for i, it in enumerate(items):
            if it["cat"] == "fill" or it.get("brow") or it.get("contour") or it["cat"] == "hair":
                continue
            q = resample(it["p"], 2.0)
            d = np.hypot(*(q - c).T) / ipd
            band = (d > 0.28) & (d < 0.9)
            if band.mean() < 0.6:
                continue
            a = np.degrees(np.arctan2(q[band, 1] - c[1], q[band, 0] - c[0])) % 360
            cand.append((i, a))
        for i, a in cand:
            bins[(a // 10).astype(int)] = True
        if bins.sum() >= 30:
            out |= {i for i, _ in cand}
    return out


def _ell_dist(q, e):
    """Approximate (radial) distance (px) of points q to the ellipse e = ((cx, cy), (w, h), deg[, n]) - with n a
    superellipse |x/a|^n + |y/b|^n = 1 - and the normalised radius (< 1 inside)."""
    (cx, cy), (w, h), ang = e[:3]
    n = e[3] if len(e) > 3 else 2.0                   # superellipse exponent: 2 ellipse, larger: rounded rectangle
    t = math.radians(ang)
    d = q - (cx, cy)
    x = d[:, 0] * math.cos(t) + d[:, 1] * math.sin(t)
    y = -d[:, 0] * math.sin(t) + d[:, 1] * math.cos(t)
    rho = (np.abs(x / max(w / 2, 1e-9)) ** n + np.abs(y / max(h / 2, 1e-9)) ** n) ** (1 / n)
    return np.abs(1 - 1 / np.maximum(rho, 1e-9)) * np.hypot(x, y), rho


def lens_rim(items, c, ipd, e_dir, seed=0):
    """The glasses lens rim around one eye (iris centre c), fitted to the ink itself: RANSAC ellipse (then a superellipse
    for square frames) through stroke points 0.2 - 1.0 x ipd from the iris (any stroke: a rim merged into a brow, bridge or temple arm still counts).
    Only continuous runs along the ellipse (>= 0.08 x ipd along one stroke) count, so brows, bags and creases that
    merely cross it do not. -> (ellipse, coverage 0..1 around it, side: the smaller of its coverage in the two
    +-30 deg windows along the eye line e_dir, where a frame has a rim and a bare face usually nothing)."""
    pts, own = [], []
    for k, it in enumerate(items):
        if it["cat"] != "fill":
            r = resample(it["p"], 1.5)
            pts.append(r)
            own.append(np.full(len(r), k))
    if not pts:
        return None, 0.0, 0.0
    q, own = np.vstack(pts), np.concatenate(own)
    d = np.hypot(*(q - c).T) / ipd
    sel = (d > 0.2) & (d < 1.0)
    idx = np.flatnonzero(sel)
    q, own = q[sel], own[sel]
    if len(q) < 30:
        return None, 0.0, 0.0
    brk = np.concatenate([[True], (np.diff(idx) != 1) | (np.diff(own) != 0)])   # new stroke piece starts here
    sec = (((np.degrees(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])) % 360) // 45)).astype(int)
    by_sec = [np.flatnonzero(sec == k) for k in range(8)]
    full = [k for k in range(8) if len(by_sec[k])]
    if len(full) < 5:
        return None, 0.0, 0.0
    rng = np.random.default_rng(seed)
    tol = max(2.0, 0.02 * ipd)
    run_n = max(3, int(0.08 * ipd / 1.5))
    e_ang = math.degrees(math.atan2(e_dir[1], e_dir[0])) % 360

    def score(e):
        dd, _ = _ell_dist(q, e)
        inl = dd < tol
        if inl.sum() < run_n:
            return 0.0, 0.0, inl
        start = inl & (brk | ~np.concatenate([[False], inl[:-1]]))
        lab = np.cumsum(start) * inl
        cnt = np.bincount(lab)
        good = inl & (cnt[lab] >= run_n)
        if not good.any():
            return 0.0, 0.0, good
        a = np.degrees(np.arctan2(q[good, 1] - e[0][1], q[good, 0] - e[0][0])) % 360
        b5 = np.unique((a // 5).astype(int))
        rel = (b5 * 5 + 2.5 - e_ang) % 360
        side = min(np.sum(np.minimum(rel, 360 - rel) <= 30), np.sum(np.abs(rel - 180) <= 30)) / 12
        return len(b5) / 72, side, good

    def ok(e):
        (cx, cy), (w, h) = e[0], e[1]
        lo, hi = min(w, h), max(w, h)
        return (np.hypot(cx - c[0], cy - c[1]) < 0.25 * ipd and 0.35 * ipd < lo and hi < 1.3 * ipd
                and hi / max(lo, 1e-9) < 2.2 and _ell_dist(np.array([c], float), e)[1][0] < 0.75)
    best, best_cov, best_side, best_inl = None, 0.0, 0.0, None
    for _ in range(1500):
        ks = rng.choice(full, 5, replace=False)
        five = np.array([q[rng.choice(by_sec[k])] for k in ks], np.float32)
        try:
            e = cv2.fitEllipse(five)
        except cv2.error:
            continue
        if not ok(e):
            continue
        cov, side, inl = score(e)
        if cov > best_cov:
            best, best_cov, best_side, best_inl = e, cov, side, inl
    for _ in range(2):                                  # refine on the counted runs
        if best is None or best_inl.sum() < 5:
            break
        e = cv2.fitEllipse(q[best_inl].astype(np.float32))
        if not ok(e):
            break
        cov, side, inl = score(e)
        if cov < best_cov:
            break
        best, best_cov, best_side, best_inl = e, cov, side, inl
    if best is not None:                                # rounder or squarer frames: superellipse, axes rescaled
        (cx, cy), (w, h), ang = best[:3]
        for n_ in (2.0, 2.5, 3.0, 4.0, 6.0):
            for sw in np.linspace(0.8, 1.2, 9):
                for sh in np.linspace(0.8, 1.2, 9):
                    e = ((cx, cy), (w * sw, h * sh), ang, n_)
                    if not ok(e):
                        continue
                    cov, side, inl = score(e)
                    if cov > best_cov + 1e-9:
                        best, best_cov, best_side, best_inl = e, cov, side, inl
    return best, best_cov, best_side


GLASSES_COV, GLASSES_SIDE = 0.7, 0.5
GLASSES_BRIDGE, GLASSES_BRIDGE_COV = 0.15, 0.5   # or: a bridge between the eyes (glasses_bridge >= this; glasses
                                                 #   0.24-0.4, bare faces <= 0.02) and both rims >= this coverage
                                                 #   (thick dark frames trace broken: coverage 0.5-0.7)    # lens rim: continuous coverage around the eye / at both eye-level sides
                                        #   (measured: frames 0.79 - 0.92, bare faces <= 0.68)


def is_glasses(rims):
    """Both eyes' rims (lens_rim results) go most of the way around (>= GLASSES_COV) and at least one has rim at
    both eye-level sides (>= GLASSES_SIDE); or one eye clearly does (coverage >= 0.8, sides >= 0.7: the other lens
    may be hidden or merged)."""
    both = all(cv >= GLASSES_COV for _, cv, _ in rims) and max(sd for _, _, sd in rims) >= GLASSES_SIDE
    strong = any(cv >= 0.8 and sd >= 0.7 for _, cv, sd in rims)
    return both or strong


def glasses_bridge(items, ir, ipd):
    """Longest roughly horizontal ink (within 35 deg of the eye line) between the eyes at eye height (inside 0.2 x ipd
    of the midpoint along the eye line, 0.3 x ipd across), / ipd. A glasses bridge: about 0.25-0.4; bare faces
    (nose lines run across the eye line): about 0."""
    c0, c1 = ir[0][0], ir[1][0]
    e = (c1 - c0) / np.linalg.norm(c1 - c0)
    nrm, mid = np.array([-e[1], e[0]]), (c0 + c1) / 2
    best = 0.0
    for it in items:
        if it["cat"] == "fill":
            continue
        p = np.asarray(it["p"], float)
        m = (np.abs((p - mid) @ e) < 0.2 * ipd) & (np.abs((p - mid) @ nrm) < 0.3 * ipd)
        if m.sum() < 3:
            continue
        d = np.diff(p[m], axis=0)
        L = np.hypot(*d.T)
        horiz = L[np.abs(d @ e) / np.maximum(L, 1e-9) > math.cos(math.radians(35))].sum()
        best = max(best, horiz / ipd)
    return best


def mark_glasses(items, ir, ipd):
    """Glasses of one face (ir: the two irises), from lens_rim: is_glasses decides. Rim parts of every stroke (>= 0.06 x ipd long) become glasses strokes
    (a stroke mostly on the rim is kept whole; one merged with a brow or crease is split there), then the bridge and
    temple arms: strokes starting at a rim, mostly outside the lenses, running roughly along the eye line.
    Glasses strokes are face strokes with key=True, glasses=True. -> (new items, number of glasses strokes)."""
    e_ = ir[1][0] - ir[0][0]
    e_ = e_ / np.linalg.norm(e_)
    rims = [lens_rim(items, c, ipd, e_, seed=k) for k, (c, _) in enumerate(ir)]
    if not (is_glasses(rims) or (min(cv for _, cv, _ in rims) >= GLASSES_BRIDGE_COV
                                  and glasses_bridge(items, ir, ipd) >= GLASSES_BRIDGE)):
        return items, 0
    ells = [e for e, cv, _ in rims if e is not None and cv >= 0.4]
    tol = max(3.0, 0.035 * ipd)
    run_min = 0.06 * ipd
    wide, wide_run = max(5.0, 0.08 * ipd), 0.15 * ipd
    out, n = [], 0
    for it in items:
        if it["cat"] == "fill" or it.get("glasses"):
            out.append(it)
            continue
        p = np.asarray(it["p"], float)
        dmin = np.min([_ell_dist(p, e)[0] for e in ells], axis=0)
        if not (dmin < wide).any():
            out.append(it)
            continue
        Lt = length(p)
        on = np.zeros(len(p), bool)                    # rim points: close runs, or long runs alongside the rim
        for m_, lmin in ((dmin < tol, run_min), (dmin < wide, wide_run)):   # (the other edge of a thick frame)
            for r in np.split(np.arange(len(p)), np.flatnonzero(np.diff(m_.astype(int)) != 0) + 1):
                if m_[r[0]] and len(r) >= 2 and length(p[r]) >= lmin:
                    on[r] = True
        if not on.any():
            out.append(it)
            continue
        runs = [r for r in np.split(np.arange(len(p)), np.flatnonzero(np.diff(on.astype(int)) != 0) + 1)]
        rim_runs = [r for r in runs if on[r[0]] and len(r) >= 2 and length(p[r]) >= run_min]
        if not rim_runs:
            out.append(it)
            continue
        if sum(length(p[r]) for r in rim_runs) >= 0.6 * Lt:
            out.append(dict(it, key=True, glasses=True, cat="face"))
            n += 1
            continue
        for r in runs:                                 # split: rim runs -> glasses; the rest keeps its category
            if len(r) < 2:
                continue
            seg = p[max(r[0] - 1, 0):r[-1] + 1] if r[0] > 0 else p[r]
            if on[r[0]] and length(p[r]) >= run_min:
                out.append(dict(it, p=seg, key=True, glasses=True, cat="face"))
                n += 1
            elif length(seg) > 0:
                out.append(dict(it, p=seg))
    # bridge and temple arms
    reach = max(4.0, 0.06 * ipd)
    for k, it in enumerate(out):
        if it["cat"] == "fill" or it.get("glasses"):
            continue
        p = np.asarray(it["p"], float)
        Lt = length(p)
        if Lt < 0.08 * ipd:
            continue
        dist_rho = [_ell_dist(p, e) for e in ells]
        inside = np.min([r for _, r in dist_rho], axis=0) < 0.97
        if inside.mean() > 0.3:
            continue
        ends = [min(_ell_dist(p[[j]], e)[0][0] for e in ells) for j in (0, -1)]
        if min(ends) > reach:
            continue
        chord = p[-1] - p[0]
        cosd = abs(chord @ e_) / max(np.linalg.norm(chord), 1e-9)
        straight = np.linalg.norm(chord) / max(Lt, 1e-9)
        t = (p.mean(0) - ir[0][0]) @ e_
        between = 0 < t < np.linalg.norm(ir[1][0] - ir[0][0])
        if (between and max(ends) < reach and Lt < 0.6 * ipd) or (not between and straight > 0.85 and cosd > 0.7):
            out[k] = dict(it, key=True, glasses=True, cat="face")
            n += 1
    return out, n


EAR_IDS = ([162, 127, 234, 93, 132], [389, 356, 454, 323, 361])   # face-oval landmarks beside each ear


def ear_zone(F, ipd, shape):
    """Mask beside the face oval where the ears are: from 0.05 to 0.6 x ipd outside the oval landmarks of each
    side (temple to jaw), reaching 0.1 x ipd above the top one."""
    m = np.zeros(shape, np.uint8)
    ctr = F[landmark_ids("FACE_LANDMARKS_FACE_OVAL")].mean(0)
    e = F[454] - F[234]
    e = e / max(np.linalg.norm(e), 1e-9)
    up = np.array([e[1], -e[0]])
    for ids in EAR_IDS:
        P = F[ids].astype(float)
        out_ = e * np.sign((P.mean(0) - ctr) @ e)
        inner = P + 0.05 * ipd * out_
        outer = P + 0.6 * ipd * out_
        top = [inner[0] + 0.1 * ipd * up, outer[0] + 0.1 * ipd * up]
        poly = np.vstack([top[:1], inner, outer[::-1], top[1:]]).astype(np.int32)
        cv2.fillPoly(m, [poly], 1)
    return m


def core_zone(L, shape, ipd, pad_x=EYE_CORE_PAD):
    """Mask of the actual eyes, nose and mouth (landmark hulls padded EYE_CORE_PAD x ipd)."""
    m = np.zeros(shape, np.uint8)
    for name in ("FACE_LANDMARKS_LEFT_EYE", "FACE_LANDMARKS_RIGHT_EYE", "FACE_LANDMARKS_NOSE", "FACE_LANDMARKS_LIPS"):
        ids = landmark_ids(name) + (NOSE_WINGS if name == "FACE_LANDMARKS_NOSE" else [])
        hull = cv2.convexHull(L[ids].astype(np.float32)).astype(np.int32)
        cv2.fillPoly(m, [hull], 1)
    pad = int(round(pad_x * ipd))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))


def head_outline(ink, L, px_mm):
    """Distance map (px) to the head outline: the boundary of the ink closed by OUTLINE_CLOSE_MM (holes filled,
    the landmark face oval added so hair and face form one head), the component holding the face, above the chin
    (hair edge, ears); plus the hairline: the hair mass's edge across the forehead (inside the oval, above the
    brows)."""
    from scipy.ndimage import binary_fill_holes
    k = int(round(OUTLINE_CLOSE_MM / px_mm)) | 1
    cl = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    ov = np.zeros_like(ink)
    cv2.fillPoly(ov, [L[oval_order()].astype(np.int32)], 1)
    head = binary_fill_holes(cl | ov).astype(np.uint8)
    n, lab, _, _ = cv2.connectedComponentsWithStats(head, 8)
    c = L[1].astype(int)                                 # nose tip
    head = (lab == lab[c[1], c[0]]).astype(np.uint8)
    edge = np.zeros_like(ink)
    chin_y = L[152][1]
    cs, _ = cv2.findContours(head, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c_ in cs:
        q = c_[:, 0, :]
        q = q[q[:, 1] < chin_y]
        edge[q[:, 1], q[:, 0]] = 1
    hair = cl & (1 - ov)
    brow_y = L[landmark_ids("FACE_LANDMARKS_LEFT_EYEBROW", "FACE_LANDMARKS_RIGHT_EYEBROW")][:, 1].min()
    ovd = cv2.dilate(ov, np.ones((7, 7), np.uint8))
    cs, _ = cv2.findContours(hair, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c_ in cs:
        if cv2.contourArea(c_) * px_mm ** 2 < 30:      # a forehead line, not a hair mass
            continue
        q = c_[:, 0, :]
        q = q[(q[:, 1] < brow_y) & (ovd[q[:, 1], q[:, 0]] > 0)]
        edge[q[:, 1], q[:, 0]] = 1
    return cv2.distanceTransform(1 - edge, cv2.DIST_L2, 3)


def neck_lines(items, L, ipd):
    """Indices of neck lines: starting within 0.15 ipd of the landmark oval below the nose, near vertical
    (|dx| < 0.6 |dy|), at least NECK_MIN x ipd long, mostly below the chin."""
    ov = L[oval_order()]
    low = ov[ov[:, 1] > L[1][1]]
    out = []
    for i, it in enumerate(items):
        p = it["p"]
        if it.get("key") or it["cat"] == "fill" or length(p) < NECK_MIN * ipd:
            continue
        q = p if p[0][1] <= p[-1][1] else p[::-1]         # from its top end down
        if np.min(np.hypot(*(low - q[0]).T)) >= 0.15 * ipd:
            continue
        s_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        seg = q[: int(np.searchsorted(s_, NECK_MIN * ipd)) + 1]   # the first NECK_MIN x ipd (it may turn into a collar)
        d = seg[-1] - seg[0]
        if abs(d[0]) < 0.6 * abs(d[1]) and d[1] > 0 and seg[:, 1].mean() > L[152][1] - 0.1 * ipd:
            out.append(i)
    return out


def feature_zone(L, shape):
    """Mask (H x W) of the feature zone: hull of the eyes, irises, brows, nose and lips landmarks, padded by
    FEATURE_PAD x the eye distance."""
    ids = landmark_ids("FACE_LANDMARKS_LEFT_EYE", "FACE_LANDMARKS_RIGHT_EYE", "FACE_LANDMARKS_LEFT_EYEBROW",
                       "FACE_LANDMARKS_RIGHT_EYEBROW", "FACE_LANDMARKS_NOSE", "FACE_LANDMARKS_LIPS") + list(range(468, 478))
    hull = cv2.convexHull(L[ids].astype(np.float32)).astype(np.int32)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [hull], 1)
    pad = int(round(FEATURE_PAD * np.hypot(*(L[468] - L[473]))))
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))


def iris_geometry(ink, c, r, u, hw, eye_poly=None):
    """Pupil from a landmark iris (center c, radius r px; u = face-up unit vector) on the binarized drawing:
    -> (center, radius, highlight center or None, highlight radius, region) px, or None if the iris is not drawn
    solid. The circle is refined on the drawn iris edge (rays where no lid covers it); region = outline (px) of the
    drawn dark shape inside that circle (the lids cut it, curved), None if the whole circle is drawn."""
    H, W = ink.shape
    R = int(r * 1.6) + 3
    x0, y0, x1, y1 = max(0, int(c[0]) - R), max(0, int(c[1]) - R), min(W, int(c[0]) + R + 1), min(H, int(c[1]) + R + 1)
    sub = ink[y0:y1, x0:x1].astype(bool)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    V = np.stack([xx - c[0], yy - c[1]], -1).astype(float)
    dist_c = np.hypot(V[..., 0], V[..., 1])
    if sub[dist_c < r].mean() < 0.45:
        return None                                       # iris drawn open (outline only): leave it to the tracer
    holes = ~sub                                          # small enclosed white spots (highlights) count as dark
    n, lab, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), 8)
    solid = sub.copy()
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 0.25 * math.pi * r * r and (dist_c[lab == i] < 0.9 * r).all():
            solid[lab == i] = True
    # refine the circle on the visible edge: rays from c, first dark -> white step between 0.6 r and 1.5 r
    s_all = V @ u
    edge = []
    for th in np.linspace(0, 2 * math.pi, 120, endpoint=False):
        dvec = np.array([math.cos(th), math.sin(th)])
        if abs(dvec @ u) > 0.55:                          # top / bottom: lids, not the iris edge
            continue
        for t in np.arange(0.6 * r, 1.5 * r, 0.5):
            q = c + t * dvec
            ix, iy = int(round(q[0])) - x0, int(round(q[1])) - y0
            if not (0 <= ix < sub.shape[1] and 0 <= iy < sub.shape[0]):
                break
            if not solid[iy, ix]:
                edge.append(q)
                break
    if len(edge) >= 12:
        E = np.array(edge)
        A = np.column_stack([2 * E, np.ones(len(E))])
        sol = np.linalg.lstsq(A, (E ** 2).sum(1), rcond=None)[0]
        c2, r2 = sol[:2], math.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0))
        res = np.abs(np.hypot(*(E - c2).T) - r2)
        keep = res < max(1.5, 2 * np.median(res))
        if keep.sum() >= 10:
            A, E = A[keep], E[keep]
            sol = np.linalg.lstsq(A, (E ** 2).sum(1), rcond=None)[0]
            c2, r2 = sol[:2], math.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0))
        if np.hypot(*(c2 - c)) < 0.35 * r and 0.7 * r < r2 < 1.35 * r:
            c, r = c2, r2
        else:                                             # one-sided edge (lashes cover the rest): keep the landmark
            rm = float(np.median(np.hypot(*(np.array(edge) - c).T)))   # center, radius = median edge distance
            if 0.85 * r < rm < 1.4 * r:
                r = rm
        if True:
            V = np.stack([xx - c[0], yy - c[1]], -1).astype(float)
            dist_c, s_all = np.hypot(V[..., 0], V[..., 1]), V @ u
    # region: the drawn dark shape inside the circle (lids cut it, curved), the part connected to the center
    inside = dist_c < r
    if eye_poly is not None:                           # PUPIL_EYE_SHAPE: the dark area of the whole eye opening
        ep = np.zeros(sub.shape, np.uint8)
        cv2.fillPoly(ep, [np.round(np.asarray(eye_poly) - [x0, y0]).astype(np.int32)], 1)
        inside = (ep > 0) & (dist_c < 2.2 * r)
    reg = (solid & inside).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(reg, 8)
    cy_, cx_ = int(round(c[1])) - y0, int(round(c[0])) - x0
    k = lab[cy_, cx_] if 0 <= cy_ < lab.shape[0] and 0 <= cx_ < lab.shape[1] else 0
    if k == 0 and n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    reg = (lab == k).astype(np.uint8)
    cs, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    poly = max(cs, key=cv2.contourArea)[:, 0, :].astype(float) + [x0, y0]
    full = reg.sum() > 0.93 * math.pi * r * r and eye_poly is None
    band = None if full else poly                      # None: the whole circle is drawn
    # highlight: largest white spot inside 0.85 r and inside the region
    white = inside & (dist_c < 0.85 * r) & ~sub & cv2.dilate(reg, np.ones((3, 3), np.uint8)).astype(bool)
    n, lab, st, cen = cv2.connectedComponentsWithStats((white & solid).astype(np.uint8), 8)
    if n > 1:
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        hc, hr = cen[i] + [x0, y0], math.sqrt(st[i, cv2.CC_STAT_AREA] / math.pi)
    else:
        hc, hr = None, 0.0
    return np.asarray(c, float), float(r), hc, hr, band


def pupil_geometry(gray_ink, center_guess, r_guess):
    """Exact pupil circle and highlight from the ink image around a pupil fill: (c, r, hc, hr) in px."""
    H, W = gray_ink.shape
    cx, cy = center_guess
    R = int(r_guess * 2.2)
    x0, y0 = max(0, int(cx) - R), max(0, int(cy) - R)
    sub = gray_ink[y0:int(cy) + R, x0:int(cx) + R].astype(np.uint8)
    # largest inscribed circle of the ink with holes (the highlight) filled: lids and lashes attached to the
    # pupil cannot pull it off-center the way a centroid or an opening would
    from scipy.ndimage import binary_fill_holes
    solid = binary_fill_holes(sub > 0).astype(np.uint8)
    dt = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    yy0, xx0 = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
    near = np.hypot(xx0 + x0 - cx, yy0 + y0 - cy) < r_guess * 1.2
    j = np.argmax(np.where(near, dt, 0))
    py, px_ = np.unravel_index(j, dt.shape)
    pc = np.array([px_ + x0, py + y0], float)
    pr = float(dt[py, px_]) + 0.5
    # highlight: white pixels inside 0.85 r
    yy, xx = np.mgrid[0:sub.shape[0], 0:sub.shape[1]]
    inside = np.hypot(xx + x0 - pc[0], yy + y0 - pc[1]) < 0.85 * pr
    white = (inside & (sub == 0)).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(white, 8)
    if n > 1:
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        hc = cen[i] + [x0, y0]
        hr = math.sqrt(st[i, cv2.CC_STAT_AREA] / math.pi)
    else:
        hc, hr = None, 0.0
    return pc, pr, hc, hr


def pupil_stroke(c, r, hc, hr, pitch, pen, band=None):
    """Concentric rings inside a circle (paper mm), skipping a highlight circle; joined where the link is clear.
    band: each ring follows the lid chords (as far inside them as it is inside the circle edge)."""
    excl = hr + pen / 2 if hc is not None else 0.0
    arcs = []
    rk = r - pen / 2
    while rk > pitch * 0.4:
        th = np.linspace(0, 2 * np.pi, max(24, int(2 * np.pi * rk / 0.3)), endpoint=False)
        pts = band_clamp(c + rk * np.column_stack([np.cos(th), np.sin(th)]), c, band, r - rk)
        ok = np.ones(len(th), bool) if hc is None else np.hypot(*(pts - hc).T) > excl
        if ok.all():
            arcs.append(np.vstack([pts, pts[:1]]))
        elif ok.any():
            j = int(np.argmin(ok))                          # rotate so the run starts after a gap
            okr, ptsr = np.roll(ok, -j), np.roll(pts, -j, axis=0)
            runs, cur = [], []
            for good, p in zip(okr, ptsr):
                if good:
                    cur.append(p)
                elif cur:
                    runs.append(np.array(cur)); cur = []
            if cur:
                runs.append(np.array(cur))
            arcs += [r_ for r_ in runs if len(r_) > 2]
        rk -= pitch
    arcs.append(c[None, :].copy())
    # chain: each next arc oriented to start near the current end; join if the link stays clear of the highlight
    out, cur = [], arcs[0]
    for a in arcs[1:]:
        e = cur[-1]
        if len(a) > 1 and np.linalg.norm(a[-1] - e) < np.linalg.norm(a[0] - e):
            a = a[::-1]
        if len(a) > 1 and np.allclose(a[0], a[-1]):            # full ring: start it at its point closest to e
            j = int(np.argmin(np.hypot(*(a[:-1] - e).T)))
            a = np.vstack([a[j:-1], a[:j + 1]])
        seg = np.linspace(e, a[0], 6)
        clear = hc is None or np.min(np.hypot(*(seg - hc).T)) > excl
        if clear and np.linalg.norm(a[0] - e) < 2.5 * pitch:
            cur = np.vstack([cur, a])
        else:
            out.append(cur)
            cur = a
    out.append(cur)
    return [o for o in out if len(o) > 1 or len(out) == 1]


def clip_out_circles(p, circles):
    """Split a polyline where it enters any (center, radius[, band]) region (band: the circle cut by the lid
    chords, see band_clamp); returns the outside pieces."""
    inside = np.zeros(len(p), bool)
    for c, r, *bd in circles:
        if bd and isinstance(bd[0], PupilRegion):     # the drawn pupil shape itself: lid lines end on its edge
            inside |= bd[0].depth(p) > PEN_MM / 2
            continue
        m = np.hypot(*(p - c).T) < r
        if bd and bd[0] is not None:
            s_ = band_s(p, c, bd[0])
            m &= (s_ > bd[0][1]) & (s_ < bd[0][2])
        inside |= m
    pieces, cur = [], []
    for q, bad in zip(p, inside):
        if bad:
            if len(cur) > 1:
                pieces.append(np.array(cur))
            cur = []
        else:
            cur.append(q)
    if len(cur) > 1:
        pieces.append(np.array(cur))
    return pieces


# hand-placed feature curves (a per-drawing fix script sets these before calling process()):
# {name: {"erase": [(cx, cy, ax, ay)] ellipses, traced strokes mostly inside removed; "curves": [control points]}}
FEATURE_OVERRIDES = {}
FEATURES = ""                         # key into FEATURE_OVERRIDES ("" = none)
ERASE_CUT = []                        # [(cx, cy, rx, ry)] ellipses in drawing px: every line is cut where it passes inside
                                      #   (per-drawing hand fixes, set from a fix script; [] = none)


def spline(pts, step_px=1.0):
    from scipy.interpolate import splprep, splev
    p = np.asarray(pts, float)
    if len(p) < 3:
        return resample(p, step_px)
    tck, _ = splprep(p.T, s=0, k=min(3, len(p) - 1))
    u = np.linspace(0, 1, max(20, int(length(p) / step_px)))
    return np.column_stack(splev(u, tck))


# ---------------------------------------------------------------- 4: cleanup
def join_strokes(items, join_px, max_deg, span_px, hair_join_px):
    from scipy.spatial import cKDTree
    items = list(items)
    joins = 0
    cos_min = math.cos(math.radians(max_deg))
    reach = max(join_px, hair_join_px)
    while True:
        ends, owner = [], []
        for i, it in enumerate(items):
            if it["cat"] == "fill" or is_closed(it["p"]):
                continue
            ends += [it["p"][0], it["p"][-1]]
            owner += [(i, False), (i, True)]
        if len(ends) < 2:
            return items, joins
        E = np.array(ends)
        cands = []
        for a, b in cKDTree(E).query_pairs(reach):
            (i, ea), (j, eb) = owner[a], owner[b]
            if i == j:
                continue
            d = float(np.linalg.norm(E[a] - E[b]))
            hair = items[i]["cat"] == "hair" and items[j]["cat"] == "hair"
            ok = False
            if hair and d <= hair_join_px:
                out_a = end_dir(items[i]["p"], ea, span_px)
                out_b = end_dir(items[j]["p"], eb, span_px)
                ok = (float(out_a @ -out_b) >= cos_min                      # straight on
                      or (HAIR_THORNS and float(out_a @ out_b) >= math.cos(math.radians(THORN_DEG))))   # thorn tip
            elif d <= join_px and items[i]["cat"] == items[j]["cat"]:
                out_a = end_dir(items[i]["p"], ea, span_px)
                into_b = -end_dir(items[j]["p"], eb, span_px)
                ok = float(out_a @ into_b) >= cos_min
            if ok:
                cands.append((d, i, ea, j, eb))
        if not cands:
            return items, joins
        cands.sort()
        busy, merged_items = set(), []
        for _, i, ea, j, eb in cands:
            if i in busy or j in busy:
                continue
            busy |= {i, j}
            A = items[i]["p"] if ea else items[i]["p"][::-1]
            B = items[j]["p"] if not eb else items[j]["p"][::-1]
            merged_items.append(dict(items[i], p=np.vstack([A, B])))
            joins += 1
        items = [it for k, it in enumerate(items) if k not in busy] + merged_items


def region_of(p, ell, shape):
    """face / clothing / hair. ell: one face ellipse (cx, cy, a, b) or a list (group drawing: face if inside any;
    else below / beside the face nearest the stroke)."""
    if isinstance(ell, list):
        q = np.asarray(p)
        for e_ in ell:
            cx, cy, a, b = e_
            if ((((q[:, 0] - cx) / a) ** 2 + ((q[:, 1] - cy) / b) ** 2) <= 1.0).mean() >= 0.5:
                return "face"
        ell = min(ell, key=lambda e_: math.hypot((q[:, 0].mean() - e_[0]) / e_[2], (q[:, 1].mean() - e_[1]) / e_[3]))
    cx, cy, a, b = ell
    q = np.asarray(p)
    inside = (((q[:, 0] - cx) / a) ** 2 + ((q[:, 1] - cy) / b) ** 2) <= 1.0
    if inside.mean() >= 0.5:
        return "face"
    below = q[:, 1] > cy + 0.75 * b
    return "clothing" if below.mean() >= 0.5 else "hair"


# ---------------------------------------------------------------- 5-6: time, order, placement
def nn_order(starts, ends, pos):
    n = len(starts)
    left = np.ones(n, bool)
    out = []
    pos = np.asarray(pos, float)
    for _ in range(n):
        ds = np.where(left, np.hypot(*(starts - pos).T), np.inf)
        de = np.where(left, np.hypot(*(ends - pos).T), np.inf)
        i, j = int(np.argmin(ds)), int(np.argmin(de))
        k, rev = (i, False) if ds[i] <= de[j] else (j, True)
        left[k] = False
        out.append((k, rev))
        pos = starts[k] if rev else ends[k]
    return out


def group_of(it):
    return "face" if it["cat"] == "fill" else it["cat"]


def _ends(seq, starts, ends):
    S = np.array([ends[k] if r else starts[k] for k, r in seq], float)
    E = np.array([starts[k] if r else ends[k] for k, r in seq], float)
    return S, E


def two_opt(seq, bounds, starts, ends, pos):
    """2-opt inside each group block (bounds: [(b0, b1)]): reverse seq[i..j] (each stroke flipped too) when that
    shortens the travel, j = i included (flip one stroke); the links into the next group count, so the move
    between groups is optimized too. Runs until no move improves. -> (seq, moves)."""
    seq = list(seq)
    n = len(seq)
    S, E = _ends(seq, starts, ends)
    pos = np.asarray(pos, float)
    moves = 0
    while True:
        improved = False
        for b0, b1 in bounds:
            for i in range(b0, b1):
                js = np.arange(i, b1)
                prevE = pos if i == 0 else E[i - 1]
                has_next = js + 1 < n
                nxt = np.where(has_next[:, None], S[np.minimum(js + 1, n - 1)], 0.0)
                old = np.hypot(*(prevE - S[i])) + np.where(has_next, np.hypot(*(E[js] - nxt).T), 0.0)
                new = np.hypot(*(prevE - E[js]).T) + np.where(has_next, np.hypot(*(S[i] - nxt).T), 0.0)
                gain = old - new
                k = int(np.argmax(gain))
                if gain[k] > 1e-6:
                    j = int(js[k])
                    seq[i:j + 1] = [(q, not r) for q, r in reversed(seq[i:j + 1])]
                    S[i:j + 1], E[i:j + 1] = E[i:j + 1][::-1].copy(), S[i:j + 1][::-1].copy()
                    moves += 1
                    improved = True
        if not improved:
            return seq, moves


def or_opt(seq, bounds, starts, ends, pos, max_len=3):
    """Or-opt inside each group block: move a run of 1..max_len consecutive strokes (as is or reversed) to the
    best other place in its block when that shortens the travel. Until no move improves. -> (seq, moves)."""
    seq = list(seq)
    n = len(seq)
    pos = np.asarray(pos, float)
    moves = 0
    d = lambda a, b: float(np.hypot(*(np.asarray(a) - np.asarray(b))))
    while True:
        improved = False
        for b0, b1 in bounds:
            for L in range(1, max_len + 1):
                i = b0
                while i + L <= b1:
                    S, E = _ends(seq, starts, ends)
                    s_seg, e_seg = S[i], E[i + L - 1]
                    prev = pos if i == 0 else E[i - 1]
                    nxt = S[i + L] if i + L < n else None
                    rem = d(prev, s_seg) + (d(e_seg, nxt) - d(prev, nxt) if nxt is not None else 0.0)
                    ps = np.array([p for p in range(b0, b1 + 1) if p < i or p > i + L])
                    if len(ps) == 0:
                        i += 1
                        continue
                    A = np.array([pos if p == 0 else E[p - 1] for p in ps])
                    has_b = ps < n
                    B = np.array([S[p] if p < n else (0.0, 0.0) for p in ps])
                    ab = np.where(has_b, np.hypot(*(A - B).T), 0.0)
                    fwd = np.hypot(*(A - s_seg).T) + np.where(has_b, np.hypot(*(B - e_seg).T), 0.0) - ab
                    rev = np.hypot(*(A - e_seg).T) + np.where(has_b, np.hypot(*(B - s_seg).T), 0.0) - ab
                    cost = np.minimum(fwd, rev)
                    k = int(np.argmin(cost))
                    if rem - cost[k] > 1e-6:
                        p = int(ps[k])
                        seg = seq[i:i + L]
                        if rev[k] < fwd[k]:
                            seg = [(q, not r) for q, r in reversed(seg)]
                        rest = seq[:i] + seq[i + L:]
                        at = p if p < i else p - L
                        seq = rest[:at] + seg + rest[at:]
                        moves += 1
                        improved = True
                    i += 1
        if not improved:
            return seq, moves


def plan_order(items, start, opt=True):
    """Drawing order: ORDER_GROUPS one after the other (pupils / fills count as face; any other group last),
    nearest neighbour inside each from where the previous group ended; opt: 2-opt until converged, then or-opt,
    repeated until neither improves. -> [(item index, reversed)]."""
    starts = np.array([it["p"][0] for it in items], float)
    ends = np.array([it["p"][-1] for it in items], float)
    groups = list(ORDER_GROUPS) + sorted({group_of(it) for it in items} - set(ORDER_GROUPS))
    seq, bounds, pos = [], [], np.asarray(start, float)
    for g in groups:
        ks = [k for k, it in enumerate(items) if group_of(it) == g]
        if not ks:
            continue
        sub = nn_order(starts[ks], ends[ks], pos)
        bounds.append((len(seq), len(seq) + len(sub)))
        seq += [(ks[k], r) for k, r in sub]
        k, r = seq[-1]
        pos = starts[k] if r else ends[k]
    if opt:
        while True:
            seq, m1 = two_opt(seq, bounds, starts, ends, start)
            seq, m2 = or_opt(seq, bounds, starts, ends, start)
            if m2 == 0:
                break
    return seq


def travel_stats(strokes, start):
    """Total hover travel (mm, from `start` through every stroke) and the longest single move."""
    pts = [np.asarray(start, float)]
    moves = []
    for s in strokes:
        moves.append(float(np.hypot(*(np.asarray(s[0]) - pts[-1]))))
        pts.append(np.asarray(s[-1], float))
    return sum(moves), max(moves) if moves else 0.0


def est_overrides(extra=None):
    """(overrides, camera) for run_drawing.plan_file from EST_OVERRIDES / EST_CAMERA (+ extra params)."""
    import run_drawing as R
    if EST_OVERRIDES == "run_drawing":
        over = dict(R.OVERRIDES)
        cam = over.pop("USE_CAMERA_POSE", R.USE_CAMERA_POSE)
    else:
        over, cam = dict(EST_OVERRIDES), EST_CAMERA
    over.update(extra or {})
    return over, bool(cam)


def plan_time(strokes, extra=None, checks=False, labels=None):
    """run_drawing's plan + estimate of these strokes (paper mm, in drawing order), no hardware. checks False: its
    timing-only plan (same times, fast); True: also every safety check run_drawing makes (reach, joint limits).
    labels: region per stroke (face / hair / clothing / fill), for run_drawing's LABEL_OVERRIDES stroke speeds."""
    import run_drawing as R
    over, cam = est_overrides(extra)
    return R.plan_file([np.asarray(s, float).tolist() for s in strokes], over, camera=cam, checks=checks,
                       labels=labels)


def home_xy():
    from robot.kinematics import load_config
    return np.array(load_config()["home_hover"], float)


def mirror_pairs(items, m, e, tol):
    """Face strokes (not features / fills) with a mirror twin across the face axis (through m, perpendicular to the
    eye-line unit vector e): mutual best matches whose mean mirrored distance is < tol mm and lengths within 2x.
    -> {index: twin index}."""
    from scipy.spatial import cKDTree
    idx = [i for i, it in enumerate(items) if it["cat"] == "face" and not it.get("key") and not it.get("feature")]
    pts = {i: resample(items[i]["p"], 0.5) for i in idx}
    trees = {i: cKDTree(pts[i]) for i in idx}
    mir = lambda q: q - 2 * ((q - m) @ e)[:, None] * e
    best = {}
    for i in idx:
        mi, Li = mir(pts[i]), length(items[i]["p"])
        cands = []
        for j in idx:
            Lj = length(items[j]["p"])
            if j == i or not (0.5 <= Li / max(Lj, 1e-9) <= 2):
                continue
            d = 0.5 * (trees[j].query(mi)[0].mean() + cKDTree(mi).query(pts[j])[0].mean())
            if d < tol:
                cands.append((d, j))
        if cands:
            best[i] = min(cands)[1]
    return {i: j for i, j in best.items() if best.get(j) == i}


def floating_hair(items, gap, lock_mm):
    """Hair strokes in groups (strokes within `gap` mm of each other, chained) that touch no face / clothing /
    fill stroke and are shorter than lock_mm in total. -> set of indices."""
    from scipy.spatial import cKDTree
    P, owner = [], []
    for i, it in enumerate(items):
        q = resample(it["p"], 0.5)
        P.append(q)
        owner += [i] * len(q)
    if not P:
        return set()
    owner = np.array(owner)
    parent = list(range(len(items)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in cKDTree(np.vstack(P)).query_pairs(gap):
        ra, rb = find(owner[a]), find(owner[b])
        if ra != rb:
            parent[ra] = rb
    groups = {}
    for i in range(len(items)):
        groups.setdefault(find(i), []).append(i)
    out = set()
    for g in groups.values():
        if any(items[i]["cat"] != "hair" for i in g):
            continue
        if sum(length(items[i]["p"]) for i in g) < lock_mm:
            out |= set(g)
    return out


def stroke_graph(items, gap):
    """Adjacency (index sets): strokes with any points within `gap` mm."""
    from scipy.spatial import cKDTree
    P, owner = [], []
    for i, it in enumerate(items):
        q = resample(it["p"], 0.5)
        P.append(q)
        owner += [i] * len(q)
    adj = [set() for _ in items]
    if not P:
        return adj
    owner = np.array(owner)
    for a, b in cKDTree(np.vstack(P)).query_pairs(gap):
        i, j = owner[a], owner[b]
        if i != j:
            adj[i].add(j)
            adj[j].add(i)
    return adj


def anchored(items, adj, gone, lock_mm):
    """Indices reachable (not in `gone`) from a non-hair stroke or from a hair group >= lock_mm long."""
    alive = [i for i in range(len(items)) if i not in gone]
    seen, comp_of, comps = set(), {}, []
    for i in alive:                                   # components
        if i in seen:
            continue
        stack, comp = [i], []
        seen.add(i)
        while stack:
            k = stack.pop()
            comp.append(k)
            for j in adj[k]:
                if j not in gone and j not in seen:
                    seen.add(j)
                    stack.append(j)
        comps.append(comp)
    out = set()
    for comp in comps:
        if any(items[k]["cat"] != "hair" for k in comp) or sum(length(items[k]["p"]) for k in comp) >= lock_mm:
            out |= set(comp)
    return out


def thorn_units(items, tol_mm, deg):
    """Hair strokes whose ends meet at a sharp tip (ends within tol_mm, end directions within deg) -> unit id per
    item (union-find); other items are their own unit."""
    parent = list(range(len(items)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    ends = []
    for i, it in enumerate(items):
        if it["cat"] == "hair" and len(it["p"]) >= 3 and not is_closed(it["p"]):
            for at_end in (False, True):
                ends.append((i, it["p"][-1] if at_end else it["p"][0], end_dir(it["p"], at_end, 2.0)))
    c = math.cos(math.radians(deg))
    for a in range(len(ends)):
        for b in range(a + 1, len(ends)):
            (i, pa, da), (j, pb, db) = ends[a], ends[b]
            if i != j and np.hypot(*(pa - pb)) <= tol_mm and float(da @ db) >= c:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(items))]


def box_inner():
    x0, y0, x1, y1 = DRAW_BOX
    return x0 + MARGIN_MM, y0 + MARGIN_MM, x1 - MARGIN_MM, y1 - MARGIN_MM


_ROT = [ROTATE_DEG]                   # rotation of the drawing being processed (set per drawing in process())


def rot_deg():
    return _ROT[0]


def make_placement(shape, pts=None, box=None, margin=None):
    """Similarity transform image px -> paper mm that fits `pts` (default: the image frame corners) into `box`."""
    H, W = shape
    th = math.radians(rot_deg())
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    to_up = lambda p: np.column_stack([p[:, 0], -p[:, 1]])
    if pts is None:
        pts = np.array([[0, 0], [W, 0], [0, H], [W, H]], float)
    corners = to_up(np.asarray(pts, float)) @ R.T
    lo, hi = corners.min(0), corners.max(0)
    bx = box or DRAW_BOX
    m = MARGIN_MM if margin is None else margin
    x0, y0, x1, y1 = bx[0] + m, bx[1] + m, bx[2] - m, bx[3] - m
    sc = min((x1 - x0) / (hi[0] - lo[0]), (y1 - y0) / (hi[1] - lo[1]))
    off = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - sc * (lo + hi) / 2
    return (lambda p: sc * (to_up(np.asarray(p, float)) @ R.T) + off), sc


def render_paper(strokes, ppm=10, travel=False):
    W, H = int(round(PAPER_LONG * ppm)), int(round(PAPER_SHORT * ppm))
    img = np.full((H, W, 3), 255, np.uint8)
    to_px = lambda q: np.column_stack([q[:, 0] * ppm, (PAPER_SHORT - q[:, 1]) * ppm])
    x0, y0, x1, y1 = DRAW_BOX
    cv2.rectangle(img, tuple(np.round(to_px(np.array([[x0, y1]]))[0]).astype(int)),
                  tuple(np.round(to_px(np.array([[x1, y0]]))[0]).astype(int)), (170, 170, 170), 2, cv2.LINE_AA)
    th = max(1, int(round(PEN_MM * ppm)))
    if travel:
        for a, b in zip(strokes, strokes[1:]):
            q = np.round(to_px(np.array([a[-1], b[0]])) * 4).astype(np.int32)
            cv2.line(img, tuple(q[0]), tuple(q[1]), (170, 170, 255), 2, cv2.LINE_AA, shift=2)
    for s in strokes:
        q = np.round(to_px(np.asarray(s)) * 4).astype(np.int32)
        cv2.polylines(img, [q], False, (20, 20, 20), th, cv2.LINE_AA, shift=2)
    if travel:
        for s in strokes:
            q = np.round(to_px(np.asarray(s[:1]))).astype(int)[0]
            cv2.circle(img, tuple(q), max(2, th // 2), (0, 150, 0), -1, cv2.LINE_AA)
    return img


def rotated_back(preview, ppm=10):
    x0, y0, x1, y1 = DRAW_BOX
    sub = preview[int(round((PAPER_SHORT - y1) * ppm)):int(round((PAPER_SHORT - y0) * ppm)),
                  int(round(x0 * ppm)):int(round(x1 * ppm))]
    k = int(round(-rot_deg() / 90)) % 4
    return np.ascontiguousarray(np.rot90(sub, k=k))


CROP_PPM = 25                         # px per mm of the smoothing crops
PUPIL_PPM = 60                        # px per mm of the pupil previews
LAST_HL = None                        # (offset / pupil radius, highlight radius / pupil radius) of the last drawing


def shared_highlight(det):
    """det: [(pupil center, radius, detected highlight center or None, its radius)] paper mm -> one highlight for
    both eyes: (offset from the pupil center as a fraction of the pupil radius (2-vector), radius mm), the
    detected offsets / radii averaged, radius at least HIGHLIGHT_MIN_R_MM. None if no highlight was found."""
    global LAST_HL
    got = [((hc - c) / r, hr, r) for c, r, hc, hr in det if hc is not None]
    if not got:
        LAST_HL = None
        return None
    frac = np.mean([g[0] for g in got], axis=0)
    hr = max(float(np.mean([g[1] for g in got])), HIGHLIGHT_MIN_R_MM)
    for k, (f, h, r) in enumerate(got, 1):
        print(f"  highlight {k}: offset ({f[0]:+.2f}, {f[1]:+.2f}) x r, radius {h:.2f} mm")
    print(f"  shared highlight: offset ({frac[0]:+.2f}, {frac[1]:+.2f}) x pupil radius, radius {hr:.2f} mm "
          f"(at least HIGHLIGHT_MIN_R_MM {HIGHLIGHT_MIN_R_MM}), both pupils")
    LAST_HL = (frac, float(np.mean([g[1] / g[2] for g in got])))     # detected size (before the minimum)
    return frac, hr


def render_box(strokes, box, ppm, pen=None):
    """True-scale render of the paper region box (x0, y0, x1, y1 mm), pen width `pen` (default PEN_MM)."""
    x0, y0, x1, y1 = box
    img = np.full((int(round((y1 - y0) * ppm)), int(round((x1 - x0) * ppm)), 3), 255, np.uint8)
    th = max(1, int(round((pen or PEN_MM) * ppm)))
    for s in strokes:
        q = np.asarray(s, float)
        q = np.round(np.column_stack([(q[:, 0] - x0) * ppm, (y1 - q[:, 1]) * ppm]) * 4).astype(np.int32)
        if len(q) == 1:
            cv2.circle(img, tuple(q[0]), th // 2, (20, 20, 20), -1, cv2.LINE_AA, shift=2)
        else:
            cv2.polylines(img, [q], False, (20, 20, 20), th, cv2.LINE_AA, shift=2)
    return img


def view_crop(preview, pad_px=40):
    """preview.png (already upright for viewing) cut to its strokes plus pad_px of white on every side: for
    comparison sheets / popups. Only white margin is removed, never ink (the grey page frame is ignored)."""
    if preview is None:
        return None
    g = preview if preview.ndim == 2 else cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(g < 128)
    if not len(xs):
        return preview
    H, W = g.shape
    return preview[max(0, ys.min() - pad_px):min(H, ys.max() + pad_px + 1),
                   max(0, xs.min() - pad_px):min(W, xs.max() + pad_px + 1)]


def upright(img):
    """Paper-frame image rotated back so the head is up (undoes ROTATE_DEG)."""
    return np.ascontiguousarray(np.rot90(img, k=int(round(-rot_deg() / 90)) % 4))


def hcat(imgs, gap=12):
    """Images side by side (heights padded to match), with a grey gap between them."""
    h = max(x.shape[0] for x in imgs)
    pad = [np.vstack([x, np.full((h - x.shape[0], x.shape[1], 3), 255, np.uint8)]) for x in imgs]
    out = [pad[0]]
    for x in pad[1:]:
        out += [np.full((h, gap, 3), 200, np.uint8), x]
    return np.hstack(out)


def label_img(img, text):
    band = np.full((34, img.shape[1], 3), 255, np.uint8)
    cv2.putText(band, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([band, img])


def crop_boxes(items, labels, strokes, pupils, place, warp, pupil_mm):
    """Zoom boxes (paper mm) for the smoothing check: each eye, the mouth, the densest patch of hair."""
    if pupils is None:
        return []
    e = [place(warp(np.asarray(p, float)[None]))[0] for p in pupils]
    ipd = float(np.hypot(*(e[0] - e[1])))
    mid = (np.asarray(pupils[0], float) + np.asarray(pupils[1], float)) / 2
    ipd_px = float(np.hypot(*(np.asarray(pupils[0], float) - pupils[1])))
    mouth = place(warp((mid + [0, 1.05 * ipd_px])[None]))[0]
    sq = lambda c, side: (c[0] - side / 2, c[1] - side / 2, c[0] + side / 2, c[1] + side / 2)
    boxes = [("eye 1", sq(e[0], 0.75 * ipd)), ("eye 2", sq(e[1], 0.75 * ipd)), ("mouth", sq(mouth, 0.9 * ipd))]
    hair = [np.asarray(s, float) for s, lab in zip(strokes, labels) if lab == "hair"]
    if hair:
        pts = np.vstack(hair)
        b = 0.6 * ipd
        H_, xe, ye = np.histogram2d(pts[:, 0], pts[:, 1], bins=[np.arange(pts[:, 0].min(), pts[:, 0].max() + b, b),
                                                               np.arange(pts[:, 1].min(), pts[:, 1].max() + b, b)])
        i, j = np.unravel_index(int(np.argmax(H_)), H_.shape)
        boxes.append(("hair patch", sq(((xe[i] + xe[i + 1]) / 2, (ye[j] + ye[j + 1]) / 2), b)))
    return boxes


def pupil_img(strokes, c, r, hc, hr):
    """True-scale zoom of one pupil: the strokes at pen width, the target circle (red) and highlight (blue) as
    thin outlines, a 1 mm scale bar."""
    m = r + 0.8
    box = (c[0] - m, c[1] - m, c[0] + m, c[1] + m)
    img = render_box(strokes, box, PUPIL_PPM)
    to_px = lambda q: (int(round((q[0] - box[0]) * PUPIL_PPM)), int(round((box[3] - q[1]) * PUPIL_PPM)))
    cv2.circle(img, to_px(c), int(round(r * PUPIL_PPM)), (0, 0, 230), 1, cv2.LINE_AA)
    if hc is not None:
        cv2.circle(img, to_px(hc), int(round(hr * PUPIL_PPM)), (230, 120, 0), 1, cv2.LINE_AA)
    img = upright(img)
    cv2.line(img, (10, img.shape[0] - 12), (10 + PUPIL_PPM, img.shape[0] - 12), (0, 140, 0), 3)
    cv2.putText(img, "1 mm", (14 + PUPIL_PPM, img.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 0), 1)
    return img


def eye_outline(c, r):
    """Short almond eye outline around a pupil (head up = ROTATE_DEG + 90): upper and lower lid."""
    up = np.array([math.cos(math.radians(rot_deg() + 90)), math.sin(math.radians(rot_deg() + 90))])
    side = np.array([-up[1], up[0]])
    k = r / 4.7
    t = np.linspace(-1, 1, 45)[:, None]
    upper = c + side * t * 11 * k + up * (-1 + 7.4 * (1 - t ** 2)) * k
    lower = c + side * t[::-1] * 11 * k + up * (-1 - 5.0 * (1 - t[::-1] ** 2)) * k
    return [upper, lower]


def make_pupil_test(out_root):
    """pupil_test.json (project root): the PUPIL_TEST_MODES fills side by side at PUPIL_TEST_R_MM, centred on
    PUPIL_TEST_CENTER, each with the shared highlight (relative offset and size of the last drawing's, else a
    default) and a short eye outline. Prints the planned time (run_drawing planner, both corner rules)."""
    r = PUPIL_TEST_R_MM
    if HIGHLIGHT and LAST_HL is not None:
        frac, ratio = LAST_HL
        src = "the drawing's shared highlight"
    else:
        frac, ratio = np.array([0.3, 0.3]), HIGHLIGHT_MIN_R_MM / r
        src = "default"
    hr = max(ratio * r, HIGHLIGHT_MIN_R_MM)
    strokes, labels, pupils = [], [], []
    for i, mode in enumerate(PUPIL_TEST_MODES):
        c = np.array([PUPIL_TEST_CENTER[0] + (i - (len(PUPIL_TEST_MODES) - 1) / 2) * PUPIL_TEST_GAP_MM, PUPIL_TEST_CENTER[1]], float)
        hc = c + frac * r if HIGHLIGHT else None
        parts = pupil_fill(c, r, hc, hr, mode)
        strokes += parts
        labels += [f"pupil_{mode}"] * len(parts)
        for lid in eye_outline(c, r):
            strokes.append(lid)
            labels.append(f"eye_{mode}")
        pupils.append((mode, c, hc, parts))
    strokes = [np.round(s, 3).tolist() for s in strokes]
    (ROOT / "pupil_test.json").write_text(json.dumps(strokes))
    out, run = out_folder(out_root, "pupil_test")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pupil_test.json").write_text(json.dumps(strokes))
    mark_latest(out_root, "pupil_test", run)
    (out / "pupil_test_labels.json").write_text(json.dumps(labels))
    cv2.imwrite(str(out / "preview_order.png"), upright(render_paper(strokes, travel=True)))
    row = [label_img(pupil_img(parts, c, r, hc, hr), f"{mode}: {len(parts)} stroke(s), {sum(length(q) for q in parts):.0f} mm")
           for mode, c, hc, parts in pupils]
    cv2.imwrite(str(out / "pupils_true_scale.png"), hcat(row))
    xs = np.vstack(strokes)
    cv2.imwrite(str(out / "preview_zoom.png"), upright(render_box(strokes, (xs[:, 0].min() - 3, xs[:, 1].min() - 3,
                                                                           xs[:, 0].max() + 3, xs[:, 1].max() + 3), 20)))
    print(f"\n== pupil test page -> {ROOT / 'pupil_test.json'} ({len(strokes)} strokes; pupils r {r} mm, "
          f"highlight r {hr:.2f} mm at ({frac[0]:+.2f}, {frac[1]:+.2f}) x r, {src}; previews in {out})")
    for mode, c, hc, parts in pupils:
        print(f"  {mode:13} at ({c[0]:.0f}, {c[1]:.0f}): {len(parts)} stroke(s), {sum(length(q) for q in parts):.0f} mm")
    for name, extra in [("estimate (EST_OVERRIDES)", {}), ("old corner rule", {"USE_CORNER_SPEED": False}),
                        ("new corner rule", {"USE_CORNER_SPEED": True})]:
        e = plan_time(strokes, extra)
        print(f"  {name}: {e['total'] / 60:.2f} min ({e['total']:.0f} s; pen-down {e['phases']['pen_down']:.0f} s)")


# ---------------------------------------------------------------- driver
def drawing_name(path):
    """Folder name for a drawing: its file name, except an ai_portrait candidate
    (.../ai_runs/<subject>/<timestamp>/candidate_k[_clean].png) -> (<subject>, "c<k>[_clean]")."""
    import re
    p = Path(path)
    m = re.fullmatch(r"candidate_(\d+)(_clean)?", p.stem)
    if m and len(p.parents) >= 3 and p.parents[2].name == "ai_runs":
        return p.parents[1].name, f"c{m.group(1)}" + ("_clean" if m.group(2) else "")
    return p.stem, ""


def out_folder(out_root, name, tag=""):
    """-> (output folder, run folder name for latest.txt). "new": a new timestamped folder (never reused),
    tag appended (e.g. the candidate); "overwrite": OUT_DIR/<name>/ itself (RUN_TAG, if any, appended)."""
    from datetime import datetime
    if OUTPUT_MODE == "overwrite":
        return out_root / (name + (f"_{RUN_TAG}" if RUN_TAG else "")), "."
    if OUTPUT_MODE != "new":
        raise SystemExit(f"OUTPUT_MODE = {OUTPUT_MODE!r}: use 'new' or 'overwrite'")
    base = out_root / name
    run = (datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{tag}" if tag else "")
           + (f"_{RUN_TAG}" if RUN_TAG else ""))
    k, cand = 1, run
    while (base / cand).exists():                     # same second (or tag): never touch an earlier run
        k += 1
        cand = f"{run}_{k}"
    return base / cand, cand


def mark_latest(out_root, name, run):
    if run != ".":
        (out_root / name / "latest.txt").write_text(run + "\n")


def use_paper():
    """PAPER -> PAPER_LONG, PAPER_SHORT, DRAW_BOX; prints a reminder when config.yaml's sheet (what run_drawing
    checks the strokes against) is a different size."""
    global PAPER_LONG, PAPER_SHORT, DRAW_BOX
    if PAPER is not None:
        if PAPER not in PAPERS:
            raise SystemExit(f"PAPER = {PAPER!r}: use one of {list(PAPERS)} or None")
        PAPER_LONG, PAPER_SHORT, DRAW_BOX = PAPERS[PAPER]
    try:
        from robot.kinematics import PAPER_LONG as CL, PAPER_SHORT as CS
    except Exception:
        return
    if abs(CL - PAPER_LONG) > 0.5 or abs(CS - PAPER_SHORT) > 0.5:
        print(f"  NOTE: laid out for a {PAPER_LONG:g} x {PAPER_SHORT:g} sheet ({PAPER or 'PAPER_LONG / SHORT'}), but "
              f"config.yaml paper is {CL:g} x {CS:g}: set config paper long_mm / short_mm to the sheet on the "
              f"table before run_drawing")


def config_target_min():
    """config.yaml portrait.target_min (None if missing or null)."""
    from robot.kinematics import load_config
    v = (load_config().get("portrait") or {}).get("target_min")
    return None if v is None else float(v)


def process(path, out_root):
    global TARGET_MIN
    from skimage.morphology import skeletonize
    if TARGET_MIN == "config":
        TARGET_MIN = config_target_min()
        print(f"TARGET_MIN {TARGET_MIN} (config.yaml portrait.target_min)")
    dname, dtag = drawing_name(path) if OUTPUT_MODE == "new" else (Path(path).stem, "")
    out, run = out_folder(out_root, dname, dtag)
    out.mkdir(parents=True, exist_ok=True)
    print(f"\n== {path} -> {out}")
    use_paper()
    print(f"  sheet {PAPER_LONG:g} x {PAPER_SHORT:g} mm ({PAPER or 'custom'}), drawing box {DRAW_BOX}")

    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"cannot read {path}")
    H, W = gray.shape
    _ROT[0] = ROTATE_DEG_LANDSCAPE if W > H else ROTATE_DEG
    if W > H:
        print(f"  landscape drawing: rotation {ROTATE_DEG_LANDSCAPE:g} deg (ROTATE_DEG_LANDSCAPE)")
    _, sc = make_placement((H, W), box=ANALYSIS_BOX, margin=0)   # reference scale for all cleanup thresholds
    mm_px = sc
    px = lambda mm: mm / mm_px
    ppm = 1 / mm_px
    print(f"  {W}x{H} px, {mm_px:.4f} mm/px ({ppm:.1f} px/mm)")

    # 1 binarize
    t, ink = cv2.threshold(cv2.GaussianBlur(gray, (3, 3), 0), 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = ink.astype(np.uint8)
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    sk_all = skeletonize(ink.astype(bool))
    hw = float(np.median(dist[sk_all]))
    print(f"  Otsu {t:.0f}, typical line width {2 * hw * mm_px:.2f} mm ({2 * hw:.1f} px)")

    # 1b face landmarks on the drawing: features, irises, face outline (every face; L / irises = the largest)
    faces = (face_landmarks(gray, extra_passes=W > H) or []) if USE_LANDMARKS else []
    L = faces[0] if faces else None
    zone, irises, up = None, [], None
    face_irises, face_up = [], []                     # per face: [(center, r) x 2] sorted by x, up vector
    for F in faces:
        ir = sorted([(F[i], float(np.mean(np.hypot(*(F[i + 1:i + 5] - F[i]).T)))) for i in (468, 473)],
                    key=lambda t: t[0][0])
        e = ir[1][0] - ir[0][0]
        e = e / np.linalg.norm(e)
        face_irises.append(ir)
        face_up.append(np.array([e[1], -e[0]]))      # face-up, perpendicular to the eye line (image y is down)
    if L is not None:
        irises, up = face_irises[0], face_up[0]
        if KEEP_FEATURES:
            zone = feature_zone(L, (H, W))
            for F in faces[1:]:
                zone = zone | feature_zone(F, (H, W))
        print(f"  face landmarks found on the drawing (blur {LANDMARK_BLUR_PX} px): {len(faces)} face(s); largest: "
              f"iris r {irises[0][1] * mm_px:.2f} / {irises[1][1] * mm_px:.2f} mm, eye distance "
              f"{np.hypot(*(irises[1][0] - irises[0][0])) * mm_px:.1f} mm")
        if len(faces) > 1:
            debug_faces(gray, faces, out / "debug_faces.png")
    elif USE_LANDMARKS:
        print("  no face landmarks on the drawing: pupil-pair ellipse, no feature protection")
    multi = len(faces) > 1
    all_irises = [t for ir in face_irises for t in ir]
    fs = 1.0                                          # face-size scale of the face rules (1 = portrait-size faces)
    if faces:
        fs = min(1.0, float(np.median([np.hypot(*(ir[1][0] - ir[0][0])) for ir in face_irises])) * mm_px / FACE_REF_IPD_MM)
        if fs < 1:
            print(f"  small faces: face rules scaled x{fs:.2f} (median eye distance "
                  f"{fs * FACE_REF_IPD_MM:.1f} mm < FACE_REF_IPD_MM {FACE_REF_IPD_MM})")

    # 2 fills
    fills = find_fills(ink, dist, hw, ppm)
    if L is not None:
        ov = L[landmark_ids("FACE_LANDMARKS_FACE_OVAL")]
        (x0_, y0_), (x1_, y1_) = ov.min(0), ov.max(0)
        ell = ((x0_ + x1_) / 2, (y0_ + y1_) / 2, 0.52 * (x1_ - x0_), 0.52 * (y1_ - y0_))
        pupils = (irises[0][0].copy(), irises[1][0].copy())
        if multi:                                     # one ellipse per face (region_of takes the list)
            ells = []
            for F in faces:
                ov_ = F[landmark_ids("FACE_LANDMARKS_FACE_OVAL")]
                (a0, b0), (a1, b1) = ov_.min(0), ov_.max(0)
                ells.append(((a0 + a1) / 2, (b0 + b1) / 2, 0.52 * (a1 - a0), 0.52 * (b1 - b0)))
            ell_cls = ells
        else:
            ells, ell_cls = [ell], ell
    else:
        ell, pupils = face_ellipse(fills, (H, W))
        ells, ell_cls = [ell], ell
    fill_mask = np.zeros_like(ink)
    items = []
    pupil_geo = []
    if GEOMETRIC_PUPILS and L is not None and IRIS_FROM_LANDMARKS:
        for F, ir, up_f in zip(faces, face_irises, face_up):
            eyes_p = [F[eye_loop(F, nm)] for nm in ("FACE_LANDMARKS_LEFT_EYE", "FACE_LANDMARKS_RIGHT_EYE")]
            for c, r in ir:
                pick = (PUPIL_EYE_SHAPE is True or (isinstance(PUPIL_EYE_SHAPE, (list, tuple)) and
                        any(np.hypot(*(np.asarray(q_, float) - c)) < 2 * r for q_ in PUPIL_EYE_SHAPE)))
                ep = min(eyes_p, key=lambda P_: np.hypot(*(P_.mean(0) - c))) if pick else None
                g = iris_geometry(ink, c, r, up_f, hw, ep)
                if g is not None:
                    pupil_geo.append(g)
    n_lines_fill = 0
    for reg, c, area, rnd in fills:
        near_iris = any(np.hypot(*(c - ic)) < 1.3 * ir for ic, ir in all_irises)
        is_pupil = near_iris or (pupils is not None and any(np.allclose(c, pc) for pc in pupils))
        if GEOMETRIC_PUPILS and is_pupil:
            if multi and L is not None and IRIS_FROM_LANDMARKS:     # only the iris itself: heavy lids joined to it
                circ = np.zeros_like(fill_mask)                   #   stay lines (small faces)
                for ic, ir_ in all_irises:
                    cv2.circle(circ, tuple(int(v) for v in ic), int(ir_ * 1.15), 1, -1)
                fill_mask |= (reg.astype(np.uint8) & circ)
            else:
                fill_mask |= reg.astype(np.uint8)
            if not (L is not None and IRIS_FROM_LANDMARKS):
                pupil_geo.append((*pupil_geometry(ink, c, math.sqrt(area / math.pi) / mm_px), None))
            continue
        if NONPUPIL_FILLS == "lines" and not is_pupil:
            n_lines_fill += 1                         # left in the ink: traced as lines
            continue
        fill_mask |= reg.astype(np.uint8)
        for s in concentric_fill(reg, px(FILL_PITCH_MM)):
            items.append({"p": s, "cat": "fill"})
    if n_lines_fill:
        print(f"  {n_lines_fill} other solid area(s) (not pupils) traced as lines (NONPUPIL_FILLS)")
    eye_y = (pupils[0][1] + pupils[1][1]) / 2 + 0.3 * abs(pupils[0][0] - pupils[1][0]) if pupils else None
    print(f"  fills: {len(fills)} (areas mm2 {[round(float(f[2]), 1) for f in fills]}), pupils {'found' if pupils else 'NOT found'}")

    # 3 lines (geometric pupils: their whole disk is masked out, lids are clipped at the circle later)
    for pc, pr, hc, hr, bd in pupil_geo:
        if bd is None:
            cv2.circle(fill_mask, tuple(int(v) for v in pc), int(pr + PUPIL_MASK_PAD * hw), 1, -1)
        else:                                          # the drawn shape, no padding: lid lines run up to it
            cv2.fillPoly(fill_mask, [np.round(bd).astype(np.int32)], 1)
    rest = ink & (1 - cv2.dilate(fill_mask, np.ones((3, 3), np.uint8)))
    sk = skeletonize(rest.astype(bool))
    if pupils:
        cx, cy, a, b = ell
        ey = (pupils[0][1] + pupils[1][1]) / 2
        def lim(y, x, path):
            r = math.hypot((x - cx) / a, (y - cy) / b)
            if not (0.75 < r < 1.2 and y > ey) or len(path) < 3:
                return px(SPUR_MM)
            # a branch running along the face contour is contour, not a wisp: keep it
            (y0, x0), (y1, x1) = path[0], path[-1]
            v = np.array([x1 - x0, y1 - y0], float)
            tx, ty = -(y1 - cy) * a / b, (x1 - cx) * b / a          # ellipse tangent at the junction end
            cosang = abs(v @ [tx, ty]) / max(np.linalg.norm(v) * math.hypot(tx, ty), 1e-9)
            return px(SPUR_MM) if cosang > math.cos(math.radians(CONTOUR_DEG)) else px(EDGE_SPUR_MM)
    else:
        lim = lambda y, x, path: px(SPUR_MM)
    if L is not None and EYE_SPUR_MM > 0:                # lashes: short side branches on the eyes
        eyes_m = np.zeros((H, W), np.uint8)
        for F, ir in zip(faces, face_irises):
            m_ = np.zeros((H, W), np.uint8)
            for name in ("FACE_LANDMARKS_LEFT_EYE", "FACE_LANDMARKS_RIGHT_EYE"):
                cv2.fillPoly(m_, [cv2.convexHull(F[landmark_ids(name)].astype(np.float32)).astype(np.int32)], 1)
            pe = int(round(0.12 * np.hypot(*(ir[1][0] - ir[0][0]))))
            eyes_m |= cv2.dilate(m_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pe + 1,) * 2))
        lim0 = lim
        lim = lambda y, x, path: max(lim0(y, x, path), px(EYE_SPUR_MM * fs)) if eyes_m[y, x] else lim0(y, x, path)
    sk, n_spur = prune_spurs(sk, lim)
    raw = trace_skeleton(sk)
    print(f"  {n_spur} spurs cut, traced {len(raw)} raw lines")

    # texture (dense ink, e.g. beard): ink fraction in a window
    win = int(round(px(TEXTURE_WIN_MM))) | 1
    dens = cv2.blur(ink.astype(np.float32), (win, win))
    texture = dens > TEXTURE_DENSITY
    mass = (dens > MASS_DENSITY).astype(np.uint8)
    bw = int(round(px(SILHOUETTE_BAND_MM)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bw + 1, 2 * bw + 1))
    band = (cv2.dilate(mass, ker) - cv2.erode(mass, ker)).astype(bool)

    def frac_in(p, m):
        q = np.clip(np.round(p).astype(int), 0, [W - 1, H - 1])
        return m[q[:, 1], q[:, 0]].mean()

    def in_mask(p, m):
        q = np.clip(np.round(p).astype(int), 0, [W - 1, H - 1])
        return m[q[:, 1], q[:, 0]].mean() >= 0.5

    for p in raw:
        items.append({"p": p, "cat": region_of(p, ell_cls, (H, W))})

    # 4 cleanup
    n0 = len(items)
    for it in items:
        if it["cat"] != "fill" and len(it["p"]) > 2:
            it["p"] = smooth(it["p"], px(SMOOTH_MM), is_closed(it["p"]))
    items, joins = join_strokes(items, px(JOIN_MM), JOIN_ANGLE_DEG, px(2.0), px(HAIR_JOIN_MM))
    for it in items:                               # region again, after joining
        if it["cat"] != "fill":
            it["cat"] = region_of(it["p"], ell_cls, (H, W))
            it["texture"] = in_mask(it["p"], texture)
            it["sil"] = it["cat"] == "hair" and frac_in(it["p"], band) >= 0.6
            if zone is not None and frac_in(it["p"], zone) >= 0.5:
                it["key"], it["cat"] = True, "face"   # facial feature: kept
            q_ = np.clip(np.round(it["p"]).astype(int), 0, [W - 1, H - 1])
            it["w_ink"] = float(np.median(dist[q_[:, 1], q_[:, 0]]))      # drawn half-width along the stroke
    gl_faces = set()                               # faces whose lens rims were fitted
    if faces and KEEP_GLASSES:                     # glasses first: no later rule may remove part of a frame
        n_gl0 = 0
        for k_f, ir in enumerate(face_irises):
            items, n_ = mark_glasses(items, ir, float(np.hypot(*(ir[1][0] - ir[0][0]))))
            n_gl0 += n_
            if n_:
                gl_faces.add(k_f)
        if n_gl0:
            print(f"  glasses: lens rims found; {n_gl0} frame stroke(s) kept (rims, bridge, arms)")
    if faces and KEEP_EARS:                        # ears: thin lines beside the oval (not dense hair), kept whole
        ez = np.zeros((H, W), np.uint8)
        for F, ir in zip(faces, face_irises):
            ez |= ear_zone(F, float(np.hypot(*(ir[1][0] - ir[0][0]))), (H, W))
        n_ear = 0
        for it in items:
            if it["cat"] != "fill" and not it.get("key") and not it.get("texture") and frac_in(it["p"], ez) >= 0.6:
                it["key"], it["ear"], it["cat"] = True, True, "face"
                n_ear += 1
        if n_ear:
            print(f"  ears: {n_ear} stroke(s) kept")
    dropped = {}
    kept = []
    for it in items:
        if it.get("key"):
            if length(it["p"]) * mm_px >= FEATURE_MIN_MM * fs:
                kept.append(it)
            continue
        Ls = length(it["p"]) * mm_px
        lim = 0 if it["cat"] == "fill" else (TEXTURE_MIN_MM if it.get("texture") else
                                             HAIR_MIN_MM if it["cat"] == "hair" else
                                             MIN_STROKE_MM * (fs if it["cat"] == "face" else 1.0))
        if it["cat"] == "hair" and pupils and np.mean(it["p"][:, 1]) > eye_y:
            lim = max(lim, LOW_HAIR_MIN_MM)
        if it["cat"] == "hair" and not HAIR_PREDROP:
            lim = HAIR_SPECK_MM
        if SPOT_MM > 0 and it["cat"] != "fill" and np.hypot(*np.ptp(it["p"], axis=0)) * mm_px < SPOT_MM:
            Ls = -1
        if Ls < lim:
            key = "texture" if it.get("texture") else it["cat"]
            dropped[key] = dropped.get(key, 0) + 1
        else:
            kept.append(it)
    items = kept
    if pupils:                                     # face contour: drop wisps, bridge gaps
        eye_ys = [eye_y] if not multi else [(ir[0][0][1] + ir[1][0][1]) / 2 + 0.3 * abs(ir[0][0][0] - ir[1][0][0])
                                            for ir in face_irises]

        def face_of(q):                            # the face (ellipse index) a stroke belongs to
            if len(ells) == 1:
                return 0
            m_ = q.mean(0)
            return min(range(len(ells)), key=lambda k: math.hypot((m_[0] - ells[k][0]) / ells[k][2],
                                                                  (m_[1] - ells[k][1]) / ells[k][3]))

        def rad_of(q):
            cx, cy, a, b = ells[face_of(q)]
            return np.hypot((q[..., 0] - cx) / a, (q[..., 1] - cy) / b)
        on_edge = lambda it: it["cat"] == "face" and not it.get("key") and np.median(rad_of(it["p"])) > 0.75
        n_w = len(items)
        items = [it for it in items if not (on_edge(it) and np.mean(it["p"][:, 1]) > eye_ys[face_of(it["p"])]
                                            and length(it["p"]) * mm_px < EDGE_WISP_MM * fs)]
        n_w -= len(items)
        edge = [it for it in items if on_edge(it)]
        n_h = 0
        for it in edge:
            p = it["p"]
            for at_end in (False, True):
                q = p[::-1] if at_end else p
                if HOOK_MM <= 0 or length(q) < 3 * px(HOOK_MM):
                    continue
                s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
                k1 = int(np.searchsorted(s, px(HOOK_MM)))
                k2 = int(np.searchsorted(s, 2 * px(HOOK_MM)))
                u, w = q[k1] - q[0], q[k2] - q[k1]
                c = u @ w / max(np.linalg.norm(u) * np.linalg.norm(w), 1e-9)
                if c < math.cos(math.radians(HOOK_DEG)):
                    q = q[k1:]
                    n_h += 1
                p = q[::-1] if at_end else q
            it["p"] = p
        dropped["hooks trimmed"] = n_h
        other = [it for it in items if not on_edge(it)]
        edge, n_b = join_strokes(edge, px(EDGE_BRIDGE_MM), EDGE_BRIDGE_DEG, px(3.0), 0)
        items = other + edge
        dropped["edge wisps"] = n_w
        dropped["edge bridges"] = n_b
    # 4b' face outline from the landmark oval: one smooth stroke, traced pieces along it removed
    if FACE_CONTOUR and L is not None:
        w2 = int(round(px(3.0 * fs))) | 1              # beard test for the outline: line centres in a 3 mm window
        skl = skeletonize(ink.astype(bool)).astype(np.float32)   # add up to > 3.5 window widths (one line ~ 1)
        beard = cv2.blur(skl, (w2, w2)) * w2 > 3.5
        kh = int(round(OUTLINE_CLOSE_MM / mm_px)) | 1      # real hair: closed ink areas >= 30 mm2, grown 1 mm
        clh = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kh, kh)))
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(clh, 8)
        hair_top = np.isin(lab_, [i for i in range(1, n_) if st_[i, cv2.CC_STAT_AREA] * mm_px ** 2 >= 30]).astype(np.uint8)
        hair_top = cv2.dilate(hair_top, np.ones((2 * int(px(1.0)) + 1,) * 2, np.uint8)).astype(bool)
        sk_c = skeletonize(ink.astype(bool))
        cont = []
        for k_f, (F, ir) in enumerate(zip(faces, face_irises)):
            ey_f = eye_y if k_f == 0 else (ir[0][0][1] + ir[1][0][1]) / 2 + 0.3 * abs(ir[0][0][0] - ir[1][0][0])
            cont += face_contour(F, sk_c, mm_px, ey_f, np.hypot(*(ir[1][0] - ir[0][0])), beard, hair_top, fs)
        if cont:
            cm_ = np.zeros((H, W), np.uint8)
            for q in cont:
                cv2.polylines(cm_, [np.round(q).astype(np.int32)], False, 1, 1)
            dcont = cv2.distanceTransform(1 - cm_, cv2.DIST_L2, 3)
            clear = px(CONTOUR_CLEAR_MM * fs)
            new_items, n_cut = [], 0
            for it in items:
                if it["cat"] == "fill" or it.get("key"):
                    new_items.append(it)
                    continue
                q = np.clip(np.round(it["p"]).astype(int), 0, [W - 1, H - 1])
                near = dcont[q[:, 1], q[:, 0]] < clear
                if not near.any():
                    new_items.append(it)
                    continue
                n_cut += 1
                idx = np.flatnonzero(~near)
                if len(idx):
                    for r_ in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                        if len(r_) >= 2 and length(it["p"][r_]) * mm_px >= 1.5:
                            new_items.append(dict(it, p=it["p"][r_]))
            items = new_items + [{"p": q, "cat": "face", "key": True, "contour": True} for q in cont]
            print(f"  face outline: {len(cont)} stroke(s), {sum(length(q) for q in cont) * mm_px:.0f} mm "
                  f"(along the landmark oval); {n_cut} traced stroke(s) along it cut")
        dense = cv2.dilate(beard.astype(np.uint8), np.ones((2 * int(px(1.0)) + 1,) * 2, np.uint8)).astype(bool)
        if HAIR_BELOW and not multi:                     # long hair below the face: hair, not clothing
            n_hb = 0
            for it in items:
                if it["cat"] == "clothing" and len(it["p"]) >= 2:
                    q = np.clip(np.round(it["p"]).astype(int), 0, [W - 1, H - 1])
                    if dense[q[:, 1], q[:, 0]].mean() >= HAIR_BELOW_FRAC:
                        it["cat"] = "hair"
                        n_hb += 1
            from scipy.spatial import cKDTree

            def curly(p_):
                q_ = resample(p_, px(0.5))
                if len(q_) < 4:
                    return False
                hd = np.unwrap(np.arctan2(*np.diff(q_, axis=0).T[::-1]))
                turn = float(np.degrees(np.abs(np.diff(hd)).sum()))
                return turn / max(length(q_) * mm_px, 1e-6) >= HAIR_BELOW_TURN_DEG
            for _ in range(30):                          # spread: curly clothing lines touching hair
                hp = [it["p"] for it in items if it["cat"] == "hair"]
                if not hp:
                    break
                tree = cKDTree(np.vstack(hp))
                n_new = 0
                for it in items:
                    if it["cat"] == "clothing" and len(it["p"]) >= 2 and curly(it["p"]):
                        if tree.query(it["p"], k=1)[0].min() <= px(HAIR_BELOW_TOUCH_MM):
                            it["cat"] = "hair"
                            n_new += 1
                n_hb += n_new
                if not n_new:
                    break
            print(f"  hair below the face: {n_hb} line(s) in dense hair or curly and touching hair labeled hair "
                  f"(not clothing)")
        if NECK_NOT_HAIR and pupils is not None and not multi:   # jaw / neck lines beside the face: not hair
            mouth_y = float(L[landmark_ids("FACE_LANDMARKS_LIPS")][:, 1].mean())
            cm2 = np.zeros((H, W), np.uint8)                 # the face outline (drawn pieces + landmark oval)
            for q in cont:
                cv2.polylines(cm2, [np.round(q).astype(np.int32)], False, 1, 1)
            cv2.polylines(cm2, [np.round(L[oval_order()]).astype(np.int32)], True, 1, 1)
            dout = cv2.distanceTransform(1 - cm2, cv2.DIST_L2, 3)
            ipd_ = float(np.hypot(*(pupils[1] - pupils[0])))
            n_re = 0
            for it in items:
                if (it["cat"] == "hair" and len(it["p"]) >= 2 and float(it["p"][:, 1].mean()) > mouth_y
                        and float(it["p"][:, 1].min()) > (eye_y + mouth_y) / 2
                        and length(it["p"]) * mm_px >= NECK_LEN_MM):
                    e_ = np.clip(np.round(it["p"][[0, -1]]).astype(int), 0, [W - 1, H - 1])
                    if dout[e_[:, 1], e_[:, 0]].min() > 0.2 * ipd_:      # starts / ends at the jaw outline
                        continue
                    q = np.clip(np.round(it["p"]).astype(int), 0, [W - 1, H - 1])
                    if dense[q[:, 1], q[:, 0]].mean() < NECK_HAIR_FRAC:   # dense hair: line centres > 3.5 / 3 mm
                        it["cat"], it["neck"] = "face", True
                        n_re += 1
            print(f"  neck / jaw lines: {n_re} line(s) from the jaw, below the mouth, outside dense hair, drawn as "
                  f"face (not hair)")
        if cont and CONTOUR_JOIN_MM > 0:                 # outline continued end to end by a traced line: one stroke
            gap, cos_min, span = px(CONTOUR_JOIN_MM), math.cos(math.radians(CONTOUR_JOIN_DEG)), px(1.5)
            n_j = 0
            while True:
                best = None
                for i, a in enumerate(items):
                    if not a.get("contour"):
                        continue
                    for a_end in (True, False):
                        pa = a["p"][-1] if a_end else a["p"][0]
                        da = end_dir(a["p"], a_end, span)
                        for j, b in enumerate(items):
                            if j == i or b["cat"] == "fill" or b.get("glasses") or b.get("brow") or len(b["p"]) < 2:
                                continue
                            for b_start in (True, False):
                                pb = b["p"][0] if b_start else b["p"][-1]
                                d = float(np.hypot(*(pb - pa)))
                                if d > gap or (best is not None and d >= best[0]):
                                    continue
                                if float(da @ -end_dir(b["p"], not b_start, span)) >= cos_min:
                                    best = (d, i, a_end, j, b_start)
                if best is None:
                    break
                _, i, a_end, j, b_start = best
                a, b = items[i], items[j]
                pa = a["p"] if a_end else a["p"][::-1]
                pb = b["p"] if b_start else b["p"][::-1]
                items[i] = dict(a, p=np.vstack([pa, pb]), cat="face", key=True, contour=True)
                del items[j]
                n_j += 1
            print(f"  outline continued: {n_j} line(s) joined onto the face outline end to end "
                  f"(<= CONTOUR_JOIN_MM {CONTOUR_JOIN_MM:g} mm, bend <= {CONTOUR_JOIN_DEG:g} deg)")

    # 4b'' eyebrows: hair strokes replace what was traced there
    if BROW_HATCH and BROW_MODE != "trace" and L is not None:
        brows, bm = [], np.zeros((H, W), np.uint8)
        for F in faces:
            b_, m_ = brow_fill(F, ink, mm_px) if BROW_MODE == "fill" else brow_hatch(F, ink, gray, mm_px)
            brows += b_
            bm |= m_
        if brows:
            n_rm = 0
            kept_ = []
            for it in items:
                if (it["cat"] != "fill" and not it.get("contour") and not it.get("glasses")
                        and frac_in(it["p"], bm) >= 0.6):
                    n_rm += 1
                    continue
                kept_.append(it)
            items = kept_ + [{"p": q, "cat": "face", "key": True, "brow": True} for q in brows]
            print(f"  eyebrows: {len(brows)} hatch stroke(s), {sum(length(q) for q in brows) * mm_px:.0f} mm "
                  f"(replacing {n_rm} traced)")

    # 4b-3 face priorities: head outline + hairline and neck lines kept; light creases trimmable
    if L is not None:
        ipd_px = float(np.hypot(*(irises[1][0] - irises[0][0])))
        ipds = [float(np.hypot(*(ir[1][0] - ir[0][0]))) for ir in face_irises]
        n_ol = n_nk = n_cr = 0
        if KEEP_HEAD_OUTLINE:
            dho = head_outline(ink, L, mm_px)
            for F in faces[1:]:
                dho = np.minimum(dho, head_outline(ink, F, mm_px))
            near = px(OUTLINE_NEAR_MM)
            for it in items:
                if it["cat"] != "fill" and not it.get("key"):
                    q = np.clip(np.round(it["p"]).astype(int), 0, [W - 1, H - 1])
                    if (dho[q[:, 1], q[:, 0]] < near).mean() >= 0.5:
                        it["key"], it["outline"] = True, True
                        n_ol += 1
        if KEEP_NECK:
            for F, ipd_f in zip(faces, ipds):
                for i in neck_lines(items, F, ipd_f):
                    items[i]["key"], items[i]["neck"] = True, True
                    n_nk += 1
        n_gl = 0
        if KEEP_GLASSES:
            for k_f, (ir, ipd_f) in enumerate(zip(face_irises, ipds)):
                if k_f in gl_faces:                     # already found from the fitted rims
                    continue
                for i in glasses_strokes(items, ir, ipd_f):
                    items[i]["key"], items[i]["glasses"], items[i]["cat"] = True, True, "face"
                    n_gl += 1
            if n_gl:
                print(f"  glasses: {n_gl} frame stroke(s) kept")
        cpad = EYE_CORE_PAD * (2 if multi else 1)       # small faces: the lids lie a bit outside the landmarks
        core = core_zone(L, (H, W), ipd_px, cpad)
        for F, ipd_f in zip(faces[1:], ipds[1:]):
            core = core | core_zone(F, (H, W), ipd_f, cpad)
        core_w = [it["w_ink"] for it in items if it.get("key") and it.get("w_ink") and frac_in(it["p"], core) >= 0.5]
        w_core = float(np.median(core_w)) if core_w else None
        for it in items:
            if (it.get("key") and not it.get("contour") and not it.get("brow") and not it.get("outline")
                    and not it.get("neck") and not it.get("glasses") and w_core and frac_in(it["p"], core) < 0.5
                    and it.get("w_ink", w_core) < CREASE_LIGHT * w_core):
                it["key"], it["crease"] = False, True
                n_cr += 1
        n_sm = 0
        if SMILE_TRIM > 0:                              # nose-to-mouth lines: shortened at both ends
            for F, ipd_f in zip(faces, ipds):
                for wing, corner in ((129, 61), (358, 291)):
                    A, B = F[wing], F[corner]
                    B = B + 0.4 * (B - A)
                    AB = B - A
                    for it in items:
                        if it.get("smile") or it["cat"] != "face" or any(it.get(k_) for k_ in
                                ("glasses", "brow", "contour", "outline", "neck")):
                            continue
                        q = it["p"]
                        if length(q) < 0.3 * ipd_f or frac_in(q, core) >= 0.5:
                            continue
                        t = np.clip(((q - A) @ AB) / (AB @ AB), 0, 1)
                        d = np.hypot(*(q - (A + t[:, None] * AB)).T)
                        if (d < 0.2 * ipd_f).mean() >= 0.6:
                            s_ = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
                            cut = SMILE_TRIM * s_[-1]
                            keep = (s_ >= cut) & (s_ <= s_[-1] - cut)
                            if keep.sum() >= 2:
                                it["p"], it["smile"] = q[keep], True
                                n_sm += 1
            if n_sm:
                print(f"  smile lines: {n_sm} shortened by {SMILE_TRIM:.0%} at each end")
        n_wr = 0
        if EYE_WRINKLES_MAX is not None:                # crow's feet: keep the strongest few around each eye
            gone = set()
            tight = core_zone(L, (H, W), ipd_px)                # the eyes themselves (no extra pad)
            for F, ipd_f in zip(faces[1:], ipds[1:]):
                tight = tight | core_zone(F, (H, W), ipd_f)
            hn_ = max(1, int(round(REAL_CORNER_MM / 2 / 0.1)))

            def n_corners(q):
                q = resample(q, 0.1 / mm_px)
                return len(turn_places(turn_angles(q, hn_, False), REAL_CORNER_DEG, False)) if len(q) > 2 * hn_ + 1 else 0
            salvage = []                                  # lid pieces inside dropped strokes (kept)
            for F, ir, ipd_f, up_f in zip(faces, face_irises, ipds, face_up):
                eye_ls = [resample(np.vstack([F[eye_loop(F, nm)], F[eye_loop(F, nm)][:1]]), 1.0)
                          for nm in ("FACE_LANDMARKS_LEFT_EYE", "FACE_LANDMARKS_RIGHT_EYE")]
                per_eye = []
                for c, _ in ir:
                    eloop = min(eye_ls, key=lambda P_: np.hypot(*(P_.mean(0) - c)))
                    d_eye = lambda q, e_=eloop: np.min(np.hypot(*(q[:, None, :] - e_[None, :, :]).transpose(2, 0, 1)), axis=1)
                    hugs = lambda q: np.median(d_eye(q)) < 0.09 * ipd_f      # runs along the eye outline: a lid
                    lid_fold = lambda q, c_=c: ((q.mean(0) - c_) @ up_f) > 0.05 * ipd_f \
                        and np.hypot(*(q.mean(0) - c_)) < 0.45 * ipd_f      # the fold above the eye: part of the eye
                    near = [i for i, it in enumerate(items) if i not in gone and it["cat"] == "face"
                            and not lid_fold(it["p"])
                            and not it.get("smile") and not hugs(resample(it["p"], 2.0))
                            and (it.get("crease") or it.get("key"))
                            and not any(it.get(k_) for k_ in ("glasses", "brow", "contour", "outline", "neck"))
                            and frac_in(it["p"], tight) < 0.5 and np.hypot(*(it["p"].mean(0) - c)) < 0.8 * ipd_f]
                    per_eye.append((near, d_eye))
                # keep matching left / right pairs (mirror across the face axis), the cleanest / strongest first;
                # a crease is never kept on one side only. No pairs at all: the strongest single per eye.
                (nA, dA), (nB, dB) = per_eye
                m = (ir[0][0] + ir[1][0]) / 2
                e = (ir[1][0] - ir[0][0]) / ipd_f
                mir = lambda q: q - 2 * ((q - m) @ e)[:, None] * e
                strength = lambda i: (n_corners(items[i]["p"]) > 0, -items[i].get("w_ink", 0) * length(items[i]["p"]))
                pairs = []
                for i in nA:
                    qa = mir(resample(items[i]["p"], 1.0))
                    for j in nB:
                        qb = resample(items[j]["p"], 1.0)
                        dd = 0.5 * (np.min(np.hypot(*(qa[:, None] - qb[None]).transpose(2, 0, 1)), 1).mean()
                                    + np.min(np.hypot(*(qb[:, None] - qa[None]).transpose(2, 0, 1)), 1).mean())
                        if dd < 0.15 * ipd_f:
                            pairs.append((max(strength(i), strength(j)), i, j))
                keep = set()
                sa, sb = sorted(nA, key=strength), sorted(nB, key=strength)
                if sa and sb and np.hypot(*(mir(items[sa[0]]["p"].mean(0)[None])[0] - items[sb[0]]["p"].mean(0))) \
                        < 0.3 * ipd_f:                    # the two strongest already mirror each other
                    keep = {sa[0], sb[0]}
                    pairs = []
                for _, i, j in sorted(pairs):
                    if len(keep) >= 2 * EYE_WRINKLES_MAX:
                        break
                    if i not in keep and j not in keep:
                        keep |= {i, j}
                if not keep:
                    for near in (nA, nB):
                        keep |= set(sorted(near, key=strength)[:EYE_WRINKLES_MAX])
                for near, d_eye in per_eye:
                    for i in near:
                        if i in keep or i in gone:
                            continue
                        gone.add(i)
                        q = items[i]["p"]                     # its lid part (along the eye outline) stays
                        on = d_eye(q) < 0.09 * ipd_f
                        idx = np.flatnonzero(on)
                        for r_ in (np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []):
                            if len(r_) >= 2 and length(q[r_]) >= 0.25 * ipd_f:          # no stubs
                                salvage.append(dict(items[i], p=q[r_], key=True, crease=False, lid=True))
            n_wr = len(gone)
            items = [it for i, it in enumerate(items) if i not in gone] + salvage
            if n_wr:
                print(f"  eye wrinkles: {n_wr} line(s) dropped (kept up to {EYE_WRINKLES_MAX} matching left / right pair(s) "
                      f"per face); {len(salvage)} lid piece(s) kept from them")
        n_tg = 0
        if multi and TANGLE_MM:                         # zig-zag tangles traced from merged fine strands
            w3 = int(round(px(3.0 * fs))) | 1
            dense3 = cv2.blur(skeletonize(ink.astype(bool)).astype(np.float32), (w3, w3)) * w3 > 3.5
            hn = max(1, int(round(REAL_CORNER_MM / 2 / (0.1 / mm_px * mm_px) if False else REAL_CORNER_MM / 2 / 0.1)))
            keep_ = []
            for it in items:
                if (it["cat"] != "fill" and not it.get("key") and not it.get("contour") and frac_in(it["p"], dense3) >= 0.5):
                    q = resample(it["p"], 0.1 / mm_px)
                    nc = len(turn_places(turn_angles(q, hn, is_closed(q)), REAL_CORNER_DEG, is_closed(q))) if len(q) > 2 * hn + 1 else 0
                    if nc >= 2 and length(it["p"]) * mm_px / nc < TANGLE_MM:
                        n_tg += 1
                        continue
                keep_.append(it)
            items = keep_
            if n_tg:
                print(f"  tangles: {n_tg} zig-zag stroke(s) in dense ink dropped")
        # faint face lines and lashes: dropped
        w2 = int(round(px(3.0 * fs))) | 1
        dense = cv2.blur(skeletonize(ink.astype(bool)).astype(np.float32), (w2, w2)) * w2 > 3.5
        eyes_t = np.zeros((H, W), np.uint8)
        for F, ipd_f in zip(faces, ipds):
            m_ = np.zeros((H, W), np.uint8)
            for name in ("FACE_LANDMARKS_LEFT_EYE", "FACE_LANDMARKS_RIGHT_EYE"):
                cv2.fillPoly(m_, [cv2.convexHull(F[landmark_ids(name)].astype(np.float32)).astype(np.int32)], 1)
            pad_ = int(round(0.05 * ipd_f))
            eyes_t |= cv2.dilate(m_, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_ + 1,) * 2))
        kept_, n_faint, n_lash = [], 0, 0
        kh = int(round(OUTLINE_CLOSE_MM / mm_px)) | 1      # real hair: closed ink areas >= 30 mm2
        clh = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kh, kh)))
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(clh, 8)
        hair0 = np.isin(lab_, [i for i in range(1, n_) if st_[i, cv2.CC_STAT_AREA] * mm_px ** 2 >= 30])
        foreheads = []                                 # per face: (brow top y, widened oval, real hair there)
        for F, ipd_f in zip(faces, ipds):
            brow_top = F[landmark_ids("FACE_LANDMARKS_LEFT_EYEBROW", "FACE_LANDMARKS_RIGHT_EYEBROW")][:, 1].min()
            ovm = np.zeros((H, W), np.uint8)
            cv2.fillPoly(ovm, [F[oval_order()].astype(np.int32)], 1)
            po = int(round(0.12 * ipd_f))
            ovm = cv2.dilate(ovm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * po + 1,) * 2))
            hairm = hair0 & (~ovm.astype(bool) | (np.mgrid[0:H, 0:W][0] < brow_top))
            foreheads.append((brow_top, ovm, hairm))
        for it in items:
            protected = (multi and it.get("key")) or any(it.get(k_) for k_ in ("contour", "brow", "outline", "neck",
                                                                                "feature", "glasses"))
            wmm = 2 * it.get("w_ink", 99) * mm_px
            if ((TARGET_MIN is not None or not multi) and it["cat"] == "face" and not protected and wmm < FAINT_MM
                    and frac_in(it["p"], core) < 0.5                    # (group drawing with no time limit: kept)
                    and frac_in(it["p"], dense) < 0.5):
                n_faint += 1
                continue
            if (not FOREHEAD_LINES and it["cat"] != "fill" and not protected
                    and any(it["p"][:, 1].mean() < bt and frac_in(it["p"], om) >= 0.5 and frac_in(it["p"], hm) < 0.5
                            for bt, om, hm in foreheads)):
                n_faint += 1
                continue
            if (it["cat"] == "face" and not protected and frac_in(it["p"], eyes_t) >= 0.5
                    and length(it["p"]) * mm_px < LASH_MM * fs and wmm < 0.5):
                n_lash += 1
                continue
            kept_.append(it)
        items = kept_
        print(f"  kept: {n_ol} head-outline / hairline stroke(s), {n_nk} neck line(s); {n_cr} light crease(s) "
              f"made trimmable (thinner than {CREASE_LIGHT} x the eyes' line width); dropped {n_faint} faint face "
              f"/ forehead line(s) and {n_lash} lash bit(s)")

    if (multi or EXTRA_PREVIEWS) and L is not None:   # what survives the cleanup, by rule, on the drawing
        dbg = cv2.cvtColor((gray * 0.35 + 165).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for it in items:
            col = ((0, 140, 255) if it.get("contour") else (200, 0, 200) if it.get("brow") else
                   (0, 160, 0) if it.get("outline") or it.get("neck") else (0, 0, 230) if it.get("key") else
                   (160, 160, 0) if it.get("crease") else (230, 0, 0) if it["cat"] == "hair" else (60, 60, 60))
            cv2.polylines(dbg, [np.round(it["p"]).astype(np.int32)], False, col, 1, cv2.LINE_AA)
        cv2.imwrite(str(out / "debug_features.png"), dbg)

    if ERASE_CUT:                                    # hand fixes: lines cut inside the given ellipses
        cut_items, n_cut_e = [], 0
        for it in items:
            q = it["p"]
            out_ = np.ones(len(q), bool)
            for cx_, cy_, rx_, ry_ in ERASE_CUT:
                out_ &= ((q[:, 0] - cx_) / rx_) ** 2 + ((q[:, 1] - cy_) / ry_) ** 2 > 1
            if out_.all():
                cut_items.append(it)
                continue
            n_cut_e += 1
            idx = np.flatnonzero(out_)
            for r_ in (np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if len(idx) else []):
                if len(r_) >= 2:
                    cut_items.append(dict(it, p=q[r_]))
        items = cut_items
        print(f"  ERASE_CUT: {n_cut_e} line(s) cut in {len(ERASE_CUT)} region(s)")

    # 4c final line step: smoothing between real corners (SMOOTH_CORNERS) or the old Douglas-Peucker + resample.
    #    Each stroke stays one stroke; "pb" keeps the old step's result for the before / after comparison.
    from scipy.spatial import cKDTree
    n_lines = sum(it["cat"] != "fill" for it in items)
    n_corners, devs = 0, []
    for i, it in enumerate(items):
        it["src"] = i
        if it["cat"] != "fill" and it.get("brow"):
            it["pb"] = it["p"] = resample(it["p"], px(0.3))
        elif it["cat"] != "fill":
            it["pb"] = old_simplify(it["p"], px)
            if SMOOTH_CORNERS:
                ref = resample(it["p"], px(0.02))
                it["p"], nc = smooth_keep_corners(it["p"], mm_px, FEATURE_TOL_MM if it.get("key") else None)
                n_corners += nc
                devs.append(cKDTree(ref).query(it["p"])[0].max() * mm_px)    # farthest from the traced line
            else:
                it["p"] = it["pb"]
        else:
            it["p"] = resample(it["p"], px(0.3))
    n_after = sum(it["cat"] != "fill" and len(it["p"]) >= 2 for it in items)
    rep_smooth = (f"final line step: " + (f"smoothing between real corners (> {REAL_CORNER_DEG:g} deg within "
                  f"{REAL_CORNER_MM:g} mm; {n_corners} kept sharp), resampled at {SMOOTH_STEP_MM:g} mm"
                  if SMOOTH_CORNERS else f"old Douglas-Peucker {SIMPLIFY_MM:g} mm + {RESAMPLE_MM:g} mm resample")
                  + f"; line strokes before {n_lines}, after {n_after}"
                  + (f"; distance from the traced line: median stroke max {np.median(devs):.2f} mm, "
                     f"worst {max(devs):.2f} mm" if devs else ""))
    print("  " + rep_smooth)
    if n_after != n_lines:
        raise RuntimeError(f"smoothing changed the stroke count ({n_lines} -> {n_after})")
    rep_clean = (f"{n0} strokes -> {joins} joins -> short dropped {dict(sorted(dropped.items()))} -> {len(items)}")
    print("  " + rep_clean)

    # 4b hand-placed feature curves (one-off override for a specific drawing)
    if FEATURES:
        fo = FEATURE_OVERRIDES[FEATURES]
        def inside_frac(p):
            m = np.zeros(len(p), bool)
            for cx_, cy_, ax_, ay_ in fo["erase"]:
                m |= ((p[:, 0] - cx_) / ax_) ** 2 + ((p[:, 1] - cy_) / ay_) ** 2 <= 1
            return m.mean()
        n_before = len(items)
        items = [it for it in items if it["cat"] == "fill" or inside_frac(it["p"]) < 0.5]
        for c in fo["curves"]:
            items.append({"p": spline(c, px(RESAMPLE_MM)), "cat": "face", "feature": True})
        print(f"  features '{FEATURES}': removed {n_before - len(items) + len(fo['curves'])} traced strokes, "
              f"added {len(fo['curves'])} curves")

    # 5 warp (head enlargement), crop, place in paper mm
    if pupils is not None and HEAD_SCALE != 1.0 and not multi:
        ipd = math.hypot(*(pupils[0] - pupils[1]))
        hx = (pupils[0][0] + pupils[1][0]) / 2
        ey0 = (pupils[0][1] + pupils[1][1]) / 2
        col = ink[:, int(hx) - 4:int(hx) + 5].any(1)
        ys = np.nonzero(col[int(ey0 + 1.6 * ipd):])[0]
        chin = ey0 + 1.6 * ipd + (ys[0] if len(ys) else 0.4 * ipd)
        blend = NECK_BLEND * ipd
        print(f"  head x{HEAD_SCALE}: chin at y={chin:.0f} px, fading out over {blend:.0f} px")

        def warp(p):
            p = np.asarray(p, float)
            y = p[:, 1]
            s_x = np.where(y <= chin, HEAD_SCALE,
                           np.where(y >= chin + blend, 1.0, HEAD_SCALE + (1 - HEAD_SCALE) * (y - chin) / blend))
            y2 = np.where(y < chin, chin - HEAD_SCALE * (chin - y), y)
            return np.column_stack([hx + s_x * (p[:, 0] - hx), y2])
    else:
        warp = lambda p: np.asarray(p, float)
    y_cut = H * (1 - BOTTOM_CROP)
    pieces = []
    for it in items:
        q = it["p"]
        if BOTTOM_CROP > 0:
            keep = q[:, 1] <= y_cut
            run = []
            for pt, k_ in zip(q, keep):
                if k_:
                    run.append(pt)
                elif len(run) > 1:
                    pieces.append(dict(it, p=np.array(run))); run = []
                else:
                    run = []
            if len(run) > 1:
                pieces.append(dict(it, p=np.array(run)))
        else:
            pieces.append(it)
    items = pieces
    for it in items:
        it["w"] = warp(it["p"])
    hs = HEAD_SCALE if (pupils is not None and not multi) else 1
    geo_w = [(warp(np.asarray(pc, float)[None])[0], pr * hs, hc if hc is None else warp(np.asarray(hc, float)[None])[0],
              hr * hs, bd, pc) for pc, pr, hc, hr, bd in pupil_geo]
    if FIT == "content":
        allp = np.vstack([it["w"] for it in items] + [g[0][None] for g in geo_w])
        place, fsc = make_placement((H, W), pts=allp)
    else:
        corners = warp(np.array([[0, 0], [W, 0], [0, H], [W, H], [W / 2, 0]], float))
        place, fsc = make_placement((H, W), pts=np.vstack([corners, [[0, y_cut], [W, y_cut]]]))
    print(f"  final scale {fsc:.4f} mm/px ({fsc / mm_px:.2f}x the reference), head {fsc * hs / mm_px:.2f}x")
    mm_items = [dict(it, p=place(it["w"]), pb=place(warp(it["pb"])) if it.get("pb") is not None else None)
                for it in items]
    # pupils: exact circles in mm, one shared highlight; everything else clipped out of them
    circles, pupil_mm = [], []
    det = []
    bands = []
    for c, r, hc, hr, bd, pc0 in geo_w:
        cm, rm = place(c[None])[0], r * fsc
        hcm = place(hc[None])[0] if (HIGHLIGHT and hc is not None) else None
        det.append((cm, rm, hcm, hr * fsc))
        bands.append(PupilRegion(place(warp(np.asarray(bd, float)))) if bd is not None else None)
    hl = shared_highlight(det)
    for (cm, rm, hcm, hrm), bd_mm in zip(det, bands):
        hc2 = cm + hl[0] * rm if hl else None
        hr2 = hl[1] if hl else 0.0
        circles.append((cm, rm + PUPIL_CLEAR_MM, bd_mm))
        pupil_mm.append((cm, rm, hc2, hr2, bd_mm))
        parts = pupil_fill(cm, rm, hc2, hr2, band=bd_mm)
        for st_ in parts:
            mm_items.append({"p": st_, "cat": "fill", "pupil": True})
        print(f"  pupil at ({cm[0]:.1f}, {cm[1]:.1f}) r {rm:.2f} mm, {PUPIL_FILL}: {len(parts)} stroke(s), "
              f"{sum(length(q) for q in parts):.0f} mm" + (f", highlight r {hr2:.2f} mm" if hc2 is not None else ", no highlight")
              + (", the drawn shape (cut by the lids)" if bd_mm is not None else ", full circle"))
    before_geom = {}                               # src -> the old step's geometry, clipped like the new one
    for it in mm_items:
        if it.get("pb") is not None and it["src"] not in before_geom:
            before_geom[it["src"]] = clip_out_circles(it["pb"], [(c, r - 1e-6, b_) for c, r, b_ in circles]) if circles else [it["pb"]]
    head_up = np.array([math.cos(math.radians(rot_deg() + 90)), math.sin(math.radians(rot_deg() + 90))])
    if circles:
        clipped = []
        for it in mm_items:
            if it["cat"] == "fill" or it.get("feature"):
                clipped.append(it)
                continue
            q = it["p"].copy()
            straightened = False
            for ci, (c, r, _b) in enumerate(circles):
                if LID_STRAIGHTEN == "none" or (LID_STRAIGHTEN == "low_y" and c[1] > min(cc[1] for cc, *_ in circles)) \
                        or (LID_STRAIGHTEN == "high_y" and c[1] < max(cc[1] for cc, *_ in circles)):
                    continue
                v = q - c
                d_ = np.hypot(*v.T)
                dip = (d_ < r + LID_DIP_MM) & ((v @ head_up) < -0.3 * r)
                if dip.any() and not dip.all():
                    i0, i1 = int(np.argmax(dip)), len(dip) - 1 - int(np.argmax(dip[::-1]))
                    a_, b_ = max(i0 - 1, 0), min(i1 + 1, len(q) - 1)
                    n_ = b_ - a_ + 1
                    q[a_:b_ + 1] = np.linspace(q[a_], q[b_], n_)
                    straightened = True
                    print(f"  lower lid straightened under pupil at {np.round(c, 1)} ({length(it['p'][a_:b_ + 1]):.1f} mm)")
            for c, r, _b in circles:
                v = q - c
                d_ = np.hypot(*v.T)
                below = (v @ head_up) < -0.3 * r           # only under the pupil (lower lid)
                m_ = (d_ >= r) & (d_ < r + PUPIL_SNAP_MM) & below
                q[m_] = c + v[m_] / d_[m_, None] * r
            parts = [q] if straightened else clip_out_circles(q, [(c, r - 1e-6, b_) for c, r, b_ in circles])
            for part in parts:
                near = min(np.hypot(*(part.mean(0) - c)) / r for c, r, _b in circles)
                lim = EYE_MIN_MM * fs if (near < 3 and (len(parts) > 1 or it["cat"] == "face")) else 1.0
                if it.get("key"):
                    lim = FEATURE_MIN_MM * fs
                if length(part) >= lim:
                    clipped.append(dict(it, p=part))
        mm_items = clipped
    items = mm_items
    mm_px_report = mm_px

    # 6 time fitting with run_drawing's planner: score = region weight x sqrt(length); lowest removed until the
    #   planned time (fast order) fits TARGET_MIN; pupils / fills and feature curves are never removed
    weight = {"face": W_FACE, "hair": W_HAIR, "clothing": W_CLOTHING, "fill": 99}
    w_med = float(np.median([it["w_ink"] for it in items if it["cat"] == "hair" and it.get("w_ink")] or [1.0]))
    f_med = float(np.median([it["w_ink"] for it in items if it["cat"] == "face" and it.get("key") and it.get("w_ink")]
                            or [w_med]))
    wf = lambda it: (float(np.clip(it.get("w_ink", w_med) / max(w_med, 1e-9), 0.5, 2.5)) ** WIDTH_POW
                     if it["cat"] == "hair" else
                     float(np.clip(it.get("w_ink", f_med) / max(f_med, 1e-9), 0.2, 2.0)) ** CREASE_POW
                     if it["cat"] == "face" else 1.0)
    score = lambda it: (1e6 if it.get("feature") else 1) * weight[it["cat"]] * (W_SILHOUETTE if it.get("sil") else 1.0) \
        * min(length(it["p"]), SCORE_CAP_MM) ** 0.5 * wf(it)
    start_xy = home_xy()

    def ordered(its, opt):
        order = plan_order(its, start_xy, opt=opt)
        return [np.round(its[k]["p"][::-1] if r else its[k]["p"], 2) for k, r in order], order

    def plan_items(its):
        """plan_time of its in the quick order (no 2-opt), with their labels (run_drawing LABEL_OVERRIDES)."""
        st, order = ordered(its, False)
        return plan_time(st, labels=[its[k]["cat"] for k, r in order])

    over, cam = est_overrides()
    import run_drawing as R_
    print(f"  estimate: run_drawing planner, overrides {over or 'none'}" + (", camera pose" if cam else "")
          + (f", stroke speeds per label (run_drawing LABEL_OVERRIDES: {', '.join(R_.LABEL_OVERRIDES)})"
             if R_.LABEL_OVERRIDES else ""))
    n_key = sum(bool(it.get("key")) for it in items)
    twins = {}
    if SYMMETRIC_TRIM and pupils is not None and TARGET_MIN is not None:
        for pp in ([pupils] if not multi else [(ir[0][0], ir[1][0]) for ir in face_irises]):
            e1, e2 = place(warp(np.asarray(pp[0], float)[None]))[0], place(warp(np.asarray(pp[1], float)[None]))[0]
            ev = (e2 - e1) / np.linalg.norm(e2 - e1)
            tw = mirror_pairs(items, (e1 + e2) / 2, ev, MIRROR_MM)
            twins.update({id(items[i]): items[j] for i, j in tw.items() if id(items[i]) not in twins})
    removed = {}

    def drop_floating(its):
        if HAIR_GAP_MM <= 0:
            return its
        fl = floating_hair(its, HAIR_GAP_MM, HAIR_LOCK_MM)
        if fl:
            removed["floating hair"] = removed.get("floating hair", 0) + len(fl)
        return [it for k, it in enumerate(its) if k not in fl]

    if TARGET_MIN is not None:                        # no time limit: nothing removed for looks
        items = drop_floating(items)
    print(f"  features kept: {n_key} strokes; mirror pairs (trimmed together): {len(twins) // 2}; "
          f"floating hair dropped: {removed.get('floating hair', 0)}")
    est0 = plan_items(items)
    print(f"  before fitting: {len(items)} strokes, {est0['total'] / 60:.2f} min")
    est, target = est0, (TARGET_MIN * 60 if TARGET_MIN is not None else math.inf)
    if TARGET_MIN is None:
        print("  TARGET_MIN None: no time limit, nothing trimmed")
    n_conn_skip = 0
    while est["total"] > target:
        # removal units: mirror twins (face), thorns (hair), else single strokes; never features / fills
        uid = thorn_units(items, HAIR_JOIN_MM, THORN_DEG) if HAIR_THORNS else list(range(len(items)))
        pos = {id(it): k for k, it in enumerate(items)}
        units = {}
        for k, it in enumerate(items):
            if it["cat"] == "fill" or it.get("feature") or it.get("key"):
                continue
            key_ = uid[k]
            if id(it) in twins:
                key_ = ("tw",) + tuple(sorted((k, pos.get(id(twins[id(it)]), k))))
            units.setdefault(key_, set()).add(k)
        for key_, ks in list(units.items()):          # a twin's partner joins its unit
            for k in list(ks):
                if id(items[k]) in twins and id(twins[id(items[k])]) in pos:
                    ks.add(pos[id(twins[id(items[k])])])
        order_u = sorted(units.values(), key=lambda ks: max(score(items[k]) for k in ks))
        if not order_u:
            print(f"  NOTE: nothing left to remove; {est['total'] / 60:.2f} min > TARGET_MIN {TARGET_MIN}")
            break
        rate = est["pen_down"] / max(est["pen_len"], 1e-9)                    # s per mm of pen-down path
        per_lift = sum(est["lifts"]) / len(est["lifts"]) if est["lifts"] else 1.5
        need, gone, t = est["total"] - target, set(), 0.0
        adj = stroke_graph(items, HAIR_GAP_MM) if HAIR_CONNECTED_TRIM else None
        base = anchored(items, adj, set(), HAIR_LOCK_MM) if adj is not None else None
        for ks in order_u:
            if ks & gone:
                continue
            if adj is not None and any(items[k]["cat"] == "hair" for k in ks):
                now = anchored(items, adj, gone | ks, HAIR_LOCK_MM)
                lost = [k for k in base if k not in now and k not in gone and k not in ks]
                if lost:                                  # removing it would leave other hair floating
                    n_conn_skip += 1
                    continue
            for k in ks:
                gone.add(k)
                removed[items[k]["cat"]] = removed.get(items[k]["cat"], 0) + 1
                t += per_lift + length(items[k]["p"]) * rate
            if t >= 0.7 * need:                                           # in steps: lands close to the target
                break
        if not gone:
            print(f"  NOTE: nothing removable without leaving hair floating; {est['total'] / 60:.2f} min")
            break
        n_before = len(items)
        items = drop_floating([it for k, it in enumerate(items) if k not in gone])
        est = plan_items(items)
        print(f"    removed {n_before - len(items)}: {len(items)} strokes, {est['total'] / 60:.2f} min")
    if HAIR_CONNECTED_TRIM:
        print(f"  connected trimming: {n_conn_skip} removal(s) skipped (would leave hair floating)")

    # 7 order: ORDER_GROUPS in turn, 2-opt until converged + or-opt; final plan and estimate
    strokes_np, order = ordered(items, True)
    strokes = [s_.tolist() for s_ in strokes_np]
    labels = [items[k]["cat"] for k, r in order]
    if JOIN_HAIR_MM > 0:                              # consecutive hair strokes that (nearly) touch: one stroke
        js, jl, n_join = [], [], 0
        for s_, lab in zip(strokes, labels):
            if js and lab == "hair" and jl[-1] == "hair" and len(s_) > 1 and len(js[-1]) > 1 \
                    and math.dist(js[-1][-1], s_[0]) <= JOIN_HAIR_MM:
                js[-1] = js[-1] + (s_[1:] if math.dist(js[-1][-1], s_[0]) < 1e-6 else s_)
                n_join += 1
            else:
                js.append(list(s_))
                jl.append(lab)
        strokes, labels = js, jl
        print(f"  hair joins: {n_join} hair stroke(s) joined to the one before (start within JOIN_HAIR_MM "
              f"{JOIN_HAIR_MM:g} mm of its end)")
    est = plan_time(strokes, checks=True, labels=labels)   # once with run_drawing's full checks (reach, joint limits)
    trav, longest = travel_stats(strokes, start_xy)
    import run_drawing as R
    print(f"  order: groups {' -> '.join(g for g in ORDER_GROUPS if any(group_of(it) == g for it in items))}; "
          f"total travel {trav:.0f} mm, longest move {longest:.1f} mm (from home_hover {start_xy[0]:g}, {start_xy[1]:g})")
    print(f"  final: {len(strokes)} strokes, pen-down {est['pen_len']:.0f} mm, estimate {est['total'] / 60:.2f} min "
          f"({est['total']:.0f} s)")
    R.print_phases(est, label="phases (s)")
    xy = np.vstack([np.asarray(s_, float) for s_ in strokes])
    (xa, ya), (xb, yb) = xy.min(0), xy.max(0)
    print(f"  extents: X {xa:.1f} .. {xb:.1f} mm ({xb - xa:.1f}), Y {ya:.1f} .. {yb:.1f} mm ({yb - ya:.1f}); margins to "
          f"the {PAPER_LONG:g} x {PAPER_SHORT:g} sheet: left {xa:.1f}, right {PAPER_LONG - xb:.1f}, near (Y 0) "
          f"{ya:.1f}, far {PAPER_SHORT - yb:.1f} mm")
    (out / "strokes.json").write_text(json.dumps(strokes))
    (out / "strokes_labels.json").write_text(json.dumps(labels))

    # previews
    prev = render_paper(strokes)
    cv2.imwrite(str(out / "preview.png"), upright(prev))           # viewing orientation (head up)
    cv2.imwrite(str(out / "preview_order.png"), upright(render_paper(strokes, travel=True)))
    back = rotated_back(prev)
    orig = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if pupils:
        cx, cy, a, b = ell
        cv2.ellipse(orig, (int(cx), int(cy)), (int(a), int(b)), 0, 0, 360, (0, 160, 255), 3)
    h = back.shape[0]
    orig = cv2.resize(orig, (int(W * h / H), h))
    cv2.imwrite(str(out / "compare.png"), np.hstack([orig, np.full((h, 20, 3), 255, np.uint8), back]))

    # smoothing: before (old step) vs after, same strokes; turn counts; zoomed crops
    srcs, before = set(), []
    for k, r in order:
        it = items[k]
        if it.get("src") in before_geom:
            if it["src"] not in srcs:
                srcs.add(it["src"])
                before += before_geom[it["src"]]
        else:
            before.append(it["p"])
    lines_after = [s_ for s_, lab in zip(strokes, labels) if lab != "fill"]
    lines_before = [b_ for k, r in order for b_ in ([] if items[k]["cat"] == "fill" else
                    before_geom.get(items[k].get("src"), [items[k]["p"]]) if items[k].get("src") is not None
                    else [items[k]["p"]])]
    lines_before = list({id(b_): b_ for b_ in lines_before}.values())
    tb, cb, lb, _ = turn_report(lines_before)
    ta, ca, la, loose = turn_report(lines_after)
    rep_turn = (f"turns > {TURN_DEG:g} deg within {TURN_MM:g} mm (line strokes, pupils / fills excluded): before {tb} "
                f"({cb} real corners > {REAL_CORNER_DEG:g} deg / {REAL_CORNER_MM:g} mm, {lb} elsewhere); after {ta} "
                f"({ca} real corners, {la} elsewhere)")
    print("  " + rep_turn)
    if EXTRA_PREVIEWS:
        cv2.imwrite(str(out / "smoothing_compare.png"),
                    label_img(hcat([rotated_back(render_paper(before)), rotated_back(prev)], 20),
                              "before (old step) | after (smoothed)"))
        marks = render_paper(strokes)
        to_px = lambda q: (int(round(q[0] * 10)), int(round((PAPER_SHORT - q[1]) * 10)))
        for q in loose:
            cv2.circle(marks, to_px(q), 6, (0, 0, 230), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / "smoothing_turns.png"), label_img(rotated_back(marks),
                    f"red: the {la} turns > {TURN_DEG:g} deg / {TURN_MM:g} mm left that are not real corners"))
        crops = crop_boxes(items, labels, strokes, pupils, place, warp, pupil_mm)
        if crops:
            rows = []
            for name, box in crops:
                bi = upright(render_box(before, box, CROP_PPM))
                ai = upright(render_box(strokes, box, CROP_PPM))
                rows.append(label_img(hcat([bi, ai]), f"{name}: before | after"))
            wmax = max(r_.shape[1] for r_ in rows)
            rows = [np.hstack([r_, np.full((r_.shape[0], wmax - r_.shape[1], 3), 255, np.uint8)]) for r_ in rows]
            cv2.imwrite(str(out / "smoothing_crops.png"), np.vstack(rows))

    # pupils: zoomed true-scale preview of both pupils (PUPIL_FILL; EXTRA_PREVIEWS: every option)
    if pupil_mm:
        imgs = []
        for mode in (PUPIL_MODES if EXTRA_PREVIEWS else (PUPIL_FILL,)):
            row = []
            for cm, rm, hc2, hr2, bd_ in pupil_mm:
                st_ = pupil_fill(cm, rm, hc2, hr2, mode, bd_)
                row.append(pupil_img(st_, cm, rm, hc2, hr2))
            img = label_img(hcat(row),
                            f"{mode}: {sum(len(pupil_fill(cm, rm, hc2, hr2, mode, bd_)) for cm, rm, hc2, hr2, bd_ in pupil_mm)} "
                            f"stroke(s) for {len(pupil_mm)} pupils (pen {PEN_MM} mm, pitch {PUPIL_PITCH_MM} mm)")
            cv2.imwrite(str(out / f"pupils_{mode}.png"), img)
            imgs.append(img)
        if len(imgs) > 1:
            wmax = max(x.shape[1] for x in imgs)
            cv2.imwrite(str(out / "pupils_all.png"), np.vstack([np.hstack([x, np.full((x.shape[0], wmax - x.shape[1], 3),
                                                                                     255, np.uint8)]) for x in imgs]))

    # speed report: the same final strokes under other settings
    rep_speed = []
    for name, extra in SPEED_REPORT:
        e = plan_time(strokes, extra)
        ph = e["phases"]
        rep_speed.append(f"{name}: {e['total'] / 60:.2f} min ({e['total']:.0f} s; pen-down {ph['pen_down']:.0f} s, "
                         f"lead-in/out {ph['lead_in'] + ph['lead_out']:.0f} s)")
    if rep_speed:
        print("  speed report (same strokes):\n    " + "\n    ".join(rep_speed))

    by = {}
    for it in items:
        c = by.setdefault(it["cat"], [0, 0.0])
        c[0] += 1
        c[1] += length(it["p"])
    ph = est["phases"]
    lines = [f"drawing: {path}",
             f"reference scale {mm_px_report:.4f} mm/px, final {fsc:.4f} mm/px, head scale {HEAD_SCALE}, "
             f"box {DRAW_BOX}, paper {PAPER_LONG} x {PAPER_SHORT}",
             f"cleanup: {rep_clean}",
             rep_smooth,
             rep_turn,
             f"estimate: run_drawing planner, overrides {over or 'none'}" + (", camera pose" if cam else ""),
             f"before fitting: {est0['n_strokes']} strokes, {est0['total'] / 60:.2f} min",
             f"removed to fit {TARGET_MIN} min: {dict(sorted(removed.items()))}",
             f"final: {len(strokes)} strokes, pen {est['pen_len']:.0f} mm, travel {trav:.0f} mm (longest move "
             f"{longest:.1f} mm), estimate {est['total'] / 60:.2f} min",
             "phases (s): " + ", ".join(f"{k} {v:.1f}" for k, v in ph.items() if v),
             "by region: " + ", ".join(f"{k} {v[0]} strokes / {v[1]:.0f} mm" for k, v in sorted(by.items())),
             f"pupils: {PUPIL_FILL}, pen {PEN_MM} mm, pitch {PUPIL_PITCH_MM} mm" if pupil_mm else "pupils: not geometric"]
    lines += rep_speed
    (out / "stats.txt").write_text("\n".join(lines) + "\n")
    mark_latest(out_root, dname, run)
    return out


def main():
    args = sys.argv[1:] or DRAWINGS
    if isinstance(args, (str, Path)):                  # one file or folder given as a plain string
        args = [args]
    exts = (".png", ".jpg", ".jpeg", ".webp")
    files = []
    for a in args:
        p = Path(a) if Path(a).is_absolute() else ROOT / a
        if not p.exists():
            raise SystemExit(f"DRAWINGS: {p} not found")
        files += sorted(f for f in p.iterdir() if f.suffix.lower() in exts) if p.is_dir() else [p]
    out_root = ROOT / OUT_DIR
    for f in files:
        process(f, out_root)
    if PUPIL_TEST:
        make_pupil_test(out_root)


if __name__ == "__main__":
    main()

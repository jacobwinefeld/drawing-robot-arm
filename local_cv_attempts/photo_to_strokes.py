"""Photo -> robot strokes: clean line art of a head and shoulders, with an optional caricature warp. No hatching.

Run with the play button (settings below), or:  python3 local_cv_attempts/photo_to_strokes.py [--stop-after N]
Every stage saves a numbered PNG in OUT_DIR/<photo name>/; the final outputs there are
strokes.json (list of strokes, each a list of [x, y] in absolute paper mm, the face_strokes.json format),
strokes_labels.json (feature / outline / hair / image line per stroke), preview.png, preview_order.png,
comparison.png and stats.txt.

Frames: everything is computed in pixels of the (warped) crop, image y down. Only the placement stage converts:
pixels -> y-up -> rotate ROTATE_DEG -> uniform scale into DRAW_BOX minus MARGIN_MM -> paper mm (origin at the
near-left corner of the landscape page, X along the long edge, Y away from the robot).

Stages
  1 landmarks + crop    MediaPipe Face Landmarker (478 points incl. irises), crop to head and shoulders with the
                        drawing box's aspect ratio (after rotation)
  2 caricature          CARICATURE_MODE: "head" bigger head on the body, "selective" exaggerate the most
                        distinctive traits vs MediaPipe's canonical face; thin-plate-spline warp of the photo
  3 segmentation        MediaPipe multiclass selfie segmenter: person + hair masks (GrabCut fallback)
  4 features            centripetal Catmull-Rom splines through the landmark sets: eyes, irises, pupils, brows,
                        nose, lips (upper / lower contour, opening or meeting line), jaw; FEATURE_SOURCE lines /
                        hybrid: a region per feature, brows from the image's dark blob
  5 image lines         lineart model (+ a face-resolution re-run) or Canny -> feature-region lines (lines /
                        hybrid, with landmark fallbacks), other lines masked, banded, torso-filtered -> polylines;
                        + person outline and hair outline
  6 cleanup             smooth, join, drop duplicates, drop short, resample 1 mm
  7 time fitting        drop image lines until the estimate is <= TARGET_MIN
  8 order + place       nearest neighbour + 2-opt (strokes reversible), features last; rotate, scale, place
Deterministic: the same photo and settings give the same output.
"""
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# ---------------- settings ----------------
PHOTO = "portrait/my_photos"     # an image file, or a folder (every image in it); relative to the project root
OUT_DIR = "portrait/out"           # results go to OUT_DIR/<photo name>/ ...
OUTPUT_MODE = "new"                # ... "new": in a new OUT_DIR/<photo name>/<YYYYmmdd_HHMMSS>[_RUN_TAG]/ folder
                                   #     (earlier runs are never touched); "overwrite": straight into <photo name>/
RUN_TAG = ""                       # optional label appended to the run folder name
LINE_SOURCE = "lineart"            # "lineart" (controlnet_aux LineartDetector) or "canny"

# facial features
FEATURE_SOURCE = "landmark"        # "landmark": features from the face landmarks only; "hybrid": the same, plus
                                   # image lines in the eye band (glasses etc.) kept from EYE_BAND_MIN_MM up
FACE_LINEART_RES = 768             # px, short side of a second lineart run on just the face (0 = off)
IMAGE_JOIN_MM = 2.0                # traced line fragments are joined (ends this close, turn < 45 deg) before
                                   # any length filter
EYE_BAND_MIN_MM = 6                # hybrid: image lines in the eye band (brow tops .. nose tip) kept from this
EYE_BAND_JOIN_MM = 3.5             # hybrid: second joining pass in the eye band (so frames close up) ...
EYE_BAND_JOIN_DEG = 60             # ... up to this turn
TORSO_MIN_MM = 10                  # image lines mostly on the torso must be at least this long (0 = off)
TORSO_MAX_FRAC = 0.35              # time fitting: torso image lines are cut (least important first) to at most
                                   # this fraction of the total pen-down length
CROP_FH = 2.4                      # crop height in face heights (0.65 of them hair above the face oval)

# caricature
CARICATURE_MODE = "off"            # "off" or "head" (bigger head on the body)
HEAD_SCALE = 1.35                  # head: scale of everything above the neck, about the chin

DRAW_BOX = (25, 25, 255, 185)      # x0, y0, x1, y1 on the paper, mm
ROTATE_DEG = -90                   # -90: top of the head toward +X (like face_strokes.json)
MARGIN_MM = 5

# time model, measured on the robot
PER_LIFT_S = 2.0                   # s per stroke (travel overhead, descend, lift)
DRAW_SPEED = 22                    # mm/s, effective pen-down speed (curve slowdowns included)
TRAVEL_SPEED = 150                 # mm/s, between strokes
TARGET_MIN = 8                     # minutes; image lines are removed until the estimate fits

# cleanup
MIN_STROKE_MM = 5
JOIN_MM = 1.0
JOIN_ANGLE_DEG = 45
DUP_MM = 1.0
MIN_EDGE_MM = 10                   # image lines shorter than this are dropped ...
FACE_EDGE_MIN_MM = 15              # ... inside the face oval: only strong folds survive
SMOOTH_MM = 1.5
FEATURE_BAND_MM = 3                # image lines this close to a drawn feature are removed

PEN_MM = 0.8                       # preview line width (Sharpie)
# ------------------------------------------
SETTINGS = ["PHOTO", "OUT_DIR", "OUTPUT_MODE", "RUN_TAG", "LINE_SOURCE", "FEATURE_SOURCE", "FACE_LINEART_RES",
            "IMAGE_JOIN_MM", "EYE_BAND_MIN_MM", "EYE_BAND_JOIN_MM", "EYE_BAND_JOIN_DEG", "TORSO_MIN_MM",
            "TORSO_MAX_FRAC", "CROP_FH", "CARICATURE_MODE", "HEAD_SCALE", "DRAW_BOX",
            "ROTATE_DEG", "MARGIN_MM", "PER_LIFT_S", "DRAW_SPEED", "TRAVEL_SPEED", "TARGET_MIN", "MIN_STROKE_MM",
            "JOIN_MM", "JOIN_ANGLE_DEG", "DUP_MM", "MIN_EDGE_MM", "FACE_EDGE_MIN_MM", "SMOOTH_MM", "FEATURE_BAND_MM",
            "PEN_MM"]

MODELS = ROOT / "models"
MODEL_URLS = {
    "face_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "selfie_multiclass_256x256.tflite":
        "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/"
        "selfie_multiclass_256x256.tflite",
}
CROP_H = 1024                      # px, height of the working crop
MAX_LOAD = 2400                    # px, longest side of the photo after loading (landmarks are found on this)
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
CATS = ("feature", "outline", "hair", "image line")
PRIORITY = {"feature": 0, "outline": 1, "hair": 1, "image line": 2}
COLORS = {"feature": (200, 30, 30), "outline": (30, 30, 30), "hair": (140, 70, 0), "image line": (40, 90, 200)}


# ======================================================================================================
# small helpers
# ======================================================================================================
def model_path(name):
    """Model file in models/, downloaded once."""
    p = MODELS / name
    if not p.exists():
        MODELS.mkdir(exist_ok=True)
        print(f"  downloading {name} -> models/")
        import ssl
        try:
            import certifi                       # python.org macOS builds ship without root certificates
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        req = urllib.request.Request(MODEL_URLS[name], headers={"User-Agent": "photo-to-strokes/1.0"})
        with urllib.request.urlopen(req, timeout=120, context=ctx) as r:
            data = r.read()
        p.write_bytes(data)
    return p


def load_photo(path):
    """RGB uint8, EXIF orientation applied, longest side <= MAX_LOAD."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    s = MAX_LOAD / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return np.asarray(im).copy()


def save(img, path):
    import cv2
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img)


def side_by_side(images, h=700, gap=12):
    import cv2
    rs = []
    for im in images:
        if im.ndim == 2:
            im = np.dstack([im] * 3)
        rs.append(cv2.resize(im, (round(im.shape[1] * h / im.shape[0]), h), interpolation=cv2.INTER_AREA))
    out = np.full((h, sum(r.shape[1] for r in rs) + gap * (len(rs) - 1), 3), 255, np.uint8)
    x = 0
    for r in rs:
        out[:, x:x + r.shape[1]] = r
        x += r.shape[1] + gap
    return out


def length(p):
    p = np.asarray(p, float)
    return float(np.sum(np.hypot(*np.diff(p, axis=0).T))) if len(p) > 1 else 0.0


def is_closed(p):
    return len(p) > 2 and np.array_equal(p[0], p[-1])


def resample(p, step):
    """Polyline -> points every `step` along it (ends kept; a closed polyline stays closed exactly)."""
    p = np.asarray(p, float)
    if len(p) < 2:
        return p.copy()
    d = np.hypot(*np.diff(p, axis=0).T)
    s = np.concatenate([[0], np.cumsum(d)])
    L = s[-1]
    if L <= 0:
        return p[:1].copy()
    n = max(1, int(round(L / step)))
    t = np.linspace(0, L, n + 1)
    out = np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])
    if is_closed(p):
        out[-1] = out[0]
    return out


def catmull_rom(pts, closed=False, step=1.0):
    """Centripetal Catmull-Rom spline through pts (alpha 0.5), sampled about every `step` px.
    closed: a loop through all points, first point repeated at the end."""
    P = [np.asarray(q, float) for q in pts]
    if closed:
        P = [P[-1]] + P + [P[0], P[1]]
    else:
        P = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-6) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-6) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-6) ** 0.5
        n = max(2, int(math.ceil(np.linalg.norm(p2 - p1) / step)))
        for t in np.linspace(t1, t2, n, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    out.append(P[-2] if not closed else P[1])
    out = np.array(out)
    if closed:
        out[-1] = out[0]
    return out


def order_connections(conns):
    """MediaPipe connection list -> list of index paths: (indices, closed). Every component is walked once;
    a component whose vertices all have two edges is a closed loop."""
    from collections import defaultdict
    adj = defaultdict(list)
    for c in conns:
        a, b = (c.start, c.end) if hasattr(c, "start") else c
        adj[a].append(b)
        adj[b].append(a)
    seen, paths = set(), []
    for v0 in sorted(adj):
        if v0 in seen:
            continue
        comp, st = [], [v0]
        while st:
            x = st.pop()
            if x not in seen:
                seen.add(x)
                comp.append(x)
                st += adj[x]
        ends = sorted(v for v in comp if len(adj[v]) == 1)
        closed = not ends
        start = ends[0] if ends else min(comp)
        path, prev = [start], None
        while True:
            nxt = [w for w in sorted(adj[path[-1]]) if w != prev and w not in path]
            if not nxt:
                break
            prev = path[-1]
            path.append(nxt[0])
        paths.append((path, closed))
    return paths


def mm_tag(v):
    return f"{v:g}".replace(".", "p")


class Timer:
    def __init__(self):
        self.t = time.perf_counter()

    def lap(self, name):
        now = time.perf_counter()
        print(f"  [{now - self.t:6.2f} s] {name}")
        self.t = now


# ======================================================================================================
# geometry of the drawing box
# ======================================================================================================
def box_inner():
    x0, y0, x1, y1 = DRAW_BOX
    return x0 + MARGIN_MM, y0 + MARGIN_MM, x1 - MARGIN_MM, y1 - MARGIN_MM


def crop_aspect():
    """Crop width / height (image) whose rotation by ROTATE_DEG has the inner box's aspect ratio."""
    x0, y0, x1, y1 = box_inner()
    B = (x1 - x0) / (y1 - y0)
    c, s = abs(math.cos(math.radians(ROTATE_DEG))), abs(math.sin(math.radians(ROTATE_DEG)))
    den = c - B * s
    a = (B * c - s) / den if abs(den) > 1e-9 else None
    if a is None or a <= 0:                       # no exact match for this angle: the closer of the two
        a = B if c >= s else 1 / B
    return a


def crop_mm_per_px(w, h):
    """mm per crop pixel when the whole crop (w x h px) is fitted into the inner box after rotation (an estimate
    used for the mm thresholds; the final placement fits the strokes themselves)."""
    x0, y0, x1, y1 = box_inner()
    c, s = abs(math.cos(math.radians(ROTATE_DEG))), abs(math.sin(math.radians(ROTATE_DEG)))
    bw, bh = w * c + h * s, w * s + h * c
    return min((x1 - x0) / bw, (y1 - y0) / bh)


# ======================================================================================================
# stage 1: landmarks + crop
# ======================================================================================================
def detect_landmarks(rgb):
    """-> (478, 2) pixel landmarks, or None if no face."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path("face_landmarker.task"))),
                                        running_mode=vision.RunningMode.IMAGE, num_faces=1)
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    if not res.face_landmarks:
        return None
    h, w = rgb.shape[:2]
    return np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], float)


def oval_idx():
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
    return order_connections(C.FACE_LANDMARKS_FACE_OVAL)[0][0]


def crop_head(rgb, L):
    """Head-and-shoulders crop with the box aspect ratio. -> (crop rgb CROP_H tall, landmarks in crop px,
    (x0, y0, scale) mapping crop px = (photo px - (x0, y0)) * scale)."""
    import cv2
    H, W = rgb.shape[:2]
    ov = L[oval_idx()]
    top, chin = ov[:, 1].min(), L[152, 1]
    fh = chin - top
    cx = float(ov[:, 0].mean())
    ch = CROP_FH * fh                                # 0.65 fh of hair above the oval, the rest below
    cw = crop_aspect() * ch
    k = min(1.0, W / cw, H / ch)                     # larger than the photo: shrink, keep the aspect
    cw, ch = cw * k, ch * k
    y0 = top - 0.65 * fh * k - (1 - k) * 0.5 * fh
    x0 = cx - cw / 2
    x0 = min(max(x0, 0.0), W - cw)
    y0 = min(max(y0, 0.0), H - ch)
    scale = CROP_H / ch
    out_w = int(round(cw * scale))
    M = np.array([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]])
    crop = cv2.warpAffine(rgb, M, (out_w, CROP_H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
    return crop, (L - [x0, y0]) * scale, (x0, y0, scale)


def draw_landmarks(img, L, r=2):
    import cv2
    out = img.copy()
    for k, (x, y) in enumerate(L):
        cv2.circle(out, (int(round(x)), int(round(y))), r, (255, 40, 40) if k >= 468 else (40, 220, 40), -1,
                   cv2.LINE_AA)
    return out


# ======================================================================================================
# stage 2: caricature
# ======================================================================================================
def tps_warp(img, src, dst, step=8):
    """Warp img so that points src move to dst: a thin-plate spline (scipy RBFInterpolator) maps every output
    pixel back to the input, evaluated on a grid every `step` px and interpolated in between."""
    import cv2
    from scipy.interpolate import RBFInterpolator
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    f = RBFInterpolator(dst, src - dst, kernel="thin_plate_spline", smoothing=1e-3)
    h, w = img.shape[:2]
    gx, gy = np.arange(0, w + step, step, dtype=float), np.arange(0, h + step, step, dtype=float)
    G = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    D = f(G).reshape(len(gy), len(gx), 2).astype(np.float32)
    D = cv2.resize(D, (len(gx) * step, len(gy) * step), interpolation=cv2.INTER_LINEAR)[:h, :w]
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xs + D[..., 0], ys + D[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def border_points(w, h, n=14):
    return np.array([[x, y] for x in np.linspace(0, w - 1, n) for y in (0, h - 1)]
                    + [[x, y] for y in np.linspace(0, h - 1, n)[1:-1] for x in (0, w - 1)], float)


def face_size(L):
    """(face width, face height) in px: cheek to cheek (234-454), forehead to chin (10-152)."""
    return float(np.linalg.norm(L[234] - L[454])), float(np.linalg.norm(L[10] - L[152]))


def head_scale(img, L):
    """Scale the head (everything above 0.15 face heights below the chin) by HEAD_SCALE about the chin point,
    blending to no change over the next 0.3 face heights; fixed anchors along the border and on the lower
    shoulders. The photo is first padded (edge pixels repeated) where the bigger head would leave it, so the
    hair isn't squashed against a fixed border. -> (warped image, warped landmarks)."""
    import cv2
    _, fh = face_size(L)
    C = L[152]
    head_top, head_half = C[1] - 1.9 * fh, 0.8 * fh               # generous head extent (hair included)
    need_top = C[1] - HEAD_SCALE * (C[1] - head_top) - 0.05 * fh
    need_l, need_r = C[0] - HEAD_SCALE * head_half, C[0] + HEAD_SCALE * head_half
    pt = int(max(0, math.ceil(-need_top)))
    pl = int(max(0, math.ceil(-need_l)))
    pr = int(max(0, math.ceil(need_r - (img.shape[1] - 1))))
    if pt or pl or pr:
        img = cv2.copyMakeBorder(img, pt, 0, pl, pr, cv2.BORDER_REPLICATE)
        L = L + [pl, pt]
        C = L[152]
    h, w = img.shape[:2]
    y0, y1 = C[1] + 0.15 * fh, C[1] + 0.45 * fh

    def field(p):
        p = np.atleast_2d(np.asarray(p, float))
        u = np.clip((p[:, 1] - y0) / (y1 - y0), 0, 1)
        u = u * u * (3 - 2 * u)                                       # smooth blend
        s = HEAD_SCALE + (1 - HEAD_SCALE) * u
        return C + s[:, None] * (p - C)
    grid = np.array([[x, y] for x in np.linspace(0, w - 1, 15) for y in np.linspace(0, h - 1, 19)])
    inside = (grid[:, 0] > 2) & (grid[:, 0] < w - 3) & (grid[:, 1] > 2) & (grid[:, 1] < h - 3)
    grid = grid[inside]
    bp = border_points(w, h, 16)
    src = np.vstack([grid, bp])
    dst = np.vstack([field(grid), bp])                                # border fixed; below y1 the field is identity
    keep = np.all((dst >= -0.5 * w) & (dst <= [1.5 * w, 1.5 * h]), axis=1)
    return tps_warp(img, src[keep], dst[keep]), field(L)


def _set_idx(name):
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
    return sorted({i for c in getattr(C, name) for i in (c.start, c.end)})


# ======================================================================================================
# stage 3: segmentation
# ======================================================================================================
def clean_mask(m, min_frac=0.002, keep_largest=True):
    import cv2
    m = (m > 0).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return m
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [1 + int(np.argmax(areas))] if keep_largest else [1 + i for i, a in enumerate(areas) if a >= min_frac * m.size]
    m = np.isin(lab, keep).astype(np.uint8)
    # fill holes
    inv = (1 - m).astype(np.uint8)
    n, lab, _, _ = cv2.connectedComponentsWithStats(inv, 4)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    holes = ~np.isin(lab, list(border)) & (inv > 0)
    m[holes] = 1
    return m


def segment(img, L):
    """-> (person mask, hair mask, method)."""
    import cv2
    person = hair = None
    method = "mediapipe multiclass"
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        opts = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(model_path("selfie_multiclass_256x256.tflite"))),
            running_mode=vision.RunningMode.IMAGE, output_category_mask=False, output_confidence_masks=True)
        with vision.ImageSegmenter.create_from_options(opts) as seg:
            res = seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
        conf = [np.squeeze(m.numpy_view()).astype(np.float32) for m in res.confidence_masks]   # bg, hair, body, face, clothes, other
        person = clean_mask(1 - conf[0] > 0.5)
        hair = clean_mask((conf[1] > 0.5) & (person > 0), keep_largest=False)
        if person.sum() < 0.05 * person.size:
            raise RuntimeError("person mask too small")
    except Exception as e:
        print(f"  segmentation fallback (GrabCut): {e}")
        method = "grabcut"
        cv2.setRNGSeed(0)
        ov = L[oval_idx()]
        x0, y0 = ov.min(0)
        x1, y1 = ov.max(0)
        fw, fh = x1 - x0, y1 - y0
        h, w = img.shape[:2]
        rect = (int(max(0, x0 - 0.9 * fw)), int(max(0, y0 - 0.6 * fh)),
                int(min(w - 1, x1 + 0.9 * fw) - max(0, x0 - 0.9 * fw)), int(h - max(0, y0 - 0.6 * fh) - 1))
        gm = np.zeros((h, w), np.uint8)
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), gm, rect, bg, fg, 5, cv2.GC_INIT_WITH_RECT)
        gm[cv2.fillPoly(np.zeros((h, w), np.uint8), [ov.astype(np.int32)], 1) > 0] = cv2.GC_FGD
        cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), gm, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
        person = clean_mask(np.isin(gm, (cv2.GC_FGD, cv2.GC_PR_FGD)))
        face = cv2.fillPoly(np.zeros((h, w), np.uint8), [ov.astype(np.int32)], 1)
        brow_y = L[[105, 334], 1].mean()
        hair = clean_mask((person > 0) & (face == 0) & (np.arange(h)[:, None] < brow_y), keep_largest=False)
    return person, hair, method


# ======================================================================================================
# stage 4: features from landmarks
# ======================================================================================================
EYE_CORNERS = {"left": (362, 263), "right": (133, 33)}            # (inner, outer) on each eye contour
NOSE_WINGS = {"right": [115, 48, 64, 98, 240], "left": [344, 278, 294, 327, 460]}   # alar "c": above the wing,
NOSE_TIP_ARC = [125, 19, 354]                                    # outer edge, base, curling in; arc under the tip
BRIDGE_PATH = [168, 6, 197, 195, 5, 4]                           # nose centre line, nasion -> tip
BROW_SAMPLES = 8


def split_loop(idx, a, b):
    """Closed index loop -> its two halves between indices a and b, both running a -> b."""
    i, j = idx.index(a), idx.index(b)
    if i < j:
        h1, h2 = idx[i:j + 1], (idx[j:] + idx[:i + 1])[::-1]
    else:
        h1, h2 = (idx[i:] + idx[:j + 1]), idx[j:i + 1][::-1]
    return h1, h2


def sub_path(p, f0, f1):
    """Part of a polyline between arc-length fractions f0 and f1."""
    p = np.asarray(p, float)
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    L_ = d[-1]
    t = np.linspace(f0 * L_, f1 * L_, max(2, int(np.ceil((f1 - f0) * len(p))) + 1))
    return np.column_stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])])


def sample_gray(g, pts):
    from scipy.ndimage import map_coordinates
    return map_coordinates(g, [pts[:, 1], pts[:, 0]], order=1, mode="nearest")


def measure_brow(gray, c, n, T):
    """Brow edges along the upward normal n at centre-line point c (landmark thickness T, px): the edge is where
    the profile rises halfway from the brow's darkest value to the forehead skin just above.
    -> (upper offset, lower offset) along n, or None if there is no clear brow."""
    s = np.arange(-1.6 * T, 2.6 * T, 0.5)
    v = sample_gray(gray, c + s[:, None] * n)
    v = np.convolve(v, np.ones(3) / 3, mode="same")
    core = np.abs(s) <= 0.6 * T
    k_dark = int(np.flatnonzero(core)[np.argmin(v[core])])
    dark = v[k_dark]
    skin_sel = (s >= 1.3 * T) & (s <= 2.4 * T)
    skin = float(np.median(v[skin_sel])) if skin_sel.any() else None
    if skin is None or skin - dark < 8:
        return None
    half = (dark + skin) / 2
    up = [k for k in range(k_dark, len(s)) if v[k] >= half]
    lo = [k for k in range(k_dark, -1, -1) if v[k] >= half]
    if not up:
        return None
    su = s[up[0]]
    sl = s[lo[0]] if lo else s[k_dark] - (su - s[k_dark])
    return su, sl


def brow_shape(L, conns, gray, mm_px):
    """Landmark brow with measured thickness. -> dict(upper, lower (inner -> outer chains), c (centre samples),
    n (normals), t, th_land, mid, th (thickness px at the BROW_SAMPLES points), measured count)."""
    chains = [L[p] for p, _ in order_connections(conns)]
    cx = L[oval_idx()][:, 0].mean()
    chains = [ch if abs(ch[0, 0] - cx) < abs(ch[-1, 0] - cx) else ch[::-1] for ch in chains]   # inner -> outer
    upper, lower = sorted(chains, key=lambda ch: ch[:, 1].mean())
    a, b = catmull_rom(upper, step=0.5), catmull_rom(lower, step=0.5)
    t = (np.arange(BROW_SAMPLES) + 0.5) / BROW_SAMPLES
    pa = np.array([sub_path(a, 0, f)[-1] for f in t])
    pb = np.array([sub_path(b, 0, f)[-1] for f in t])
    c = (pa + pb) / 2
    th_land = np.linalg.norm(pa - pb, axis=1)
    cen = (resample(a, length(a) / 60)[:61] + resample(b, length(b) / 60)[:61]) / 2
    n = []
    for ci in c:
        k = int(np.argmin(np.linalg.norm(cen - ci, axis=1)))
        tan = cen[min(k + 1, len(cen) - 1)] - cen[max(k - 1, 0)]
        nn = np.array([tan[1], -tan[0]]) / max(np.linalg.norm(tan), 1e-9)
        n.append(nn if nn[1] < 0 else -nn)                        # pointing up (toward the forehead)
    n = np.array(n)
    su, sl, got = [], [], 0
    for ci, ni, T in zip(c, n, th_land):
        m = measure_brow(gray, ci, ni, T) if gray is not None else None
        if m is None:
            su.append(T / 2)
            sl.append(-T / 2)
        else:
            su.append(m[0])
            sl.append(m[1])
            got += 1
    su, sl = np.array(su, float), np.array(sl, float)
    med = lambda x: np.array([np.median(x[max(0, i - 1):i + 2]) for i in range(len(x))])
    th = np.clip(med(su - sl), 0.6 * th_land, 1.4 * th_land)
    mid = med((su + sl) / 2)
    return dict(upper=a, lower=b, c=c, n=n, t=t, th_land=th_land, mid=mid, th=th, measured=got)


def brow_strokes(B, mm_px, step):
    """Closed outline (upper edge -> pointed outer tail -> lower edge) and the centre line where the brow is
    thicker than 2.5 mm."""
    taper = np.clip((1 - B["t"]) / 0.35, 0, 1)
    th = B["th"] * taper
    up = B["c"] + (B["mid"] + th / 2)[:, None] * B["n"]
    lo = B["c"] + (B["mid"] - th / 2)[:, None] * B["n"]
    tail = (B["upper"][-1] + B["lower"][-1]) / 2
    U = catmull_rom(np.vstack([B["upper"][0], up, tail]), step=step)
    D = catmull_rom(np.vstack([tail, lo[::-1], B["lower"][0]]), step=step)
    outline = np.vstack([U, D[1:], U[:1]])
    centre = None
    cl = catmull_rom(np.vstack([(B["upper"][0] + B["lower"][0]) / 2, B["c"] + B["mid"][:, None] * B["n"], tail]),
                     step=step)
    f = np.linspace(0, 1, len(cl))
    thick = np.interp(f, np.concatenate([[0], B["t"], [1]]),
                      np.concatenate([[B["th_land"][0]], th, [0]])) * mm_px
    ok = thick > 2.5
    best, cur = None, []
    for k in range(len(cl) + 1):
        if k < len(cl) and ok[k]:
            cur.append(k)
        elif cur:
            if best is None or len(cur) > len(best):
                best = cur
            cur = []
    if best and length(cl[best]) * mm_px >= 2.0:
        centre = cl[best]
    return outline, centre


def feature_strokes(L, mm_px, img=None):
    """Landmark features -> (list of (points px, "feature", kind), info dict, used landmark indices per group).
    Closed strokes repeat their first point at the end."""
    import cv2
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
    out = []
    used = {"eyes": set(), "brows": set(), "nose": set(), "mouth": set(), "jaw": set()}
    P = lambda idx: [L[i] for i in idx]
    step = 0.5 / mm_px                                     # spline sampling ~0.5 mm
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float) if img is not None else None

    def poly_mask_test(poly, pts):
        c = poly.astype(np.float32).reshape(-1, 1, 2)
        return np.array([cv2.pointPolygonTest(c, (float(x), float(y)), False) > 0 for x, y in pts])

    info = {}
    for side, eye_c, iris_c, center in (("left", C.FACE_LANDMARKS_LEFT_EYE, C.FACE_LANDMARKS_LEFT_IRIS, 473),
                                        ("right", C.FACE_LANDMARKS_RIGHT_EYE, C.FACE_LANDMARKS_RIGHT_IRIS, 468)):
        idx, _ = order_connections(eye_c)[0]
        inner_c, outer_c = EYE_CORNERS[side]
        h1, h2 = split_loop(idx, inner_c, outer_c)
        up_i, lo_i = sorted((h1, h2), key=lambda ix: L[ix][:, 1].mean())
        used["eyes"] |= set(idx)
        upper = catmull_rom(P(up_i), step=step)
        lower = catmull_rom(P(lo_i), step=step)
        out.append((upper, "feature", f"eye_upper_{side}"))
        ec = L[idx].mean(0)                                # lash line: 0.4 mm toward the eye's centre, middle 80 %
        mid = sub_path(upper, 0.1, 0.9)
        d = ec - mid
        lash = mid + (0.4 / mm_px) * d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        out.append((lash, "feature", f"eye_lash_{side}"))
        out.append((sub_path(lower, 0.15, 0.85), "feature", f"eye_lower_{side}"))
        loop = np.vstack([upper, lower[::-1][1:]])         # the eye opening (iris clipping only)
        info[side] = loop
        # iris: circle through the iris landmarks (centre = the centre landmark), arcs inside the eye opening
        iris_idx = order_connections(iris_c)[0][0]
        used["eyes"] |= set(iris_idx) | {center}
        c = L[center]
        r = float(np.mean(np.linalg.norm(L[iris_idx] - c, axis=1)))
        n = max(48, int(2 * math.pi * r / step))
        ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
        circ = c + r * np.column_stack([np.cos(ang), np.sin(ang)])
        inside = poly_mask_test(loop, circ)
        if inside.all():
            out.append((np.vstack([circ, circ[:1]]), "feature", f"iris_{side}"))
        elif inside.any():
            k0 = int(np.argmin(inside))                   # start the scan at an outside point
            run = []
            for j in range(n + 1):
                k = (k0 + j) % n
                if inside[k] and j < n:
                    run.append(circ[k])
                elif run:
                    if len(run) >= 3:
                        out.append((np.array(run), "feature", f"iris_{side}"))
                    run = []
        # pupil: a filled dot as a small spiral (radius ~1.2 mm, spacing ~ pen width)
        R = min(1.2 / mm_px, 0.5 * r)
        turns = max(1.0, min(2.0, (R * mm_px) / PEN_MM))
        t = np.linspace(0, 1, max(40, int(turns * 60)))
        th = 2 * math.pi * turns * t
        out.append((c + (R * t)[:, None] * np.column_stack([np.cos(th), np.sin(th)]), "feature", f"pupil_{side}"))
        info[side + "_iris"] = (c, r)

    # brows: landmark brow with the thickness measured in the photo
    B = {}
    for side, conns in (("left", C.FACE_LANDMARKS_LEFT_EYEBROW), ("right", C.FACE_LANDMARKS_RIGHT_EYEBROW)):
        used["brows"] |= {i for cc in conns for i in (cc.start, cc.end)}
        B[side] = brow_shape(L, conns, gray, mm_px)
    avg = {k: float(np.mean(v["th"])) for k, v in B.items()}
    info["brows"] = {k: (avg[k] * mm_px, B[k]["measured"]) for k in B}      # as measured
    same = max(avg.values()) > 1.4 * min(avg.values())
    if same:                                               # very different: both get their mean thickness
        mean = (avg["left"] + avg["right"]) / 2
        for k in B:
            B[k]["th"] = B[k]["th"] * mean / avg[k]
    info["brows_equalized"] = same
    for side in ("left", "right"):
        outline, centre = brow_strokes(B[side], mm_px, step)
        out.append((outline, "feature", f"brow_{side}"))
        if centre is not None:
            out.append((centre, "feature", f"brow_center_{side}"))

    # nose: two nostril wings, a short arc under the tip, a short line down the darker side of the bridge
    for side, idx in NOSE_WINGS.items():
        out.append((catmull_rom(P(idx), step=step), "feature", f"nose_wing_{side}"))
        used["nose"] |= set(idx)
    out.append((catmull_rom(P(NOSE_TIP_ARC), step=step), "feature", "nose_tip"))
    used["nose"] |= set(NOSE_TIP_ARC) | set(BRIDGE_PATH)
    width = np.linalg.norm(L[327] - L[98])
    side_dir = (L[327] - L[98]) / max(width, 1e-6)
    centre_line = catmull_rom(P(BRIDGE_PATH), step=step)
    bridge = sub_path(centre_line, 0.5, 0.88)              # lower half of the nose, stopping above the tip
    sign = 1.0
    if gray is not None:                                   # the darker side of the bridge
        sign = 1.0 if sample_gray(gray, bridge + 0.3 * width * side_dir).mean() < \
            sample_gray(gray, bridge - 0.3 * width * side_dir).mean() else -1.0
    out.append((bridge + sign * 0.28 * width * side_dir, "feature", "nose_bridge"))

    # mouth: upper and lower lip outer contours; closed: the meeting line; open: the opening's upper and lower
    # edges as two open strokes (nothing inside)
    loops = [p for p, _ in order_connections(C.FACE_LANDMARKS_LIPS)]
    area = lambda q: 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
    outer_i, inner_i = sorted(loops, key=lambda ix: area(L[ix]), reverse=True)
    used["mouth"] |= set(outer_i) | set(inner_i)
    outer, inner = L[outer_i], L[inner_i]
    upper, lower = sorted(split_loop(outer_i, 61, 291), key=lambda ix: L[ix][:, 1].mean())
    out.append((catmull_rom(P(upper), step=step), "feature", "lip_upper"))
    out.append((catmull_rom(P(lower), step=step), "feature", "lip_lower"))
    mouth_open = area(inner) > 0.15 * area(outer)
    info.update(mouth_inner=inner, mouth_open=mouth_open)
    iu, il = sorted(split_loop(inner_i, 78, 308), key=lambda ix: L[ix][:, 1].mean())
    if mouth_open:
        out.append((catmull_rom(P(iu), step=step), "feature", "mouth_open_upper"))
        out.append((catmull_rom(P(il), step=step), "feature", "mouth_open_lower"))
    else:
        r1 = resample(catmull_rom(P(iu), step=step), length(L[iu]) / 30)
        r2 = resample(catmull_rom(P(il), step=step), length(L[il]) / 30)
        m = min(len(r1), len(r2))
        out.append((catmull_rom((r1[:m] + r2[:m]) / 2, step=step), "feature", "lip_line"))

    # jaw: the face oval below the nose, ear to ear through the chin
    ov = oval_idx()
    ys = L[ov][:, 1]
    lvl = L[1, 1]
    kc = ov.index(152)
    lo = hi = kc
    while ys[(lo - 1) % len(ov)] > lvl and (lo - 1) % len(ov) != kc:
        lo -= 1
    while ys[(hi + 1) % len(ov)] > lvl and (hi + 1) % len(ov) != kc:
        hi += 1
    jaw = [ov[k % len(ov)] for k in range(lo, hi + 1)]
    used["jaw"] |= set(jaw)
    out.append((catmull_rom(P(jaw), step=step), "feature", "jaw"))
    return out, info, used


GROUP_KINDS = {"eyes": ("eye_", "iris_", "pupil_"), "brows": ("brow_",), "nose": ("nose_",),
               "mouth": ("lip_", "mouth_"), "jaw": ("jaw",)}


def landmark_index_image(img, L, idx, strokes, k=5, pad=14):
    """Zoomed stage image: the strokes of one feature group and the landmarks it used, labelled by index."""
    import cv2
    pts = np.vstack([L[sorted(idx)]] + [p for p, *_ in strokes])
    x0, y0 = np.maximum(pts.min(0) - pad, 0).astype(int)
    x1, y1 = np.minimum(pts.max(0) + pad, [img.shape[1], img.shape[0]]).astype(int)
    k = min(k, 1400 / max(1, x1 - x0))
    sub = cv2.resize(img[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    sub = (255 - (255 - sub) // 3).astype(np.uint8)
    for p, *_ in strokes:
        q = np.round((p - [x0, y0]) * k * 4).astype(np.int32)
        cv2.polylines(sub, [q], False, (200, 30, 30), 2, cv2.LINE_AA, shift=2)
    for i in sorted(idx):
        X, Y = int((L[i, 0] - x0) * k), int((L[i, 1] - y0) * k)
        cv2.circle(sub, (X, Y), 3, (0, 70, 220), -1, cv2.LINE_AA)
        cv2.putText(sub, str(i), (X + 4, Y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 120), 1, cv2.LINE_AA)
    return sub


def render_strokes(shape, strokes, bg=None, thick=2):
    import cv2
    img = np.full((*shape[:2], 3), 255, np.uint8) if bg is None else bg.copy()
    for pts, cat, *_ in strokes:
        cv2.polylines(img, [np.round(pts * 4).astype(np.int32)], False, COLORS.get(cat, (0, 0, 0)), thick,
                      cv2.LINE_AA, shift=2)
    return img


# ======================================================================================================
# stage 5: lines from the image + outlines
# ======================================================================================================
LINEART_THRESH = 0.45              # line strength (0..1) that seeds a line in the lineart map ...
LINEART_LOW = 0.18                 # ... which then continues through pixels down to this (hysteresis)
LINEART_RES = 640                  # px, short side the line model runs at (1024 takes ~90 s on CPU, 640 ~3 s)
CANNY_BLUR_MM = 0.5                # Gaussian sigma before Canny
BORDER_MM = 2.0                    # outline segments this close to the crop border are dropped
_lineart = None


def lineart_raw(img, res=None):
    """controlnet_aux LineartDetector (standard model), short side `res` (LINEART_RES) -> raw output (uint8 gray,
    as returned), resized to img's size."""
    global _lineart
    import types
    import cv2
    import torch
    if "controlnet_aux.mediapipe_face" not in sys.modules:      # that module needs mediapipe's removed
        stub = types.ModuleType("controlnet_aux.mediapipe_face")  # legacy API; lineart doesn't use it
        stub.MediapipeFaceDetector = None
        sys.modules["controlnet_aux.mediapipe_face"] = stub
    torch.manual_seed(0)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    if _lineart is None:
        from controlnet_aux.lineart import LineartDetector
        _lineart = LineartDetector.from_pretrained("lllyasviel/Annotators", cache_dir=str(MODELS / "hf"))
    with torch.no_grad():
        r = res or LINEART_RES
        raw = _lineart(img, coarse=False, detect_resolution=r, image_resolution=r, output_type="np")
    raw = np.asarray(raw)
    raw = raw[..., 0] if raw.ndim == 3 else raw
    return cv2.resize(raw, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)


def line_strength(raw):
    """Raw line map -> line strength 0..1 (lines high). Lines are sparse, so the median is the background:
    a bright background means dark lines on white, which are inverted. -> (strength, polarity text)."""
    if np.median(raw) > 127:
        return (255 - raw.astype(np.float32)) / 255, "dark lines on white (inverted)"
    return raw.astype(np.float32) / 255, "white lines on black (used as is)"


def canny_map(img, mm_px):
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.GaussianBlur(g, (0, 0), CANNY_BLUR_MM / mm_px)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)
    hi = float(np.percentile(mag, 90))
    strength = np.clip(mag / max(float(np.percentile(mag, 95)), 1e-9), 0, 1)   # for line importance
    return cv2.Canny(g, 0.4 * hi, hi, L2gradient=True), strength


def trace_skeleton(sk, max_turn_deg=60):
    """One-pixel skeleton -> list of polylines (x, y) px. Walks start at end points, then junctions, then the
    remaining loops; at a junction the walk continues along the branch closest to straight ahead (if within
    max_turn_deg), the other branches become their own lines. Every pixel-to-pixel link is used once."""
    ys, xs = np.nonzero(sk)
    pix = set(zip(ys.tolist(), xs.tolist()))
    N = {}
    for p in sorted(pix):
        y, x = p
        N[p] = [q for q in ((y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx) if q in pix]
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
                    used.add(key(prev, q))                 # the triangle's shortcut
            cand = [q for q in N[cur] if key(cur, q) not in used and q != prev]
            if len(cand) > 1:
                pref = [q for q in cand if q not in N[prev]]
                cand = pref or cand
            if not cand:
                break
            if len(cand) > 1:
                ref = path[max(0, len(path) - 7)]
                d = np.array([cur[0] - ref[0], cur[1] - ref[1]], float)
                d /= max(np.linalg.norm(d), 1e-9)
                score = [((q[0] - cur[0]) * d[0] + (q[1] - cur[1]) * d[1]) / math.hypot(q[0] - cur[0], q[1] - cur[1])
                         for q in cand]
                k = int(np.argmax(score))
                if score[k] < cos_min:
                    break
                q = cand[k]
            else:
                q = cand[0]
            used.add(key(cur, q))
            if q == path[0]:
                path.append(q)
                break
            path.append(q)
        return path

    lines = []
    order = sorted(pix, key=lambda p: (len(N[p]) != 1, len(N[p]) < 3, p))   # end points, junctions, the rest
    for p in order:
        for q in N[p]:
            if key(p, q) not in used:
                lines.append(walk(p, q))
    return [np.array([[x, y] for y, x in ln], float) for ln in lines if len(ln) >= 2]


def outline_runs(contour, keep):
    """Closed contour (n, 2) + boolean keep per point -> list of polylines: the kept runs (closed loop if all kept)."""
    if keep.all():
        return [np.vstack([contour, contour[:1]])]
    k0 = int(np.argmin(keep))                              # start at a dropped point
    c, kp = np.roll(contour, -k0, axis=0), np.roll(keep, -k0)
    runs, cur = [], []
    for p, ok in zip(c, kp):
        if ok:
            cur.append(p)
        elif cur:
            runs.append(np.array(cur))
            cur = []
    if cur:
        runs.append(np.array(cur))
    return [r for r in runs if len(r) >= 2]


def outlines(person, hair, mm_px):
    """Person outer boundary and hair boundary, without the parts along the crop border (and the hair parts
    that run along the person outline). -> list of (points, label)."""
    import cv2
    h, w = person.shape
    bd = BORDER_MM / mm_px
    near_border = lambda c: (c[:, 0] < bd) | (c[:, 1] < bd) | (c[:, 0] > w - 1 - bd) | (c[:, 1] > h - 1 - bd)
    out = []
    cs, _ = cv2.findContours(person.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    band = np.zeros((h, w), np.uint8)
    if cs:
        c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
        cv2.polylines(band, [c.astype(np.int32)], True, 1, max(1, int(round(2 * 1.5 / mm_px))))
        out += [(r, "outline") for r in outline_runs(c, ~near_border(c))]
    cs, _ = cv2.findContours(hair.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in sorted(cs, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(c) * mm_px ** 2 < 30:            # hair islands under 30 mm^2
            continue
        c = c[:, 0, :].astype(float)
        on_person = band[c[:, 1].astype(int), c[:, 0].astype(int)] > 0
        out += [(r, "hair") for r in outline_runs(c, ~near_border(c) & ~on_person)]
    return out


def face_box(L, shape, grow=1.25):
    """Face-oval bounding box grown by `grow` about its centre, clipped to the crop -> (x0, y0, x1, y1) int."""
    ov = L[oval_idx()]
    c, half = (ov.min(0) + ov.max(0)) / 2, (ov.max(0) - ov.min(0)) / 2 * grow
    x0, y0 = np.maximum(np.floor(c - half), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(c + half), [shape[1], shape[0]]).astype(int)
    return x0, y0, x1, y1


def lineart_strength(img, L, out_dir):
    """Line strength 0..1 from the lineart model: the whole crop at LINEART_RES, and (FACE_LINEART_RES > 0) the
    grown face box again with its short side at FACE_LINEART_RES, used inside that box (10 px blend at its edge).
    Raw outputs are saved as stage images. -> (strength, info)."""
    import cv2
    raw = lineart_raw(img)
    save(raw, out_dir / "05a_lineart_raw.png")
    strength, pol = line_strength(raw)
    info = pol
    if FACE_LINEART_RES > 0:
        x0, y0, x1, y1 = face_box(L, img.shape)
        sub = img[y0:y1, x0:x1]
        k = FACE_LINEART_RES / min(sub.shape[:2])
        big = cv2.resize(sub, (round(sub.shape[1] * k), round(sub.shape[0] * k)), interpolation=cv2.INTER_CUBIC)
        rawf = lineart_raw(big, FACE_LINEART_RES)
        save(rawf, out_dir / "05a_lineart_face_raw.png")
        sf, _ = line_strength(rawf)
        sf = cv2.resize(sf, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        h, w = sf.shape
        ramp = lambda n: np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 10.0, 0, 1)
        wgt = np.minimum(ramp(h)[:, None], ramp(w)[None, :])
        strength = strength.copy()
        strength[y0:y1, x0:x1] = wgt * sf + (1 - wgt) * strength[y0:y1, x0:x1]
        info += f"; face box {x1 - x0}x{y1 - y0} px re-run at short side {FACE_LINEART_RES}"
    return strength, info


def line_binary(img, source, L, mm_px, out_dir):
    """-> (boolean line map, strength map 0..1, info) for `source` ("lineart": the line model's strength;
    "canny": the gradient magnitude / its 95th percentile)."""
    if source == "lineart":
        from skimage.filters import apply_hysteresis_threshold
        strength, pol = lineart_strength(img, L, out_dir)
        return (apply_hysteresis_threshold(strength, LINEART_LOW, LINEART_THRESH), strength,
                f"lineart ({pol}; hysteresis {LINEART_LOW:g}..{LINEART_THRESH:g})")
    raw, strength = canny_map(img, mm_px)
    save(raw, out_dir / "05b_canny_raw.png")
    return raw > 0, strength, f"canny (blur {CANNY_BLUR_MM:g} mm)"


def stroke_band(strokes, shape, mm_px):
    """Mask of everything within FEATURE_BAND_MM of the given strokes."""
    import cv2
    band = np.zeros(shape[:2], np.uint8)
    for p, *_ in strokes:
        cv2.polylines(band, [np.round(p).astype(np.int32)], False, 1, max(1, int(round(2 * FEATURE_BAND_MM / mm_px))))
    return band > 0


def frac_inside(ln, mask):
    q = np.clip(np.round(ln).astype(int), 0, [mask.shape[1] - 1, mask.shape[0] - 1])
    return float(mask[q[:, 1], q[:, 0]].mean())


def torso_mask(person, hair, L, shape):
    """Person mask minus the face oval and the hair, below the chin + 5 % of the crop height."""
    import cv2
    face = cv2.fillPoly(np.zeros(shape[:2], np.uint8), [np.round(L[oval_idx()]).astype(np.int32)], 1)
    below = (np.arange(shape[0]) > L[152, 1] + 0.05 * shape[0])[:, None]
    return (person > 0) & (face == 0) & (hair == 0) & below


def join_lines(lines, join_mm, max_deg, mm_px):
    """Join traced fragments with the join_strokes rule (same category; ends within join_mm; direction change under
    max_deg, measured over the last 2 mm of the chain built so far; closest valid pair first; a chain never closes
    on itself), without re-searching after every join: all candidate pairs go into a heap once, and pairs
    rejected on angle are re-queued when one of their chains grows (its end direction may change)."""
    import heapq
    from scipy.spatial import cKDTree
    lines = [np.asarray(ln, float) for ln in lines if len(ln) >= 2]
    if len(lines) < 2:
        return lines
    span = 2.0 / mm_px
    E = np.array([q for ln in lines for q in (ln[0], ln[-1])])           # end 2i = start of line i, 2i+1 = its end
    cos_min = math.cos(math.radians(max_deg))
    parent = list(range(len(lines)))
    link, rejected = {}, {}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def chain_from(e, need):
        """Points of the chain starting at end e and running inward, at least `need` long (or the whole chain)."""
        pts, got = [], 0.0
        while True:
            i = e // 2
            seg = lines[i] if e % 2 == 0 else lines[i][::-1]
            pts.append(seg if not pts else (seg[1:] if np.allclose(pts[-1][-1], seg[0]) else seg))
            got += length(seg)
            other = e ^ 1
            if got >= need or other not in link:
                return np.vstack(pts)
            e = link[other]

    def leaving(e):                                                   # direction leaving the chain at end e
        return end_dir(chain_from(e, span + 1)[::-1], True, span)

    def chain_ends(e):                                                # the two free ends of e's chain
        ends = []
        for start in (e, e ^ 1):
            x = start
            while x in link:
                x = link[x] ^ 1
            ends.append(x)
        return ends
    dist = lambda a, b: float(np.linalg.norm(E[a] - E[b]))
    heap = [(dist(a, b), a, b) for a, b in cKDTree(E).query_pairs(join_mm / mm_px)]
    heapq.heapify(heap)
    while heap:
        d, a, b = heapq.heappop(heap)
        if a in link or b in link or root(a // 2) == root(b // 2):
            continue
        if float(leaving(a) @ -leaving(b)) < cos_min:
            rejected.setdefault(a, []).append((d, a, b))
            rejected.setdefault(b, []).append((d, a, b))
            continue
        link[a], link[b] = b, a
        parent[root(a // 2)] = root(b // 2)
        for x in chain_ends(a):                                       # its free ends may now leave differently
            for item in rejected.pop(x, []):
                heapq.heappush(heap, item)
    out, done = [], set()
    for start in range(len(E)):                                       # walk every chain from a free end
        if start in link or start // 2 in done:
            continue
        e, pts = start, []
        while True:
            done.add(e // 2)
            seg = lines[e // 2] if e % 2 == 0 else lines[e // 2][::-1]
            pts.append(seg if not pts else (seg[1:] if np.allclose(pts[-1][-1], seg[0]) else seg))
            if (e ^ 1) not in link:
                break
            e = link[e ^ 1]
        out.append(np.vstack(pts))
    return out


def eye_band_mask(L, regions, shape):
    """Between the brow tops and the nose tip, the face-oval width plus 10 % on each side; eye regions left out."""
    ov = L[oval_idx()]
    x0, x1 = ov[:, 0].min(), ov[:, 0].max()
    w = x1 - x0
    brow_top = L[_set_idx("FACE_LANDMARKS_LEFT_EYEBROW") + _set_idx("FACE_LANDMARKS_RIGHT_EYEBROW")][:, 1].min()
    m = np.zeros(shape[:2], bool)
    m[max(0, int(brow_top)):int(L[1, 1]) + 1, max(0, int(x0 - 0.1 * w)):int(x1 + 0.1 * w) + 1] = True
    return m & ~regions["eye_left"] & ~regions["eye_right"]


def image_lines(binary, person, hair, band, exclude, L, mm_px, eye_band=None):
    """General image lines: the line map inside the person mask (dilated ~3 mm), outside `band` (around the drawn
    landmark features) and `exclude` (the feature regions); skeleton -> polylines; fragments joined (IMAGE_JOIN_MM)
    before the length filters: MIN_EDGE_MM, FACE_EDGE_MIN_MM inside the face oval, TORSO_MIN_MM for lines >= 70 %
    on the torso; eye_band (hybrid): lines mostly inside it get a second join (EYE_BAND_JOIN_MM) and need only
    EYE_BAND_MIN_MM. -> (lines, info, torso-removed count, eye-band lines kept)."""
    import cv2
    from skimage.morphology import skeletonize
    r = int(round(3.0 / mm_px))
    keep = cv2.dilate(person.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    b = binary & (keep > 0) & ~band
    if exclude is not None:
        b &= ~exclude
    frags = trace_skeleton(skeletonize(b))
    lines = join_lines(frags, IMAGE_JOIN_MM, 45, mm_px)
    in_band = []
    if eye_band is not None:
        in_band = [ln for ln in lines if frac_inside(ln, eye_band) >= 0.5]
        rest = [ln for ln in lines if frac_inside(ln, eye_band) < 0.5]
        in_band = join_lines(in_band, EYE_BAND_JOIN_MM, EYE_BAND_JOIN_DEG, mm_px)
        lines = rest
    face = cv2.fillPoly(np.zeros(person.shape, np.uint8), [np.round(L[oval_idx()]).astype(np.int32)], 1) > 0
    torso = torso_mask(person, hair, L, person.shape) if TORSO_MIN_MM > 0 else None
    kept, n_short, n_torso = [], 0, 0
    for ln in lines:
        mm = length(ln) * mm_px
        need = FACE_EDGE_MIN_MM if frac_inside(ln, face) >= 0.5 else MIN_EDGE_MM
        if mm < need:
            n_short += 1
        elif torso is not None and mm < TORSO_MIN_MM and frac_inside(ln, torso) >= 0.7:
            n_torso += 1
        else:
            kept.append(ln)
    band_kept = [ln for ln in in_band if length(ln) * mm_px >= EYE_BAND_MIN_MM]
    info = (f"{len(frags)} fragments -> {len(lines) + len(in_band)} after joining ({IMAGE_JOIN_MM:g} mm)"
            + (f", eye band {len(in_band)} after its {EYE_BAND_JOIN_MM:g} mm join, {len(band_kept)} kept" if eye_band is not None else "")
            + f"; {n_short} too short, " + (f"{n_torso} short torso lines, " if torso is not None else "")
            + f"{len(kept) + len(band_kept)} kept")
    return kept + band_kept, info, n_torso, band_kept


# ---------------- feature regions (FEATURE_SOURCE lines / hybrid) ----------------
REGIONS = ("eye_left", "eye_right", "lips", "nose", "brow_left", "brow_right")   # no image lines inside these
REGION_COLORS = {"eye_left": (220, 40, 40), "eye_right": (230, 120, 0), "lips": (200, 0, 160),
                 "nose": (0, 150, 60), "brow_left": (40, 90, 220), "brow_right": (0, 170, 200)}


def brow_polygon(L, conns):
    """Brow landmarks -> closed outline polygon (upper edge, then the lower edge back)."""
    chains = [L[p] for p, _ in order_connections(conns)]
    cx = L[oval_idx()][:, 0].mean()
    chains = [ch if abs(ch[0, 0] - cx) < abs(ch[-1, 0] - cx) else ch[::-1] for ch in chains]
    upper, lower = sorted(chains, key=lambda ch: ch[:, 1].mean())
    return np.vstack([upper, lower[::-1]])


def feature_regions(L, mm_px, shape):
    """Region mask per feature (eyes 2 mm, brows 2.5 mm, nose hull 2 mm, outer lips 2 mm around the landmarks);
    a pixel belongs to the first region in REGIONS that contains it. -> (masks, landmark areas px)."""
    import cv2
    from mediapipe.tasks.python.vision import FaceLandmarksConnections as C
    h, w = shape[:2]
    fill = lambda pts: cv2.fillPoly(np.zeros((h, w), np.uint8), [np.round(pts).astype(np.int32)], 1)
    raw = {}
    for side, conns in (("left", C.FACE_LANDMARKS_LEFT_EYE), ("right", C.FACE_LANDMARKS_RIGHT_EYE)):
        raw[f"eye_{side}"] = (fill(L[order_connections(conns)[0][0]]), 2.0)
    loops = [p for p, _ in order_connections(C.FACE_LANDMARKS_LIPS)]
    area = lambda q: 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
    raw["lips"] = (fill(L[max(loops, key=lambda ix: area(L[ix]))]), 2.0)
    raw["nose"] = (fill(cv2.convexHull(np.round(L[_set_idx("FACE_LANDMARKS_NOSE")]).astype(np.int32))[:, 0]), 2.0)
    raw["brow_left"] = (fill(brow_polygon(L, C.FACE_LANDMARKS_LEFT_EYEBROW)), 2.5)
    raw["brow_right"] = (fill(brow_polygon(L, C.FACE_LANDMARKS_RIGHT_EYEBROW)), 2.5)
    masks, taken = {}, np.zeros((h, w), bool)
    for name in REGIONS:
        m, mm = raw[name]
        r = max(1, int(round(mm / mm_px)))
        d = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        masks[name] = d & ~taken
        taken |= d
    return masks, {k: int(v[0].sum()) for k, v in raw.items()}


def region_image(img, regions, band, feats, lines_in_band):
    """Stage image: the feature regions (no image lines are taken from them), the eye band (hybrid) with the lines
    kept in it, and the landmark features."""
    import cv2
    out = (255 - (255 - img) // 4).astype(np.uint8)
    for name in REGIONS:
        cs, _ = cv2.findContours(regions[name].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, REGION_COLORS[name], 1, cv2.LINE_AA)
    if band is not None:
        cs, _ = cv2.findContours(band.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, cs, -1, (0, 160, 0), 1, cv2.LINE_AA)
        for p in lines_in_band:
            cv2.polylines(out, [np.round(p * 4).astype(np.int32)], False, (0, 140, 0), 2, cv2.LINE_AA, shift=2)
    for p, *_ in feats:
        cv2.polylines(out, [np.round(p * 4).astype(np.int32)], False, (20, 20, 20), 1, cv2.LINE_AA, shift=2)
    x0, y0, x1, y1 = face_box_from_regions(regions | ({"band": band} if band is not None else {}))
    return cv2.resize(out[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def face_box_from_regions(regions, pad=20):
    m = np.zeros_like(next(iter(regions.values())))
    for r in regions.values():
        m |= r
    ys, xs = np.nonzero(m)
    h, w = m.shape
    return max(0, xs.min() - pad), max(0, ys.min() - pad), min(w, xs.max() + pad), min(h, ys.max() + pad)


# ======================================================================================================
# stage 6: cleanup
# ======================================================================================================
def smooth(p, win, closed):
    """Moving average over `win` (same units as p), on the polyline resampled every win/6. Open: the window
    shrinks toward the ends (end points stay); closed: wraps around (stays closed)."""
    step = win / 6
    q = resample(p, step)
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
    """Unit direction leaving the polyline at its end (at_end) or start, from the last `span` of length."""
    q = p if at_end else p[::-1]
    d = np.hypot(*np.diff(q, axis=0).T)
    s = np.cumsum(d[::-1])
    k = int(np.searchsorted(s, span))
    a = q[max(0, len(q) - 2 - k)]
    v = q[-1] - a
    return v / max(np.linalg.norm(v), 1e-9)


def join_strokes(items, join_px, max_deg, span_px):
    """Join open strokes of the same category whose ends are within join_px and whose direction changes by
    less than max_deg there (features are never joined). Closest pair first, repeated. -> (items, joins)."""
    from scipy.spatial import cKDTree
    items = list(items)
    joins = 0
    cos_min = math.cos(math.radians(max_deg))
    while True:
        ends, owner = [], []
        for i, it in enumerate(items):
            if it["cat"] == "feature" or is_closed(it["p"]):
                continue
            ends += [it["p"][0], it["p"][-1]]
            owner += [(i, False), (i, True)]
        if len(ends) < 2:
            return items, joins
        best = None
        for a, b in sorted(cKDTree(np.array(ends)).query_pairs(join_px)):
            (i, ea), (j, eb) = owner[a], owner[b]
            if i == j or items[i]["cat"] != items[j]["cat"]:
                continue
            out_a = end_dir(items[i]["p"], ea, span_px)              # leaving stroke i at that end
            into_b = -end_dir(items[j]["p"], eb, span_px)            # entering stroke j at that end
            if float(out_a @ into_b) < cos_min:
                continue
            d = float(np.linalg.norm(ends[a] - ends[b]))
            if best is None or d < best[0]:
                best = (d, i, ea, j, eb)
        if best is None:
            return items, joins
        _, i, ea, j, eb = best
        A = items[i]["p"] if ea else items[i]["p"][::-1]
        B = items[j]["p"] if not eb else items[j]["p"][::-1]
        merged = dict(items[i], p=np.vstack([A, B[1:] if np.allclose(A[-1], B[0]) else B]))
        items = [it for k, it in enumerate(items) if k not in (i, j)] + [merged]
        joins += 1


def drop_duplicates(items, dup_px, shape):
    """Keep strokes in priority order (features, outlines, image lines; longer first within a group); drop one
    lying within dup_px of already kept strokes along >= 80 % of its length. Features are never dropped (an
    iris arc hugs the lids, a thin brow's centre line hugs its outline). -> (kept, dropped count by cat)."""
    import cv2
    order = sorted(range(len(items)), key=lambda k: (PRIORITY[items[k]["cat"]], items[k]["cat"] == "hair",
                                                      -length(items[k]["p"]) if items[k]["cat"] != "feature" else k))
    near = np.zeros(shape[:2], np.uint8)
    kept, dropped = [], {}
    th = max(1, int(round(2 * dup_px)) + 1)
    for k in order:
        it = items[k]
        q = resample(it["p"], max(dup_px / 2, 0.5))
        qi = np.clip(np.round(q).astype(int), 0, [shape[1] - 1, shape[0] - 1])
        if it["cat"] != "feature" and len(q) and near[qi[:, 1], qi[:, 0]].mean() >= 0.8:   # features always kept
            dropped[it["cat"]] = dropped.get(it["cat"], 0) + 1
            continue
        kept.append(it)
        cv2.polylines(near, [np.round(it["p"]).astype(np.int32)], False, 1, th)
    return kept, dropped


def cleanup(feats, outl, lines, mm_px, shape):
    """-> (items, report). items: dicts {p (px), cat, kind}."""
    px = lambda mm: mm / mm_px
    items = ([{"p": p, "cat": "feature", "kind": kind} for p, _, kind in feats]
             + [{"p": p, "cat": c, "kind": c} for p, c in outl]
             + [{"p": p, "cat": "image line", "kind": "image line"} for p in lines])
    n0 = len(items)
    for it in items:                                         # the pupil spiral is smaller than the window
        if not it["kind"].startswith("pupil") and len(it["p"]) > 2:
            it["p"] = smooth(it["p"], px(SMOOTH_MM), is_closed(it["p"]))
    items, joins = join_strokes(items, px(JOIN_MM), JOIN_ANGLE_DEG, px(2.0))
    items, dropped = drop_duplicates(items, px(DUP_MM), shape)
    too_short = lambda it: it["cat"] != "feature" and length(it["p"]) * mm_px < MIN_STROKE_MM   # features kept
    short = [it for it in items if too_short(it)]
    items = [it for it in items if not too_short(it)]
    for it in items:
        it["p"] = resample(it["p"], px(0.25 if it["kind"].startswith("pupil") else 1.0))
    rep = (f"{n0} strokes -> smoothed ({SMOOTH_MM:g} mm), {joins} joins, duplicates dropped "
           f"{dict(sorted(dropped.items())) or 0}, {len(short)} shorter than {MIN_STROKE_MM:g} mm dropped -> {len(items)}")
    return items, rep


# ======================================================================================================
# stage 7: time model + fitting;  stage 8: ordering
# ======================================================================================================
def nn_order(starts, ends, pos):
    """Nearest neighbour over reversible strokes from point pos. -> list of (index, reversed)."""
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


def two_opt(seq, starts, ends, pos, max_passes=60):
    """2-opt over a stroke sequence (reversing a block also reverses every stroke in it). The sequence starts
    at the fixed point pos; its end is free. -> improved seq."""
    seq = list(seq)
    n = len(seq)
    if n < 3:
        return seq
    for _ in range(max_passes):
        S = np.array([ends[k] if r else starts[k] for k, r in seq])     # where each stroke is entered
        E = np.array([starts[k] if r else ends[k] for k, r in seq])     # ... and left
        prevE = np.vstack([np.asarray(pos, float)[None], E[:-1]])     # the point before position i
        improved = False
        for i in range(n - 1):
            js = np.arange(i + 1, n)
            old = np.hypot(*(prevE[i] - S[i])) + np.where(js < n - 1, np.hypot(*(E[js] - S[np.minimum(js + 1, n - 1)]).T), 0)
            new = np.hypot(*(prevE[i] - E[js]).T) + np.where(js < n - 1, np.hypot(*(S[i] - S[np.minimum(js + 1, n - 1)]).T), 0)
            gain = old - new
            j = int(np.argmax(gain))
            if gain[j] > 1e-9:
                j = int(js[j])
                seq[i:j + 1] = [(k, not r) for k, r in reversed(seq[i:j + 1])]
                improved = True
                break
        if not improved:
            break
    return seq


def plan_order(items, start, opt=True):
    """Features last: non-features ordered from `start`, then the features from where that ends.
    -> list of (index into items, reversed)."""
    starts = np.array([it["p"][0] for it in items], float)
    ends = np.array([it["p"][-1] for it in items], float)
    out, pos = [], np.asarray(start, float)
    for group in ([k for k, it in enumerate(items) if it["cat"] != "feature"],
                  [k for k, it in enumerate(items) if it["cat"] == "feature"]):
        if not group:
            continue
        sub = nn_order(starts[group], ends[group], pos)
        if opt:
            sub = two_opt(sub, starts[group], ends[group], pos)
        seq = [(group[k], r) for k, r in sub]
        out += seq
        k, r = seq[-1]
        pos = starts[k] if r else ends[k]
    return out


def estimate(items, order, mm_px):
    pen = sum(length(it["p"]) for it in items) * mm_px
    trav = 0.0
    prev = None
    for k, r in order:
        p = items[k]["p"]
        a, b = (p[-1], p[0]) if r else (p[0], p[-1])
        if prev is not None:
            trav += float(np.linalg.norm(a - prev))
        prev = b
    trav *= mm_px
    t = pen / DRAW_SPEED + trav / TRAVEL_SPEED + len(items) * PER_LIFT_S
    return {"pen_mm": pen, "travel_mm": trav, "n": len(items), "seconds": t}


REGION_WEIGHT = {"face": 1.0, "hair": 0.7, "torso": 0.3, "other": 0.5}


def line_importance(p, strength, masks, mm_px):
    """-> (importance, region). Mean line strength along the line x weight of the region most of it lies in
    (face oval / hair / torso / other) x min(1, length / 10 mm) ** 0.5."""
    q = np.clip(np.round(resample(p, 1.0)).astype(int), 0, [strength.shape[1] - 1, strength.shape[0] - 1])
    s = float(strength[q[:, 1], q[:, 0]].mean())
    fr = {k: float(m[q[:, 1], q[:, 0]].mean()) for k, m in masks.items()}
    fr["other"] = float((~np.any([m[q[:, 1], q[:, 0]] for m in masks.values()], axis=0)).mean())
    region = max(("face", "hair", "torso", "other"), key=lambda k: fr[k])
    return s * REGION_WEIGHT[region] * min(1.0, length(p) * mm_px / 10.0) ** 0.5, region


def fit_time(items, start, mm_px, strength, masks):
    """Importance-based removal of image lines (features, feature-region lines and outlines are never removed).
    1. torso budget: while torso image lines are more than TORSO_MAX_FRAC of the pen-down length, remove the
       least important torso line;  2. time: while the estimate is over TARGET_MIN, remove the least important
    image line. -> (items, removed [(phase, region, mm, importance, points)], estimate)."""
    items = list(items)
    for it in items:
        if it["cat"] == "image line":
            it["imp"], it["region"] = line_importance(it["p"], strength, masks, mm_px)
    removed = []
    pen = lambda: sum(length(it["p"]) for it in items) * mm_px
    torso_len = lambda: sum(length(it["p"]) for it in items if it.get("region") == "torso") * mm_px
    while torso_len() > TORSO_MAX_FRAC * pen():
        cand = [k for k, it in enumerate(items) if it.get("region") == "torso"]
        k = min(cand, key=lambda k: (items[k]["imp"], k))
        it = items.pop(k)
        removed.append(("torso budget", it["region"], length(it["p"]) * mm_px, it["imp"], it["p"]))
    est = estimate(items, plan_order(items, start, opt=False), mm_px)
    while est["seconds"] > TARGET_MIN * 60:
        cand = [k for k, it in enumerate(items) if it["cat"] == "image line"]
        if not cand:
            print(f"  WARNING: {est['seconds'] / 60:.1f} min with only features and outlines left (TARGET_MIN {TARGET_MIN})")
            break
        k = min(cand, key=lambda k: (items[k]["imp"], k))
        it = items.pop(k)
        removed.append(("time target", it["region"], length(it["p"]) * mm_px, it["imp"], it["p"]))
        est = estimate(items, plan_order(items, start, opt=False), mm_px)
    return items, removed, est


def removal_report(removed):
    """-> lines: per phase, per region: count and mm removed."""
    out = []
    for phase in ("torso budget", "time target"):
        rs = [r for r in removed if r[0] == phase]
        if not rs:
            out.append(f"{phase}: nothing removed")
            continue
        per = {}
        for _, reg, mm, *_ in rs:
            n, t = per.get(reg, (0, 0.0))
            per[reg] = (n + 1, t + mm)
        out.append(f"{phase}: {len(rs)} line(s), {sum(r[2] for r in rs):.0f} mm  ("
                   + ", ".join(f"{reg} {n} / {t:.0f} mm" for reg, (n, t) in sorted(per.items())) + ")")
    return out


def importance_image(img, items, removed):
    """Stage image: kept image lines coloured by importance (blue low -> red high), removed ones faint grey,
    everything else dark."""
    import cv2
    out = (255 - (255 - img) // 5).astype(np.uint8)
    for r in removed:
        cv2.polylines(out, [np.round(r[4] * 4).astype(np.int32)], False, (200, 200, 200), 1, cv2.LINE_AA, shift=2)
    imps = [it["imp"] for it in items if "imp" in it]
    top = max(imps) if imps else 1.0
    for it in items:
        if "imp" in it:
            v = np.uint8([[int(255 * min(1.0, it["imp"] / top))]])
            col = cv2.applyColorMap(v, cv2.COLORMAP_JET)[0, 0][::-1]
            col = tuple(int(c) for c in col)
            th = 2
        else:
            col, th = (40, 40, 40), 1
        cv2.polylines(out, [np.round(it["p"] * 4).astype(np.int32)], False, col, th, cv2.LINE_AA, shift=2)
    return out


# ======================================================================================================
# stage 8: placement + outputs
# ======================================================================================================
def placement(items):
    """px (y down) -> y-up -> rotate ROTATE_DEG -> uniform scale + translate into the inner box (centred).
    -> (function mapping (n, 2) px to paper mm, scale mm/px)."""
    th = math.radians(ROTATE_DEG)
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    to_up = lambda p: np.column_stack([p[:, 0], -p[:, 1]])
    allp = np.vstack([to_up(it["p"]) @ R.T for it in items])
    lo, hi = allp.min(0), allp.max(0)
    x0, y0, x1, y1 = box_inner()
    sc = min((x1 - x0) / max(hi[0] - lo[0], 1e-9), (y1 - y0) / max(hi[1] - lo[1], 1e-9))
    off = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) - sc * (lo + hi) / 2
    return (lambda p: sc * (to_up(np.asarray(p, float)) @ R.T) + off), sc


def paper_canvas(ppm):
    import cv2
    from robot.kinematics import PAPER_LONG, PAPER_SHORT
    W, H = int(round(PAPER_LONG * ppm)), int(round(PAPER_SHORT * ppm))
    img = np.full((H, W, 3), 255, np.uint8)
    to_px = lambda q: np.column_stack([q[:, 0] * ppm, (PAPER_SHORT - q[:, 1]) * ppm])     # paper y up
    x0, y0, x1, y1 = DRAW_BOX
    cv2.rectangle(img, tuple(np.round(to_px(np.array([[x0, y1]]))[0]).astype(int)),
                  tuple(np.round(to_px(np.array([[x1, y0]]))[0]).astype(int)), (170, 170, 170), 2, cv2.LINE_AA)
    return img, to_px


def render_paper(strokes, ppm=10, travel=False):
    """True-scale render on the page (PEN_MM wide lines), DRAW_BOX outlined; travel: light red moves."""
    import cv2
    img, to_px = paper_canvas(ppm)
    th = max(1, int(round(PEN_MM * ppm)))
    if travel:
        for a, b in zip(strokes, strokes[1:]):
            q = np.round(to_px(np.array([a[-1], b[0]])) * 4).astype(np.int32)
            cv2.line(img, tuple(q[0]), tuple(q[1]), (255, 170, 170), 2, cv2.LINE_AA, shift=2)
    for s in strokes:
        q = np.round(to_px(np.asarray(s)) * 4).astype(np.int32)
        cv2.polylines(img, [q], False, (20, 20, 20), th, cv2.LINE_AA, shift=2)
    if travel:
        for s in strokes:
            q = np.round(to_px(np.asarray(s[:1]))).astype(int)[0]
            cv2.circle(img, tuple(q), max(2, th // 2), (0, 150, 0), -1, cv2.LINE_AA)
    return img


def box_rotated_back(preview, ppm=10):
    """The DRAW_BOX part of a paper render, rotated back by -ROTATE_DEG (so it should look like the photo)."""
    import cv2
    from robot.kinematics import PAPER_SHORT
    x0, y0, x1, y1 = DRAW_BOX
    sub = preview[int(round((PAPER_SHORT - y1) * ppm)):int(round((PAPER_SHORT - y0) * ppm)),
                  int(round(x0 * ppm)):int(round(x1 * ppm))]
    h, w = sub.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), -ROTATE_DEG, 1.0)      # cv2: + = counter-clockwise on screen
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(sub, M, (nw, nh), borderValue=(255, 255, 255))


# ======================================================================================================
# driver
# ======================================================================================================
class NoFace(Exception):
    pass


def check_settings():
    for name, val, ok in (("FEATURE_SOURCE", FEATURE_SOURCE, ("landmark", "hybrid")),
                          ("CARICATURE_MODE", CARICATURE_MODE, ("off", "head")),
                          ("OUTPUT_MODE", OUTPUT_MODE, ("new", "overwrite")),
                          ("LINE_SOURCE", LINE_SOURCE, ("lineart", "canny"))):
        if val not in ok:
            raise SystemExit(f"{name} = {val!r}: use one of {', '.join(ok)}")


def out_folder(name):
    """-> (output folder, run folder name for latest.txt). "new": a new timestamped folder (never reused)."""
    from datetime import datetime
    base = ROOT / OUT_DIR / name
    if OUTPUT_MODE == "overwrite":
        return base, "."
    run = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{RUN_TAG}" if RUN_TAG else "")
    k, cand = 1, run
    while (base / cand).exists():                     # same second (or tag): never touch an earlier run
        k += 1
        cand = f"{run}_{k}"
    return base / cand, cand


def process(photo, stop_after=99):
    check_settings()
    name = photo.stem
    out, run = out_folder(name)
    print(f"\n=== {photo.name} -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}/")
    T = Timer()
    S = {"name": name, "out": out}

    # ---- 1. landmarks + crop ----
    rgb = load_photo(photo)
    L0 = detect_landmarks(rgb)
    if L0 is None:
        raise NoFace(f"{photo.name}: no face found (MediaPipe Face Landmarker); nothing written")
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({k: globals()[k] for k in SETTINGS}, indent=1) + "\n")
    crop, L, _ = crop_head(rgb, L0)
    mm_px = crop_mm_per_px(crop.shape[1], crop.shape[0])
    S.update(crop=crop, L=L, mm_px=mm_px)
    save(draw_landmarks(crop, L), out / "01_crop_landmarks.png")
    T.lap(f"1 landmarks + crop: {len(L0)} landmarks, crop {crop.shape[1]}x{crop.shape[0]} px, "
          f"~{mm_px:.3f} mm/px at drawing scale")
    if stop_after <= 1:
        return S

    # ---- 2. caricature (warps the whole photo, then crops again) ----
    if CARICATURE_MODE == "head":
        rgb_w, Lc = head_scale(rgb, L0.copy())
        img, Lw, _ = crop_head(rgb_w, Lc)
        save(side_by_side([draw_landmarks(crop, L, 1), draw_landmarks(img, Lw, 1)]), out / "02_caricature.png")
        T.lap(f"2 caricature head (HEAD_SCALE {HEAD_SCALE:g})")
    else:
        img, Lw = crop, L.copy()
        (out / "02_caricature.png").unlink(missing_ok=True)       # (overwrite mode) no stale image
        T.lap("2 caricature: off")
    S.update(img=img, Lw=Lw)
    if stop_after <= 2:
        return S

    # ---- 3. segmentation ----
    person, hair, method = segment(img, Lw)
    S.update(person=person, hair=hair)
    save(side_by_side([img, person * 255, hair * 255]), out / "03_masks.png")
    T.lap(f"3 segmentation ({method}): person {person.mean() * 100:.0f} % of the crop, hair {hair.mean() * 100:.0f} %")
    if stop_after <= 3:
        return S

    # ---- 4. features from the landmarks (+ a labelled index image per feature group) ----
    import cv2
    feats, eyes, used = feature_strokes(Lw, mm_px, img)
    regions, _ = feature_regions(Lw, mm_px, img.shape)
    faint = (255 - (255 - img) // 4).astype(np.uint8)
    shown = [(p, "feature") for p, *_ in feats]
    save(side_by_side([render_strokes(img.shape, shown), render_strokes(img.shape, shown, bg=faint)]),
         out / "04_features.png")
    for tag, (grp, pre) in zip("abcde", GROUP_KINDS.items()):
        save(landmark_index_image(img, Lw, used[grp], [f for f in feats if f[2].startswith(pre)]),
             out / f"04{tag}_{grp}_landmarks.png")
    bt = eyes["brows"]
    T.lap(f"4 features: {len(feats)} landmark strokes; mouth {'open' if eyes['mouth_open'] else 'closed'}; brow "
          f"thickness left {bt['left'][0]:.1f} mm ({bt['left'][1]}/{BROW_SAMPLES} measured), right {bt['right'][0]:.1f} mm "
          f"({bt['right'][1]}/{BROW_SAMPLES})" + (f" -> both drawn at their mean {(bt['left'][0] + bt['right'][0]) / 2:.1f} mm (differ > 40 %)"
             if eyes["brows_equalized"] else ""))
    if stop_after <= 4:
        return S

    # ---- 5. image lines + outlines (both sources previewed, LINE_SOURCE used) ----
    outl = outlines(person, hair, mm_px)
    exclude = np.zeros(img.shape[:2], bool)                 # no image lines inside the feature regions
    for m in regions.values():
        exclude |= m
    eye_band = eye_band_mask(Lw, regions, img.shape) if FEATURE_SOURCE == "hybrid" else None
    band = stroke_band(feats, img.shape, mm_px)
    res = {}
    for src in ("lineart", "canny"):
        t0 = time.perf_counter()
        binary, strength, binfo = line_binary(img, src, Lw, mm_px, out)
        lines, linfo, n_torso, band_kept = image_lines(binary, person, hair, band, exclude, Lw, mm_px, eye_band)
        res[src] = dict(lines=lines, n_torso=n_torso, strength=strength, band_kept=band_kept)
        save(region_image(img, regions, eye_band, feats, band_kept), out / f"05c_feature_regions_{src}.png")
        sk = [(p, "feature") for p, *_ in feats] + [(p, c) for p, c in outl] + [(p, "image line") for p in lines]
        save(side_by_side([render_strokes(img.shape, sk), render_strokes(img.shape, sk, bg=faint)]),
             out / f"05_lines_{src}.png")
        print(f"     {src}: {binfo}: {linfo} ({time.perf_counter() - t0:.1f} s)")
    R = res[LINE_SOURCE]
    S.update(lines=R["lines"], outl=outl, feats=feats)
    T.lap(f"5 image lines ({LINE_SOURCE} used, FEATURE_SOURCE {FEATURE_SOURCE}): {len(R['lines'])} lines"
          + (f" ({len(R['band_kept'])} in the eye band)" if eye_band is not None else "")
          + f", {len(feats)} feature strokes; outlines {sum(c == 'outline' for _, c in outl)}, "
          f"hair {sum(c == 'hair' for _, c in outl)}")
    if stop_after <= 5:
        return S

    # ---- 6. cleanup ----
    oval = Lw[oval_idx()]
    items, rep = cleanup(feats, outl, S["lines"], mm_px, img.shape)
    T.lap(f"6 cleanup: {rep}")
    save(side_by_side([render_strokes(img.shape, [(it["p"], it["cat"]) for it in items])]), out / "06_cleanup.png")
    if stop_after <= 6:
        return S

    # ---- 7. time fitting ----
    allp = np.vstack([it["p"] for it in items])
    start = allp[np.argmin(allp[:, 0] + allp[:, 1])]       # the top-left-most point of the drawing
    n_before = len(items)
    face_m = cv2.fillPoly(np.zeros(img.shape[:2], np.uint8), [np.round(oval).astype(np.int32)], 1) > 0
    masks = {"face": face_m, "hair": (hair > 0) & ~face_m, "torso": torso_mask(person, hair, Lw, img.shape)}
    items, removed, est = fit_time(items, start, mm_px, R["strength"], masks)
    rem_lines = removal_report(removed)
    for ln in rem_lines:
        print(f"     removed, {ln}")
    T.lap(f"7 time fitting (importance): {n_before} -> {len(items)} strokes, estimate {est['seconds'] / 60:.1f} min "
          f"(target {TARGET_MIN} min, torso <= {TORSO_MAX_FRAC * 100:.0f} % of pen-down; nearest-neighbour travel)")
    save(side_by_side([render_strokes(img.shape, [(it["p"], it["cat"]) for it in items])]), out / "07_time_fit.png")
    save(importance_image(img, items, removed), out / "07b_importance.png")
    if stop_after <= 7:
        return S

    # ---- 8. order + place ----
    order = plan_order(items, start)
    est = estimate(items, order, mm_px)
    to_mm, sc = placement(items)
    strokes, labels = [], []
    for k, r in order:
        it = items[k]
        p = to_mm(it["p"][::-1] if r else it["p"])
        p = resample(p, 0.25 if it["kind"].startswith("pupil") else 1.0)
        p = np.round(p, 2)
        if is_closed(it["p"]):
            p[-1] = p[0]
        strokes.append(p)
        labels.append(it["cat"])
    pen = sum(length(p) for p in strokes)
    trav = sum(float(np.linalg.norm(b[0] - a[-1])) for a, b in zip(strokes, strokes[1:]))
    secs = pen / DRAW_SPEED + trav / TRAVEL_SPEED + len(strokes) * PER_LIFT_S
    T.lap(f"8 order + place: nearest neighbour + 2-opt (features last), scale {sc:.4f} mm/px; "
          f"travel {trav:.0f} mm, estimate {secs / 60:.1f} min")

    # checks: orientation (no mirror) and iris size
    eyes_px = {"left": Lw[473], "right": Lw[468]}             # MediaPipe "left" = the person's left eye
    ep = {k: to_mm(v[None])[0] for k, v in eyes_px.items()}
    img_ok = eyes_px["left"][0] > eyes_px["right"][0]
    th = math.radians(-ROTATE_DEG)
    back = {k: np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ v for k, v in ep.items()}
    paper_ok = back["left"][0] > back["right"][0]
    for k in ("left", "right"):
        print(f"     person's {k} eye -> paper ({ep[k][0]:.1f}, {ep[k][1]:.1f}) mm: "
              f"{'near' if ep[k][1] < (DRAW_BOX[1] + DRAW_BOX[3]) / 2 else 'far'} side (Y), "
              f"{'+X' if ep[k][0] > (DRAW_BOX[0] + DRAW_BOX[2]) / 2 else '-X'} half")
    print(f"     orientation: in the photo the person's left eye is on the image's {'right' if img_ok else 'LEFT'}; "
          f"rotated back by {-ROTATE_DEG:g} deg the drawing has it on the {'right' if paper_ok else 'LEFT'} -> "
          + ("not mirrored" if img_ok == paper_ok else "MIRRORED"))
    for side in ("left", "right"):
        r_mm = eyes[side + "_iris"][1] * sc
        print(f"     iris radius ({side}): {r_mm:.2f} mm" + ("  (goal >= 3.5 mm)" if r_mm < 3.5 else ""))

    (out / "strokes.json").write_text(json.dumps([[[float(x), float(y)] for x, y in p] for p in strokes]))
    (out / "strokes_labels.json").write_text(json.dumps(labels))
    prev = render_paper(strokes)
    save(prev, out / "preview.png")
    save(render_paper(strokes, travel=True), out / "preview_order.png")
    save(side_by_side([crop, img, box_rotated_back(prev)]), out / "comparison.png")
    from collections import Counter
    cnt = Counter(labels)
    stats = [f"photo: {photo.name}", f"run folder: {run}",
             f"line source: {LINE_SOURCE}   FEATURE_SOURCE: {FEATURE_SOURCE}",
             "eye band lines kept: " + (str(len(R["band_kept"])) if FEATURE_SOURCE == "hybrid" else "- (landmark)"),
             f"brows: thickness left {bt['left'][0]:.1f} mm, right {bt['right'][0]:.1f} mm"
             + (" (equalized: differed > 40 %)" if eyes["brows_equalized"] else ""),
             f"crop: {CROP_FH:g} face heights",
             f"caricature: {CARICATURE_MODE}" + (f"   HEAD_SCALE {HEAD_SCALE:g}" if CARICATURE_MODE == "head" else ""),
             "strokes: " + ", ".join(f"{c} {cnt.get(c, 0)}" for c in CATS) + f"  (total {len(strokes)})",
             f"pen-down: {pen:.0f} mm   travel: {trav:.0f} mm",
             f"estimated time: {secs / 60:.1f} min  ({len(strokes)} x {PER_LIFT_S:g} s lifts + {pen:.0f} mm / "
             f"{DRAW_SPEED:g} mm/s + {trav:.0f} mm / {TRAVEL_SPEED:g} mm/s; target {TARGET_MIN} min)",
             f"torso lines removed (shorter than TORSO_MIN_MM {TORSO_MIN_MM:g}): {R['n_torso']}",
             "time fitting (importance) removed:"] + [f"  {ln}" for ln in rem_lines] + [
             f"cleanup: {rep}",
             f"scale: {sc:.4f} mm per crop px; iris radius {eyes['left_iris'][1] * sc:.2f} / {eyes['right_iris'][1] * sc:.2f} mm",
             f"orientation: {'not mirrored' if img_ok == paper_ok else 'MIRRORED'}"]
    (out / "stats.txt").write_text("\n".join(stats) + "\n")
    (ROOT / OUT_DIR / name / "latest.txt").write_text(run + "\n")
    T.lap("outputs: strokes.json, strokes_labels.json, preview.png, preview_order.png, comparison.png, stats.txt, "
          "settings.json; latest.txt -> " + run)
    S.update(strokes=strokes, labels=labels, run=run)
    return S


def photos():
    p = Path(PHOTO)
    p = p if p.is_absolute() else ROOT / p
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
        if not files:
            raise SystemExit(f"no images in {p}")
        return files
    if not p.exists():
        raise SystemExit(f"PHOTO {p} not found")
    return [p]


def main():
    stop = 99
    if "--stop-after" in sys.argv:
        stop = int(sys.argv[sys.argv.index("--stop-after") + 1])
    files = photos()
    if "--only" in sys.argv:
        files = [f for f in files if sys.argv[sys.argv.index("--only") + 1] in f.name]
    for f in files:
        try:
            process(f, stop)
        except NoFace as e:
            print(f"  STOPPED: {e}")


if __name__ == "__main__":
    main()

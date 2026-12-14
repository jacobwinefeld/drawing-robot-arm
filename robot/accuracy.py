"""Accuracy + timing summary of a drawing / motion log (any data/*.csv written by robot/draw.py).

Over the pen-down rows (phase "path"); every error is measured minus commanded:
  - per joint, ticks: RMS, 99th percentile and max of |error|;
  - tip XY error split along the path direction (mean and RMS: negative = the tip lags behind the
    command) and sideways (RMS, 99th percentile and max of |error|);
  - height error (meas h - cmd h): mean, RMS, 99th percentile and max of |error|;
  - per stroke ("stroke" column, else each pen-down run): sideways and height 99th percentiles;
  - timing: total, pen-down, travel, and the average pen lift (end of one pen-down run to the start
    of the next; hops between pieces of a split stroke count as pen lifts).
The path direction at each row comes from the commanded tip of its neighbours in the same pen-down run;
rows where the command is not moving (dots, the ends of a run) are left out of the along / sideways split.

Run this file (play button) to summarize LOG_FILE, or call summarize_file(path) / summarize(columns).
The summary is saved as <log name>_summary.txt next to the log.
"""
import csv
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

LOG_FILE = None                    # None: the newest data/drawing_*.csv; or a path / file name in data/

JOINTS = ["yaw", "shoulder", "elbow", "wrist"]
TICKS_PER_DEG = 4096 / 360.0
FLAG = 2.0                         # per-stroke value above FLAG x the median of all strokes -> marked


def load_columns(path):
    """CSV log -> (header comment lines, {column: list of str})."""
    meta, lines = [], []
    with open(path, newline="") as f:
        for ln in f:
            (meta.append(ln[1:].strip()) if ln.startswith("#") else lines.append(ln))
    rd = csv.reader(lines)
    head = next(rd)
    rows = list(rd)
    return meta, {h: [r[k] if k < len(r) else "" for r in rows] for k, h in enumerate(head)}


def _f(col):
    return np.array([float(v) if v != "" else np.nan for v in col])


def _stats(x, mean=False):
    """-> dict rms / p99 / max of |x| (and mean of x)."""
    if len(x) == 0:
        return None
    a = np.abs(x)
    d = {"rms": float(np.sqrt(np.mean(x * x))), "p99": float(np.percentile(a, 99)), "max": float(a.max())}
    if mean:
        d["mean"] = float(np.mean(x))
    return d


def _runs(mask):
    """-> list of (i0, i1) index ranges (inclusive) where mask is True."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def summarize(cols, name=""):
    """{column: list of str or numbers} -> summary text."""
    t = _f(cols["t_s"])
    phase = np.array([str(p) for p in cols["phase"]])
    pen = phase == "path"
    runs = _runs(pen)
    out = [f"Accuracy summary{': ' + name if name else ''}",
           f"pen-down rows (phase path): {int(pen.sum())} in {len(runs)} pen-down run(s)"]
    if not pen.any():
        out.append("no pen-down rows: nothing to summarize")
        return "\n".join(out)

    # ---- joints, ticks ----
    out.append("\nJoint error (meas - cmd), ticks:      RMS      p99      max")
    for n in JOINTS:
        e = (_f(cols[f"meas_{n}_deg"]) - _f(cols[f"cmd_{n}_deg"]))[pen] * TICKS_PER_DEG
        s = _stats(e)
        out.append(f"  {n:<9}{'':26}{s['rms']:7.2f}  {s['p99']:7.2f}  {s['max']:7.2f}")

    # ---- tip XY: along / sideways ----
    cx, cy, mx, my = (_f(cols[k]) for k in ("cmd_tip_X_mm", "cmd_tip_Y_mm", "meas_tip_X_mm", "meas_tip_Y_mm"))
    along = np.full(len(t), np.nan)
    side = np.full(len(t), np.nan)
    for i0, i1 in runs:
        for i in range(i0, i1 + 1):
            a, b = max(i - 1, i0), min(i + 1, i1)
            dx, dy = cx[b] - cx[a], cy[b] - cy[a]
            L = np.hypot(dx, dy)
            if L < 1e-6:
                continue
            ux, uy = dx / L, dy / L
            ex, ey = mx[i] - cx[i], my[i] - cy[i]
            along[i] = ex * ux + ey * uy
            side[i] = -ex * uy + ey * ux              # + = left of the direction of travel
    ok = pen & ~np.isnan(along)
    sa, ss = _stats(along[ok], mean=True), _stats(side[ok])
    out.append(f"\nTip XY error, mm ({int(ok.sum())} moving pen-down rows; {int(pen.sum() - ok.sum())} not moving):")
    if sa:
        out.append(f"  along path: mean {sa['mean']:+.3f}  RMS {sa['rms']:.3f}   (negative mean = lag)")
        out.append(f"  sideways:   RMS {ss['rms']:.3f}  p99 {ss['p99']:.3f}  max {ss['max']:.3f}")

    # ---- height ----
    he = _f(cols["h_err_mm"])
    sh = _stats(he[pen], mean=True)
    out.append(f"\nHeight error (meas h - cmd h), mm: mean {sh['mean']:+.3f}  RMS {sh['rms']:.3f}  "
               f"p99 {sh['p99']:.3f}  max {sh['max']:.3f}")

    # ---- per stroke ----
    if "stroke" in cols and any(str(v) != "" for v in np.array(cols["stroke"])[pen]):
        key = np.array([str(v) for v in cols["stroke"]])
        groups = sorted({k for k in key[pen] if k != ""}, key=lambda k: float(k))
        sel = {g: pen & (key == g) for g in groups}
        label = "stroke"
    else:
        groups = list(range(1, len(runs) + 1))
        sel = {}
        for g, (i0, i1) in zip(groups, runs):
            m = np.zeros(len(t), bool)
            m[i0:i1 + 1] = True
            sel[g] = m
        label = "run"
    per = []
    for g in groups:
        m = sel[g]
        s_side = _stats(side[m & ~np.isnan(side)])
        s_h = _stats(he[m])
        per.append((g, int(m.sum()), s_side["p99"] if s_side else float("nan"), s_h["p99"]))
    med_s = np.nanmedian([p[2] for p in per])
    med_h = np.nanmedian([p[3] for p in per])
    out.append(f"\nPer {label} (p99 of |error|, mm; '<' marks > {FLAG:g}x the median):")
    out.append(f"  {label:>6}   rows   sideways   height")
    for g, nrow, ps, ph in per:
        mark = ("<" if ps > FLAG * med_s else " ") + ("<" if ph > FLAG * med_h else " ")
        out.append(f"  {g:>6}  {nrow:5d}   {ps:8.3f}  {ph:7.3f}  {mark}")

    # ---- timing ----
    dt = np.diff(t, prepend=t[0])
    total = float(t[-1] - t[0])
    pen_t = float(dt[pen].sum())
    travel_t = float(dt[phase == "travel"].sum())
    gaps = [float(t[b0] - t[a1]) for (_, a1), (b0, _) in zip(runs, runs[1:])]
    hops = int(sum(1 for (i0, i1) in _runs(phase == "hop")))
    out.append(f"\nTiming: total {total:.1f} s ({total / 60:.1f} min), pen down {pen_t:.1f} s, "
               f"travel {travel_t:.1f} s, "
               + (f"{np.mean(gaps):.2f} s per pen lift ({len(gaps)} lifts"
                  + (", incl. hops of split strokes" if hops else "") + ")" if gaps else "no pen lifts"))
    return "\n".join(out)


def summary_path(log_path):
    p = Path(log_path)
    return p.with_name(p.stem + "_summary.txt")


def summarize_file(path, save=True):
    """Summarize an existing log CSV; with save, write <name>_summary.txt next to it. -> text."""
    path = Path(path)
    meta, cols = load_columns(path)
    text = summarize(cols, path.name)
    if save:
        summary_path(path).write_text(text + "\n")
    return text


def _find(name):
    from robot.kinematics import ROOT
    if name is None:
        logs = sorted((ROOT / "data").glob("drawing_*.csv"), key=lambda p: p.stat().st_mtime)
        if not logs:
            raise SystemExit("no data/drawing_*.csv logs")
        return logs[-1]
    for cand in (Path(name), ROOT / name, ROOT / "data" / name):
        if cand.exists():
            return cand
    raise SystemExit(f"log {name} not found")


if __name__ == "__main__":
    f = _find(sys.argv[1] if len(sys.argv) > 1 else LOG_FILE)
    print(summarize_file(f))
    print(f"\nSaved: {summary_path(f)}")

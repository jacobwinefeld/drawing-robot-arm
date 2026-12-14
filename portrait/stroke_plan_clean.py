"""Clean stroke-plan image of a traced run, for presentation videos (no robot, no hardware: offline only).

Strokes are loaded and re-started exactly as run_drawing does before drawing (load_strokes: file order + offset;
rotate_starts: closed strokes start where every joint moves), so the red pen-up moves are the robot's real ones.
Upright (head up, as the portrait is viewed), white background, no axes / title / legend / markers, tight crop.
Pen-down strokes black #111111, STROKE_PX wide; pen-up moves red #E02020, 1.2x wider, 85% opacity,
dashed (DASH_PX on, GAP_PX off).

Rendered directly at the requested pixel height (no downscaling), so the line widths are exact in pixels.
pipeline_frame.py calls render() at its panel height; run alone it renders at HEIGHT_PX.

Run: python3 portrait/stroke_plan_clean.py <trace run folder> [height px]   -> <run folder>/stroke_plan_clean.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["lines.scale_dashes"] = False   # dash lengths in points, not multiples of the line width

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_drawing as R                      # functions only; main() is not run
from robot import draw as D, params

HEIGHT_PX = 833                              # = the panel height in pipeline_frame.png
STROKE_PX = 2.2                              # px: the AI line art's line width at that panel height
TRAVEL_PX = 1.2 * STROKE_PX
STROKE_COL = "#111111"
TRAVEL_COL, TRAVEL_ALPHA = "#E02020", 0.85
DASH_PX, GAP_PX = 6, 4                       # px, travel dash pattern (fixed px, not scaled by width)
MARGIN = 0.03                                # even white margin, fraction of the drawing height
DPI = 100                                    # only converts px to matplotlib points; output size is exact px


def load(run):
    """-> strokes in the robot's drawing order and start points (paper mm)."""
    R.P = params.load({}, quiet=True)
    D.use(R.P, "drawing")
    return R.rotate_starts(R.load_strokes(Path(run) / "strokes.json"), "strokes")


def bounds(strokes):
    """Upright view bounds incl. margin: (u0, u1, v0, v1) mm; u = paper Y (right), v = paper X (down)."""
    us = [y for s in strokes for x, y in s]
    vs = [x for s in strokes for x, y in s]
    m = MARGIN * (max(vs) - min(vs))
    return min(us) - m, max(us) + m, min(vs) - m, max(vs) + m


def aspect(strokes):
    u0, u1, v0, v1 = bounds(strokes)
    return (u1 - u0) / (v1 - v0)


def render(strokes, height_px, out):
    """Write the plan as a PNG exactly height_px tall (width from the drawing's aspect). -> (width, height)."""
    u0, u1, v0, v1 = bounds(strokes)
    width_px = round(height_px * (u1 - u0) / (v1 - v0))
    pt = 72 / DPI                                        # points per pixel
    fig = plt.figure(figsize=(width_px / DPI, height_px / DPI), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    for s in strokes:
        u, v = [y for x, y in s], [x for x, y in s]
        if len(s) == 1:
            ax.plot(u, v, "o", color=STROKE_COL, ms=STROKE_PX * pt, mew=0)
        else:
            ax.plot(u, v, color=STROKE_COL, lw=STROKE_PX * pt, solid_capstyle="round", solid_joinstyle="round")
    for a, b in zip(strokes, strokes[1:]):               # pen-up moves, on top so the path stands out
        ax.plot([a[-1][1], b[0][1]], [a[-1][0], b[0][0]], color=TRAVEL_COL, lw=TRAVEL_PX * pt,
                alpha=TRAVEL_ALPHA, ls=(0, (DASH_PX * pt, GAP_PX * pt)), dash_capstyle="butt")
    ax.set_xlim(u0, u1)
    ax.set_ylim(v1, v0)                                  # paper X grows downward
    ax.set_aspect("auto")                                # figure already has the drawing's aspect
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)
    return width_px, height_px


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: python3 portrait/stroke_plan_clean.py <trace run folder> [height px]")
    run = Path(sys.argv[1])
    h = int(sys.argv[2]) if len(sys.argv) > 2 else HEIGHT_PX
    st = load(run)
    size = render(st, h, run / "stroke_plan_clean.png")
    print(f"{len(st)} strokes, {len(st) - 1} pen-up moves, {size[0]} x {size[1]} px -> {run / 'stroke_plan_clean.png'}")

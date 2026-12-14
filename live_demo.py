"""Live demo, one script: photo -> AI line drawings (ai_portrait) -> pick one in a popup -> the robot draws it.

Run with the play button:
  1  PHOTO (None: the newest picture in PHOTO_DIR) is sent to the image API N_CANDIDATES times in parallel
     (portrait/ai_portrait.py, its settings), and every candidate is traced (drawing_to_strokes, no time limit).
     REUSE_RUN = an earlier ai_runs/<name>/<timestamp> folder skips the API and picks from that run instead.
  2  A window pops up (a copy saved as <run>/pick.png): 2 rows x N columns, the AI drawing over the traced preview of each candidate, numbered,
     with its estimated drawing time (run_drawing's planner: config.yaml + run_drawing's LABEL_OVERRIDES / hops).
  3  Type the candidate number in the terminal: run_drawing.py draws it straight away (its own settings: OVERRIDES,
     DRY_RUN, LABEL_OVERRIDES, hops). Enter alone = stop without drawing.
config.yaml paper must match PAPER (ai_portrait prints a NOTE if not).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "portrait")]

# ---------------- settings ----------------
PHOTO = None                          # photo path, or None: the newest picture in PHOTO_DIR
PHOTO_DIR = "portrait/my_photos/"
N_CANDIDATES = 3                      # AI drawings to choose from (parallel calls: about the same wait as 1,
                                      #   about $0.07 each)
PAPER = "letter"                      # "letter" or "canvas"
TARGET_MIN = "config"                 # drawing time cap (min): "config" = config.yaml portrait.target_min; a number or
                                      #   None (no limit) here overrides it for this script
REUSE_RUN = None                      # e.g. "portrait/ai_runs/<name>/<timestamp>": no API, pick from that run
# ------------------------------------------

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".webp"}


def newest_photo():
    d = ROOT / PHOTO_DIR
    if d.is_file():                                  # a single photo given here works too
        return d
    pics = [p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXT] if d.is_dir() else []
    if not pics:
        raise SystemExit(f"no pictures in {d}")
    return max(pics, key=lambda p: p.stat().st_mtime)


def make_candidates():
    """Run ai_portrait (or reuse a run). -> (run folder, [(number, drawing png, trace folder)])."""
    import ai_portrait as A
    if REUSE_RUN:
        run = ROOT / REUSE_RUN
        print(f"REUSE_RUN: picking from {run} (no API calls)")
    else:
        photo = Path(PHOTO) if PHOTO else newest_photo()
        photo = photo if photo.is_absolute() else ROOT / photo
        print(f"photo: {photo}")
        A.N_CANDIDATES, A.PAPER, A.TARGET_MIN, A.SOURCE = N_CANDIDATES, PAPER, TARGET_MIN, "api"
        sys.argv = [sys.argv[0], str(photo)]
        run = A.main()
    out = []
    for png in sorted(run.glob("candidate_*.png"), key=lambda p: p.stem):
        tdirs = [run / "trace" / png.stem] + sorted((run / "trace").glob(png.stem + "_*"))   # e.g. candidate_1_DEMO
        tdirs = [t for t in tdirs if (t / "strokes.json").exists()]
        tdir = tdirs[0] if tdirs else None
        if tdir:
            out.append((len(out) + 1, png, tdir))
        else:
            print(f"  {png.stem}: no trace, left out")
    if not out:
        raise SystemExit(f"no traced candidates in {run}")
    return run, out


def estimate_min(tdir):
    """run_drawing's plan-only estimate of the strokes as they would be drawn now (no hardware)."""
    import run_drawing as R
    return R.plan_file(str(tdir / "strokes.json"), checks=False)["total"] / 60


def show(cands, times):
    import cv2
    import matplotlib.pyplot as plt
    import drawing_to_strokes as M
    n = len(cands)
    fig, axs = plt.subplots(2, n, figsize=(4.2 * n, 11), squeeze=False)
    for (k, png, tdir), t, col in zip(cands, times, axs.T):
        drawing = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB)
        prev = cv2.cvtColor(M.view_crop(cv2.imread(str(tdir / "preview.png"))), cv2.COLOR_BGR2RGB)   # upright
        col[0].imshow(drawing)
        col[1].imshow(prev)
        col[0].set_title(f"{k}", fontsize=34, fontweight="bold")
        col[1].set_title(f"{t:.1f} min", fontsize=22)
        for a in col:
            a.axis("off")
    fig.suptitle("Type the number in the terminal", fontsize=16)
    fig.tight_layout()
    return fig


def popup(fig):
    import matplotlib.pyplot as plt
    plt.show(block=False)
    plt.pause(0.5)


def pick(n):
    while True:
        s = input(f"\nDraw which candidate? 1-{n} (Enter = stop): ").strip()
        if not s:
            return None
        if s.isdigit() and 1 <= int(s) <= n:
            return int(s)
        print(f"  type a number from 1 to {n}")


def main():
    run, cands = make_candidates()
    times = [estimate_min(t) for _, _, t in cands]
    for (k, png, tdir), t in zip(cands, times):
        print(f"  {k}: {png.name}, estimate {t:.1f} min  ({tdir / 'strokes.json'})")
    import matplotlib.pyplot as plt
    fig = show(cands, times)
    fig.savefig(run / "pick.png", dpi=80)            # a copy of the popup next to the run
    popup(fig)
    k = pick(len(cands))
    plt.close("all")
    if k is None:
        print("stopped: nothing drawn")
        return
    strokes = cands[k - 1][2] / "strokes.json"
    print(f"\ndrawing candidate {k}: {strokes}")
    import run_drawing as R
    R.STROKES_FILE = str(strokes)
    R.main()


if __name__ == "__main__":
    main()

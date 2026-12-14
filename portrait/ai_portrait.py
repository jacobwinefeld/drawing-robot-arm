"""Photo -> AI line drawings (OpenAI image edit, style from an approved drawing) -> strokes for each candidate ->
one comparison sheet to pick from. Run with the play button (settings below), or:
    python3 portrait/ai_portrait.py [photo]

Steps (wall-clock time of each printed):
  1  generate   N_CANDIDATES parallel calls to the Images edit endpoint, inputs in this order: PHOTO, STYLE_REF,
                text of PROMPT_FILE -> candidate_k.png. SOURCE = "file": DRAWING_FILES instead (no API).
  1b cleanup    (CLEANUP) each candidate sent back alone with CLEANUP_FILE, in parallel -> candidate_k_clean.png,
                an extra candidate. A failed call is reported and the others go on.
  2  trace      portrait/drawing_to_strokes.py process() (its default settings) on every candidate, in parallel
                processes -> trace/<candidate>/strokes.json, previews, stats.txt
  3  sheet      comparison.png: photo and STYLE_REF on top, one column per candidate (AI drawing over its traced
                preview, labelled with time before fitting, final strokes, share of time trimmed); the same
                table printed, least trimming first
Every run: OUT_DIR/<photo name>/<timestamp>/ with settings.json (prompt texts, model, settings, token usage and
cost of every call, timings). The API key comes from the OPENAI_API_KEY environment variable only.
"""
import base64
import contextlib
import io
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------- settings
PHOTO = "portrait/my_photos/photo.jpg"           # the subject photo (or pass it on the command line)
STYLE_REF = "portrait/style_ref.png"             # a line drawing you like (not in the repo), sent with every call
                                                  #   as the style example only; the prompt refers to it as image 2
MODEL = "gpt-image-2.5-sunburst"                  # or "gpt-image-2.5-flare" (faster)
N_CANDIDATES = 1
QUALITY = "high"                                  # low | medium | high | xhigh | max | auto
SIZE = "1024x1536"                                # portrait 2:3 (the API's portrait preset)
CLEANUP = False                                   # optional second pass per candidate (CLEANUP_FILE)
PROMPT_FILE = "portrait/prompts/line_portrait_ref.txt"
CLEANUP_FILE = "portrait/prompts/cleanup.txt"
OUT_DIR = "portrait/ai_runs"                      # a new OUT_DIR/<photo name>/<timestamp>/ folder per run
SOURCE = "api"                                    # "api" | "file" (DRAWING_FILES, e.g. drawings from the ChatGPT app)
DRAWING_FILES = []                                # SOURCE = "file": drawing images, each becomes a candidate
UPLOAD_MAX_PX = 1536                              # photo shrunk to this long side (EXIF rotation applied) for upload
TRACE_WORKERS = 4                                 # parallel drawing_to_strokes processes
PAPER = "letter"                                  # sheet the traces are laid out for: "letter" (8.5 x 11 in) or
                                                  #   "canvas" (9 x 12 in); config.yaml paper must match to draw
TARGET_MIN = "config"                             # drawing time cap (min): "config" = config.yaml portrait.target_min;
                                                  #   a number or None (no limit, nothing trimmed) here overrides it
# USD per 1M tokens (OpenAI pricing page, gpt-image-2.5 sunburst and flare, standard tier, Images API)
PRICE_PER_M = {"text_in": 5.00, "image_in": 8.00, "image_out": 30.00, "text_out": 30.00}
# ------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent


def rel(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def stamp():
    return datetime.now().strftime("%H:%M:%S")


# ---------------------------------------------------------------- 1 generate
def prepare_photo(src, dst):
    """EXIF-rotated, long side <= UPLOAD_MAX_PX, saved as PNG (what is uploaded)."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    s = UPLOAD_MAX_PX / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    im.save(dst)
    return dst


def cost_of(usage):
    """Estimated USD from the response's usage object (PRICE_PER_M)."""
    if not usage:
        return None
    ind = usage.get("input_tokens_details") or {}
    outd = usage.get("output_tokens_details") or {}
    t_in = ind.get("text_tokens", 0) or 0
    i_in = ind.get("image_tokens", usage.get("input_tokens", 0) - t_in) or 0
    i_out = outd.get("image_tokens", usage.get("output_tokens", 0)) or 0
    t_out = outd.get("text_tokens", 0) or 0
    return (t_in * PRICE_PER_M["text_in"] + i_in * PRICE_PER_M["image_in"]
            + i_out * PRICE_PER_M["image_out"] + t_out * PRICE_PER_M["text_out"]) / 1e6


def edit_call(client, name, images, prompt, out_png):
    """One Images edit call. -> record dict (name, ok, seconds, usage, cost, error)."""
    t0 = time.perf_counter()
    rec = {"name": name, "inputs": [str(p) for p in images], "out": str(out_png)}
    try:
        files = [open(p, "rb") for p in images]
        try:
            r = client.images.edit(model=MODEL, image=files, prompt=prompt, size=SIZE, quality=QUALITY, n=1)
        finally:
            for f in files:
                f.close()
        out_png.write_bytes(base64.b64decode(r.data[0].b64_json))
        usage = r.usage.model_dump() if getattr(r, "usage", None) is not None else None
        rec.update(ok=True, usage=usage, cost_usd=cost_of(usage))
    except Exception as e:
        rec.update(ok=False, error=f"{type(e).__name__}: {e}")
    rec["seconds"] = round(time.perf_counter() - t0, 1)
    u = rec.get("usage") or {}
    print(f"  [{stamp()}] {name}: " + (f"ok in {rec['seconds']:.1f} s, tokens in {u.get('input_tokens', '?')} "
          f"(image {(u.get('input_tokens_details') or {}).get('image_tokens', '?')}, text "
          f"{(u.get('input_tokens_details') or {}).get('text_tokens', '?')}), out {u.get('output_tokens', '?')}, "
          f"est. ${rec['cost_usd']:.3f}" if rec["ok"] and rec.get("cost_usd") is not None else
          f"ok in {rec['seconds']:.1f} s (no usage returned)" if rec["ok"] else
          f"FAILED after {rec['seconds']:.1f} s: {rec['error']}"), flush=True)
    return rec


def run_parallel(client, jobs):
    """jobs: [(name, images, prompt, out_png)] -> records, all calls at once."""
    with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as ex:
        futs = [ex.submit(edit_call, client, *j) for j in jobs]
        return [f.result() for f in futs]


# ---------------------------------------------------------------- 2 trace (separate processes)
def trace_one(path, out_root, target_min="config", paper="letter"):
    """drawing_to_strokes.process on one drawing (its default settings; output straight into
    out_root/<drawing name>/). -> (name, out folder, stats lines, seconds, error)."""
    t0 = time.perf_counter()
    name = Path(path).stem
    try:
        sys.path.insert(0, str(ROOT / "portrait"))
        import drawing_to_strokes as M
        M.OUTPUT_MODE = "overwrite"                   # one folder per candidate inside this run's folder
        M.RUN_TAG = ""                                # trace/<candidate> exactly (live_demo finds it by that name)
        M.PAPER = paper
        M.TARGET_MIN = target_min                     # "config" = config.yaml, None = no limit, a number = cap
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            out = M.process(Path(path), Path(out_root))
        (Path(out) / "trace_log.txt").write_text(log.getvalue())
        stats = (Path(out) / "stats.txt").read_text().splitlines()
        return name, str(out), stats, round(time.perf_counter() - t0, 1), None
    except Exception:
        return name, None, [], round(time.perf_counter() - t0, 1), traceback.format_exc()


def parse_stats(stats):
    """-> (min before fitting, final strokes, final min) from drawing_to_strokes' stats.txt."""
    before = final_n = final_min = None
    for s in stats:
        if s.startswith("before fitting:"):
            before = float(s.split(",")[1].split("min")[0])
        elif s.startswith("final:"):
            final_n = int(s.split()[1])
            final_min = float(s.split("estimate ")[-1].split(" min")[0])
    return before, final_n, final_min


# ---------------------------------------------------------------- 3 sheet
def fit(img, w, h):
    if img is None:
        return np.full((h, w, 3), 235, np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    k = min(w / img.shape[1], h / img.shape[0])
    g = cv2.resize(img, (max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), 255, np.uint8)
    y, x = (h - g.shape[0]) // 2, (w - g.shape[1]) // 2
    out[y:y + g.shape[0], x:x + g.shape[1]] = g
    return out


def text(lines, w, h=64, scale=0.5):
    img = np.full((h, w, 3), 255, np.uint8)
    for i, ln in enumerate(lines):
        cv2.putText(img, ln, (8, 20 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def upright_photo(path):
    """Photo as BGR, turned by its EXIF orientation (phone photos are stored sideways; cv2.imread ignores it)."""
    from PIL import Image, ImageOps
    try:
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    except (OSError, ValueError):
        return None
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def sheet(photo, style_ref, cands, out_png):
    """cands: [(label, drawing path, trace folder or None, stats lines)]."""
    sys.path.insert(0, str(ROOT / "portrait"))
    import drawing_to_strokes as M
    first = cv2.imread(str(cands[0][1])) if cands else None
    CW, CH = (540, 360) if first is not None and first.shape[1] > first.shape[0] else (360, 540)   # landscape cells
    cols = []
    for label, drawing, tdir, stats in cands:
        before, n, final = parse_stats(stats)
        prev = M.view_crop(cv2.imread(str(Path(tdir) / "preview.png"))) if tdir else None   # already upright
        trimmed = (1 - final / before) * 100 if before and final is not None else None
        lines = [label,
                 f"before fitting {before:.1f} min" if before is not None else "not traced",
                 f"final {n} strokes, {final:.1f} min, trimmed {trimmed:.0f} %" if trimmed is not None else ""]
        cols.append(np.vstack([fit(cv2.imread(str(drawing)), CW, CH), text(lines, CW, 70), fit(prev, CW, CH)]))
    gap = lambda h_: np.full((h_, 12, 3), 200, np.uint8)
    body = cols[0]
    for c in cols[1:]:
        body = np.hstack([body, gap(c.shape[0]), c])
    ref = cv2.imread(str(style_ref)) if style_ref and Path(style_ref).is_file() else None
    top = fit(upright_photo(photo), CW, CH)
    if ref is not None:
        top = np.hstack([top, gap(CH), fit(ref, CW, CH)])
    top = np.vstack([text(["photo  |  style reference (STYLE_REF)" if ref is not None else "photo"], top.shape[1], 30), top])
    W_ = max(body.shape[1], top.shape[1])
    pad = lambda im: np.hstack([im, np.full((im.shape[0], W_ - im.shape[1], 3), 255, np.uint8)])
    cv2.imwrite(str(out_png), np.vstack([pad(top), np.full((14, W_, 3), 200, np.uint8), pad(body)]))


# ---------------------------------------------------------------- main
def main():
    t_all = time.perf_counter()
    photo = rel(sys.argv[1] if len(sys.argv) > 1 else PHOTO)
    style_ref = rel(STYLE_REF)
    for p in [photo, style_ref] + ([rel(PROMPT_FILE)] if SOURCE == "api" else []):
        if not p.exists():
            raise SystemExit(f"not found: {p}")
    run = rel(OUT_DIR) / photo.stem / f"{datetime.now():%Y%m%d_%H%M%S}"
    run.mkdir(parents=True, exist_ok=True)
    prompt = rel(PROMPT_FILE).read_text()
    cleanup_prompt = rel(CLEANUP_FILE).read_text() if CLEANUP else None
    log = {"photo": str(photo), "style_ref": str(style_ref), "source": SOURCE, "model": MODEL,
           "n_candidates": N_CANDIDATES, "target_min": TARGET_MIN, "paper": PAPER, "quality": QUALITY, "size": SIZE, "cleanup": CLEANUP,
           "prompt_file": PROMPT_FILE, "prompt": prompt, "cleanup_file": CLEANUP_FILE, "cleanup_prompt": cleanup_prompt,
           "price_per_1m_tokens_usd": PRICE_PER_M, "calls": [], "timings_s": {}}
    try:
        sys.path[:0] = [str(ROOT), str(ROOT / "portrait")]
        from robot.kinematics import PAPER_LONG as CL, PAPER_SHORT as CS
        import drawing_to_strokes as M
        pl, ps, _ = M.PAPERS[PAPER]
        if abs(CL - pl) > 0.5 or abs(CS - ps) > 0.5:
            print(f"NOTE: PAPER = {PAPER!r} ({pl:g} x {ps:g} mm) but config.yaml paper is {CL:g} x {CS:g}: change "
                  f"config paper long_mm / short_mm to the sheet on the table before run_drawing")
    except KeyError:
        raise SystemExit(f"PAPER = {PAPER!r}: use 'letter' or 'canvas'")
    except ImportError:
        pass
    print(f"paper: {PAPER}")
    tm = M.config_target_min() if TARGET_MIN == "config" else TARGET_MIN
    print(f"run folder: {run}; drawing time cap: " + ("none (nothing trimmed)" if tm is None else f"{tm:g} min")
          + (" (config.yaml portrait.target_min)" if TARGET_MIN == "config" else " (ai_portrait TARGET_MIN)"))
    cands = []                                        # (label, drawing path)

    # 1 generate
    t0 = time.perf_counter()
    if SOURCE == "api":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise SystemExit("OPENAI_API_KEY is not set: export OPENAI_API_KEY=... in the shell (or the VS Code "
                             "environment) that runs this script. The key is never written in code.")
        from openai import OpenAI
        client = OpenAI()
        up = prepare_photo(photo, run / "photo_upload.png")
        print(f"model: {MODEL}, quality {QUALITY}, size {SIZE}, {N_CANDIDATES} parallel call(s); inputs: "
              f"1 {up.name} (photo), 2 {style_ref.name} (style)")
        recs = run_parallel(client, [(f"candidate_{k}", [up, style_ref], prompt, run / f"candidate_{k}.png")
                                     for k in range(1, N_CANDIDATES + 1)])
        log["calls"] += recs
        cands += [(r["name"], Path(r["out"])) for r in recs if r["ok"]]
    elif SOURCE == "file":
        if not DRAWING_FILES:
            raise SystemExit('SOURCE = "file" needs DRAWING_FILES')
        for k, f in enumerate(DRAWING_FILES, 1):
            src = rel(f)
            dst = run / f"candidate_{k}.png"
            cv2.imwrite(str(dst), cv2.imread(str(src)))
            cands.append((f"candidate_{k} ({src.name})", dst))
        print(f"SOURCE = file: {len(cands)} drawing(s), no API calls")
    else:
        raise SystemExit(f'SOURCE {SOURCE!r}: use "api" or "file"')
    log["timings_s"]["generate"] = round(time.perf_counter() - t0, 1)
    print(f"generate: {log['timings_s']['generate']:.1f} s, {len(cands)} candidate(s)")

    # 1b cleanup
    if CLEANUP and cands:
        t0 = time.perf_counter()
        if SOURCE != "api":
            from openai import OpenAI
            if not os.environ.get("OPENAI_API_KEY"):
                raise SystemExit("CLEANUP needs OPENAI_API_KEY")
            client = OpenAI()
        recs = run_parallel(client, [(f"{Path(p).stem}_clean", [p], cleanup_prompt, run / f"{Path(p).stem}_clean.png")
                                     for _, p in cands])
        log["calls"] += recs
        cands += [(r["name"], Path(r["out"])) for r in recs if r["ok"]]
        log["timings_s"]["cleanup"] = round(time.perf_counter() - t0, 1)
        print(f"cleanup: {log['timings_s']['cleanup']:.1f} s")
    if not cands:
        (run / "settings.json").write_text(json.dumps(log, indent=1, default=str))
        raise SystemExit("no candidates (every call failed); see settings.json")

    # 2 trace
    t0 = time.perf_counter()
    traced = {}
    with ProcessPoolExecutor(max_workers=min(TRACE_WORKERS, len(cands))) as ex:
        for name, out, stats, secs, err in ex.map(trace_one, [str(p) for _, p in cands], [str(run / "trace")] * len(cands),
                                                  [TARGET_MIN] * len(cands), [PAPER] * len(cands)):
            traced[name] = (out, stats)
            print(f"  [{stamp()}] traced {name} in {secs:.1f} s" + (f": FAILED\n{err}" if err else ""), flush=True)
            if err:
                log.setdefault("trace_errors", {})[name] = err
    log["timings_s"]["trace"] = round(time.perf_counter() - t0, 1)
    print(f"trace: {log['timings_s']['trace']:.1f} s")

    # 3 sheet + table
    rows = []
    for label, p in cands:
        out, stats = traced.get(Path(p).stem, (None, []))
        rows.append((label, p, out, stats))
    sheet(photo, style_ref, rows, run / "comparison.png")
    table = []
    for label, p, out, stats in rows:
        before, n, final = parse_stats(stats)
        trimmed = (1 - final / before) * 100 if before and final is not None else None
        table.append((trimmed if trimmed is not None else 1e9, label, before, n, final, out))
    table.sort(key=lambda r: r[0])
    print(f"\n{'candidate':28} {'before fit (min)':>16} {'final strokes':>13} {'final (min)':>11} {'trimmed':>8}")
    for trimmed, label, before, n, final, out in table:
        print(f"{label:28} {before if before is not None else float('nan'):16.1f} "
              f"{n if n is not None else -1:13d} {final if final is not None else float('nan'):11.1f} "
              + (f"{trimmed:7.0f}%" if trimmed < 1e9 else "     --"))
    log["results"] = [{"candidate": label, "before_fit_min": before, "final_strokes": n, "final_min": final,
                       "trimmed_pct": None if t >= 1e9 else round(t, 1), "trace_dir": out}
                      for t, label, before, n, final, out in table]
    costs = [r.get("cost_usd") for r in log["calls"] if r.get("cost_usd") is not None]
    log["total_cost_usd"] = round(sum(costs), 4) if costs else None
    fails = [r for r in log["calls"] if not r["ok"]]
    log["timings_s"]["total"] = round(time.perf_counter() - t_all, 1)
    (run / "settings.json").write_text(json.dumps(log, indent=1, default=str))
    print("\ntimings: " + ", ".join(f"{k} {v:.1f} s" for k, v in log["timings_s"].items()))
    if SOURCE == "api" or CLEANUP:
        print(f"API: {len(log['calls'])} call(s), {len(fails)} failed"
              + (f", estimated cost ${log['total_cost_usd']:.3f}" if costs else "")
              + "".join(f"\n  {r['name']}: {r['error']}" for r in fails))
    print(f"comparison sheet: {run / 'comparison.png'}")
    return run


if __name__ == "__main__":
    main()

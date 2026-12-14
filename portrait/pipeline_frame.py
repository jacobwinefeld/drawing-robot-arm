"""1920 x 1080 presentation frame: photo | AI line art | robot stroke plan, same height, top-aligned, labelled.

Equal gaps between panels and at the left / right edges; the panels + labels block is centered vertically, so the
space above the panels equals the space below the labels. Photo shown upright (EXIF rotation applied).
The stroke plan is rendered at exactly the panel height (stroke_plan_clean.render), not downscaled, and saved as
<RUN>/stroke_plan_clean.png too. Each label: title line, then smaller grey subtitle line(s).

Run: python3 portrait/pipeline_frame.py <photo> <AI drawing> <trace run folder>
   -> <RUN>/pipeline_frame.png, <RUN>/stroke_plan_clean.png, and the
build-up frames <RUN>/pipeline_frame_1.png (panel 1 only), _2.png (panels 1-2), every element at the same pixels.
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

import stroke_plan_clean as SP

if len(sys.argv) != 4:
    raise SystemExit("usage: python3 portrait/pipeline_frame.py <photo> <AI drawing> <trace run folder>")
PHOTO, DRAWING, RUN = (Path(a) for a in sys.argv[1:4])
LABELS = [("Photo", ["Input"]),                       # (title, subtitle lines)
          ("AI line drawing", ["Simplified for a single pen"]),
          ("Robot stroke plan", ["Face-aware tracing and cleanup,", "time fitting, stroke ordering"])]
W, H = 1920, 1080
GAP = 36                                   # px between panels and at the left / right edges
LABEL_GAP = 28                             # px from a panel's bottom to its title's top
FONT = "/System/Library/Fonts/Helvetica.ttc"
TITLE_PX, TITLE_COL = 58, "#333333"
SUB_PX, SUB_COL = round(0.6 * TITLE_PX), "#777777"
LINE_GAP = 10                              # px between a title's bottom and its subtitle's top
SUB_LEAD = 6                               # px between subtitle lines

photo = ImageOps.exif_transpose(Image.open(PHOTO)).convert("RGB")
drawing = Image.open(DRAWING).convert("RGB")
strokes = SP.load(RUN)
ratios = [photo.width / photo.height, drawing.width / drawing.height, SP.aspect(strokes)]
ph = round((W - GAP * 4) / sum(ratios))   # common panel height
plan_png = RUN / "stroke_plan_clean.png"
SP.render(strokes, ph, plan_png)           # drawn at the panel height: no rescaling
imgs = [photo.resize((round(photo.width * ph / photo.height), ph), Image.LANCZOS),
        drawing.resize((round(drawing.width * ph / drawing.height), ph), Image.LANCZOS),
        Image.open(plan_png).convert("RGB")]
assert imgs[2].height == ph

title_f, sub_f = ImageFont.truetype(FONT, TITLE_PX), ImageFont.truetype(FONT, SUB_PX)
d0 = ImageDraw.Draw(Image.new("RGB", (1, 1)))
title_h = d0.textbbox((0, 0), "Ag", font=title_f, anchor="lt")[3]     # same for every label: rows stay aligned
sub_h = d0.textbbox((0, 0), "Ag", font=sub_f, anchor="lt")[3]
n_sub = max(len(s) for _, s in LABELS)
block = ph + LABEL_GAP + title_h + LINE_GAP + n_sub * sub_h + (n_sub - 1) * SUB_LEAD
top = (H - block) // 2                     # same space above the panels and below the subtitles
gap = (W - sum(i.width for i in imgs)) / (len(imgs) + 1)   # absorbs rounding: gaps stay equal

frame = Image.new("RGB", (W, H), "white")
draw = ImageDraw.Draw(frame)
x = gap
y_title = top + ph + LABEL_GAP
y_sub = y_title + title_h + LINE_GAP
for n, (img, (title, sub)) in enumerate(zip(imgs, LABELS), 1):
    frame.paste(img, (round(x), top))
    cx = round(x) + img.width / 2
    draw.text((cx, y_title), title, font=title_f, fill=TITLE_COL, anchor="mt")
    for k, line in enumerate(sub):         # first subtitle lines all on one row
        draw.text((cx, y_sub + k * (sub_h + SUB_LEAD)), line, font=sub_f, fill=SUB_COL, anchor="mt")
        assert draw.textlength(line, font=sub_f) <= img.width, f"subtitle wider than its panel: {line}"
    x += img.width + gap
    if n < len(imgs):                      # build-up frames: panels 1..n, the rest blank, same positions
        frame.save(RUN / f"pipeline_frame_{n}.png")
out = RUN / "pipeline_frame.png"
frame.save(out)
print(f"panel height {ph}px, widths {[i.width for i in imgs]}, gap {gap:.1f}px, top {top}px, "
      f"bottom {H - top - block}px -> {out}")

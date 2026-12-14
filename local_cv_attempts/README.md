# Local CV attempts (not used in the final pipeline)

`photo_to_strokes.py` is the first version of the photo → strokes step. It was explored and then replaced by
the AI line-art step (`portrait/ai_portrait.py` → `portrait/drawing_to_strokes.py`). It runs fully locally and
deterministically:

1. **MediaPipe Face Landmarker** (478 points, irises included) finds the face and crops head and shoulders.
2. **Features from landmarks:** centripetal Catmull-Rom splines through the landmark sets draw the eyes, irises,
   brows, nose, lips and jaw.
3. **Image lines:** hair, clothing and outlines come from either **Canny** edges or the
   [Informative Drawings](https://github.com/carolineec/informative-drawings) line-art model (`LINE_SOURCE`,
   loaded through `controlnet_aux`'s `LineartDetector`). A **MediaPipe selfie segmenter** masks out the background.
4. Cleanup, time fitting, nearest-neighbour + 2-opt ordering and placement on the paper. These ideas were carried
   over into `drawing_to_strokes.py`.

**Why it was replaced:**
- The spline features came out generic: landmark-driven eyes, noses and mouths looked nearly the same on every face.
- Canny handled hair and clothing well, but on the face it couldn't tell shadows and skin creases from real features.
- The line-art model, and [QMUPD](https://github.com/yiranran/QMUPD) (also tried, not included here), kept
  shading, texture and varying line widths that a single 0.5 mm pen can't reproduce, and their likeness was
  inconsistent.

Extra dependencies: `pip install -r local_cv_attempts/requirements.txt`. The MediaPipe models and the line-art
weights download to `models/` on first use (not committed).

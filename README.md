# Drawing robot arm

A 4-DoF servo arm that turns a headshot photo into a single-pen line portrait: AI line art, face-aware stroke
tracing with a time budget, and a 62 Hz host-side control loop with feedforward and integral compensation.

![Photo, AI line drawing and the robot's stroke plan](docs/images/pipeline_frame.png)

[**Watch it draw (30 s)**](https://jacobwinefeld.github.io/drawing-arm.html)

## Hardware

A 4R arm (base yaw, shoulder, elbow, wrist pitch) with 180 mm upper arm and forearm, driven by five Dynamixel
MX-28AR servos: the shoulder uses two servos (IDs 2 and 3, ID 3 in reverse mode) that always receive the same goal.
The host talks to the bus through a U2D2 adapter (Protocol 2.0, 1 Mbps). The mechanical design (CAD, flexure pen
mount, bearing) is on the [project page](https://jacobwinefeld.github.io/drawing-arm.html).

## Pipeline

| Stage | Files | What it does |
|---|---|---|
| Photo → line art | `portrait/ai_portrait.py`, `portrait/prompts/` | OpenAI Images edit endpoint |
| Line art → strokes | `portrait/drawing_to_strokes.py` | Tracing, cleanup, time fitting, ordering |
| Stroke timing | `planner/timing.py`, `planner/rotate_start.py` | Velocity profiles, closed-stroke starts |
| Execution | `run_drawing.py`, `robot/draw.py` | Streaming loop, pen up/down, hops, logging |
| Kinematics | `robot/kinematics.py` | Modified-DH FK, closed-form IK, paper frame, surface model |
| Servo I/O | `robot/driver.py`, `robot/compensation.py`, `robot/params.py` | Sync read/write, compensation, settings |
| Demo | `live_demo.py` | Photo → 3 candidates → pick one → draw |

**1. Photo → line art** (`ai_portrait.py`). The photo (EXIF-rotated, ≤1536 px) and a style-reference drawing go
to the Images edit endpoint with the prompt in `prompts/line_portrait_ref.txt`. The prompt is written for a
single 0.5 mm pen: black lines only, no shading, even line weight, continuous outlines, and hard caps on
wrinkles. Generation is non-deterministic, so N candidates run in parallel (3 in `live_demo.py`). Each one is
traced, and a comparison sheet shows the drawing, its traced preview and its estimated time side by side.

**2. Line art → strokes** (`drawing_to_strokes.py`). All analysis runs at a fixed reference scale, so the
thresholds behave the same for any final size.

- **Binarize and fills.** Otsu threshold. Ink more than 1.6 mm from the nearest white pixel is a solid fill. Pupils are rebuilt
  as exact circles: the MediaPipe iris landmark, refined on the drawn iris edge and cut by the lids, filled with
  an inward spiral at 0.3 mm pitch that detours around one shared highlight.
- **Skeleton tracing.** `skimage.morphology.skeletonize` down to a 1-px centerline, then traced into polylines
  that run straight through junctions.
- **Cleanup.** End joining (by distance and angle; hair joins at any angle), removal of short strokes and dense
  texture, and contour bridging. Then a corner-preserving smoothing pass: turns over 60° within 1.5 mm stay
  sharp, and each section between them becomes a smoothing spline held within 0.04 mm RMS of the traced line,
  resampled at 0.5 mm.
- **MediaPipe feature protection.** The Face Landmarker runs on the (blurred) drawing. Its landmarks give a face
  oval, a feature zone (eyes, brows, nose, mouth) and region labels (`face` / `hair` / `clothing` / `fill`,
  saved to `strokes_labels.json`). Feature strokes, glasses, ears, the head outline and neck lines are never
  removed. Face strokes with a mirror twin across the face are kept or removed together.
- **Importance scoring and time fitting.** Each stroke's score is
  `region weight × sqrt(min(length, 40 mm)) × line-width factor`. The region weights are face 1.6, clothing 0.9,
  hair 0.75, and hair along the head silhouette ×2. The line-width factor makes bolder drawn lines count for
  more. The lowest-scoring strokes are removed in batches until the planned time, from the same planner
  `run_drawing.py` executes (`run_drawing.plan_file`, no hardware), fits `TARGET_MIN`. Removals that would leave
  hair floating are skipped.
- **Ordering** (a TSP on stroke endpoints, strokes reversible). Groups go face → hair → clothing. Inside each
  group: nearest neighbor from where the previous group ended, then 2-opt (segment reversal, stroke flips
  included) and or-opt (moving runs of 1 to 3 strokes), repeated until neither improves.
- **Placement.** Rotated 90° so the head points to the robot's left, then fitted to the sheet's drawing box.
  Output: `strokes.json` (paper mm) plus previews.

![The same drawing traced without a time limit (8 min) and trimmed to 5 min](docs/images/trim-8min-vs-5min.png)

**3. Stroke timing** (`planner/timing.py`). Each stroke gets a time law along its arc length:

- A trapezoidal speed profile (`SPEED`, `ACCEL`).
- A curvature limit of `v ≤ sqrt(LAT_ACCEL · R)`.
- At corners, a junction-deviation speed cap (`CORNER_DEV_MM`), with full stops only above `STOP_DEG`.
- A lead-in (`LEAD_IN_MM`, descending `LEAD_DZ`) and a lead-out (`LEAD_OUT_MM`), so the pen lands and lifts while
  already moving.

Speeds depend on region through `LABEL_OVERRIDES` in `run_drawing.py`: 12 mm/s for pupil fills, 18 mm/s for face
and clothing, and 24 mm/s for hair. Separately, `planner/rotate_start.py` moves the start of each closed stroke
to a point where every joint is already moving, away from corners. This avoids a stiction blob at the seam.

## Control

![Control architecture](docs/images/controls-block-diagram.png)

**Loop.** `robot/draw.py` streams goals at a fixed loop. The rate is capped by `MAX_LOOP_HZ` (100) and runs at
about 62.5 Hz in practice, limited by the bus round trip. Each iteration:

1. Evaluate the trajectory at time *t*. While drawing, that is a paper-frame point.
2. Solve closed-form IK for a vertical pen at `surface_z(X, Y) + height`.
3. Take the commanded joint velocity as a central difference of the trajectory.
4. Add the compensation offset.
5. Write all goals in one `GroupSyncWrite` (ID 3 gets the shoulder goal).
6. Read position, velocity, load and PWM of all five servos in one `GroupSyncRead`.

Measured angles are used for compensation and logging only. Goals are always interpolated from the last
*commanded* pose, never from a measurement. Every row is logged to `data/*.csv`, and `robot/accuracy.py`
summarizes tracking error per joint and along and across the path.

**Cartesian vs joint interpolation.**
- Strokes, leads, descents and lifts are straight lines in the paper frame with IK at every loop.
- Travel between strokes is also Cartesian: a straight line at `HOVER` (2 mm) at `TRAVEL_SPEED`. Between nearby
  strokes (≤ 8 mm, `HOP_*` in `run_drawing.py`) it is a short 1.5 mm arc hop that never goes up to hover.
- Large setup moves (approach, park, camera pose) are joint-space interpolations over `MOVE_TIME`. Unpark and
  park can be Cartesian, combined or staged (`UNPARK_MODE`), each clearance-checked before torque comes on.

**Compensation** (`robot/compensation.py`). The MX-28 runs P-only position control with no torque mode. All
compensation is therefore added as a goal offset, converted from % PWM to ticks with that joint's P gain
(`ticks = pct / (0.113 · P / 128)`):

```
ff_fric = friction · tanh(v_cmd / v0)           Coulomb friction feedforward   (USE_FF_FRIC)
ff_vel  = kv · v_cmd                            velocity / back-EMF feedforward (USE_FF_VEL)
I      += ki · (cmd − meas) · dt                host-side integrator           (USE_I)
offset  = ff_fric + ff_vel + I
```

- **Friction fade.** The friction term fades to zero at each joint's planned velocity reversals and recovers
  over `FRIC_FADE_S` (`USE_FRIC_FADE`, scaled by `FRIC_SCALE`), so it doesn't kick at direction changes.
- **Integrator.** Gain `ki_per_s` 5 /s, clamped to ±30 ticks, frozen inside a 1-tick deadband. It removes the
  gravity sag the P loop leaves.
- **Coefficients.** Per joint in `config.yaml` (`friction_pct`, `kv_pct_per_dps`), from sweep and hold tests at
  several reach positions.
- **Gains.** Position P gain is 2400 on yaw, shoulder and elbow (raised from 850), and 850 on the wrist. D and I
  gains are 0, and the servo's own I is always forced to 0. The PWM limit is 50%.

On a full portrait (28,800 pen-down samples), RMS joint error was 0.83 to 0.95 encoder ticks (about 0.08°) on
every joint, with a 99th percentile of 2 to 3 ticks.

![Test shapes at P gains 1200, 1600, 2400 and 3200 (2400 used)](docs/images/p-gain-comparison.png)

**Calibration.**
- `sign_check.py` sets each joint's sign from a hand move.
- **Grid calibration.** `record_points.py` records joint ticks with torque off while the pen is placed by hand
  on 35 printed crosshairs. `fit_calibration.py` then runs a `scipy.optimize.least_squares` fit for the yaw,
  shoulder and elbow zero offsets and the paper position (`near_edge_x`, `left_edge_y`, `Z`). The fit uses the
  XY residual plus a Z residual against one fitted paper height. Link lengths can optionally be fitted too.
- **Touch-off.** `touch_off.py` lowers the pen in coarse and then fine steps at a grid of points until you
  confirm contact. It then fits a plane and a quadratic `z = a + bX + cY + dX² + eY² + fXY`, written to
  `paper.surface` in `config.yaml`. Every commanded height is relative to that surface, which absorbs link
  flex the encoders can't see.
- **Checks.** `robot/workspace.py` checks IK and joint limits over the whole sheet. `live_fk.py` shows the FK
  tip live with torque off.

![Grid calibration with 35 printed crosshairs](docs/images/grid-calibration.png)

## Running it

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...            # read from the environment only; never stored in the repo
```

The MediaPipe face model downloads to `models/` on first use. `ai_portrait.py` also needs a style-reference line
drawing at `portrait/style_ref.png` (any drawing in the style you want; the prompt refers to it as image 2).

**Photo → strokes** (no hardware needed):

```bash
python3 portrait/ai_portrait.py path/to/photo.jpg
#   -> portrait/ai_runs/<photo>/<timestamp>/candidate_k.png, trace/candidate_k/strokes.json, comparison.png
python3 portrait/drawing_to_strokes.py path/to/drawing.png      # trace an existing drawing only
```

**Draw** (needs the arm on the U2D2; set `serial.port` in `config.yaml` to your adapter):

```bash
python3 run_drawing.py portrait/ai_runs/<photo>/<timestamp>/trace/candidate_1/strokes.json
```

Set `DRY_RUN = True` in `run_drawing.py` to check limits and estimate the time without torque or motion.
`live_demo.py` runs the whole chain: photo → 3 candidates → pick one in a popup → draw. All settings are
constants at the top of each script, and motion parameters live in `config.yaml` under `params`.

## `local_cv_attempts/`

![Local CV attempt: landmarks, spline features, Canny edges and the combined output](docs/images/local-cv-comparison.png)

This folder holds the first, fully local photo → strokes pipeline (`photo_to_strokes.py`). It used MediaPipe
face landmarks with Catmull-Rom splines for the features, plus Canny edges or the Informative Drawings line-art
model for hair and clothing. It was replaced by the AI line-art step for three reasons:

- The spline features looked nearly the same on every face.
- Canny couldn't tell shadows and creases from features.
- The learned line-art models kept shading and varying line widths that a single pen can't draw.

See its [README](local_cv_attempts/README.md).

## Acknowledgments

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) (Face Landmarker),
  [OpenCV](https://opencv.org), [scikit-image](https://scikit-image.org), and the
  [OpenAI image API](https://platform.openai.com/docs/guides/image-generation).
- Explored but not used in the final pipeline: [QMUPD](https://github.com/yiranran/QMUPD) and the
  [Informative Drawings](https://github.com/carolineec/informative-drawings) line-art model.
- Built for UCLA MAE 263A (graduate robotic kinematics), Fall 2026.
  [Project page](https://jacobwinefeld.github.io/drawing-arm.html).

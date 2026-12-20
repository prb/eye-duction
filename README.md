# eye-duction

> [!IMPORTANT]
> **Not a medical device:** The author is not a doctor or medical professional, and this software is not a medical device. It is an experimental tool for personal tracking only and is not intended for diagnosis, treatment, or clinical decision-making. Always consult a qualified medical or eye-care professional with any questions about eye movement or vision.

Track right- or left-eye horizontal abduction (duction) over time from daily selfie photos (`--eye {right,left}`, default `right`), producing a chronologically ordered time series on a **0.0 to 4.0** scale:

- **`0.0`** — iris fully buried at the eye's outer corner (lateral canthus)
- **`4.0`** — eye pointing straight forward

![Example sideways-mode verification overlays: a right eye with a visible gap (1.39) and a left eye with no gap detected (0.00)](docs/example_sideways_overlay.png)

*Sideways-mode verification overlays (`--mode sideways`), both eyes in one sitting: green circle marks the fitted oblique iris boundary, yellow marks the pupil, orange equator rays measure visible lateral sclera (`1.39` / `1.2 mm` for the right eye; `0.00` for the left eye, where no ray finds a sclera band), and the banner reports detected head pose. A `0.00` means no gap was detected. A thin, dim one can still be missed ([#48](https://github.com/prb/eye-duction/issues/48)), so check the overlay before reading it as full abduction.*

![Example sideways-mode duction timeline with Gaussian Process trend and companion head-pose panel](docs/example_timeline.png)

*Example sideways timeline (`--mode sideways --trend-model auto`): daily means with min–max whiskers, individual shots colored by head yaw (steep turns `>40°` ringed in red), GP smooth trend with 68%/95% CI cones, and the companion head-pose panel showing the `20–40°` target yaw band and skipped shots as hollow markers. These data show a plateau, so no recovery curve or projected date is drawn. The `0.00` on Dec 17 is a known missed gap (#48).*

## How It Works

Each photo is processed through a hybrid computer-vision pipeline:

1. **Capture timestamp extraction:** Reads `DateTimeOriginal` (including timezone offset and sub-second precision) from embedded EXIF or XMP metadata across PNG, JPEG, and HEIC photos. When metadata is absent, it reads the date and time from macOS Photo Booth file names (`Photo on 12-8-26 at 2.15 PM #2.jpg`, local time, minute precision, `#N` keeping same-minute shots in order) and otherwise falls back to file modification time, which copying can reset. The CSV's `timestamp_source` column records which source was used (`exif`, `xmp`, `filename`, or `mtime`).
2. **Coarse eye localization:** Uses MediaPipe `FaceLandmarker` (with automatic border-padding fallbacks for tightly cropped close-up selfies) to locate the measured anatomical eye (`--eye right` or `--eye left`).
3. **Specular highlight inpainting:** Removes corneal light reflections (e.g. overhead bathroom vanity lights) so catchlights do not distort pupil or iris detection.
4. **Pixel-level refinement:**
   - **Pupil center:** Scores dark, high-contrast blobs inside the eye opening (supporting both circular and horizontally foreshortened elliptical pupils at extreme gaze).
   - **Iris boundary:** Runs a Daugman-style radial gradient search on the red channel across medial and lateral arcs independently.
   - **Eye corners (canthi):** Refines the lateral ($L$) and medial ($M$) canthi via relative-luminance CIELAB fissure segmentation against local cheek skin color.
5. **Axial pupil scoring:** Defines a scale- and roll-invariant eye axis running from the lateral canthus $L$ (position `0%`) to the medial canthus $M$ (position `100%`), projects the pupil center onto $\overrightarrow{LM}$ at normalized position $p / W$, and linearly maps $p / W$ from the calibrated `0.0` anchor to the `4.0` anchor.

Tracking the pupil center along the axial line avoids iris-foreshortening noise and retains full resolution all the way down to `0.0`, even after visible lateral conjunctiva drops to zero. Visible lateral sclera/conjunctiva width is also recorded in the CSV as a secondary diagnostic.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```bash
uv sync --extra dev
```

On first run, if `models/face_landmarker.task` is not already present, the MediaPipe face landmarker model (~3.7 MB) is automatically downloaded to `~/.cache/eye-duction/face_landmarker.task`.

## Usage

Place daily selfie images in `images/` (gitignored) and run:

```bash
uv run eye-duction images --plot output/timeline.png
```

To try the pipeline immediately on the bundled sanitized example images in `tests/fixtures/` (calibrating from `STRAIGHT.png` and `OTHER_EYE.png`, excluding those calibration references from the series, and measuring `IMG_5100.png` with a single-point timeline and verification overlay):

```bash
uv run eye-duction tests/fixtures --reference-dir tests/fixtures --plot output/timeline.png
```

This writes:

- `output/measurements.csv` — chronological time series (`timestamp`, `score`, `score_raw`, `pupil_rel_pos`, `conjunctiva_score`, `lateral_sclera_px`, `eye_width_px`, `iris_radius_px`, `head_yaw_deg`, `head_pitch_deg`, `head_roll_deg`, `full_face`, `mode`, `eye`, `conjunctiva_gap_mm`, `conjunctiva_rays_found` / `conjunctiva_rays_total`, refinement flags). The CSV keeps extra decimal places for downstream calculations; they do not imply sub-pixel precision. In `sideways` mode the ray counts record how many of the equator rays found a band of visible lateral conjunctiva. With fewer than three, the score is `0.00` and `check_by_eye` is `true`: the iris may be fully buried, which is the best result, or a thin strip of white may have been missed. The tool cannot tell which, so it keeps the score and asks you to look at the photo. The chart shows these as open markers.
- `output/overlays/<name>_overlay.png` — zoomed eye crops with a calibrated **`0`–`4` ruler** along the eye axis (in `axial` mode) or the measured orange equator-ray conjunctiva wedge and estimated mm readout (in `sideways` mode), plus detected head pose for quick visual verification
- `output/timeline.png` — optional calendar-axis time-series chart when `--plot` is provided. Multiple photos from the same calendar day (using each photo's own timezone offset — EXIF/XMP capture offset when embedded, or local machine timezone for Photo Booth names and mtimes — and keeping late-night sittings within 2 hours across midnight together) are automatically aggregated (`--daily-stat {mean,median,best2}`, default `mean`; `--no-daily` to disable) so multi-shot sittings get equal day weight and honest degrees of freedom in the OLS linear trend line, nested 68%/95% confidence cones (`--forecast-days`, default `5`), $R^2$, and projected `0.0` date with confidence interval (individual shots and min–max whiskers are shown alongside the daily points; optional `--trend-window DAYS`, applied to raw capture timestamps before grouping, or `--no-trend`). With `--daily-stat best2`, each sitting is capped to its first 3 usable shots (by capture time) and averages the two lowest within ±5° of their median yaw; days with fewer than 2 matching shots or a >0.5 gap between the two lowest are marked unconfirmed (drawn hollow) and down-weighted in the GP smoother via higher per-day noise (the BIC-gated phase/recovery fit still weights all days equally for now). Because a 3-shot cap still leaves a small order-statistic difference vs. 1–2 shot days, `best2` works best when sittings have a similar shot count each day (aim for 3). `measurements.csv` always retains every photo as its own row.

### Measurement Modes

- **`--mode axial` (default):** Frontal full-face mode that projects the pupil center onto the lateral-to-medial canthus axis $\overrightarrow{LM}$ (`0.0` = `OTHER_EYE`, `4.0` = `STRAIGHT`). Use `--max-yaw` to exclude shots where your head turned off-axis.

  ![Example axial-mode verification overlay showing the detected canthi, pupil, iris, and calibrated 0-4 ruler](docs/example_overlay.png)

  *Axial-mode verification overlay: blue and magenta dots mark the lateral and medial canthi, the white axis connects them, the yellow ruler marks the calibrated `0`–`4` range, and the red drop-line projects the pupil center onto the ruler.*
- **`--mode sideways`:** Oblique maximal-gaze mode (analogous to the clinical Kestenbaum limbus test) for photos where you turn your head ~30–35° away from the measured eye and look as far as you can toward the measured eye's side. It gates shots on head pose (`--min-yaw`, default `20°`; `--max-pitch`, default `15°`; pass `0` to disable either; add `--max-yaw` to also leave out steep turns, which is off by default) so wrong-way, straight-on, and overly pitched photos stay in `measurements.csv` as `status=skipped` with an explicit reason instead of polluting the series. Accepted shots fit an oblique-tolerant iris circle (up to `0.36 * W`), white-balance the eye ROI against the medial sclera, and measure visible lateral conjunctiva along 9 equator rays using Two-Valley topology, ending each ray at the lid crease (a dip with warmer, skin-like tissue beyond it). Dividing by the face-on iris diameter `2r` cancels distance and oblique eye-width foreshortening, giving an estimated millimeter readout (`11.7 * gap / (2r)`) and a `0.0`–`4.0` score anchored at `0 mm` (`0.0`) and your `STRAIGHT.*` reference (`4.0`). By default, sideways timeline charts also include a shared-axis head-pose panel beneath the score panel (`--no-pose-panel` to disable) showing yaw, pitch, the 20–40° target yaw band, and skipped photos as hollow markers. Shots turned further than 40° are ringed in red on the timeline.

See [How we think about measurement](docs/measurement.md) for how far to trust a score, how big a change has to be, and what published methods do.

### Trend & Recovery Models

Pass `--trend-model` to choose how the timeline curve and recovery projection are fitted. Plotted confidence bands and projected-date intervals reflect only the scatter of the plotted scores (GP bands also add pooled within-day variance, which is only an approximation for `median` and `best2`; `auto` adds it to the bands only, while its projected date comes from the unweighted recovery fit). None of them include calibration-reference error, head-pose bias, or same-sitting correlation (see [How we think about measurement](docs/measurement.md#what-the-trend-intervals-include)).

- **`--trend-model linear` (default):** Global OLS linear trend with nested 68%/95% Student-$t$ confidence cones and exact Fieller projected `0.0` crossing interval.
- **`--trend-model auto`:** Hybrid **Matérn-3/2 Gaussian Process smoother + BIC-gated exponential recovery**. Pre-recovery, the GP renders a calm, conservative smooth curve and nested 68%/95% uncertainty bands (incorporating pooled within-day shot variance when multiple photos exist per day) without assuming a turnaround. Once a sustained multi-day downslope clears BIC ($\Delta\text{BIC} \ge 4.0$) and distinct post-peak calendar-day ($\ge 3$ days) gates, an exponential recovery tail ($c + (y_p - c)e^{-k(t - t_p)_+}$, allowing a non-negative floor $c$ when recovery levels off above `0.0`) activates with half-life $t_{1/2}$, rolling-origin slip-rate stability checks, and projected clearance date (`--clearance-threshold`, default `0.2`, bootstrap 95% CI when stable), and serves as the GP's prior mean so forecast bands glide smoothly along the recovery curve.
- **`--trend-model gp`:** Pure Matérn-3/2 GP smoother and local daily rate without parametric recovery extrapolation.
- **`--trend-model exp-decay`:** BIC-gated segmented exponential decay with bootstrap confidence bands and projected clearance (`--clearance-threshold`, default `0.2`).
- **`--trend-model hinge-linear`:** BIC-gated segmented linear recovery with bootstrap confidence bands and exact `0.0` crossing projection.

### Calibration

Because the medial lacrimal caruncle adds width on the nose side of the eye, a straight-ahead pupil typically sits near ~`40%` (not `50%`) of the lateral-to-medial canthus span, and a fully abducted pupil sits near ~`11%`. You can calibrate both endpoints to your own anatomy by placing two reference photos in `reference/` (gitignored; see `tests/fixtures/` for examples):

- **`reference/STRAIGHT.png`** — full-face photo looking straight ahead (sets the `4.0` anchor; averages both eyes when both are visible to cancel minor head yaw).
- **`reference/OTHER_EYE.png`** — photo with the *opposite* (healthy) eye maximally abducted into its outer corner (left eye when `--eye right`, right eye when `--eye left`); mirrored automatically onto the measured eye to establish the `0.0` anchor.

When `--mirrored` is passed for cameras that save horizontally mirrored selfies, the image is un-mirrored first so `--eye right` and `--eye left` always refer to the subject's true anatomical eye.

When `reference/` contains `STRAIGHT.*` and/or `OTHER_EYE.*`, calibration runs automatically in both `axial` and `sideways` modes. Any input file that matches a resolved calibration reference (by resolved path or SHA-256 content hash) is automatically excluded from the time series and reported on stdout. You can also control calibration explicitly:

```bash
# Use explicit reference images
uv run eye-duction images \
  --calibrate-straight reference/STRAIGHT.png \
  --calibrate-other-eye reference/OTHER_EYE.png \
  --plot output/timeline.png

# Skip reference images and pass manual normalized axial anchors (0..1)
uv run eye-duction images \
  --no-calibrate \
  --buried-pos 0.110 \
  --straight-ahead-pos 0.407

# Exclude photos with head turn exceeding 5 degrees from the trend and chart (axial mode)
uv run eye-duction images --max-yaw 5 --plot output/timeline.png

# Sideways-gaze mode for head-turned maximal-gaze photos (calibrates 4.0 from STRAIGHT.*)
uv run eye-duction images --mode sideways --plot output/timeline.png

# Hybrid GP smoother + AICc-gated exponential recovery curve
uv run eye-duction images --mode sideways --trend-model auto --plot output/timeline.png

# If your camera saves horizontally mirrored selfies
uv run eye-duction images --mirrored
```

Run `uv run eye-duction --help` for all options.

### Checking Photo Quality

Right after taking sideways photos, check whether any need retaking:

```bash
uv run eye-duction-quality images --latest
```

The report covers both eyes in one pass (each photo is assigned to an eye by its head turn), lists sittings and photos newest first, and writes no files. Leave out `--latest` to review every sitting. Each photo is marked:

- `OK` — usable.
- `CHECK` — usable but doubtful: head turn above `40°` (the score rises with head turn, so steep shots are hard to compare between days), an eye only just wide enough, no white found (a `0.00` that may be a fully buried iris or a missed strip of white), or a score more than `0.5` away from other shots of that eye in the same sitting at a similar head turn (within `5°`).
- `RETAKE` — not measurable, with what to change.
- `INFO` — facing the camera (head turn under `15°`), so not a sideways shot.

It uses the same checks as `eye-duction --mode sideways` with default limits, so the two agree on which photos can be measured.

### Exporting to Markdown

To put sideways results for both eyes into a notes folder (for example an Obsidian vault):

```bash
uv run eye-duction-export images ~/vault/eye-duction
```

This writes:

- `eye-duction-<date>.md` — a note for the latest sitting, with one row per measured photo and the charts.
- `eye-duction-data.md` — a table of every sitting, newest first, with a row per eye.
- `eye-duction-timeline-right.png` and `eye-duction-timeline-left.png` — the timeline charts. The trend and projection are left off unless you pass `--trend`, because a change in head turn between days can look like a trend.

Re-running is safe: only the block between the `eye-duction:start` and `eye-duction:end` comments is replaced, so anything you write elsewhere in the files is kept. If you remove or damage those markers, the file is left alone. The export contains no photos, photo names, or local paths.

### Sideways Capture Setup & Photo Tips

![Overhead view of the sideways setup: camera at eye level on the monitor, head turned about 30 degrees left to a spot on the wall, eyes looking as far right as they can to measure the right eye](docs/sideways_setup.svg)

Sideways mode is deliberately modeled on the bedside duction exam. In the exam, the examiner holds your head still, asks you to look as far as you can to the side, and grades how much white is left showing beside the iris (`0` full, down to `-4` for no movement past the midline). Here you turn your head the other way so the camera can see the eye while it looks as far as it can, and the score reads the same thing the examiner looks at: the visible lateral white. The `0.0`–`4.0` score is modeled on that clinical scale, but it is not calibrated against it. For reproducible daily numbers:

- **Camera:** Keep the camera at eye level and in the same place every session (for example, a phone leaned against the monitor and used as Photo Booth's camera via Continuity Camera). Set your desk or chair height so the lens stays at eye level when you're seated.
- **Shot routine:** Turn your head to point your nose at a consistent spot on the wall, roughly `30°` to the side, away from the measured eye (to measure the right eye, turn your head left). Keep your head roughly level. Start Photo Booth's 3-2-1 countdown, then look as far as you can the opposite way (to the right, for the right eye) and hold that gaze until the shot is taken. This puts the eye in the camera's view and exercises the duction movement being measured. Use the same spot every time: the score rises with head turn because the camera sees the eye at a steeper angle.
- **Stable torso:** Keep your shoulders/chest square and still (e.g., against the desk edge) so only your head turns.
- **Head turn direction:** Turn your head **away from the measured eye** (toward your **left** / positive yaw for `--eye right`, or toward your **right** / negative yaw for `--eye left`, ideally `30–35°` and at most `40°`). If you can't hold your head and gaze there without straining, turn less (from `20°` is accepted) rather than forcing it. Use a similar turn every day, because the score rises with head turn: a 22° shot reads roughly 0.4–0.5 lower than a 32° one. Take 2–4 shots per sitting.
- **Consistent framing & lighting:** Keep camera distance (~100+ px eye width) and room lighting consistent across days; macOS Photo Booth filenames supply capture timestamps automatically.
- **Pose gating & skip reasons:** In sideways mode, photos are skipped (recorded as `status=skipped` in `measurements.csv` and shown as hollow markers on the pose panel) when:
  - `head turned the wrong way` — head turned toward the measured eye (`yaw <= -15°` for right eye, `yaw >= +15°` for left eye);
  - `head not turned enough` — straight-on or under-turned shot (`yaw < min_yaw` for right eye, `yaw > -min_yaw` for left eye; default `--min-yaw 20`);
  - `head pitched (|pitch| > --max-pitch)` — chin tilted too far up or down (default `--max-pitch 15`).
- **Reading the head-pose panel:** The companion panel underneath the sideways timeline shows each shot's yaw (also encoded by dot color above) and pitch against the shaded target yaw band (20–40°) so you can see whether a day's score shift coincided with a larger or smaller head turn. Shots above the band still count, but are ringed in red on the timeline because their scores run high. When a run includes any, the printed summary also shows the average, within-day spread and trend without them, so you can see how much they matter. Pass `--max-yaw 40` to leave them out of the trend instead (they stay in the CSV as `status=excluded_yaw`).
- **For frontal (`--mode axial`) photos:** Keep your full face in frame (both eyes visible, like `tests/fixtures/STRAIGHT.png` and `OTHER_EYE.png`) and face the camera straight on rather than turning your head toward the direction of gaze. Use `head_yaw_deg` in the CSV (or `--max-yaw`) to spot or filter off-axis shots. In unmirrored photos, positive `head_yaw_deg` indicates the head is turned toward the subject's left (nose pointing right in the image) and negative indicates a turn toward the subject's right; `--mirrored` flips the sign.

## Development

```bash
# Run unit, property-based (Hypothesis), and integration tests
uv run --extra dev pytest -v

# Format and lint
uv run --extra dev ruff format src tests
uv run --extra dev ruff check src tests

# Strict type checking
uv run --extra dev mypy src tests
```

CI (`.github/workflows/ci.yml`) runs the same `ruff format --check`, `ruff check`, and `mypy` steps, plus `pytest` on Python 3.12 and 3.13, on every pull request and push to `main`, installing exactly what `uv.lock` specifies. It downloads the MediaPipe face landmarker model from a versioned URL and checks its SHA-256 before the tests run. Locally, the model is downloaded to `~/.cache/eye-duction/` on first use.

## Note on Privacy

Selfie photos taken on a phone typically include GPS coordinates and device metadata in EXIF/XMP chunks. Avoid committing personal photos in `images/` or `reference/` to a public repository.

## License

MIT — see [LICENSE](LICENSE).

# eye-duction

> [!IMPORTANT]
> **Not a medical device:** The author is not a doctor or medical professional, and this software is not a medical device. It is an experimental tool for personal tracking only and is not intended for diagnosis, treatment, or clinical decision-making. Always consult a qualified medical or eye-care professional with any questions about eye movement or vision.

Track right-eye horizontal abduction (duction) over time from daily selfie photos, producing a chronologically ordered time series on a **0.0 to 4.0** scale:

- **`0.0`** — iris fully buried on the person's right (lateral canthus)
- **`4.0`** — eye pointing straight forward

![Example verification overlay showing the detected canthi, pupil, iris, and calibrated 0-4 axial ruler](docs/example_overlay.png)

*Example verification overlay: blue and magenta dots mark the lateral and medial canthi, the white axis connects them, the yellow ruler marks the calibrated `0`–`4` range, and the red drop-line projects the pupil center onto the ruler.*

## How It Works

Each photo is processed through a hybrid computer-vision pipeline:

1. **Capture timestamp extraction:** Reads `DateTimeOriginal` (including timezone offset and sub-second precision) from embedded EXIF or XMP metadata across PNG, JPEG, and HEIC photos. When metadata is absent, it reads the date and time from macOS Photo Booth file names (`Photo on 12-8-26 at 2.15 PM #2.jpg`, local time, minute precision, `#N` keeping same-minute shots in order) and otherwise falls back to file modification time, which copying can reset. The CSV's `timestamp_source` column records which source was used (`exif`, `xmp`, `filename`, or `mtime`).
2. **Coarse eye localization:** Uses MediaPipe `FaceLandmarker` (with automatic border-padding fallbacks for tightly cropped close-up selfies) to locate the anatomical right eye.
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

To try the pipeline immediately on the bundled sanitized example images in `tests/fixtures/`:

```bash
uv run eye-duction tests/fixtures --reference-dir tests/fixtures --plot output/timeline.png
```

This writes:

- `output/measurements.csv` — chronological time series (`timestamp`, `score`, `score_raw`, `pupil_rel_pos`, `conjunctiva_score`, `lateral_sclera_px`, `eye_width_px`, `iris_radius_px`, `head_yaw_deg`, `head_pitch_deg`, `head_roll_deg`, `full_face`, refinement flags)
- `output/overlays/<name>_overlay.png` — zoomed eye crops with a calibrated **`0`–`4` ruler** along the eye axis, a red drop-line from the pupil center, and detected head yaw for quick visual verification
- `output/timeline.png` — optional calendar-axis time-series chart when `--plot` is provided, including an OLS linear trend line, nested 68%/95% confidence cones for the trend line over a short right-hand forecast margin (`--forecast-days`, default `5`), $R^2$, and projected `0.0` date with confidence interval (optional `--trend-window DAYS` or `--no-trend`)

### Calibration

Because the medial lacrimal caruncle adds width on the nose side of the eye, a straight-ahead pupil typically sits near ~`40%` (not `50%`) of the lateral-to-medial canthus span, and a fully abducted pupil sits near ~`11%`. You can calibrate both endpoints to your own anatomy by placing two reference photos in `reference/` (gitignored; see `tests/fixtures/` for examples):

- **`reference/STRAIGHT.png`** — full-face photo looking straight ahead (sets the `4.0` anchor; averages right eye and mirrored left eye when both are visible to cancel minor head yaw).
- **`reference/OTHER_EYE.png`** — photo with the opposite (left) eye maximally abducted into its outer corner; horizontally mirrored automatically to establish the `0.0` anchor.

When `reference/` contains `STRAIGHT.*` and/or `OTHER_EYE.*`, calibration runs automatically. You can also control it explicitly:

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

# Exclude photos with head turn exceeding 5 degrees from the trend and chart
uv run eye-duction images --max-yaw 5 --plot output/timeline.png

# If your camera saves horizontally mirrored selfies
uv run eye-duction images --mirrored
```

Run `uv run eye-duction --help` for all options.

### Photo Capture Tips

- **Keep your full face in frame** (both eyes visible, like `tests/fixtures/STRAIGHT.png` and `OTHER_EYE.png`). Full-face framing gives both more accurate canthus detection and more reliable head-pose estimates compared to tight single-eye close-ups.
- **Face the camera straight on** rather than turning your head toward the direction of gaze; use `head_yaw_deg` in the CSV (or `--max-yaw`) to spot or filter off-axis shots. In unmirrored photos, positive `head_yaw_deg` indicates the head is turned toward the subject's left (nose pointing right in the image) and negative indicates a turn toward the subject's right; `--mirrored` flips the sign, while `--max-yaw` filters on `abs(head_yaw_deg)` and keeps photos without an estimated pose as `ok`.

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

## Note on Privacy

Selfie photos taken on a phone typically include GPS coordinates and device metadata in EXIF/XMP chunks. Avoid committing personal photos in `images/` or `reference/` to a public repository.

## License

MIT — see [LICENSE](LICENSE).

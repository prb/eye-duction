"""Integration tests for the right-eye detector, reference calibration, and batch CLI."""

from __future__ import annotations

import csv
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eye_duction.cli import build_parser, main, process_directory
from eye_duction.detector import (
    DetectionError,
    PoseSkippedError,
    RightEyeDetector,
    calibrate_from_references,
    load_image_rgb,
    render_debug_overlay,
)
from eye_duction.geometry import HeadPose, Point2D

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SAMPLE_IMAGE = FIXTURES_DIR / "IMG_5100.png"
STRAIGHT_REF = FIXTURES_DIR / "STRAIGHT.png"
OTHER_EYE_REF = FIXTURES_DIR / "OTHER_EYE.png"


def test_detect_sample_and_reference_images() -> None:
    """Detector refines pupil & iris across close-up, straight-ahead, and full-abduction photos."""
    with RightEyeDetector(allow_download=False) as detector:
        cal = calibrate_from_references(
            detector,
            straight_path=STRAIGHT_REF,
            other_eye_path=OTHER_EYE_REF,
        )
        assert 0.35 <= cal.straight_ahead_ratio <= 0.48
        assert cal.buried_pupil_ratio is not None
        assert 0.05 <= cal.buried_pupil_ratio <= 0.20

        straight_r = detector.detect_file(STRAIGHT_REF, calibration=cal)
        assert straight_r.measurement is not None
        assert straight_r.pupil_refined is True
        assert straight_r.iris_refined is True
        assert straight_r.full_face is True
        assert straight_r.head_pose is not None
        assert abs(straight_r.head_pose.yaw_deg) < 3.0
        assert 3.5 <= straight_r.measurement.score <= 4.0

        other_mirrored = detector.detect_file(OTHER_EYE_REF, mirrored=True, calibration=cal)
        assert other_mirrored.measurement is not None
        assert other_mirrored.pupil_refined is True
        assert other_mirrored.iris_refined is True
        assert other_mirrored.head_pose is not None
        assert abs(other_mirrored.head_pose.yaw_deg) < 3.0
        assert other_mirrored.measurement.score == 0.0

        sample = detector.detect_file(SAMPLE_IMAGE, calibration=cal)
        assert sample.measurement is not None
        assert sample.pupil_refined is True
        assert sample.iris_refined is True
        assert sample.lateral_canthus_refined is True
        assert sample.head_pose is not None
        assert abs(sample.head_pose.yaw_deg) > 5.0
        assert 1.8 <= sample.measurement.score <= 2.7


def test_cli_end_to_end_calibrated(tmp_path: Path) -> None:
    """CLI calibrates from fixture references, writes CSV + overlay + plot, and exits 0."""
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    shutil.copy2(SAMPLE_IMAGE, input_dir / SAMPLE_IMAGE.name)

    out_csv = tmp_path / "measurements.csv"
    overlay_dir = tmp_path / "overlays"
    plot_path = tmp_path / "timeline.png"

    exit_code = main(
        [
            str(input_dir),
            "--reference-dir",
            str(FIXTURES_DIR),
            "--output",
            str(out_csv),
            "--overlay-dir",
            str(overlay_dir),
            "--plot",
            str(plot_path),
        ]
    )
    assert exit_code == 0
    assert out_csv.is_file()
    assert (overlay_dir / "IMG_5100_overlay.png").is_file()
    assert plot_path.is_file()

    with out_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    row = rows[0]
    assert row["filename"] == "IMG_5100.png"
    assert row["status"] == "ok"
    assert row["timestamp"] == "2025-04-17T08:14:22.418000-05:00"
    assert 1.8 <= float(row["score"]) <= 2.7
    assert abs(float(row["head_yaw_deg"])) > 5.0
    assert row["full_face"] == "false"


def test_cli_max_yaw_excludes_turned_photos(tmp_path: Path) -> None:
    """Photos exceeding --max-yaw are marked excluded_yaw in CSV while straight photos stay ok."""
    from PIL import Image

    input_dir = tmp_path / "images"
    input_dir.mkdir()
    # Re-encode STRAIGHT_REF as JPEG so it is a distinct input photo (not excluded as ref hash)
    Image.fromarray(load_image_rgb(STRAIGHT_REF)).save(
        input_dir / "straight_input.jpg", format="JPEG", quality=95
    )
    shutil.copy2(SAMPLE_IMAGE, input_dir / SAMPLE_IMAGE.name)

    out_csv = tmp_path / "measurements.csv"
    overlay_dir = tmp_path / "overlays"
    plot_path = tmp_path / "timeline.png"

    exit_code = main(
        [
            str(input_dir),
            "--reference-dir",
            str(FIXTURES_DIR),
            "--max-yaw",
            "5",
            "--output",
            str(out_csv),
            "--overlay-dir",
            str(overlay_dir),
            "--plot",
            str(plot_path),
        ]
    )
    assert exit_code == 0
    assert out_csv.is_file()
    assert (overlay_dir / "straight_input_overlay.png").is_file()
    assert (overlay_dir / "IMG_5100_overlay.png").is_file()
    assert plot_path.is_file()

    with out_csv.open(encoding="utf-8") as f:
        by_name = {r["filename"]: r for r in csv.DictReader(f)}
    assert by_name["straight_input.jpg"]["status"] == "ok"
    assert by_name["straight_input.jpg"]["full_face"] == "true"
    assert abs(float(by_name["straight_input.jpg"]["head_yaw_deg"])) < 3.0

    assert by_name["IMG_5100.png"]["status"] == "excluded_yaw"
    assert "exceeds --max-yaw" in by_name["IMG_5100.png"]["error"]
    assert abs(float(by_name["IMG_5100.png"]["head_yaw_deg"])) > 5.0


@pytest.mark.parametrize("bad_yaw", ["0", "-5", "nan", "inf"])
def test_cli_rejects_invalid_max_yaw(bad_yaw: str) -> None:
    """Invalid --max-yaw values fail fast in argparse with exit code 2."""
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--max-yaw", bad_yaw])
    assert exc_info.value.code == 2


def test_degenerate_pose_matrix_keeps_valid_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A degenerate or non-finite MediaPipe pose matrix leaves head_pose=None without failing."""
    rgb = load_image_rgb(STRAIGHT_REF)
    with RightEyeDetector(allow_download=False) as detector:
        real_landmarker = detector._landmarker

        class _BadMatrixLandmarker:
            def detect(self, mp_image: object) -> object:
                res = real_landmarker.detect(mp_image)
                return SimpleNamespace(
                    face_landmarks=res.face_landmarks,
                    facial_transformation_matrixes=[np.zeros((4, 4), dtype=np.float64)],
                )

            def close(self) -> None:
                real_landmarker.close()

        monkeypatch.setattr(detector, "_landmarker", _BadMatrixLandmarker())
        result = detector.detect_rgb(rgb)

    assert result.head_pose is None
    assert result.pupil_refined is True
    assert result.measurement is not None
    assert result.measurement.eye_width_px > 50.0


def test_overlay_adds_third_banner_line_when_head_pose_present() -> None:
    """Overlay keeps the 2-line banner when pose is None and adds a 3rd line when present."""
    rgb = load_image_rgb(STRAIGHT_REF)
    with RightEyeDetector(allow_download=False) as detector:
        result_with_pose = detector.detect_rgb(rgb)

    assert result_with_pose.head_pose is not None
    result_no_pose = replace(result_with_pose, head_pose=None)

    ov_with = render_debug_overlay(rgb, result_with_pose, max_yaw_deg=5.0)
    ov_without = render_debug_overlay(rgb, result_no_pose, max_yaw_deg=5.0)
    assert ov_with.shape[1] == ov_without.shape[1]
    assert ov_with.shape[0] - ov_without.shape[0] == 24


def test_sideways_mode_fixtures_and_wb_invariance() -> None:
    """Sideways mode separates straight, partial, and buried eyes cleanly across WB/exposure."""
    with RightEyeDetector(allow_download=False) as detector:
        cal = calibrate_from_references(
            detector,
            straight_path=STRAIGHT_REF,
            mode="sideways",
        )
        assert cal.straight_gap_over_2r is not None
        assert 0.25 <= cal.straight_gap_over_2r <= 0.50

        straight_res = detector.detect_file(STRAIGHT_REF, calibration=cal, mode="sideways")
        assert straight_res.measurement is None
        assert straight_res.sideways is not None
        assert straight_res.sideways.measurement.valid_rays >= 7
        assert 3.0 <= straight_res.sideways.measurement.est_mm <= 5.0
        assert 3.4 <= straight_res.sideways.measurement.score <= 4.0

        other_res = detector.detect_file(
            OTHER_EYE_REF, mirrored=True, calibration=cal, mode="sideways"
        )
        assert other_res.sideways is not None
        assert other_res.sideways.measurement.gap_px == 0.0
        assert other_res.sideways.measurement.est_mm == 0.0
        assert other_res.sideways.measurement.score == 0.0

        sample_res = detector.detect_file(SAMPLE_IMAGE, calibration=cal, mode="sideways")
        assert sample_res.sideways is not None
        assert sample_res.sideways.measurement.valid_rays >= 5
        assert 0.2 <= sample_res.sideways.measurement.est_mm <= 1.5
        assert 0.2 <= sample_res.sideways.measurement.score <= 1.6

        # Exposure and RGB white-balance shifts should leave straight & buried estimates stable
        base_straight = load_image_rgb(STRAIGHT_REF).astype(np.float32)
        base_other = load_image_rgb(OTHER_EYE_REF, mirrored=True).astype(np.float32)
        for gains in ((0.80, 0.80, 0.80), (1.12, 1.00, 0.88), (0.88, 1.00, 1.12)):
            gain_arr = np.array(gains, dtype=np.float32)
            pert_s = np.clip(base_straight * gain_arr, 0, 255).astype(np.uint8)
            pert_o = np.clip(base_other * gain_arr, 0, 255).astype(np.uint8)

            res_s = detector.detect_rgb(pert_s, calibration=cal, mode="sideways")
            res_o = detector.detect_rgb(pert_o, calibration=cal, mode="sideways")
            assert res_s.sideways is not None
            assert res_o.sideways is not None
            assert (
                abs(res_s.sideways.measurement.est_mm - straight_res.sideways.measurement.est_mm)
                <= 0.6
            )
            assert res_o.sideways.measurement.est_mm == 0.0


def test_cli_sideways_mode_end_to_end(tmp_path: Path) -> None:
    """CLI --mode sideways writes mode/conjunctiva_gap_mm to CSV, overlays, and timeline plot."""
    from PIL import Image

    input_dir = tmp_path / "images"
    input_dir.mkdir()
    # Re-encode STRAIGHT_REF so it isn't excluded as a calibration reference hash
    Image.fromarray(load_image_rgb(STRAIGHT_REF)).save(
        input_dir / "straight_copy.jpg", format="JPEG", quality=95
    )
    shutil.copy2(SAMPLE_IMAGE, input_dir / SAMPLE_IMAGE.name)

    out_csv = tmp_path / "measurements.csv"
    overlay_dir = tmp_path / "overlays"
    plot_path = tmp_path / "timeline.png"

    exit_code = main(
        [
            str(input_dir),
            "--mode",
            "sideways",
            "--min-yaw",
            "0",
            "--reference-dir",
            str(FIXTURES_DIR),
            "--output",
            str(out_csv),
            "--overlay-dir",
            str(overlay_dir),
            "--plot",
            str(plot_path),
        ]
    )
    assert exit_code == 0
    assert out_csv.is_file()
    assert (overlay_dir / "straight_copy_overlay.png").is_file()
    assert (overlay_dir / "IMG_5100_overlay.png").is_file()
    assert plot_path.is_file()

    with out_csv.open(encoding="utf-8") as f:
        by_name = {r["filename"]: r for r in csv.DictReader(f)}

    assert by_name["straight_copy.jpg"]["mode"] == "sideways"
    assert by_name["straight_copy.jpg"]["status"] == "ok"
    assert float(by_name["straight_copy.jpg"]["conjunctiva_gap_mm"]) >= 3.0
    assert float(by_name["straight_copy.jpg"]["score"]) >= 3.4
    assert int(by_name["straight_copy.jpg"]["rays_used"]) >= 7

    assert by_name["IMG_5100.png"]["mode"] == "sideways"
    assert by_name["IMG_5100.png"]["status"] == "ok"
    assert 0.2 <= float(by_name["IMG_5100.png"]["conjunctiva_gap_mm"]) <= 1.5
    assert int(by_name["IMG_5100.png"]["rays_used"]) >= 5


def test_sideways_excludes_reference_files_and_skips_under_turned(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Calibration references (same path or hash) are excluded; under-turned shots are skipped."""
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    # Exact byte copy of STRAIGHT_REF under a different filename -> excluded by content hash
    shutil.copy2(STRAIGHT_REF, input_dir / "copied_straight.png")
    shutil.copy2(OTHER_EYE_REF, input_dir / OTHER_EYE_REF.name)
    shutil.copy2(SAMPLE_IMAGE, input_dir / SAMPLE_IMAGE.name)  # yaw ~ +11.5 < default 25

    out_csv = tmp_path / "measurements.csv"
    exit_code = main(
        [
            str(input_dir),
            "--mode",
            "sideways",
            "--reference-dir",
            str(FIXTURES_DIR),
            "--no-overlays",
            "--output",
            str(out_csv),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "Excluded 2 calibration reference(s)" in captured
    assert "Counts: 0 measured, 1 skipped, 0 error(s)" in captured

    with out_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # Both calibration references excluded; only IMG_5100 remains as status=skipped
    assert len(rows) == 1
    assert rows[0]["filename"] == "IMG_5100.png"
    assert rows[0]["status"] == "skipped"
    assert "head not turned enough" in rows[0]["error"]
    assert rows[0]["score"] == ""
    assert float(rows[0]["head_yaw_deg"]) > 5.0


def test_cli_rejects_sideways_pose_flags_in_axial_mode(tmp_path: Path) -> None:
    """--min-yaw, --max-pitch, and --min-rays are rejected in axial mode and with invalid values."""
    for bad_args in (
        [str(tmp_path), "--mode", "axial", "--min-yaw", "20"],
        [str(tmp_path), "--mode", "axial", "--max-pitch", "10"],
        [str(tmp_path), "--mode", "axial", "--min-rays", "5"],
        [str(tmp_path), "--mode", "sideways", "--min-yaw", "-5"],
        [str(tmp_path), "--mode", "sideways", "--max-pitch", "-1"],
        [str(tmp_path), "--mode", "sideways", "--min-rays", "-1"],
        [str(tmp_path), "--mode", "sideways", "--min-rays", "10"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            main(bad_args)
        assert exc_info.value.code == 2

    with pytest.raises(ValueError, match="sideways mode"):
        process_directory(tmp_path, mode="axial", min_yaw_deg=20.0)
    with pytest.raises(ValueError, match="sideways mode"):
        process_directory(tmp_path, mode="axial", max_pitch_deg=15.0)
    with pytest.raises(ValueError, match="sideways mode"):
        process_directory(tmp_path, mode="axial", min_rays=5)
    with pytest.raises(ValueError, match="between 0 and 9"):
        process_directory(tmp_path, mode="sideways", min_rays=10)


@pytest.mark.parametrize("bad_ratio", ["0", "-0.3", "nan", "inf"])
def test_cli_rejects_invalid_straight_gap_ratio(bad_ratio: str) -> None:
    """Invalid --straight-gap-ratio values fail fast in argparse with exit code 2."""
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--mode", "sideways", "--straight-gap-ratio", bad_ratio])
    assert exc_info.value.code == 2


def test_cli_rejects_max_yaw_with_sideways_mode(tmp_path: Path) -> None:
    """Combining --mode sideways with --max-yaw is rejected in both CLI and process_directory."""
    with pytest.raises(SystemExit) as exc_info:
        main([str(tmp_path), "--mode", "sideways", "--max-yaw", "5"])
    assert exc_info.value.code == 2

    with pytest.raises(ValueError, match="axial mode"):
        process_directory(tmp_path, mode="sideways", max_yaw_deg=5.0)


def test_sideways_mode_rejects_occluded_or_unrefined_eye(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing/occluded eyes must raise DetectionError in sideways mode, never return 0.0."""
    import eye_duction.detector as det_mod

    rgb = load_image_rgb(STRAIGHT_REF)
    with RightEyeDetector(allow_download=False) as detector:
        real_coarse = detector._detect_coarse_landmarks

        # 1. Eye width too small (e.g. occluded wrong-way eye at ~46 px)
        monkeypatch.setattr(
            detector,
            "_detect_coarse_landmarks",
            lambda _rgb, *, eye="right": (
                Point2D(100.0, 100.0),
                Point2D(146.0, 100.0),
                Point2D(123.0, 100.0),
                10.0,
                False,
                HeadPose(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0),
            ),
        )
        with pytest.raises(DetectionError, match="eye width too small"):
            detector.detect_rgb(rgb, mode="sideways")

        # 2. Head turned wrong way (even with small foreshortened eye width!) -> PoseSkippedError
        monkeypatch.setattr(
            detector,
            "_detect_coarse_landmarks",
            lambda _rgb, *, eye="right": (
                Point2D(100.0, 100.0),
                Point2D(146.0, 100.0),
                Point2D(123.0, 100.0),
                10.0,
                True,
                HeadPose(yaw_deg=-35.0, pitch_deg=1.0, roll_deg=0.0),
            ),
        )
        with pytest.raises(PoseSkippedError, match="head turned the wrong way") as wrong_exc:
            detector.detect_rgb(rgb, mode="sideways", min_yaw_deg=25.0, max_pitch_deg=15.0)
        assert wrong_exc.value.head_pose is not None
        assert wrong_exc.value.head_pose.yaw_deg == -35.0

        # 3. Under-turned boundary (yaw 24.9 < 25) -> PoseSkippedError
        monkeypatch.setattr(
            detector,
            "_detect_coarse_landmarks",
            lambda _rgb, *, eye="right": (
                Point2D(100.0, 100.0),
                Point2D(220.0, 100.0),
                Point2D(160.0, 100.0),
                25.0,
                True,
                HeadPose(yaw_deg=24.9, pitch_deg=0.0, roll_deg=0.0),
            ),
        )
        with pytest.raises(PoseSkippedError, match="head not turned enough"):
            detector.detect_rgb(rgb, mode="sideways", min_yaw_deg=25.0, max_pitch_deg=15.0)

        # 4. Over-pitched boundary (|pitch| 15.1 > 15) -> PoseSkippedError
        monkeypatch.setattr(
            detector,
            "_detect_coarse_landmarks",
            lambda _rgb, *, eye="right": (
                Point2D(100.0, 100.0),
                Point2D(220.0, 100.0),
                Point2D(160.0, 100.0),
                25.0,
                True,
                HeadPose(yaw_deg=35.0, pitch_deg=-15.1, roll_deg=0.0),
            ),
        )
        with pytest.raises(PoseSkippedError, match="head pitched"):
            detector.detect_rgb(rgb, mode="sideways", min_yaw_deg=25.0, max_pitch_deg=15.0)

        # 5. Missing head pose when pose gating is active -> PoseSkippedError
        monkeypatch.setattr(
            detector,
            "_detect_coarse_landmarks",
            lambda _rgb, *, eye="right": (
                Point2D(100.0, 100.0),
                Point2D(220.0, 100.0),
                Point2D(160.0, 100.0),
                25.0,
                False,
                None,
            ),
        )
        with pytest.raises(PoseSkippedError, match="head pose unavailable"):
            detector.detect_rgb(rgb, mode="sideways", min_yaw_deg=25.0, max_pitch_deg=15.0)

        # Restore real coarse landmarks, then simulate failed pupil & oblique iris fits
        monkeypatch.setattr(detector, "_detect_coarse_landmarks", real_coarse)

        monkeypatch.setattr(det_mod, "_refine_pupil", lambda *_a, **_kw: None)
        with pytest.raises(DetectionError, match="refined pupil"):
            detector.detect_rgb(rgb, mode="sideways")

        monkeypatch.undo()
        monkeypatch.setattr(det_mod, "_refine_iris_oblique", lambda *_a, **_kw: None)
        with pytest.raises(DetectionError, match="oblique iris"):
            detector.detect_rgb(rgb, mode="sideways")


def test_refine_pupil_handles_catchlight_clipped_pupil_and_rejects_lid_streak() -> None:
    """Catchlight-clipped pupils refine only with upper catchlight; shadows/streaks are rejected."""
    import cv2

    from eye_duction.detector import _refine_pupil

    mp_lat = Point2D(20.0, 60.0)
    mp_med = Point2D(140.0, 60.0)
    mp_iris = Point2D(80.0, 60.0)
    mp_w = 120.0

    # 1. Synthetic dark pupil clipped horizontally (16x10 -> bw/bh = 1.6) WITH catchlight above
    img_pupil = np.full((120, 160), 115, dtype=np.uint8)
    cv2.ellipse(img_pupil, (80, 62), (8, 5), 0.0, 0.0, 360.0, (12,), -1)
    spec_above = np.zeros((120, 160), dtype=np.uint8)
    cv2.rectangle(spec_above, (74, 53), (86, 58), (255,), -1)

    res = _refine_pupil(img_pupil, mp_lat, mp_med, mp_iris, mp_w, spec_mask=spec_above)
    assert res is not None
    pup_c, pup_r = res
    assert abs(pup_c.x - 80.0) <= 2.5
    assert abs(pup_c.y - 62.0) <= 2.5
    assert 4.0 <= pup_r <= 10.0

    # 2. A 1.7:1 dark shadow streak near the iris center with NO catchlight -> rejected
    img_near_shadow = np.full((120, 160), 115, dtype=np.uint8)
    cv2.rectangle(img_near_shadow, (71, 56), (88, 66), (25,), -1)  # ~17x10, high contrast
    empty_spec = np.zeros((120, 160), dtype=np.uint8)
    assert (
        _refine_pupil(img_near_shadow, mp_lat, mp_med, mp_iris, mp_w, spec_mask=empty_spec) is None
    )
    assert _refine_pupil(img_near_shadow, mp_lat, mp_med, mp_iris, mp_w) is None

    # 2b. Same 1.7:1 shadow with a 4x3 catchlight INSIDE the shadow (3 px below top or mid-height)
    # must still be rejected (only catchlights above the blob's upper edge count as clipping).
    for y_inside in (59, 61):
        spec_inside = np.zeros((120, 160), dtype=np.uint8)
        cv2.rectangle(spec_inside, (78, y_inside), (81, y_inside + 2), (255,), -1)
        assert (
            _refine_pupil(img_near_shadow, mp_lat, mp_med, mp_iris, mp_w, spec_mask=spec_inside)
            is None
        )

    # 3. Notched blob near iris center WITH catchlight but low contrast (12..18) -> rejected
    img_low_contrast = np.full((120, 160), 115, dtype=np.uint8)
    cv2.ellipse(img_low_contrast, (80, 62), (8, 5), 0.0, 0.0, 360.0, (100,), -1)
    assert (
        _refine_pupil(img_low_contrast, mp_lat, mp_med, mp_iris, mp_w, spec_mask=spec_above) is None
    )

    # 4. Flat streak (bw/bh > 1.85) near iris center even WITH catchlight -> rejected
    img_flat_near = np.full((120, 160), 115, dtype=np.uint8)
    cv2.rectangle(img_flat_near, (69, 58), (91, 66), (12,), -1)  # ~22x8 -> bw/bh > 2.2
    assert _refine_pupil(img_flat_near, mp_lat, mp_med, mp_iris, mp_w, spec_mask=spec_above) is None

    # 5. Flat upper-eyelid shadow streak away from iris center -> rejected
    img_streak = np.full((120, 160), 115, dtype=np.uint8)
    cv2.rectangle(img_streak, (35, 36), (110, 41), (12,), -1)
    assert _refine_pupil(img_streak, mp_lat, mp_med, mp_iris, mp_w) is None


def test_cli_rejects_daily_stat_with_no_daily(tmp_path: Path) -> None:
    """Explicitly passing --daily-stat together with --no-daily fails fast with exit code 2."""
    with pytest.raises(SystemExit) as exc_info:
        main([str(tmp_path), "--no-daily", "--daily-stat", "median"])
    assert exc_info.value.code == 2


def test_cli_prints_note_when_single_day_has_multiple_shots(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Multiple valid shots on one day print an explicit note explaining why no trend ran."""
    shutil.copy2(SAMPLE_IMAGE, tmp_path / "Photo on 12-9-26 at 10.50 AM.jpg")
    shutil.copy2(STRAIGHT_REF, tmp_path / "Photo on 12-9-26 at 10.52 AM.jpg")
    # Strip EXIF so both use their same-day Photo Booth filename timestamps
    for p in tmp_path.glob("*.jpg"):
        img = load_image_rgb(p)
        from PIL import Image

        Image.fromarray(img).save(p, format="JPEG", quality=95)

    out_csv = tmp_path / "out.csv"
    rc = main(
        [
            str(tmp_path),
            "--reference-dir",
            str(FIXTURES_DIR),
            "--no-overlays",
            "-o",
            str(out_csv),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "need >=2 distinct days" in captured
    assert "--no-daily" in captured


def test_left_eye_mirror_symmetry_axial_and_sideways() -> None:
    """Running eye='left' on a horizontally flipped photo mirrors right-eye geometry & pose."""
    rgb = load_image_rgb(SAMPLE_IMAGE)
    rgb_flipped = np.ascontiguousarray(rgb[:, ::-1, :])
    width = rgb.shape[1]

    with RightEyeDetector(allow_download=False) as detector:
        cal_r = calibrate_from_references(
            detector,
            straight_path=STRAIGHT_REF,
            other_eye_path=OTHER_EYE_REF,
            mode="axial",
            eye="right",
        )
        cal_l = calibrate_from_references(
            detector,
            straight_path=STRAIGHT_REF,
            other_eye_path=OTHER_EYE_REF,
            mirrored=True,
            mode="axial",
            eye="left",
        )
        assert cal_l.straight_ahead_ratio == pytest.approx(cal_r.straight_ahead_ratio, abs=0.05)
        assert cal_l.buried_pupil_ratio is not None
        assert 0.05 <= cal_l.buried_pupil_ratio <= 0.20

        # Direct left-eye detection on OTHER_EYE_REF (buried left eye) yields 0.00 in sideways mode
        other_left_sw = detector.detect_file(OTHER_EYE_REF, mode="sideways", eye="left", min_rays=5)
        assert other_left_sw.sideways is not None
        assert other_left_sw.sideways.measurement.score == 0.0
        assert other_left_sw.sideways.measurement.valid_rays <= 1

        # Axial mode exact mirror symmetry
        res_r = detector.detect_rgb(rgb, calibration=cal_r, mode="axial", eye="right")
        res_l = detector.detect_rgb(rgb_flipped, calibration=cal_r, mode="axial", eye="left")
        assert res_r.eye == "right"
        assert res_l.eye == "left"
        assert res_r.measurement is not None and res_l.measurement is not None
        assert res_l.measurement.score == pytest.approx(res_r.measurement.score, abs=1e-9)
        assert res_l.measurement.pupil_rel_pos == pytest.approx(
            res_r.measurement.pupil_rel_pos, abs=1e-9
        )
        assert res_r.head_pose is not None and res_l.head_pose is not None
        assert res_l.head_pose.yaw_deg == pytest.approx(-res_r.head_pose.yaw_deg, abs=1e-9)
        assert res_l.head_pose.pitch_deg == pytest.approx(res_r.head_pose.pitch_deg, abs=1e-9)
        assert res_l.head_pose.roll_deg == pytest.approx(-res_r.head_pose.roll_deg, abs=1e-9)
        assert res_l.geometry.pupil_center.x == pytest.approx(
            (width - 1) - res_r.geometry.pupil_center.x, abs=1e-6
        )
        assert res_l.geometry.lateral_canthus.x == pytest.approx(
            (width - 1) - res_r.geometry.lateral_canthus.x, abs=1e-6
        )
        assert res_l.geometry.medial_canthus.x == pytest.approx(
            (width - 1) - res_r.geometry.medial_canthus.x, abs=1e-6
        )
        assert res_l.geometry.pupil_center.y == pytest.approx(
            res_r.geometry.pupil_center.y, abs=1e-6
        )

        # Sideways mode exact mirror symmetry (including equator axis & overlay rendering)
        cal_sw = calibrate_from_references(
            detector,
            straight_path=STRAIGHT_REF,
            mode="sideways",
            eye="left",
        )
        sw_r = detector.detect_rgb(rgb, calibration=cal_sw, mode="sideways", eye="right")
        sw_l = detector.detect_rgb(rgb_flipped, calibration=cal_sw, mode="sideways", eye="left")
        assert sw_r.sideways is not None and sw_l.sideways is not None
        assert sw_l.sideways.measurement.score == pytest.approx(
            sw_r.sideways.measurement.score, abs=1e-9
        )
        assert sw_l.sideways.measurement.est_mm == pytest.approx(
            sw_r.sideways.measurement.est_mm, abs=1e-9
        )
        assert sw_l.sideways.axis_u[0] == pytest.approx(-sw_r.sideways.axis_u[0], abs=1e-9)
        assert sw_l.sideways.axis_u[1] == pytest.approx(sw_r.sideways.axis_u[1], abs=1e-9)
        assert sw_r.head_pose is not None and sw_l.head_pose is not None
        assert sw_l.head_pose.yaw_deg == pytest.approx(-sw_r.head_pose.yaw_deg, abs=1e-9)

        # Overlay renders in the input image's un-mirrored coordinates without raising
        ov_l = render_debug_overlay(rgb_flipped, sw_l)
        assert ov_l.shape[0] > 100 and ov_l.shape[1] > 100


def test_left_eye_falls_back_to_unmirrored_landmarks_on_mirrored_miss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If MediaPipe misses a mirrored image for eye='left', un-mirrored left landmarks recover."""
    rgb = load_image_rgb(STRAIGHT_REF)
    with RightEyeDetector(allow_download=False) as detector:
        real_detect = detector._detect_coarse_landmarks
        seen_eyes: list[str] = []

        def _fail_mirrored_right(
            img: np.ndarray[tuple[int, ...], np.dtype[np.uint8]],
            *,
            eye: str = "right",
        ) -> tuple[Point2D, Point2D, Point2D, float, bool, HeadPose | None]:
            seen_eyes.append(eye)
            if eye == "right":
                raise DetectionError("No face landmarks detected in image")
            return real_detect(img, eye="left")

        monkeypatch.setattr(detector, "_detect_coarse_landmarks", _fail_mirrored_right)
        res = detector.detect_rgb(rgb, mode="axial", eye="left")

    assert seen_eyes == ["right", "left"]
    assert res.eye == "left"
    assert res.measurement is not None
    assert res.pupil_refined is True
    assert res.iris_refined is True
    assert 0.35 <= res.measurement.pupil_rel_pos <= 0.48
    assert res.head_pose is not None and abs(res.head_pose.yaw_deg) < 3.0


def test_left_eye_sideways_pose_gating_signs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Left-eye sideways gating expects negative yaw and skips positive wrong-way turns."""
    rgb = load_image_rgb(STRAIGHT_REF)
    with RightEyeDetector(allow_download=False) as detector:
        # detect_rgb mirrors work_rgb for eye='left', so _detect_coarse_landmarks(..., eye='right')
        # sees the mirrored pose (-anatomical_yaw). Returning yaw_deg=-35 in mirrored space
        # corresponds to anatomical yaw +35 (wrong way for left eye!).
        monkeypatch.setattr(
            detector,
            "_detect_coarse_landmarks",
            lambda _rgb, *, eye="right": (
                Point2D(100.0, 100.0),
                Point2D(146.0, 100.0),
                Point2D(123.0, 100.0),
                10.0,
                True,
                HeadPose(yaw_deg=-35.0, pitch_deg=1.0, roll_deg=0.0),
            ),
        )
        with pytest.raises(PoseSkippedError, match="head turned the wrong way") as wrong_exc:
            detector.detect_rgb(rgb, mode="sideways", eye="left", min_yaw_deg=25.0)
        assert wrong_exc.value.head_pose is not None
        assert wrong_exc.value.head_pose.yaw_deg == pytest.approx(35.0)

        # Anatomical yaw -24.9 deg (mirrored +24.9) -> under-turned for left eye (need <= -25)
        monkeypatch.setattr(
            detector,
            "_detect_coarse_landmarks",
            lambda _rgb, *, eye="right": (
                Point2D(100.0, 100.0),
                Point2D(220.0, 100.0),
                Point2D(160.0, 100.0),
                25.0,
                True,
                HeadPose(yaw_deg=24.9, pitch_deg=0.0, roll_deg=0.0),
            ),
        )
        with pytest.raises(PoseSkippedError, match=r"need <= -25") as under_exc:
            detector.detect_rgb(rgb, mode="sideways", eye="left", min_yaw_deg=25.0)
        assert under_exc.value.head_pose is not None
        assert under_exc.value.head_pose.yaw_deg == pytest.approx(-24.9)


def test_sideways_min_rays_skips_ambiguous_partial_hits_but_keeps_buried_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambiguous 2..4 ray hits skip with rays_used; 0-1 rays stay ok=0.00; min_rays=0 disables."""
    import eye_duction.detector as det_mod
    from eye_duction.detector import EquatorRaySpan, SidewaysDetectionDetails
    from eye_duction.geometry import compute_sideways_measurement

    rgb = load_image_rgb(STRAIGHT_REF)

    def _fake_details(valid_count: int) -> SidewaysDetectionDetails:
        spans = tuple(
            EquatorRaySpan(
                y_offset_px=float(i),
                start_s_px=25.0 if i < valid_count else 0.0,
                end_s_px=29.0 if i < valid_count else 0.0,
                valid=i < valid_count,
            )
            for i in range(9)
        )
        gap_px = 4.0 if valid_count >= 3 else 0.0
        return SidewaysDetectionDetails(
            measurement=compute_sideways_measurement(
                gap_px=gap_px, iris_radius_px=25.0, valid_rays=valid_count, total_rays=9
            ),
            ray_spans=spans,
            axis_u=(1.0, 0.0),
            axis_n=(0.0, 1.0),
        )

    with RightEyeDetector(allow_download=False) as detector:
        # 1/9 rays -> cleanly buried 0.00 (NEVER skipped even with min_rays=5!)
        monkeypatch.setattr(
            det_mod, "_measure_two_valley_conjunctiva", lambda **_kw: _fake_details(1)
        )
        buried = detector.detect_rgb(rgb, mode="sideways", min_rays=5)
        assert buried.sideways is not None
        assert buried.sideways.measurement.score == 0.0
        assert buried.sideways.measurement.valid_rays == 1

        # 3/9 rays -> ambiguous -> PoseSkippedError with rays_used=3
        monkeypatch.setattr(
            det_mod, "_measure_two_valley_conjunctiva", lambda **_kw: _fake_details(3)
        )
        with pytest.raises(PoseSkippedError, match="low equator-ray consensus") as skip_exc:
            detector.detect_rgb(rgb, mode="sideways", min_rays=5)
        assert skip_exc.value.rays_used == 3

        # min_rays=0 disables ray skipping
        kept = detector.detect_rgb(rgb, mode="sideways", min_rays=0)
        assert kept.sideways is not None and kept.sideways.measurement.valid_rays == 3

        # 5/9 rays -> passes default min_rays=5
        monkeypatch.setattr(
            det_mod, "_measure_two_valley_conjunctiva", lambda **_kw: _fake_details(5)
        )
        ok_res = detector.detect_rgb(rgb, mode="sideways", min_rays=5)
        assert ok_res.sideways is not None and ok_res.sideways.measurement.valid_rays == 5


def test_cli_left_eye_and_mirrored_flag(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --eye left writes eye=left in CSV, prints Eye: left, and composes with --mirrored."""
    from PIL import Image

    input_dir = tmp_path / "images"
    input_dir.mkdir()
    # Save a mirrored copy of SAMPLE_IMAGE: with --eye left (unmirrored), the right eye
    # in SAMPLE_IMAGE becomes a left eye; with --mirrored --eye right, un-mirroring restores right.
    sample_rgb = load_image_rgb(SAMPLE_IMAGE)
    flipped_path = input_dir / "flipped_sample.png"
    Image.fromarray(sample_rgb[:, ::-1, :]).save(flipped_path)

    out_left_csv = tmp_path / "left.csv"
    out_left_plot = tmp_path / "left_timeline.png"
    out_left_ov = tmp_path / "left_overlays"
    rc_left = main(
        [
            str(input_dir),
            "--eye",
            "left",
            "--mode",
            "sideways",
            "--min-yaw",
            "0",
            "--reference-dir",
            str(FIXTURES_DIR),
            "--output",
            str(out_left_csv),
            "--overlay-dir",
            str(out_left_ov),
            "--plot",
            str(out_left_plot),
        ]
    )
    assert rc_left == 0
    out_text = capsys.readouterr().out
    assert "Eye: left" in out_text
    assert (out_left_ov / "flipped_sample_overlay.png").is_file()
    assert out_left_plot.is_file()

    with out_left_csv.open(encoding="utf-8") as f:
        left_rows = list(csv.DictReader(f))
    assert len(left_rows) == 1
    assert left_rows[0]["eye"] == "left"
    assert left_rows[0]["status"] == "ok"
    assert float(left_rows[0]["head_yaw_deg"]) < -5.0

    # --mirrored --eye right on the same flipped file un-mirrors it first and measures right eye
    out_mir_csv = tmp_path / "mirrored_right.csv"
    rc_mir = main(
        [
            str(input_dir),
            "--eye",
            "right",
            "--mirrored",
            "--mode",
            "sideways",
            "--min-yaw",
            "0",
            "--reference-dir",
            str(FIXTURES_DIR),
            "--no-overlays",
            "--output",
            str(out_mir_csv),
        ]
    )
    assert rc_mir == 0
    with out_mir_csv.open(encoding="utf-8") as f:
        mir_rows = list(csv.DictReader(f))
    assert len(mir_rows) == 1
    assert mir_rows[0]["eye"] == "right"
    assert int(mir_rows[0]["rays_used"]) >= 5
    assert int(left_rows[0]["rays_used"]) >= 5
    assert float(mir_rows[0]["score"]) == pytest.approx(float(left_rows[0]["score"]), abs=1e-3)
    assert float(mir_rows[0]["head_yaw_deg"]) == pytest.approx(
        -float(left_rows[0]["head_yaw_deg"]), abs=0.2
    )


def test_reference_exclusion_handles_vanished_file_without_aborting_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unreadable or vanished files during reference exclusion become error rows, not crashes."""
    import eye_duction.cli as cli_mod

    input_dir = tmp_path / "images"
    input_dir.mkdir()
    valid_path = input_dir / SAMPLE_IMAGE.name
    shutil.copy2(SAMPLE_IMAGE, valid_path)
    copied_ref = input_dir / "dup_straight.png"
    shutil.copy2(STRAIGHT_REF, copied_ref)
    vanished = input_dir / "disappeared.png"  # never created -> OSError on stat/open

    monkeypatch.setattr(
        cli_mod,
        "list_image_files",
        lambda _d: [copied_ref, vanished, valid_path],
    )

    excluded: list[Path] = []
    records, _ = process_directory(
        input_dir,
        mode="axial",
        straight_ref_path=STRAIGHT_REF,
        other_eye_ref_path=OTHER_EYE_REF,
        excluded_refs=excluded,
    )
    assert [p.name for p in excluded] == ["dup_straight.png"]
    by_name = {r.filename: r for r in records}
    assert set(by_name) == {SAMPLE_IMAGE.name, "disappeared.png"}
    assert by_name[SAMPLE_IMAGE.name].status == "ok"
    assert by_name["disappeared.png"].status == "error"

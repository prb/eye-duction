"""Integration tests for the right-eye detector, reference calibration, and batch CLI."""

from __future__ import annotations

import csv
import math
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eye_duction.cli import build_parser, main, process_directory
from eye_duction.detector import (
    DetectionError,
    EyeDetectionResult,
    MeasuredEye,
    PoseSkippedError,
    RightEyeDetector,
    _find_medial_canthus,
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

    assert by_name["IMG_5100.png"]["mode"] == "sideways"
    assert by_name["IMG_5100.png"]["status"] == "ok"
    assert 0.2 <= float(by_name["IMG_5100.png"]["conjunctiva_gap_mm"]) <= 1.5

    # Ray counts are recorded for every measured sideways row (#25).
    for row in by_name.values():
        assert row["conjunctiva_rays_total"] == "9"
        assert 0 <= int(row["conjunctiva_rays_found"]) <= 9
        expected = "true" if int(row["conjunctiva_rays_found"]) < 3 else "false"
        assert row["check_by_eye"] == expected
    # Visible conjunctiva on a straight-ahead eye is found by most rays.
    assert int(by_name["straight_copy.jpg"]["conjunctiva_rays_found"]) >= 5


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
    shutil.copy2(SAMPLE_IMAGE, input_dir / SAMPLE_IMAGE.name)  # yaw ~ +11.5 < default 20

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
    assert rows[0]["conjunctiva_rays_found"] == ""
    assert rows[0]["conjunctiva_rays_total"] == ""
    assert rows[0]["check_by_eye"] == ""
    assert float(rows[0]["head_yaw_deg"]) > 5.0


def test_cli_rejects_sideways_pose_flags_in_axial_mode(tmp_path: Path) -> None:
    """--min-yaw and --max-pitch are rejected in axial mode and with invalid values."""
    for bad_args in (
        [str(tmp_path), "--mode", "axial", "--min-yaw", "20"],
        [str(tmp_path), "--mode", "axial", "--max-pitch", "10"],
        [str(tmp_path), "--mode", "sideways", "--min-yaw", "-5"],
        [str(tmp_path), "--mode", "sideways", "--max-pitch", "-1"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            main(bad_args)
        assert exc_info.value.code == 2

    with pytest.raises(ValueError, match="sideways mode"):
        process_directory(tmp_path, mode="axial", min_yaw_deg=20.0)
    with pytest.raises(ValueError, match="sideways mode"):
        process_directory(tmp_path, mode="axial", max_pitch_deg=15.0)


@pytest.mark.parametrize("bad_ratio", ["0", "-0.3", "nan", "inf"])
def test_cli_rejects_invalid_straight_gap_ratio(bad_ratio: str) -> None:
    """Invalid --straight-gap-ratio values fail fast in argparse with exit code 2."""
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--mode", "sideways", "--straight-gap-ratio", bad_ratio])
    assert exc_info.value.code == 2


def test_sideways_max_yaw_excludes_steep_turns(tmp_path: Path) -> None:
    """A sideways shot past --max-yaw is marked excluded but keeps its reading in the CSV."""
    shutil.copy2(SAMPLE_IMAGE, tmp_path / SAMPLE_IMAGE.name)
    out_csv = tmp_path / "out.csv"
    args = [str(tmp_path), "--mode", "sideways", "--reference-dir", str(FIXTURES_DIR)]
    args += ["--min-yaw", "1", "--max-pitch", "0", "--no-overlays", "-o", str(out_csv)]

    def _row(*extra: str) -> dict[str, str]:
        assert main([*args, *extra]) == 0
        with out_csv.open(encoding="utf-8") as f:
            return next(csv.DictReader(f))

    kept, dropped = _row(), _row("--max-yaw", "5")
    assert (kept["status"], dropped["status"]) == ("ok", "excluded_yaw")
    assert dropped["score"] == kept["score"] != ""


def test_sideways_max_yaw_must_exceed_min_yaw(tmp_path: Path) -> None:
    """A sideways --max-yaw at or below --min-yaw would drop every photo, so it is rejected."""
    with pytest.raises(SystemExit) as exc_info:
        main([str(tmp_path), "--mode", "sideways", "--max-yaw", "5"])
    assert exc_info.value.code == 2

    with pytest.raises(ValueError, match="greater than min_yaw_deg"):
        process_directory(tmp_path, mode="sideways", max_yaw_deg=20.0)
    records, _ = process_directory(tmp_path, mode="sideways", max_yaw_deg=20.0, min_yaw_deg=10.0)
    assert records == []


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
            lambda _rgb, **_kw: (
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
            lambda _rgb, **_kw: (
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
            lambda _rgb, **_kw: (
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
            lambda _rgb, **_kw: (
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
            lambda _rgb, **_kw: (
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


def test_refine_pupil_ignores_dark_shadow_outside_the_iris() -> None:
    """A darker round shadow beyond the MediaPipe iris circle never replaces the pupil (#52)."""
    import cv2

    from eye_duction.detector import _refine_pupil

    mp_lat, mp_med, mp_iris = Point2D(20.0, 60.0), Point2D(140.0, 60.0), Point2D(95.0, 60.0)
    img = np.full((120, 160), 130, dtype=np.uint8)
    cv2.circle(img, (40, 62), 8, (5,), -1)  # shadow near the outer corner

    unlimited = _refine_pupil(img, mp_lat, mp_med, mp_iris, 120.0)
    assert unlimited is not None
    assert abs(unlimited[0].x - 40.0) <= 2.0
    assert _refine_pupil(img, mp_lat, mp_med, mp_iris, 120.0, mp_iris_radius=26.0) is None

    cv2.circle(img, (97, 62), 8, (28,), -1)  # the real pupil, not quite as dark
    limited = _refine_pupil(img, mp_lat, mp_med, mp_iris, 120.0, mp_iris_radius=26.0)
    assert limited is not None
    assert abs(limited[0].x - 97.0) <= 2.0


@pytest.mark.parametrize("scale", [0.5, 1.0, 3.0])
@pytest.mark.parametrize("half_width", [1.0, 0.65])
@pytest.mark.parametrize("start_offset", [-0.2, 0.0, 0.3])
def test_find_nasal_iris_edge_round_and_narrow(
    scale: float, half_width: float, start_offset: float
) -> None:
    """The nose-side edge is found for a round iris and for one narrowed by far gaze."""
    import cv2

    from eye_duction.detector import _find_nasal_iris_edge

    r = 40.0 * scale
    size = round(240 * scale)
    cx, cy = 100.0 * scale, 120.0 * scale
    img = np.full((size, size, 3), 200, dtype=np.uint8)
    axes = (round(r * half_width), round(r))
    cv2.ellipse(img, (round(cx), round(cy)), axes, 0.0, 0.0, 360.0, (60, 80, 100), -1)
    cv2.circle(img, (round(cx), round(cy)), round(0.35 * r * half_width), (10, 10, 10), -1)

    edge = _find_nasal_iris_edge(img, Point2D(cx + start_offset * r, cy), r)
    assert edge is not None
    # Rows reach half a radius below the center, where a round iris is slightly narrower.
    assert abs(edge - (cx + axes[0])) <= 0.08 * r + 1.0


def test_find_nasal_iris_edge_returns_none_without_a_clear_edge() -> None:
    """Plain, tiny or cropped inputs give no edge rather than a guess."""
    from eye_duction.detector import _find_nasal_iris_edge

    plain = np.full((200, 200, 3), 120, dtype=np.uint8)
    assert _find_nasal_iris_edge(plain, Point2D(80.0, 100.0), 30.0) is None
    assert _find_nasal_iris_edge(plain, Point2D(80.0, 100.0), 2.0) is None
    assert _find_nasal_iris_edge(plain, Point2D(195.0, 100.0), 30.0) is None
    assert _find_nasal_iris_edge(plain, Point2D(80.0, 400.0), 30.0) is None


def test_find_nasal_iris_edge_handles_flat_midpoint() -> None:
    """A step that pauses exactly halfway gives an edge, not a division by zero."""
    from eye_duction.detector import _find_nasal_iris_edge

    img = np.full((200, 300, 3), 50, dtype=np.uint8)
    img[:, 140:160] = 100
    img[:, 160:] = 150
    edge = _find_nasal_iris_edge(img, Point2D(100.0, 100.0), 60.0)
    assert edge is not None
    assert 138.0 <= edge <= 162.0


def test_find_medial_canthus_rejects_corner_outside_the_photo() -> None:
    """A MediaPipe corner beyond the photo edge gives no corner (#54 review)."""
    from eye_duction.detector import _find_medial_canthus

    img = np.full((200, 300, 3), 150, dtype=np.uint8)
    for outside in (Point2D(120.0, -20.0), Point2D(305.0, 100.0), Point2D(120.0, 210.0)):
        assert _find_medial_canthus(img, Point2D(outside.x - 100.0, outside.y), outside) is None


def test_measure_face_on_straight_photo_is_mirror_consistent() -> None:
    """Both eyes are measured in one photo, and mirroring the photo swaps them."""
    rgb = load_image_rgb(STRAIGHT_REF)
    with RightEyeDetector(allow_download=False) as detector:
        shot = detector.measure_face_on(rgb)
        swapped = detector.measure_face_on(np.ascontiguousarray(rgb[:, ::-1, :]))
    assert shot.right_iris_edge is not None
    assert shot.left_iris_edge is not None
    assert (
        shot.right_iris_edge.x < shot.right_canthus.x < shot.left_canthus.x < shot.left_iris_edge.x
    )
    max_x = rgb.shape[1] - 1
    tolerance = 0.1 * shot.iris_width_px
    assert swapped.right_canthus.x == pytest.approx(max_x - shot.left_canthus.x, abs=tolerance)
    assert swapped.left_canthus.x == pytest.approx(max_x - shot.right_canthus.x, abs=tolerance)
    assert swapped.iris_width_px == pytest.approx(shot.iris_width_px, rel=0.05)


def test_measure_face_on_requires_both_corners_and_a_pose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a corner or a head pose, the photo is refused."""
    import eye_duction.detector as det_mod

    rgb = np.full((200, 400, 3), 150, dtype=np.uint8)
    with RightEyeDetector(allow_download=False) as detector:

        def coarse(_rgb: Any, *, eye: MeasuredEye = "right") -> Any:
            x = 100.0 if eye == "right" else 300.0
            return Point2D(x - 40, 100), Point2D(x + 40, 100), Point2D(x, 100), 15.0, True, None

        monkeypatch.setattr(detector, "_detect_coarse_landmarks", coarse)
        with pytest.raises(DetectionError, match="inner corner of the right eye"):
            detector.measure_face_on(rgb)
        monkeypatch.setattr(det_mod, "_find_medial_canthus", lambda _rgb, _lat, med: med)
        with pytest.raises(DetectionError, match="Head pose unavailable"):
            detector.measure_face_on(rgb)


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


CoarseLandmarks = tuple[Point2D, Point2D, Point2D, float, bool, HeadPose | None]


def _mirror_coarse(coarse: CoarseLandmarks, width: int) -> CoarseLandmarks:
    """Mirror coarse landmarks (and anatomical pose) as a perfectly flip-consistent detector."""
    lat, med, iris, iris_r, full_face, pose = coarse
    max_x = float(width - 1)
    mirrored_pose = (
        HeadPose(yaw_deg=-pose.yaw_deg, pitch_deg=pose.pitch_deg, roll_deg=-pose.roll_deg)
        if pose is not None
        else None
    )
    return (
        Point2D(max_x - lat.x, lat.y),
        Point2D(max_x - med.x, med.y),
        Point2D(max_x - iris.x, iris.y),
        iris_r,
        full_face,
        mirrored_pose,
    )


def test_left_eye_mirror_symmetry_axial_and_sideways(monkeypatch: pytest.MonkeyPatch) -> None:
    """Given flip-consistent landmarks, eye='left' on a flipped photo mirrors eye='right' exactly.

    MediaPipe itself is not exactly flip-equivariant, so the refinement pipeline's symmetry is
    checked with landmarks that are mirror-consistent by construction; the real detector is
    then checked to agree within a small tolerance.
    """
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
            mode="axial",
            eye="left",
        )
        # Both eyes are measured on the same images, so the STRAIGHT anchor does not depend on
        # `eye`. OTHER_EYE.png abducts the left eye, so it only anchors 0.0 for the right eye.
        assert cal_l.straight_ahead_ratio == pytest.approx(cal_r.straight_ahead_ratio, abs=1e-12)
        assert cal_r.buried_pupil_ratio is not None
        assert cal_l.buried_pupil_ratio is None
        cal_sw = calibrate_from_references(
            detector,
            straight_path=STRAIGHT_REF,
            mode="sideways",
            eye="left",
        )
        cal_sw_r = calibrate_from_references(
            detector,
            straight_path=STRAIGHT_REF,
            mode="sideways",
            eye="right",
        )
        assert cal_sw.straight_gap_over_2r == pytest.approx(cal_sw_r.straight_gap_over_2r)

        # Real detector: left eye on the flipped photo agrees closely with the right eye.
        approx_r = detector.detect_rgb(rgb, calibration=cal_r, mode="axial", eye="right")
        approx_l = detector.detect_rgb(rgb_flipped, calibration=cal_r, mode="axial", eye="left")
        assert approx_r.measurement is not None and approx_l.measurement is not None
        assert approx_l.measurement.score == pytest.approx(approx_r.measurement.score, abs=0.1)

        right_coarse = detector._detect_coarse_landmarks(rgb, eye="right")

        def _flip_consistent(img: np.ndarray, *, eye: MeasuredEye = "right") -> CoarseLandmarks:
            if eye == "left":
                assert np.array_equal(img, rgb_flipped)
                return _mirror_coarse(right_coarse, width)
            assert np.array_equal(img, rgb)
            return right_coarse

        monkeypatch.setattr(detector, "_detect_coarse_landmarks", _flip_consistent)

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


def test_both_eyes_share_one_landmark_detection_on_the_input_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both eyes of one photo use the same MediaPipe pass over the un-mirrored input (#26)."""
    rgb = load_image_rgb(STRAIGHT_REF)  # full face: both eyes in frame
    with RightEyeDetector(allow_download=False) as detector:
        real_coarse = detector._detect_coarse_landmarks
        seen: list[tuple[str, bool]] = []

        def _spy(img: np.ndarray, *, eye: MeasuredEye = "right") -> CoarseLandmarks:
            seen.append((eye, bool(np.array_equal(img, rgb))))
            return real_coarse(img, eye=eye)

        monkeypatch.setattr(detector, "_detect_coarse_landmarks", _spy)
        res_r = detector.detect_rgb(rgb, mode="axial", eye="right")
        res_l = detector.detect_rgb(rgb, mode="axial", eye="left")

    # Landmarks were always requested on the input image itself, never a mirrored copy.
    assert seen == [("right", True), ("left", True)]
    # One detection per photo means both eyes report the identical anatomical head pose.
    assert res_r.head_pose is not None and res_l.head_pose is not None
    assert res_l.head_pose == res_r.head_pose
    assert res_l.full_face == res_r.full_face
    # The two eyes sit on opposite halves of the face in the input image.
    assert res_r.geometry.pupil_center.x < res_l.geometry.pupil_center.x


def test_eye_outside_the_image_is_rejected() -> None:
    """A single-eye close-up of the right eye cannot be measured as the left eye."""
    rgb = load_image_rgb(SAMPLE_IMAGE)  # right-eye close-up; left-eye mesh is off-image
    with RightEyeDetector(allow_download=False) as detector:
        assert detector.detect_rgb(rgb, mode="axial", eye="right").measurement is not None
        with pytest.raises(DetectionError, match="left eye is not inside the image"):
            detector.detect_rgb(rgb, mode="axial", eye="left")


def test_close_up_padding_is_the_same_for_both_eyes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Padding fallbacks cover right- and left-eye close-ups in one eye-independent order.

    Both eyes of a photo must come from the same detection (#26), so the sequence of canvases
    MediaPipe sees cannot depend on `eye`.
    """
    rgb = np.full((80, 60, 3), 200, dtype=np.uint8)
    w = rgb.shape[1]

    class _NoFace:
        def __init__(self) -> None:
            self.canvases: list[np.ndarray] = []

        def detect(self, image: Any) -> SimpleNamespace:  # mp.Image
            self.canvases.append(np.asarray(image.numpy_view()).copy())
            return SimpleNamespace(face_landmarks=[], facial_transformation_matrixes=[])

        def close(self) -> None:
            pass

    seen: dict[str, list[np.ndarray]] = {}
    eyes: tuple[MeasuredEye, ...] = ("right", "left")
    with RightEyeDetector(allow_download=False) as detector:
        for eye in eyes:
            spy = _NoFace()
            monkeypatch.setattr(detector, "_landmarker", spy)
            with pytest.raises(DetectionError, match="No face landmarks"):
                detector._detect_coarse_landmarks(rgb, eye=eye)
            seen[eye] = spy.canvases
        monkeypatch.undo()

    assert len(seen["right"]) == len(seen["left"]) == 5
    for a, b in zip(seen["right"], seen["left"], strict=True):
        assert np.array_equal(a, b)
    canvases = seen["right"]
    # Right-eye close-up fallback first (gray canvas on the image right) ...
    assert canvases[1].shape[1] == w + w // 2
    assert np.all(canvases[1][:, w:] == 128) and np.all(canvases[1][:, :w] == 200)
    # ... then the mirror-image fallback for a left-eye close-up (gray on the image left).
    assert canvases[3].shape[1] == w + w // 2
    assert np.all(canvases[3][:, : w // 2] == 128) and np.all(canvases[3][:, w // 2 :] == 200)


def test_other_eye_reference_ignored_when_opposite_eye_not_abducted(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OTHER_EYE taken for the right eye must not break --eye left calibration (#27 review)."""
    with RightEyeDetector(allow_download=False) as detector:
        cal_left = calibrate_from_references(
            detector,
            straight_path=STRAIGHT_REF,
            other_eye_path=OTHER_EYE_REF,
            mode="axial",
            eye="left",
        )
        # In OTHER_EYE.png the right eye is adducted, so it is not a valid 0.0 anchor.
        assert cal_left.buried_pupil_ratio is None
        res = detector.detect_rgb(load_image_rgb(STRAIGHT_REF), calibration=cal_left, eye="left")
        assert res.measurement is not None

        calls: list[Path] = []
        real_detect_file = detector.detect_file

        def _spy(path: Path, **kwargs: Any) -> EyeDetectionResult:
            calls.append(path)
            return real_detect_file(path, **kwargs)

        monkeypatch.setattr(detector, "detect_file", _spy)
        calibrate_from_references(
            detector,
            straight_path=STRAIGHT_REF,
            other_eye_path=OTHER_EYE_REF,
            mode="sideways",
            eye="right",
        )
        assert OTHER_EYE_REF not in calls  # unused in sideways mode, so never detected

    from PIL import Image

    input_dir = tmp_path / "images"
    input_dir.mkdir()
    # Re-encoded (not byte-identical), so it is not excluded as a calibration reference.
    Image.fromarray(load_image_rgb(STRAIGHT_REF)).save(input_dir / "straight_left.jpg", quality=95)
    out_csv = tmp_path / "left_axial.csv"
    rc = main(
        [
            str(input_dir),
            "--eye",
            "left",
            "--calibrate-straight",
            str(STRAIGHT_REF),
            "--calibrate-other-eye",
            str(OTHER_EYE_REF),
            "--no-overlays",
            "--output",
            str(out_csv),
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "OTHER_EYE.png was not used for the 0.0 anchor: the right eye is not abducted" in out
    with out_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["status"] for r in rows] == ["ok"]


def test_left_eye_sideways_pose_gating_signs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Left-eye sideways gating expects negative yaw and skips positive wrong-way turns."""
    rgb = load_image_rgb(STRAIGHT_REF)
    with RightEyeDetector(allow_download=False) as detector:
        # _detect_coarse_landmarks always runs on the input image as given, so it reports the
        # anatomical pose: yaw +35 is a wrong-way turn for the left eye.
        monkeypatch.setattr(
            detector,
            "_detect_coarse_landmarks",
            lambda _rgb, **_kw: (
                Point2D(100.0, 100.0),
                Point2D(146.0, 100.0),
                Point2D(123.0, 100.0),
                10.0,
                True,
                HeadPose(yaw_deg=35.0, pitch_deg=1.0, roll_deg=0.0),
            ),
        )
        with pytest.raises(PoseSkippedError, match="head turned the wrong way") as wrong_exc:
            detector.detect_rgb(rgb, mode="sideways", eye="left", min_yaw_deg=25.0)
        assert wrong_exc.value.head_pose is not None
        assert wrong_exc.value.head_pose.yaw_deg == pytest.approx(35.0)

        # Anatomical yaw -24.9 deg -> under-turned for left eye (need <= -25)
        monkeypatch.setattr(
            detector,
            "_detect_coarse_landmarks",
            lambda _rgb, **_kw: (
                Point2D(100.0, 100.0),
                Point2D(220.0, 100.0),
                Point2D(160.0, 100.0),
                25.0,
                True,
                HeadPose(yaw_deg=-24.9, pitch_deg=0.0, roll_deg=0.0),
            ),
        )
        with pytest.raises(PoseSkippedError, match=r"need <= -25") as under_exc:
            detector.detect_rgb(rgb, mode="sideways", eye="left", min_yaw_deg=25.0)
        assert under_exc.value.head_pose is not None
        assert under_exc.value.head_pose.yaw_deg == pytest.approx(-24.9)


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
    # The left-eye run detected landmarks on the flipped pixels, the mirrored right-eye run on
    # the un-mirrored pixels. MediaPipe is not exactly flip-equivariant (on this fixture yaw
    # differs by ~4 deg and the sideways score by ~0.17), so these agree only approximately;
    # the exact invariant is checked against the original file below.
    assert float(mir_rows[0]["head_yaw_deg"]) == pytest.approx(
        -float(left_rows[0]["head_yaw_deg"]), abs=6.0
    )
    assert float(mir_rows[0]["score"]) == pytest.approx(float(left_rows[0]["score"]), abs=0.3)

    # --mirrored on the flipped file sees exactly the original pixels -> identical result.
    orig_dir = tmp_path / "original"
    orig_dir.mkdir()
    shutil.copy(SAMPLE_IMAGE, orig_dir / "flipped_sample.png")
    out_orig_csv = tmp_path / "original_right.csv"
    rc_orig = main(
        [
            str(orig_dir),
            "--eye",
            "right",
            "--mode",
            "sideways",
            "--min-yaw",
            "0",
            "--reference-dir",
            str(FIXTURES_DIR),
            "--no-overlays",
            "--output",
            str(out_orig_csv),
        ]
    )
    assert rc_orig == 0
    with out_orig_csv.open(encoding="utf-8") as f:
        orig_rows = list(csv.DictReader(f))
    assert len(orig_rows) == 1
    for col in ("score", "head_yaw_deg", "conjunctiva_rays_found", "conjunctiva_rays_total"):
        assert mir_rows[0][col] == orig_rows[0][col]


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


def test_sideways_valley1_does_not_anchor_in_outer_canthus_crease() -> None:
    """Valley 1 stays at/inside the limbus so an outer dark crease cannot seed a false rise."""
    from eye_duction.detector import _measure_two_valley_conjunctiva

    h, w = 120, 200
    roi = np.zeros((h, w, 3), dtype=np.uint8)
    roi[:, :] = (100, 130, 185)  # warm skin background (BGR)

    iris = Point2D(75.0, 60.0)
    iris_r = 32.0
    mp_lat = Point2D(25.0, 60.0)
    mp_med = Point2D(155.0, 60.0)

    # Medial sclera patch (cool white, w_n ~= 1.0)
    roi[40:78, 110:152] = (200, 200, 200)

    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - iris.x, yy - iris.y)
    lateral = xx < iris.x

    # Iris body + limbus edge (w_n ~= 0.40)
    roi[dist <= iris_r + 1.2] = (80, 80, 80)

    # Darker crease at r_edge + 1.2..2.1 px (inside old +0.06r=1.92 px, outside new +0.02r=0.64 px),
    # followed by dim cool lid shadow (w_n ~= 0.37: darker than limbus, brighter than the crease)
    # and a dark outer edge so Valley 2 would also pass if Valley 1 anchored in the crease.
    roi[lateral & (dist > iris_r + 1.2) & (dist <= iris_r + 2.1)] = (10, 10, 10)
    roi[lateral & (dist > iris_r + 2.1) & (dist <= iris_r + 9.0)] = (74, 74, 74)
    roi[lateral & (dist > iris_r + 9.0) & (dist <= iris_r + 14.0)] = (10, 10, 10)

    details = _measure_two_valley_conjunctiva(
        roi_clean_bgr=roi,
        mp_lat_roi=mp_lat,
        mp_med_roi=mp_med,
        iris_roi=iris,
        iris_radius=iris_r,
    )
    assert details.measurement.gap_px == 0.0
    assert details.measurement.valid_rays == 0


def test_sideways_preserves_thin_sclera_band_starting_past_fitted_radius() -> None:
    """A thin (3-4 px) sclera sliver rising ~2 px outside fitted r_edge must not become 0.00."""
    from eye_duction.detector import _measure_two_valley_conjunctiva

    h, w = 120, 200
    roi = np.zeros((h, w, 3), dtype=np.uint8)
    roi[:, :] = (100, 130, 185)  # warm skin background (BGR)

    iris = Point2D(75.0, 60.0)
    iris_r = 27.0
    mp_lat = Point2D(36.0, 60.0)
    mp_med = Point2D(148.0, 60.0)

    # Medial sclera patch (cool bright white)
    roi[45:72, 104:142] = (195, 200, 205)

    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - iris.x, yy - iris.y)
    lateral = xx < iris.x

    # Dark limbus extending ~2 px past fitted radius (e.g. slight radius under-estimate)
    roi[dist <= iris_r + 2.3] = (48, 46, 44)
    # Thin ~3.5 px cool sclera sliver rising ~2 px outside fitted r_edge, then dark lid edge
    roi[lateral & (dist > iris_r + 2.3) & (dist <= iris_r + 6.0)] = (165, 170, 175)
    roi[lateral & (dist > iris_r + 6.0) & (dist <= iris_r + 10.0)] = (45, 50, 65)

    details = _measure_two_valley_conjunctiva(
        roi_clean_bgr=roi,
        mp_lat_roi=mp_lat,
        mp_med_roi=mp_med,
        iris_roi=iris,
        iris_radius=iris_r,
    )
    assert details.measurement.valid_rays >= 3
    assert 2.5 <= details.measurement.gap_px <= 5.5


def test_sideways_overlay_omits_orange_wedge_when_gap_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Overlays draw the orange sclera wedge only when gap_px > 0 and note when no gap is found."""
    import cv2

    from eye_duction.detector import EquatorRaySpan, SidewaysDetectionDetails
    from eye_duction.geometry import EyeGeometry, SidewaysMeasurement

    rgb = np.full((120, 160, 3), 128, dtype=np.uint8)
    geom = EyeGeometry(
        lateral_canthus=Point2D(30.0, 60.0),
        medial_canthus=Point2D(130.0, 60.0),
        pupil_center=Point2D(70.0, 60.0),
        pupil_radius=8.0,
        iris_center=Point2D(70.0, 60.0),
        iris_radius=22.0,
    )
    spans = tuple(EquatorRaySpan(float(y), 22.0, 30.0, True) for y in (-2, 0, 2))
    orig_put_text = cv2.putText

    def _render_check(gap_px: float, valid_rays: int) -> tuple[int, list[str]]:
        drawn_text: list[str] = []

        def _capture_text(img: Any, text: str, *args: Any, **kwargs: Any) -> Any:
            drawn_text.append(text)
            return orig_put_text(img, text, *args, **kwargs)

        monkeypatch.setattr(cv2, "putText", _capture_text)
        sw = SidewaysDetectionDetails(
            measurement=SidewaysMeasurement(
                gap_px=gap_px,
                iris_radius_px=22.0,
                gap_over_2r=gap_px / 44.0,
                est_mm=gap_px * 11.7 / 44.0,
                score=min(4.0, (gap_px / 44.0) / 0.35 * 4.0),
                score_raw=(gap_px / 44.0) / 0.35 * 4.0,
                valid_rays=valid_rays,
                total_rays=9,
            ),
            ray_spans=spans,
            axis_u=(1.0, 0.0),
            axis_n=(0.0, 1.0),
        )
        res = EyeDetectionResult(
            geometry=geom,
            measurement=None,
            roi_bounds=(0, 0, 160, 120),
            full_face=True,
            pupil_refined=True,
            iris_refined=True,
            lateral_canthus_refined=False,
            medial_canthus_refined=False,
            head_pose=None,
            lateral_sclera_area_ratio=0.0,
            fissure_mask_roi=None,
            sideways=sw,
        )
        overlay = render_debug_overlay(rgb, res)
        # Orange wedge is BGR (0, 180, 255); exclude the yellow pupil ring (0, 255, 255).
        is_orange = (
            (overlay[:, :, 0] < 20)
            & (overlay[:, :, 1] >= 150)
            & (overlay[:, :, 1] <= 210)
            & (overlay[:, :, 2] > 235)
        )
        return int(np.count_nonzero(is_orange)), drawn_text

    zero_orange, zero_text = _render_check(gap_px=0.0, valid_rays=3)
    assert zero_orange == 0
    assert any("Sclera rays: 3/9 (no gap found)" in line for line in zero_text)

    pos_orange, pos_text = _render_check(gap_px=8.0, valid_rays=3)
    assert pos_orange > 50
    assert any("Rays: 3/9" in line and "no gap found" not in line for line in pos_text)


@pytest.mark.parametrize(
    ("beyond_is_skin", "expected_gap"), [(True, (3.0, 7.0)), (False, (12, 18))]
)
def test_sideways_ray_stops_at_lid_crease_but_crosses_vessels(
    beyond_is_skin: bool, expected_gap: tuple[float, float]
) -> None:
    """The same dip ends the ray when skin lies beyond it, but not when sclera does (#25)."""
    from eye_duction.detector import _measure_two_valley_conjunctiva

    h, w = 120, 200
    roi = np.zeros((h, w, 3), dtype=np.uint8)
    roi[:, :] = (100, 130, 185)  # warm skin background (BGR)
    iris, iris_r = Point2D(75.0, 60.0), 27.0
    roi[45:72, 104:142] = (195, 200, 205)  # medial sclera

    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - iris.x, yy - iris.y)
    lateral = xx < iris.x
    # Dim pink lid tissue that still passes the per-pixel "cool enough" limit, or more sclera.
    beyond = (118, 148, 172) if beyond_is_skin else (165, 170, 175)
    roi[lateral & (dist > iris_r) & (dist <= iris_r + 16.0)] = beyond
    roi[lateral & (dist > iris_r) & (dist <= iris_r + 5.0)] = (165, 170, 175)
    roi[lateral & (dist > iris_r + 5.0) & (dist <= iris_r + 7.0)] = (85, 90, 95)
    roi[lateral & (dist > iris_r + 16.0) & (dist <= iris_r + 22.0)] = (30, 32, 40)
    roi[dist <= iris_r] = (48, 46, 44)

    m = _measure_two_valley_conjunctiva(
        roi_clean_bgr=roi,
        mp_lat_roi=Point2D(36.0, 60.0),
        mp_med_roi=Point2D(148.0, 60.0),
        iris_roi=iris,
        iris_radius=iris_r,
    ).measurement
    assert m.valid_rays >= 7
    assert expected_gap[0] <= m.gap_px <= expected_gap[1]


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("has_wedge", [True, False])
def test_sideways_measures_dim_wedge_that_meets_skin_of_similar_brightness(
    has_wedge: bool, scale: int
) -> None:
    """A dim sclera wedge with no dark crease beyond it is measured, not reported as 0.00 (#48)."""
    from eye_duction.detector import _measure_two_valley_conjunctiva

    h, w = 120 * scale, 200 * scale
    roi = np.zeros((h, w, 3), dtype=np.uint8)
    roi[:, :] = (100, 130, 185)  # warm skin (BGR); its darkest channel is ~0.51 of the sclera's
    iris, iris_r = Point2D(75.0 * scale, 60.0 * scale), 27.0 * scale
    roi[45 * scale : 72 * scale, 104 * scale : 142 * scale] = (195, 200, 205)  # medial sclera

    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - iris.x, yy - iris.y)
    if has_wedge:
        # Rises only ~0.12 above the iris (0.43 -> 0.55), then falls ~0.04 to skin.
        roi[(xx < iris.x) & (dist <= iris_r + 5.0 * scale)] = (108, 112, 118)
    roi[dist <= iris_r] = (84, 86, 88)

    m = _measure_two_valley_conjunctiva(
        roi_clean_bgr=roi,
        mp_lat_roi=Point2D(36.0 * scale, 60.0 * scale),
        mp_med_roi=Point2D(148.0 * scale, 60.0 * scale),
        iris_roi=iris,
        iris_radius=iris_r,
    ).measurement
    if has_wedge:
        assert m.valid_rays >= 7
        assert m.gap_px / scale == pytest.approx(5.0, abs=1.5)
    else:
        assert m.gap_px == 0.0


def test_oblique_iris_fit_allows_for_foreshortened_eye_width() -> None:
    """At a steep head turn the iris can exceed 30% of the apparent eye width (#25)."""
    from eye_duction.detector import _refine_iris_oblique

    yy, xx = np.ogrid[:140, :160]
    red = np.full((140, 160), 180, dtype=np.uint8)
    red[np.hypot(xx - 80, yy - 70) <= 28.0] = 60
    fit = _refine_iris_oblique(red, Point2D(80.0, 70.0), 8.0, 82.0)  # 0.30 * 82 = 24.6
    assert fit is not None
    assert fit[1] == pytest.approx(28.0, abs=1.0)


def test_oblique_iris_floor_prevents_undersized_fit_without_shrinking_large_iris() -> None:
    """One-sided mp_iris_radius floor blocks undersized inner edges but never shrinks true fits."""
    from eye_duction.detector import _refine_iris_oblique

    yy, xx = np.ogrid[:140, :160]
    dist = np.hypot(xx - 80.0, yy - 70.0)

    # 1. Two-step iris (strong inner collarette at r=21, outer limbus at r=27): unconstrained
    #    gradient locks onto the sharper inner ring (21), while mp_iris_radius=27 enforces
    #    the lower floor (round(0.95 * 27) = 26) and recovers the true outer limbus (27).
    two_step = np.full((140, 160), 210, dtype=np.uint8)
    two_step[dist <= 27.0] = 140
    two_step[dist <= 21.0] = 30
    unconstrained = _refine_iris_oblique(two_step, Point2D(80.0, 70.0), 8.0, 110.0)
    floored = _refine_iris_oblique(two_step, Point2D(80.0, 70.0), 8.0, 110.0, mp_iris_radius=27.0)
    assert unconstrained is not None and floored is not None
    assert unconstrained[1] == pytest.approx(21.0, abs=1.0)
    assert floored[1] == pytest.approx(27.0, abs=1.0)

    # 2. Steep-yaw underestimate (real iris r=27, MediaPipe underestimates at 20.5): the
    #    one-sided floor must never pull the valid gradient fit downward.
    single_edge = np.full((140, 160), 190, dtype=np.uint8)
    single_edge[dist <= 27.0] = 55
    steep_fit = _refine_iris_oblique(
        single_edge, Point2D(80.0, 70.0), 8.0, 95.0, mp_iris_radius=20.5
    )
    assert steep_fit is not None
    assert steep_fit[1] == pytest.approx(27.0, abs=1.0)


@given(
    pupil_r=st.floats(min_value=2.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    eye_w=st.floats(min_value=40.0, max_value=400.0, allow_nan=False, allow_infinity=False),
    mp_r1=st.one_of(
        st.none(),
        st.floats(min_value=-10.0, max_value=200.0),
    ),
    mp_r2=st.floats(min_value=0.1, max_value=200.0, allow_nan=False, allow_infinity=False),
)
def test_oblique_iris_radius_bounds_properties(
    pupil_r: float,
    eye_w: float,
    mp_r1: float | None,
    mp_r2: float,
) -> None:
    """The one-sided floor never collapses a valid window and is monotone in mp_iris_radius."""
    from eye_duction.detector import _oblique_iris_radius_bounds

    base = _oblique_iris_radius_bounds(pupil_r, eye_w, mp_iris_radius=None)
    with_r1 = _oblique_iris_radius_bounds(pupil_r, eye_w, mp_iris_radius=mp_r1)
    if base is None:
        assert with_r1 is None
        return

    assert with_r1 is not None
    base_min, base_max = base
    r1_min, r1_max = with_r1
    assert r1_max == base_max
    assert base_min <= r1_min <= r1_max - 3

    if mp_r1 is not None and math.isfinite(mp_r1) and mp_r1 > 0.0:
        with_r2 = _oblique_iris_radius_bounds(pupil_r, eye_w, mp_iris_radius=mp_r2)
        assert with_r2 is not None
        if mp_r2 >= mp_r1:
            assert with_r2[0] >= r1_min
        else:
            assert with_r2[0] <= r1_min


def test_sideways_axis_fan_rejects_narrow_angle_artifact_and_prefers_zero_on_tie() -> None:
    """Median across the tilt fan damps narrow-angle corner artifacts and keeps 0 deg on ties."""
    from eye_duction.detector import _measure_two_valley_conjunctiva

    h, w = 120, 200
    iris = Point2D(75.0, 60.0)
    iris_r = 27.0
    mp_lat = Point2D(36.0, 60.0)
    mp_med = Point2D(148.0, 60.0)

    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - iris.x, yy - iris.y)
    lateral = xx < iris.x

    # 1. Buried eye with a narrow 2-px bright glint right at the bottom edge of the equator
    #    band (y = 64..65). A single un-fanned 0 deg sweep catches >= 3 rays and reports a
    #    false gap, while the majority of the (-3..+3 deg) tilt fan stays clear and returns 0.0.
    roi_buried = np.zeros((h, w, 3), dtype=np.uint8)
    roi_buried[:, :] = (100, 130, 185)  # warm skin background
    roi_buried[45:72, 104:142] = (195, 200, 205)  # medial sclera
    roi_buried[dist <= iris_r] = (48, 46, 44)
    roi_buried[64:66, 42:49] = (175, 180, 185)
    roi_buried[64:66, 37:42] = (35, 38, 45)

    single = _measure_two_valley_conjunctiva(
        roi_clean_bgr=roi_buried,
        mp_lat_roi=mp_lat,
        mp_med_roi=mp_med,
        iris_roi=iris,
        iris_radius=iris_r,
        axis_fan_deg=(0.0,),
    )
    fanned = _measure_two_valley_conjunctiva(
        roi_clean_bgr=roi_buried,
        mp_lat_roi=mp_lat,
        mp_med_roi=mp_med,
        iris_roi=iris,
        iris_radius=iris_r,
    )
    assert single.measurement.gap_px > 0.0
    assert fanned.measurement.gap_px == 0.0

    # 2. Radially symmetric real sclera band: all fan angles agree, so tie-breaking selects 0 deg.
    roi_sym = np.zeros((h, w, 3), dtype=np.uint8)
    roi_sym[:, :] = (100, 130, 185)
    roi_sym[45:72, 104:142] = (195, 200, 205)
    roi_sym[lateral & (dist > iris_r) & (dist <= iris_r + 6.0)] = (175, 180, 185)
    roi_sym[lateral & (dist > iris_r + 6.0) & (dist <= iris_r + 11.0)] = (35, 38, 45)
    roi_sym[dist <= iris_r] = (48, 46, 44)

    sym_res = _measure_two_valley_conjunctiva(
        roi_clean_bgr=roi_sym,
        mp_lat_roi=mp_lat,
        mp_med_roi=mp_med,
        iris_roi=iris,
        iris_radius=iris_r,
    )
    assert sym_res.measurement.gap_px >= 4.0
    assert sym_res.axis_u == pytest.approx((1.0, 0.0), abs=1e-9)

    with pytest.raises(ValueError, match="at least one angle"):
        _measure_two_valley_conjunctiva(
            roi_clean_bgr=roi_sym,
            mp_lat_roi=mp_lat,
            mp_med_roi=mp_med,
            iris_roi=iris,
            iris_radius=iris_r,
            axis_fan_deg=(),
        )


def _inner_corner_scene(scale: int = 1, *, has_wedge: bool = True) -> np.ndarray:
    """Right-eye inner corner: a red wedge with a shiny spot, its tip at (200, 100) * scale."""
    s = scale
    rgb = np.full((200 * s, 300 * s, 3), (205, 150, 130), dtype=np.uint8)
    if has_wedge:
        pts = np.array([[200, 100], [80, 40], [80, 112]], dtype=np.int32) * s
        cv2.fillPoly(rgb, [pts], (150, 60, 55))
        cv2.circle(rgb, (170 * s, 96 * s), 3 * s, (250, 240, 240), -1)
    # Shading across the nose must not move the corner.
    shade = np.linspace(1.0, 0.6, rgb.shape[1], dtype=np.float32)[None, :, None]
    shaded: np.ndarray = np.clip(rgb.astype(np.float32) * shade, 0, 255).astype(np.uint8)
    return shaded


@pytest.mark.parametrize("scale", [1, 2, 3])
def test_medial_canthus_found_from_inexact_landmarks(scale: int) -> None:
    scene = _inner_corner_scene(scale)
    lat = Point2D(40.0 * scale, 100.0 * scale)
    xs = []
    for dx, dy in ((-12.0, 6.0), (0.0, 0.0), (8.0, -4.0)):
        med = Point2D((200.0 + dx) * scale, (100.0 + dy) * scale)
        found = _find_medial_canthus(scene, lat, med)
        assert found is not None
        assert found.x / scale == pytest.approx(200.0, abs=0.04 * 160.0)
        assert found.y / scale == pytest.approx(100.0, abs=0.04 * 160.0)
        xs.append(found.x / scale)
    # The answer must come from the image, not from where the search started.
    assert max(xs) - min(xs) <= 3.0


def test_medial_canthus_is_none_without_a_wedge() -> None:
    scene = _inner_corner_scene(has_wedge=False)
    assert _find_medial_canthus(scene, Point2D(40.0, 100.0), Point2D(200.0, 100.0)) is None
    tiny = Point2D(199.0, 100.0)
    assert _find_medial_canthus(scene, tiny, Point2D(200.0, 100.0)) is None


def test_write_csv_keeps_full_precision_while_display_rounds_scores(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CSV preserves extra digits for downstream math; CLI display rounds scores to 1 decimal."""
    from dataclasses import replace
    from datetime import UTC, datetime

    from eye_duction.cli import TimeSeriesRecord, _print_daily_summary, _print_summary, write_csv
    from eye_duction.geometry import Calibration
    from eye_duction.trend import aggregate_by_day

    rec1 = TimeSeriesRecord(
        timestamp=datetime(2026, 12, 18, 9, 0, tzinfo=UTC),
        timestamp_source="exif",
        filename="sample1.png",
        status="ok",
        error="",
        score=1.26,
        score_raw=1.26,
        pupil_rel_pos=0.31234,
        conjunctiva_score=1.26,
        lateral_sclera_px=5.4321,
        lateral_sclera_ratio=0.12345,
        lateral_sclera_area_ratio=0.09876,
        eye_width_px=112.345,
        iris_radius_px=27.654,
        head_yaw_deg=32.456,
        head_pitch_deg=-3.456,
        head_roll_deg=1.234,
        full_face=True,
        pupil_refined=True,
        iris_refined=True,
        lateral_canthus_refined=True,
        medial_canthus_refined=True,
        mode="sideways",
        eye="right",
        conjunctiva_gap_mm=1.0678,
        conjunctiva_rays_found=8,
        conjunctiva_rays_total=9,
    )
    rec2 = replace(
        rec1,
        timestamp=datetime(2026, 12, 18, 9, 5, tzinfo=UTC),
        filename="sample2.png",
        score=1.29,
        score_raw=1.29,
    )
    out = tmp_path / "m.csv"
    write_csv([rec1], out)
    with out.open(encoding="utf-8") as f:
        (row,) = csv.DictReader(f)

    assert row["score"] == "1.260"
    assert row["conjunctiva_gap_mm"] == "1.07"
    assert row["head_yaw_deg"] == "32.46"

    _print_summary([rec1], Calibration(straight_gap_over_2r=0.293), None, None, mode="sideways")
    summary_out = capsys.readouterr().out
    assert " 1.3 " in summary_out or " 1.3  " in summary_out
    assert "+32d" in summary_out

    aggs = aggregate_by_day([rec1.timestamp, rec2.timestamp], [1.26, 1.29])
    _print_daily_summary(aggs, "mean")
    daily_out = capsys.readouterr().out
    assert "1.3-1.3" in daily_out
    assert "0.02" in daily_out


def test_cli_trend_prints_interval_scope_note(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI prints what trend intervals cover whenever a trend summary is shown (#65)."""
    from datetime import UTC, datetime, timedelta

    import eye_duction.cli as cli_mod
    from eye_duction.cli import TimeSeriesRecord
    from eye_duction.geometry import Calibration
    from eye_duction.plotting import TREND_INTERVAL_NOTE

    t0 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    fake_records = [
        TimeSeriesRecord(
            timestamp=t0 + timedelta(days=day),
            timestamp_source="exif",
            filename=f"d{day}.png",
            status="ok",
            error="",
            score=2.0 - 0.2 * day,
            score_raw=2.0 - 0.2 * day,
            pupil_rel_pos=None,
            conjunctiva_score=2.0 - 0.2 * day,
            lateral_sclera_px=5.0,
            lateral_sclera_ratio=0.1,
            lateral_sclera_area_ratio=None,
            eye_width_px=120.0,
            iris_radius_px=27.0,
            head_yaw_deg=32.0,
            head_pitch_deg=0.0,
            head_roll_deg=0.0,
            full_face=True,
            pupil_refined=True,
            iris_refined=True,
            lateral_canthus_refined=False,
            medial_canthus_refined=False,
            mode="sideways",
            eye="right",
            conjunctiva_gap_mm=1.2,
            conjunctiva_rays_found=8,
            conjunctiva_rays_total=9,
        )
        for day in range(4)
    ]

    def _fake_process(*_args: Any, **_kwargs: Any) -> tuple[list[TimeSeriesRecord], Calibration]:
        return fake_records, Calibration(straight_gap_over_2r=0.3)

    monkeypatch.setattr(cli_mod, "process_directory", _fake_process)
    base_args = [
        str(tmp_path),
        "--mode",
        "sideways",
        "--no-calibrate",
        "--no-overlays",
        "--output",
        str(tmp_path / "m.csv"),
    ]
    assert main(base_args) == 0
    out = capsys.readouterr().out
    assert TREND_INTERVAL_NOTE in out

    assert main([*base_args, "--no-trend"]) == 0
    out_no_trend = capsys.readouterr().out
    assert TREND_INTERVAL_NOTE not in out_no_trend

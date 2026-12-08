"""Integration tests for the right-eye detector, reference calibration, and batch CLI."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import pytest

from eye_duction.cli import build_parser, main
from eye_duction.detector import RightEyeDetector, calibrate_from_references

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
        assert straight_r.pupil_refined is True
        assert straight_r.iris_refined is True
        assert straight_r.full_face is True
        assert straight_r.head_pose is not None
        assert abs(straight_r.head_pose.yaw_deg) < 3.0
        assert 3.5 <= straight_r.measurement.score <= 4.0

        other_mirrored = detector.detect_file(OTHER_EYE_REF, mirrored=True, calibration=cal)
        assert other_mirrored.pupil_refined is True
        assert other_mirrored.iris_refined is True
        assert other_mirrored.head_pose is not None
        assert abs(other_mirrored.head_pose.yaw_deg) < 3.0
        assert other_mirrored.measurement.score == 0.0

        sample = detector.detect_file(SAMPLE_IMAGE, calibration=cal)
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
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    shutil.copy2(STRAIGHT_REF, input_dir / STRAIGHT_REF.name)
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
    assert (overlay_dir / "STRAIGHT_overlay.png").is_file()
    assert (overlay_dir / "IMG_5100_overlay.png").is_file()
    assert plot_path.is_file()

    with out_csv.open(encoding="utf-8") as f:
        by_name = {r["filename"]: r for r in csv.DictReader(f)}
    assert by_name["STRAIGHT.png"]["status"] == "ok"
    assert by_name["STRAIGHT.png"]["full_face"] == "true"
    assert abs(float(by_name["STRAIGHT.png"]["head_yaw_deg"])) < 3.0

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

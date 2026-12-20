"""Tests for the photo quality report."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from eye_duction.cli import TimeSeriesRecord, process_directory
from eye_duction.detector import MeasuredEye
from eye_duction.quality import (
    PhotoQuality,
    SittingQuality,
    assess_quality,
    format_report,
    main,
)
from eye_duction.trend import aggregate_by_day, group_by_sitting

FIXTURES_DIR = Path(__file__).parent / "fixtures"
T0 = datetime(2026, 12, 15, 9, 30, tzinfo=UTC)


def _rec(
    name: str,
    eye: MeasuredEye,
    *,
    status: str = "ok",
    error: str = "",
    yaw: float | None = None,
    pitch: float | None = 0.0,
    width: float | None = 120.0,
    score: float | None = None,
    rays: int | None = None,
    at: datetime = T0,
) -> TimeSeriesRecord:
    return TimeSeriesRecord(
        timestamp=at,
        timestamp_source="filename",
        filename=name,
        status=status,
        error=error,
        score=score,
        score_raw=score,
        pupil_rel_pos=None,
        conjunctiva_score=None,
        lateral_sclera_px=None,
        lateral_sclera_ratio=None,
        lateral_sclera_area_ratio=None,
        eye_width_px=width,
        iris_radius_px=None,
        head_yaw_deg=yaw,
        head_pitch_deg=pitch,
        head_roll_deg=None,
        full_face=None,
        pupil_refined=None,
        iris_refined=None,
        lateral_canthus_refined=None,
        medial_canthus_refined=None,
        mode="sideways",
        eye=eye,
        conjunctiva_rays_found=rays,
        conjunctiva_rays_total=None if rays is None else 9,
    )


Pair = tuple[TimeSeriesRecord, TimeSeriesRecord]


def _turned(
    name: str, yaw: float, *, score: float = 1.2, width: float = 120.0, at: datetime = T0
) -> Pair:
    """Records for a measured photo: ok for the eye turned away from, wrong way for the other."""
    ok_eye: MeasuredEye = "right" if yaw > 0 else "left"
    other: MeasuredEye = "left" if yaw > 0 else "right"
    ok = _rec(name, ok_eye, yaw=yaw, score=score, width=width, at=at)
    wrong = _rec(
        name, other, status="skipped", error="head turned the wrong way", yaw=yaw, width=40.0, at=at
    )
    return (ok, wrong) if ok_eye == "right" else (wrong, ok)


def _assess(*pairs: Pair) -> list[SittingQuality]:
    return assess_quality([p[0] for p in pairs], [p[1] for p in pairs])


def _only(*pairs: Pair) -> PhotoQuality:
    (sitting,) = _assess(*pairs)
    (photo,) = sitting.photos
    return photo


def test_photos_turned_for_either_eye_are_ok_not_wrong_way() -> None:
    (sitting,) = _assess(_turned("r.jpg", 32.0), _turned("l.jpg", -32.0))
    assert [(p.filename, p.eye, p.status, p.advice) for p in sitting.photos] == [
        ("l.jpg", "left", "OK", ()),
        ("r.jpg", "right", "OK", ()),
    ]
    assert (sitting.usable("right"), sitting.usable("left")) == (1, 1)


def test_sittings_and_photos_are_newest_first() -> None:
    day = timedelta(days=1)
    sittings = _assess(
        _turned("a.jpg", 30.0, at=T0 - day),
        _turned("b.jpg", 30.0),
        _turned("c.jpg", 30.0),  # same minute: later in the series means newer
        _turned("d.jpg", 30.0, at=T0 + timedelta(minutes=10)),
    )
    assert [[p.filename for p in s.photos] for s in sittings] == [
        ["d.jpg", "c.jpg", "b.jpg"],
        ["a.jpg"],
    ]


def test_facing_camera_is_info() -> None:
    error = "head not turned enough (yaw +3.0 deg)"
    photo = _only(
        (
            _rec("f.jpg", "right", status="skipped", error=error, yaw=3.0),
            _rec("f.jpg", "left", status="skipped", error=error, yaw=3.0),
        )
    )
    assert (photo.eye, photo.status, photo.advice) == (None, "INFO", ("facing the camera",))


@pytest.mark.parametrize(
    ("status", "error", "yaw", "pitch", "expected"),
    [
        ("skipped", "head not turned enough (yaw -21.5 deg)", -21.5, 0.0, "turn further"),
        ("skipped", "head pitched (pitch -18.2 deg; limit +/-15 deg)", -30.0, -18.2, "tilted 18°"),
        ("error", "Detected eye width too small for sideways mode (65 px)", None, None, "narrow"),
        ("error", "Sideways mode requires a refined pupil detection", None, None, "pupil"),
        ("error", "Sideways mode could not fit oblique iris boundary", None, None, "iris edge"),
        ("error", "something new went wrong", None, None, "something new went wrong"),
    ],
)
def test_unusable_photo_gets_advice_for_the_eye_it_was_turned_for(
    status: str, error: str, yaw: float | None, pitch: float | None, expected: str
) -> None:
    """An error record has no pose, so the eye comes from the other eye's record."""
    left = _rec("x.jpg", "left", status=status, error=error, yaw=yaw, pitch=pitch)
    right = _rec("x.jpg", "right", status="skipped", error="wrong way", yaw=yaw or -45.0)
    photo = _only((right, left))
    assert (photo.eye, photo.status) == ("left", "RETAKE")
    assert expected in photo.advice[0]


def test_no_face_is_reported_once_without_an_eye() -> None:
    error = "No face landmarks detected"
    photo = _only(
        (
            _rec("n.jpg", "right", status="error", error=error),
            _rec("n.jpg", "left", status="error", error=error),
        )
    )
    assert (photo.eye, photo.status, len(photo.advice)) == (None, "RETAKE", 1)


def test_doubtful_photos_are_checked_but_usable() -> None:
    (sitting,) = _assess(_turned("steep.jpg", 45.0), _turned("narrow.jpg", -32.0, width=83.0))
    narrow, steep = sitting.photos
    assert steep.status == narrow.status == "CHECK"
    assert "head turn 45° is steep" in steep.advice[0]
    assert "83 px, need 80" in narrow.advice[0]
    assert (sitting.usable("right"), sitting.usable("left")) == (1, 1)


@pytest.mark.parametrize(("rays", "flagged"), [(0, True), (2, True), (3, False), (9, False)])
def test_zero_without_enough_rays_is_checked_by_eye_but_usable(rays: int, flagged: bool) -> None:
    """A 0.00 that only means "no white found" is kept, with a request to look at the photo."""
    rec = _rec("z.jpg", "right", yaw=30.0, score=0.0 if flagged else 0.8, rays=rays)
    other = _rec("z.jpg", "left", status="skipped", error="wrong way", yaw=30.0)
    (sitting,) = _assess((rec, other))
    (photo,) = sitting.photos
    assert rec.check_by_eye is flagged
    assert photo.status == ("CHECK" if flagged else "OK")
    assert photo.flags == (("no white found",) if flagged else ())
    assert sitting.usable("right") == 1


def test_check_by_eye_is_unknown_without_ray_counts() -> None:
    """Axial and unmeasured photos have no rays, so the flag stays empty."""
    assert _rec("a.jpg", "right", score=0.0).check_by_eye is None


def test_score_disagreement_needs_same_eye_sitting_and_similar_turn() -> None:
    (sitting,) = _assess(_turned("a.jpg", 30.0, score=0.8), _turned("b.jpg", 31.0, score=1.5))
    assert [p.status for p in sitting.photos] == ["CHECK", "CHECK"]

    unrelated = (
        _turned("turn.jpg", 38.0, score=1.5),
        _turned("eye.jpg", -30.0, score=1.5),
        _turned("day.jpg", 30.0, score=1.5, at=T0 + timedelta(days=1)),
    )
    for other in unrelated:
        sittings = _assess(_turned("a.jpg", 30.0, score=0.8), other)
        assert all(p.status == "OK" for s in sittings for p in s.photos)


def test_mismatched_records_are_rejected() -> None:
    with pytest.raises(ValueError, match="same photos"):
        assess_quality([_turned("a.jpg", 30.0)[0]], [_turned("b.jpg", 30.0)[1]])


def test_report_layout() -> None:
    (sitting,) = _assess(
        _turned("Photo on 12-15-26 at 9.32\N{NARROW NO-BREAK SPACE}AM.jpg", 45.0),
        _turned("Photo on 12-15-26 at 9.42\N{NARROW NO-BREAK SPACE}AM #2.jpg", -30.0),
        _turned("selfie.png", 30.0),
    )
    assert format_report([sitting]).splitlines() == [
        "Dec 15, 2026: right 2 usable, left 1 usable, 1 to check, 0 to retake",
        "",
        "  selfie.png  right  OK",
        "  9.42 AM #2  left   OK",
        "  9.32 AM     right  CHECK   head turn 45° is steep: turn less, aim for 30-35°",
    ]


@given(st.lists(st.integers(min_value=0, max_value=10_000), max_size=30))
def test_sitting_groups_partition_items_in_order(minutes: list[int]) -> None:
    stamps = [T0 + timedelta(minutes=m) for m in minutes]
    groups = group_by_sitting(stamps, timestamp=lambda t: t)
    assert [t for _, members in groups for t in members] == sorted(stamps)
    daily = aggregate_by_day(stamps, [0.0] * len(stamps))
    assert [(a.day, a.count) for a in daily] == [(d, len(m)) for d, m in groups]


def test_cli_end_to_end_and_latest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    shutil.copy(FIXTURES_DIR / "IMG_5100.png", tmp_path / "older.png")
    # Unreadable, but dated by name: newer than the fixture, so it is the latest sitting.
    (tmp_path / "Photo on 12-15-26 at 9.32 AM.jpg").write_bytes(b"not an image")
    args = [str(tmp_path), "--reference-dir", str(tmp_path / "none")]
    before = sorted(tmp_path.iterdir())

    assert main(args) == 0
    out = capsys.readouterr().out
    assert out.index("9.32 AM") < out.index("older.png")
    assert "RETAKE" in out

    assert main([*args, "--latest"]) == 0
    out = capsys.readouterr().out
    assert "9.32 AM" in out
    assert "older.png" not in out
    assert sorted(tmp_path.iterdir()) == before  # read-only


def test_damaged_old_photo_is_not_dated_today(tmp_path: Path) -> None:
    (tmp_path / "Photo on 12-8-25 at 2.15 PM.jpg").write_bytes(b"not an image")
    records, _ = process_directory(tmp_path, mode="sideways")
    assert records[0].timestamp.date().isoformat() == "2025-12-08"


def test_cli_missing_or_empty_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(tmp_path / "missing")]) == 1
    assert main([str(tmp_path)]) == 1
    assert "No supported images" in capsys.readouterr().err

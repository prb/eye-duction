"""Tests for EXIF/XMP/Photo Booth filename/mtime capture timestamp extraction."""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from PIL import Image, PngImagePlugin

from eye_duction.cli import _sort_key
from eye_duction.metadata import (
    extract_capture_timestamp,
    parse_exif_datetime,
    parse_offset_string,
    parse_photo_booth_filename,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
SAMPLE_IMAGE = FIXTURES_DIR / "IMG_5100.png"


@given(
    sign=st.sampled_from(["+", "-"]),
    hours=st.integers(min_value=0, max_value=14),
    minutes=st.sampled_from([0, 15, 30, 45]),
)
def test_parse_offset_roundtrip(sign: str, hours: int, minutes: int) -> None:
    """Valid +/-HH:MM timezone offsets parse to the expected UTC delta."""
    text = f"{sign}{hours:02d}:{minutes:02d}"
    tz = parse_offset_string(text)
    assert tz is not None
    expected_minutes = (1 if sign == "+" else -1) * (hours * 60 + minutes)
    assert tz.utcoffset(None) == timedelta(minutes=expected_minutes)


def test_parse_exif_datetime_with_subsec_and_offset() -> None:
    """EXIF datetime parses date, subseconds, and timezone offset accurately."""
    dt = parse_exif_datetime("2026:12:08 06:22:07", "-08:00", "139")
    assert dt == datetime(2026, 12, 8, 6, 22, 7, 139000, tzinfo=timezone(timedelta(hours=-8)))


def test_extract_sample_image_exif() -> None:
    """Example fixture IMG_5100.png exposes its sanitized EXIF capture timestamp."""
    cap = extract_capture_timestamp(SAMPLE_IMAGE)
    assert cap.source == "exif"
    assert cap.timestamp == datetime(
        2025, 4, 17, 8, 14, 22, 418000, tzinfo=timezone(timedelta(hours=-5))
    )


def test_fixture_images_have_no_gps_metadata() -> None:
    """Committed example fixture images must not contain GPS location metadata."""
    for png_path in sorted(FIXTURES_DIR.glob("*.png")):
        with Image.open(png_path) as img:
            exif = img.getexif()
            assert 0x8825 not in exif, f"GPS IFD found in {png_path.name}"
            xmp = img.info.get("XML:com.adobe.xmp", "")
            assert "GPS" not in str(xmp), f"XMP GPS tag found in {png_path.name}"


def test_extract_xmp_fallback_when_no_exif(tmp_path: Path) -> None:
    """PNG with only XMP DateCreated falls back cleanly to XMP source."""
    png_path = tmp_path / "xmp_only.png"
    img = Image.new("RGB", (32, 32), color=(120, 120, 120))
    info = PngImagePlugin.PngInfo()
    info.add_itxt(
        "XML:com.adobe.xmp",
        "<x:xmpmeta><photoshop:DateCreated>2026-12-09T07:15:30-08:00</photoshop:DateCreated></x:xmpmeta>",
    )
    img.save(png_path, pnginfo=info)

    cap = extract_capture_timestamp(png_path)
    assert cap.source == "xmp"
    assert cap.timestamp == datetime(2026, 12, 9, 7, 15, 30, tzinfo=timezone(timedelta(hours=-8)))


def test_extract_mtime_fallback_when_no_metadata(tmp_path: Path) -> None:
    """Plain PNG without EXIF or XMP falls back to filesystem mtime."""
    png_path = tmp_path / "plain.png"
    Image.new("RGB", (16, 16), color=(0, 0, 0)).save(png_path)

    cap = extract_capture_timestamp(png_path)
    assert cap.source == "mtime"
    assert cap.timestamp.tzinfo is not None


_NNBSP = "\u202f"  # narrow no-break space, written by current macOS Photo Booth


def _photo_booth_stem(dt: datetime, sequence: int, sep: str) -> str:
    hour12 = dt.hour % 12 or 12
    meridiem = "AM" if dt.hour < 12 else "PM"
    suffix = f" #{sequence}" if sequence > 1 else ""
    return (
        f"Photo on {dt.month}-{dt.day}-{dt.year % 100:02d} "
        f"at {hour12}.{dt.minute:02d}{sep}{meridiem}{suffix}"
    )


@given(
    dt=st.datetimes(min_value=datetime(2000, 1, 1), max_value=datetime(2099, 12, 31, 23, 59)),
    sequence=st.integers(min_value=1, max_value=99),
    sep=st.sampled_from([" ", _NNBSP, "\u00a0"]),
)
def test_photo_booth_filename_roundtrip(dt: datetime, sequence: int, sep: str) -> None:
    """Any minute-precision time formatted the Photo Booth way parses back exactly."""
    expected = dt.replace(second=0, microsecond=0)
    assert parse_photo_booth_filename(_photo_booth_stem(expected, sequence, sep)) == (
        expected,
        sequence,
    )


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        (f"Photo on 12-8-26 at 2.15{_NNBSP}PM", (datetime(2026, 12, 8, 14, 15), 1)),
        (f"Photo on 12-8-26 at 2.15{_NNBSP}PM #3", (datetime(2026, 12, 8, 14, 15), 3)),
        ("Photo on 2-14-15 at 10.32 AM", (datetime(2015, 2, 14, 10, 32), 1)),
        ("Photo on 1-1-27 at 12.05 AM", (datetime(2027, 1, 1, 0, 5), 1)),
        ("Photo on 1-1-27 at 12.05 PM", (datetime(2027, 1, 1, 12, 5), 1)),
        ("Photo on 2-30-26 at 9.00 AM", None),  # no such date
        ("Photo on 13-1-26 at 9.00 AM", None),  # no such month
        ("Photo on 1-1-26 at 13.00 PM", None),  # not a 12-hour time
        ("Photo on 1-1-26 at 0.30 AM", None),
        ("Photo on 1-1-26 at 9.60 AM", None),
        ("Photo on 1-1-26 at 9.00", None),  # 24-hour/locale variants are not guessed at
        ("IMG_5100", None),
        ("My Photo on 1-1-26 at 9.00 AM", None),
    ],
)
def test_parse_photo_booth_filename_cases(stem: str, expected: tuple[datetime, int] | None) -> None:
    """Photo Booth stems parse to local wall-clock time; anything else is rejected."""
    assert parse_photo_booth_filename(stem) == expected


def test_extract_uses_photo_booth_name_when_metadata_absent(tmp_path: Path) -> None:
    """A metadata-free Photo Booth JPEG takes its time from the file name, not mtime."""
    path = tmp_path / f"Photo on 12-8-26 at 2.15{_NNBSP}PM #2.jpg"
    Image.new("RGB", (16, 16), color=(0, 0, 0)).save(path)

    cap = extract_capture_timestamp(path)
    assert cap.source == "filename"
    assert cap.sequence == 2
    assert cap.timestamp.tzinfo is not None
    assert cap.timestamp.replace(tzinfo=None) == datetime(2026, 12, 8, 14, 15)


def test_exif_wins_over_photo_booth_name(tmp_path: Path) -> None:
    """Embedded EXIF stays authoritative even when the name looks like Photo Booth's."""
    path = tmp_path / "Photo on 1-1-20 at 9.00 AM.jpg"
    shutil.copy2(SAMPLE_IMAGE, path)

    cap = extract_capture_timestamp(path)
    assert cap.source == "exif"
    assert cap.timestamp.year == 2025


def test_same_minute_photo_booth_shots_sort_in_capture_order(tmp_path: Path) -> None:
    """Unnumbered, #2 and #3 shots from one minute sort 1, 2, 3 (not by raw name)."""
    names = [f"Photo on 12-8-26 at 2.15{_NNBSP}PM{n}.jpg" for n in (" #3", "", " #2")]
    stamped = []
    for name in names:
        path = tmp_path / name
        Image.new("RGB", (16, 16)).save(path)
        stamped.append((path, extract_capture_timestamp(path)))

    ordered = [p.name for p, _ in sorted(stamped, key=_sort_key)]
    assert ordered == [names[1], names[2], names[0]]

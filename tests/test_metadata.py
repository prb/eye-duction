"""Tests for EXIF/XMP/mtime capture timestamp extraction."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st
from PIL import Image, PngImagePlugin

from eye_duction.metadata import (
    extract_capture_timestamp,
    parse_exif_datetime,
    parse_offset_string,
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

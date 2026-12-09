"""Extract capture timestamps from image EXIF, XMP, Photo Booth file names, or file mtime."""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from PIL import ExifTags, Image
from pillow_heif import register_heif_opener

register_heif_opener()

TimestampSource = Literal["exif", "xmp", "filename", "mtime"]

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".heic", ".heif", ".webp", ".tif", ".tiff"}
)

_EXIF_DATETIME_ORIGINAL = 0x9003
_EXIF_DATETIME_DIGITIZED = 0x9004
_EXIF_DATETIME = 0x0132
_EXIF_OFFSET_ORIGINAL = 0x9011
_EXIF_OFFSET_DIGITIZED = 0x9012
_EXIF_OFFSET_TIME = 0x9010
_EXIF_SUBSEC_ORIGINAL = 0x9291
_EXIF_SUBSEC_DIGITIZED = 0x9292
_EXIF_SUBSEC_TIME = 0x9290
_EXIF_IFD_POINTER = ExifTags.IFD.Exif

_XMP_DATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<photoshop:DateCreated>([^<]+)</photoshop:DateCreated>"),
    re.compile(r"<xmp:CreateDate>([^<]+)</xmp:CreateDate>"),
    re.compile(r"<exif:DateTimeOriginal>([^<]+)</exif:DateTimeOriginal>"),
)
_XMP_OFFSET_PATTERN = re.compile(r"<exif:OffsetTimeOriginal>([^<]+)</exif:OffsetTimeOriginal>")
_XMP_SUBSEC_PATTERN = re.compile(r"<exif:SubsecTimeOriginal>([^<]+)</exif:SubsecTimeOriginal>")

# macOS Photo Booth: "Photo on 12-8-26 at 2.15 PM #2". Current macOS puts U+202F (narrow
# no-break space) before AM/PM; `\s` matches it as well as a regular space.
_PHOTO_BOOTH_PATTERN = re.compile(
    r"(?:Photo|Movie)\s+on\s+(\d{1,2})-(\d{1,2})-(\d{2})\s+at\s+(\d{1,2})\.(\d{2})\s*([AP]M)"
    r"(?:\s+#(\d+))?"
)


@dataclass(frozen=True)
class CaptureTimestamp:
    """Capture timestamp and the metadata source it was read from."""

    timestamp: datetime
    source: TimestampSource
    # Order among shots sharing a timestamp: Photo Booth's " #N" suffix (unnumbered = 1).
    sequence: int = 1


def parse_offset_string(offset_str: str) -> timezone | None:
    """Parse an EXIF/ISO timezone offset like '-08:00' or '+05:30' or 'Z'."""
    cleaned = offset_str.strip()
    if cleaned == "Z":
        return UTC
    match = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", cleaned)
    if not match:
        return None
    sign = 1 if match.group(1) == "+" else -1
    hours = int(match.group(2))
    minutes = int(match.group(3))
    if hours > 23 or minutes > 59:
        return None
    return timezone(timedelta(minutes=sign * (hours * 60 + minutes)))


def parse_exif_datetime(
    dt_str: str,
    offset_str: str | None = None,
    subsec_str: str | None = None,
) -> datetime | None:
    """Parse an EXIF timestamp ('YYYY:MM:DD HH:MM:SS') with optional offset and subseconds."""
    cleaned = dt_str.strip().rstrip("\x00")
    try:
        dt = datetime.strptime(cleaned, "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None

    if subsec_str:
        digits = re.sub(r"\D", "", subsec_str.strip())
        if digits:
            micros = int(digits.ljust(6, "0")[:6])
            dt = dt.replace(microsecond=micros)

    if offset_str:
        tz = parse_offset_string(offset_str)
        if tz is not None:
            dt = dt.replace(tzinfo=tz)

    return dt


def _extract_exif_timestamp(image: Image.Image) -> datetime | None:
    exif = image.getexif()
    if not exif:
        return None

    exif_ifd = exif.get_ifd(_EXIF_IFD_POINTER)

    def _as_str(val: object) -> str | None:
        if isinstance(val, bytes):
            return val.decode("ascii", errors="ignore").strip("\x00 ")
        if isinstance(val, str):
            return val.strip("\x00 ")
        return None

    candidates: list[tuple[str | None, str | None, str | None]] = [
        (
            _as_str(exif_ifd.get(_EXIF_DATETIME_ORIGINAL)),
            _as_str(exif_ifd.get(_EXIF_OFFSET_ORIGINAL)),
            _as_str(exif_ifd.get(_EXIF_SUBSEC_ORIGINAL)),
        ),
        (
            _as_str(exif_ifd.get(_EXIF_DATETIME_DIGITIZED)),
            _as_str(exif_ifd.get(_EXIF_OFFSET_DIGITIZED)),
            _as_str(exif_ifd.get(_EXIF_SUBSEC_DIGITIZED)),
        ),
        (
            _as_str(exif.get(_EXIF_DATETIME)),
            _as_str(exif_ifd.get(_EXIF_OFFSET_TIME)),
            _as_str(exif_ifd.get(_EXIF_SUBSEC_TIME)),
        ),
    ]
    for dt_raw, offset_raw, subsec_raw in candidates:
        if not dt_raw:
            continue
        parsed = parse_exif_datetime(dt_raw, offset_raw, subsec_raw)
        if parsed is not None:
            return parsed
    return None


def _read_png_xmp(path: Path) -> str | None:
    with path.open("rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n":
            return None
        while True:
            header = f.read(8)
            if len(header) < 8:
                break
            length, chunk_type = struct.unpack(">I4s", header)
            data = f.read(length)
            f.read(4)
            if chunk_type == b"iTXt" and data.startswith(b"XML:com.adobe.xmp"):
                return data.decode("utf-8", errors="ignore")
    return None


def _extract_xmp_timestamp(path: Path, image: Image.Image) -> datetime | None:
    xmp_text: str | None = None
    raw_xmp = image.info.get("XML:com.adobe.xmp")
    if isinstance(raw_xmp, bytes):
        xmp_text = raw_xmp.decode("utf-8", errors="ignore")
    elif isinstance(raw_xmp, str):
        xmp_text = raw_xmp
    elif path.suffix.lower() == ".png":
        xmp_text = _read_png_xmp(path)

    if not xmp_text:
        return None

    offset_match = _XMP_OFFSET_PATTERN.search(xmp_text)
    subsec_match = _XMP_SUBSEC_PATTERN.search(xmp_text)
    fallback_offset = offset_match.group(1) if offset_match else None
    subsec_raw = subsec_match.group(1) if subsec_match else None

    for pattern in _XMP_DATE_PATTERNS:
        match = pattern.search(xmp_text)
        if not match:
            continue
        iso_str = match.group(1).strip()
        try:
            dt = datetime.fromisoformat(iso_str)
        except ValueError:
            continue
        if dt.tzinfo is None and fallback_offset:
            tz = parse_offset_string(fallback_offset)
            if tz is not None:
                dt = dt.replace(tzinfo=tz)
        if dt.microsecond == 0 and subsec_raw:
            digits = re.sub(r"\D", "", subsec_raw)
            if digits:
                dt = dt.replace(microsecond=int(digits.ljust(6, "0")[:6]))
        return dt
    return None


def parse_photo_booth_filename(stem: str) -> tuple[datetime, int] | None:
    """Parse a macOS Photo Booth file stem into (naive local datetime, shot sequence).

    Photo Booth names photos like ``Photo on 12-8-26 at 2.15 PM`` (month-day-two-digit-year,
    12-hour clock, minute precision) and appends `` #N`` to further shots in the same minute.
    Returns None when the stem does not match or names a date or time that does not exist.
    """
    match = _PHOTO_BOOTH_PATTERN.fullmatch(stem.strip())
    if match is None:
        return None
    month, day, year2, hour12, minute = (int(match.group(i)) for i in range(1, 6))
    meridiem = match.group(6)
    sequence = int(match.group(7)) if match.group(7) else 1
    if not 1 <= hour12 <= 12 or sequence < 1:
        return None
    hour = hour12 % 12 + (12 if meridiem == "PM" else 0)
    try:
        dt = datetime(2000 + year2, month, day, hour, minute)
    except ValueError:
        return None
    return dt, sequence


def extract_capture_timestamp(path: Path) -> CaptureTimestamp:
    """Extract capture timestamp from EXIF, XMP, a Photo Booth file name, or file mtime.

    Photo Booth names carry no timezone, so they are read as local time in the system
    timezone, the same as the mtime fallback.
    """
    with Image.open(path) as img:
        exif_dt = _extract_exif_timestamp(img)
        if exif_dt is not None:
            return CaptureTimestamp(timestamp=exif_dt, source="exif")

        xmp_dt = _extract_xmp_timestamp(path, img)
        if xmp_dt is not None:
            return CaptureTimestamp(timestamp=xmp_dt, source="xmp")

    booth = parse_photo_booth_filename(path.stem)
    if booth is not None:
        booth_dt, sequence = booth
        return CaptureTimestamp(
            timestamp=booth_dt.astimezone(), source="filename", sequence=sequence
        )

    mtime = path.stat().st_mtime
    local_dt = datetime.fromtimestamp(mtime).astimezone()
    return CaptureTimestamp(timestamp=local_dt, source="mtime")


def list_image_files(directory: Path) -> list[Path]:
    """List supported image files in a directory (non-recursive)."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {directory}")
    return sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

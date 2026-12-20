"""Photo quality report: which sideways photos are usable, and which to retake and how."""

from __future__ import annotations

import argparse
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from eye_duction.cli import TimeSeriesRecord, process_directory, resolve_reference_paths
from eye_duction.detector import (
    _SIDEWAYS_MIN_EYE_WIDTH_PX,
    _SIDEWAYS_WRONG_WAY_YAW_DEG,
    SIDEWAYS_STEEP_YAW_DEG,
    MeasuredEye,
)
from eye_duction.metadata import parse_photo_booth_filename
from eye_duction.trend import group_by_sitting

QualityStatus = Literal["OK", "CHECK", "RETAKE", "INFO"]

# Below this head turn the photo is treated as facing the camera rather than as a failed
# sideways shot. It is the detector's "wrong way" limit, so a turned photo always belongs to
# exactly one eye.
FACING_CAMERA_YAW_DEG = abs(_SIDEWAYS_WRONG_WAY_YAW_DEG)
MIN_EYE_WIDTH_PX = _SIDEWAYS_MIN_EYE_WIDTH_PX
NARROW_EYE_WIDTH_PX = 1.1 * MIN_EYE_WIDTH_PX
# Shots of one eye in one sitting should agree when the head turn is about the same.
SIMILAR_YAW_DEG = 5.0
SCORE_DISAGREEMENT = 0.5

_AIM = "aim for 30-35°"

# Detector messages (matched by substring) and what to do about them. Anything not listed is
# reported with the detector's own message.
_ERROR_ADVICE: tuple[tuple[str, str], ...] = (
    ("No face landmarks", "face not found: turn less, and check framing and lighting"),
    ("eye width too small", "eye too narrow: turn less or move closer"),
    ("not inside the image", "eye out of frame: re-center and retake"),
    ("refined pupil", "pupil not found: check focus and lighting"),
    ("iris boundary", "iris edge not found: check focus and lighting"),
)


@dataclass(frozen=True)
class PhotoQuality:
    """Quality verdict for one photo. `eye` is None when it can't be told or isn't relevant.

    `flags` are short labels for the doubts behind a `CHECK`, matching `advice` one to one.
    """

    filename: str
    timestamp: datetime
    eye: MeasuredEye | None
    status: QualityStatus
    advice: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class SittingQuality:
    """One sitting's photos, newest first."""

    day: date
    photos: tuple[PhotoQuality, ...]

    def usable(self, eye: MeasuredEye) -> int:
        return sum(1 for p in self.photos if p.eye == eye and p.status in ("OK", "CHECK"))

    def count(self, status: QualityStatus) -> int:
        return sum(1 for p in self.photos if p.status == status)


def measure_both_eyes(
    input_dir: Path,
    *,
    reference_dir: Path | None = None,
    mirrored: bool = False,
    model_path: Path | None = None,
    latest_sitting_only: bool = False,
) -> tuple[list[TimeSeriesRecord], list[TimeSeriesRecord]]:
    """Run the main sideways measurement for each eye; returns `(right, left)` records.

    Both lists cover the same photos in the same chronological order.
    """
    straight_ref, other_ref = resolve_reference_paths(
        reference_dir=reference_dir,
        straight_path=None,
        other_eye_path=None,
        no_calibrate=False,
    )

    def _measure(eye: MeasuredEye) -> list[TimeSeriesRecord]:
        records, _ = process_directory(
            input_dir,
            model_path=model_path,
            mode="sideways",
            eye=eye,
            straight_ref_path=straight_ref,
            other_eye_ref_path=other_ref,
            mirrored=mirrored,
            latest_sitting_only=latest_sitting_only,
        )
        return records

    return _measure("right"), _measure("left")


def _error_advice(message: str) -> str:
    for fragment, advice in _ERROR_ADVICE:
        if fragment in message:
            return advice
    return message


def _unusable_advice(rec: TimeSeriesRecord) -> str:
    """Explain why a photo turned for `rec.eye` was skipped or failed, and how to fix it."""
    if rec.status == "skipped":
        if "not turned enough" in rec.error and rec.head_yaw_deg is not None:
            return f"head turn only {abs(rec.head_yaw_deg):.0f}°: turn further, {_AIM}"
        if "head pitched" in rec.error and rec.head_pitch_deg is not None:
            return f"head tilted {abs(rec.head_pitch_deg):.0f}° up or down: level your chin"
    return _error_advice(rec.error)


def _doubts(rec: TimeSeriesRecord, sitting: Sequence[TimeSeriesRecord]) -> list[tuple[str, str]]:
    """`(flag, advice)` reasons to double-check a photo, given the sitting's shots of its eye."""
    doubts: list[tuple[str, str]] = []
    if rec.check_by_eye:
        doubts.append(
            ("no white found", "no white found: check by eye that the iris reaches the corner")
        )
    if rec.head_yaw_deg is not None and abs(rec.head_yaw_deg) > SIDEWAYS_STEEP_YAW_DEG:
        doubts.append(
            ("steep turn", f"head turn {abs(rec.head_yaw_deg):.0f}° is steep: turn less, {_AIM}")
        )
    if rec.eye_width_px is not None and rec.eye_width_px < NARROW_EYE_WIDTH_PX:
        doubts.append(
            (
                "small in frame",
                f"eye only just wide enough ({rec.eye_width_px:.0f} px, "
                f"need {MIN_EYE_WIDTH_PX:.0f}): move closer",
            )
        )
    if rec.score is not None and rec.head_yaw_deg is not None:
        peers = [
            other.score
            for other in sitting
            if other is not rec
            and other.status == "ok"
            and other.score is not None
            and other.head_yaw_deg is not None
            and abs(other.head_yaw_deg - rec.head_yaw_deg) <= SIMILAR_YAW_DEG
        ]
        if peers:
            typical = statistics.median(peers)
            if abs(rec.score - typical) > SCORE_DISAGREEMENT:
                doubts.append(
                    (
                        "readings disagree",
                        f"score {rec.score:.1f} against {typical:.1f} at a similar head turn: "
                        "take another",
                    )
                )
    return doubts


def _assess_photo(
    right: TimeSeriesRecord,
    left: TimeSeriesRecord,
    sitting: Sequence[tuple[TimeSeriesRecord, TimeSeriesRecord]],
) -> PhotoQuality:
    """Assign a photo to an eye by its head turn and judge it for that eye."""
    # When the turned-toward eye errors out it carries no pose, but the other eye's
    # "wrong way" record does.
    yaw = right.head_yaw_deg if right.head_yaw_deg is not None else left.head_yaw_deg
    if yaw is None:
        messages = dict.fromkeys(_error_advice(r.error) for r in (right, left))
        return PhotoQuality(
            right.filename, right.timestamp, None, "RETAKE", tuple(m for m in messages if m)
        )
    if abs(yaw) < FACING_CAMERA_YAW_DEG:
        return PhotoQuality(right.filename, right.timestamp, None, "INFO", ("facing the camera",))
    rec = right if yaw > 0.0 else left
    if rec.status != "ok":
        return PhotoQuality(
            rec.filename, rec.timestamp, rec.eye, "RETAKE", (_unusable_advice(rec),)
        )
    doubts = _doubts(rec, [pair[0] if yaw > 0.0 else pair[1] for pair in sitting])
    return PhotoQuality(
        rec.filename,
        rec.timestamp,
        rec.eye,
        "CHECK" if doubts else "OK",
        advice=tuple(advice for _, advice in doubts),
        flags=tuple(flag for flag, _ in doubts),
    )


def assess_quality(
    right_records: Sequence[TimeSeriesRecord], left_records: Sequence[TimeSeriesRecord]
) -> list[SittingQuality]:
    """Judge each photo from its right- and left-eye records; sittings and photos newest first.

    Both sequences must cover the same photos in the same chronological order, as returned by
    `process_directory` for each eye.
    """
    if [r.filename for r in right_records] != [r.filename for r in left_records]:
        raise ValueError("right_records and left_records must cover the same photos in order")
    pairs = list(zip(right_records, left_records, strict=True))
    sittings = group_by_sitting(pairs, timestamp=lambda pair: pair[0].timestamp)
    return [
        SittingQuality(
            day=day,
            photos=tuple(_assess_photo(r, lft, members) for r, lft in reversed(members)),
        )
        for day, members in reversed(sittings)
    ]


def _display_name(filename: str) -> str:
    """Shorten Photo Booth names to their time ("9.42 AM #4"); the date is in the heading."""
    stem = Path(filename).stem
    if parse_photo_booth_filename(stem) is None:
        return filename
    return " ".join(stem.partition(" at ")[2].split()) or filename


def format_report(sittings: Sequence[SittingQuality]) -> str:
    """Render the report as plain text."""
    blocks: list[str] = []
    for sitting in sittings:
        day = sitting.day
        lines = [
            f"{day:%b} {day.day}, {day.year}: right {sitting.usable('right')} usable, "
            f"left {sitting.usable('left')} usable, {sitting.count('CHECK')} to check, "
            f"{sitting.count('RETAKE')} to retake",
            "",
        ]
        names = [_display_name(p.filename) for p in sitting.photos]
        width = max(len(n) for n in names)
        for name, photo in zip(names, sitting.photos, strict=True):
            lines.append(
                f"  {name:<{width}}  {photo.eye or '-':<5}  {photo.status:<6}  "
                f"{'; '.join(photo.advice)}".rstrip()
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def add_measurement_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the options shared by commands that measure both eyes."""
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=Path("reference"),
        help="Directory containing the STRAIGHT calibration photo (default: reference)",
    )
    parser.add_argument(
        "--mirrored",
        action="store_true",
        help="Set if selfie images are horizontally mirrored",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional path to MediaPipe face_landmarker.task model file",
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="eye-duction-quality",
        description=(
            "Report which sideways photos are usable for either eye, newest first, with advice "
            "on what to retake. Writes no files. Uses the same checks as "
            "'eye-duction --mode sideways' with its default limits."
        ),
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        type=Path,
        default=Path("images"),
        help="Directory containing selfie images (default: images)",
    )
    parser.add_argument(
        "--latest", action="store_true", help="Check only the most recent sitting (faster)"
    )
    add_measurement_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    args = build_parser().parse_args(argv)
    try:
        right, left = measure_both_eyes(
            args.input_dir,
            reference_dir=args.reference_dir,
            mirrored=args.mirrored,
            model_path=args.model,
            latest_sitting_only=args.latest,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not right:
        print(f"No supported images found in {args.input_dir}", file=sys.stderr)
        return 1
    print(format_report(assess_quality(right, left)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Export sideways results as Markdown: a dated note, a cumulative table, and charts."""

from __future__ import annotations

import argparse
import statistics
import sys
from collections.abc import Sequence
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Literal

from eye_duction.cli import TimeSeriesRecord, _compute_records_trend, write_timeline_plot
from eye_duction.detector import MeasuredEye
from eye_duction.geometry import MEAN_CORNEAL_DIAMETER_MM
from eye_duction.plotting import TREND_INTERVAL_NOTE
from eye_duction.quality import (
    SittingQuality,
    add_measurement_arguments,
    assess_quality,
    measure_both_eyes,
)

EYES: tuple[MeasuredEye, ...] = ("right", "left")
DATA_FILENAME = "eye-duction-data.md"

# Only text between these markers is ever rewritten; they are invisible when rendered.
BLOCK_START = "<!-- eye-duction:start -->"
BLOCK_END = "<!-- eye-duction:end -->"
_BLOCK_WARNING = "<!-- Generated: changes inside this block are replaced. -->"

_METHOD = (
    "**Not a medical device; not for diagnosis.** Home measurements from photos, not clinical "
    "ones. *Est. mm* is the white visible beyond the iris at full outward gaze, scaled from "
    "iris size assuming an average "
    f"{MEAN_CORNEAL_DIAMETER_MM:g} mm cornea. *Tool score* is the same gap compared with "
    "looking straight ahead (0 = none visible, 4 = as much as straight ahead); it is **not** "
    "the clinical 0 to -4 abduction grade. Both rise with head turn, so compare readings "
    "taken at a similar turn."
)

WriteResult = Literal["created", "updated", "unchanged", "kept"]
RecordsByEye = dict[MeasuredEye, dict[str, TimeSeriesRecord]]


def note_filename(day: date) -> str:
    return f"eye-duction-{day.isoformat()}.md"


def chart_filename(eye: MeasuredEye) -> str:
    return f"eye-duction-timeline-{eye}.png"


def _range(values: Sequence[float], decimals: int) -> str:
    low, high = f"{min(values):.{decimals}f}", f"{max(values):.{decimals}f}"
    return low if low == high else f"{low}-{high}"


def _mean_and_range(values: Sequence[float], decimals: int) -> str:
    mean, spread = f"{statistics.mean(values):.{decimals}f}", _range(values, decimals)
    return mean if len(values) == 1 or spread == mean else f"{mean} ({spread})"


def _measured(
    sitting: SittingQuality, eye: MeasuredEye, records: RecordsByEye
) -> list[TimeSeriesRecord]:
    return [
        records[eye][p.filename]
        for p in sitting.photos
        if p.eye == eye and p.status in ("OK", "CHECK")
    ]


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join(f"| {' | '.join(cells)} |" for cells in lines)


def data_block(sittings: Sequence[SittingQuality], records: RecordsByEye) -> str:
    """Cumulative table: one row per sitting and eye, newest first."""
    rows: list[list[str]] = []
    for sitting in sittings:
        for eye in EYES:
            taken = sum(1 for p in sitting.photos if p.eye == eye)
            recs = _measured(sitting, eye, records)
            turns = [abs(r.head_yaw_deg) for r in recs if r.head_yaw_deg is not None]
            gaps = [r.conjunctiva_gap_mm for r in recs if r.conjunctiva_gap_mm is not None]
            scores = [r.score for r in recs if r.score is not None]
            rows.append(
                [
                    sitting.day.isoformat(),
                    eye,
                    f"{len(recs)} of {taken}",
                    f"{_range(turns, 0)}°" if turns else "-",
                    _mean_and_range(gaps, 1) if gaps else "-",
                    _mean_and_range(scores, 1) if scores else "-",
                    ", ".join(
                        dict.fromkeys(f for p in sitting.photos if p.eye == eye for f in p.flags)
                    ),
                ]
            )
    header = ("Date", "Eye", "Photos measured", "Head turn", "Est. mm", "Tool score", "Flags")
    return (
        f"{_METHOD}\n\nValues are the mean, with the range in brackets.\n\n{_table(header, rows)}"
    )


def note_block(
    sitting: SittingQuality,
    records: RecordsByEye,
    charts: Sequence[MeasuredEye],
    *,
    has_trend: bool = False,
) -> str:
    """One sitting: a row per measured photo, by eye and then head turn, plus the charts."""
    flags = {p.filename: ", ".join(p.flags) for p in sitting.photos}
    rows = [
        [
            eye,
            f"{abs(rec.head_yaw_deg):.0f}°" if rec.head_yaw_deg is not None else "-",
            f"{rec.conjunctiva_gap_mm:.1f}" if rec.conjunctiva_gap_mm is not None else "-",
            f"{rec.score:.1f}" if rec.score is not None else "-",
            f"{rec.timestamp:%H:%M}",
            flags[rec.filename],
        ]
        for eye in EYES
        for rec in sorted(
            _measured(sitting, eye, records),
            key=lambda r: (abs(r.head_yaw_deg or 0.0), r.timestamp, r.filename),
        )
    ]
    parts = [
        _table(("Eye", "Head turn", "Est. mm", "Tool score", "Time", "Flags"), rows)
        if rows
        else "No photos could be measured."
    ]
    failed = sitting.count("RETAKE")
    if failed and rows:
        parts.append(f"{failed} more photo{'s' if failed > 1 else ''} could not be measured.")
    parts.append(_METHOD)
    if has_trend:
        parts.append(TREND_INTERVAL_NOTE)
    parts.extend(f"![Timeline, {eye} eye]({chart_filename(eye)})" for eye in charts)
    parts.append(f"[All sittings]({DATA_FILENAME})")
    return "\n\n".join(parts)


def write_block(path: Path, block: str, *, before: str, after: str = "") -> WriteResult:
    """Create `path`, or replace only the marked block in it.

    Text outside the markers is never changed. A file without exactly one well-formed pair of
    markers is left alone ("kept"), since there is no safe place to write.
    """
    managed = f"{BLOCK_START}\n{_BLOCK_WARNING}\n\n{block}\n\n{BLOCK_END}"
    if not path.exists():
        path.write_text(f"{before}{managed}\n{after}", encoding="utf-8", newline="")
        return "created"
    with path.open(encoding="utf-8", newline="") as f:  # keep the file's own line endings
        current = f.read()
    if current.count(BLOCK_START) != 1 or current.count(BLOCK_END) != 1:
        return "kept"
    head, _, rest = current.partition(BLOCK_START)
    _, end, tail = rest.partition(BLOCK_END)
    if not end:
        return "kept"
    if "\r\n" in current:
        managed = managed.replace("\n", "\r\n")
    updated = f"{head}{managed}{tail}"
    if updated == current:
        return "unchanged"
    path.write_text(updated, encoding="utf-8", newline="")
    return "updated"


def export_markdown(
    right: Sequence[TimeSeriesRecord],
    left: Sequence[TimeSeriesRecord],
    output_dir: Path,
    *,
    include_trend: bool = False,
) -> list[tuple[Path, WriteResult]]:
    """Write charts, the cumulative table, and the latest sitting's note to `output_dir`."""
    sittings = assess_quality(right, left)
    if not sittings:
        raise ValueError("no photos to export")
    by_eye: dict[MeasuredEye, Sequence[TimeSeriesRecord]] = {"right": right, "left": left}
    records: RecordsByEye = {eye: {r.filename: r for r in by_eye[eye]} for eye in EYES}
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[tuple[Path, WriteResult]] = []

    charts: list[MeasuredEye] = []
    has_trend = False
    for eye in EYES:
        chart = output_dir / chart_filename(eye)
        existed = chart.exists()
        trend = _compute_records_trend(by_eye[eye], daily=True)[0] if include_trend else None
        if write_timeline_plot(
            by_eye[eye],
            chart,
            mode="sideways",
            eye=eye,
            include_trend=include_trend,
            precomputed_trend=trend,
        ):
            charts.append(eye)
            has_trend = has_trend or (trend is not None)
            results.append((chart, "updated" if existed else "created"))

    data_path = output_dir / DATA_FILENAME
    results.append(
        (
            data_path,
            write_block(
                data_path, data_block(sittings, records), before="# Eye duction: all sittings\n\n"
            ),
        )
    )

    latest = sittings[0]
    note_path = output_dir / note_filename(latest.day)
    front_matter = (
        f"---\ndate: {latest.day.isoformat()}\nsource: eye-duction {version('eye-duction')}\n"
        "mode: sideways\n---\n\n"
    )
    results.append(
        (
            note_path,
            write_block(
                note_path,
                note_block(latest, records, charts, has_trend=has_trend),
                before=f"{front_matter}# Eye duction, {latest.day.isoformat()}\n\n",
                after="\n## Notes\n\n",
            ),
        )
    )
    return results


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="eye-duction-export",
        description=(
            "Export sideways results for both eyes as Markdown: a note for the latest sitting, "
            "a table of every sitting, and a chart per eye. Exports no photos or photo names. "
            "Re-running updates only the generated block in each file."
        ),
    )
    parser.add_argument("input_dir", type=Path, help="Directory containing selfie images")
    parser.add_argument("output_dir", type=Path, help="Folder to write to, e.g. in a notes vault")
    parser.add_argument(
        "--trend",
        action="store_true",
        help=(
            "Draw the trend and projection on the charts (off by default: changes in head turn "
            "between days can look like a trend)"
        ),
    )
    add_measurement_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.output_dir.resolve() == args.input_dir.resolve():
        parser.error("output_dir must differ from input_dir (charts would be read as photos)")
    try:
        right, left = measure_both_eyes(
            args.input_dir,
            reference_dir=args.reference_dir,
            mirrored=args.mirrored,
            model_path=args.model,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    if not right:
        print(f"No supported images found in {args.input_dir}", file=sys.stderr)
        return 1
    for path, result in export_markdown(right, left, args.output_dir, include_trend=args.trend):
        if result == "kept":
            print(f"Left alone: {path} (its eye-duction markers are missing or damaged)")
        else:
            print(f"{result.capitalize()}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Command-line interface for batch eye-duction time-series analysis."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eye-duction-mpl")

import argparse
import contextlib
import csv
import hashlib
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2

from eye_duction.detector import (
    DEFAULT_SIDEWAYS_MAX_PITCH_DEG,
    DEFAULT_SIDEWAYS_MIN_YAW_DEG,
    SIDEWAYS_MIN_VALID_RAYS,
    SIDEWAYS_STEEP_YAW_DEG,
    DetectionError,
    EyeDetectionResult,
    MeasuredEye,
    MeasurementMode,
    PoseSkippedError,
    RightEyeDetector,
    calibrate_from_references,
    load_image_rgb,
    render_debug_overlay,
)
from eye_duction.geometry import (
    DEFAULT_STRAIGHT_AHEAD_RATIO,
    DEFAULT_STRAIGHT_GAP_OVER_2R,
    MEAN_CORNEAL_DIAMETER_MM,
    Calibration,
)
from eye_duction.metadata import (
    SUPPORTED_EXTENSIONS,
    CaptureTimestamp,
    extract_capture_timestamp,
    list_image_files,
    parse_photo_booth_filename,
)
from eye_duction.plotting import (
    DEFAULT_FORECAST_DAYS,
    TREND_INTERVAL_NOTE,
    PosePoint,
    format_recovery_summary,
    format_trend_summary,
    plot_timeline,
)
from eye_duction.recovery import (
    DEFAULT_CLEARANCE_THRESHOLD,
    RecoveryAnalysis,
    TrendModel,
    fit_recovery_analysis,
)
from eye_duction.trend import (
    DailyAggregate,
    DailyStat,
    LinearTrend,
    aggregate_by_day,
    fit_linear_trend,
    group_by_sitting,
)


@dataclass(frozen=True)
class TimeSeriesRecord:
    """Single row of the eye-duction measurement time series."""

    timestamp: datetime
    timestamp_source: str
    filename: str
    status: str
    error: str
    score: float | None
    score_raw: float | None
    pupil_rel_pos: float | None
    conjunctiva_score: float | None
    lateral_sclera_px: float | None
    lateral_sclera_ratio: float | None
    lateral_sclera_area_ratio: float | None
    eye_width_px: float | None
    iris_radius_px: float | None
    head_yaw_deg: float | None
    head_pitch_deg: float | None
    head_roll_deg: float | None
    full_face: bool | None
    pupil_refined: bool | None
    iris_refined: bool | None
    lateral_canthus_refined: bool | None
    medial_canthus_refined: bool | None
    mode: MeasurementMode = "axial"
    eye: MeasuredEye = "right"
    conjunctiva_gap_mm: float | None = None
    # Sideways mode: equator rays that found a band of visible lateral conjunctiva, out of the
    # rays swept. Few or none is the expected reading for a fully abducted (buried) eye, so
    # this documents how a reading was reached; it is not a quality gate.
    conjunctiva_rays_found: int | None = None
    conjunctiva_rays_total: int | None = None

    @property
    def check_by_eye(self) -> bool | None:
        """Whether a sideways 0.00 means "no white found" rather than a measured gap.

        The iris may be truly buried, which is the best result, or a thin strip of white may
        have been missed (#48). The tool cannot tell these apart, so the score is kept and the
        photo needs a look. ``None`` when no rays were measured.
        """
        if self.conjunctiva_rays_found is None:
            return None
        return self.conjunctiva_rays_found < SIDEWAYS_MIN_VALID_RAYS


CSV_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "timestamp_source",
    "filename",
    "status",
    "score",
    "score_raw",
    "pupil_rel_pos",
    "conjunctiva_score",
    "lateral_sclera_px",
    "lateral_sclera_ratio",
    "lateral_sclera_area_ratio",
    "eye_width_px",
    "iris_radius_px",
    "head_yaw_deg",
    "head_pitch_deg",
    "head_roll_deg",
    "full_face",
    "pupil_refined",
    "iris_refined",
    "lateral_canthus_refined",
    "medial_canthus_refined",
    "mode",
    "eye",
    "conjunctiva_gap_mm",
    "conjunctiva_rays_found",
    "conjunctiva_rays_total",
    "check_by_eye",
    "error",
)


def _fmt_int(value: int | None) -> str:
    return "" if value is None else str(value)


def _fmt_float(value: float | None, decimals: int = 4) -> str:
    if value is None:
        return ""
    return f"{value:.{decimals}f}"


def _fmt_bool(value: bool | None) -> str:
    if value is None:
        return ""
    return "true" if value else "false"


def _sort_key(item: tuple[Path, CaptureTimestamp]) -> tuple[float, int, str]:
    path, ts = item
    return (ts.timestamp.timestamp(), ts.sequence, path.name)


def _find_named_reference(reference_dir: Path, stem_upper: str) -> Path | None:
    if not reference_dir.is_dir():
        return None
    for path in sorted(reference_dir.iterdir()):
        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
            and path.stem.upper() == stem_upper
        ):
            return path
    return None


def resolve_reference_paths(
    *,
    reference_dir: Path | None,
    straight_path: Path | None,
    other_eye_path: Path | None,
    no_calibrate: bool,
) -> tuple[Path | None, Path | None]:
    """Resolve STRAIGHT and OTHER_EYE reference paths from explicit flags or reference_dir."""
    if no_calibrate:
        return None, None
    resolved_straight = straight_path
    resolved_other = other_eye_path
    if reference_dir is not None and reference_dir.is_dir():
        if resolved_straight is None:
            resolved_straight = _find_named_reference(reference_dir, "STRAIGHT")
        if resolved_other is None:
            resolved_other = _find_named_reference(reference_dir, "OTHER_EYE")
    return resolved_straight, resolved_other


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65_536), b""):
            h.update(chunk)
    return h.hexdigest()


def _exclude_reference_files(
    image_paths: Sequence[Path],
    *,
    straight_ref_path: Path | None,
    other_eye_ref_path: Path | None,
) -> tuple[list[Path], list[Path]]:
    """Exclude input files matching a calibration reference by resolved path or content hash.

    Returns `(kept_paths, excluded_paths)`. Compares byte sizes before hashing so non-matching
    images are not read twice, and catches `OSError` around stat/hash so unreadable or
    removed files fall through to the per-file error handler instead of aborting the batch.
    """
    ref_paths: set[Path] = set()
    ref_sizes: set[int] = set()
    ref_files: list[Path] = []
    for ref in (straight_ref_path, other_eye_ref_path):
        if ref is None:
            continue
        try:
            if not ref.is_file():
                continue
            resolved = ref.resolve()
            size = resolved.stat().st_size
        except OSError:
            continue
        ref_paths.add(resolved)
        ref_sizes.add(size)
        ref_files.append(resolved)
    if not ref_paths:
        return list(image_paths), []

    ref_hashes: set[str] | None = None
    kept: list[Path] = []
    excluded: list[Path] = []
    for path in image_paths:
        try:
            resolved_path = path.resolve()
        except OSError:
            kept.append(path)
            continue
        if resolved_path in ref_paths:
            excluded.append(path)
            continue
        try:
            file_size = resolved_path.stat().st_size
        except OSError:
            kept.append(path)
            continue
        if file_size in ref_sizes:
            if ref_hashes is None:
                ref_hashes = set()
                for rf in ref_files:
                    with contextlib.suppress(OSError):
                        ref_hashes.add(_sha256_file(rf))
            try:
                if _sha256_file(resolved_path) in ref_hashes:
                    excluded.append(path)
                    continue
            except OSError:
                kept.append(path)
                continue
        kept.append(path)
    return kept, excluded


def _fallback_timestamp(path: Path) -> CaptureTimestamp:
    """Best available timestamp for a file that can't be opened as an image.

    Uses the Photo Booth name or the file's mtime, so a damaged old photo is not dated today
    (which would make it look like the latest sitting).
    """
    booth = parse_photo_booth_filename(path.stem)
    if booth is not None:
        return CaptureTimestamp(
            timestamp=booth[0].astimezone(), source="filename", sequence=booth[1]
        )
    try:
        mtime = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    except OSError:
        mtime = datetime.now().astimezone()
    return CaptureTimestamp(timestamp=mtime, source="mtime", sequence=0)


def process_directory(
    input_dir: Path,
    *,
    model_path: Path | None = None,
    overlay_dir: Path | None = None,
    mode: MeasurementMode = "axial",
    eye: MeasuredEye = "right",
    straight_ahead_ratio: float = DEFAULT_STRAIGHT_AHEAD_RATIO,
    buried_pupil_ratio: float | None = None,
    straight_gap_over_2r: float | None = None,
    straight_ref_path: Path | None = None,
    other_eye_ref_path: Path | None = None,
    max_yaw_deg: float | None = None,
    min_yaw_deg: float | None = None,
    max_pitch_deg: float | None = None,
    mirrored: bool = False,
    excluded_refs: list[Path] | None = None,
    latest_sitting_only: bool = False,
) -> tuple[list[TimeSeriesRecord], Calibration]:
    """Process supported images in input_dir sorted chronologically.

    With `latest_sitting_only`, only photos from the most recent sitting are measured.
    """
    if eye not in ("right", "left"):
        raise ValueError(f"eye must be 'right' or 'left', got {eye!r}")
    if max_yaw_deg is not None and (not math.isfinite(max_yaw_deg) or max_yaw_deg <= 0.0):
        raise ValueError("max_yaw_deg must be positive")
    if mode == "axial" and (min_yaw_deg is not None or max_pitch_deg is not None):
        raise ValueError("min_yaw_deg and max_pitch_deg are only supported in sideways mode")
    if min_yaw_deg is not None and (not math.isfinite(min_yaw_deg) or min_yaw_deg < 0.0):
        raise ValueError("min_yaw_deg must be non-negative")
    if max_pitch_deg is not None and (not math.isfinite(max_pitch_deg) or max_pitch_deg < 0.0):
        raise ValueError("max_pitch_deg must be non-negative")
    if straight_gap_over_2r is not None and (
        not math.isfinite(straight_gap_over_2r) or straight_gap_over_2r <= 0.0
    ):
        raise ValueError("straight_gap_over_2r must be positive")

    eff_min_yaw: float | None = None
    eff_max_pitch: float | None = None
    if mode == "sideways":
        eff_min_yaw = DEFAULT_SIDEWAYS_MIN_YAW_DEG if min_yaw_deg is None else min_yaw_deg
        eff_max_pitch = DEFAULT_SIDEWAYS_MAX_PITCH_DEG if max_pitch_deg is None else max_pitch_deg
        if max_yaw_deg is not None and max_yaw_deg <= eff_min_yaw:
            raise ValueError(
                f"max_yaw_deg ({max_yaw_deg:g}) must be greater than min_yaw_deg ({eff_min_yaw:g})"
            )

    raw_image_paths = list_image_files(input_dir)
    image_paths, excluded_paths = _exclude_reference_files(
        raw_image_paths,
        straight_ref_path=straight_ref_path,
        other_eye_ref_path=other_eye_ref_path,
    )
    if excluded_refs is not None:
        excluded_refs.extend(excluded_paths)
    stamped: list[tuple[Path, CaptureTimestamp]] = []
    for path in image_paths:
        try:
            cap_ts = extract_capture_timestamp(path)
        except OSError:
            # Keep unreadable/missing files so the per-file processing loop records an error row
            cap_ts = _fallback_timestamp(path)
        stamped.append((path, cap_ts))
    stamped.sort(key=_sort_key)
    if latest_sitting_only and stamped:
        stamped = group_by_sitting(stamped, timestamp=lambda item: item[1].timestamp)[-1][1]

    if overlay_dir is not None:
        overlay_dir.mkdir(parents=True, exist_ok=True)

    records: list[TimeSeriesRecord] = []
    with RightEyeDetector(
        model_path=model_path,
        straight_ahead_ratio=straight_ahead_ratio,
    ) as detector:
        if straight_ref_path is not None or other_eye_ref_path is not None:
            calibration = calibrate_from_references(
                detector,
                straight_path=straight_ref_path,
                other_eye_path=other_eye_ref_path,
                mirrored=mirrored,
                mode=mode,
                eye=eye,
            )
            if straight_gap_over_2r is not None and calibration.straight_gap_over_2r is None:
                calibration = Calibration(
                    straight_ahead_ratio=calibration.straight_ahead_ratio,
                    buried_pupil_ratio=calibration.buried_pupil_ratio,
                    straight_sclera_ratio=calibration.straight_sclera_ratio,
                    straight_gap_over_2r=straight_gap_over_2r,
                )
        else:
            calibration = Calibration(
                straight_ahead_ratio=straight_ahead_ratio,
                buried_pupil_ratio=buried_pupil_ratio,
                straight_gap_over_2r=straight_gap_over_2r,
            )

        for path, cap_ts in stamped:
            try:
                rgb = load_image_rgb(path, mirrored=mirrored)
                result: EyeDetectionResult = detector.detect_rgb(
                    rgb,
                    calibration=calibration,
                    mode=mode,
                    eye=eye,
                    min_yaw_deg=eff_min_yaw,
                    max_pitch_deg=eff_max_pitch,
                )
                meas = result.measurement
                pose = result.head_pose
                sw_m = result.sideways.measurement if result.sideways is not None else None
                geom = result.geometry
                eye_width_px = (
                    meas.eye_width_px
                    if meas is not None
                    else math.hypot(
                        geom.medial_canthus.x - geom.lateral_canthus.x,
                        geom.medial_canthus.y - geom.lateral_canthus.y,
                    )
                )

                status = "ok"
                err_msg = ""
                if max_yaw_deg is not None and pose is not None and abs(pose.yaw_deg) > max_yaw_deg:
                    status = "excluded_yaw"
                    err_msg = (
                        f"head yaw {pose.yaw_deg:+.1f} deg exceeds --max-yaw {max_yaw_deg:.1f}"
                    )

                if overlay_dir is not None:
                    overlay_bgr = render_debug_overlay(
                        rgb,
                        result,
                        calibration=calibration,
                        max_yaw_deg=max_yaw_deg,
                        label=f"{path.name} ({cap_ts.timestamp.strftime('%Y-%m-%d %H:%M')})",
                    )
                    overlay_path = overlay_dir / f"{path.stem}_overlay.png"
                    cv2.imwrite(str(overlay_path), overlay_bgr)

                records.append(
                    TimeSeriesRecord(
                        timestamp=cap_ts.timestamp,
                        timestamp_source=cap_ts.source,
                        filename=path.name,
                        status=status,
                        error=err_msg,
                        score=(
                            sw_m.score
                            if sw_m is not None
                            else (meas.score if meas is not None else None)
                        ),
                        score_raw=(
                            sw_m.score_raw
                            if sw_m is not None
                            else (meas.score_raw if meas is not None else None)
                        ),
                        pupil_rel_pos=meas.pupil_rel_pos if meas is not None else None,
                        conjunctiva_score=(
                            sw_m.score
                            if sw_m is not None
                            else (meas.conjunctiva_score if meas is not None else None)
                        ),
                        lateral_sclera_px=(
                            sw_m.gap_px
                            if sw_m is not None
                            else (meas.lateral_sclera_px if meas is not None else None)
                        ),
                        lateral_sclera_ratio=(
                            sw_m.gap_over_2r
                            if sw_m is not None
                            else (meas.lateral_sclera_ratio if meas is not None else None)
                        ),
                        lateral_sclera_area_ratio=(
                            None if sw_m is not None else result.lateral_sclera_area_ratio
                        ),
                        eye_width_px=eye_width_px,
                        iris_radius_px=(
                            sw_m.iris_radius_px
                            if sw_m is not None
                            else (meas.iris_radius_px if meas is not None else geom.iris_radius)
                        ),
                        head_yaw_deg=pose.yaw_deg if pose is not None else None,
                        head_pitch_deg=pose.pitch_deg if pose is not None else None,
                        head_roll_deg=pose.roll_deg if pose is not None else None,
                        full_face=result.full_face,
                        pupil_refined=result.pupil_refined,
                        iris_refined=result.iris_refined,
                        lateral_canthus_refined=result.lateral_canthus_refined,
                        medial_canthus_refined=result.medial_canthus_refined,
                        mode=mode,
                        eye=eye,
                        conjunctiva_gap_mm=sw_m.est_mm if sw_m is not None else None,
                        conjunctiva_rays_found=sw_m.valid_rays if sw_m is not None else None,
                        conjunctiva_rays_total=sw_m.total_rays if sw_m is not None else None,
                    )
                )
            except PoseSkippedError as exc:
                skip_pose = exc.head_pose
                records.append(
                    TimeSeriesRecord(
                        timestamp=cap_ts.timestamp,
                        timestamp_source=cap_ts.source,
                        filename=path.name,
                        status="skipped",
                        error=exc.reason,
                        score=None,
                        score_raw=None,
                        pupil_rel_pos=None,
                        conjunctiva_score=None,
                        lateral_sclera_px=None,
                        lateral_sclera_ratio=None,
                        lateral_sclera_area_ratio=None,
                        eye_width_px=exc.eye_width_px,
                        iris_radius_px=None,
                        head_yaw_deg=skip_pose.yaw_deg if skip_pose is not None else None,
                        head_pitch_deg=skip_pose.pitch_deg if skip_pose is not None else None,
                        head_roll_deg=skip_pose.roll_deg if skip_pose is not None else None,
                        full_face=exc.full_face,
                        pupil_refined=None,
                        iris_refined=None,
                        lateral_canthus_refined=None,
                        medial_canthus_refined=None,
                        mode=mode,
                        eye=eye,
                        conjunctiva_gap_mm=None,
                    )
                )
            except (DetectionError, ValueError, OSError) as exc:
                records.append(
                    TimeSeriesRecord(
                        timestamp=cap_ts.timestamp,
                        timestamp_source=cap_ts.source,
                        filename=path.name,
                        status="error",
                        error=str(exc),
                        score=None,
                        score_raw=None,
                        pupil_rel_pos=None,
                        conjunctiva_score=None,
                        lateral_sclera_px=None,
                        lateral_sclera_ratio=None,
                        lateral_sclera_area_ratio=None,
                        eye_width_px=None,
                        iris_radius_px=None,
                        head_yaw_deg=None,
                        head_pitch_deg=None,
                        head_roll_deg=None,
                        full_face=None,
                        pupil_refined=None,
                        iris_refined=None,
                        lateral_canthus_refined=None,
                        medial_canthus_refined=None,
                        mode=mode,
                        eye=eye,
                        conjunctiva_gap_mm=None,
                    )
                )
    return records, calibration


def write_csv(records: Sequence[TimeSeriesRecord], output_path: Path) -> None:
    """Write measurement time-series records to a CSV file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_COLUMNS)
        for rec in records:
            writer.writerow(
                [
                    rec.timestamp.isoformat(),
                    rec.timestamp_source,
                    rec.filename,
                    rec.status,
                    _fmt_float(rec.score, 2),
                    _fmt_float(rec.score_raw, 2),
                    _fmt_float(rec.pupil_rel_pos, 3),
                    _fmt_float(rec.conjunctiva_score, 2),
                    _fmt_float(rec.lateral_sclera_px, 1),
                    _fmt_float(rec.lateral_sclera_ratio, 3),
                    _fmt_float(rec.lateral_sclera_area_ratio, 3),
                    _fmt_float(rec.eye_width_px, 1),
                    _fmt_float(rec.iris_radius_px, 1),
                    _fmt_float(rec.head_yaw_deg, 1),
                    _fmt_float(rec.head_pitch_deg, 1),
                    _fmt_float(rec.head_roll_deg, 1),
                    _fmt_bool(rec.full_face),
                    _fmt_bool(rec.pupil_refined),
                    _fmt_bool(rec.iris_refined),
                    _fmt_bool(rec.lateral_canthus_refined),
                    _fmt_bool(rec.medial_canthus_refined),
                    rec.mode,
                    rec.eye,
                    _fmt_float(rec.conjunctiva_gap_mm, 1),
                    _fmt_int(rec.conjunctiva_rays_found),
                    _fmt_int(rec.conjunctiva_rays_total),
                    _fmt_bool(rec.check_by_eye),
                    rec.error,
                ]
            )


def _positive_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError(f"value must be positive, got {raw!r}")
    return value


def _non_negative_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}") from exc
    if not math.isfinite(value) or value < 0.0:
        raise argparse.ArgumentTypeError(f"value must be non-negative, got {raw!r}")
    return value


def _clearance_threshold_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid float value: {raw!r}") from exc
    if not math.isfinite(value) or not (0.0 < value < 4.0):
        raise argparse.ArgumentTypeError(
            f"clearance threshold must be strictly between 0 and 4, got {raw!r}"
        )
    return value


def write_timeline_plot(
    records: Sequence[TimeSeriesRecord],
    plot_path: Path,
    *,
    mode: MeasurementMode = "axial",
    eye: MeasuredEye = "right",
    include_trend: bool = True,
    forecast_days: float = DEFAULT_FORECAST_DAYS,
    trend_window_days: float | None = None,
    precomputed_trend: LinearTrend | None = None,
    precomputed_analysis: RecoveryAnalysis | None = None,
    trend_model: TrendModel = "linear",
    clearance_threshold: float = DEFAULT_CLEARANCE_THRESHOLD,
    daily: bool = True,
    daily_stat: DailyStat = "mean",
    show_pose_panel: bool | None = None,
    min_yaw_deg: float | None = None,
    max_yaw_deg: float | None = None,
    max_pitch_deg: float | None = None,
) -> bool:
    """Plot the duction score time series with optional daily aggregation, trend & pose panel."""
    valid = [r for r in records if r.status == "ok" and r.score is not None]
    if not valid:
        return False

    raw_times = [r.timestamp for r in valid]
    raw_scores = [r.score for r in valid if r.score is not None]
    raw_yaws = [r.head_yaw_deg for r in valid]
    eye_title = "Left Eye" if eye == "left" else "Right Eye"
    title = (
        f"{eye_title} Lateral Conjunctiva Duction Time Series"
        if mode == "sideways"
        else f"{eye_title} Pupil Axial Position Time Series"
    )

    raw_points: list[tuple[datetime, float]] | None = None
    spread_bars: list[tuple[float, float]] | None = None
    obs_counts: list[int] | None = None
    obs_std_devs: list[float | None] | None = None
    obs_confirmed: list[bool] | None = None
    point_label = "Measurements"
    resolved_trend = precomputed_trend
    resolved_analysis = precomputed_analysis
    no_trend_subtitle: str | None = None

    if daily:
        aggs = aggregate_by_day(raw_times, raw_scores, stat=daily_stat, yaws=raw_yaws)
        plot_times = [a.timestamp for a in aggs]
        plot_scores = [a.value for a in aggs]
        obs_counts = [a.count for a in aggs]
        obs_std_devs = [a.std_dev for a in aggs]
        if daily_stat == "best2":
            obs_confirmed = [a.confirmed for a in aggs]
            point_label = f"Daily {daily_stat}"
        if any(a.count > 1 for a in aggs):
            raw_points = list(zip(raw_times, raw_scores, strict=True))
            spread_bars = [(a.min_value, a.max_value) for a in aggs]
            point_label = f"Daily {daily_stat}"
        if include_trend:
            if trend_model == "linear" and resolved_trend is None:
                resolved_trend, _ = _compute_records_trend(
                    records,
                    trend_window_days=trend_window_days,
                    daily=True,
                    daily_stat=daily_stat,
                )
            elif trend_model != "linear" and resolved_analysis is None:
                resolved_analysis, _ = _compute_records_analysis(
                    records,
                    trend_model=trend_model,
                    clearance_threshold=clearance_threshold,
                    trend_window_days=trend_window_days,
                    daily=True,
                    daily_stat=daily_stat,
                )
            has_fit = (
                resolved_trend is not None
                if trend_model == "linear"
                else resolved_analysis is not None
            )
            if not has_fit:
                if len(aggs) < 2 and len(valid) >= 2:
                    no_trend_subtitle = "Need >=2 distinct days for daily trend (use --no-daily)"
                elif trend_window_days is not None and len(aggs) >= 2:
                    no_trend_subtitle = "Fewer than 2 distinct days within --trend-window"
    else:
        plot_times = raw_times
        plot_scores = raw_scores

    eff_show_pose = (mode == "sideways") if show_pose_panel is None else show_pose_panel
    pose_points: list[PosePoint] | None = None
    if eff_show_pose or mode == "sideways":
        pts: list[PosePoint] = []
        for r in records:
            if r.head_yaw_deg is None:
                continue
            if r.status == "ok" and r.score is not None:
                pts.append(
                    PosePoint(
                        timestamp=r.timestamp,
                        yaw_deg=r.head_yaw_deg,
                        pitch_deg=r.head_pitch_deg,
                        skipped=False,
                        score=r.score,
                        check_by_eye=bool(r.check_by_eye),
                    )
                )
            elif r.status in ("skipped", "excluded_yaw"):
                pts.append(
                    PosePoint(
                        timestamp=r.timestamp,
                        yaw_deg=r.head_yaw_deg,
                        pitch_deg=r.head_pitch_deg,
                        skipped=True,
                        score=None,
                    )
                )
        pose_points = pts if pts else None

    eff_min_yaw = (
        DEFAULT_SIDEWAYS_MIN_YAW_DEG
        if (mode == "sideways" and min_yaw_deg is None)
        else min_yaw_deg
    )
    steep_yaw: float | None = None
    if mode == "sideways":
        steep_yaw = min(SIDEWAYS_STEEP_YAW_DEG, max_yaw_deg or SIDEWAYS_STEEP_YAW_DEG)
    eff_max_pitch = (
        DEFAULT_SIDEWAYS_MAX_PITCH_DEG
        if (mode == "sideways" and max_pitch_deg is None)
        else max_pitch_deg
    )

    plot_timeline(
        plot_times,
        plot_scores,
        plot_path,
        include_trend=include_trend,
        forecast_days=forecast_days,
        trend_window_days=None if daily else trend_window_days,
        precomputed_trend=resolved_trend,
        precomputed_analysis=resolved_analysis,
        allow_refit=not daily,
        no_trend_subtitle=no_trend_subtitle,
        trend_model=trend_model,
        clearance_threshold=clearance_threshold,
        obs_counts=obs_counts,
        obs_std_devs=obs_std_devs,
        obs_confirmed=obs_confirmed,
        title=title,
        raw_points=raw_points,
        spread_bars=spread_bars,
        point_label=point_label,
        pose_points=pose_points,
        show_pose_panel=eff_show_pose,
        min_yaw_deg=eff_min_yaw,
        steep_yaw_deg=steep_yaw,
        max_pitch_deg=eff_max_pitch,
        eye=eye,
    )
    return True


def _filter_raw_trend_window(
    times: Sequence[datetime],
    scores: Sequence[float],
    trend_window_days: float,
    yaws: Sequence[float | None] | None = None,
) -> tuple[list[datetime], list[float], list[float | None] | None]:
    """Restrict raw `(times, scores[, yaws])` to shots within `trend_window_days` of latest."""
    if trend_window_days <= 0.0:
        raise ValueError("trend_window_days must be positive")
    if not times:
        return [], [], ([] if yaws is not None else None)
    latest_ts = max(t.timestamp() for t in times)
    cutoff = latest_ts - trend_window_days * 86_400.0
    kept_t: list[datetime] = []
    kept_s: list[float] = []
    kept_y: list[float | None] | None = [] if yaws is not None else None
    yaw_iter: Sequence[float | None] = yaws if yaws is not None else (None,) * len(times)
    for t, s, y in zip(times, scores, yaw_iter, strict=True):
        if t.timestamp() >= cutoff - 1e-6:
            kept_t.append(t)
            kept_s.append(s)
            if kept_y is not None:
                kept_y.append(y)
    return kept_t, kept_s, kept_y


def _compute_records_analysis(
    records: Sequence[TimeSeriesRecord],
    *,
    trend_model: TrendModel = "linear",
    clearance_threshold: float = DEFAULT_CLEARANCE_THRESHOLD,
    trend_window_days: float | None = None,
    daily: bool = True,
    daily_stat: DailyStat = "mean",
) -> tuple[RecoveryAnalysis | None, list[DailyAggregate]]:
    valid = [r for r in records if r.status == "ok" and r.score is not None]
    if not valid:
        return None, []
    times = [r.timestamp for r in valid]
    scores = [r.score for r in valid if r.score is not None]
    yaws = [r.head_yaw_deg for r in valid]
    if daily:
        aggs = aggregate_by_day(times, scores, stat=daily_stat, yaws=yaws)
        if trend_window_days is not None:
            win_times, win_scores, win_yaws = _filter_raw_trend_window(
                times, scores, trend_window_days, yaws=yaws
            )
            fit_aggs = aggregate_by_day(win_times, win_scores, stat=daily_stat, yaws=win_yaws)
        else:
            fit_aggs = aggs
        if len(fit_aggs) < 2:
            return None, aggs
        analysis = fit_recovery_analysis(
            [a.timestamp for a in fit_aggs],
            [a.value for a in fit_aggs],
            model=trend_model,
            clearance_threshold=clearance_threshold,
            obs_counts=[a.count for a in fit_aggs],
            obs_std_devs=[a.std_dev for a in fit_aggs],
            obs_confirmed=[a.confirmed for a in fit_aggs] if daily_stat == "best2" else None,
        )
        return analysis, aggs
    if len(valid) < 2:
        return None, []
    analysis = fit_recovery_analysis(
        times,
        scores,
        model=trend_model,
        clearance_threshold=clearance_threshold,
        trend_window_days=trend_window_days,
    )
    return analysis, []


def _compute_records_trend(
    records: Sequence[TimeSeriesRecord],
    *,
    trend_window_days: float | None = None,
    daily: bool = True,
    daily_stat: DailyStat = "mean",
) -> tuple[LinearTrend | None, list[DailyAggregate]]:
    valid = [r for r in records if r.status == "ok" and r.score is not None]
    if not valid:
        return None, []
    times = [r.timestamp for r in valid]
    scores = [r.score for r in valid if r.score is not None]
    yaws = [r.head_yaw_deg for r in valid]
    if daily:
        aggs = aggregate_by_day(times, scores, stat=daily_stat, yaws=yaws)
        if trend_window_days is not None:
            win_times, win_scores, win_yaws = _filter_raw_trend_window(
                times, scores, trend_window_days, yaws=yaws
            )
            fit_aggs = aggregate_by_day(win_times, win_scores, stat=daily_stat, yaws=win_yaws)
        else:
            fit_aggs = aggs
        if len(fit_aggs) < 2:
            return None, aggs
        trend = fit_linear_trend(
            [a.timestamp for a in fit_aggs],
            [a.value for a in fit_aggs],
        )
        return trend, aggs
    if len(valid) < 2:
        return None, []
    return fit_linear_trend(times, scores, trend_window_days=trend_window_days), []


def _describe_shots(records: Sequence[TimeSeriesRecord]) -> str:
    """Count, average and pooled within-day spread of measured shots."""
    scored = [(r.timestamp, r.score) for r in records if r.score is not None]
    if not scored:
        return "0 shots"
    scores = [score for _, score in scored]
    days = [d for d in aggregate_by_day([t for t, _ in scored], scores) if d.std_dev is not None]
    text = f"{len(scores)} shots, average {sum(scores) / len(scores):.1f}"
    extra_shots = sum(d.count - 1 for d in days)
    if extra_shots == 0:
        return f"{text}, no day with repeat shots"
    pooled = sum((d.count - 1) * (d.std_dev or 0.0) ** 2 for d in days) / extra_shots
    return f"{text}, within-day spread (SD) {math.sqrt(pooled):.2f}"


def _steep_turn_comparison(
    records: Sequence[TimeSeriesRecord],
    *,
    trend_model: TrendModel = "linear",
    clearance_threshold: float = DEFAULT_CLEARANCE_THRESHOLD,
    trend_window_days: float | None = None,
    daily: bool = True,
    daily_stat: DailyStat = "mean",
    include_trend: bool = True,
) -> str | None:
    """Show how much shots past the steep head-turn limit affect a sideways result (#62).

    Returns ``None`` when no measured shot is that steep. The main result is not changed.
    """
    ok = [r for r in records if r.status == "ok" and r.score is not None]
    kept = [
        r for r in ok if r.head_yaw_deg is None or abs(r.head_yaw_deg) <= SIDEWAYS_STEEP_YAW_DEG
    ]
    if len(kept) == len(ok):
        return None
    limit = f"{SIDEWAYS_STEEP_YAW_DEG:g} deg"
    lines = [
        f"Effect of {len(ok) - len(kept)} shot(s) with the head turned more than {limit}:",
        f"  With them (used above): {_describe_shots(ok)}",
        f"  Without them:           {_describe_shots(kept)}",
    ]
    if include_trend:
        analysis, _ = _compute_records_analysis(
            kept,
            trend_model=trend_model,
            clearance_threshold=clearance_threshold,
            trend_window_days=trend_window_days,
            daily=daily,
            daily_stat=daily_stat,
        )
        summary = (
            "too few shots for a trend" if analysis is None else format_recovery_summary(analysis)
        )
        lines.append(f"  Trend without them:     {summary}")
    return "\n".join(lines)


def _print_daily_summary(aggregates: Sequence[DailyAggregate], stat: DailyStat) -> None:
    if not aggregates:
        return
    if stat != "best2" and not any(a.count > 1 for a in aggregates):
        return
    print(f"\nDaily summary ({stat}):")
    if stat == "best2":
        header = f"{'Date':<12} {'N':>3} {'Score':>7} {'Range':>12} {'SD':>7}  {'Status':<11}"
    else:
        header = f"{'Date':<12} {'N':>3} {'Score':>7} {'Range':>12} {'SD':>7}"
    print(header)
    print("-" * len(header))
    for agg in aggregates:
        range_s = (
            f"{agg.min_value:.1f}-{agg.max_value:.1f}" if agg.count > 1 else f"{agg.value:.1f}"
        )
        sd_s = f"{agg.std_dev:.1f}" if agg.std_dev is not None else "-"
        if stat == "best2":
            status_s = "confirmed" if agg.confirmed else "unconfirmed"
            print(
                f"{agg.day.isoformat():<12} {agg.count:>3} {agg.value:>7.1f} "
                f"{range_s:>12} {sd_s:>7}  {status_s:<11}"
            )
        else:
            print(
                f"{agg.day.isoformat():<12} {agg.count:>3} {agg.value:>7.1f} "
                f"{range_s:>12} {sd_s:>7}"
            )


def _print_summary(
    records: Sequence[TimeSeriesRecord],
    calibration: Calibration,
    straight_ref: Path | None,
    other_ref: Path | None,
    *,
    mode: MeasurementMode = "axial",
    eye: MeasuredEye = "right",
) -> None:
    if mode == "sideways":
        baseline_2r = (
            calibration.straight_gap_over_2r
            if calibration.straight_gap_over_2r is not None
            else DEFAULT_STRAIGHT_GAP_OVER_2R
        )
        baseline_mm = MEAN_CORNEAL_DIAMETER_MM * baseline_2r
        src_note = (
            f" ({straight_ref.name})"
            if straight_ref is not None and calibration.straight_gap_over_2r is not None
            else " (default)"
        )
        print(
            f"Mode: sideways | Eye: {eye} | Calibration{src_note}: "
            f"0.0 anchor=0.0 mm, 4.0 anchor={baseline_2r:.2f} x 2r (~{baseline_mm:.1f} mm)\n"
        )
        header = (
            f"{'Timestamp':<26} {'File':<16} {'Score':>6} {'Raw':>6} "
            f"{'Gap(mm)':>8} {'Yaw':>7} {'Gap(px)':>8} {'Rays':>5} {'Status':<12}"
        )
    else:
        if straight_ref is not None or other_ref is not None:
            parts = []
            if calibration.buried_pupil_ratio is not None:
                parts.append(f"0.0 anchor={calibration.buried_pupil_ratio * 100:.1f}%")
            parts.append(f"4.0 anchor={calibration.straight_ahead_ratio * 100:.1f}%")
            sources = [p.name for p in (other_ref, straight_ref) if p is not None]
            print(f"Calibration ({', '.join(sources)}): {', '.join(parts)}\n")
            if other_ref is not None and calibration.buried_pupil_ratio is None:
                opposite = "left" if eye == "right" else "right"
                print(
                    f"Note: {other_ref.name} was not used for the 0.0 anchor: the {opposite} "
                    "eye is not abducted in it. Provide an OTHER_EYE photo with the "
                    f"{opposite} eye fully abducted to calibrate --eye {eye}.\n"
                )

        header = (
            f"{'Timestamp':<26} {'File':<16} {'Score':>6} {'Raw':>6} "
            f"{'Pupil%':>7} {'Yaw':>7} {'Gap(px)':>8} {'Status':<12}"
        )
    print(header)
    print("-" * len(header))
    for rec in records:
        ts_str = rec.timestamp.isoformat(timespec="seconds")
        score_s = f"{rec.score:.1f}" if rec.score is not None else "-"
        raw_s = f"{rec.score_raw:.1f}" if rec.score_raw is not None else "-"
        yaw_s = f"{rec.head_yaw_deg:+.0f}d" if rec.head_yaw_deg is not None else "-"
        gap_s = f"{rec.lateral_sclera_px:.1f}" if rec.lateral_sclera_px is not None else "-"
        if rec.status == "ok":
            status_s = "ok (no white found: check by eye)" if rec.check_by_eye else "ok"
        elif rec.status == "excluded_yaw":
            status_s = "excluded_yaw"
        elif rec.status == "skipped":
            status_s = f"SKIP: {rec.error}"
        else:
            status_s = f"ERR: {rec.error}"
        if mode == "sideways":
            mm_s = f"{rec.conjunctiva_gap_mm:.1f}mm" if rec.conjunctiva_gap_mm is not None else "-"
            rays_s = (
                f"{rec.conjunctiva_rays_found}/{rec.conjunctiva_rays_total}"
                if rec.conjunctiva_rays_found is not None and rec.conjunctiva_rays_total is not None
                else "-"
            )
            print(
                f"{ts_str:<26} {rec.filename:<16} {score_s:>6} {raw_s:>6} "
                f"{mm_s:>8} {yaw_s:>7} {gap_s:>8} {rays_s:>5} {status_s}"
            )
        else:
            pos_s = f"{rec.pupil_rel_pos * 100:.1f}%" if rec.pupil_rel_pos is not None else "-"
            print(
                f"{ts_str:<26} {rec.filename:<16} {score_s:>6} {raw_s:>6} "
                f"{pos_s:>7} {yaw_s:>7} {gap_s:>8} {status_s}"
            )

    n_ok = sum(1 for r in records if r.status == "ok")
    n_skip = sum(1 for r in records if r.status in ("skipped", "excluded_yaw"))
    n_err = sum(1 for r in records if r.status == "error")
    if n_skip > 0 or n_err > 0:
        print(f"\nCounts: {n_ok} measured, {n_skip} skipped, {n_err} error(s)")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="eye-duction",
        description=(
            "Measure right-eye pupil axial position across a directory of selfie images "
            "on a 0 (fully buried on right) to 4 (pointing straight forward) scale."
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
        "--mode",
        choices=("axial", "sideways"),
        default="axial",
        help=(
            "Measurement mode: 'axial' tracks frontal pupil position along the canthus axis "
            "(default); 'sideways' measures visible lateral conjunctiva normalized by iris "
            "diameter for oblique head-turned maximal-gaze photos"
        ),
    )
    parser.add_argument(
        "--eye",
        choices=("right", "left"),
        default="right",
        help=(
            "Anatomical eye to measure: 'right' (default) or 'left'. Sideways pose direction, "
            "calibration references, overlays, and chart titles automatically follow --eye"
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output/measurements.csv"),
        help="CSV output path (default: output/measurements.csv)",
    )
    parser.add_argument(
        "--overlay-dir",
        type=Path,
        default=Path("output/overlays"),
        help="Directory for annotated verification images (default: output/overlays)",
    )
    parser.add_argument(
        "--no-overlays",
        action="store_true",
        help="Disable saving annotated verification images",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=None,
        help="Optional path to save a time-series chart (e.g. output/timeline.png)",
    )
    parser.add_argument(
        "--forecast-days",
        type=_non_negative_float,
        default=DEFAULT_FORECAST_DAYS,
        help=(
            "Number of days to extend the trend cone past the latest measurement "
            f"(default: {DEFAULT_FORECAST_DAYS})"
        ),
    )
    parser.add_argument(
        "--trend-model",
        choices=("linear", "auto", "gp", "exp-decay", "hinge-linear"),
        default="linear",
        help=(
            "Trend / recovery model for summary and timeline plot: 'linear' (OLS + Fieller "
            "cone, default), 'auto' (Matérn-3/2 GP smoother + BIC-gated exponential recovery "
            "once a multi-day downslope is supported), 'gp' (GP smoother only), 'exp-decay' "
            "(BIC-gated segmented exponential decay), or 'hinge-linear' (BIC-gated segmented "
            "linear decline to 0.0)"
        ),
    )
    parser.add_argument(
        "--clearance-threshold",
        type=_clearance_threshold_float,
        default=DEFAULT_CLEARANCE_THRESHOLD,
        help=(
            "Target score threshold for exponential decay clearance projection "
            f"(default: {DEFAULT_CLEARANCE_THRESHOLD})"
        ),
    )
    parser.add_argument(
        "--trend-window",
        type=_positive_float,
        default=None,
        help="Optional trailing window in days for trend fitting (default: all data)",
    )
    parser.add_argument(
        "--no-trend",
        action="store_true",
        help="Disable linear trend line and uncertainty cone on the timeline chart",
    )
    parser.add_argument(
        "--daily-stat",
        choices=("mean", "median", "best2"),
        default=None,
        help=(
            "Summary statistic used to aggregate multiple shots taken on the same local "
            "calendar day for trend fitting and plotting: 'mean' (default), 'median', or "
            "'best2' (mean of the two lowest of each sitting's first 3 usable shots within "
            "+/-5 deg of their median yaw, with unconfirmed days down-weighted in GP fits "
            "and drawn hollow; cannot be combined with --no-daily)"
        ),
    )
    parser.add_argument(
        "--no-daily",
        action="store_true",
        help="Disable local calendar-day aggregation and fit/plot individual photos directly",
    )
    parser.add_argument(
        "--max-yaw",
        type=_positive_float,
        default=None,
        help=(
            "Optional max allowed absolute head yaw in degrees (default: no limit); photos "
            "exceeding this are marked excluded_yaw in CSV and omitted from the trend and "
            "timeline scores (photos whose head pose cannot be estimated are kept as ok). In "
            "sideways mode it must be greater than --min-yaw"
        ),
    )
    parser.add_argument(
        "--min-yaw",
        type=_non_negative_float,
        default=None,
        help=(
            "Minimum head yaw in degrees in the abduction direction (sideways mode only; "
            f"default: {DEFAULT_SIDEWAYS_MIN_YAW_DEG:g}; pass 0 to disable)"
        ),
    )
    parser.add_argument(
        "--max-pitch",
        type=_non_negative_float,
        default=None,
        help=(
            "Maximum allowed absolute head pitch in degrees (sideways mode only; "
            f"default: {DEFAULT_SIDEWAYS_MAX_PITCH_DEG:g}; pass 0 to disable)"
        ),
    )
    parser.add_argument(
        "--no-pose-panel",
        action="store_true",
        help="Disable the companion head-pose panel below the timeline chart in sideways mode",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=Path("reference"),
        help=(
            "Directory containing STRAIGHT and/or OTHER_EYE calibration photos (default: reference)"
        ),
    )
    parser.add_argument(
        "--calibrate-straight",
        type=Path,
        default=None,
        help="Explicit path to a straight-ahead reference image (overrides reference-dir)",
    )
    parser.add_argument(
        "--calibrate-other-eye",
        type=Path,
        default=None,
        help=(
            "Explicit path to a fully abducted other-eye reference image (overrides reference-dir)"
        ),
    )
    parser.add_argument(
        "--no-calibrate",
        action="store_true",
        help="Disable reference-image calibration and use manual anchor flags",
    )
    parser.add_argument(
        "--straight-ahead-pos",
        type=float,
        default=DEFAULT_STRAIGHT_AHEAD_RATIO,
        help=(
            "Fallback normalized pupil axial position (0..1) when looking straight ahead "
            f"(default: {DEFAULT_STRAIGHT_AHEAD_RATIO})"
        ),
    )
    parser.add_argument(
        "--buried-pos",
        type=float,
        default=None,
        help="Fallback normalized pupil axial position (0..1) at score 0 when uncalibrated",
    )
    parser.add_argument(
        "--straight-gap-ratio",
        type=_positive_float,
        default=None,
        help=(
            "Fallback straight-ahead lateral conjunctiva gap/(2r) ratio in sideways mode, "
            f"used only when no straight reference is available "
            f"(default: {DEFAULT_STRAIGHT_GAP_OVER_2R})"
        ),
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    overlay_dir: Path | None = None if args.no_overlays else args.overlay_dir
    straight_ref, other_ref = resolve_reference_paths(
        reference_dir=args.reference_dir,
        straight_path=args.calibrate_straight,
        other_eye_path=args.calibrate_other_eye,
        no_calibrate=args.no_calibrate,
    )
    mode: MeasurementMode = args.mode
    eye: MeasuredEye = args.eye
    if mode == "sideways" and args.max_yaw is not None:
        min_yaw = DEFAULT_SIDEWAYS_MIN_YAW_DEG if args.min_yaw is None else args.min_yaw
        if args.max_yaw <= min_yaw:
            parser.error(f"--max-yaw must be greater than --min-yaw ({min_yaw:g}) in sideways mode")
    if mode == "axial" and (args.min_yaw is not None or args.max_pitch is not None):
        parser.error("--min-yaw and --max-pitch are only supported with --mode sideways")
    if args.no_daily and args.daily_stat is not None:
        parser.error("--daily-stat cannot be combined with --no-daily")
    excluded_refs: list[Path] = []
    try:
        records, calibration = process_directory(
            args.input_dir,
            model_path=args.model,
            overlay_dir=overlay_dir,
            mode=mode,
            eye=eye,
            straight_ahead_ratio=args.straight_ahead_pos,
            buried_pupil_ratio=args.buried_pos,
            straight_gap_over_2r=args.straight_gap_ratio,
            straight_ref_path=straight_ref,
            other_eye_ref_path=other_ref,
            max_yaw_deg=args.max_yaw,
            min_yaw_deg=args.min_yaw,
            max_pitch_deg=args.max_pitch,
            mirrored=args.mirrored,
            excluded_refs=excluded_refs,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if excluded_refs:
        names = ", ".join(p.name for p in excluded_refs)
        print(
            f"Excluded {len(excluded_refs)} calibration reference(s) from the time series ({names})"
        )

    if not records:
        print(f"No supported images found in {args.input_dir}", file=sys.stderr)
        return 1

    write_csv(records, args.output)
    _print_summary(records, calibration, straight_ref, other_ref, mode=mode, eye=eye)

    use_daily = not args.no_daily
    daily_stat: DailyStat = args.daily_stat if args.daily_stat is not None else "mean"
    trend_model: TrendModel = args.trend_model
    clearance_threshold: float = args.clearance_threshold
    analysis: RecoveryAnalysis | None = None
    trend: LinearTrend | None = None
    daily_aggs: list[DailyAggregate] = []

    if use_daily:
        computed_analysis, daily_aggs = _compute_records_analysis(
            records,
            trend_model=trend_model,
            clearance_threshold=clearance_threshold,
            trend_window_days=args.trend_window,
            daily=True,
            daily_stat=daily_stat,
        )
        _print_daily_summary(daily_aggs, daily_stat)
        if not args.no_trend:
            analysis = computed_analysis
    elif not args.no_trend:
        analysis, _ = _compute_records_analysis(
            records,
            trend_model=trend_model,
            clearance_threshold=clearance_threshold,
            trend_window_days=args.trend_window,
            daily=False,
            daily_stat=daily_stat,
        )

    if analysis is not None:
        trend = analysis.linear
        if trend_model == "linear":
            print(f"\n{format_trend_summary(trend)}")
        else:
            print(f"\n{format_recovery_summary(analysis)}")
        print(f"Note: {TREND_INTERVAL_NOTE}")
    elif not args.no_trend and use_daily:
        valid_ok = sum(1 for r in records if r.status == "ok" and r.score is not None)
        if valid_ok >= 2 and len(daily_aggs) < 2:
            print(
                "\nTrend skipped: need >=2 distinct days for daily trend "
                "(pass --no-daily to fit individual shots)."
            )
        elif args.trend_window is not None and len(daily_aggs) >= 2:
            print("\nTrend skipped: fewer than 2 distinct days within --trend-window.")

    # A minimum at or past the limit means steep turns were asked for.
    if mode == "sideways" and (args.min_yaw or 0.0) < SIDEWAYS_STEEP_YAW_DEG:
        comparison = _steep_turn_comparison(
            records,
            trend_model=trend_model,
            clearance_threshold=clearance_threshold,
            trend_window_days=args.trend_window,
            daily=use_daily,
            daily_stat=daily_stat,
            include_trend=not args.no_trend,
        )
        if comparison is not None:
            print(f"\n{comparison}")

    print(f"\nWrote {len(records)} row(s) to {args.output}")
    if overlay_dir is not None:
        print(f"Saved verification overlay(s) to {overlay_dir}")

    if args.plot is not None and write_timeline_plot(
        records,
        args.plot,
        mode=mode,
        eye=eye,
        include_trend=not args.no_trend,
        forecast_days=args.forecast_days,
        trend_window_days=args.trend_window,
        precomputed_trend=trend,
        precomputed_analysis=analysis if trend_model != "linear" else None,
        trend_model=trend_model,
        clearance_threshold=clearance_threshold,
        daily=use_daily,
        daily_stat=daily_stat,
        show_pose_panel=(mode == "sideways") and not args.no_pose_panel,
        min_yaw_deg=args.min_yaw,
        max_yaw_deg=args.max_yaw,
        max_pitch_deg=args.max_pitch,
    ):
        print(f"Saved timeline chart to {args.plot}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Timeline plotting with linear or hybrid GP/recovery trend curves and uncertainty cones."""

from __future__ import annotations

import math
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eye-duction-mpl")

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np

from eye_duction.recovery import (
    DEFAULT_CLEARANCE_THRESHOLD,
    ClearanceForecast,
    RecoveryAnalysis,
    TrendModel,
    fit_recovery_analysis,
)
from eye_duction.trend import LinearTrend, ZeroCrossingForecast, fit_linear_trend

DEFAULT_FORECAST_DAYS = 5.0
INNER_CONFIDENCE = 0.68
_SECONDS_PER_DAY = 86_400.0


@dataclass(frozen=True)
class PosePoint:
    """Head-pose sample for a single photo rendered on the timeline / pose panel."""

    timestamp: datetime
    yaw_deg: float
    pitch_deg: float | None = None
    skipped: bool = False
    score: float | None = None
    check_by_eye: bool = False


def _fmt_date(dt: datetime, *, include_year: bool = True) -> str:
    return dt.strftime("%b %d, %Y") if include_year else dt.strftime("%b %d")


def _midnight_ticks(
    origin: datetime, x_left: float, x_right: float, *, max_ticks: int = 8
) -> list[float]:
    """Evenly spaced tick positions at local midnights, in days from `origin`.

    Whole-day steps keep date labels evenly spaced and true to the day they mark. Falls back to
    the origin itself when no midnight is in view.
    """
    midnight = origin.replace(hour=0, minute=0, second=0, microsecond=0)
    offset = (midnight - origin).total_seconds() / _SECONDS_PER_DAY
    first, last = math.ceil(x_left - offset), math.floor(x_right - offset)
    if last < first:
        return [0.0]
    step = math.ceil((last - first + 1) / max_ticks)
    return [offset + k for k in range(first, last + 1, step)]


def _fmt_slope(slope: float) -> str:
    clean = 0.0 if slope == 0.0 else slope
    return f"{clean:+.2g}/day"


def format_forecast_text(
    forecast: ZeroCrossingForecast | None,
    *,
    has_uncertainty: bool,
    slope: float | None = None,
) -> str:
    """Format the projected 0.0 crossing date and confidence interval for plot/CLI display."""
    if forecast is None or forecast.projected_date is None:
        if slope is not None and slope < 0.0:
            return "Projected 0.0: >100 years (near-flat trend)"
        return "Projected 0.0: N/A (non-decreasing trend)"

    proj_str = _fmt_date(forecast.projected_date, include_year=True)
    if not has_uncertainty:
        return f"Projected 0.0: {proj_str} (need >=3 points for CI)"

    pct = round(forecast.confidence * 100)
    if forecast.earliest_date is not None and forecast.latest_date is not None:
        same_year = (
            forecast.earliest_date.year == forecast.latest_date.year == forecast.projected_date.year
        )
        early_s = _fmt_date(forecast.earliest_date, include_year=not same_year)
        late_s = _fmt_date(forecast.latest_date, include_year=not same_year)
        return f"Projected 0.0: {proj_str} ({pct}% CI: {early_s} - {late_s})"

    if forecast.earliest_date is not None:
        same_year = forecast.earliest_date.year == forecast.projected_date.year
        early_s = _fmt_date(forecast.earliest_date, include_year=not same_year)
        return f"Projected 0.0: {proj_str} ({pct}% CI: >= {early_s}, upper open)"

    return f"Projected 0.0: {proj_str} ({pct}% CI: unbounded)"


def format_trend_summary(
    trend: LinearTrend | None,
    *,
    confidence: float = 0.95,
) -> str:
    """Build a concise one-line trend, R^2, and projected-zero summary string."""
    if trend is None:
        return "Need >=2 dated measurements to compute linear trend"

    slope_str = _fmt_slope(trend.slope)
    if trend.has_uncertainty:
        fit_part = f"Linear trend: {slope_str} (R^2 = {trend.r_squared:.2f}, n={trend.n})"
    else:
        fit_part = f"Linear trend: {slope_str} (n={trend.n})"

    forecast = trend.forecast_zero(confidence=confidence)
    forecast_part = format_forecast_text(
        forecast,
        has_uncertainty=trend.has_uncertainty,
        slope=trend.slope,
    )
    return f"{fit_part}  |  {forecast_part}"


def format_clearance_text(
    forecast: ClearanceForecast | None,
    *,
    threshold: float = DEFAULT_CLEARANCE_THRESHOLD,
) -> str:
    """Format projected clearance date (`<= threshold` or `0.0`) with stability & CI."""
    target_lbl = "0.0" if threshold <= 1e-9 else f"<={threshold:g}"
    if forecast is None:
        return f"Projected {target_lbl}: N/A"

    stab = forecast.stability
    if stab.status == "leveling_off":
        detail = f" ({stab.reason})" if stab.reason else " (leveling above target)"
        return f"Projected {target_lbl}: N/A{detail}"

    if forecast.projected_date is None:
        if stab.reason:
            return f"Projected {target_lbl}: N/A ({stab.reason})"
        return f"Projected {target_lbl}: N/A"

    proj_str = _fmt_date(forecast.projected_date, include_year=True)
    if stab.status == "slipping":
        detail = stab.reason or "slipping forecast"
        return f"Projected {target_lbl}: {proj_str} (unreliable: {detail})"
    if stab.status == "extrapolated_far":
        detail = stab.reason or ">2x observed recovery span"
        return f"Projected {target_lbl}: {proj_str} (far extrapolation: {detail})"

    pct = round(forecast.confidence * 100)
    prefix = "provisional, " if stab.status == "provisional" else ""
    if forecast.earliest_date is not None and forecast.latest_date is not None:
        same_year = (
            forecast.earliest_date.year == forecast.latest_date.year == forecast.projected_date.year
        )
        early_s = _fmt_date(forecast.earliest_date, include_year=not same_year)
        late_s = _fmt_date(forecast.latest_date, include_year=not same_year)
        return f"Projected {target_lbl}: {proj_str} ({prefix}{pct}% CI: {early_s} - {late_s})"

    if forecast.earliest_date is not None:
        same_year = forecast.earliest_date.year == forecast.projected_date.year
        early_s = _fmt_date(forecast.earliest_date, include_year=not same_year)
        return f"Projected {target_lbl}: {proj_str} ({prefix}{pct}% CI: >= {early_s}, upper open)"

    return f"Projected {target_lbl}: {proj_str} ({prefix}{pct}% CI: unbounded)"


def format_recovery_summary(
    analysis: RecoveryAnalysis | None,
    *,
    confidence: float = 0.95,
) -> str:
    """Build a concise one-line summary for any supported trend/recovery model."""
    if analysis is None:
        return "Need >=2 dated measurements to compute trend"
    if analysis.model == "linear":
        return format_trend_summary(analysis.linear, confidence=confidence)

    if analysis.recovery is not None:
        fit = analysis.recovery
        since_s = (
            f" since {_fmt_date(fit.turnaround_date, include_year=False)}"
            if fit.variant != "monotonic"
            else ""
        )
        if fit.family == "exp-decay" and fit.half_life_days is not None:
            floor_s = f" ->~{fit.asymptote:.1f}" if fit.asymptote >= 0.05 else ""
            fit_part = (
                f"Recovering{since_s}{floor_s} "
                f"(t1/2={fit.half_life_days:.1f}d, R^2={fit.r_squared:.2f}, n={fit.n})"
            )
        else:
            fit_part = (
                f"Recovering{since_s} "
                f"({_fmt_slope(-fit.decay_rate)}, R^2={fit.r_squared:.2f}, n={fit.n})"
            )
        forecast = fit.forecast_clearance(
            threshold=analysis.clearance_threshold,
            confidence=confidence,
        )
        forecast_part = format_clearance_text(forecast, threshold=analysis.clearance_threshold)
        return f"{fit_part}  |  {forecast_part}"

    phase_labels = {
        "insufficient_data": "Pre-recovery (too few days)",
        "plateau": "Phase: plateau (no sustained downslope)",
        "worsening": "Phase: worsening",
        "recovering": "Phase: declining",
    }
    phase_str = phase_labels[analysis.phase]
    target_lbl = (
        "0.0" if analysis.clearance_threshold <= 1e-9 else f"<={analysis.clearance_threshold:g}"
    )

    if analysis.gp is not None:
        rate_s = _fmt_slope(analysis.gp.local_slope_at_end.rate_per_day)
        se_s = f"{analysis.gp.local_slope_at_end.std_error:.2g}"
        gp_part = f"GP rate: {rate_s} +/- {se_s} (n={analysis.n})"
        if analysis.model == "gp":
            return f"{phase_str}  |  {gp_part}"
        return f"{phase_str}  |  {gp_part}  |  Projected {target_lbl}: N/A"

    return f"{phase_str} (n={analysis.n})  |  Projected {target_lbl}: N/A"


NOT_MEDICAL_NOTE = "Personal tracking from photos. Not a medical device; not for diagnosis."
TREND_INTERVAL_NOTE = (
    "Trend bands: scatter of plotted scores only "
    "(calibration, pose, and same-sitting errors excluded)."
)


def plot_timeline(
    timestamps: Sequence[datetime],
    scores: Sequence[float],
    plot_path: Path,
    *,
    include_trend: bool = True,
    forecast_days: float = DEFAULT_FORECAST_DAYS,
    trend_window_days: float | None = None,
    confidence: float = 0.95,
    precomputed_trend: LinearTrend | None = None,
    precomputed_analysis: RecoveryAnalysis | None = None,
    allow_refit: bool = True,
    no_trend_subtitle: str | None = None,
    trend_model: TrendModel = "linear",
    clearance_threshold: float = DEFAULT_CLEARANCE_THRESHOLD,
    obs_counts: Sequence[int] | None = None,
    obs_std_devs: Sequence[float | None] | None = None,
    obs_confirmed: Sequence[bool] | None = None,
    title: str = "Right Eye Duction Score Time Series",
    raw_points: Sequence[tuple[datetime, float]] | None = None,
    spread_bars: Sequence[tuple[float, float]] | None = None,
    point_label: str = "Measurements",
    pose_points: Sequence[PosePoint] | None = None,
    show_pose_panel: bool = False,
    min_yaw_deg: float | None = None,
    steep_yaw_deg: float | None = None,
    max_pitch_deg: float | None = None,
    eye: Literal["right", "left"] = "right",
) -> LinearTrend | None:
    """Render the time-series plot with linear or recovery trend, uncertainty bands, and pose panel.

    The x-axis uses true elapsed calendar days tightly cropped to the observed data plus
    `forecast_days` to the right. Projected crossing / clearance dates and confidence
    intervals are shown as a subtitle label rather than stretching the plot.
    When daily aggregation is active, `raw_points` draws individual photos as translucent
    dots and `spread_bars` draws per-day `(min, max)` whiskers around the daily markers.
    When `show_pose_panel` is True and `pose_points` is non-empty, individual accepted shots
    are colored by head yaw and a shared-x companion panel underneath displays yaw, pitch,
    the accepted yaw band, and skipped photos as hollow markers.
    `steep_yaw_deg` closes the top of that band, and accepted shots turned further are ringed
    on the timeline (with or without the panel) because their scores run high.
    Accepted shots marked `check_by_eye` are drawn as open markers on the timeline.
    """
    if len(timestamps) != len(scores):
        raise ValueError("timestamps and scores must have equal length")
    if spread_bars is not None and len(spread_bars) != len(timestamps):
        raise ValueError("spread_bars must have the same length as timestamps")
    if obs_counts is not None and len(obs_counts) != len(timestamps):
        raise ValueError("obs_counts must have the same length as timestamps")
    if obs_std_devs is not None and len(obs_std_devs) != len(timestamps):
        raise ValueError("obs_std_devs must have the same length as timestamps")
    if obs_confirmed is not None and len(obs_confirmed) != len(timestamps):
        raise ValueError("obs_confirmed must have the same length as timestamps")
    if forecast_days < 0.0:
        raise ValueError("forecast_days must be non-negative")
    if not timestamps:
        return None
    if steep_yaw_deg is not None and min_yaw_deg is not None and min_yaw_deg >= steep_yaw_deg:
        steep_yaw_deg = None  # the caller asked for steep turns, so don't flag them

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.gridspec import GridSpec
    from matplotlib.ticker import FuncFormatter

    indices = sorted(range(len(timestamps)), key=lambda i: timestamps[i].timestamp())
    ordered_ts = [timestamps[i] for i in indices]
    ordered_scores = [float(scores[i]) for i in indices]
    ordered_spreads = (
        [(float(spread_bars[i][0]), float(spread_bars[i][1])) for i in indices]
        if spread_bars is not None
        else None
    )
    ordered_counts = [int(obs_counts[i]) for i in indices] if obs_counts is not None else None
    ordered_sds = [obs_std_devs[i] for i in indices] if obs_std_devs is not None else None
    ordered_confirmed = (
        [bool(obs_confirmed[i]) for i in indices] if obs_confirmed is not None else None
    )

    plot_origin = ordered_ts[0]
    origin_sec = plot_origin.timestamp()
    obs_days = [(t.timestamp() - origin_sec) / _SECONDS_PER_DAY for t in ordered_ts]
    max_obs_day = obs_days[-1]

    use_recovery = precomputed_analysis is not None or trend_model != "linear"
    trend: LinearTrend | None = None
    analysis: RecoveryAnalysis | None = None
    if include_trend:
        if use_recovery:
            if precomputed_analysis is not None:
                analysis = precomputed_analysis
            elif allow_refit:
                analysis = fit_recovery_analysis(
                    ordered_ts,
                    ordered_scores,
                    model=trend_model,
                    clearance_threshold=clearance_threshold,
                    obs_counts=ordered_counts,
                    obs_std_devs=ordered_sds,
                    obs_confirmed=ordered_confirmed,
                    trend_window_days=trend_window_days,
                )
            if analysis is not None:
                trend = analysis.linear
        else:
            if precomputed_trend is not None:
                trend = precomputed_trend
            elif allow_refit:
                trend = fit_linear_trend(
                    ordered_ts,
                    ordered_scores,
                    trend_window_days=trend_window_days,
                )

    has_pose_panel = bool(show_pose_panel and pose_points)
    accepted_pose = (
        [p for p in pose_points if not p.skipped and p.score is not None]
        if (has_pose_panel and pose_points is not None)
        else []
    )
    has_unconfirmed = ordered_confirmed is not None and not all(ordered_confirmed)
    use_yaw_colorbar = bool(accepted_pose) and (bool(raw_points) or not has_unconfirmed)
    yaw_norm: Normalize | None = None
    if use_yaw_colorbar:
        acc_yaws = [p.yaw_deg for p in accepted_pose]
        y_lo = min(acc_yaws)
        y_hi = max(acc_yaws)
        if min_yaw_deg is not None and min_yaw_deg > 0.0:
            if eye == "left":
                y_hi = max(y_hi, -min_yaw_deg)
            else:
                y_lo = min(y_lo, min_yaw_deg)
        if y_hi - y_lo < 2.0:
            mid = 0.5 * (y_lo + y_hi)
            y_lo, y_hi = mid - 1.0, mid + 1.0
        yaw_norm = Normalize(vmin=y_lo, vmax=y_hi)

    if has_pose_panel:
        fig = plt.figure(figsize=(9.4, 6.8), dpi=150)
        if use_yaw_colorbar:
            gs = GridSpec(
                2,
                2,
                figure=fig,
                height_ratios=[3.0, 1.25],
                width_ratios=[1.0, 0.028],
                hspace=0.12,
                wspace=0.035,
            )
            ax = fig.add_subplot(gs[0, 0])
            cax = fig.add_subplot(gs[0, 1])
            ax_pose = fig.add_subplot(gs[1, 0], sharex=ax)
        else:
            gs = GridSpec(2, 1, figure=fig, height_ratios=[3.0, 1.25], hspace=0.12)
            ax = fig.add_subplot(gs[0, 0])
            cax = None
            ax_pose = fig.add_subplot(gs[1, 0], sharex=ax)
    else:
        fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)
        cax = None
        ax_pose = None

    # Subtle target line at 0.0
    ax.axhline(0.0, color="#2e7d32", linestyle=":", linewidth=1.2, alpha=0.65, zorder=1)

    has_plotted_curve = False
    if analysis is not None and analysis.model != "linear":
        trend_offset_days = (analysis.origin.timestamp() - origin_sec) / _SECONDS_PER_DAY
        fit_start_plot = trend_offset_days
        fit_end_plot = max_obs_day
        forecast_end_plot = max_obs_day + forecast_days
        grid_plot = np.linspace(fit_start_plot, forecast_end_plot, 200)
        grid_model = grid_plot - trend_offset_days
        obs_mask = grid_plot <= fit_end_plot + 1e-9
        fcast_mask = grid_plot >= fit_end_plot - 1e-9

        if analysis.gp is not None:
            has_plotted_curve = True
            gp_outer = analysis.gp.evaluate_band(grid_model.tolist(), confidence=confidence)
            gp_inner = (
                analysis.gp.evaluate_band(grid_model.tolist(), confidence=INNER_CONFIDENCE)
                if confidence > INNER_CONFIDENCE
                else None
            )
            lo_out = np.clip(gp_outer.lower, 0.0, 4.0)
            hi_out = np.clip(gp_outer.upper, 0.0, 4.0)
            ax.fill_between(
                grid_plot,
                lo_out,
                hi_out,
                color="#1f77b4",
                alpha=0.14,
                label=f"{round(confidence * 100)}% GP CI",
                zorder=2,
            )
            ax.plot(grid_plot, lo_out, color="#1f77b4", linewidth=0.7, alpha=0.35, zorder=2)
            ax.plot(grid_plot, hi_out, color="#1f77b4", linewidth=0.7, alpha=0.35, zorder=2)
            if gp_inner is not None:
                lo_in = np.clip(gp_inner.lower, 0.0, 4.0)
                hi_in = np.clip(gp_inner.upper, 0.0, 4.0)
                ax.fill_between(
                    grid_plot,
                    lo_in,
                    hi_in,
                    color="#1f77b4",
                    alpha=0.26,
                    label=f"{round(INNER_CONFIDENCE * 100)}% GP CI",
                    zorder=3,
                )

            y_gp = np.clip(gp_outer.mean, 0.0, 4.0)
            ax.plot(
                grid_plot[obs_mask],
                y_gp[obs_mask],
                color="#d62728",
                linewidth=2.0,
                label="GP smooth trend",
                zorder=4,
            )
            if forecast_days > 0.0 and np.any(fcast_mask):
                ax.plot(
                    grid_plot[fcast_mask],
                    y_gp[fcast_mask],
                    color="#d62728",
                    linewidth=2.0,
                    linestyle="--",
                    zorder=4,
                )

            if analysis.recovery is not None:
                rec = analysis.recovery
                if rec.asymptote >= 0.05:
                    ax.axhline(
                        rec.asymptote,
                        color="#ef6c00",
                        linestyle=":",
                        linewidth=1.1,
                        alpha=0.65,
                        label=f"Fitted floor (~{rec.asymptote:.1f})",
                        zorder=1,
                    )
                if analysis.clearance_threshold > 1e-9:
                    ax.axhline(
                        analysis.clearance_threshold,
                        color="#00897b",
                        linestyle=":",
                        linewidth=1.0,
                        alpha=0.55,
                        label=f"Target <={analysis.clearance_threshold:g}",
                        zorder=1,
                    )
                tp_plot = trend_offset_days + rec.turnaround_day
                if rec.variant != "monotonic":
                    ax.axvline(
                        tp_plot,
                        color="#00897b",
                        linestyle=":",
                        linewidth=1.1,
                        alpha=0.7,
                        label=f"Turnaround (~{_fmt_date(rec.turnaround_date, include_year=False)})",
                        zorder=2,
                    )
                tail_mask = grid_plot >= tp_plot - 1e-9
                if np.any(tail_mask):
                    tail_plot = grid_plot[tail_mask]
                    tail_model = tail_plot - trend_offset_days
                    y_rec = np.clip([rec.predict(float(d)) for d in tail_model], 0.0, 4.0)
                    rec_obs = tail_plot <= fit_end_plot + 1e-9
                    rec_fcast = tail_plot >= fit_end_plot - 1e-9
                    rec_label = (
                        "Exp. recovery fit" if rec.family == "exp-decay" else "Hinge-linear fit"
                    )
                    if np.any(rec_obs):
                        ax.plot(
                            tail_plot[rec_obs],
                            y_rec[rec_obs],
                            color="#00897b",
                            linewidth=2.0,
                            label=rec_label,
                            zorder=4,
                        )
                    if forecast_days > 0.0 and np.any(rec_fcast):
                        ax.plot(
                            tail_plot[rec_fcast],
                            y_rec[rec_fcast],
                            color="#00897b",
                            linewidth=2.0,
                            linestyle="--",
                            label=rec_label if not np.any(rec_obs) else None,
                            zorder=4,
                        )
        elif analysis.recovery is not None:
            has_plotted_curve = True
            rec = analysis.recovery
            if analysis.clearance_threshold > 1e-9:
                ax.axhline(
                    analysis.clearance_threshold,
                    color="#00897b",
                    linestyle=":",
                    linewidth=1.0,
                    alpha=0.55,
                    label=f"Target <={analysis.clearance_threshold:g}",
                    zorder=1,
                )
            rec_outer = rec.evaluate_band(grid_model.tolist(), confidence=confidence)
            rec_inner = (
                rec.evaluate_band(grid_model.tolist(), confidence=INNER_CONFIDENCE)
                if confidence > INNER_CONFIDENCE
                else None
            )
            if rec_outer is not None:
                lo_out = np.clip(rec_outer.lower, 0.0, 4.0)
                hi_out = np.clip(rec_outer.upper, 0.0, 4.0)
                ax.fill_between(
                    grid_plot,
                    lo_out,
                    hi_out,
                    color="#1f77b4",
                    alpha=0.14,
                    label=f"{round(confidence * 100)}% bootstrap CI",
                    zorder=2,
                )
                ax.plot(grid_plot, lo_out, color="#1f77b4", linewidth=0.7, alpha=0.35, zorder=2)
                ax.plot(grid_plot, hi_out, color="#1f77b4", linewidth=0.7, alpha=0.35, zorder=2)
            if rec_inner is not None:
                lo_in = np.clip(rec_inner.lower, 0.0, 4.0)
                hi_in = np.clip(rec_inner.upper, 0.0, 4.0)
                ax.fill_between(
                    grid_plot,
                    lo_in,
                    hi_in,
                    color="#1f77b4",
                    alpha=0.26,
                    label=f"{round(INNER_CONFIDENCE * 100)}% bootstrap CI",
                    zorder=3,
                )
            tp_plot = trend_offset_days + rec.turnaround_day
            if rec.variant != "monotonic":
                ax.axvline(
                    tp_plot,
                    color="#00897b",
                    linestyle=":",
                    linewidth=1.1,
                    alpha=0.7,
                    label=f"Turnaround (~{_fmt_date(rec.turnaround_date, include_year=False)})",
                    zorder=2,
                )
            y_rec = np.clip([rec.predict(float(d)) for d in grid_model], 0.0, 4.0)
            rec_label = "Exp. recovery fit" if rec.family == "exp-decay" else "Hinge-linear fit"
            ax.plot(
                grid_plot[obs_mask],
                y_rec[obs_mask],
                color="#d62728",
                linewidth=2.0,
                label=rec_label,
                zorder=4,
            )
            if forecast_days > 0.0 and np.any(fcast_mask):
                ax.plot(
                    grid_plot[fcast_mask],
                    y_rec[fcast_mask],
                    color="#d62728",
                    linewidth=2.0,
                    linestyle="--",
                    zorder=4,
                )
        else:
            # exp-decay / hinge-linear before recovery gate is met: show null baseline
            has_plotted_curve = True
            if analysis.phase == "worsening" and analysis.linear is not None:
                y_null = np.clip([analysis.linear.predict(float(d)) for d in grid_model], 0.0, 4.0)
                null_label = "Linear null (no recovery yet)"
            else:
                mean_val = (
                    analysis.linear.mean_y
                    if analysis.linear is not None
                    else float(np.mean(ordered_scores))
                )
                y_null = np.full_like(grid_plot, np.clip(mean_val, 0.0, 4.0))
                null_label = "Plateau null (no recovery yet)"
            ax.plot(
                grid_plot[obs_mask],
                y_null[obs_mask],
                color="#d62728",
                linewidth=1.8,
                linestyle="-.",
                label=null_label,
                zorder=4,
            )
            if forecast_days > 0.0 and np.any(fcast_mask):
                ax.plot(
                    grid_plot[fcast_mask],
                    y_null[fcast_mask],
                    color="#d62728",
                    linewidth=1.8,
                    linestyle=":",
                    zorder=4,
                )

        if forecast_days > 0.0 and np.any(fcast_mask):
            ax.axvline(
                max_obs_day,
                color="#666666",
                linestyle="--",
                linewidth=0.9,
                alpha=0.55,
                zorder=1,
            )
    elif trend is not None:
        has_plotted_curve = True
        # Offset between trend.origin (window start) and plot_origin (first observation)
        trend_offset_days = (trend.origin.timestamp() - origin_sec) / _SECONDS_PER_DAY
        fit_start_plot = trend_offset_days
        fit_end_plot = max_obs_day
        forecast_end_plot = max_obs_day + forecast_days

        grid_plot = np.linspace(fit_start_plot, forecast_end_plot, 200)
        grid_trend = grid_plot - trend_offset_days

        if trend.has_uncertainty:
            outer_band = trend.evaluate_band(grid_trend.tolist(), confidence=confidence)
            inner_band = (
                trend.evaluate_band(grid_trend.tolist(), confidence=INNER_CONFIDENCE)
                if confidence > INNER_CONFIDENCE
                else None
            )

            if outer_band is not None:
                lo_out = np.clip(outer_band.lower, 0.0, 4.0)
                hi_out = np.clip(outer_band.upper, 0.0, 4.0)
                ax.fill_between(
                    grid_plot,
                    lo_out,
                    hi_out,
                    color="#1f77b4",
                    alpha=0.14,
                    label=f"{round(confidence * 100)}% CI of trend line",
                    zorder=2,
                )
                ax.plot(
                    grid_plot,
                    lo_out,
                    color="#1f77b4",
                    linewidth=0.7,
                    alpha=0.35,
                    zorder=2,
                )
                ax.plot(
                    grid_plot,
                    hi_out,
                    color="#1f77b4",
                    linewidth=0.7,
                    alpha=0.35,
                    zorder=2,
                )

            if inner_band is not None:
                lo_in = np.clip(inner_band.lower, 0.0, 4.0)
                hi_in = np.clip(inner_band.upper, 0.0, 4.0)
                ax.fill_between(
                    grid_plot,
                    lo_in,
                    hi_in,
                    color="#1f77b4",
                    alpha=0.26,
                    label=f"{round(INNER_CONFIDENCE * 100)}% CI of trend line",
                    zorder=3,
                )

        # Split best-fit line into solid (observed fit span) and dashed (forecast margin)
        obs_mask = grid_plot <= fit_end_plot + 1e-9
        fcast_mask = grid_plot >= fit_end_plot - 1e-9
        y_line = np.clip([trend.predict(float(d)) for d in grid_trend], 0.0, 4.0)

        ax.plot(
            grid_plot[obs_mask],
            y_line[obs_mask],
            color="#d62728",
            linewidth=2.0,
            label="Linear trend",
            zorder=4,
        )
        if forecast_days > 0.0 and np.any(fcast_mask):
            ax.plot(
                grid_plot[fcast_mask],
                y_line[fcast_mask],
                color="#d62728",
                linewidth=2.0,
                linestyle="--",
                zorder=4,
            )
            ax.axvline(
                max_obs_day,
                color="#666666",
                linestyle="--",
                linewidth=0.9,
                alpha=0.55,
                zorder=1,
            )

    # Build per-shot yaw lookup (preserving duplicates) so top-panel points match raw_points
    # or primary measurements without duplicating or dropping unposed ok shots.
    pose_yaws_by_key: dict[tuple[float, float], list[float]] = {}
    for p in accepted_pose:
        if p.score is not None:
            key = (round(p.timestamp.timestamp(), 6), round(float(p.score), 6))
            pose_yaws_by_key.setdefault(key, []).append(p.yaw_deg)

    def _pop_yaw(ts: datetime, score_val: float) -> float | None:
        key = (round(ts.timestamp(), 6), round(float(score_val), 6))
        bucket = pose_yaws_by_key.get(key)
        if bucket:
            return bucket.pop(0)
        return None

    # Optional individual shots (multi-shot days only; never duplicate single-shot day markers)
    min_raw_day = 0.0
    max_raw_day = max_obs_day
    if raw_points:
        single_shot_keys: set[tuple[float, float]] = set()
        for idx, (ts_d, sc_d) in enumerate(zip(ordered_ts, ordered_scores, strict=True)):
            is_single = False
            if ordered_counts is not None:
                is_single = ordered_counts[idx] <= 1
            elif ordered_spreads is not None:
                lo_s, hi_s = ordered_spreads[idx]
                is_single = (hi_s - lo_s) <= 1e-9
            if is_single:
                single_shot_keys.add((round(ts_d.timestamp(), 6), round(sc_d, 6)))

        multi_raw = [
            (t, float(s))
            for t, s in raw_points
            if (round(t.timestamp(), 6), round(float(s), 6)) not in single_shot_keys
        ]
        all_raw_days = [(t.timestamp() - origin_sec) / _SECONDS_PER_DAY for t, _ in raw_points]
        min_raw_day = min(0.0, min(all_raw_days))
        max_raw_day = max(max_obs_day, max(all_raw_days))

        if multi_raw:
            if use_yaw_colorbar and yaw_norm is not None:
                posed_days: list[float] = []
                posed_ys: list[float] = []
                posed_yaws: list[float] = []
                unposed_days: list[float] = []
                unposed_ys: list[float] = []
                for t_r, s_r in multi_raw:
                    d_r = (t_r.timestamp() - origin_sec) / _SECONDS_PER_DAY
                    yaw_val = _pop_yaw(t_r, s_r)
                    if yaw_val is not None:
                        posed_days.append(d_r)
                        posed_ys.append(s_r)
                        posed_yaws.append(yaw_val)
                    else:
                        unposed_days.append(d_r)
                        unposed_ys.append(s_r)
                if posed_days:
                    ax.scatter(
                        posed_days,
                        posed_ys,
                        c=posed_yaws,
                        cmap="viridis",
                        norm=yaw_norm,
                        alpha=0.88,
                        edgecolors="#222222",
                        linewidths=0.45,
                        s=36,
                        label="Individual shots (yaw)",
                        zorder=5,
                    )
                if unposed_days:
                    ax.scatter(
                        unposed_days,
                        unposed_ys,
                        color="#78909c",
                        alpha=0.65,
                        edgecolors="#37474f",
                        linewidths=0.4,
                        s=30,
                        label="Individual shots (no pose)" if posed_days else "Individual shots",
                        zorder=4,
                    )
            else:
                ax.scatter(
                    [(t.timestamp() - origin_sec) / _SECONDS_PER_DAY for t, _ in multi_raw],
                    [s for _, s in multi_raw],
                    color="#42a5f5",
                    alpha=0.45,
                    edgecolors="none",
                    s=26,
                    label="Individual shots",
                    zorder=4,
                )

    if ordered_spreads is not None:
        bar_xs: list[float] = []
        bar_ys: list[float] = []
        err_lo: list[float] = []
        err_hi: list[float] = []
        for x_d, y_c, (lo_v, hi_v) in zip(obs_days, ordered_scores, ordered_spreads, strict=True):
            if hi_v - lo_v > 1e-9:
                bar_xs.append(x_d)
                bar_ys.append(y_c)
                err_lo.append(max(0.0, y_c - lo_v))
                err_hi.append(max(0.0, hi_v - y_c))
        if bar_xs:
            ax.errorbar(
                bar_xs,
                bar_ys,
                yerr=[err_lo, err_hi],
                fmt="none",
                ecolor="#0d47a1",
                elinewidth=1.4,
                capsize=3.5,
                alpha=0.65,
                zorder=5,
            )

    # Observed data points (with light connecting line)
    if len(obs_days) > 1:
        ax.plot(
            obs_days,
            ordered_scores,
            color="#0d47a1",
            linewidth=1.1,
            alpha=0.45,
            zorder=5,
        )
    if not raw_points and use_yaw_colorbar and yaw_norm is not None:
        # Individual-photo series (--no-daily or all single-shot days): color primary markers by yaw
        prim_posed_x: list[float] = []
        prim_posed_y: list[float] = []
        prim_posed_yaw: list[float] = []
        prim_unposed_x: list[float] = []
        prim_unposed_y: list[float] = []
        for x_d, ts_d, sc_d in zip(obs_days, ordered_ts, ordered_scores, strict=True):
            yaw_val = _pop_yaw(ts_d, sc_d)
            if yaw_val is not None:
                prim_posed_x.append(x_d)
                prim_posed_y.append(sc_d)
                prim_posed_yaw.append(yaw_val)
            else:
                prim_unposed_x.append(x_d)
                prim_unposed_y.append(sc_d)
        if prim_posed_x:
            ax.scatter(
                prim_posed_x,
                prim_posed_y,
                c=prim_posed_yaw,
                cmap="viridis",
                norm=yaw_norm,
                edgecolors="#222222",
                linewidths=0.6,
                s=46,
                label=f"{point_label} (yaw)",
                zorder=6,
            )
        if prim_unposed_x:
            ax.scatter(
                prim_unposed_x,
                prim_unposed_y,
                color="#78909c",
                edgecolors="white",
                linewidths=0.8,
                s=46,
                label=f"{point_label} (no pose)" if prim_posed_x else point_label,
                zorder=6,
            )
    elif has_unconfirmed and ordered_confirmed is not None:
        conf_x = [x for x, ok in zip(obs_days, ordered_confirmed, strict=True) if ok]
        conf_y = [y for y, ok in zip(ordered_scores, ordered_confirmed, strict=True) if ok]
        unconf_x = [x for x, ok in zip(obs_days, ordered_confirmed, strict=True) if not ok]
        unconf_y = [y for y, ok in zip(ordered_scores, ordered_confirmed, strict=True) if not ok]
        if conf_x:
            ax.scatter(
                conf_x,
                conf_y,
                color="#0d47a1",
                edgecolors="white",
                linewidths=0.8,
                s=46,
                label=point_label,
                zorder=6,
            )
        if unconf_x:
            ax.scatter(
                unconf_x,
                unconf_y,
                facecolors="white",
                edgecolors="#0d47a1",
                linewidths=1.6,
                s=46,
                label=f"{point_label} (unconfirmed)",
                zorder=6,
            )
    else:
        ax.scatter(
            obs_days,
            ordered_scores,
            color="#0d47a1",
            edgecolors="white",
            linewidths=0.8,
            s=46,
            label=point_label,
            zorder=6,
        )

    unproven = [
        ((p.timestamp.timestamp() - origin_sec) / _SECONDS_PER_DAY, p.score)
        for p in pose_points or ()
        if p.check_by_eye and not p.skipped and p.score is not None
    ]
    if unproven:
        ax.scatter(
            [day for day, _ in unproven],
            [score for _, score in unproven],
            facecolors="white",
            edgecolors="#222222",
            linewidths=1.3,
            s=46,
            label="No white found (check by eye)",
            zorder=6.5,
        )

    if steep_yaw_deg is not None:
        steep = [
            ((p.timestamp.timestamp() - origin_sec) / _SECONDS_PER_DAY, p.score)
            for p in pose_points or ()
            if not p.skipped and p.score is not None and abs(p.yaw_deg) > steep_yaw_deg
        ]
        if steep:
            ax.scatter(
                [day for day, _ in steep],
                [score for _, score in steep],
                facecolors="none",
                edgecolors="#c62828",
                linewidths=1.4,
                s=105,
                label=f"Steep head turn (>{steep_yaw_deg:g} deg)",
                zorder=7,
            )

    if cax is not None and yaw_norm is not None:
        sm = ScalarMappable(norm=yaw_norm, cmap="viridis")
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label("Head yaw (deg)", fontsize=8.5)
        cbar.ax.tick_params(labelsize=8.0)

    # Tightly cropped x-axis around observed span + short forecast window
    if max_obs_day <= 1e-6:
        x_left = min(-1.0, min_raw_day - 0.35)
        x_right = max(1.0, forecast_days, max_raw_day + 0.35)
    else:
        left_pad = max(0.35, max_obs_day * 0.05)
        x_left = min(0.0, min_raw_day) - left_pad
        x_right = max(
            max_raw_day + 0.25,
            max_obs_day + (forecast_days if has_plotted_curve else max(0.35, max_obs_day * 0.05)),
        )
    ax.set_xlim(x_left, x_right)

    ax.set_ylim(-0.2, 4.2)
    ax.set_yticks([0, 1, 2, 3, 4])

    span_days = max_obs_day + (forecast_days if has_plotted_curve else 0.0)
    date_fmt = "%b %d\n%Y" if span_days > 120.0 else "%b %d"

    def _tick_label(val: float, _pos: int) -> str:
        # Nudge past float error, which could put a midnight tick on the previous day.
        dt = plot_origin + timedelta(days=val, minutes=1)
        return dt.strftime(date_fmt)

    date_ticks = _midnight_ticks(plot_origin, x_left, x_right)

    eye_label = "Left Eye" if eye == "left" else "Right Eye"
    ax.set_ylabel(f"{eye_label} Duction Score (0 = buried, 4 = straight)")
    ax.set_title(title, pad=22, fontweight="bold")

    if not include_trend:
        subtitle = f"{len(ordered_scores)} measurement(s)"
    elif not has_plotted_curve and no_trend_subtitle is not None:
        subtitle = no_trend_subtitle
    elif (
        not has_plotted_curve
        and raw_points is not None
        and len(raw_points) >= 2
        and len(ordered_scores) < 2
    ):
        subtitle = "Need >=2 distinct days for daily trend (use --no-daily)"
    elif use_recovery:
        subtitle = format_recovery_summary(analysis, confidence=confidence)
    else:
        subtitle = format_trend_summary(trend, confidence=confidence)
    ax.text(
        0.5,
        1.02,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#333333",
    )

    ax.grid(True, linestyle="--", alpha=0.35)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.9,
        fontsize=7.6 if len(handles) >= 6 else 8.5,
        ncol=2 if len(handles) >= 7 else 1,
    )

    if ax_pose is not None and pose_points is not None:
        ax.tick_params(labelbottom=False)
        ax_pose.set_xticks(date_ticks)
        ax_pose.xaxis.set_major_formatter(FuncFormatter(_tick_label))
        ax_pose.set_xlabel("Date")
        ax_pose.set_ylabel("Pose (deg)")

        # Only include pose points inside the active timeline window so old skipped photos
        # do not distort the shared calendar axis or y-limits.
        in_window = [
            (
                (p.timestamp.timestamp() - origin_sec) / _SECONDS_PER_DAY,
                p,
            )
            for p in pose_points
        ]
        visible = [(d, p) for d, p in in_window if x_left <= d <= x_right]

        acc_vis = [(d, p) for d, p in visible if not p.skipped]
        skip_vis = [(d, p) for d, p in visible if p.skipped]

        # Signed edges of the target band; the far edge is open when there is no steep limit.
        sign = -1.0 if eye == "left" else 1.0
        near = min_yaw_deg if min_yaw_deg is not None and min_yaw_deg > 0.0 else None
        far = steep_yaw_deg

        pose_vals: list[float] = [0.0]
        pose_vals += [sign * edge for edge in (near, far) if edge is not None]
        for _, p in visible:
            pose_vals.append(p.yaw_deg)
            if p.pitch_deg is not None:
                pose_vals.append(p.pitch_deg)
        p_lo = min(pose_vals) - 6.0
        p_hi = max(pose_vals) + 6.0
        if near is not None:
            if eye == "left":
                p_lo = min(p_lo, -near - 15.0)
            else:
                p_hi = max(p_hi, near + 15.0)
        ax_pose.set_ylim(p_lo, p_hi)

        ax_pose.axhline(0.0, color="#888888", linestyle=":", linewidth=0.8, alpha=0.6, zorder=1)
        if near is not None or far is not None:
            if far is None:
                outer = p_lo if eye == "left" else p_hi
                op = "<=-" if eye == "left" else ">="
                band_lbl = f"Accepted yaw ({op}{near:g} deg)"
            else:
                outer = sign * far
                band_lbl = f"Target yaw ({sign * (near or 0.0) + 0.0:g} to {outer:g} deg)"
            ax_pose.axhspan(
                *sorted((sign * (near or 0.0), outer)),
                color="#2e7d32",
                alpha=0.10,
                label=band_lbl,
                zorder=1,
            )
            for edge in (near, far):
                if edge is not None:
                    ax_pose.axhline(
                        sign * edge,
                        color="#2e7d32",
                        linestyle="--",
                        linewidth=0.9,
                        alpha=0.55,
                        zorder=2,
                    )
        if max_pitch_deg is not None and max_pitch_deg > 0.0:
            ax_pose.axhline(
                max_pitch_deg,
                color="#ef6c00",
                linestyle=":",
                linewidth=0.75,
                alpha=0.35,
                zorder=1,
            )
            ax_pose.axhline(
                -max_pitch_deg,
                color="#ef6c00",
                linestyle=":",
                linewidth=0.75,
                alpha=0.35,
                zorder=1,
            )
        if has_plotted_curve and forecast_days > 0.0:
            ax_pose.axvline(
                max_obs_day,
                color="#666666",
                linestyle="--",
                linewidth=0.9,
                alpha=0.55,
                zorder=1,
            )

        if acc_vis:
            acc_d = [d for d, _ in acc_vis]
            acc_y = [p.yaw_deg for _, p in acc_vis]
            if yaw_norm is not None:
                ax_pose.scatter(
                    acc_d,
                    acc_y,
                    c=acc_y,
                    cmap="viridis",
                    norm=yaw_norm,
                    edgecolors="#222222",
                    linewidths=0.45,
                    s=34,
                    label="Yaw (accepted)",
                    zorder=4,
                )
            else:
                ax_pose.scatter(
                    acc_d,
                    acc_y,
                    color="#1565c0",
                    s=32,
                    label="Yaw (accepted)",
                    zorder=4,
                )
            acc_p_pairs = [(d, p.pitch_deg) for d, p in acc_vis if p.pitch_deg is not None]
            if acc_p_pairs:
                ax_pose.scatter(
                    [d for d, _ in acc_p_pairs],
                    [pv for _, pv in acc_p_pairs],
                    color="#ef6c00",
                    marker="^",
                    s=20,
                    alpha=0.82,
                    label="Pitch (accepted)",
                    zorder=3,
                )

        if skip_vis:
            ax_pose.scatter(
                [d for d, _ in skip_vis],
                [p.yaw_deg for _, p in skip_vis],
                facecolors="none",
                edgecolors="#616161",
                linewidths=1.2,
                s=34,
                label="Yaw (skipped)",
                zorder=4,
            )
            skip_p_pairs = [(d, p.pitch_deg) for d, p in skip_vis if p.pitch_deg is not None]
            if skip_p_pairs:
                ax_pose.scatter(
                    [d for d, _ in skip_p_pairs],
                    [pv for _, pv in skip_p_pairs],
                    facecolors="none",
                    edgecolors="#ef6c00",
                    marker="^",
                    linewidths=0.9,
                    s=18,
                    alpha=0.65,
                    label="Pitch (skipped)",
                    zorder=3,
                )

        ax_pose.grid(True, linestyle="--", alpha=0.35)
        ax_pose.legend(
            # Opposite side from the target band, so it covers skipped shots, not accepted ones.
            loc="upper right" if eye == "left" else "lower right",
            frameon=True,
            framealpha=0.9,
            fontsize=7.2,
            ncol=3,
        )
        fig.subplots_adjust(
            left=0.08, right=0.90 if cax is not None else 0.97, top=0.90, bottom=0.09
        )
    else:
        ax.set_xticks(date_ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(_tick_label))
        ax.set_xlabel("Date")
        fig.tight_layout(rect=(0.0, 0.025, 1.0, 1.0))

    if has_plotted_curve:
        fig.text(
            0.01,
            0.008,
            TREND_INTERVAL_NOTE,
            ha="left",
            va="bottom",
            fontsize=6.5,
            color="#555555",
        )
    fig.text(0.99, 0.008, NOT_MEDICAL_NOTE, ha="right", va="bottom", fontsize=6.5, color="#555555")

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path)
    plt.close(fig)
    return trend

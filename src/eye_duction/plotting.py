"""Timeline plotting with linear or hybrid GP/recovery trend curves and uncertainty cones."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eye-duction-mpl")

from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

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


def _fmt_date(dt: datetime, *, include_year: bool = True) -> str:
    return dt.strftime("%b %d, %Y") if include_year else dt.strftime("%b %d")


def _fmt_slope(slope: float) -> str:
    clean = 0.0 if slope == 0.0 else slope
    return f"{clean:+.3g}/day"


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
            floor_s = f" ->~{fit.asymptote:.2f}" if fit.asymptote >= 0.05 else ""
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
    title: str = "Right Eye Duction Score Time Series",
    raw_points: Sequence[tuple[datetime, float]] | None = None,
    spread_bars: Sequence[tuple[float, float]] | None = None,
    point_label: str = "Measurements",
) -> LinearTrend | None:
    """Render the time-series plot with linear or recovery trend curve and uncertainty bands.

    The x-axis uses true elapsed calendar days tightly cropped to the observed data plus
    `forecast_days` to the right. Projected crossing / clearance dates and confidence
    intervals are shown as a subtitle label rather than stretching the plot.
    When daily aggregation is active, `raw_points` draws individual photos as translucent
    dots and `spread_bars` draws per-day `(min, max)` whiskers around the daily markers.
    """
    if len(timestamps) != len(scores):
        raise ValueError("timestamps and scores must have equal length")
    if spread_bars is not None and len(spread_bars) != len(timestamps):
        raise ValueError("spread_bars must have the same length as timestamps")
    if obs_counts is not None and len(obs_counts) != len(timestamps):
        raise ValueError("obs_counts must have the same length as timestamps")
    if obs_std_devs is not None and len(obs_std_devs) != len(timestamps):
        raise ValueError("obs_std_devs must have the same length as timestamps")
    if forecast_days < 0.0:
        raise ValueError("forecast_days must be non-negative")
    if not timestamps:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator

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

    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=150)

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
                        label=f"Fitted floor (~{rec.asymptote:.2f})",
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

    # Optional individual shots (translucent) and per-day min-max whiskers
    min_raw_day = 0.0
    max_raw_day = max_obs_day
    if raw_points:
        raw_days = [(t.timestamp() - origin_sec) / _SECONDS_PER_DAY for t, _ in raw_points]
        raw_ys = [float(s) for _, s in raw_points]
        min_raw_day = min(0.0, min(raw_days))
        max_raw_day = max(max_obs_day, max(raw_days))
        ax.scatter(
            raw_days,
            raw_ys,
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

    # Tightly cropped x-axis around observed span + short forecast window
    if max_obs_day <= 1e-6:
        ax.set_xlim(min(-1.0, min_raw_day - 0.35), max(1.0, forecast_days, max_raw_day + 0.35))
    else:
        left_pad = max(0.35, max_obs_day * 0.05)
        right_end = max(
            max_raw_day + 0.25,
            max_obs_day + (forecast_days if has_plotted_curve else max(0.35, max_obs_day * 0.05)),
        )
        ax.set_xlim(min(0.0, min_raw_day) - left_pad, right_end)

    ax.set_ylim(-0.2, 4.2)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=False))

    span_days = max_obs_day + (forecast_days if has_plotted_curve else 0.0)
    date_fmt = "%b %d\n%Y" if span_days > 120.0 else "%b %d"

    def _tick_label(val: float, _pos: int) -> str:
        dt = plot_origin + timedelta(days=val)
        return dt.strftime(date_fmt)

    ax.xaxis.set_major_formatter(FuncFormatter(_tick_label))

    ax.set_ylabel("Right Eye Duction Score (0 = buried, 4 = straight)")
    ax.set_xlabel("Date")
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
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=8.5)
    fig.tight_layout()

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path)
    plt.close(fig)
    return trend

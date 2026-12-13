"""Timeline plotting with linear trend line, hurricane uncertainty cone, and zero forecast."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eye-duction-mpl")

from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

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
    allow_refit: bool = True,
    no_trend_subtitle: str | None = None,
    title: str = "Right Eye Duction Score Time Series",
    raw_points: Sequence[tuple[datetime, float]] | None = None,
    spread_bars: Sequence[tuple[float, float]] | None = None,
    point_label: str = "Measurements",
) -> LinearTrend | None:
    """Render the time-series plot with linear trend line and hurricane uncertainty cone.

    The x-axis uses true elapsed calendar days tightly cropped to the observed data plus
    `forecast_days` to the right. The projected 0.0 crossing date and confidence interval
    (however far out) are shown as a subtitle label rather than stretching the plot.
    When daily aggregation is active, `raw_points` draws individual photos as translucent
    dots and `spread_bars` draws per-day `(min, max)` whiskers around the daily markers.
    """
    if len(timestamps) != len(scores):
        raise ValueError("timestamps and scores must have equal length")
    if spread_bars is not None and len(spread_bars) != len(timestamps):
        raise ValueError("spread_bars must have the same length as timestamps")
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

    plot_origin = ordered_ts[0]
    origin_sec = plot_origin.timestamp()
    obs_days = [(t.timestamp() - origin_sec) / _SECONDS_PER_DAY for t in ordered_ts]
    max_obs_day = obs_days[-1]

    trend: LinearTrend | None = None
    if include_trend:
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

    if trend is not None:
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
            max_obs_day + (forecast_days if trend is not None else max(0.35, max_obs_day * 0.05)),
        )
        ax.set_xlim(min(0.0, min_raw_day) - left_pad, right_end)

    ax.set_ylim(-0.2, 4.2)
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=False))

    span_days = max_obs_day + (forecast_days if trend is not None else 0.0)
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
    elif trend is None and no_trend_subtitle is not None:
        subtitle = no_trend_subtitle
    elif (
        trend is None
        and raw_points is not None
        and len(raw_points) >= 2
        and len(ordered_scores) < 2
    ):
        subtitle = "Need >=2 distinct days for daily trend (use --no-daily)"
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

"""Timeline plotting with linear trend line, hurricane uncertainty cone, and zero forecast."""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/eye-duction-mpl")

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np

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
    pose_points: Sequence[PosePoint] | None = None,
    show_pose_panel: bool = False,
    min_yaw_deg: float | None = None,
    max_pitch_deg: float | None = None,
    eye: Literal["right", "left"] = "right",
) -> LinearTrend | None:
    """Render the time-series plot with linear trend, uncertainty cone, and optional pose panel.

    The x-axis uses true elapsed calendar days tightly cropped to the observed data plus
    `forecast_days` to the right. The projected 0.0 crossing date and confidence interval
    (however far out) are shown as a subtitle label rather than stretching the plot.
    When daily aggregation is active, `raw_points` draws individual photos as translucent
    dots and `spread_bars` draws per-day `(min, max)` whiskers around the daily markers.
    When `show_pose_panel` is True and `pose_points` is non-empty, individual accepted shots
    are colored by head yaw and a shared-x companion panel underneath displays yaw, pitch,
    the accepted yaw band, and skipped photos as hollow markers.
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
    from matplotlib.colors import Normalize
    from matplotlib.gridspec import GridSpec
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

    has_pose_panel = bool(show_pose_panel and pose_points)
    accepted_pose = (
        [p for p in pose_points if not p.skipped and p.score is not None]
        if (has_pose_panel and pose_points is not None)
        else []
    )
    use_yaw_colorbar = bool(accepted_pose)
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

    # Optional individual shots (colored by head yaw when pose panel is active)
    min_raw_day = 0.0
    max_raw_day = max_obs_day
    if use_yaw_colorbar and yaw_norm is not None:
        pose_raw_days = [
            (p.timestamp.timestamp() - origin_sec) / _SECONDS_PER_DAY for p in accepted_pose
        ]
        pose_raw_ys = [float(p.score) for p in accepted_pose if p.score is not None]
        pose_raw_yaws = [p.yaw_deg for p in accepted_pose]
        min_raw_day = min(0.0, min(pose_raw_days))
        max_raw_day = max(max_obs_day, max(pose_raw_days))
        sc_yaw = ax.scatter(
            pose_raw_days,
            pose_raw_ys,
            c=pose_raw_yaws,
            cmap="viridis",
            norm=yaw_norm,
            alpha=0.88,
            edgecolors="#222222",
            linewidths=0.45,
            s=36,
            label="Individual shots (yaw)",
            zorder=5,
        )
        if cax is not None:
            cbar = fig.colorbar(sc_yaw, cax=cax)
            cbar.set_label("Head yaw (deg)", fontsize=8.5)
            cbar.ax.tick_params(labelsize=8.0)
    elif raw_points:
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
        x_left = min(-1.0, min_raw_day - 0.35)
        x_right = max(1.0, forecast_days, max_raw_day + 0.35)
    else:
        left_pad = max(0.35, max_obs_day * 0.05)
        x_left = min(0.0, min_raw_day) - left_pad
        x_right = max(
            max_raw_day + 0.25,
            max_obs_day + (forecast_days if trend is not None else max(0.35, max_obs_day * 0.05)),
        )
    ax.set_xlim(x_left, x_right)

    ax.set_ylim(-0.2, 4.2)
    ax.set_yticks([0, 1, 2, 3, 4])

    span_days = max_obs_day + (forecast_days if trend is not None else 0.0)
    date_fmt = "%b %d\n%Y" if span_days > 120.0 else "%b %d"

    def _tick_label(val: float, _pos: int) -> str:
        dt = plot_origin + timedelta(days=val)
        return dt.strftime(date_fmt)

    eye_label = "Left Eye" if eye == "left" else "Right Eye"
    ax.set_ylabel(f"{eye_label} Duction Score (0 = buried, 4 = straight)")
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

    if ax_pose is not None and pose_points is not None:
        ax.tick_params(labelbottom=False)
        ax_pose.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=False))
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

        pose_vals: list[float] = [0.0]
        if min_yaw_deg is not None and min_yaw_deg > 0.0:
            pose_vals.append(-min_yaw_deg if eye == "left" else min_yaw_deg)
        for _, p in visible:
            pose_vals.append(p.yaw_deg)
            if p.pitch_deg is not None:
                pose_vals.append(p.pitch_deg)
        p_lo = min(pose_vals) - 6.0
        p_hi = max(pose_vals) + 6.0
        if min_yaw_deg is not None and min_yaw_deg > 0.0:
            if eye == "left":
                p_lo = min(p_lo, -min_yaw_deg - 15.0)
            else:
                p_hi = max(p_hi, min_yaw_deg + 15.0)
        ax_pose.set_ylim(p_lo, p_hi)

        ax_pose.axhline(0.0, color="#888888", linestyle=":", linewidth=0.8, alpha=0.6, zorder=1)
        if min_yaw_deg is not None and min_yaw_deg > 0.0:
            if eye == "left":
                band_lo, band_hi = p_lo, -min_yaw_deg
                thresh_line = -min_yaw_deg
                band_lbl = f"Accepted yaw (<=-{min_yaw_deg:g} deg)"
            else:
                band_lo, band_hi = min_yaw_deg, p_hi
                thresh_line = min_yaw_deg
                band_lbl = f"Accepted yaw (>={min_yaw_deg:g} deg)"
            ax_pose.axhspan(
                band_lo,
                band_hi,
                color="#2e7d32",
                alpha=0.10,
                label=band_lbl,
                zorder=1,
            )
            ax_pose.axhline(
                thresh_line,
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
        if trend is not None and forecast_days > 0.0:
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
            loc="lower right",
            frameon=True,
            framealpha=0.9,
            fontsize=7.2,
            ncol=3,
        )
        fig.subplots_adjust(
            left=0.08, right=0.90 if cax is not None else 0.97, top=0.90, bottom=0.09
        )
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=False))
        ax.xaxis.set_major_formatter(FuncFormatter(_tick_label))
        ax.set_xlabel("Date")
        fig.tight_layout()

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path)
    plt.close(fig)
    return trend

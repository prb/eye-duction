"""Unit and Hypothesis property-based tests for linear trend, hurricane cones, and plotting."""

from __future__ import annotations

import math
import statistics
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from eye_duction.cli import (
    TimeSeriesRecord,
    _compute_records_analysis,
    _compute_records_trend,
    _print_daily_summary,
    _steep_turn_comparison,
    build_parser,
    write_timeline_plot,
)
from eye_duction.plotting import (
    PosePoint,
    _midnight_ticks,
    format_trend_summary,
    plot_timeline,
)
from eye_duction.recovery import TrendModel
from eye_duction.trend import DailyStat, aggregate_by_day, fit_linear_trend, student_t_critical

_BASE_DT = datetime(2026, 12, 1, 7, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("df", "confidence", "expected"),
    [
        (1, 0.95, 12.7062047),
        (2, 0.95, 4.3026527),
        (5, 0.95, 2.5705818),
        (10, 0.95, 2.2281389),
        (30, 0.95, 2.0422725),
        (1000, 0.95, 1.9623391),
        (10, 0.68, 1.0464226),
        (10, 0.80, 1.3721836),
    ],
)
def test_student_t_critical_matches_standard_tables(
    df: int, confidence: float, expected: float
) -> None:
    """Pure-Python Student-t critical values match published two-sided t tables."""
    val = student_t_critical(confidence, df)
    assert math.isclose(val, expected, rel_tol=1e-4, abs_tol=1e-4)


@given(
    intercept=st.floats(min_value=0.5, max_value=4.0, allow_nan=False, allow_infinity=False),
    slope=st.floats(min_value=-0.5, max_value=-0.01, allow_nan=False, allow_infinity=False),
    spacings=st.lists(
        st.floats(min_value=0.25, max_value=5.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=15,
    ),
)
def test_noiseless_linear_data_exact_recovery(
    intercept: float,
    slope: float,
    spacings: list[float],
) -> None:
    """Noiseless linear points recover exact slope, intercept, R^2=1, and zero crossing."""
    days = [0.0]
    for step in spacings:
        days.append(days[-1] + step)
    timestamps = [_BASE_DT + timedelta(days=d) for d in days]
    scores = [intercept + slope * d for d in days]

    trend = fit_linear_trend(timestamps, scores)
    assert trend is not None
    assert math.isclose(trend.slope, slope, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(trend.intercept, intercept, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(trend.r_squared, 1.0, abs_tol=1e-9)
    assert trend.residual_std is not None
    assert trend.residual_std <= 1e-9

    forecast = trend.forecast_zero(confidence=0.95)
    assert forecast is not None
    expected_zero = -intercept / slope
    assert math.isclose(forecast.projected_days, expected_zero, rel_tol=1e-6, abs_tol=1e-6)
    assert forecast.earliest_days is not None
    assert forecast.latest_days is not None
    assert math.isclose(forecast.earliest_days, expected_zero, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(forecast.latest_days, expected_zero, rel_tol=1e-6, abs_tol=1e-6)


@given(
    shift_days=st.floats(min_value=-365.0, max_value=365.0, allow_nan=False, allow_infinity=False),
    noise=st.lists(
        st.floats(min_value=-0.3, max_value=0.3, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=12,
    ),
)
def test_time_shift_invariance(shift_days: float, noise: list[float]) -> None:
    """Shifting all timestamps by a constant offset preserves slope, R^2, and SE."""
    days = [float(i) for i in range(len(noise))]
    scores = [3.0 - 0.1 * d + e for d, e in zip(days, noise, strict=True)]
    ts1 = [_BASE_DT + timedelta(days=d) for d in days]
    ts2 = [_BASE_DT + timedelta(days=d + shift_days) for d in days]

    t1 = fit_linear_trend(ts1, scores)
    t2 = fit_linear_trend(ts2, scores)
    assert t1 is not None and t2 is not None
    assert math.isclose(t1.slope, t2.slope, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(t1.r_squared, t2.r_squared, rel_tol=1e-9, abs_tol=1e-9)
    assert t1.residual_std is not None and t2.residual_std is not None
    assert math.isclose(t1.residual_std, t2.residual_std, rel_tol=1e-9, abs_tol=1e-9)


@given(
    noise=st.lists(
        st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False),
        min_size=5,
        max_size=12,
    ),
    extra_days=st.floats(min_value=1.0, max_value=20.0, allow_nan=False, allow_infinity=False),
)
def test_hurricane_cone_widens_monotonically_and_nests(
    noise: list[float], extra_days: float
) -> None:
    """Uncertainty cone widens strictly away from mean_x and 95% encloses 68%."""
    days = [float(i) for i in range(len(noise))]
    scores = [3.2 - 0.08 * d + e for d, e in zip(days, noise, strict=True)]
    timestamps = [_BASE_DT + timedelta(days=d) for d in days]

    trend = fit_linear_trend(timestamps, scores)
    assert trend is not None and trend.has_uncertainty
    assert trend.residual_std is not None

    eval_days = [trend.mean_x, trend.mean_x + extra_days * 0.5, trend.mean_x + extra_days]
    band68 = trend.evaluate_band(eval_days, confidence=0.68)
    band95 = trend.evaluate_band(eval_days, confidence=0.95)
    assert band68 is not None and band95 is not None

    w68 = [hi - lo for lo, hi in zip(band68.lower, band68.upper, strict=True)]
    w95 = [hi - lo for lo, hi in zip(band95.lower, band95.upper, strict=True)]

    if trend.residual_std > 1e-9:
        assert w95[0] < w95[1] < w95[2]
        assert w68[0] < w68[1] < w68[2]
        for lo95, lo68, hi68, hi95 in zip(
            band95.lower, band68.lower, band68.upper, band95.upper, strict=True
        ):
            assert lo95 < lo68 <= hi68 < hi95


@given(
    noise=st.lists(
        st.floats(min_value=-0.12, max_value=0.12, allow_nan=False, allow_infinity=False),
        min_size=6,
        max_size=14,
    ),
)
def test_zero_crossing_ci_matches_confidence_band_roots(noise: list[float]) -> None:
    """Bounded Fieller CI endpoints sit exactly where lower/upper confidence curves hit 0.0."""
    days = [float(i) for i in range(len(noise))]
    scores = [3.0 - 0.12 * d + e for d, e in zip(days, noise, strict=True)]
    timestamps = [_BASE_DT + timedelta(days=d) for d in days]

    trend = fit_linear_trend(timestamps, scores)
    assert trend is not None
    forecast = trend.forecast_zero(confidence=0.95)
    assert forecast is not None
    assert forecast.earliest_days is not None
    assert forecast.latest_days is not None
    assert forecast.earliest_days <= forecast.projected_days + 1e-9
    assert forecast.projected_days <= forecast.latest_days + 1e-9

    band = trend.evaluate_band(
        [forecast.earliest_days, forecast.projected_days, forecast.latest_days],
        confidence=0.95,
    )
    assert band is not None
    assert abs(band.lower[0]) <= 1e-4
    assert abs(band.mean[1]) <= 1e-6
    assert abs(band.upper[2]) <= 1e-4


def test_low_data_and_non_decreasing_edge_cases() -> None:
    """Gracefully handle n < 2, n == 2, flat/rising slopes, and weakly significant negative fits."""
    assert fit_linear_trend([], []) is None
    assert fit_linear_trend([_BASE_DT], [2.5]) is None
    assert fit_linear_trend([_BASE_DT, _BASE_DT], [2.5, 2.3]) is None

    # n == 2: trend line exists, no uncertainty cone
    t2 = fit_linear_trend([_BASE_DT, _BASE_DT + timedelta(days=2)], [3.0, 2.6])
    assert t2 is not None
    assert t2.has_uncertainty is False
    assert t2.evaluate_band([0.0, 2.0]) is None
    f2 = t2.forecast_zero()
    assert f2 is not None
    assert math.isclose(f2.projected_days, 15.0, abs_tol=1e-6)
    assert f2.earliest_date is None and f2.latest_date is None

    # Non-decreasing trend: no zero forecast
    t_flat = fit_linear_trend(
        [_BASE_DT + timedelta(days=i) for i in range(4)],
        [2.0, 2.1, 2.0, 2.2],
    )
    assert t_flat is not None
    assert t_flat.forecast_zero() is None
    assert "non-decreasing" in format_trend_summary(t_flat)

    # Weakly negative noisy trend: earliest bound exists, upper bound open at 95%
    t_noisy = fit_linear_trend(
        [_BASE_DT + timedelta(days=i) for i in range(4)],
        [2.5, 1.8, 2.6, 1.7],
    )
    assert t_noisy is not None and t_noisy.slope < 0.0
    f_noisy = t_noisy.forecast_zero(confidence=0.95)
    assert f_noisy is not None
    assert f_noisy.projected_date is not None
    assert f_noisy.latest_date is None


def test_trend_window_filters_trailing_days() -> None:
    """trend_window_days fits only observations within the trailing window."""
    # Early plateau (days 0..9 at 3.5), then steady improvement (days 10..15)
    days = list(range(16))
    scores = [3.5] * 10 + [3.5 - 0.2 * (d - 10) for d in range(10, 16)]
    timestamps = [_BASE_DT + timedelta(days=d) for d in days]

    full = fit_linear_trend(timestamps, scores)
    recent = fit_linear_trend(timestamps, scores, trend_window_days=5.0)
    assert full is not None and recent is not None
    assert recent.n == 6
    assert math.isclose(recent.slope, -0.2, abs_tol=1e-6)
    assert recent.slope < full.slope


def test_plot_timeline_renders_all_regimes(tmp_path: Path) -> None:
    """Timeline plot saves valid PNGs for n=1, n=2, multi-day cone, and --no-trend."""
    # Single point
    p1 = tmp_path / "one.png"
    assert plot_timeline([_BASE_DT], [2.34], p1) is None
    assert p1.is_file() and p1.stat().st_size > 1000

    # Two points
    p2 = tmp_path / "two.png"
    t2 = plot_timeline([_BASE_DT, _BASE_DT + timedelta(days=2)], [2.4, 2.2], p2)
    assert t2 is not None and not t2.has_uncertainty
    assert p2.is_file() and p2.stat().st_size > 1000

    # Multi-day improving series with realistic noise (hurricane cone + bounded CI)
    days = [0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 12, 14]
    scores = [2.85, 2.70, 2.78, 2.55, 2.48, 2.30, 2.38, 2.15, 2.18, 1.95, 2.02, 1.80]
    ts_multi = [_BASE_DT + timedelta(days=d) for d in days]
    p_cone = tmp_path / "cone.png"
    t_multi = plot_timeline(ts_multi, scores, p_cone, forecast_days=5.0)
    assert t_multi is not None and t_multi.has_uncertainty
    assert p_cone.is_file() and p_cone.stat().st_size > 5000

    # Disabled trend
    p_no_trend = tmp_path / "no_trend.png"
    assert plot_timeline(ts_multi, scores, p_no_trend, include_trend=False) is None
    assert p_no_trend.is_file() and p_no_trend.stat().st_size > 1000


def test_near_flat_negative_slope_formats_accurately() -> None:
    """Very small negative slopes show real sig-figs and >100 years rather than non-decreasing."""
    timestamps = [_BASE_DT + timedelta(days=i) for i in range(4)]
    trend = fit_linear_trend(timestamps, [2.0, 2.0, 2.0, 1.9999])
    assert trend is not None and trend.slope < 0.0
    assert trend.forecast_zero() is None

    summary = format_trend_summary(trend)
    assert "-0.000/day" not in summary
    assert "non-decreasing" not in summary
    assert ">100 years" in summary
    assert "-3e-05/day" in summary


@pytest.mark.parametrize(
    "bad_args",
    [
        ["--trend-window", "0"],
        ["--trend-window", "-5"],
        ["--trend-window", "nan"],
        ["--trend-window", "inf"],
        ["--forecast-days", "-1"],
        ["--forecast-days", "nan"],
        ["--forecast-days", "inf"],
    ],
)
def test_cli_rejects_invalid_trend_and_forecast_args(bad_args: list[str]) -> None:
    """Invalid --trend-window and --forecast-days fail fast in argparse with exit code 2."""
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(bad_args)
    assert exc_info.value.code == 2


@given(
    entries=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=6),  # day offset
            st.integers(min_value=0, max_value=1439),  # minute of day
            st.floats(min_value=0.0, max_value=4.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=25,
    ),
    stat=st.sampled_from(["mean", "median"]),
)
def test_aggregate_by_day_properties(
    entries: list[tuple[int, int, float]],
    stat: DailyStat,
) -> None:
    """Daily aggregation groups by local calendar date, is permutation-invariant, and exact."""
    timestamps = [
        _BASE_DT.replace(hour=0, minute=0) + timedelta(days=d, minutes=m) for d, m, _ in entries
    ]
    scores = [sc for _, _, sc in entries]

    aggs = aggregate_by_day(timestamps, scores, stat=stat, midnight_merge_hours=0.0)
    aggs_rev = aggregate_by_day(
        list(reversed(timestamps)), list(reversed(scores)), stat=stat, midnight_merge_hours=0.0
    )

    assert len(aggs) == len(aggs_rev)
    assert sum(a.count for a in aggs) == len(entries)
    assert [a.day for a in aggs] == sorted({t.date() for t in timestamps})

    for a, b in zip(aggs, aggs_rev, strict=True):
        assert a.day == b.day
        assert a.count == b.count
        assert math.isclose(a.value, b.value, rel_tol=1e-9, abs_tol=1e-12)
        assert a.min_value <= a.value <= a.max_value
        day_vals = [sc for ts, sc in zip(timestamps, scores, strict=True) if ts.date() == a.day]
        expected_val = statistics.mean(day_vals) if stat == "mean" else statistics.median(day_vals)
        assert math.isclose(a.value, expected_val, rel_tol=1e-9, abs_tol=1e-12)
        if a.count == 1:
            assert a.std_dev is None
            matching_ts = next(ts for ts in timestamps if ts.date() == a.day)
            assert a.timestamp == matching_ts
        else:
            assert a.std_dev is not None
            assert a.std_dev >= 0.0


def test_daily_aggregation_avoids_pseudoreplication_and_plots_whiskers(tmp_path: Path) -> None:
    """Multi-shot days collapse to 1 trend point per day and render raw dots + spread whiskers."""

    def _rec(dt: datetime, score: float, idx: int) -> TimeSeriesRecord:
        return TimeSeriesRecord(
            timestamp=dt,
            timestamp_source="filename",
            filename=f"shot_{idx}.jpg",
            status="ok",
            error="",
            score=score,
            score_raw=score,
            pupil_rel_pos=None,
            conjunctiva_score=score,
            lateral_sclera_px=5.0,
            lateral_sclera_ratio=0.1,
            lateral_sclera_area_ratio=None,
            eye_width_px=120.0,
            iris_radius_px=28.0,
            head_yaw_deg=35.0,
            head_pitch_deg=0.0,
            head_roll_deg=0.0,
            full_face=False,
            pupil_refined=True,
            iris_refined=True,
            lateral_canthus_refined=False,
            medial_canthus_refined=False,
            mode="sideways",
            conjunctiva_gap_mm=1.0,
        )

    # 2 distinct days, 4 total shots: raw OLS would have n=4 (df=2), daily OLS must have n=2 (df=0)
    two_day_recs = [
        _rec(_BASE_DT, 1.0, 1),
        _rec(_BASE_DT + timedelta(days=1, hours=1), 1.2, 2),
        _rec(_BASE_DT + timedelta(days=1, hours=2), 1.3, 3),
        _rec(_BASE_DT + timedelta(days=1, hours=3), 1.4, 4),
    ]
    trend_daily, aggs = _compute_records_trend(two_day_recs, daily=True, daily_stat="mean")
    trend_raw, _ = _compute_records_trend(two_day_recs, daily=False)
    assert len(aggs) == 2
    assert trend_daily is not None and trend_daily.n == 2 and not trend_daily.has_uncertainty
    assert trend_raw is not None and trend_raw.n == 4 and trend_raw.has_uncertainty

    # 3 distinct days with multi-shot spread -> renders plot cleanly with whiskers & raw dots
    three_day_recs = [
        *two_day_recs,
        _rec(_BASE_DT + timedelta(days=3, hours=1), 0.7, 5),
        _rec(_BASE_DT + timedelta(days=3, hours=2), 0.9, 6),
    ]
    trend_3d, aggs_3d = _compute_records_trend(three_day_recs, daily=True, daily_stat="median")
    assert len(aggs_3d) == 3
    assert trend_3d is not None and trend_3d.n == 3 and trend_3d.has_uncertainty
    out_plot = tmp_path / "daily_timeline.png"
    assert write_timeline_plot(
        three_day_recs,
        out_plot,
        mode="sideways",
        daily=True,
        daily_stat="median",
        precomputed_trend=trend_3d,
    )
    assert out_plot.is_file() and out_plot.stat().st_size > 5000


def test_aggregate_by_day_merges_midnight_sitting_and_separates_next_day() -> None:
    """A sitting straddling midnight (23:50-00:07) stays one group; a later sitting separates."""
    base_day = datetime(2026, 12, 8, 23, 50, 0, tzinfo=UTC)
    timestamps = [
        base_day,
        base_day + timedelta(minutes=8),  # 23:58
        base_day + timedelta(minutes=13),  # 00:03 next day
        base_day + timedelta(minutes=17),  # 00:07 next day
        datetime(2026, 12, 9, 18, 0, 0, tzinfo=UTC),  # separate evening sitting on Dec 9
    ]
    scores = [1.0, 1.2, 1.4, 1.6, 0.8]

    aggs = aggregate_by_day(timestamps, scores, stat="mean")
    aggs_rev = aggregate_by_day(list(reversed(timestamps)), list(reversed(scores)), stat="mean")
    assert aggs == aggs_rev
    assert len(aggs) == 2
    assert aggs[0].day == base_day.date()
    assert aggs[0].count == 4
    assert math.isclose(aggs[0].value, 1.3, rel_tol=1e-9)
    assert aggs[1].day == datetime(2026, 12, 9, 18, 0, 0, tzinfo=UTC).date()
    assert aggs[1].count == 1
    assert math.isclose(aggs[1].value, 0.8, rel_tol=1e-9)


def test_trend_window_filters_raw_timestamps_before_daily_aggregation(tmp_path: Path) -> None:
    """In daily mode, --trend-window measures back from the latest raw photo before grouping."""

    def _rec(dt: datetime, score: float, idx: int) -> TimeSeriesRecord:
        return TimeSeriesRecord(
            timestamp=dt,
            timestamp_source="filename",
            filename=f"shot_{idx}.jpg",
            status="ok",
            error="",
            score=score,
            score_raw=score,
            pupil_rel_pos=None,
            conjunctiva_score=score,
            lateral_sclera_px=5.0,
            lateral_sclera_ratio=0.1,
            lateral_sclera_area_ratio=None,
            eye_width_px=120.0,
            iris_radius_px=28.0,
            head_yaw_deg=35.0,
            head_pitch_deg=0.0,
            head_roll_deg=0.0,
            full_face=False,
            pupil_refined=True,
            iris_refined=True,
            lateral_canthus_refined=False,
            medial_canthus_refined=False,
            mode="sideways",
            conjunctiva_gap_mm=1.0,
        )

    # Latest raw shot is Day 7 20:00 -> 7-day cutoff is Day 0 20:00.
    # Day 0 18:00 is outside the 7-day raw window even though Day 7's mean is 14:00.
    recs = [
        _rec(datetime(2026, 12, 1, 18, 0, tzinfo=UTC), 3.0, 1),
        _rec(datetime(2026, 12, 4, 12, 0, tzinfo=UTC), 2.0, 2),
        _rec(datetime(2026, 12, 8, 8, 0, tzinfo=UTC), 1.0, 3),
        _rec(datetime(2026, 12, 8, 20, 0, tzinfo=UTC), 1.2, 4),
    ]
    trend_daily, aggs = _compute_records_trend(recs, trend_window_days=7.0, daily=True)
    trend_raw, _ = _compute_records_trend(recs, trend_window_days=7.0, daily=False)
    assert len(aggs) == 3  # full daily summary retains all 3 days
    assert trend_daily is not None and trend_daily.n == 2  # Day 0 18:00 excluded consistently
    assert trend_raw is not None and trend_raw.n == 3  # Dec 4 + two Dec 8 shots

    # Single-day multi-shot plot still renders cleanly without raising
    single_day = recs[2:]
    out_single = tmp_path / "single_day.png"
    assert write_timeline_plot(single_day, out_single, daily=True)
    assert out_single.is_file() and out_single.stat().st_size > 5000


def test_trend_window_with_fewer_than_two_days_draws_no_trend(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When --trend-window leaves <2 days in daily mode, the chart must not refit all history."""
    import eye_duction.cli as cli_mod

    recs = [
        TimeSeriesRecord(
            timestamp=datetime(2026, 12, 1 + i, 12, 0, tzinfo=UTC),
            timestamp_source="filename",
            filename=f"day_{i}.jpg",
            status="ok",
            error="",
            score=2.0 - 0.15 * i,
            score_raw=2.0 - 0.15 * i,
            pupil_rel_pos=None,
            conjunctiva_score=2.0 - 0.15 * i,
            lateral_sclera_px=5.0,
            lateral_sclera_ratio=0.1,
            lateral_sclera_area_ratio=None,
            eye_width_px=120.0,
            iris_radius_px=28.0,
            head_yaw_deg=35.0,
            head_pitch_deg=0.0,
            head_roll_deg=0.0,
            full_face=False,
            pupil_refined=True,
            iris_refined=True,
            lateral_canthus_refined=False,
            medial_canthus_refined=False,
            mode="sideways",
            conjunctiva_gap_mm=1.0,
        )
        for i in range(8)
    ]

    captured: list[tuple[object, object, object]] = []
    real_plot_timeline = plot_timeline

    def _spy_plot_timeline(
        timestamps: list[datetime],
        scores: list[float],
        plot_path: Path,
        *,
        include_trend: bool = True,
        forecast_days: float = 5.0,
        trend_window_days: float | None = None,
        confidence: float = 0.95,
        precomputed_trend: object = None,
        precomputed_analysis: object = None,
        allow_refit: bool = True,
        no_trend_subtitle: str | None = None,
        trend_model: str = "linear",
        clearance_threshold: float = 0.2,
        obs_counts: list[int] | None = None,
        obs_std_devs: list[float | None] | None = None,
        obs_confirmed: list[bool] | None = None,
        title: str = "Right Eye Duction Score Time Series",
        raw_points: list[tuple[datetime, float]] | None = None,
        spread_bars: list[tuple[float, float]] | None = None,
        point_label: str = "Measurements",
        pose_points: list[PosePoint] | None = None,
        show_pose_panel: bool = False,
        min_yaw_deg: float | None = None,
        steep_yaw_deg: float | None = None,
        max_pitch_deg: float | None = None,
        eye: Literal["right", "left"] = "right",
    ) -> object:
        assert precomputed_trend is None
        assert precomputed_analysis is None
        assert trend_model == "linear"
        res = real_plot_timeline(
            timestamps,
            scores,
            plot_path,
            include_trend=include_trend,
            forecast_days=forecast_days,
            trend_window_days=trend_window_days,
            confidence=confidence,
            precomputed_trend=None,
            precomputed_analysis=None,
            allow_refit=allow_refit,
            no_trend_subtitle=no_trend_subtitle,
            trend_model="linear",
            clearance_threshold=clearance_threshold,
            obs_counts=obs_counts,
            obs_std_devs=obs_std_devs,
            obs_confirmed=obs_confirmed,
            title=title,
            raw_points=raw_points,
            spread_bars=spread_bars,
            point_label=point_label,
            pose_points=pose_points,
            show_pose_panel=show_pose_panel,
            min_yaw_deg=min_yaw_deg,
            steep_yaw_deg=steep_yaw_deg,
            max_pitch_deg=max_pitch_deg,
            eye=eye,
        )
        captured.append((res, allow_refit, no_trend_subtitle))
        return res

    monkeypatch.setattr(cli_mod, "plot_timeline", _spy_plot_timeline)

    out_png = tmp_path / "narrow_window.png"
    assert write_timeline_plot(recs, out_png, daily=True, trend_window_days=0.5)
    assert out_png.is_file() and out_png.stat().st_size > 5000
    assert len(captured) == 1
    returned_trend, allow_refit, subtitle = captured[0]
    assert returned_trend is None
    assert allow_refit is False
    assert isinstance(subtitle, str) and "--trend-window" in subtitle


def test_pose_panel_renders_accepted_and_skipped_points_and_respects_toggle(
    tmp_path: Path,
) -> None:
    """Sideways pose panel renders taller 2-panel chart with skipped shots; toggle disables it."""
    from PIL import Image

    recs = [
        # Old skipped photo from a year earlier must not break rendering
        TimeSeriesRecord(
            timestamp=datetime(2025, 4, 17, 8, 14, tzinfo=UTC),
            timestamp_source="exif",
            filename="old_straight.png",
            status="skipped",
            error="head not turned enough (yaw +11.5 deg < 25 deg)",
            score=None,
            score_raw=None,
            pupil_rel_pos=None,
            conjunctiva_score=None,
            lateral_sclera_px=None,
            lateral_sclera_ratio=None,
            lateral_sclera_area_ratio=None,
            eye_width_px=200.0,
            iris_radius_px=None,
            head_yaw_deg=11.5,
            head_pitch_deg=-4.1,
            head_roll_deg=0.0,
            full_face=False,
            pupil_refined=None,
            iris_refined=None,
            lateral_canthus_refined=None,
            medial_canthus_refined=None,
            mode="sideways",
            conjunctiva_gap_mm=None,
        ),
        # Three active days with both accepted and skipped (wrong-way) shots
        *[
            TimeSeriesRecord(
                timestamp=datetime(2026, 12, 8 + d, 14, 0, tzinfo=UTC),
                timestamp_source="filename",
                filename=f"ok_{d}.jpg",
                status="ok",
                error="",
                score=1.1 + 0.2 * d,
                score_raw=1.1 + 0.2 * d,
                pupil_rel_pos=None,
                conjunctiva_score=1.1 + 0.2 * d,
                lateral_sclera_px=5.0,
                lateral_sclera_ratio=0.1,
                lateral_sclera_area_ratio=None,
                eye_width_px=130.0,
                iris_radius_px=28.0,
                head_yaw_deg=30.0 + 4.0 * d,
                head_pitch_deg=-2.0 + 3.0 * d,
                head_roll_deg=1.0,
                full_face=True,
                pupil_refined=True,
                iris_refined=True,
                lateral_canthus_refined=False,
                medial_canthus_refined=False,
                mode="sideways",
                conjunctiva_gap_mm=1.0,
            )
            for d in range(3)
        ],
        TimeSeriesRecord(
            timestamp=datetime(2026, 12, 9, 14, 1, tzinfo=UTC),
            timestamp_source="filename",
            filename="wrong_way.jpg",
            status="skipped",
            error="head turned the wrong way (yaw -38.6 deg)",
            score=None,
            score_raw=None,
            pupil_rel_pos=None,
            conjunctiva_score=None,
            lateral_sclera_px=None,
            lateral_sclera_ratio=None,
            lateral_sclera_area_ratio=None,
            eye_width_px=43.0,
            iris_radius_px=None,
            head_yaw_deg=-38.6,
            head_pitch_deg=1.7,
            head_roll_deg=0.0,
            full_face=True,
            pupil_refined=None,
            iris_refined=None,
            lateral_canthus_refined=None,
            medial_canthus_refined=None,
            mode="sideways",
            conjunctiva_gap_mm=None,
        ),
    ]

    with_panel = tmp_path / "with_pose.png"
    without_panel = tmp_path / "without_pose.png"
    assert write_timeline_plot(recs, with_panel, mode="sideways", show_pose_panel=True)
    assert write_timeline_plot(recs, without_panel, mode="sideways", show_pose_panel=False)

    with Image.open(with_panel) as im_with, Image.open(without_panel) as im_without:
        assert im_with.height > im_without.height

    # Direct plot_timeline call with explicit PosePoint list and custom min_yaw_deg
    direct_path = tmp_path / "direct_pose.png"
    pts = [
        PosePoint(datetime(2026, 12, 8, 14, 0, tzinfo=UTC), yaw_deg=32.0, pitch_deg=1.0, score=1.1),
        PosePoint(
            datetime(2026, 12, 9, 14, 0, tzinfo=UTC), yaw_deg=-36.0, pitch_deg=2.0, skipped=True
        ),
        PosePoint(
            datetime(2026, 12, 10, 14, 0, tzinfo=UTC), yaw_deg=38.0, pitch_deg=5.0, score=1.4
        ),
    ]
    plot_timeline(
        [datetime(2026, 12, 8, 14, 0, tzinfo=UTC), datetime(2026, 12, 10, 14, 0, tzinfo=UTC)],
        [1.1, 1.4],
        direct_path,
        pose_points=pts,
        show_pose_panel=True,
        min_yaw_deg=20.0,
        max_pitch_deg=15.0,
    )
    assert direct_path.is_file() and direct_path.stat().st_size > 5000

    # Left-eye pose panel: accepted shots have negative yaw, wrong-way skipped have positive yaw
    left_path = tmp_path / "left_pose.png"
    left_pts = [
        PosePoint(
            datetime(2026, 12, 8, 14, 0, tzinfo=UTC), yaw_deg=-34.0, pitch_deg=1.0, score=0.2
        ),
        PosePoint(
            datetime(2026, 12, 9, 14, 0, tzinfo=UTC), yaw_deg=36.0, pitch_deg=-2.0, skipped=True
        ),
        PosePoint(
            datetime(2026, 12, 10, 14, 0, tzinfo=UTC), yaw_deg=-40.0, pitch_deg=3.0, score=0.1
        ),
    ]
    plot_timeline(
        [datetime(2026, 12, 8, 14, 0, tzinfo=UTC), datetime(2026, 12, 10, 14, 0, tzinfo=UTC)],
        [0.2, 0.1],
        left_path,
        pose_points=left_pts,
        show_pose_panel=True,
        min_yaw_deg=25.0,
        max_pitch_deg=15.0,
        eye="left",
    )
    assert left_path.is_file() and left_path.stat().st_size > 5000


def test_aggregate_by_day_validation() -> None:
    """aggregate_by_day rejects mismatched lengths, non-finite scores, and negative merge hours."""
    assert aggregate_by_day([], []) == []
    with pytest.raises(ValueError, match="equal length"):
        aggregate_by_day([_BASE_DT], [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        aggregate_by_day([_BASE_DT], [float("nan")])
    with pytest.raises(ValueError, match="midnight_merge_hours"):
        aggregate_by_day([_BASE_DT], [1.0], midnight_merge_hours=-1.0)


@pytest.mark.parametrize("model", ["linear", "auto", "gp", "exp-decay", "hinge-linear"])
def test_pose_panel_with_all_trend_models_excludes_skipped_from_fit(
    tmp_path: Path,
    model: TrendModel,
) -> None:
    """Every --trend-model renders cleanly with the pose panel and ignores skipped photos."""
    from PIL import Image

    scores_by_day = [1.5, 1.55, 1.6, 1.58, 1.28, 1.02, 0.82, 0.65, 0.50]
    recs: list[TimeSeriesRecord] = []
    for day_idx, sc in enumerate(scores_by_day):
        for shot in range(2):
            recs.append(
                TimeSeriesRecord(
                    timestamp=datetime(2026, 12, 1 + day_idx, 10, shot * 5, tzinfo=UTC),
                    timestamp_source="filename",
                    filename=f"d{day_idx}_s{shot}.jpg",
                    status="ok",
                    error="",
                    score=sc + (0.04 if shot else -0.04),
                    score_raw=sc + (0.04 if shot else -0.04),
                    pupil_rel_pos=None,
                    conjunctiva_score=sc,
                    lateral_sclera_px=5.0,
                    lateral_sclera_ratio=0.1,
                    lateral_sclera_area_ratio=None,
                    eye_width_px=130.0,
                    iris_radius_px=28.0,
                    head_yaw_deg=32.0 + 1.5 * shot + 0.5 * day_idx,
                    head_pitch_deg=-1.0 + 0.5 * shot,
                    head_roll_deg=0.0,
                    full_face=True,
                    pupil_refined=True,
                    iris_refined=True,
                    lateral_canthus_refined=False,
                    medial_canthus_refined=False,
                    mode="sideways",
                    conjunctiva_gap_mm=1.0,
                )
            )
    # Add skipped wrong-way and straight-on shots that must never enter the model fit
    recs.extend(
        [
            TimeSeriesRecord(
                timestamp=datetime(2026, 12, 5, 10, 10, tzinfo=UTC),
                timestamp_source="filename",
                filename="wrong_way.jpg",
                status="skipped",
                error="head turned the wrong way (yaw -38.0 deg)",
                score=None,
                score_raw=None,
                pupil_rel_pos=None,
                conjunctiva_score=None,
                lateral_sclera_px=None,
                lateral_sclera_ratio=None,
                lateral_sclera_area_ratio=None,
                eye_width_px=45.0,
                iris_radius_px=None,
                head_yaw_deg=-38.0,
                head_pitch_deg=2.0,
                head_roll_deg=0.0,
                full_face=True,
                pupil_refined=None,
                iris_refined=None,
                lateral_canthus_refined=None,
                medial_canthus_refined=None,
                mode="sideways",
                conjunctiva_gap_mm=None,
            ),
            TimeSeriesRecord(
                timestamp=datetime(2026, 12, 8, 10, 10, tzinfo=UTC),
                timestamp_source="filename",
                filename="straight_skip.jpg",
                status="skipped",
                error="head not turned enough (yaw +4.0 deg < 25 deg)",
                score=None,
                score_raw=None,
                pupil_rel_pos=None,
                conjunctiva_score=None,
                lateral_sclera_px=None,
                lateral_sclera_ratio=None,
                lateral_sclera_area_ratio=None,
                eye_width_px=150.0,
                iris_radius_px=None,
                head_yaw_deg=4.0,
                head_pitch_deg=-1.0,
                head_roll_deg=0.0,
                full_face=True,
                pupil_refined=None,
                iris_refined=None,
                lateral_canthus_refined=None,
                medial_canthus_refined=None,
                mode="sideways",
                conjunctiva_gap_mm=None,
            ),
        ]
    )

    analysis, aggs = _compute_records_analysis(recs, trend_model=model, daily=True)
    assert len(aggs) == len(scores_by_day)
    assert analysis is not None
    assert analysis.n == len(scores_by_day)

    out_png = tmp_path / f"pose_{model}.png"
    assert write_timeline_plot(
        recs,
        out_png,
        mode="sideways",
        trend_model=model,
        precomputed_analysis=analysis if model != "linear" else None,
        precomputed_trend=analysis.linear if model == "linear" else None,
        show_pose_panel=True,
    )
    with Image.open(out_png) as im:
        assert im.height > 900  # 2-panel tall layout (6.8 in * 150 dpi)


def test_pose_panel_top_scatter_avoids_duplicates_and_keeps_unposed_shots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Top panel must not double-plot single-shot/--no-daily points or drop unposed ok shots."""
    from matplotlib.collections import PathCollection
    from matplotlib.figure import Figure

    real_savefig = Figure.savefig
    recorded_top: dict[str, int] = {}

    def _spy_savefig(self: Figure, fname: str | Path) -> None:
        top_ax = self.axes[0]
        recorded_top.clear()
        for col in top_ax.collections:
            if isinstance(col, PathCollection):
                lbl = str(col.get_label())
                if lbl and not lbl.startswith("_"):
                    recorded_top[lbl] = int(np.asarray(col.get_offsets()).shape[0])
        real_savefig(self, fname)

    def _rec(day: int, minute: int, score: float, yaw: float | None) -> TimeSeriesRecord:
        return TimeSeriesRecord(
            timestamp=datetime(2026, 12, 8 + day, 12, minute, tzinfo=UTC),
            timestamp_source="filename",
            filename=f"d{day}_m{minute}.jpg",
            status="ok",
            error="",
            score=score,
            score_raw=score,
            pupil_rel_pos=None,
            conjunctiva_score=score,
            lateral_sclera_px=5.0,
            lateral_sclera_ratio=0.1,
            lateral_sclera_area_ratio=None,
            eye_width_px=130.0,
            iris_radius_px=28.0,
            head_yaw_deg=yaw,
            head_pitch_deg=0.0 if yaw is not None else None,
            head_roll_deg=0.0 if yaw is not None else None,
            full_face=True,
            pupil_refined=True,
            iris_refined=True,
            lateral_canthus_refined=False,
            medial_canthus_refined=False,
            mode="sideways",
            conjunctiva_gap_mm=1.0,
        )

    # Day 0: single shot (with yaw); Day 1: 2 shots (one with yaw, one missing pose!)
    recs = [
        _rec(0, 0, 1.1, 32.0),
        _rec(1, 0, 1.3, 36.0),
        _rec(1, 5, 1.5, None),
    ]

    monkeypatch.setattr(Figure, "savefig", _spy_savefig)

    # 1. Daily mode: Day 0 is single-shot -> NOT duplicated in Individual shots;
    #    Day 1 has 1 posed + 1 unposed shot -> BOTH appear in Individual shots!
    daily_png = tmp_path / "daily_unposed.png"
    assert write_timeline_plot(recs, daily_png, mode="sideways", daily=True, show_pose_panel=True)
    assert recorded_top["Individual shots (yaw)"] == 1  # only Day 1 posed shot, NOT Day 0
    assert recorded_top["Individual shots (no pose)"] == 1  # Day 1 unposed shot kept!
    assert recorded_top["Daily mean"] == 2

    # 2. --no-daily mode: NO "Individual shots" scatter at all; primary markers carry yaw/no-pose
    nodaily_png = tmp_path / "nodaily_unposed.png"
    assert write_timeline_plot(
        recs, nodaily_png, mode="sideways", daily=False, show_pose_panel=True
    )
    assert "Individual shots (yaw)" not in recorded_top
    assert recorded_top["Measurements (yaw)"] == 2
    assert recorded_top["Measurements (no pose)"] == 1


@given(
    hour=st.floats(min_value=0.0, max_value=23.9),
    left=st.floats(min_value=-5.0, max_value=0.0),
    span=st.floats(min_value=0.1, max_value=2000.0),
)
def test_date_ticks_are_evenly_spaced_local_midnights(
    hour: float, left: float, span: float
) -> None:
    """Ticks used to fall at fractional days, so labels skipped dates unevenly."""
    origin = datetime(2026, 12, 8, tzinfo=UTC) + timedelta(hours=hour)
    ticks = _midnight_ticks(origin, left, left + span)
    assert 1 <= len(ticks) <= 8
    if ticks == [0.0]:
        return
    assert all(left <= t <= left + span for t in ticks)
    assert len({round(b - a, 6) for a, b in pairwise(ticks)}) <= 1
    for t in ticks:
        since_midnight = (origin + timedelta(days=t, minutes=1)).time()
        assert (since_midnight.hour, since_midnight.minute) in {(0, 0), (0, 1)}


def _sideways_rec(day: int, yaw: float, *, status: str = "ok") -> TimeSeriesRecord:
    return TimeSeriesRecord(
        timestamp=datetime(2026, 12, 8 + day, 12, 0, tzinfo=UTC),
        timestamp_source="filename",
        filename=f"d{day}.jpg",
        status=status,
        error="",
        score=1.0 + 0.1 * day,
        score_raw=1.0 + 0.1 * day,
        pupil_rel_pos=None,
        conjunctiva_score=None,
        lateral_sclera_px=5.0,
        lateral_sclera_ratio=0.1,
        lateral_sclera_area_ratio=None,
        eye_width_px=130.0,
        iris_radius_px=28.0,
        head_yaw_deg=yaw,
        head_pitch_deg=0.0,
        head_roll_deg=0.0,
        full_face=True,
        pupil_refined=True,
        iris_refined=True,
        lateral_canthus_refined=False,
        medial_canthus_refined=False,
        mode="sideways",
        conjunctiva_gap_mm=1.0,
    )


@pytest.mark.parametrize(
    ("eye", "min_yaw", "max_yaw", "panel", "band", "ringed_days"),
    [
        ("right", None, None, True, "Target yaw (20 to 40 deg)", [1]),
        ("left", None, None, True, "Target yaw (-20 to -40 deg)", [1]),
        ("left", 0.0, None, True, "Target yaw (0 to -40 deg)", [1]),
        ("right", None, None, False, None, [1]),  # rings don't depend on the pose panel
        ("right", None, 35.0, True, "Target yaw (20 to 35 deg)", [1]),
        ("right", None, 60.0, True, "Target yaw (20 to 40 deg)", [1]),  # limit is not the target
        ("right", 42.0, None, True, "Accepted yaw (>=42 deg)", []),  # steep turns asked for
    ],
)
def test_steep_head_turns_are_ringed_and_target_band_is_bounded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    eye: Literal["right", "left"],
    min_yaw: float | None,
    max_yaw: float | None,
    panel: bool,
    band: str | None,
    ringed_days: list[int],
) -> None:
    """The target band ends at the steep limit, and accepted shots past it get a ring (#32)."""
    from matplotlib.figure import Figure

    rings: list[float] = []
    bands: list[str] = []

    def _spy_savefig(self: Figure, fname: str | Path) -> None:
        for col in self.axes[0].collections:
            if str(col.get_label()).startswith("Steep head turn"):
                rings.extend(float(x) for x, _ in np.asarray(col.get_offsets()))
        for ax in self.axes[1:]:
            labels = [str(lbl) for lbl in ax.get_legend_handles_labels()[1]]
            bands.extend(lbl for lbl in labels if lbl.endswith("deg)"))

    monkeypatch.setattr(Figure, "savefig", _spy_savefig)
    sign = -1.0 if eye == "left" else 1.0
    recs = [
        _sideways_rec(0, sign * 32.0),
        _sideways_rec(1, sign * 44.0),
        _sideways_rec(2, sign * 45.0, status="excluded_yaw"),
        _sideways_rec(3, sign * 33.0),
    ]
    assert write_timeline_plot(
        recs,
        tmp_path / "chart.png",
        mode="sideways",
        eye=eye,
        show_pose_panel=panel,
        min_yaw_deg=min_yaw,
        max_yaw_deg=max_yaw,
    )
    assert rings == pytest.approx(ringed_days)
    assert bands == ([] if band is None else [band])


@pytest.mark.parametrize("panel", [True, False])
def test_zeros_without_white_are_open_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, panel: bool
) -> None:
    """Accepted shots where no white was found are marked; measured and excluded ones are not."""
    from matplotlib.figure import Figure

    marked: list[tuple[float, float]] = []

    def _spy_savefig(self: Figure, fname: str | Path) -> None:
        for col in self.axes[0].collections:
            if str(col.get_label()).startswith("No white found"):
                marked.extend((float(x), float(y)) for x, y in np.asarray(col.get_offsets()))

    monkeypatch.setattr(Figure, "savefig", _spy_savefig)
    recs = [
        replace(_sideways_rec(0, 32.0), conjunctiva_rays_found=8),
        replace(_sideways_rec(1, 32.0), score=0.0, conjunctiva_rays_found=1),
        replace(_sideways_rec(2, 45.0, status="excluded_yaw"), score=0.0, conjunctiva_rays_found=1),
    ]
    assert write_timeline_plot(recs, tmp_path / "chart.png", mode="sideways", show_pose_panel=panel)
    assert marked == [pytest.approx((1.0, 0.0))]


def test_aggregate_by_day_best2_yaw_window_and_repeatability() -> None:
    """best2 averages the 2 lowest shots within +/-5 deg of median yaw and tracks confirmation."""
    d0 = datetime(2026, 12, 8, 9, 0, tzinfo=UTC)
    d1 = datetime(2026, 12, 9, 9, 0, tzinfo=UTC)
    d2 = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
    d3 = datetime(2026, 12, 11, 9, 0, tzinfo=UTC)
    d4 = datetime(2026, 12, 12, 9, 0, tzinfo=UTC)
    d5 = datetime(2026, 12, 13, 9, 0, tzinfo=UTC)

    ts = [
        # Day 0: single shot -> unconfirmed
        d0,
        # Day 1: 2 shots within +/-5 deg and within 0.5 -> confirmed
        d1,
        d1 + timedelta(minutes=2),
        # Day 2: 2 shots within +/-5 deg but disagreeing (lone 0.00 vs 1.20) -> unconfirmed
        d2,
        d2 + timedelta(minutes=2),
        # Day 3: 4 shots; shallow 20 deg (0.40) excluded from median 32.5 deg
        # -> best 2 of {1.1, 1.3, 1.9}
        d3,
        d3 + timedelta(minutes=1),
        d3 + timedelta(minutes=2),
        d3 + timedelta(minutes=3),
        # Day 4: 3 shots at 20, 30, 42 deg -> only 30 deg in +/-5 deg of median 30 -> unconfirmed
        d4,
        d4 + timedelta(minutes=1),
        d4 + timedelta(minutes=2),
        # Day 5: 2 shots split 12 deg apart (22, 34 -> median 28, none in +/-5)
        # -> fallback, unconfirmed
        d5,
        d5 + timedelta(minutes=1),
    ]
    scores = [
        1.10,
        1.20,
        1.50,
        0.00,
        1.20,
        0.40,
        1.10,
        1.30,
        0.10,
        0.50,
        1.40,
        2.10,
        0.80,
        1.10,
    ]
    yaws: list[float | None] = [
        32.0,
        30.0,
        34.0,
        31.0,
        32.0,
        20.0,
        32.0,
        33.0,
        34.0,
        20.0,
        30.0,
        42.0,
        22.0,
        34.0,
    ]

    aggs = aggregate_by_day(ts, scores, stat="best2", yaws=yaws)
    assert len(aggs) == 6

    # Day 0: single shot
    assert aggs[0].value == pytest.approx(1.10)
    assert aggs[0].confirmed is False

    # Day 1: 2 tight shots
    assert aggs[1].value == pytest.approx(1.35)
    assert aggs[1].confirmed is True

    # Day 2: lone 0.00 disagreeing with 1.20
    assert aggs[2].value == pytest.approx(0.60)
    assert aggs[2].confirmed is False

    # Day 3: 4 shots; first 3 are {0.40@20, 1.10@32, 1.30@33} (median 32 -> 20 excluded),
    # and the 4th shot (0.10@32) is ignored by the first-3 cap -> best 2 of {1.10, 1.30} = 1.20
    assert aggs[3].value == pytest.approx(1.20)
    assert aggs[3].min_value == pytest.approx(0.10)
    assert aggs[3].max_value == pytest.approx(1.30)
    assert aggs[3].confirmed is True

    # Day 4: only the middle-yaw shot sits within +/-5 deg of median 30 deg
    assert aggs[4].value == pytest.approx(1.40)
    assert aggs[4].confirmed is False

    # Day 5: split-yaw fallback uses sitting's two lowest but stays unconfirmed
    assert aggs[5].value == pytest.approx(0.95)
    assert aggs[5].confirmed is False

    # Without yaws, all (capped first-3) shots compete; 4th shot (0.10) is still excluded
    aggs_no_yaw = aggregate_by_day(ts[5:9], scores[5:9], stat="best2")
    assert len(aggs_no_yaw) == 1
    assert aggs_no_yaw[0].value == pytest.approx(0.75)  # mean(0.40, 1.10)
    assert aggs_no_yaw[0].confirmed is False  # 1.10 - 0.40 = 0.70 > 0.5

    # Uncapped (max_shots=None) includes the 4th shot (0.10)
    aggs_uncapped = aggregate_by_day(
        ts[5:9], scores[5:9], stat="best2", yaws=yaws[5:9], max_shots=None
    )
    assert aggs_uncapped[0].value == pytest.approx(0.60)  # mean(0.10, 1.10)
    assert aggs_uncapped[0].confirmed is False

    # Validation checks
    with pytest.raises(ValueError, match="yaws"):
        aggregate_by_day([d0, d1], [1.0, 1.2], stat="best2", yaws=[30.0])
    with pytest.raises(ValueError, match="yaws"):
        aggregate_by_day([d0], [1.0], stat="best2", yaws=[float("nan")])
    with pytest.raises(ValueError, match="yaw_window_deg"):
        aggregate_by_day([d0], [1.0], stat="best2", yaw_window_deg=-1.0)
    with pytest.raises(ValueError, match="repeatability_tol"):
        aggregate_by_day([d0], [1.0], stat="best2", repeatability_tol=-0.1)
    with pytest.raises(ValueError, match="max_shots"):
        aggregate_by_day([d0], [1.0], stat="best2", max_shots=1)


@given(
    day_shots=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=4),
            st.floats(min_value=0.0, max_value=4.0, allow_nan=False, allow_infinity=False),
            st.floats(min_value=20.0, max_value=50.0, allow_nan=False, allow_infinity=False),
        ),
        min_size=1,
        max_size=18,
    )
)
def test_aggregate_by_day_best2_properties(day_shots: list[tuple[int, float, float]]) -> None:
    """best2 is order/yaw-sign invariant, bounded by [min, max], and unconfirmed on 1-shot days."""
    ts = [
        datetime(2026, 12, 8 + day_idx, 10, idx, tzinfo=UTC)
        for idx, (day_idx, _, _) in enumerate(day_shots)
    ]
    scores = [sc for _, sc, _ in day_shots]
    yaws: list[float | None] = [yw for _, _, yw in day_shots]

    aggs = aggregate_by_day(ts, scores, stat="best2", yaws=yaws)
    aggs_rev = aggregate_by_day(
        list(reversed(ts)), list(reversed(scores)), stat="best2", yaws=list(reversed(yaws))
    )
    aggs_neg_yaw = aggregate_by_day(
        ts, scores, stat="best2", yaws=[(-y if y is not None else None) for y in yaws]
    )

    assert len(aggs) == len(aggs_rev) == len(aggs_neg_yaw)
    for a, b, c in zip(aggs, aggs_rev, aggs_neg_yaw, strict=True):
        assert a.day == b.day == c.day
        assert a.count == b.count == c.count
        assert math.isclose(a.value, b.value, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(a.value, c.value, rel_tol=1e-12, abs_tol=1e-12)
        assert a.confirmed == b.confirmed == c.confirmed
        assert a.min_value - 1e-12 <= a.value <= a.max_value + 1e-12
        if a.count == 1:
            assert a.confirmed is False

    for stat_name in ("mean", "median"):
        std_aggs = aggregate_by_day(ts, scores, stat=stat_name, yaws=yaws)
        assert all(a.confirmed for a in std_aggs)


def test_best2_timeline_draws_confirmed_solid_and_unconfirmed_hollow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """best2 draws confirmed days filled, unconfirmed days hollow, and drops unused colorbar."""
    from matplotlib.collections import PathCollection
    from matplotlib.figure import Figure

    real_savefig = Figure.savefig
    top_markers: dict[str, tuple[int, bool]] = {}
    axes_count = 0

    def _spy_savefig(self: Figure, fname: str | Path) -> None:
        nonlocal axes_count
        axes_count = len(self.axes)
        top_markers.clear()
        for col in self.axes[0].collections:
            if isinstance(col, PathCollection):
                lbl = str(col.get_label())
                if lbl and not lbl.startswith("_"):
                    n_pts = int(np.asarray(col.get_offsets()).shape[0])
                    fc = np.asarray(col.get_facecolor())
                    is_white = bool(fc.size >= 3 and np.allclose(fc[0, :3], [1.0, 1.0, 1.0]))
                    top_markers[lbl] = (n_pts, is_white)
        real_savefig(self, fname)

    monkeypatch.setattr(Figure, "savefig", _spy_savefig)

    def _make(day: int, minute: int, score: float, yaw: float) -> TimeSeriesRecord:
        rec = _sideways_rec(day, yaw)
        return TimeSeriesRecord(
            **{
                **rec.__dict__,
                "timestamp": datetime(2026, 12, 8 + day, 10, minute, tzinfo=UTC),
                "filename": f"d{day}_m{minute}.jpg",
                "score": score,
                "score_raw": score,
            }
        )

    # Day 0: 1 shot (unconfirmed); Day 1: 2 close shots (confirmed);
    # Day 2: 2 disagreeing (unconfirmed)
    recs = [
        _make(0, 0, 1.2, 32.0),
        _make(1, 0, 1.1, 31.0),
        _make(1, 2, 1.3, 33.0),
        _make(2, 0, 0.0, 31.0),
        _make(2, 2, 1.4, 32.0),
    ]
    out_png = tmp_path / "best2_mixed.png"
    assert write_timeline_plot(
        recs,
        out_png,
        mode="sideways",
        trend_model="gp",
        daily=True,
        daily_stat="best2",
        show_pose_panel=True,
    )
    assert top_markers["Daily best2"] == (1, False)  # solid blue
    assert top_markers["Daily best2 (unconfirmed)"] == (2, True)  # hollow white-filled
    assert axes_count == 3  # top + colorbar + pose panel (raw multi-shot dots use colorbar)

    # All single-shot days with best2: no raw dots use viridis -> colorbar omitted (only 2 axes)
    single_recs = [_make(0, 0, 1.2, 32.0), _make(1, 0, 1.0, 31.0), _make(2, 0, 0.8, 33.0)]
    out_single = tmp_path / "best2_single.png"
    assert write_timeline_plot(
        single_recs,
        out_single,
        mode="sideways",
        trend_model="gp",
        daily=True,
        daily_stat="best2",
        show_pose_panel=True,
    )
    assert "Daily best2" not in top_markers
    assert top_markers["Daily best2 (unconfirmed)"] == (3, True)
    assert axes_count == 2  # top + pose panel, no unused colorbar


def test_cli_daily_stat_best2_parsing_summary_and_windowing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI accepts --daily-stat best2, prints confirmation status, and preserves yaws in window."""
    args = build_parser().parse_args(["--daily-stat", "best2", "--trend-model", "auto"])
    assert args.daily_stat == "best2"

    def _make(day: int, minute: int, score: float, yaw: float) -> TimeSeriesRecord:
        rec = _sideways_rec(day, yaw)
        return TimeSeriesRecord(
            **{
                **rec.__dict__,
                "timestamp": datetime(2026, 12, 8 + day, 10, minute, tzinfo=UTC),
                "filename": f"d{day}_m{minute}.jpg",
                "score": score,
                "score_raw": score,
            }
        )

    recs = [
        _make(0, 0, 1.5, 32.0),
        _make(1, 0, 1.2, 31.0),
        _make(1, 2, 1.4, 33.0),
        # Day 2 has shallow 20 deg shot (0.3) that yaw window must exclude even with trend_window
        _make(2, 0, 0.3, 20.0),
        _make(2, 1, 1.0, 32.0),
        _make(2, 2, 1.2, 33.0),
        _make(2, 3, 1.8, 34.0),
    ]
    analysis, aggs = _compute_records_analysis(
        recs,
        trend_model="gp",
        daily=True,
        daily_stat="best2",
        trend_window_days=1.5,
    )
    assert analysis is not None
    assert analysis.n == 2  # days 1 and 2 inside 1.5d window
    assert len(aggs) == 3
    assert [a.confirmed for a in aggs] == [False, True, True]
    assert aggs[2].value == pytest.approx(1.1)

    _print_daily_summary(aggs, "best2")
    out = capsys.readouterr().out
    assert "Daily summary (best2):" in out
    assert "Status" in out
    assert "confirmed" in out
    assert "unconfirmed" in out


def test_best2_first_three_cap_guards_against_uneven_shot_count_bias() -> None:
    """Capping best2 to the first 3 usable shots stops extra late retakes from faking recovery."""
    rng = np.random.default_rng(20261219)
    # Constant true score (1.2, SD 0.32) with 3 shots/day early vs 8 shots/day late
    counts_per_day = [3, 3, 3, 3, 3, 3, 8, 8, 8, 8]
    capped_drifts: list[float] = []
    uncapped_drifts: list[float] = []

    for _ in range(150):
        ts: list[datetime] = []
        scores: list[float] = []
        yaws: list[float | None] = []
        for day_idx, n_shots in enumerate(counts_per_day):
            for shot in range(n_shots):
                ts.append(datetime(2026, 12, 8 + day_idx, 10, shot, tzinfo=UTC))
                scores.append(float(np.clip(rng.normal(1.2, 0.32), 0.0, 4.0)))
                yaws.append(32.0 + float(rng.uniform(-2.0, 2.0)))

        aggs_cap = aggregate_by_day(ts, scores, stat="best2", yaws=yaws)
        aggs_uncap = aggregate_by_day(ts, scores, stat="best2", yaws=yaws, max_shots=None)
        capped_drifts.append(
            statistics.mean(a.value for a in aggs_cap[6:])
            - statistics.mean(a.value for a in aggs_cap[:6])
        )
        uncapped_drifts.append(
            statistics.mean(a.value for a in aggs_uncap[6:])
            - statistics.mean(a.value for a in aggs_uncap[:6])
        )

    assert abs(statistics.mean(capped_drifts)) < 0.04
    assert statistics.mean(uncapped_drifts) < -0.22


@pytest.mark.parametrize("with_pose_panel", [False, True])
@pytest.mark.parametrize("include_trend", [False, True])
def test_charts_footer_notes_medical_disclaimer_and_trend_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_pose_panel: bool,
    include_trend: bool,
) -> None:
    from matplotlib.figure import Figure

    from eye_duction.plotting import TREND_INTERVAL_NOTE

    texts: list[str] = []
    real_savefig = Figure.savefig

    def _spy_savefig(self: Figure, fname: str | Path) -> None:
        texts.extend(t.get_text() for t in self.texts)
        real_savefig(self, fname)

    monkeypatch.setattr(Figure, "savefig", _spy_savefig)
    records = [_sideways_rec(day, 30.0) for day in (1, 2, 3)]
    write_timeline_plot(
        records,
        tmp_path / "t.png",
        mode="sideways",
        include_trend=include_trend,
        show_pose_panel=with_pose_panel,
    )
    assert any("Not a medical device" in t for t in texts)
    assert any(TREND_INTERVAL_NOTE in t for t in texts) is include_trend


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_steep_turn_comparison_shows_results_with_and_without(sign: float) -> None:
    """Steep shots are counted for either eye and left out of the second line and trend (#62)."""

    def shot(day: int, yaw: float, score: float, status: str = "ok") -> TimeSeriesRecord:
        return replace(_sideways_rec(day, sign * yaw, status=status), score=score)

    records = [
        shot(0, 30.0, 1.0),
        shot(0, 40.0, 1.2),  # exactly at the limit is not steep
        shot(0, 45.0, 3.0),
        shot(1, 31.0, 0.9),
        shot(1, 46.0, 9.0, status="excluded_yaw"),
    ]
    text = _steep_turn_comparison(records)
    assert text is not None
    title, with_them, without, trend = text.splitlines()
    assert title.startswith("Effect of 1 shot(s)")
    assert "4 shots, average 1.5, within-day spread (SD) 1.10" in with_them
    assert "3 shots, average 1.0, within-day spread (SD) 0.14" in without
    assert "Linear trend: -0.2/day" in trend
    assert len((_steep_turn_comparison(records, include_trend=False) or "").splitlines()) == 3


def test_steep_turn_comparison_edge_cases() -> None:
    """Nothing is printed without steep shots; all-steep series and single shots are handled."""
    assert _steep_turn_comparison([]) is None
    assert _steep_turn_comparison([_sideways_rec(0, 32.0), _sideways_rec(1, 35.0)]) is None
    all_steep = _steep_turn_comparison([_sideways_rec(0, 44.0), _sideways_rec(1, 45.0)])
    assert all_steep is not None
    assert "2 shots, average 1.1, no day with repeat shots" in all_steep
    assert "Without them:           0 shots" in all_steep
    assert "too few shots for a trend" in all_steep

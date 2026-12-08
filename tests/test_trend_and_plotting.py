"""Unit and Hypothesis property-based tests for linear trend, hurricane cones, and plotting."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from eye_duction.cli import build_parser
from eye_duction.plotting import format_trend_summary, plot_timeline
from eye_duction.trend import fit_linear_trend, student_t_critical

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

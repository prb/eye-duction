"""Unit and Hypothesis property-based tests for GP smoother and AICc-gated recovery curves."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from eye_duction.cli import TimeSeriesRecord, build_parser, write_timeline_plot
from eye_duction.plotting import format_clearance_text, format_recovery_summary, plot_timeline
from eye_duction.recovery import (
    DEFAULT_HOLDOUT_MIN_SLIP,
    RecoveryAnalysis,
    RecoveryFamily,
    RecoveryVariant,
    SegmentedRecoveryFit,
    TrendModel,
    fit_gp_trend,
    fit_recovery_analysis,
    fit_segmented_recovery,
    normal_critical,
)

_BASE_DT = datetime(2026, 12, 8, 12, 0, 0, tzinfo=UTC)


def _make_ts(days: list[float], origin: datetime = _BASE_DT) -> list[datetime]:
    return [origin + timedelta(days=d) for d in days]


@pytest.mark.parametrize(
    ("confidence", "expected"),
    [
        (0.68, 0.9944579),
        (0.90, 1.6448536),
        (0.95, 1.9599640),
        (0.99, 2.5758293),
    ],
)
def test_normal_critical_matches_standard_values(confidence: float, expected: float) -> None:
    assert math.isclose(normal_critical(confidence), expected, rel_tol=1e-5, abs_tol=1e-5)


def test_five_day_current_series_does_not_hallucinate_recovery() -> None:
    """On a noisy 5-day series with a 1-day dip, auto must not fabricate a turnaround."""
    days = [0.0, 0.9, 2.0, 3.1, 4.3]
    scores = [1.06, 1.31, 1.13, 1.72, 1.33]
    counts = [1, 3, 2, 2, 2]
    sds: list[float | None] = [None, 0.08, 0.44, 0.11, 0.11]

    analysis = fit_recovery_analysis(
        _make_ts(days),
        scores,
        model="auto",
        obs_counts=counts,
        obs_std_devs=sds,
    )
    assert analysis is not None
    assert analysis.phase == "plateau"
    assert analysis.recovery is None
    assert analysis.gp is not None
    # GP posterior mean at the end should stay calm near the data mean (~1.3), not shoot up
    assert 0.9 <= analysis.gp.predict(days[-1]) <= 1.7
    summary = format_recovery_summary(analysis)
    assert "Projected <=0.2: N/A" in summary
    assert "plateau" in summary


def test_worsening_series_with_final_dip_never_triggers_recovery() -> None:
    """A rising series with a single-day dip at the end must stay non-recovering."""
    days = [float(i) for i in range(7)]
    scores = [0.8, 1.05, 1.3, 1.55, 1.8, 2.05, 1.9]

    phase, fit, _ = fit_segmented_recovery(_make_ts(days), scores, family="exp-decay")
    assert phase in ("worsening", "plateau")
    assert fit is None


def test_noisy_plateau_does_not_false_trigger_recovery() -> None:
    """Oscillating plateau with a minor late dip must not clear the BIC gate."""
    days = [float(i) for i in range(9)]
    scores = [1.35, 1.50, 1.25, 1.45, 1.52, 1.38, 1.32, 1.28, 1.24]

    phase, fit, _ = fit_segmented_recovery(_make_ts(days), scores, family="exp-decay")
    assert phase == "plateau"
    assert fit is None


def test_step_change_pinned_at_rate_bound_is_rejected() -> None:
    """A near-instant step drop hits the 0.5d half-life bound and must not report recovery."""
    days = [float(i) for i in range(12)]
    scores = [1.4] * 8 + [0.02, 0.01, 0.03, 0.02]

    analysis = fit_recovery_analysis(_make_ts(days), scores, model="exp-decay")
    assert analysis is not None
    assert analysis.phase != "recovering"
    assert analysis.recovery is None


def test_single_afternoon_no_daily_burst_cannot_trigger_recovery() -> None:
    """Multiple shots on one afternoon must not satisfy distinct post-peak calendar-day gate."""
    ts = [_BASE_DT + timedelta(days=i) for i in range(6)] + [
        _BASE_DT + timedelta(days=6, hours=0.1 * j) for j in range(4)
    ]
    scores = [1.4] * 6 + [1.0, 0.8, 0.7, 0.6]

    for model in ("exp-decay", "hinge-linear"):
        analysis = fit_recovery_analysis(ts, scores, model=model)
        assert analysis is not None
        assert analysis.phase != "recovering"
        assert analysis.recovery is None


def test_true_recovery_vs_leveling_off_above_zero() -> None:
    """True recovery gives a stable CI; levelling off at 0.8 never gives a bounded CI."""
    import numpy as np

    # True recovery: 5-day plateau at 1.4 then 1.4 * exp(-0.15 * (t - 5)) over 18 days (SD 0.15)
    for seed in (0, 1, 2):
        rng = np.random.default_rng(seed)
        ts_true = _make_ts([float(i) for i in range(18)])
        ys_true = [
            max(
                0.05,
                (1.4 if i <= 5 else 1.4 * math.exp(-0.15 * (i - 5))) + float(rng.normal(0, 0.15)),
            )
            for i in range(18)
        ]
        a_true = fit_recovery_analysis(ts_true, ys_true, model="auto")
        assert a_true is not None and a_true.phase == "recovering" and a_true.recovery is not None
        fc_true = a_true.recovery.forecast_clearance()
        assert fc_true.stability.status == "stable"
        assert fc_true.projected_days is not None and 12.0 <= fc_true.projected_days <= 24.0
        assert fc_true.earliest_days is not None and fc_true.latest_days is not None

    # Incomplete recovery levelling off at 0.8: never reaches 0.2 -> never report a bounded CI
    for model in ("auto", "hinge-linear"):
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            ts_lvl = _make_ts([float(i) for i in range(25)])
            ys_lvl = [
                max(
                    0.05,
                    (1.4 if i <= 5 else 0.8 + 0.6 * math.exp(-0.3 * (i - 5)))
                    + float(rng.normal(0, 0.15)),
                )
                for i in range(25)
            ]
            a_lvl = fit_recovery_analysis(ts_lvl, ys_lvl, model=model)
            assert a_lvl is not None
            if a_lvl.recovery is not None:
                fc_lvl = a_lvl.recovery.forecast_clearance()
                assert fc_lvl.stability.status in ("leveling_off", "slipping", "extrapolated_far")
                assert fc_lvl.earliest_days is None and fc_lvl.latest_days is None
                summary = format_recovery_summary(a_lvl)
                assert any(
                    tag in summary for tag in ("leveling near", "unreliable:", "far extrapolation:")
                )


def test_provisional_and_far_extrapolation_stability_labels() -> None:
    """<5 post-peak days is marked provisional; >2x post-peak projection withholds bounded CI."""
    # Only 4 post-peak days -> provisional
    ts_short = _make_ts([float(i) for i in range(7)])
    ys_short = [1.5, 1.5, 1.5, 1.2, 0.95, 0.75, 0.60]
    a_short = fit_recovery_analysis(ts_short, ys_short, model="auto")
    assert a_short is not None and a_short.recovery is not None
    fc_short = a_short.recovery.forecast_clearance()
    assert fc_short.stability.status == "provisional"
    assert "provisional" in format_recovery_summary(a_short)

    # Very slow decline over 6 post-peak days projecting far beyond 2x post-peak span
    ts_slow = _make_ts([float(i) for i in range(10)])
    ys_slow = [2.5, 2.5, 2.5, 2.5, 2.40, 2.30, 2.20, 2.11, 2.02, 1.93]
    a_slow = fit_recovery_analysis(ts_slow, ys_slow, model="exp-decay")
    assert a_slow is not None and a_slow.recovery is not None
    fc_slow = a_slow.recovery.forecast_clearance()
    assert fc_slow.stability.status == "extrapolated_far"
    assert fc_slow.earliest_days is None and fc_slow.latest_days is None
    assert "far extrapolation" in format_recovery_summary(a_slow)


def test_plateau_then_exponential_recovery_is_detected_accurately() -> None:
    """Genuine plateau followed by multi-day exponential decay activates recovery."""
    true_tp = 3.0
    true_peak = 1.6
    true_hl = 4.0
    true_k = math.log(2.0) / true_hl
    days = [float(i) for i in range(9)]
    scores = [
        true_peak if d <= true_tp else true_peak * math.exp(-true_k * (d - true_tp)) for d in days
    ]

    analysis = fit_recovery_analysis(_make_ts(days), scores, model="auto", clearance_threshold=0.2)
    assert analysis is not None
    assert analysis.phase == "recovering"
    assert analysis.recovery is not None
    rec = analysis.recovery
    assert rec.variant == "flat_hinge"
    assert math.isclose(rec.turnaround_day, true_tp, abs_tol=1e-6)
    assert math.isclose(rec.peak_score, true_peak, rel_tol=1e-3)
    assert rec.half_life_days is not None
    assert math.isclose(rec.half_life_days, true_hl, rel_tol=1e-2)

    forecast = rec.forecast_clearance(threshold=0.2)
    expected_clear = true_tp + math.log(true_peak / 0.2) / true_k
    assert forecast.projected_days is not None
    assert math.isclose(forecast.projected_days, expected_clear, rel_tol=1e-2)
    summary = format_recovery_summary(analysis)
    assert "Recovering since" in summary
    assert "t1/2=" in summary
    assert "Projected <=0.2:" in summary


def test_ramp_then_exponential_recovery_selects_ramp_hinge() -> None:
    """Early worsening followed by sustained exponential healing isolates post-peak decay."""
    true_tp = 3.0
    true_peak = 2.0
    true_pre_slope = 0.35
    true_hl = 3.5
    true_k = math.log(2.0) / true_hl
    days = [float(i) for i in range(9)]
    scores = [
        true_peak + true_pre_slope * (d - true_tp)
        if d <= true_tp
        else true_peak * math.exp(-true_k * (d - true_tp))
        for d in days
    ]

    phase, rec, _ = fit_segmented_recovery(_make_ts(days), scores, family="exp-decay")
    assert phase == "recovering"
    assert rec is not None
    assert rec.variant == "ramp_hinge"
    assert math.isclose(rec.turnaround_day, true_tp, abs_tol=1e-6)
    assert math.isclose(rec.pre_slope, true_pre_slope, rel_tol=1e-2)
    assert rec.half_life_days is not None
    assert math.isclose(rec.half_life_days, true_hl, rel_tol=1e-2)


def test_monotonic_day0_exponential_recovery_is_detected() -> None:
    """If tracking begins after the peak, monotonic exponential decay activates cleanly."""
    true_y0 = 2.4
    true_hl = 3.0
    true_k = math.log(2.0) / true_hl
    days = [float(i) for i in range(6)]
    scores = [true_y0 * math.exp(-true_k * d) for d in days]

    phase, rec, _ = fit_segmented_recovery(_make_ts(days), scores, family="exp-decay")
    assert phase == "recovering"
    assert rec is not None
    assert rec.variant == "monotonic"
    assert rec.turnaround_day == 0.0
    assert rec.half_life_days is not None
    assert math.isclose(rec.half_life_days, true_hl, rel_tol=1e-2)


def test_hinge_linear_recovery_projects_exact_zero_crossing() -> None:
    """Hinge-linear family recovers post-peak linear decline and exact 0.0 crossing."""
    days = [float(i) for i in range(9)]
    scores = [1.5, 1.5, 1.5, 1.5, 1.25, 1.0, 0.75, 0.5, 0.25]

    analysis = fit_recovery_analysis(_make_ts(days), scores, model="hinge-linear")
    assert analysis is not None
    assert analysis.phase == "recovering"
    assert analysis.recovery is not None
    rec = analysis.recovery
    assert rec.family == "hinge-linear"
    assert math.isclose(rec.turnaround_day, 3.0, abs_tol=1e-6)
    assert math.isclose(rec.decay_rate, 0.25, rel_tol=1e-3)

    forecast = rec.forecast_clearance()
    assert forecast.threshold == 0.0
    assert forecast.projected_days is not None
    assert math.isclose(forecast.projected_days, 9.0, abs_tol=1e-3)


def test_real_five_day_plus_four_declining_days_activates_semiparametric_recovery() -> None:
    """Appending 4 steady declining days to the noisy Dec 8-12 series triggers recovery cleanly."""
    days = [0.0, 0.83, 1.84, 3.14, 4.27, 5.16, 6.16, 7.16, 8.16]
    scores = [1.06, 1.31, 1.13, 1.72, 1.33, 1.08, 0.86, 0.68, 0.54]

    analysis = fit_recovery_analysis(_make_ts(days), scores, model="auto")
    assert analysis is not None
    assert analysis.phase == "recovering"
    assert analysis.recovery is not None
    assert analysis.gp is not None
    assert analysis.gp.prior_mean is analysis.recovery
    assert math.isclose(analysis.recovery.turnaround_day, 3.14, abs_tol=1e-6)
    # Semi-parametric GP forecast glides downward rather than reverting upward toward mean_y
    assert analysis.gp.predict(days[-1] + 4.0) < analysis.gp.predict(days[-1])


def test_gp_and_recovery_determinism() -> None:
    """Repeated fits on identical data produce bit-identical predictions and bootstrap CIs."""
    days = [float(i) for i in range(10)]
    scores = [1.4, 1.55, 1.48, 1.62, 1.30, 1.05, 0.88, 0.72, 0.58, 0.49]
    ts = _make_ts(days)

    a1 = fit_recovery_analysis(ts, scores, model="auto")
    a2 = fit_recovery_analysis(ts, scores, model="auto")
    assert a1 is not None and a2 is not None
    assert a1.gp is not None and a2.gp is not None
    assert a1.gp.predict(12.0) == a2.gp.predict(12.0)
    assert a1.recovery is not None and a2.recovery is not None
    assert a1.recovery.forecast_clearance() == a2.recovery.forecast_clearance()


@given(
    shift_days=st.floats(min_value=-365.0, max_value=365.0, allow_nan=False, allow_infinity=False),
    scores=st.lists(
        st.floats(min_value=0.1, max_value=3.8, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=10,
    ),
)
@settings(max_examples=25, deadline=None)
def test_gp_time_shift_invariance_and_band_nesting(
    shift_days: float,
    scores: list[float],
) -> None:
    """Shifting timestamps preserves GP fit; 68% CI always nests inside 95% CI."""
    days = [float(i) for i in range(len(scores))]
    ts1 = _make_ts(days)
    ts2 = _make_ts([d + shift_days for d in days])

    gp1 = fit_gp_trend(ts1, scores)
    gp2 = fit_gp_trend(ts2, scores)
    assert gp1 is not None and gp2 is not None
    assert math.isclose(gp1.length_scale, gp2.length_scale, rel_tol=1e-9)
    assert math.isclose(gp1.local_slope_at_end.rate_per_day, gp2.local_slope_at_end.rate_per_day)

    grid = [float(i) * 0.5 for i in range(len(scores) * 2 + 10)]
    b68 = gp1.evaluate_band(grid, confidence=0.68)
    b95 = gp1.evaluate_band(grid, confidence=0.95)
    for lo95, lo68, mu, hi68, hi95 in zip(
        b95.lower, b68.lower, b68.mean, b68.upper, b95.upper, strict=True
    ):
        assert lo95 <= lo68 + 1e-12
        assert lo68 <= mu + 1e-12
        assert mu <= hi68 + 1e-12
        assert hi68 <= hi95 + 1e-12

    # Far outside observed span, stationary GP reverts toward empirical mean
    far_mean = gp1.predict(days[-1] + 20.0 * gp1.length_scale)
    assert math.isclose(far_mean, gp1.mean_y, abs_tol=1e-4)


@given(
    peak=st.floats(min_value=0.8, max_value=3.5, allow_nan=False, allow_infinity=False),
    half_life=st.floats(min_value=1.5, max_value=12.0, allow_nan=False, allow_infinity=False),
    shift_days=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_exponential_recovery_positivity_monotonicity_and_shift_invariance(
    peak: float,
    half_life: float,
    shift_days: float,
) -> None:
    """Exponential recovery is strictly positive, non-increasing post-peak, and shift-invariant."""
    k = math.log(2.0) / half_life
    days = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    tp = 2.0
    scores = [peak if d <= tp else peak * math.exp(-k * (d - tp)) for d in days]

    phase1, fit1, _ = fit_segmented_recovery(_make_ts(days), scores, family="exp-decay")
    phase2, fit2, _ = fit_segmented_recovery(
        _make_ts([d + shift_days for d in days]), scores, family="exp-decay"
    )
    assert phase1 == "recovering" and phase2 == "recovering"
    assert fit1 is not None and fit2 is not None
    assert fit1.half_life_days is not None and fit2.half_life_days is not None
    assert math.isclose(fit1.half_life_days, fit2.half_life_days, rel_tol=1e-6)

    post_days = [fit1.turnaround_day + step for step in (0.0, 1.0, 3.0, 10.0, 50.0)]
    preds = [fit1.predict(d) for d in post_days]
    assert all(p > 0.0 for p in preds)
    assert all(preds[i + 1] <= preds[i] + 1e-12 for i in range(len(preds) - 1))


@pytest.mark.parametrize("model", ["linear", "auto", "gp", "exp-decay", "hinge-linear"])
def test_plot_timeline_renders_all_models_both_regimes(
    tmp_path: Path,
    model: TrendModel,
) -> None:
    """All five trend models render valid non-empty PNGs in pre-recovery and recovering regimes."""
    # Pre-recovery 5-day series
    pre_path = tmp_path / f"pre_{model}.png"
    plot_timeline(
        _make_ts([0.0, 1.0, 2.0, 3.0, 4.0]),
        [1.06, 1.31, 1.13, 1.72, 1.33],
        pre_path,
        trend_model=model,
        obs_counts=[1, 3, 2, 2, 2],
        obs_std_devs=[None, 0.08, 0.44, 0.11, 0.11],
    )
    assert pre_path.is_file() and pre_path.stat().st_size > 5_000

    # Recovering 9-day series
    rec_path = tmp_path / f"rec_{model}.png"
    plot_timeline(
        _make_ts([float(i) for i in range(9)]),
        [1.3, 1.5, 1.6, 1.7, 1.35, 1.05, 0.80, 0.62, 0.48],
        rec_path,
        trend_model=model,
    )
    assert rec_path.is_file() and rec_path.stat().st_size > 5_000


def test_cli_parser_defaults_and_validation() -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.trend_model == "linear"
    assert defaults.clearance_threshold == 0.2

    auto_args = parser.parse_args(["--trend-model", "auto", "--clearance-threshold", "0.15"])
    assert auto_args.trend_model == "auto"
    assert math.isclose(auto_args.clearance_threshold, 0.15)

    with pytest.raises(SystemExit):
        parser.parse_args(["--clearance-threshold", "0"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--clearance-threshold", "4.0"])


def test_write_timeline_plot_with_auto_model(tmp_path: Path) -> None:
    records = [
        TimeSeriesRecord(
            timestamp=_BASE_DT + timedelta(days=day, minutes=idx * 5),
            timestamp_source="filename",
            filename=f"shot_{day}_{idx}.jpg",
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
            head_yaw_deg=35.0,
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
        for day, day_scores in enumerate(
            [(1.06,), (1.24, 1.39), (0.82, 1.44), (1.64, 1.80), (1.41, 1.25)]
        )
        for idx, score in enumerate(day_scores)
    ]
    out_png = tmp_path / "timeline_auto.png"
    assert write_timeline_plot(records, out_png, mode="sideways", trend_model="auto")
    assert out_png.is_file() and out_png.stat().st_size > 5_000


def test_rolling_backtest_is_cached_and_preserves_custom_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """forecast_clearance reuses cached backtest and keeps custom gates on threshold changes."""
    import eye_duction.recovery as rec_mod

    calls: list[tuple[float, int, float]] = []
    real_backtest = rec_mod._compute_rolling_backtest

    def _spy_backtest(
        ordered_ts: Sequence[datetime],
        xs: NDArray[np.float64],
        ys: NDArray[np.float64],
        *,
        family: rec_mod.RecoveryFamily,
        turnaround_day: float,
        threshold: float,
        min_post_peak: int = rec_mod.DEFAULT_MIN_POST_PEAK,
        delta_bic: float = rec_mod.DEFAULT_DELTA_BIC,
    ) -> tuple[float | None, tuple[tuple[datetime, float], ...], bool]:
        calls.append((threshold, min_post_peak, delta_bic))
        return real_backtest(
            ordered_ts,
            xs,
            ys,
            family=family,
            turnaround_day=turnaround_day,
            threshold=threshold,
            min_post_peak=min_post_peak,
            delta_bic=delta_bic,
        )

    monkeypatch.setattr(rec_mod, "_compute_rolling_backtest", _spy_backtest)

    days = [float(i) for i in range(12)]
    scores = [1.5 if d <= 3 else 1.5 * math.exp(-0.22 * (d - 3)) for d in days]
    ts = _make_ts(days)

    phase, fit, bic_scores = fit_segmented_recovery(
        ts,
        scores,
        family="exp-decay",
        min_post_peak=4,
        delta_bic=2.5,
        clearance_threshold=0.2,
    )
    assert phase == "recovering" and fit is not None
    assert calls == [(0.2, 4, 2.5)]

    # Repeated default-threshold forecasts & summary formatting must hit the cache (0 new calls)
    fc1 = fit.forecast_clearance()
    fc2 = fit.forecast_clearance(threshold=0.2)
    analysis = RecoveryAnalysis(
        model="exp-decay",
        phase="recovering",
        origin=fit.origin,
        n=fit.n,
        clearance_threshold=0.2,
        recovery=fit,
        bic_scores=bic_scores,
    )
    _ = format_recovery_summary(analysis)
    assert fc1 == fc2
    assert len(calls) == 1

    # A different threshold recomputes once while preserving custom min_post_peak/delta_bic
    fc_alt = fit.forecast_clearance(threshold=0.35)
    assert fc_alt.threshold == 0.35
    assert calls == [(0.2, 4, 2.5), (0.35, 4, 2.5)]


def test_bootstrap_floor_lower_bound_gates_leveling_off() -> None:
    """leveling_off requires bootstrap 16th percentile of floor >= threshold, not just point c."""

    def _make_floor_fit(
        boot_params: tuple[tuple[float, float, float, float, float], ...],
    ) -> SegmentedRecoveryFit:
        return SegmentedRecoveryFit(
            family="exp-decay",
            variant="flat_hinge",
            origin=_BASE_DT,
            n=15,
            turnaround_day=4.0,
            turnaround_date=_BASE_DT + timedelta(days=4),
            peak_score=1.4,
            pre_slope=0.0,
            decay_rate=0.25,
            half_life_days=math.log(2.0) / 0.25,
            half_life_ci=(2.0, 4.0),
            r_squared=0.9,
            residual_std=0.1,
            bic=-30.0,
            delta_bic_vs_null=12.0,
            post_peak_count=10,
            asymptote=0.25,
            last_day=14.0,
            slip_rate_per_day=0.0,
            _boot_params=boot_params,
            _backtest_threshold=0.2,
        )

    # Uncertain floor: point estimate 0.25 >= 0.20, but >16% of bootstrap draws sit below 0.20
    uncertain_boot = tuple((4.0, 1.4, 0.0, 0.25, 0.05 if i < 30 else 0.28) for i in range(100))
    fit_uncertain = _make_floor_fit(uncertain_boot)
    fc_unc = fit_uncertain.forecast_clearance(threshold=0.2)
    assert fc_unc.stability.status == "provisional"
    assert "uncertain floor" in fc_unc.stability.reason
    assert fc_unc.projected_days is None
    assert fc_unc.earliest_days is not None
    assert fc_unc.latest_days is None
    assert "uncertain floor" in format_clearance_text(fc_unc, threshold=0.2)

    # Confident floor: bootstrap 16th percentile is >= 0.20 -> leveling_off
    confident_boot = tuple((4.0, 1.4, 0.0, 0.25, 0.15 if i < 5 else 0.26) for i in range(100))
    fit_conf = _make_floor_fit(confident_boot)
    fc_conf = fit_conf.forecast_clearance(threshold=0.2)
    assert fc_conf.stability.status == "leveling_off"
    assert fc_conf.earliest_days is None and fc_conf.latest_days is None
    assert "leveling near 0.25" in format_clearance_text(fc_conf, threshold=0.2)

    # Empty bootstrap fallback: point estimate >= threshold still flags leveling_off
    fit_no_boot = _make_floor_fit(())
    assert fit_no_boot.forecast_clearance(threshold=0.2).stability.status == "leveling_off"


def test_holdout_bias_requires_positive_slip_to_flag_slipping() -> None:
    """held_out_all_positive only triggers slipping when slip_rate >= threshold (or unavailable)."""

    def _make_fit(slip_rate: float | None, held_out_all_pos: bool) -> SegmentedRecoveryFit:
        return SegmentedRecoveryFit(
            family="exp-decay",
            variant="flat_hinge",
            origin=_BASE_DT,
            n=15,
            turnaround_day=4.0,
            turnaround_date=_BASE_DT + timedelta(days=4),
            peak_score=1.4,
            pre_slope=0.0,
            decay_rate=0.20,
            half_life_days=math.log(2.0) / 0.20,
            half_life_ci=(2.5, 4.5),
            r_squared=0.92,
            residual_std=0.1,
            bic=-35.0,
            delta_bic_vs_null=15.0,
            post_peak_count=10,
            asymptote=0.0,
            last_day=14.0,
            slip_rate_per_day=slip_rate,
            _boot_params=((4.0, 1.4, 0.0, 0.20, 0.0),) * 20,
            _backtest_threshold=0.2,
            _backtest_held_out_all_positive=held_out_all_pos,
        )

    # Flat or negative slip overrides 3 lucky positive holdout draws -> stays stable
    assert _make_fit(-0.15, True).forecast_clearance(threshold=0.2).stability.status == "stable"
    assert _make_fit(0.10, True).forecast_clearance(threshold=0.2).stability.status == "stable"

    # Meaningful positive slip alongside all-positive holdout -> slipping
    fc_pos = _make_fit(DEFAULT_HOLDOUT_MIN_SLIP + 0.05, True).forecast_clearance(threshold=0.2)
    assert fc_pos.stability.status == "slipping"
    assert "recent points above forecast" in fc_pos.stability.reason

    # Unavailable slip rate with all-positive holdout -> conservative slipping
    fc_none = _make_fit(None, True).forecast_clearance(threshold=0.2)
    assert fc_none.stability.status == "slipping"


def test_auto_gp_prior_is_c1_smooth_across_turnaround_and_matches_local_slope() -> None:
    """Default softplus prior removes the C0 turnaround kink and keeps local_slope_at_end exact."""
    days = [float(i) for i in range(10)]
    scores = [1.0, 1.2, 1.4, 1.65, 1.9, 1.5, 1.15, 0.85, 0.62, 0.45]
    ts = _make_ts(days)

    analysis = fit_recovery_analysis(ts, scores, model="auto")
    assert analysis is not None
    assert analysis.phase == "recovering"
    assert analysis.recovery is not None
    assert analysis.gp is not None
    assert analysis.recovery.variant == "ramp_hinge"

    tp = analysis.recovery.turnaround_day
    eps = 1e-4
    left_slope = (analysis.gp.predict(tp) - analysis.gp.predict(tp - eps)) / eps
    right_slope = (analysis.gp.predict(tp + eps) - analysis.gp.predict(tp)) / eps
    assert abs(right_slope - left_slope) < 1e-3

    # Contrast with unsmoothed hinge (prior_smooth_days=0.0): slope jumps sharply at turnaround
    gp_hard = fit_gp_trend(ts, scores, prior_mean=analysis.recovery, prior_smooth_days=0.0)
    assert gp_hard is not None
    hard_left = (gp_hard.predict(tp) - gp_hard.predict(tp - eps)) / eps
    hard_right = (gp_hard.predict(tp + eps) - gp_hard.predict(tp)) / eps
    assert abs(hard_right - hard_left) > 0.3

    # Analytical local_slope_at_end must match central finite difference of gp.predict
    end_d = analysis.gp.last_day
    fd_end = (analysis.gp.predict(end_d + eps) - analysis.gp.predict(end_d - eps)) / (2.0 * eps)
    assert math.isclose(
        analysis.gp.local_slope_at_end.rate_per_day,
        fd_end,
        rel_tol=1e-4,
        abs_tol=1e-4,
    )

    for bad_smooth in (-0.5, math.nan, math.inf):
        with pytest.raises(ValueError, match="prior_smooth_days"):
            fit_gp_trend(ts, scores, prior_mean=analysis.recovery, prior_smooth_days=bad_smooth)


def test_fast_recovery_stays_inside_gp_68_band_half_day_after_turnaround() -> None:
    """Default 0.5d smoothing keeps a fast (~1.5d t1/2) recovery fit inside the 68% GP band."""
    tp, peak, pre_slope, hl = 6.0, 1.75, 0.10, 1.5
    k = math.log(2.0) / hl
    days = [float(i) for i in range(10)]
    noise = [-0.05, 0.08, -0.10, 0.12, -0.08, 0.15, -0.10, 0.08, -0.12, 0.10]
    scores = [
        max(
            0.1,
            (peak + pre_slope * (d - tp) if d <= tp else peak * math.exp(-k * (d - tp))) + n,
        )
        for d, n in zip(days, noise, strict=True)
    ]
    counts = [2, 2, 2, 2, 2, 2, 3, 3, 2, 3]
    sds: list[float | None] = [0.25] * 10
    ts = _make_ts(days)

    analysis = fit_recovery_analysis(ts, scores, model="auto", obs_counts=counts, obs_std_devs=sds)
    assert analysis is not None
    assert analysis.recovery is not None
    assert analysis.gp is not None
    assert analysis.recovery.half_life_days is not None
    assert analysis.recovery.half_life_days < 2.0

    check_day = analysis.recovery.turnaround_day + 0.5
    rec_val = analysis.recovery.predict(check_day)
    band68 = analysis.gp.evaluate_band([check_day], confidence=0.68)
    assert band68.lower[0] <= rec_val <= band68.upper[0]

    # Wider 1.0d smoothing pulls the GP band below the fast recovery fit at turnaround + 0.5d.
    gp_wide = fit_gp_trend(
        ts,
        scores,
        obs_counts=counts,
        obs_std_devs=sds,
        prior_mean=analysis.recovery,
        prior_smooth_days=1.0,
    )
    assert gp_wide is not None
    wide68 = gp_wide.evaluate_band([check_day], confidence=0.68)
    assert rec_val > wide68.upper[0]


_FAMILIES: tuple[RecoveryFamily, ...] = ("exp-decay", "hinge-linear")
_VARIANTS: tuple[RecoveryVariant, ...] = ("monotonic", "flat_hinge", "ramp_hinge")


@given(
    family=st.sampled_from(_FAMILIES),
    variant=st.sampled_from(_VARIANTS),
    turnaround_day=st.floats(min_value=1.0, max_value=15.0, allow_nan=False, allow_infinity=False),
    peak_score=st.floats(min_value=0.8, max_value=3.8, allow_nan=False, allow_infinity=False),
    pre_slope=st.floats(min_value=0.0, max_value=0.6, allow_nan=False, allow_infinity=False),
    decay_rate=st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False),
    asymptote_frac=st.floats(min_value=0.0, max_value=0.5, allow_nan=False, allow_infinity=False),
    smooth_days=st.floats(min_value=0.2, max_value=4.0, allow_nan=False, allow_infinity=False),
    day=st.floats(min_value=-50.0, max_value=80.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=40, deadline=None)
def test_gp_smooth_prior_properties(
    family: RecoveryFamily,
    variant: RecoveryVariant,
    turnaround_day: float,
    peak_score: float,
    pre_slope: float,
    decay_rate: float,
    asymptote_frac: float,
    smooth_days: float,
    day: float,
) -> None:
    """Smooth GP prior matches scalar/vec, analytical derivative, and exponential tail."""
    import eye_duction.recovery as rec_mod

    tp = 0.0 if variant == "monotonic" else turnaround_day
    b_pre = pre_slope if variant == "ramp_hinge" else 0.0
    asymp = peak_score * asymptote_frac if family == "exp-decay" else 0.0
    fit = SegmentedRecoveryFit(
        family=family,
        variant=variant,
        origin=_BASE_DT,
        n=10,
        turnaround_day=tp,
        turnaround_date=_BASE_DT + timedelta(days=tp),
        peak_score=peak_score,
        pre_slope=b_pre,
        decay_rate=decay_rate,
        half_life_days=(math.log(2.0) / decay_rate) if family == "exp-decay" else None,
        half_life_ci=(None, None),
        r_squared=0.9,
        residual_std=0.1,
        bic=-20.0,
        delta_bic_vs_null=10.0,
        post_peak_count=5,
        asymptote=asymp,
    )

    val_s = rec_mod._eval_gp_prior_scalar(day, fit, smooth_days)
    val_v = float(
        rec_mod._eval_gp_prior_vec(np.asarray([day], dtype=np.float64), fit, smooth_days)[0]
    )
    assert math.isfinite(val_s)
    assert math.isclose(val_s, val_v, rel_tol=1e-10, abs_tol=1e-10)

    # Extreme +/-1e4 days never overflow
    for extreme in (-1e4, 1e4):
        assert math.isfinite(rec_mod._eval_gp_prior_scalar(extreme, fit, smooth_days))
        assert math.isfinite(rec_mod._eval_gp_prior_derivative(extreme, fit, smooth_days))

    # smooth_days == 0.0 or monotonic matches exact unsmoothed recovery curve
    assert math.isclose(
        rec_mod._eval_gp_prior_scalar(day, fit, 0.0),
        fit.predict(day),
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    if variant == "monotonic":
        assert math.isclose(val_s, fit.predict(day), rel_tol=1e-12, abs_tol=1e-12)
        return

    # Analytical derivative matches central finite difference everywhere for smooth non-monotonic
    h = 1e-5
    fd = (
        rec_mod._eval_gp_prior_scalar(day + h, fit, smooth_days)
        - rec_mod._eval_gp_prior_scalar(day - h, fit, smooth_days)
    ) / (2.0 * h)
    deriv = rec_mod._eval_gp_prior_derivative(day, fit, smooth_days)
    assert math.isclose(deriv, fd, rel_tol=1e-5, abs_tol=1e-5)

    # Far past turnaround, smooth exp-decay prior converges to the exact exponential recovery tail
    if family == "exp-decay":
        far_day = tp + 25.0 * smooth_days
        assert math.isclose(
            rec_mod._eval_gp_prior_scalar(far_day, fit, smooth_days),
            fit.predict(far_day),
            rel_tol=1e-6,
            abs_tol=1e-6,
        )


def test_gp_unconfirmed_days_downweighted_without_dropping() -> None:
    """Unconfirmed days get larger GP noise variance, pulling the curve toward confirmed days."""
    days = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    scores = [1.30, 1.28, 1.32, 0.00, 1.29, 1.31]  # lone outlier on day 3
    ts = _make_ts(days)

    gp_none = fit_gp_trend(ts, scores)
    gp_all_conf = fit_gp_trend(ts, scores, obs_confirmed=[True] * len(days))
    gp_unconf = fit_gp_trend(ts, scores, obs_confirmed=[True, True, True, False, True, True])
    assert gp_none is not None
    assert gp_all_conf is not None
    assert gp_unconf is not None

    # All-confirmed is bit-for-bit identical to obs_confirmed=None
    for d in days:
        m_none, s_none = gp_none.predict_with_std(d)
        m_all, s_all = gp_all_conf.predict_with_std(d)
        assert math.isclose(m_none, m_all, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(s_none, s_all, rel_tol=1e-12, abs_tol=1e-12)

    # Down-weighting day 3 keeps it in n=6, pulls prediction closer to ~1.30, and avoids inflating
    # global noise on the confirmed days.
    assert gp_unconf.n == 6
    m_conf3, _ = gp_all_conf.predict_with_std(3.0)
    m_unconf3, _ = gp_unconf.predict_with_std(3.0)
    assert m_unconf3 > m_conf3 + 0.05
    assert gp_unconf.noise_std < gp_all_conf.noise_std

    # On a clean constant series, marking the final day unconfirmed widens its posterior std.
    flat = [1.30] * len(days)
    gp_flat_conf = fit_gp_trend(ts, flat, obs_confirmed=[True] * len(days))
    gp_flat_unconf = fit_gp_trend(ts, flat, obs_confirmed=[True, True, True, True, True, False])
    assert gp_flat_conf is not None and gp_flat_unconf is not None
    assert gp_flat_unconf.predict_with_std(5.0)[1] > gp_flat_conf.predict_with_std(5.0)[1]

    # Also threads cleanly through fit_recovery_analysis(model='auto' / 'gp')
    rec_gp = fit_recovery_analysis(
        ts,
        scores,
        model="gp",
        obs_confirmed=[True, True, True, False, True, True],
    )
    assert rec_gp is not None and rec_gp.gp is not None
    assert math.isclose(rec_gp.gp.predict(3.0), m_unconf3, rel_tol=1e-12, abs_tol=1e-12)

    # Validation checks
    with pytest.raises(ValueError, match="obs_confirmed"):
        fit_gp_trend(ts, scores, obs_confirmed=[True, False])
    for bad_scale in (0.5, 0.0, -2.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="unconfirmed_noise_scale"):
            fit_gp_trend(ts, scores, unconfirmed_noise_scale=bad_scale)


@given(
    scores=st.lists(
        st.floats(min_value=0.0, max_value=4.0, allow_nan=False, allow_infinity=False),
        min_size=3,
        max_size=10,
    ),
    unconf_idx=st.integers(min_value=0, max_value=9),
    noise_scale=st.floats(min_value=1.0, max_value=4.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=25, deadline=None)
def test_gp_unconfirmed_noise_scale_properties(
    scores: list[float],
    unconf_idx: int,
    noise_scale: float,
) -> None:
    """Heteroscedastic unconfirmed GP stays finite, nonnegative-std, and matches base at scale=1."""
    n = len(scores)
    ts = _make_ts([float(i) for i in range(n)])
    confirmed = [i != (unconf_idx % n) for i in range(n)]

    gp = fit_gp_trend(ts, scores, obs_confirmed=confirmed, unconfirmed_noise_scale=noise_scale)
    assert gp is not None
    assert gp.n == n
    for d in range(n):
        mean, std = gp.predict_with_std(float(d))
        assert math.isfinite(mean)
        assert math.isfinite(std) and std >= 0.0

    gp_unit = fit_gp_trend(ts, scores, obs_confirmed=confirmed, unconfirmed_noise_scale=1.0)
    gp_base = fit_gp_trend(ts, scores)
    assert gp_unit is not None and gp_base is not None
    assert math.isclose(gp_unit.predict(0.0), gp_base.predict(0.0), rel_tol=1e-12, abs_tol=1e-12)

"""Nonlinear recovery curve modeling: Matérn-3/2 GP smoother and BIC-gated segmented recovery."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from eye_duction.trend import ConfidenceBand, LinearTrend, fit_linear_trend

TrendModel = Literal["linear", "auto", "gp", "exp-decay", "hinge-linear"]
RecoveryPhase = Literal["insufficient_data", "plateau", "worsening", "recovering"]
RecoveryFamily = Literal["exp-decay", "hinge-linear"]
RecoveryVariant = Literal["monotonic", "flat_hinge", "ramp_hinge"]
ForecastStabilityStatus = Literal[
    "provisional",
    "stable",
    "slipping",
    "leveling_off",
    "extrapolated_far",
]

DEFAULT_CLEARANCE_THRESHOLD = 0.2
DEFAULT_MIN_POST_PEAK = 3
DEFAULT_DELTA_BIC = 4.0
DEFAULT_SLIP_THRESHOLD = 0.5
DEFAULT_HOLDOUT_MIN_SLIP = 0.3
DEFAULT_FLOOR_CI_QUANTILE = 0.16
DEFAULT_MIN_STABLE_POST_PEAK_DAYS = 5
DEFAULT_MAX_EXTRAPOLATION_RATIO = 2.0
DEFAULT_GP_PRIOR_SMOOTH_DAYS = 0.5
DEFAULT_UNCONFIRMED_NOISE_SCALE = 2.0

_SECONDS_PER_DAY = 86_400.0
_MAX_FORECAST_DAYS = 36_500.0
_MIN_HALF_LIFE_DAYS = 0.5
_MAX_HALF_LIFE_DAYS = 365.0
_MIN_EXP_RATE = math.log(2.0) / _MAX_HALF_LIFE_DAYS
_MAX_EXP_RATE = math.log(2.0) / _MIN_HALF_LIFE_DAYS
_RATE_EDGE_REL_TOL = 1e-3
_MIN_LINEAR_DECLINE_RATE = 1e-4
_MAX_LINEAR_DECLINE_RATE = 10.0
_MIN_ASYMPTOTE_FLOOR = 0.05
_SQRT3 = math.sqrt(3.0)
_SQRT2 = math.sqrt(2.0)
_BOOT_DRAWS = 300
_BOOT_SEED = 20261212
_RSS_FLOOR = 1e-12
_HOLDOUT_POINTS = 3
_MAX_ROLLING_CUTOFFS = 7


def _safe_add_days(origin: datetime, days: float | None) -> datetime | None:
    if days is None or not math.isfinite(days) or abs(days) > _MAX_FORECAST_DAYS:
        return None
    try:
        return origin + timedelta(days=days)
    except OverflowError:
        return None


def normal_critical(confidence: float) -> float:
    """Return two-sided standard normal z such that P(|Z| <= z) == confidence."""
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1")
    lo = 0.0
    hi = 1.0
    while math.erf(hi / _SQRT2) < confidence:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if math.erf(mid / _SQRT2) < confidence:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _safe_quantile(values: NDArray[np.float64], q: float) -> float:
    """Compute linear-interpolated quantile safely when the upper tail contains +inf."""
    if len(values) == 0:
        return math.nan
    ordered = np.sort(values)
    pos = q * (len(ordered) - 1)
    lo_idx = math.floor(pos)
    hi_idx = math.ceil(pos)
    lo_val = float(ordered[lo_idx])
    hi_val = float(ordered[hi_idx])
    if not math.isfinite(lo_val) or not math.isfinite(hi_val):
        return math.inf if (lo_val > 0.0 or hi_val > 0.0) else -math.inf
    if lo_idx == hi_idx:
        return lo_val
    return lo_val + (pos - lo_idx) * (hi_val - lo_val)


def _bic(rss: float, n: int, k_params: int) -> float | None:
    """Bayesian Information Criterion (k_params includes variance; requires n >= k_params + 2)."""
    if n < k_params + 2 or n < 2:
        return None
    mse = max(rss / n, _RSS_FLOOR)
    return n * math.log(mse) + k_params * math.log(n)


@dataclass(frozen=True)
class LocalSlope:
    """Instantaneous GP posterior derivative (score units per day) and its standard error."""

    rate_per_day: float
    std_error: float


@dataclass(frozen=True)
class ForecastStability:
    """Diagnostics for clearance forecast reliability (asymptote, slip rate, holdout, horizon)."""

    status: ForecastStabilityStatus
    slip_rate_per_day: float | None = None
    cutoff_count: int = 0
    cutoff_projections: tuple[tuple[datetime, float], ...] = ()
    held_out_all_positive: bool = False
    reason: str = ""

    @property
    def is_reliable(self) -> bool:
        """True when forecast is stable enough to report a bounded confidence interval."""
        return self.status in ("stable", "provisional")


@dataclass(frozen=True)
class ClearanceForecast:
    """Projected date to reach a target score threshold (e.g. <= 0.2 or 0.0) with CI."""

    threshold: float
    confidence: float
    projected_days: float | None
    projected_date: datetime | None
    earliest_days: float | None
    earliest_date: datetime | None
    latest_days: float | None
    latest_date: datetime | None
    stability: ForecastStability = field(default_factory=lambda: ForecastStability(status="stable"))


@dataclass(frozen=True)
class GaussianProcessTrend:
    """Matérn-3/2 Gaussian Process smoother with constant or recovery-curve prior mean."""

    origin: datetime
    n: int
    mean_y: float
    length_scale: float
    signal_std: float
    noise_std: float
    last_day: float
    local_slope_at_end: LocalSlope
    prior_mean: SegmentedRecoveryFit | None = None
    prior_smooth_days: float = DEFAULT_GP_PRIOR_SMOOTH_DAYS
    _obs_days: NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False, compare=False
    )
    _chol: NDArray[np.float64] = field(
        default_factory=lambda: np.empty((0, 0), dtype=np.float64), repr=False, compare=False
    )
    _alpha: NDArray[np.float64] = field(
        default_factory=lambda: np.empty(0, dtype=np.float64), repr=False, compare=False
    )

    def _prior_scalar(self, day: float) -> float:
        if self.prior_mean is not None:
            return _eval_gp_prior_scalar(day, self.prior_mean, self.prior_smooth_days)
        return self.mean_y

    def _prior_vec(self, grid: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.prior_mean is not None:
            return _eval_gp_prior_vec(grid, self.prior_mean, self.prior_smooth_days)
        return np.full_like(grid, self.mean_y)

    def _k_vec(self, day: float) -> NDArray[np.float64]:
        dist = np.abs(day - self._obs_days)
        scaled = (_SQRT3 / self.length_scale) * dist
        return (self.signal_std**2) * (1.0 + scaled) * np.exp(-scaled)

    def predict_with_std(self, day: float) -> tuple[float, float]:
        """Return posterior (mean, std) at elapsed `day` since `origin`."""
        k_star = self._k_vec(day)
        mean = self._prior_scalar(day) + float(np.dot(k_star, self._alpha))
        v = np.linalg.solve(self._chol, k_star)
        var = max(0.0, (self.signal_std**2) - float(np.dot(v, v)))
        return mean, math.sqrt(var)

    def predict(self, day: float) -> float:
        """Evaluate the GP posterior mean at elapsed `day` since `origin`."""
        k_star = self._k_vec(day)
        return self._prior_scalar(day) + float(np.dot(k_star, self._alpha))

    def evaluate_band(
        self,
        days: Sequence[float],
        *,
        confidence: float = 0.95,
    ) -> ConfidenceBand:
        """Evaluate GP posterior mean and symmetric Gaussian confidence band on `days`."""
        z_crit = normal_critical(confidence)
        day_tuple = tuple(float(d) for d in days)
        if not day_tuple:
            return ConfidenceBand(
                confidence=confidence,
                days=(),
                mean=(),
                lower=(),
                upper=(),
            )
        grid = np.asarray(day_tuple, dtype=np.float64)
        dist = np.abs(grid[:, None] - self._obs_days[None, :])
        scaled = (_SQRT3 / self.length_scale) * dist
        k_mat = (self.signal_std**2) * (1.0 + scaled) * np.exp(-scaled)
        means = self._prior_vec(grid) + k_mat @ self._alpha
        v_mat = np.linalg.solve(self._chol, k_mat.T)
        variances = np.maximum(0.0, (self.signal_std**2) - np.sum(v_mat * v_mat, axis=0))
        half_widths = z_crit * np.sqrt(variances)
        lowers = means - half_widths
        uppers = means + half_widths
        return ConfidenceBand(
            confidence=confidence,
            days=day_tuple,
            mean=tuple(float(v) for v in means),
            lower=tuple(float(v) for v in lowers),
            upper=tuple(float(v) for v in uppers),
        )


@dataclass(frozen=True)
class SegmentedRecoveryFit:
    """BIC-gated segmented recovery fit (exponential decay with optional floor, or hinge-linear)."""

    family: RecoveryFamily
    variant: RecoveryVariant
    origin: datetime
    n: int
    turnaround_day: float
    turnaround_date: datetime
    peak_score: float
    pre_slope: float
    decay_rate: (
        float  # exponential k (1/day) for exp-decay; positive decline slope for hinge-linear
    )
    half_life_days: float | None
    half_life_ci: tuple[float | None, float | None]
    r_squared: float
    residual_std: float
    bic: float
    delta_bic_vs_null: float
    post_peak_count: int  # distinct calendar days strictly after turnaround
    asymptote: float = 0.0  # fitted non-negative floor c for exp-decay (0.0 when decaying to zero)
    last_day: float = 0.0
    slip_rate_per_day: float | None = None
    _boot_params: tuple[tuple[float, float, float, float, float], ...] = field(
        default=(), repr=False, compare=False
    )
    _obs_timestamps: tuple[datetime, ...] = field(default=(), repr=False, compare=False)
    _obs_days: tuple[float, ...] = field(default=(), repr=False, compare=False)
    _obs_scores: tuple[float, ...] = field(default=(), repr=False, compare=False)
    _min_post_peak: int = field(default=DEFAULT_MIN_POST_PEAK, repr=False, compare=False)
    _delta_bic: float = field(default=DEFAULT_DELTA_BIC, repr=False, compare=False)
    _backtest_threshold: float | None = field(default=None, repr=False, compare=False)
    _backtest_cutoff_projections: tuple[tuple[datetime, float], ...] = field(
        default=(), repr=False, compare=False
    )
    _backtest_held_out_all_positive: bool = field(default=False, repr=False, compare=False)

    def predict(self, day: float) -> float:
        """Evaluate the segmented recovery curve at elapsed `day` since `origin`."""
        return _eval_recovery_scalar(
            day,
            family=self.family,
            turnaround_day=self.turnaround_day,
            peak_score=self.peak_score,
            pre_slope=self.pre_slope,
            decay_rate=self.decay_rate,
            asymptote=self.asymptote,
        )

    def derivative(self, day: float) -> float:
        """Evaluate the analytical slope d/dt of the recovery curve at elapsed `day`."""
        dt = day - self.turnaround_day
        if dt < 0.0:
            return self.pre_slope
        if self.family == "exp-decay":
            return (
                -self.decay_rate
                * (self.peak_score - self.asymptote)
                * math.exp(-self.decay_rate * dt)
            )
        return -self.decay_rate

    def evaluate_band(
        self,
        days: Sequence[float],
        *,
        confidence: float = 0.95,
    ) -> ConfidenceBand | None:
        """Evaluate pointwise bootstrap confidence bands on `days`."""
        if not (0.0 < confidence < 1.0):
            raise ValueError("confidence must be strictly between 0 and 1")
        day_tuple = tuple(float(d) for d in days)
        if not day_tuple or not self._boot_params:
            return None

        grid = np.asarray(day_tuple, dtype=np.float64)
        means = _eval_recovery_vec(
            grid,
            family=self.family,
            turnaround_day=self.turnaround_day,
            peak_score=self.peak_score,
            pre_slope=self.pre_slope,
            decay_rate=self.decay_rate,
            asymptote=self.asymptote,
        )
        boot_curves = np.empty((len(self._boot_params), len(day_tuple)), dtype=np.float64)
        for idx, (tp, yp, b_pre, rate, asymp) in enumerate(self._boot_params):
            boot_curves[idx] = _eval_recovery_vec(
                grid,
                family=self.family,
                turnaround_day=tp,
                peak_score=yp,
                pre_slope=b_pre,
                decay_rate=rate,
                asymptote=asymp,
            )
        q_lo = 0.5 * (1.0 - confidence)
        q_hi = 0.5 * (1.0 + confidence)
        lowers = np.quantile(boot_curves, q_lo, axis=0)
        uppers = np.quantile(boot_curves, q_hi, axis=0)
        return ConfidenceBand(
            confidence=confidence,
            days=day_tuple,
            mean=tuple(float(v) for v in means),
            lower=tuple(float(v) for v in lowers),
            upper=tuple(float(v) for v in uppers),
        )

    def forecast_clearance(
        self,
        *,
        threshold: float | None = None,
        confidence: float = 0.95,
    ) -> ClearanceForecast:
        """Project elapsed days and date to reach `threshold` with stability checks and CI."""
        if not (0.0 < confidence < 1.0):
            raise ValueError("confidence must be strictly between 0 and 1")
        target = (
            threshold
            if threshold is not None
            else (0.0 if self.family == "hinge-linear" else DEFAULT_CLEARANCE_THRESHOLD)
        )
        if self.family == "exp-decay" and target <= 0.0:
            raise ValueError("threshold must be strictly positive for exp-decay")
        if self.family == "hinge-linear" and target < 0.0:
            raise ValueError("threshold must be non-negative for hinge-linear")

        # 1. Incomplete recovery levelling off reliably at or above target threshold
        if _is_leveling_off(self.family, self.asymptote, self._boot_params, target):
            return ClearanceForecast(
                threshold=target,
                confidence=confidence,
                projected_days=None,
                projected_date=None,
                earliest_days=None,
                earliest_date=None,
                latest_days=None,
                latest_date=None,
                stability=ForecastStability(
                    status="leveling_off",
                    reason=f"leveling near {self.asymptote:.2f}",
                ),
            )

        proj_days = _clearance_days(
            family=self.family,
            turnaround_day=self.turnaround_day,
            peak_score=self.peak_score,
            decay_rate=self.decay_rate,
            threshold=target,
            asymptote=self.asymptote,
        )
        if proj_days is not None and abs(proj_days) > _MAX_FORECAST_DAYS:
            proj_days = None
        proj_date = _safe_add_days(self.origin, proj_days)

        # 2. Evaluate rolling-origin slip rate, 3-point holdout bias, and horizon stability
        stability = _assess_forecast_stability(
            self,
            threshold=target,
            projected_days=proj_days,
        )

        # Withhold bounded confidence intervals when stability checks flag an unreliable forecast
        if not stability.is_reliable:
            return ClearanceForecast(
                threshold=target,
                confidence=confidence,
                projected_days=proj_days if stability.status != "leveling_off" else None,
                projected_date=proj_date if stability.status != "leveling_off" else None,
                earliest_days=None,
                earliest_date=None,
                latest_days=None,
                latest_date=None,
                stability=stability,
            )

        earliest_days: float | None = None
        latest_days: float | None = None
        if self._boot_params:
            draws: list[float] = []
            for tp, yp, _b_pre, rate, asymp in self._boot_params:
                cd = _clearance_days(
                    family=self.family,
                    turnaround_day=tp,
                    peak_score=yp,
                    decay_rate=rate,
                    threshold=target,
                    asymptote=asymp,
                )
                if cd is None or not math.isfinite(cd) or cd > _MAX_FORECAST_DAYS:
                    draws.append(math.inf)
                else:
                    draws.append(cd)
            arr = np.asarray(draws, dtype=np.float64)
            q_lo = 0.5 * (1.0 - confidence)
            q_hi = 0.5 * (1.0 + confidence)
            early_q = _safe_quantile(arr, q_lo)
            late_q = _safe_quantile(arr, q_hi)
            if math.isfinite(early_q) and abs(early_q) <= _MAX_FORECAST_DAYS:
                earliest_days = early_q
            if math.isfinite(late_q) and abs(late_q) <= _MAX_FORECAST_DAYS:
                latest_days = late_q

        return ClearanceForecast(
            threshold=target,
            confidence=confidence,
            projected_days=proj_days,
            projected_date=proj_date,
            earliest_days=earliest_days,
            earliest_date=_safe_add_days(self.origin, earliest_days),
            latest_days=latest_days,
            latest_date=_safe_add_days(self.origin, latest_days),
            stability=stability,
        )


@dataclass(frozen=True)
class RecoveryAnalysis:
    """Unified output of recovery-curve modeling for CLI and timeline plotting."""

    model: TrendModel
    phase: RecoveryPhase
    origin: datetime
    n: int
    clearance_threshold: float
    gp: GaussianProcessTrend | None = None
    recovery: SegmentedRecoveryFit | None = None
    linear: LinearTrend | None = None
    bic_scores: dict[str, float] = field(default_factory=dict)


def _prepare_series(
    timestamps: Sequence[datetime],
    scores: Sequence[float],
    *,
    obs_counts: Sequence[int] | None = None,
    obs_std_devs: Sequence[float | None] | None = None,
    obs_confirmed: Sequence[bool] | None = None,
    trend_window_days: float | None = None,
) -> (
    tuple[
        datetime,
        list[datetime],
        NDArray[np.float64],
        NDArray[np.float64],
        list[int] | None,
        list[float | None] | None,
        list[bool] | None,
    ]
    | None
):
    if len(timestamps) != len(scores):
        raise ValueError("timestamps and scores must have equal length")
    if obs_counts is not None and len(obs_counts) != len(timestamps):
        raise ValueError("obs_counts must have the same length as timestamps")
    if obs_std_devs is not None and len(obs_std_devs) != len(timestamps):
        raise ValueError("obs_std_devs must have the same length as timestamps")
    if obs_confirmed is not None and len(obs_confirmed) != len(timestamps):
        raise ValueError("obs_confirmed must have the same length as timestamps")
    if trend_window_days is not None and trend_window_days <= 0.0:
        raise ValueError("trend_window_days must be positive")
    if len(timestamps) < 2:
        return None

    indices = sorted(range(len(timestamps)), key=lambda i: timestamps[i].timestamp())
    if trend_window_days is not None:
        latest_ts = timestamps[indices[-1]].timestamp()
        cutoff = latest_ts - trend_window_days * _SECONDS_PER_DAY
        indices = [i for i in indices if timestamps[i].timestamp() >= cutoff - 1e-6]

    if len(indices) < 2:
        return None

    ordered_ts = [timestamps[i] for i in indices]
    origin = ordered_ts[0]
    origin_sec = origin.timestamp()
    xs = np.asarray(
        [(t.timestamp() - origin_sec) / _SECONDS_PER_DAY for t in ordered_ts],
        dtype=np.float64,
    )
    ys = np.asarray([float(scores[i]) for i in indices], dtype=np.float64)
    if not np.all(np.isfinite(ys)):
        raise ValueError("scores must be finite")
    if float(xs[-1] - xs[0]) <= 1e-12:
        return None

    counts_out = [int(obs_counts[i]) for i in indices] if obs_counts is not None else None
    sds_out = [obs_std_devs[i] for i in indices] if obs_std_devs is not None else None
    confirmed_out = [bool(obs_confirmed[i]) for i in indices] if obs_confirmed is not None else None
    return origin, ordered_ts, xs, ys, counts_out, sds_out, confirmed_out


def _pooled_within_day_variance(
    obs_counts: Sequence[int] | None,
    obs_std_devs: Sequence[float | None] | None,
) -> float | None:
    if obs_counts is None or obs_std_devs is None:
        return None
    df_total = 0
    ss_total = 0.0
    for count, sd in zip(obs_counts, obs_std_devs, strict=True):
        if count >= 2 and sd is not None and math.isfinite(sd) and sd >= 0.0:
            df = count - 1
            df_total += df
            ss_total += df * (sd * sd)
    if df_total < 1:
        return None
    return ss_total / df_total


def _matern32_matrix(
    dist_mat: NDArray[np.float64],
    length_scale: float,
    signal_std: float,
) -> NDArray[np.float64]:
    scaled = (_SQRT3 / length_scale) * dist_mat
    return (signal_std**2) * (1.0 + scaled) * np.exp(-scaled)


def _gp_log_posterior(
    dist_mat: NDArray[np.float64],
    centered_y: NDArray[np.float64],
    within_var_diag: NDArray[np.float64],
    noise_var_mult: NDArray[np.float64],
    log_ell: float,
    log_sf: float,
    log_sn: float,
    *,
    prior_log_ell: float,
    prior_log_sf: float,
    prior_log_sn: float,
) -> float:
    ell = math.exp(log_ell)
    sf = math.exp(log_sf)
    sn = math.exp(log_sn)
    n = len(centered_y)
    k_mat = _matern32_matrix(dist_mat, ell, sf)
    k_mat[np.diag_indices(n)] += ((sn * sn) + within_var_diag) * noise_var_mult + 1e-8
    try:
        chol = np.linalg.cholesky(k_mat)
    except np.linalg.LinAlgError:
        return -math.inf
    v = np.linalg.solve(chol, centered_y)
    log_det = 2.0 * float(np.sum(np.log(np.diag(chol))))
    log_ml = -0.5 * (float(np.dot(v, v)) + log_det + n * math.log(2.0 * math.pi))

    # Weakly-informative log-normal priors keep small-n fits smooth and calibrated.
    log_prior = (
        -0.5 * ((log_ell - prior_log_ell) / 0.75) ** 2
        - 0.5 * ((log_sf - prior_log_sf) / 0.85) ** 2
        - 0.5 * ((log_sn - prior_log_sn) / 0.75) ** 2
    )
    return log_ml + log_prior


def fit_gp_trend(
    timestamps: Sequence[datetime],
    scores: Sequence[float],
    *,
    obs_counts: Sequence[int] | None = None,
    obs_std_devs: Sequence[float | None] | None = None,
    obs_confirmed: Sequence[bool] | None = None,
    unconfirmed_noise_scale: float = DEFAULT_UNCONFIRMED_NOISE_SCALE,
    trend_window_days: float | None = None,
    prior_mean: SegmentedRecoveryFit | None = None,
    prior_smooth_days: float = DEFAULT_GP_PRIOR_SMOOTH_DAYS,
) -> GaussianProcessTrend | None:
    """Fit a Matérn-3/2 Gaussian Process smoother to chronological `(timestamps, scores)`.

    When ``prior_mean`` is a hinged recovery fit and ``prior_smooth_days > 0``, the prior
    mean is rounded across the turnaround knot with a C-infinity softplus hinge of width
    ``prior_smooth_days`` so the posterior curve and CI bands stay smooth over the crest.

    When ``obs_confirmed`` is provided, observations marked ``False`` receive
    ``unconfirmed_noise_scale`` times larger observation noise std (variance scaled by
    ``unconfirmed_noise_scale ** 2``), down-weighting unconfirmed days without dropping them.
    """
    if not math.isfinite(prior_smooth_days) or prior_smooth_days < 0.0:
        raise ValueError("prior_smooth_days must be finite and non-negative")
    if not math.isfinite(unconfirmed_noise_scale) or unconfirmed_noise_scale < 1.0:
        raise ValueError("unconfirmed_noise_scale must be finite and >= 1.0")
    prepared = _prepare_series(
        timestamps,
        scores,
        obs_counts=obs_counts,
        obs_std_devs=obs_std_devs,
        obs_confirmed=obs_confirmed,
        trend_window_days=trend_window_days,
    )
    if prepared is None:
        return None
    origin, _ordered_ts, xs, ys, counts_sorted, sds_sorted, confirmed_sorted = prepared
    n = len(xs)
    mean_y = float(np.mean(ys))
    if prior_mean is not None:
        prior_obs = _eval_gp_prior_vec(xs, prior_mean, prior_smooth_days)
        centered_y = ys - prior_obs
    else:
        centered_y = ys - mean_y
    span = float(xs[-1] - xs[0])
    dist_mat = np.abs(xs[:, None] - xs[None, :])

    pooled_var = _pooled_within_day_variance(counts_sorted, sds_sorted)
    if pooled_var is not None and counts_sorted is not None:
        within_var_diag = np.asarray(
            [pooled_var / max(1, c) for c in counts_sorted],
            dtype=np.float64,
        )
        sn_min = 0.05
        prior_sn = max(0.10, 0.5 * math.sqrt(pooled_var))
    else:
        within_var_diag = np.zeros(n, dtype=np.float64)
        sn_min = 0.08
        prior_sn = 0.20

    if confirmed_sorted is not None:
        unconf_var_mult = unconfirmed_noise_scale * unconfirmed_noise_scale
        noise_var_mult = np.asarray(
            [1.0 if ok else unconf_var_mult for ok in confirmed_sorted],
            dtype=np.float64,
        )
    else:
        noise_var_mult = np.ones(n, dtype=np.float64)

    ell_min = 3.0
    ell_max = max(30.0, 3.0 * span)
    prior_ell = min(ell_max, max(6.0, 0.55 * span))

    res_std = float(np.std(centered_y, ddof=1)) if n >= 2 else 0.3
    sf_min = 0.10
    sf_max = 2.50
    prior_sf = min(sf_max, max(0.25 if prior_mean is not None else 0.35, res_std))
    sn_max = 1.50

    prior_log_ell = math.log(prior_ell)
    prior_log_sf = math.log(prior_sf)
    prior_log_sn = math.log(prior_sn)

    bounds = (
        (math.log(ell_min), math.log(ell_max)),
        (math.log(sf_min), math.log(sf_max)),
        (math.log(sn_min), math.log(sn_max)),
    )

    ell_grid = np.linspace(bounds[0][0], bounds[0][1], 7)
    sf_grid = np.linspace(bounds[1][0], bounds[1][1], 5)
    sn_grid = np.linspace(bounds[2][0], bounds[2][1], 6)

    best_params = [prior_log_ell, prior_log_sf, prior_log_sn]
    best_obj = -math.inf
    for le in ell_grid:
        for lsf in sf_grid:
            for lsn in sn_grid:
                obj = _gp_log_posterior(
                    dist_mat,
                    centered_y,
                    within_var_diag,
                    noise_var_mult,
                    float(le),
                    float(lsf),
                    float(lsn),
                    prior_log_ell=prior_log_ell,
                    prior_log_sf=prior_log_sf,
                    prior_log_sn=prior_log_sn,
                )
                if obj > best_obj:
                    best_obj = obj
                    best_params = [float(le), float(lsf), float(lsn)]

    # Deterministic coordinate pattern refinement around best grid point
    steps = [
        (bounds[0][1] - bounds[0][0]) / 12.0,
        (bounds[1][1] - bounds[1][0]) / 8.0,
        (bounds[2][1] - bounds[2][0]) / 10.0,
    ]
    for _ in range(18):
        improved = False
        for dim in range(3):
            lo_b, hi_b = bounds[dim]
            for direction in (-1.0, 1.0):
                cand = list(best_params)
                cand[dim] = min(hi_b, max(lo_b, best_params[dim] + direction * steps[dim]))
                obj = _gp_log_posterior(
                    dist_mat,
                    centered_y,
                    within_var_diag,
                    noise_var_mult,
                    cand[0],
                    cand[1],
                    cand[2],
                    prior_log_ell=prior_log_ell,
                    prior_log_sf=prior_log_sf,
                    prior_log_sn=prior_log_sn,
                )
                if obj > best_obj + 1e-9:
                    best_obj = obj
                    best_params = cand
                    improved = True
        if not improved:
            steps = [s * 0.5 for s in steps]
            if max(steps) < 1e-3:
                break

    ell = math.exp(best_params[0])
    sf = math.exp(best_params[1])
    sn = math.exp(best_params[2])

    k_mat = _matern32_matrix(dist_mat, ell, sf)
    k_mat[np.diag_indices(n)] += ((sn * sn) + within_var_diag) * noise_var_mult + 1e-8
    chol = np.linalg.cholesky(k_mat)
    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, centered_y))

    last_day = float(xs[-1])
    diff = last_day - xs
    dk = -(3.0 * (sf**2) / (ell**2)) * diff * np.exp(-(_SQRT3 / ell) * np.abs(diff))
    prior_deriv = (
        _eval_gp_prior_derivative(last_day, prior_mean, prior_smooth_days)
        if prior_mean is not None
        else 0.0
    )
    slope_mean = prior_deriv + float(np.dot(dk, alpha))
    v_dk = np.linalg.solve(chol, dk)
    prior_slope_var = 3.0 * (sf**2) / (ell**2)
    slope_var = max(0.0, prior_slope_var - float(np.dot(v_dk, v_dk)))

    return GaussianProcessTrend(
        origin=origin,
        n=n,
        mean_y=mean_y,
        length_scale=ell,
        signal_std=sf,
        noise_std=sn,
        last_day=last_day,
        local_slope_at_end=LocalSlope(rate_per_day=slope_mean, std_error=math.sqrt(slope_var)),
        prior_mean=prior_mean,
        prior_smooth_days=prior_smooth_days,
        _obs_days=xs,
        _chol=chol,
        _alpha=alpha,
    )


def _softplus_parts_scalar(dt: float, smooth_days: float) -> tuple[float, float]:
    """Return overflow-safe smooth ``(dt_pos, dt_neg)`` satisfying ``dt_pos + dt_neg == dt``."""
    z = dt / smooth_days
    if z >= 0.0:
        log_term = math.log1p(math.exp(-z))
        return smooth_days * (z + log_term), -smooth_days * log_term
    log_term = math.log1p(math.exp(z))
    return smooth_days * log_term, smooth_days * (z - log_term)


def _eval_gp_prior_scalar(
    day: float,
    prior_mean: SegmentedRecoveryFit,
    smooth_days: float,
) -> float:
    """Evaluate the GP prior mean at ``day`` with optional softplus smoothing at the turnaround."""
    if prior_mean.variant == "monotonic" or smooth_days <= 0.0:
        return prior_mean.predict(day)
    dt_pos, dt_neg = _softplus_parts_scalar(day - prior_mean.turnaround_day, smooth_days)
    if prior_mean.family == "exp-decay":
        return (
            prior_mean.asymptote
            + (prior_mean.peak_score - prior_mean.asymptote)
            * math.exp(-prior_mean.decay_rate * dt_pos)
            + prior_mean.pre_slope * dt_neg
        )
    return prior_mean.peak_score - prior_mean.decay_rate * dt_pos + prior_mean.pre_slope * dt_neg


def _eval_gp_prior_vec(
    days: NDArray[np.float64],
    prior_mean: SegmentedRecoveryFit,
    smooth_days: float,
) -> NDArray[np.float64]:
    """Vectorized evaluation of the GP prior mean with optional softplus turnaround smoothing."""
    if prior_mean.variant == "monotonic" or smooth_days <= 0.0:
        return _eval_recovery_vec(
            days,
            family=prior_mean.family,
            turnaround_day=prior_mean.turnaround_day,
            peak_score=prior_mean.peak_score,
            pre_slope=prior_mean.pre_slope,
            decay_rate=prior_mean.decay_rate,
            asymptote=prior_mean.asymptote,
        )
    z = (days - prior_mean.turnaround_day) / smooth_days
    dt_pos = smooth_days * np.logaddexp(0.0, z)
    dt_neg = -smooth_days * np.logaddexp(0.0, -z)
    if prior_mean.family == "exp-decay":
        return (
            prior_mean.asymptote
            + (prior_mean.peak_score - prior_mean.asymptote)
            * np.exp(-prior_mean.decay_rate * dt_pos)
            + prior_mean.pre_slope * dt_neg
        )
    return prior_mean.peak_score - prior_mean.decay_rate * dt_pos + prior_mean.pre_slope * dt_neg


def _eval_gp_prior_derivative(
    day: float,
    prior_mean: SegmentedRecoveryFit,
    smooth_days: float,
) -> float:
    """Analytical derivative d/dt of ``_eval_gp_prior_scalar`` at ``day``."""
    if prior_mean.variant == "monotonic" or smooth_days <= 0.0:
        return prior_mean.derivative(day)
    z = (day - prior_mean.turnaround_day) / smooth_days
    if z >= 0.0:
        ez_neg = math.exp(-z)
        sig_pos = 1.0 / (1.0 + ez_neg)
        sig_neg = ez_neg * sig_pos
        dt_pos = smooth_days * (z + math.log1p(ez_neg))
    else:
        ez_pos = math.exp(z)
        sig_neg = 1.0 / (1.0 + ez_pos)
        sig_pos = ez_pos * sig_neg
        dt_pos = smooth_days * math.log1p(ez_pos)
    if prior_mean.family == "exp-decay":
        return (
            -prior_mean.decay_rate
            * (prior_mean.peak_score - prior_mean.asymptote)
            * math.exp(-prior_mean.decay_rate * dt_pos)
            * sig_pos
            + prior_mean.pre_slope * sig_neg
        )
    return -prior_mean.decay_rate * sig_pos + prior_mean.pre_slope * sig_neg


def _eval_recovery_scalar(
    day: float,
    *,
    family: RecoveryFamily,
    turnaround_day: float,
    peak_score: float,
    pre_slope: float,
    decay_rate: float,
    asymptote: float = 0.0,
) -> float:
    dt = day - turnaround_day
    if dt <= 0.0:
        return peak_score + pre_slope * dt
    if family == "exp-decay":
        return asymptote + (peak_score - asymptote) * math.exp(-decay_rate * dt)
    return peak_score - decay_rate * dt


def _eval_recovery_vec(
    days: NDArray[np.float64],
    *,
    family: RecoveryFamily,
    turnaround_day: float,
    peak_score: float,
    pre_slope: float,
    decay_rate: float,
    asymptote: float = 0.0,
) -> NDArray[np.float64]:
    dt = days - turnaround_day
    pre_val = peak_score + pre_slope * dt
    post_dt = np.maximum(0.0, dt)
    if family == "exp-decay":
        post_val = asymptote + (peak_score - asymptote) * np.exp(-decay_rate * post_dt)
    else:
        post_val = peak_score - decay_rate * post_dt
    return np.where(dt <= 0.0, pre_val, post_val)


def _clearance_days(
    *,
    family: RecoveryFamily,
    turnaround_day: float,
    peak_score: float,
    decay_rate: float,
    threshold: float,
    asymptote: float = 0.0,
) -> float | None:
    if decay_rate <= 1e-12:
        return None
    if peak_score <= threshold:
        return turnaround_day
    if family == "exp-decay":
        if threshold <= 0.0 or peak_score <= asymptote + 1e-12 or asymptote >= threshold - 1e-12:
            return None
        return turnaround_day + math.log((peak_score - asymptote) / (threshold - asymptote)) / (
            decay_rate
        )
    return turnaround_day + (peak_score - threshold) / decay_rate


def _solve_exp_for_rate(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    turnaround_day: float,
    rate: float,
    *,
    allow_pre_ramp: bool,
    allow_asymptote: bool = False,
) -> tuple[float, float, float, float]:
    """Return (peak_score, pre_slope, asymptote, rss) for fixed `(turnaround_day, rate)`."""
    dt = xs - turnaround_day
    phi = np.where(dt <= 0.0, 1.0, np.exp(-rate * np.maximum(0.0, dt)))
    gamma = 1.0 - phi
    psi = np.where(dt < 0.0, dt, 0.0)
    has_psi = allow_pre_ramp and float(np.dot(psi, psi)) > 1e-12
    has_gamma = allow_asymptote and float(np.dot(gamma, gamma)) > 1e-12

    def _fit_zero_flat() -> tuple[float, float, float, float]:
        denom = float(np.dot(phi, phi))
        if denom <= 1e-15:
            return 0.0, 0.0, 0.0, float(np.dot(ys, ys))
        yp = max(1e-6, float(np.dot(phi, ys)) / denom)
        res = ys - yp * phi
        return yp, 0.0, 0.0, float(np.dot(res, res))

    best = _fit_zero_flat()

    def _try_subset(use_psi: bool, use_gamma: bool) -> None:
        nonlocal best
        cols = [phi]
        if use_psi:
            cols.append(psi)
        if use_gamma:
            cols.append(gamma)
        design = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(design, ys, rcond=None)
        yp = float(coef[0])
        idx = 1
        b_pre = float(coef[idx]) if use_psi else 0.0
        if use_psi:
            idx += 1
        asymp = float(coef[idx]) if use_gamma else 0.0
        if yp <= 1e-6 or b_pre < 0.0 or asymp < 0.0 or yp <= asymp + 1e-6:
            return
        pred = yp * phi + b_pre * psi + asymp * gamma
        res = ys - pred
        rss = float(np.dot(res, res))
        if rss < best[3]:
            best = (yp, b_pre, asymp, rss)

    if has_psi:
        _try_subset(True, False)
    if has_gamma:
        _try_subset(False, True)
    if has_psi and has_gamma:
        _try_subset(True, True)
    return best


def _fit_exp_at_knot(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    turnaround_day: float,
    *,
    allow_pre_ramp: bool,
    allow_asymptote: bool = False,
) -> tuple[float, float, float, float, float]:
    """Find optimal `(peak_score, pre_slope, rate, asymptote, rss)` at fixed `turnaround_day`."""
    log_lo = math.log(_MIN_EXP_RATE)
    log_hi = math.log(_MAX_EXP_RATE)
    grid = np.linspace(log_lo, log_hi, 48)

    best_idx = 0
    best_rss = math.inf
    for i, log_k in enumerate(grid):
        _, _, _, rss = _solve_exp_for_rate(
            xs,
            ys,
            turnaround_day,
            math.exp(float(log_k)),
            allow_pre_ramp=allow_pre_ramp,
            allow_asymptote=allow_asymptote,
        )
        if rss < best_rss:
            best_rss = rss
            best_idx = i

    # Golden-section search on bracket around best grid index
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])
    inv_phi = (math.sqrt(5.0) - 1.0) * 0.5
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc = _solve_exp_for_rate(
        xs,
        ys,
        turnaround_day,
        math.exp(c),
        allow_pre_ramp=allow_pre_ramp,
        allow_asymptote=allow_asymptote,
    )[3]
    fd = _solve_exp_for_rate(
        xs,
        ys,
        turnaround_day,
        math.exp(d),
        allow_pre_ramp=allow_pre_ramp,
        allow_asymptote=allow_asymptote,
    )[3]
    for _ in range(28):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - inv_phi * (hi - lo)
            fc = _solve_exp_for_rate(
                xs,
                ys,
                turnaround_day,
                math.exp(c),
                allow_pre_ramp=allow_pre_ramp,
                allow_asymptote=allow_asymptote,
            )[3]
        else:
            lo = c
            c = d
            fc = fd
            d = lo + inv_phi * (hi - lo)
            fd = _solve_exp_for_rate(
                xs,
                ys,
                turnaround_day,
                math.exp(d),
                allow_pre_ramp=allow_pre_ramp,
                allow_asymptote=allow_asymptote,
            )[3]

    best_rate = math.exp(0.5 * (lo + hi))
    yp, b_pre, asymp, rss = _solve_exp_for_rate(
        xs,
        ys,
        turnaround_day,
        best_rate,
        allow_pre_ramp=allow_pre_ramp,
        allow_asymptote=allow_asymptote,
    )
    return yp, b_pre, best_rate, asymp, rss


def _fit_hinge_linear_at_knot(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    turnaround_day: float,
    *,
    allow_pre_ramp: bool,
    allow_asymptote: bool = False,
) -> tuple[float, float, float, float, float]:
    """Find optimal `(peak_score, pre_slope, decline_rate, 0.0, rss)` with b_pre >= 0, r > 0."""
    del allow_asymptote
    dt = xs - turnaround_day
    post = -np.maximum(0.0, dt)
    pre = np.where(dt < 0.0, dt, 0.0)
    ones = np.ones_like(xs)

    def _fit_no_ramp() -> tuple[float, float, float, float, float]:
        design = np.column_stack((ones, post))
        coef, *_ = np.linalg.lstsq(design, ys, rcond=None)
        yp = float(coef[0])
        r = min(_MAX_LINEAR_DECLINE_RATE, max(_MIN_LINEAR_DECLINE_RATE, float(coef[1])))
        if r != float(coef[1]):
            yp = float(np.mean(ys - r * post))
        res = ys - (yp + r * post)
        return yp, 0.0, r, 0.0, float(np.dot(res, res))

    if not allow_pre_ramp or float(np.dot(pre, pre)) <= 1e-12:
        return _fit_no_ramp()

    design = np.column_stack((ones, pre, post))
    coef, *_ = np.linalg.lstsq(design, ys, rcond=None)
    yp = float(coef[0])
    b_pre = float(coef[1])
    r = float(coef[2])
    if b_pre < 0.0:
        return _fit_no_ramp()
    if r < _MIN_LINEAR_DECLINE_RATE or r > _MAX_LINEAR_DECLINE_RATE:
        r = min(_MAX_LINEAR_DECLINE_RATE, max(_MIN_LINEAR_DECLINE_RATE, r))
        adj_y = ys - r * post
        d2 = np.column_stack((ones, pre))
        c2, *_ = np.linalg.lstsq(d2, adj_y, rcond=None)
        if float(c2[1]) < 0.0:
            return _fit_no_ramp()
        yp = float(c2[0])
        b_pre = float(c2[1])
    res = ys - (yp + b_pre * pre + r * post)
    return yp, b_pre, r, 0.0, float(np.dot(res, res))


def _ols_slope(xs: NDArray[np.float64], ys: NDArray[np.float64]) -> float:
    mx = float(np.mean(xs))
    my = float(np.mean(ys))
    sxx = float(np.sum((xs - mx) ** 2))
    if sxx <= 1e-12:
        return 0.0
    return float(np.sum((xs - mx) * (ys - my))) / sxx


def _null_models_rss_bic(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
) -> tuple[float, float | None, float, float, float | None, float | None]:
    """Return `(rss_plateau, bic_plateau, slope_lin, rss_lin, bic_lin, bic_nondec_lin)`."""
    n = len(xs)
    mean_y = float(np.mean(ys))
    rss_plateau = float(np.sum((ys - mean_y) ** 2))
    bic_plateau = _bic(rss_plateau, n, k_params=2)

    slope = _ols_slope(xs, ys)
    intercept = mean_y - slope * float(np.mean(xs))
    rss_lin = float(np.sum((ys - (intercept + slope * xs)) ** 2))
    bic_lin = _bic(rss_lin, n, k_params=3)

    bic_nondec = bic_lin if slope >= 0.0 else _bic(rss_plateau, n, k_params=3)
    return rss_plateau, bic_plateau, slope, rss_lin, bic_lin, bic_nondec


def _bootstrap_recovery(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    *,
    family: RecoveryFamily,
    variant: RecoveryVariant,
    turnaround_day: float,
    peak_score: float,
    pre_slope: float,
    decay_rate: float,
    asymptote: float,
    k_structural: int,
) -> tuple[tuple[float, float, float, float, float], ...]:
    """Run deterministic residual bootstrap around the fitted recovery curve."""
    n = len(xs)
    y_hat = _eval_recovery_vec(
        xs,
        family=family,
        turnaround_day=turnaround_day,
        peak_score=peak_score,
        pre_slope=pre_slope,
        decay_rate=decay_rate,
        asymptote=asymptote,
    )
    residuals = ys - y_hat
    residuals = residuals - float(np.mean(residuals))
    scale = math.sqrt(n / max(1, n - k_structural))
    scaled_res = residuals * scale

    if float(np.max(np.abs(scaled_res))) <= 1e-10:
        return ((turnaround_day, peak_score, pre_slope, decay_rate, asymptote),) * 20

    rng = np.random.default_rng(_BOOT_SEED)
    allow_ramp = variant == "ramp_hinge"
    allow_asymp = family == "exp-decay" and asymptote > 0.0
    draws: list[tuple[float, float, float, float, float]] = []

    if family == "exp-decay" and not allow_asymp:
        log_grid = np.linspace(math.log(_MIN_EXP_RATE), math.log(_MAX_EXP_RATE), 56)
        rates = np.exp(log_grid)
        dt = xs - turnaround_day
        post_dt = np.maximum(0.0, dt)
        phi_mat = np.where(dt[None, :] <= 0.0, 1.0, np.exp(-rates[:, None] * post_dt[None, :]))
        psi = np.where(dt < 0.0, dt, 0.0)
        has_psi = allow_ramp and float(np.dot(psi, psi)) > 1e-12

        phi_phi = np.sum(phi_mat * phi_mat, axis=1)
        if has_psi:
            phi_psi = phi_mat @ psi
            psi_psi = float(np.dot(psi, psi))
            det = phi_phi * psi_psi - phi_psi * phi_psi

        for _ in range(_BOOT_DRAWS):
            idx = rng.integers(0, n, size=n)
            y_b = np.maximum(1e-4, y_hat + scaled_res[idx])
            b1 = phi_mat @ y_b
            yp_flat = np.maximum(1e-6, b1 / np.maximum(phi_phi, 1e-15))
            res_flat = y_b[None, :] - yp_flat[:, None] * phi_mat
            rss_flat = np.sum(res_flat * res_flat, axis=1)

            if has_psi:
                b2 = float(np.dot(psi, y_b))
                valid_det = det > 1e-12
                safe_det = np.where(valid_det, det, 1.0)
                yp_r = (psi_psi * b1 - phi_psi * b2) / safe_det
                bp_r = (-phi_psi * b1 + phi_phi * b2) / safe_det
                use_ramp = valid_det & (bp_r >= 0.0) & (yp_r > 1e-6)
                res_r = y_b[None, :] - (yp_r[:, None] * phi_mat + bp_r[:, None] * psi[None, :])
                rss_r = np.sum(res_r * res_r, axis=1)
                rss_all = np.where(use_ramp, rss_r, rss_flat)
                yp_all = np.where(use_ramp, yp_r, yp_flat)
                bp_all = np.where(use_ramp, bp_r, 0.0)
            else:
                rss_all = rss_flat
                yp_all = yp_flat
                bp_all = np.zeros_like(yp_flat)

            best_g = int(np.argmin(rss_all))
            draws.append(
                (
                    turnaround_day,
                    float(yp_all[best_g]),
                    float(bp_all[best_g]),
                    float(rates[best_g]),
                    0.0,
                )
            )
    elif family == "exp-decay":
        log_grid = np.linspace(math.log(_MIN_EXP_RATE), math.log(_MAX_EXP_RATE), 32)
        rates = np.exp(log_grid)
        for _ in range(_BOOT_DRAWS):
            idx = rng.integers(0, n, size=n)
            y_b = np.maximum(1e-4, y_hat + scaled_res[idx])
            best_b = (peak_score, pre_slope, decay_rate, asymptote, math.inf)
            for rate_val in rates:
                yp_b, bp_b, as_b, rss_b = _solve_exp_for_rate(
                    xs,
                    y_b,
                    turnaround_day,
                    float(rate_val),
                    allow_pre_ramp=allow_ramp,
                    allow_asymptote=True,
                )
                if rss_b < best_b[4]:
                    best_b = (yp_b, bp_b, float(rate_val), as_b, rss_b)
            draws.append((turnaround_day, best_b[0], best_b[1], best_b[2], best_b[3]))
    else:
        for _ in range(_BOOT_DRAWS):
            idx = rng.integers(0, n, size=n)
            y_b = y_hat + scaled_res[idx]
            yp_b, bp_b, r_b, _, _ = _fit_hinge_linear_at_knot(
                xs, y_b, turnaround_day, allow_pre_ramp=allow_ramp
            )
            draws.append((turnaround_day, yp_b, bp_b, r_b, 0.0))

    return tuple(draws)


def _is_rate_interior(family: RecoveryFamily, rate: float) -> bool:
    """Return True when `rate` sits strictly inside the search bounds (not pinned at an edge)."""
    if family == "exp-decay":
        return (
            _MIN_EXP_RATE * (1.0 + _RATE_EDGE_REL_TOL)
            < rate
            < _MAX_EXP_RATE * (1.0 - _RATE_EDGE_REL_TOL)
        )
    return (
        _MIN_LINEAR_DECLINE_RATE * (1.0 + _RATE_EDGE_REL_TOL)
        < rate
        < _MAX_LINEAR_DECLINE_RATE * (1.0 - _RATE_EDGE_REL_TOL)
    )


def _distinct_post_peak_days(
    ordered_dates: Sequence[date],
    knot_idx: int,
) -> int:
    knot_date = ordered_dates[knot_idx]
    return len({d for d in ordered_dates[knot_idx + 1 :] if d > knot_date})


def _distinct_post_peak_days_below_peak(
    ordered_dates: Sequence[date],
    ys: NDArray[np.float64],
    knot_idx: int,
    margin: float,
) -> int:
    knot_date = ordered_dates[knot_idx]
    knot_vals = [float(ys[j]) for j in range(len(ordered_dates)) if ordered_dates[j] == knot_date]
    obs_knot_level = sum(knot_vals) / len(knot_vals)
    day_means: dict[date, list[float]] = {}
    for j in range(knot_idx + 1, len(ordered_dates)):
        d = ordered_dates[j]
        if d > knot_date:
            day_means.setdefault(d, []).append(float(ys[j]))
    return sum(
        1 for vals in day_means.values() if (sum(vals) / len(vals)) <= obs_knot_level - margin
    )


@dataclass(frozen=True)
class _CandidateFit:
    variant: RecoveryVariant
    turnaround_day: float
    turnaround_idx: int
    peak_score: float
    pre_slope: float
    decay_rate: float
    asymptote: float
    rss: float
    k_params: int
    bic: float
    post_peak_days: int


def _select_recovery_candidate(
    ordered_ts: Sequence[datetime],
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    *,
    family: RecoveryFamily,
    min_post_peak: int,
    delta_bic: float,
) -> tuple[RecoveryPhase, _CandidateFit | None, dict[str, float], float, float]:
    """Core BIC candidate search (no bootstrap or backtest); used by main fit and backtesting."""
    n = len(xs)
    ordered_dates = [t.date() for t in ordered_ts]
    rss_plateau, bic_plateau, lin_slope, _rss_lin, bic_lin, bic_nondec = _null_models_rss_bic(
        xs, ys
    )
    bic_scores: dict[str, float] = {}
    if bic_plateau is not None:
        bic_scores["plateau"] = bic_plateau
    if bic_lin is not None:
        bic_scores["linear"] = bic_lin

    if bic_plateau is None:
        return "insufficient_data", None, bic_scores, rss_plateau, 0.0

    null_candidates = [v for v in (bic_plateau, bic_nondec) if v is not None]
    best_null_bic = min(null_candidates)

    candidates: list[_CandidateFit] = []
    fit_fn = _fit_exp_at_knot if family == "exp-decay" else _fit_hinge_linear_at_knot
    min_post_span = float(min_post_peak - 1) - 1e-6

    # 1. Monotonic recovery from day 0 (handles tracking that started after the peak)
    distinct_total = len(set(ordered_dates))
    post_from_start = _distinct_post_peak_days(ordered_dates, 0)
    if (
        n >= max(5, min_post_peak + 1)
        and distinct_total >= max(5, min_post_peak + 1)
        and post_from_start >= min_post_peak
        and float(xs[-1] - xs[0]) >= min_post_span
    ):
        yp0, _, rate0, _, rss0 = fit_fn(xs, ys, 0.0, allow_pre_ramp=False, allow_asymptote=False)
        bic0 = _bic(rss0, n, k_params=3)
        if bic0 is not None:
            bic_scores[f"{family}_monotonic"] = bic0
            candidates.append(
                _CandidateFit(
                    variant="monotonic",
                    turnaround_day=0.0,
                    turnaround_idx=0,
                    peak_score=yp0,
                    pre_slope=0.0,
                    decay_rate=rate0,
                    asymptote=0.0,
                    rss=rss0,
                    k_params=3,
                    bic=bic0,
                    post_peak_days=post_from_start,
                )
            )
        if family == "exp-decay":
            yp0f, _, rate0f, as0f, rss0f = _fit_exp_at_knot(
                xs, ys, 0.0, allow_pre_ramp=False, allow_asymptote=True
            )
            bic0f = _bic(rss0f, n, k_params=4)
            if bic0f is not None and as0f >= _MIN_ASYMPTOTE_FLOOR:
                bic_scores[f"{family}_monotonic_floor"] = bic0f
                candidates.append(
                    _CandidateFit(
                        variant="monotonic",
                        turnaround_day=0.0,
                        turnaround_idx=0,
                        peak_score=yp0f,
                        pre_slope=0.0,
                        decay_rate=rate0f,
                        asymptote=as0f,
                        rss=rss0f,
                        k_params=4,
                        bic=bic0f,
                        post_peak_days=post_from_start,
                    )
                )

    # 2. Hinge candidates at interior knots with >= min_post_peak distinct post-peak calendar days
    best_flat: _CandidateFit | None = None
    best_ramp: _CandidateFit | None = None
    best_flat_floor: _CandidateFit | None = None
    best_ramp_floor: _CandidateFit | None = None

    for idx in range(1, n - min_post_peak):
        tp = float(xs[idx])
        post_days = _distinct_post_peak_days(ordered_dates, idx)
        if post_days < min_post_peak or float(xs[-1] - tp) < min_post_span:
            continue

        # Flat-then-decay (K = 4)
        yp_f, _, rate_f, _, rss_f = fit_fn(xs, ys, tp, allow_pre_ramp=False, allow_asymptote=False)
        bic_f = _bic(rss_f, n, k_params=4)
        if bic_f is not None and (best_flat is None or bic_f < best_flat.bic):
            best_flat = _CandidateFit(
                variant="flat_hinge",
                turnaround_day=tp,
                turnaround_idx=idx,
                peak_score=yp_f,
                pre_slope=0.0,
                decay_rate=rate_f,
                asymptote=0.0,
                rss=rss_f,
                k_params=4,
                bic=bic_f,
                post_peak_days=post_days,
            )

        # Ramp-then-decay (K = 5)
        yp_r, bp_r, rate_r, _, rss_r = fit_fn(
            xs, ys, tp, allow_pre_ramp=True, allow_asymptote=False
        )
        bic_r = _bic(rss_r, n, k_params=5)
        if bic_r is not None and (best_ramp is None or bic_r < best_ramp.bic):
            best_ramp = _CandidateFit(
                variant="ramp_hinge",
                turnaround_day=tp,
                turnaround_idx=idx,
                peak_score=yp_r,
                pre_slope=bp_r,
                decay_rate=rate_r,
                asymptote=0.0,
                rss=rss_r,
                k_params=5,
                bic=bic_r,
                post_peak_days=post_days,
            )

        # Floor-asymptote candidates for exp-decay (capture incomplete recovery levelling off > 0)
        if family == "exp-decay":
            yp_ff, _, rate_ff, as_ff, rss_ff = _fit_exp_at_knot(
                xs, ys, tp, allow_pre_ramp=False, allow_asymptote=True
            )
            bic_ff = _bic(rss_ff, n, k_params=5)
            if (
                bic_ff is not None
                and as_ff >= _MIN_ASYMPTOTE_FLOOR
                and (best_flat_floor is None or bic_ff < best_flat_floor.bic)
            ):
                best_flat_floor = _CandidateFit(
                    variant="flat_hinge",
                    turnaround_day=tp,
                    turnaround_idx=idx,
                    peak_score=yp_ff,
                    pre_slope=0.0,
                    decay_rate=rate_ff,
                    asymptote=as_ff,
                    rss=rss_ff,
                    k_params=5,
                    bic=bic_ff,
                    post_peak_days=post_days,
                )

            yp_rf, bp_rf, rate_rf, as_rf, rss_rf = _fit_exp_at_knot(
                xs, ys, tp, allow_pre_ramp=True, allow_asymptote=True
            )
            bic_rf = _bic(rss_rf, n, k_params=6)
            if (
                bic_rf is not None
                and as_rf >= _MIN_ASYMPTOTE_FLOOR
                and (best_ramp_floor is None or bic_rf < best_ramp_floor.bic)
            ):
                best_ramp_floor = _CandidateFit(
                    variant="ramp_hinge",
                    turnaround_day=tp,
                    turnaround_idx=idx,
                    peak_score=yp_rf,
                    pre_slope=bp_rf,
                    decay_rate=rate_rf,
                    asymptote=as_rf,
                    rss=rss_rf,
                    k_params=6,
                    bic=bic_rf,
                    post_peak_days=post_days,
                )

    for label, best_cand in (
        (f"{family}_flat_hinge", best_flat),
        (f"{family}_ramp_hinge", best_ramp),
        (f"{family}_flat_hinge_floor", best_flat_floor),
        (f"{family}_ramp_hinge_floor", best_ramp_floor),
    ):
        if best_cand is not None:
            bic_scores[label] = best_cand.bic
            candidates.append(best_cand)

    # First check whether the overall lowest-BIC candidate is pinned at a rate boundary
    # (e.g. a step change hitting half-life = 0.5d): if so, do not fall back to a much worse
    # smooth curve that misrepresents a discontinuity as gradual recovery.
    if candidates:
        overall_best = min(candidates, key=lambda c: c.bic)
        if (best_null_bic - overall_best.bic) >= delta_bic and not _is_rate_interior(
            family, overall_best.decay_rate
        ):
            if bic_lin is not None and (bic_plateau - bic_lin) >= delta_bic and lin_slope > 0.0:
                return "worsening", None, bic_scores, rss_plateau, best_null_bic
            return "plateau", None, bic_scores, rss_plateau, best_null_bic

    # Filter candidates through statistical guardrails
    valid_candidates: list[_CandidateFit] = []
    for cand in candidates:
        delta_vs_null = best_null_bic - cand.bic
        if delta_vs_null < delta_bic:
            continue
        if not _is_rate_interior(family, cand.decay_rate):
            continue

        post_mask = xs >= cand.turnaround_day - 1e-9
        if _ols_slope(xs[post_mask], ys[post_mask]) >= 0.0:
            continue

        df = max(1, n - (cand.k_params - 1))
        sigma_hat = math.sqrt(max(0.0, cand.rss) / df)
        y_end_hat = _eval_recovery_scalar(
            float(xs[-1]),
            family=family,
            turnaround_day=cand.turnaround_day,
            peak_score=cand.peak_score,
            pre_slope=cand.pre_slope,
            decay_rate=cand.decay_rate,
            asymptote=cand.asymptote,
        )
        drop = cand.peak_score - y_end_hat
        if drop < max(0.20, 1.5 * sigma_hat):
            continue

        # Require at least 2 distinct post-peak calendar days meaningfully below the observed
        # turnaround-day level so a single afternoon of shots cannot fake a multi-day decline.
        if (
            _distinct_post_peak_days_below_peak(
                ordered_dates, ys, cand.turnaround_idx, max(0.10, 0.5 * sigma_hat)
            )
            < 2
        ):
            continue

        valid_candidates.append(cand)

    if not valid_candidates:
        if bic_lin is not None and (bic_plateau - bic_lin) >= delta_bic and lin_slope > 0.0:
            return "worsening", None, bic_scores, rss_plateau, best_null_bic
        return "plateau", None, bic_scores, rss_plateau, best_null_bic

    winner = min(valid_candidates, key=lambda c: c.bic)
    return "recovering", winner, bic_scores, rss_plateau, best_null_bic


def _compute_rolling_backtest(
    ordered_ts: Sequence[datetime],
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    *,
    family: RecoveryFamily,
    turnaround_day: float,
    threshold: float,
    min_post_peak: int = DEFAULT_MIN_POST_PEAK,
    delta_bic: float = DEFAULT_DELTA_BIC,
) -> tuple[float | None, tuple[tuple[datetime, float], ...], bool]:
    """Run rolling-origin cutoffs and a 3-point holdout bias check on the active recovery fit.

    Returns `(slip_rate_per_day, cutoff_projections, held_out_all_positive)`.
    """
    n = len(xs)
    origin_ts = ordered_ts[0]
    distinct_days = sorted({t.date() for t in ordered_ts})
    post_days = [
        d
        for d in distinct_days
        if any(
            t.date() == d and float(x) > turnaround_day + 1e-9
            for t, x in zip(ordered_ts, xs, strict=True)
        )
    ]
    if len(post_days) < DEFAULT_MIN_STABLE_POST_PEAK_DAYS:
        return None, (), False

    # Rolling cutoffs over up to the last _MAX_ROLLING_CUTOFFS distinct post-peak days
    max_cutoffs = min(_MAX_ROLLING_CUTOFFS, len(post_days) - min_post_peak + 1)
    target_days = post_days[-max_cutoffs:]
    cutoff_xs: list[float] = []
    cutoff_projs: list[float] = []
    cutoff_pairs: list[tuple[datetime, float]] = []

    for cut_date in target_days:
        cut_end = max(i for i, t in enumerate(ordered_ts) if t.date() <= cut_date) + 1
        sub_ts = ordered_ts[:cut_end]
        sub_xs = xs[:cut_end]
        sub_ys = ys[:cut_end]
        phase_sub, cand_sub, _, _, _ = _select_recovery_candidate(
            sub_ts,
            sub_xs,
            sub_ys,
            family=family,
            min_post_peak=min_post_peak,
            delta_bic=delta_bic,
        )
        if phase_sub != "recovering" or cand_sub is None:
            continue
        cd = _clearance_days(
            family=family,
            turnaround_day=cand_sub.turnaround_day,
            peak_score=cand_sub.peak_score,
            decay_rate=cand_sub.decay_rate,
            threshold=threshold,
            asymptote=cand_sub.asymptote,
        )
        if cd is not None and math.isfinite(cd) and abs(cd) <= _MAX_FORECAST_DAYS:
            c_day = float(sub_xs[-1])
            cutoff_xs.append(c_day)
            cutoff_projs.append(cd)
            c_dt = _safe_add_days(origin_ts, c_day) or sub_ts[-1]
            cutoff_pairs.append((c_dt, cd))

    slip_rate: float | None = None
    if len(cutoff_xs) >= 3:
        slip_rate = _ols_slope(
            np.asarray(cutoff_xs, dtype=np.float64),
            np.asarray(cutoff_projs, dtype=np.float64),
        )

    # Held-out residual sign check: refit without the last _HOLDOUT_POINTS distinct days
    held_out_all_positive = False
    if len(post_days) >= min_post_peak + _HOLDOUT_POINTS:
        holdout_cutoff_date = post_days[-(_HOLDOUT_POINTS + 1)]
        train_end = max(i for i, t in enumerate(ordered_ts) if t.date() <= holdout_cutoff_date) + 1
        if 2 <= train_end <= n - _HOLDOUT_POINTS:
            phase_h, cand_h, _, _, _ = _select_recovery_candidate(
                ordered_ts[:train_end],
                xs[:train_end],
                ys[:train_end],
                family=family,
                min_post_peak=min_post_peak,
                delta_bic=delta_bic,
            )
            if phase_h == "recovering" and cand_h is not None:
                test_xs = xs[train_end:]
                test_ys = ys[train_end:]
                preds = _eval_recovery_vec(
                    test_xs,
                    family=family,
                    turnaround_day=cand_h.turnaround_day,
                    peak_score=cand_h.peak_score,
                    pre_slope=cand_h.pre_slope,
                    decay_rate=cand_h.decay_rate,
                    asymptote=cand_h.asymptote,
                )
                residuals = test_ys - preds
                df_h = max(1, train_end - (cand_h.k_params - 1))
                sigma_h = math.sqrt(max(0.0, cand_h.rss) / df_h)
                if bool(np.all(residuals > 0.02)) and float(np.mean(residuals)) >= max(
                    0.12, 0.85 * sigma_h
                ):
                    held_out_all_positive = True

    return slip_rate, tuple(cutoff_pairs), held_out_all_positive


def _is_leveling_off(
    family: RecoveryFamily,
    asymptote: float,
    boot_params: Sequence[tuple[float, float, float, float, float]],
    threshold: float,
) -> bool:
    """Return True when an exp-decay floor is reliably at or above `threshold`.

    Uses the 1-sigma (`DEFAULT_FLOOR_CI_QUANTILE = 0.16`) lower bootstrap quantile of the
    asymptote draws when available so noisy borderline floor estimates do not falsely flag
    genuine recoveries as leveling off.
    """
    if family != "exp-decay" or asymptote < threshold - 1e-9:
        return False
    if not boot_params:
        return True
    c_draws = np.asarray([p[4] for p in boot_params], dtype=np.float64)
    c_lower = float(np.quantile(c_draws, DEFAULT_FLOOR_CI_QUANTILE))
    return c_lower >= threshold - 1e-9


def _assess_forecast_stability(
    fit: SegmentedRecoveryFit,
    *,
    threshold: float,
    projected_days: float | None,
) -> ForecastStability:
    """Classify clearance forecast reliability from asymptote, post-peak span, slip, and horizon."""
    if _is_leveling_off(fit.family, fit.asymptote, fit._boot_params, threshold):
        return ForecastStability(
            status="leveling_off",
            reason=f"leveling near {fit.asymptote:.2f}",
        )

    if fit.post_peak_count < DEFAULT_MIN_STABLE_POST_PEAK_DAYS:
        return ForecastStability(
            status="provisional",
            reason=f"only {fit.post_peak_count} post-turnaround days",
        )

    slip_rate: float | None = fit.slip_rate_per_day
    cutoff_pairs: tuple[tuple[datetime, float], ...] = fit._backtest_cutoff_projections
    held_out_all_pos = fit._backtest_held_out_all_positive
    cache_hit = fit._backtest_threshold is not None and math.isclose(
        fit._backtest_threshold, threshold, rel_tol=0.0, abs_tol=1e-9
    )
    if not cache_hit and fit._obs_timestamps and len(fit._obs_days) == len(fit._obs_scores):
        slip_rate, cutoff_pairs, held_out_all_pos = _compute_rolling_backtest(
            fit._obs_timestamps,
            np.asarray(fit._obs_days, dtype=np.float64),
            np.asarray(fit._obs_scores, dtype=np.float64),
            family=fit.family,
            turnaround_day=fit.turnaround_day,
            threshold=threshold,
            min_post_peak=fit._min_post_peak,
            delta_bic=fit._delta_bic,
        )

    if slip_rate is not None and slip_rate >= DEFAULT_SLIP_THRESHOLD:
        return ForecastStability(
            status="slipping",
            slip_rate_per_day=slip_rate,
            cutoff_count=len(cutoff_pairs),
            cutoff_projections=cutoff_pairs,
            held_out_all_positive=held_out_all_pos,
            reason=f"slipping {slip_rate:+.1f}d/d",
        )

    if held_out_all_pos and (slip_rate is None or slip_rate >= DEFAULT_HOLDOUT_MIN_SLIP):
        return ForecastStability(
            status="slipping",
            slip_rate_per_day=slip_rate,
            cutoff_count=len(cutoff_pairs),
            cutoff_projections=cutoff_pairs,
            held_out_all_positive=True,
            reason="recent points above forecast",
        )

    if projected_days is None and fit.family == "exp-decay" and fit.asymptote >= threshold - 1e-9:
        return ForecastStability(
            status="provisional",
            slip_rate_per_day=slip_rate,
            cutoff_count=len(cutoff_pairs),
            cutoff_projections=cutoff_pairs,
            held_out_all_positive=held_out_all_pos,
            reason=f"uncertain floor ~{fit.asymptote:.2f}",
        )

    post_span = max(1.0, fit.last_day - fit.turnaround_day)
    if (
        projected_days is not None
        and (projected_days - fit.last_day) > DEFAULT_MAX_EXTRAPOLATION_RATIO * post_span
    ):
        return ForecastStability(
            status="extrapolated_far",
            slip_rate_per_day=slip_rate,
            cutoff_count=len(cutoff_pairs),
            cutoff_projections=cutoff_pairs,
            held_out_all_positive=held_out_all_pos,
            reason=">2x observed recovery span",
        )

    return ForecastStability(
        status="stable",
        slip_rate_per_day=slip_rate,
        cutoff_count=len(cutoff_pairs),
        cutoff_projections=cutoff_pairs,
        held_out_all_positive=held_out_all_pos,
    )


def fit_segmented_recovery(
    timestamps: Sequence[datetime],
    scores: Sequence[float],
    *,
    family: RecoveryFamily = "exp-decay",
    min_post_peak: int = DEFAULT_MIN_POST_PEAK,
    delta_bic: float = DEFAULT_DELTA_BIC,
    trend_window_days: float | None = None,
    clearance_threshold: float = DEFAULT_CLEARANCE_THRESHOLD,
) -> tuple[RecoveryPhase, SegmentedRecoveryFit | None, dict[str, float]]:
    """Run BIC-gated recovery regime detection and segmented recovery fitting.

    Returns `(phase, fit_or_none, bic_scores)`. Only returns a `SegmentedRecoveryFit`
    (and `phase == "recovering"`) when a multi-day downslope clears BIC dominance,
    distinct post-peak calendar days, interior rate bounds, and meaningful drop guardrails.
    """
    if min_post_peak < 2:
        raise ValueError("min_post_peak must be >= 2")
    if delta_bic < 0.0:
        raise ValueError("delta_bic must be non-negative")

    prepared = _prepare_series(timestamps, scores, trend_window_days=trend_window_days)
    if prepared is None:
        return "insufficient_data", None, {}
    origin, ordered_ts, xs, ys, _, _, _ = prepared
    n = len(xs)

    phase, winner, bic_scores, rss_plateau, best_null_bic = _select_recovery_candidate(
        ordered_ts,
        xs,
        ys,
        family=family,
        min_post_peak=min_post_peak,
        delta_bic=delta_bic,
    )
    if phase != "recovering" or winner is None:
        return phase, None, bic_scores

    df_win = max(1, n - (winner.k_params - 1))
    res_std = math.sqrt(max(0.0, winner.rss) / df_win)
    r_squared = (
        max(0.0, min(1.0, 1.0 - winner.rss / rss_plateau))
        if rss_plateau > 1e-12
        else (1.0 if winner.rss <= 1e-12 else 0.0)
    )

    boot_params = _bootstrap_recovery(
        xs,
        ys,
        family=family,
        variant=winner.variant,
        turnaround_day=winner.turnaround_day,
        peak_score=winner.peak_score,
        pre_slope=winner.pre_slope,
        decay_rate=winner.decay_rate,
        asymptote=winner.asymptote,
        k_structural=winner.k_params - 1,
    )

    half_life_days: float | None = None
    half_life_ci: tuple[float | None, float | None] = (None, None)
    if family == "exp-decay":
        half_life_days = math.log(2.0) / winner.decay_rate
        if boot_params:
            hl_draws = np.asarray(
                [
                    math.log(2.0) / rate
                    if rate > _MIN_EXP_RATE * (1.0 + _RATE_EDGE_REL_TOL)
                    else math.inf
                    for _, _, _, rate, _ in boot_params
                ],
                dtype=np.float64,
            )
            hl_lo = _safe_quantile(hl_draws, 0.025)
            hl_hi = _safe_quantile(hl_draws, 0.975)
            half_life_ci = (
                hl_lo if math.isfinite(hl_lo) else None,
                hl_hi if math.isfinite(hl_hi) else None,
            )

    target = 0.0 if family == "hinge-linear" else clearance_threshold
    slip_rate: float | None = None
    backtest_threshold: float | None = None
    backtest_cutoffs: tuple[tuple[datetime, float], ...] = ()
    backtest_held_out_all_pos = False
    if winner.post_peak_days >= DEFAULT_MIN_STABLE_POST_PEAK_DAYS and not _is_leveling_off(
        family, winner.asymptote, boot_params, target
    ):
        slip_rate, backtest_cutoffs, backtest_held_out_all_pos = _compute_rolling_backtest(
            ordered_ts,
            xs,
            ys,
            family=family,
            turnaround_day=winner.turnaround_day,
            threshold=target,
            min_post_peak=min_post_peak,
            delta_bic=delta_bic,
        )
        backtest_threshold = target

    turnaround_date = _safe_add_days(origin, winner.turnaround_day) or origin
    fit = SegmentedRecoveryFit(
        family=family,
        variant=winner.variant,
        origin=origin,
        n=n,
        turnaround_day=winner.turnaround_day,
        turnaround_date=turnaround_date,
        peak_score=winner.peak_score,
        pre_slope=winner.pre_slope,
        decay_rate=winner.decay_rate,
        half_life_days=half_life_days,
        half_life_ci=half_life_ci,
        r_squared=r_squared,
        residual_std=res_std,
        bic=winner.bic,
        delta_bic_vs_null=best_null_bic - winner.bic,
        post_peak_count=winner.post_peak_days,
        asymptote=winner.asymptote,
        last_day=float(xs[-1]),
        slip_rate_per_day=slip_rate,
        _boot_params=boot_params,
        _obs_timestamps=tuple(ordered_ts),
        _obs_days=tuple(float(v) for v in xs),
        _obs_scores=tuple(float(v) for v in ys),
        _min_post_peak=min_post_peak,
        _delta_bic=delta_bic,
        _backtest_threshold=backtest_threshold,
        _backtest_cutoff_projections=backtest_cutoffs,
        _backtest_held_out_all_positive=backtest_held_out_all_pos,
    )
    return "recovering", fit, bic_scores


def fit_recovery_analysis(
    timestamps: Sequence[datetime],
    scores: Sequence[float],
    *,
    model: TrendModel = "auto",
    clearance_threshold: float = DEFAULT_CLEARANCE_THRESHOLD,
    obs_counts: Sequence[int] | None = None,
    obs_std_devs: Sequence[float | None] | None = None,
    obs_confirmed: Sequence[bool] | None = None,
    unconfirmed_noise_scale: float = DEFAULT_UNCONFIRMED_NOISE_SCALE,
    trend_window_days: float | None = None,
    min_post_peak: int = DEFAULT_MIN_POST_PEAK,
    delta_bic: float = DEFAULT_DELTA_BIC,
) -> RecoveryAnalysis | None:
    """Fit the requested recovery / trend model to chronological `(timestamps, scores)`.

    Note: ``obs_confirmed`` and ``unconfirmed_noise_scale`` down-weight unconfirmed days in
    the GP smoother (``model='gp'`` and the GP layer of ``model='auto'``). The BIC-gated
    segmented recovery fit (phase, turnaround, and clearance projection) currently weights
    all daily points equally.
    """
    if model not in ("linear", "auto", "gp", "exp-decay", "hinge-linear"):
        raise ValueError(f"Unsupported trend model: {model!r}")
    if not (0.0 < clearance_threshold < 4.0):
        raise ValueError("clearance_threshold must be strictly between 0 and 4")

    prepared = _prepare_series(
        timestamps,
        scores,
        obs_counts=obs_counts,
        obs_std_devs=obs_std_devs,
        obs_confirmed=obs_confirmed,
        trend_window_days=trend_window_days,
    )
    if prepared is None:
        return None
    origin, _ordered_ts, xs, _ys, _, _, _ = prepared
    n = len(xs)

    linear_fit = fit_linear_trend(timestamps, scores, trend_window_days=trend_window_days)

    if model == "linear":
        if linear_fit is None:
            return None
        phase: RecoveryPhase = (
            "insufficient_data"
            if n < 3
            else ("recovering" if linear_fit.slope < 0.0 else "worsening")
        )
        return RecoveryAnalysis(
            model="linear",
            phase=phase,
            origin=linear_fit.origin,
            n=linear_fit.n,
            clearance_threshold=0.0,
            linear=linear_fit,
        )

    if model == "gp":
        gp_fit = fit_gp_trend(
            timestamps,
            scores,
            obs_counts=obs_counts,
            obs_std_devs=obs_std_devs,
            obs_confirmed=obs_confirmed,
            unconfirmed_noise_scale=unconfirmed_noise_scale,
            trend_window_days=trend_window_days,
        )
        phase_gp, _, bic_scores = fit_segmented_recovery(
            timestamps,
            scores,
            family="exp-decay",
            min_post_peak=min_post_peak,
            delta_bic=delta_bic,
            trend_window_days=trend_window_days,
            clearance_threshold=clearance_threshold,
        )
        return RecoveryAnalysis(
            model="gp",
            phase=phase_gp,
            origin=origin,
            n=n,
            clearance_threshold=clearance_threshold,
            gp=gp_fit,
            linear=linear_fit,
            bic_scores=bic_scores,
        )

    family: RecoveryFamily = "hinge-linear" if model == "hinge-linear" else "exp-decay"
    phase_rec, rec_fit, bic_scores = fit_segmented_recovery(
        timestamps,
        scores,
        family=family,
        min_post_peak=min_post_peak,
        delta_bic=delta_bic,
        trend_window_days=trend_window_days,
        clearance_threshold=clearance_threshold,
    )

    gp_auto: GaussianProcessTrend | None = None
    if model == "auto":
        gp_auto = fit_gp_trend(
            timestamps,
            scores,
            obs_counts=obs_counts,
            obs_std_devs=obs_std_devs,
            obs_confirmed=obs_confirmed,
            unconfirmed_noise_scale=unconfirmed_noise_scale,
            trend_window_days=trend_window_days,
            prior_mean=rec_fit,
        )

    target = 0.0 if family == "hinge-linear" else clearance_threshold
    return RecoveryAnalysis(
        model=model,
        phase=phase_rec,
        origin=origin,
        n=n,
        clearance_threshold=target,
        gp=gp_auto,
        recovery=rec_fit,
        linear=linear_fit,
        bic_scores=bic_scores,
    )

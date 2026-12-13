"""Nonlinear recovery curve modeling: Matérn-3/2 GP smoother and BIC-gated segmented recovery."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from eye_duction.trend import ConfidenceBand, LinearTrend, fit_linear_trend

TrendModel = Literal["linear", "auto", "gp", "exp-decay", "hinge-linear"]
RecoveryPhase = Literal["insufficient_data", "plateau", "worsening", "recovering"]
RecoveryFamily = Literal["exp-decay", "hinge-linear"]
RecoveryVariant = Literal["monotonic", "flat_hinge", "ramp_hinge"]

DEFAULT_CLEARANCE_THRESHOLD = 0.2
DEFAULT_MIN_POST_PEAK = 3
DEFAULT_DELTA_BIC = 4.0

_SECONDS_PER_DAY = 86_400.0
_MAX_FORECAST_DAYS = 36_500.0
_MIN_HALF_LIFE_DAYS = 0.5
_MAX_HALF_LIFE_DAYS = 365.0
_MIN_EXP_RATE = math.log(2.0) / _MAX_HALF_LIFE_DAYS
_MAX_EXP_RATE = math.log(2.0) / _MIN_HALF_LIFE_DAYS
_MIN_LINEAR_DECLINE_RATE = 1e-4
_MAX_LINEAR_DECLINE_RATE = 10.0
_SQRT3 = math.sqrt(3.0)
_SQRT2 = math.sqrt(2.0)
_BOOT_DRAWS = 300
_BOOT_SEED = 20261212
_RSS_FLOOR = 1e-12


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
            return self.prior_mean.predict(day)
        return self.mean_y

    def _prior_vec(self, grid: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.prior_mean is not None:
            return _eval_recovery_vec(
                grid,
                family=self.prior_mean.family,
                turnaround_day=self.prior_mean.turnaround_day,
                peak_score=self.prior_mean.peak_score,
                pre_slope=self.prior_mean.pre_slope,
                decay_rate=self.prior_mean.decay_rate,
            )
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
    """BIC-gated segmented recovery fit (exponential decay or hinge-linear)."""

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
    post_peak_count: int
    _boot_params: tuple[tuple[float, float, float, float], ...] = field(repr=False, compare=False)

    def predict(self, day: float) -> float:
        """Evaluate the segmented recovery curve at elapsed `day` since `origin`."""
        return _eval_recovery_scalar(
            day,
            family=self.family,
            turnaround_day=self.turnaround_day,
            peak_score=self.peak_score,
            pre_slope=self.pre_slope,
            decay_rate=self.decay_rate,
        )

    def derivative(self, day: float) -> float:
        """Evaluate the analytical slope d/dt of the recovery curve at elapsed `day`."""
        dt = day - self.turnaround_day
        if dt < 0.0:
            return self.pre_slope
        if self.family == "exp-decay":
            return -self.decay_rate * self.peak_score * math.exp(-self.decay_rate * dt)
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
        )
        boot_curves = np.empty((len(self._boot_params), len(day_tuple)), dtype=np.float64)
        for idx, (tp, yp, b_pre, rate) in enumerate(self._boot_params):
            boot_curves[idx] = _eval_recovery_vec(
                grid,
                family=self.family,
                turnaround_day=tp,
                peak_score=yp,
                pre_slope=b_pre,
                decay_rate=rate,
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
        """Project elapsed days and date to reach `threshold` with bootstrap CI."""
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

        proj_days = _clearance_days(
            family=self.family,
            turnaround_day=self.turnaround_day,
            peak_score=self.peak_score,
            decay_rate=self.decay_rate,
            threshold=target,
        )
        if proj_days is not None and abs(proj_days) > _MAX_FORECAST_DAYS:
            proj_days = None
        proj_date = _safe_add_days(self.origin, proj_days)

        earliest_days: float | None = None
        latest_days: float | None = None
        if self._boot_params:
            draws: list[float] = []
            for tp, yp, _b_pre, rate in self._boot_params:
                cd = _clearance_days(
                    family=self.family,
                    turnaround_day=tp,
                    peak_score=yp,
                    decay_rate=rate,
                    threshold=target,
                )
                if cd is None or not math.isfinite(cd) or cd > _MAX_FORECAST_DAYS:
                    draws.append(math.inf)
                else:
                    draws.append(cd)
            arr = np.asarray(draws, dtype=np.float64)
            q_lo = 0.5 * (1.0 - confidence)
            q_hi = 0.5 * (1.0 + confidence)
            early_q = float(np.quantile(arr, q_lo))
            late_q = float(np.quantile(arr, q_hi))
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
    trend_window_days: float | None = None,
) -> (
    tuple[
        datetime,
        NDArray[np.float64],
        NDArray[np.float64],
        list[int] | None,
        list[float | None] | None,
    ]
    | None
):
    if len(timestamps) != len(scores):
        raise ValueError("timestamps and scores must have equal length")
    if obs_counts is not None and len(obs_counts) != len(timestamps):
        raise ValueError("obs_counts must have the same length as timestamps")
    if obs_std_devs is not None and len(obs_std_devs) != len(timestamps):
        raise ValueError("obs_std_devs must have the same length as timestamps")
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

    origin = timestamps[indices[0]]
    origin_sec = origin.timestamp()
    xs = np.asarray(
        [(timestamps[i].timestamp() - origin_sec) / _SECONDS_PER_DAY for i in indices],
        dtype=np.float64,
    )
    ys = np.asarray([float(scores[i]) for i in indices], dtype=np.float64)
    if not np.all(np.isfinite(ys)):
        raise ValueError("scores must be finite")
    if float(xs[-1] - xs[0]) <= 1e-12:
        return None

    counts_out = [int(obs_counts[i]) for i in indices] if obs_counts is not None else None
    sds_out = [obs_std_devs[i] for i in indices] if obs_std_devs is not None else None
    return origin, xs, ys, counts_out, sds_out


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
    k_mat[np.diag_indices(n)] += (sn * sn) + within_var_diag + 1e-8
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
    trend_window_days: float | None = None,
    prior_mean: SegmentedRecoveryFit | None = None,
) -> GaussianProcessTrend | None:
    """Fit a Matérn-3/2 Gaussian Process smoother to chronological `(timestamps, scores)`.

    Uses weakly-informative MAP Type-II likelihood optimization in pure NumPy so small-n
    series stay smooth and never collapse to noisy interpolation. When multi-shot daily
    counts and SDs are supplied, observation noise incorporates pooled within-day variance
    scaled by `1 / count`. When `prior_mean` is provided (semi-parametric GP in recovering
    phase), the GP models smooth residuals around the parametric recovery trajectory so
    forecast extrapolation follows the healing curve instead of reverting to the mean.
    """
    prepared = _prepare_series(
        timestamps,
        scores,
        obs_counts=obs_counts,
        obs_std_devs=obs_std_devs,
        trend_window_days=trend_window_days,
    )
    if prepared is None:
        return None
    origin, xs, ys, counts_sorted, sds_sorted = prepared
    n = len(xs)
    mean_y = float(np.mean(ys))
    if prior_mean is not None:
        prior_obs = _eval_recovery_vec(
            xs,
            family=prior_mean.family,
            turnaround_day=prior_mean.turnaround_day,
            peak_score=prior_mean.peak_score,
            pre_slope=prior_mean.pre_slope,
            decay_rate=prior_mean.decay_rate,
        )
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
    k_mat[np.diag_indices(n)] += (sn * sn) + within_var_diag + 1e-8
    chol = np.linalg.cholesky(k_mat)
    alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, centered_y))

    # Exact analytical posterior derivative f'(x_last) for Matérn-3/2 kernel:
    # d/dx k(x, x_i) = -(3 * sf^2 / ell^2) * (x - x_i) * exp(-sqrt(3)*|x - x_i|/ell)
    # Var[f'(x)] prior = d^2/dx dx' k(x, x')|_{x=x'} = 3 * sf^2 / ell^2
    last_day = float(xs[-1])
    diff = last_day - xs
    dk = -(3.0 * (sf**2) / (ell**2)) * diff * np.exp(-(_SQRT3 / ell) * np.abs(diff))
    prior_deriv = prior_mean.derivative(last_day) if prior_mean is not None else 0.0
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
        _obs_days=xs,
        _chol=chol,
        _alpha=alpha,
    )


def _eval_recovery_scalar(
    day: float,
    *,
    family: RecoveryFamily,
    turnaround_day: float,
    peak_score: float,
    pre_slope: float,
    decay_rate: float,
) -> float:
    dt = day - turnaround_day
    if dt <= 0.0:
        return peak_score + pre_slope * dt
    if family == "exp-decay":
        return peak_score * math.exp(-decay_rate * dt)
    return peak_score - decay_rate * dt


def _eval_recovery_vec(
    days: NDArray[np.float64],
    *,
    family: RecoveryFamily,
    turnaround_day: float,
    peak_score: float,
    pre_slope: float,
    decay_rate: float,
) -> NDArray[np.float64]:
    dt = days - turnaround_day
    pre_val = peak_score + pre_slope * dt
    post_dt = np.maximum(0.0, dt)
    if family == "exp-decay":
        post_val = peak_score * np.exp(-decay_rate * post_dt)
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
) -> float | None:
    if decay_rate <= 1e-12:
        return None
    if peak_score <= threshold:
        return turnaround_day
    if family == "exp-decay":
        if threshold <= 0.0 or peak_score <= 0.0:
            return None
        return turnaround_day + math.log(peak_score / threshold) / decay_rate
    return turnaround_day + (peak_score - threshold) / decay_rate


def _solve_exp_for_rate(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    turnaround_day: float,
    rate: float,
    *,
    allow_pre_ramp: bool,
) -> tuple[float, float, float]:
    """Return (peak_score, pre_slope, rss) for fixed (turnaround_day, rate) with b_pre >= 0."""
    dt = xs - turnaround_day
    phi = np.where(dt <= 0.0, 1.0, np.exp(-rate * np.maximum(0.0, dt)))

    def _fit_flat() -> tuple[float, float, float]:
        denom = float(np.dot(phi, phi))
        if denom <= 1e-15:
            return 0.0, 0.0, float(np.dot(ys, ys))
        yp = max(1e-6, float(np.dot(phi, ys)) / denom)
        res = ys - yp * phi
        return yp, 0.0, float(np.dot(res, res))

    if not allow_pre_ramp:
        return _fit_flat()

    psi = np.where(dt < 0.0, dt, 0.0)
    if float(np.dot(psi, psi)) <= 1e-12:
        return _fit_flat()

    a11 = float(np.dot(phi, phi))
    a12 = float(np.dot(phi, psi))
    a22 = float(np.dot(psi, psi))
    b1 = float(np.dot(phi, ys))
    b2 = float(np.dot(psi, ys))
    det = a11 * a22 - a12 * a12
    if det <= 1e-12:
        return _fit_flat()

    yp = (a22 * b1 - a12 * b2) / det
    b_pre = (-a12 * b1 + a11 * b2) / det
    if b_pre < 0.0 or yp <= 1e-6:
        return _fit_flat()

    res = ys - (yp * phi + b_pre * psi)
    return yp, b_pre, float(np.dot(res, res))


def _fit_exp_at_knot(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    turnaround_day: float,
    *,
    allow_pre_ramp: bool,
) -> tuple[float, float, float, float]:
    """Find optimal (peak_score, pre_slope, rate, rss) at fixed `turnaround_day`."""
    log_lo = math.log(_MIN_EXP_RATE)
    log_hi = math.log(_MAX_EXP_RATE)
    grid = np.linspace(log_lo, log_hi, 48)

    best_idx = 0
    best_rss = math.inf
    for i, log_k in enumerate(grid):
        _, _, rss = _solve_exp_for_rate(
            xs, ys, turnaround_day, math.exp(float(log_k)), allow_pre_ramp=allow_pre_ramp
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
    fc = _solve_exp_for_rate(xs, ys, turnaround_day, math.exp(c), allow_pre_ramp=allow_pre_ramp)[2]
    fd = _solve_exp_for_rate(xs, ys, turnaround_day, math.exp(d), allow_pre_ramp=allow_pre_ramp)[2]
    for _ in range(28):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - inv_phi * (hi - lo)
            fc = _solve_exp_for_rate(
                xs, ys, turnaround_day, math.exp(c), allow_pre_ramp=allow_pre_ramp
            )[2]
        else:
            lo = c
            c = d
            fc = fd
            d = lo + inv_phi * (hi - lo)
            fd = _solve_exp_for_rate(
                xs, ys, turnaround_day, math.exp(d), allow_pre_ramp=allow_pre_ramp
            )[2]

    best_rate = math.exp(0.5 * (lo + hi))
    yp, b_pre, rss = _solve_exp_for_rate(
        xs, ys, turnaround_day, best_rate, allow_pre_ramp=allow_pre_ramp
    )
    return yp, b_pre, best_rate, rss


def _fit_hinge_linear_at_knot(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    turnaround_day: float,
    *,
    allow_pre_ramp: bool,
) -> tuple[float, float, float, float]:
    """Find optimal (peak_score, pre_slope, decline_rate, rss) with b_pre >= 0, r > 0."""
    dt = xs - turnaround_day
    post = -np.maximum(0.0, dt)  # coefficient of positive decline rate r
    pre = np.where(dt < 0.0, dt, 0.0)
    ones = np.ones_like(xs)

    def _fit_no_ramp() -> tuple[float, float, float, float]:
        design = np.column_stack((ones, post))
        coef, *_ = np.linalg.lstsq(design, ys, rcond=None)
        yp = float(coef[0])
        r = min(_MAX_LINEAR_DECLINE_RATE, max(_MIN_LINEAR_DECLINE_RATE, float(coef[1])))
        if r != float(coef[1]):
            yp = float(np.mean(ys - r * post))
        res = ys - (yp + r * post)
        return yp, 0.0, r, float(np.dot(res, res))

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
        # Refit (yp, b_pre) with fixed r
        adj_y = ys - r * post
        d2 = np.column_stack((ones, pre))
        c2, *_ = np.linalg.lstsq(d2, adj_y, rcond=None)
        if float(c2[1]) < 0.0:
            return _fit_no_ramp()
        yp = float(c2[0])
        b_pre = float(c2[1])
    res = ys - (yp + b_pre * pre + r * post)
    return yp, b_pre, r, float(np.dot(res, res))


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
    """Return (rss_plateau, bic_plateau, slope_lin, rss_lin, bic_lin, bic_nondec_lin)."""
    n = len(xs)
    mean_y = float(np.mean(ys))
    rss_plateau = float(np.sum((ys - mean_y) ** 2))
    bic_plateau = _bic(rss_plateau, n, k_params=2)

    slope = _ols_slope(xs, ys)
    intercept = mean_y - slope * float(np.mean(xs))
    rss_lin = float(np.sum((ys - (intercept + slope * xs)) ** 2))
    bic_lin = _bic(rss_lin, n, k_params=3)

    # Non-recovering linear null constrains slope >= 0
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
    k_structural: int,
) -> tuple[tuple[float, float, float, float], ...]:
    """Run deterministic residual bootstrap around the fitted recovery curve."""
    n = len(xs)
    y_hat = _eval_recovery_vec(
        xs,
        family=family,
        turnaround_day=turnaround_day,
        peak_score=peak_score,
        pre_slope=pre_slope,
        decay_rate=decay_rate,
    )
    residuals = ys - y_hat
    residuals = residuals - float(np.mean(residuals))
    scale = math.sqrt(n / max(1, n - k_structural))
    scaled_res = residuals * scale

    if float(np.max(np.abs(scaled_res))) <= 1e-10:
        return ((turnaround_day, peak_score, pre_slope, decay_rate),) * 20

    rng = np.random.default_rng(_BOOT_SEED)
    allow_ramp = variant == "ramp_hinge"
    draws: list[tuple[float, float, float, float]] = []

    if family == "exp-decay":
        log_grid = np.linspace(math.log(_MIN_EXP_RATE), math.log(_MAX_EXP_RATE), 56)
        rates = np.exp(log_grid)
        dt = xs - turnaround_day
        post_dt = np.maximum(0.0, dt)
        # phi_mat: (G, n)
        phi_mat = np.where(dt[None, :] <= 0.0, 1.0, np.exp(-rates[:, None] * post_dt[None, :]))
        psi = np.where(dt < 0.0, dt, 0.0)
        has_psi = allow_ramp and float(np.dot(psi, psi)) > 1e-12

        phi_phi = np.sum(phi_mat * phi_mat, axis=1)  # (G,)
        if has_psi:
            phi_psi = phi_mat @ psi  # (G,)
            psi_psi = float(np.dot(psi, psi))
            det = phi_phi * psi_psi - phi_psi * phi_psi

        for _ in range(_BOOT_DRAWS):
            idx = rng.integers(0, n, size=n)
            y_b = np.maximum(1e-4, y_hat + scaled_res[idx])
            b1 = phi_mat @ y_b  # (G,)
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
                )
            )
    else:
        for _ in range(_BOOT_DRAWS):
            idx = rng.integers(0, n, size=n)
            y_b = y_hat + scaled_res[idx]
            yp_b, bp_b, r_b, _ = _fit_hinge_linear_at_knot(
                xs, y_b, turnaround_day, allow_pre_ramp=allow_ramp
            )
            draws.append((turnaround_day, yp_b, bp_b, r_b))

    return tuple(draws)


@dataclass(frozen=True)
class _CandidateFit:
    variant: RecoveryVariant
    turnaround_day: float
    peak_score: float
    pre_slope: float
    decay_rate: float
    rss: float
    k_params: int
    bic: float
    post_peak_count: int


def fit_segmented_recovery(
    timestamps: Sequence[datetime],
    scores: Sequence[float],
    *,
    family: RecoveryFamily = "exp-decay",
    min_post_peak: int = DEFAULT_MIN_POST_PEAK,
    delta_bic: float = DEFAULT_DELTA_BIC,
    trend_window_days: float | None = None,
) -> tuple[RecoveryPhase, SegmentedRecoveryFit | None, dict[str, float]]:
    """Run BIC-gated recovery regime detection and segmented recovery fitting.

    Returns `(phase, fit_or_none, bic_scores)`. Only returns a `SegmentedRecoveryFit`
    (and `phase == "recovering"`) when a multi-day downslope clears both BIC dominance
    over the non-recovering null and minimum post-peak/drop guardrails.
    """
    if min_post_peak < 2:
        raise ValueError("min_post_peak must be >= 2")
    if delta_bic < 0.0:
        raise ValueError("delta_bic must be non-negative")

    prepared = _prepare_series(timestamps, scores, trend_window_days=trend_window_days)
    if prepared is None:
        return "insufficient_data", None, {}
    origin, xs, ys, _, _ = prepared
    n = len(xs)

    rss_plateau, bic_plateau, lin_slope, _rss_lin, bic_lin, bic_nondec = _null_models_rss_bic(
        xs, ys
    )
    bic_scores: dict[str, float] = {}
    if bic_plateau is not None:
        bic_scores["plateau"] = bic_plateau
    if bic_lin is not None:
        bic_scores["linear"] = bic_lin

    if bic_plateau is None:
        return "insufficient_data", None, bic_scores

    null_candidates = [v for v in (bic_plateau, bic_nondec) if v is not None]
    best_null_bic = min(null_candidates)

    candidates: list[_CandidateFit] = []
    fit_fn = _fit_exp_at_knot if family == "exp-decay" else _fit_hinge_linear_at_knot

    # 1. Monotonic recovery from day 0 (handles tracking that started after the peak)
    if n >= max(5, min_post_peak + 1):
        yp0, _, rate0, rss0 = fit_fn(xs, ys, 0.0, allow_pre_ramp=False)
        bic0 = _bic(rss0, n, k_params=3)
        if bic0 is not None:
            bic_scores[f"{family}_monotonic"] = bic0
            candidates.append(
                _CandidateFit(
                    variant="monotonic",
                    turnaround_day=0.0,
                    peak_score=yp0,
                    pre_slope=0.0,
                    decay_rate=rate0,
                    rss=rss0,
                    k_params=3,
                    bic=bic0,
                    post_peak_count=n - 1,
                )
            )

    # 2. Hinge candidates at interior observed knots with >= min_post_peak strictly later points
    best_flat: _CandidateFit | None = None
    best_ramp: _CandidateFit | None = None
    for idx in range(1, n - min_post_peak):
        tp = float(xs[idx])
        post_mask = xs > tp + 1e-9
        post_count = int(np.sum(post_mask))
        if post_count < min_post_peak:
            continue

        # Flat-then-decay (K = 4: tp, yp, rate, sigma^2)
        yp_f, _, rate_f, rss_f = fit_fn(xs, ys, tp, allow_pre_ramp=False)
        bic_f = _bic(rss_f, n, k_params=4)
        if bic_f is not None and (best_flat is None or bic_f < best_flat.bic):
            best_flat = _CandidateFit(
                variant="flat_hinge",
                turnaround_day=tp,
                peak_score=yp_f,
                pre_slope=0.0,
                decay_rate=rate_f,
                rss=rss_f,
                k_params=4,
                bic=bic_f,
                post_peak_count=post_count,
            )

        # Ramp-then-decay (K = 5: tp, yp, b_pre, rate, sigma^2)
        if idx >= 1:
            yp_r, bp_r, rate_r, rss_r = fit_fn(xs, ys, tp, allow_pre_ramp=True)
            bic_r = _bic(rss_r, n, k_params=5)
            if bic_r is not None and (best_ramp is None or bic_r < best_ramp.bic):
                best_ramp = _CandidateFit(
                    variant="ramp_hinge",
                    turnaround_day=tp,
                    peak_score=yp_r,
                    pre_slope=bp_r,
                    decay_rate=rate_r,
                    rss=rss_r,
                    k_params=5,
                    bic=bic_r,
                    post_peak_count=post_count,
                )

    if best_flat is not None:
        bic_scores[f"{family}_flat_hinge"] = best_flat.bic
        candidates.append(best_flat)
    if best_ramp is not None:
        bic_scores[f"{family}_ramp_hinge"] = best_ramp.bic
        candidates.append(best_ramp)

    # Filter candidates through statistical guardrails
    valid_candidates: list[_CandidateFit] = []
    for cand in candidates:
        delta_vs_null = best_null_bic - cand.bic
        if delta_vs_null < delta_bic:
            continue
        # For exp-decay, check plausible half-life bounds strictly inside search box
        if family == "exp-decay":
            half_life = math.log(2.0) / cand.decay_rate
            if half_life < _MIN_HALF_LIFE_DAYS or half_life > _MAX_HALF_LIFE_DAYS - 1e-6:
                continue
        elif cand.decay_rate <= _MIN_LINEAR_DECLINE_RATE + 1e-9:
            continue

        # Post-peak observed slope must be strictly negative
        post_mask = xs >= cand.turnaround_day - 1e-9
        if _ols_slope(xs[post_mask], ys[post_mask]) >= 0.0:
            continue

        # Fitted drop from peak to latest observation must be meaningful relative to residual noise
        df = max(1, n - (cand.k_params - 1))
        sigma_hat = math.sqrt(max(0.0, cand.rss) / df)
        y_end_hat = _eval_recovery_scalar(
            float(xs[-1]),
            family=family,
            turnaround_day=cand.turnaround_day,
            peak_score=cand.peak_score,
            pre_slope=cand.pre_slope,
            decay_rate=cand.decay_rate,
        )
        drop = cand.peak_score - y_end_hat
        if drop < max(0.20, 1.5 * sigma_hat):
            continue

        valid_candidates.append(cand)

    if not valid_candidates:
        if bic_lin is not None and (bic_plateau - bic_lin) >= delta_bic and lin_slope > 0.0:
            return "worsening", None, bic_scores
        return "plateau", None, bic_scores

    winner = min(valid_candidates, key=lambda c: c.bic)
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
        k_structural=winner.k_params - 1,
    )

    half_life_days: float | None = None
    half_life_ci: tuple[float | None, float | None] = (None, None)
    if family == "exp-decay":
        half_life_days = math.log(2.0) / winner.decay_rate
        if boot_params:
            hl_draws = np.asarray(
                [
                    math.log(2.0) / rate if rate > _MIN_EXP_RATE + 1e-9 else math.inf
                    for _, _, _, rate in boot_params
                ],
                dtype=np.float64,
            )
            hl_lo = float(np.quantile(hl_draws, 0.025))
            hl_hi = float(np.quantile(hl_draws, 0.975))
            half_life_ci = (
                hl_lo if math.isfinite(hl_lo) else None,
                hl_hi if math.isfinite(hl_hi) else None,
            )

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
        post_peak_count=winner.post_peak_count,
        _boot_params=boot_params,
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
    trend_window_days: float | None = None,
    min_post_peak: int = DEFAULT_MIN_POST_PEAK,
    delta_bic: float = DEFAULT_DELTA_BIC,
) -> RecoveryAnalysis | None:
    """Fit the requested recovery / trend model to chronological `(timestamps, scores)`."""
    if model not in ("linear", "auto", "gp", "exp-decay", "hinge-linear"):
        raise ValueError(f"Unsupported trend model: {model!r}")
    if not (0.0 < clearance_threshold < 4.0):
        raise ValueError("clearance_threshold must be strictly between 0 and 4")

    prepared = _prepare_series(
        timestamps,
        scores,
        obs_counts=obs_counts,
        obs_std_devs=obs_std_devs,
        trend_window_days=trend_window_days,
    )
    if prepared is None:
        return None
    origin, xs, _ys, _, _ = prepared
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
            trend_window_days=trend_window_days,
        )
        phase_gp, _, bic_scores = fit_segmented_recovery(
            timestamps,
            scores,
            family="exp-decay",
            min_post_peak=min_post_peak,
            delta_bic=delta_bic,
            trend_window_days=trend_window_days,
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
    )

    gp_auto: GaussianProcessTrend | None = None
    if model == "auto":
        # Semi-parametric GP: constant prior mean pre-recovery; recovery curve prior mean
        # once gated into recovering so forecast bands glide smoothly downward instead of
        # snapping back toward the historical mean.
        gp_auto = fit_gp_trend(
            timestamps,
            scores,
            obs_counts=obs_counts,
            obs_std_devs=obs_std_devs,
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

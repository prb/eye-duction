"""Linear regression trend fitting, confidence cones, and projected-zero forecasting."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Literal

DailyStat = Literal["mean", "median", "best2"]

BEST2_YAW_WINDOW_DEG = 5.0
BEST2_REPEATABILITY_TOL = 0.5
BEST2_MAX_SHOTS = 3

_SECONDS_PER_DAY = 86_400.0
_MAX_FORECAST_DAYS = (
    36_500.0  # ~100 years; prevents datetime.timedelta overflow on near-flat slopes
)


@dataclass(frozen=True)
class DailyAggregate:
    """Summary of all valid measurements taken on a single local calendar day."""

    day: date
    timestamp: datetime
    count: int
    value: float
    min_value: float
    max_value: float
    std_dev: float | None  # sample SD when count >= 2, else None
    confirmed: bool = True  # repeatability flag (best2 requires >=2 similar-yaw shots within tol)


@dataclass(frozen=True)
class ConfidenceBand:
    """Linear trend predictions and symmetric confidence bounds evaluated on a grid of days."""

    confidence: float
    days: tuple[float, ...]
    mean: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]


@dataclass(frozen=True)
class ZeroCrossingForecast:
    """Projected date to reach score 0.0 and its confidence interval."""

    confidence: float
    projected_days: float
    projected_date: datetime | None
    earliest_days: float | None
    earliest_date: datetime | None
    latest_days: float | None
    latest_date: datetime | None


@dataclass(frozen=True)
class LinearTrend:
    """Ordinary least-squares linear trend fit on (elapsed_days, score)."""

    origin: datetime
    n: int
    mean_x: float
    mean_y: float
    sxx: float
    slope: float  # score units per day
    intercept: float  # predicted score at origin (day 0)
    r_squared: float
    residual_std: float | None  # None when n < 3 (df == 0)
    degrees_of_freedom: int

    @property
    def has_uncertainty(self) -> bool:
        """True when there are enough observations (n >= 3) to estimate uncertainty cones."""
        return self.degrees_of_freedom >= 1 and self.residual_std is not None

    def predict(self, day: float) -> float:
        """Evaluate the linear best-fit score at elapsed `day` since `origin`."""
        return self.intercept + self.slope * day

    def standard_error_mean(self, day: float) -> float | None:
        """Standard error of the regression mean line at elapsed `day`, or None if df < 1."""
        if self.residual_std is None or self.degrees_of_freedom < 1:
            return None
        leverage = (1.0 / self.n) + ((day - self.mean_x) ** 2) / self.sxx
        return self.residual_std * math.sqrt(leverage)

    def evaluate_band(
        self,
        days: Sequence[float],
        *,
        confidence: float = 0.95,
    ) -> ConfidenceBand | None:
        """Evaluate the regression line and pointwise Student-t confidence band on `days`."""
        if not self.has_uncertainty or self.residual_std is None:
            return None
        t_crit = student_t_critical(confidence, self.degrees_of_freedom)
        day_tuple = tuple(float(d) for d in days)
        means: list[float] = []
        lowers: list[float] = []
        uppers: list[float] = []
        for d in day_tuple:
            y_hat = self.predict(d)
            se = self.standard_error_mean(d)
            half_width = t_crit * (se if se is not None else 0.0)
            means.append(y_hat)
            lowers.append(y_hat - half_width)
            uppers.append(y_hat + half_width)
        return ConfidenceBand(
            confidence=confidence,
            days=day_tuple,
            mean=tuple(means),
            lower=tuple(lowers),
            upper=tuple(uppers),
        )

    def forecast_zero(self, *, confidence: float = 0.95) -> ZeroCrossingForecast | None:
        """Forecast when the linear trend reaches 0.0 and its exact confidence interval.

        Uses the exact quadratic intersections of the regression confidence hyperbolas
        (Fieller's method) with y = 0. Returns None when the fitted slope is non-negative
        (flat or increasing) or when the projected crossing exceeds 100 years.
        """
        if self.slope >= 0.0:
            return None

        projected_days = -self.intercept / self.slope
        if not math.isfinite(projected_days) or abs(projected_days) > _MAX_FORECAST_DAYS:
            return None
        projected_date = _safe_add_days(self.origin, projected_days)

        if not self.has_uncertainty or self.residual_std is None:
            return ZeroCrossingForecast(
                confidence=confidence,
                projected_days=projected_days,
                projected_date=projected_date,
                earliest_days=None,
                earliest_date=None,
                latest_days=None,
                latest_date=None,
            )

        s = self.residual_std
        if s <= 1e-12:
            return ZeroCrossingForecast(
                confidence=confidence,
                projected_days=projected_days,
                projected_date=projected_date,
                earliest_days=projected_days,
                earliest_date=projected_date,
                latest_days=projected_days,
                latest_date=projected_date,
            )

        t_crit = student_t_critical(confidence, self.degrees_of_freedom)
        t2_s2 = (t_crit * s) ** 2

        # Solve (mean_y + slope * d)^2 = t^2 * s^2 * (1/n + d^2/sxx), where d = x - mean_x
        a_coef = (self.slope * self.slope) - (t2_s2 / self.sxx)
        b_coef = 2.0 * self.mean_y * self.slope
        c_coef = (self.mean_y * self.mean_y) - (t2_s2 / self.n)
        disc = b_coef * b_coef - 4.0 * a_coef * c_coef

        earliest_days: float | None = None
        latest_days: float | None = None

        if a_coef > 1e-15:
            # Slope is strictly negative at the chosen confidence level: bounded two-sided CI.
            sqrt_disc = math.sqrt(max(0.0, disc))
            d1 = (-b_coef - sqrt_disc) / (2.0 * a_coef)
            d2 = (-b_coef + sqrt_disc) / (2.0 * a_coef)
            x1 = self.mean_x + min(d1, d2)
            x2 = self.mean_x + max(d1, d2)
            earliest_days = x1 if abs(x1) <= _MAX_FORECAST_DAYS else None
            latest_days = x2 if abs(x2) <= _MAX_FORECAST_DAYS else None
        else:
            # When a_coef <= 0 the slope is not significant at this confidence level, so the
            # exact Fieller set is two rays (-inf, x_left] U [x_right, +inf) and the upper
            # confidence bound never reaches 0. Report the lower-bound crossing (upper open).
            candidates: list[float] = []
            if abs(a_coef) <= 1e-15:
                if abs(b_coef) > 1e-15:
                    candidates.append(self.mean_x + (-c_coef / b_coef))
            elif disc >= 0.0:
                sqrt_disc = math.sqrt(disc)
                candidates.append(self.mean_x + (-b_coef - sqrt_disc) / (2.0 * a_coef))
                candidates.append(self.mean_x + (-b_coef + sqrt_disc) / (2.0 * a_coef))

            lower_crossings: list[float] = []
            for x_cand in candidates:
                se = self.standard_error_mean(x_cand)
                if se is None:
                    continue
                lower_val = self.predict(x_cand) - t_crit * se
                if (
                    abs(lower_val) <= 1e-5 * max(1.0, abs(self.mean_y))
                    and x_cand <= projected_days + 1e-6
                ):
                    lower_crossings.append(x_cand)

            if lower_crossings:
                best_early = max(lower_crossings)
                if abs(best_early) <= _MAX_FORECAST_DAYS:
                    earliest_days = best_early

        return ZeroCrossingForecast(
            confidence=confidence,
            projected_days=projected_days,
            projected_date=projected_date,
            earliest_days=earliest_days,
            earliest_date=_safe_add_days(self.origin, earliest_days),
            latest_days=latest_days,
            latest_date=_safe_add_days(self.origin, latest_days),
        )


def _safe_add_days(origin: datetime, days: float | None) -> datetime | None:
    if days is None or not math.isfinite(days) or abs(days) > _MAX_FORECAST_DAYS:
        return None
    try:
        return origin + timedelta(days=days)
    except OverflowError:
        return None


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for the regularized incomplete beta function (Lentz)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break

    return h


def _regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_prob(t_val: float, df: int) -> float:
    """Return P(|T_df| <= t_val) for Student's t distribution with `df` degrees of freedom."""
    if df < 1:
        raise ValueError("df must be >= 1")
    if t_val <= 0.0:
        return 0.0
    x = df / (df + t_val * t_val)
    return 1.0 - _regularized_incomplete_beta(df / 2.0, 0.5, x)


def student_t_critical(confidence: float, df: int) -> float:
    """Return two-sided Student-t critical value t such that P(|T_df| <= t) == confidence."""
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1")
    if df < 1:
        raise ValueError("df must be >= 1")

    lo = 0.0
    hi = 1.0
    while student_t_two_sided_prob(hi, df) < confidence:
        hi *= 2.0
        if hi > 1e9:
            break

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_prob(mid, df) < confidence:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fit_linear_trend(
    timestamps: Sequence[datetime],
    scores: Sequence[float],
    *,
    trend_window_days: float | None = None,
) -> LinearTrend | None:
    """Fit an OLS linear trend to chronological `(timestamps, scores)`.

    If `trend_window_days` is provided, restricts the fit to points within that many days
    of the latest timestamp. Returns None if fewer than 2 points remain or timestamps
    have zero spread.
    """
    if len(timestamps) != len(scores):
        raise ValueError("timestamps and scores must have equal length")
    if trend_window_days is not None and trend_window_days <= 0.0:
        raise ValueError("trend_window_days must be positive")
    if len(timestamps) < 2:
        return None

    pairs = sorted(zip(timestamps, scores, strict=True), key=lambda p: p[0].timestamp())
    if trend_window_days is not None:
        latest_ts = pairs[-1][0].timestamp()
        cutoff = latest_ts - trend_window_days * _SECONDS_PER_DAY
        pairs = [(t, s) for t, s in pairs if t.timestamp() >= cutoff - 1e-6]

    n = len(pairs)
    if n < 2:
        return None

    origin = pairs[0][0]
    origin_sec = origin.timestamp()
    xs = [(t.timestamp() - origin_sec) / _SECONDS_PER_DAY for t, _ in pairs]
    ys = [float(s) for _, s in pairs]

    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    if sxx <= 1e-12:
        return None

    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    syy = sum((y - mean_y) ** 2 for y in ys)

    slope = sxy / sxx
    intercept = mean_y - slope * mean_x

    sse = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys, strict=True))
    r_squared = (
        max(0.0, min(1.0, 1.0 - sse / syy)) if syy > 1e-12 else (1.0 if sse <= 1e-12 else 0.0)
    )

    df = n - 2
    residual_std = math.sqrt(max(0.0, sse) / df) if df >= 1 else None

    return LinearTrend(
        origin=origin,
        n=n,
        mean_x=mean_x,
        mean_y=mean_y,
        sxx=sxx,
        slope=slope,
        intercept=intercept,
        r_squared=r_squared,
        residual_std=residual_std,
        degrees_of_freedom=df,
    )


DEFAULT_MIDNIGHT_MERGE_HOURS = 2.0


def group_by_sitting[T](
    items: Sequence[T],
    *,
    timestamp: Callable[[T], datetime],
    midnight_merge_hours: float = DEFAULT_MIDNIGHT_MERGE_HOURS,
) -> list[tuple[date, list[T]]]:
    """Group items by local calendar date, oldest first, keeping late-night sittings together.

    Items within `midnight_merge_hours` of the previous one stay in its group even when
    midnight falls between them (`0.0` for strict calendar dates). Items with equal timestamps
    keep their input order.
    """
    if not math.isfinite(midnight_merge_hours) or midnight_merge_hours < 0.0:
        raise ValueError("midnight_merge_hours must be finite and non-negative")
    merge_gap_sec = midnight_merge_hours * 3600.0
    groups: list[tuple[date, list[T]]] = []
    prev_ts: datetime | None = None
    for item in sorted(items, key=lambda it: timestamp(it).timestamp()):
        ts = timestamp(item)
        if prev_ts is not None and (
            ts.date() == groups[-1][0]
            or (
                merge_gap_sec > 0.0 and ts.timestamp() - prev_ts.timestamp() <= merge_gap_sec + 1e-6
            )
        ):
            groups[-1][1].append(item)
        else:
            groups.append((ts.date(), [item]))
        prev_ts = ts
    return groups


def aggregate_by_day(
    timestamps: Sequence[datetime],
    scores: Sequence[float],
    *,
    stat: DailyStat = "mean",
    yaws: Sequence[float | None] | None = None,
    yaw_window_deg: float = BEST2_YAW_WINDOW_DEG,
    repeatability_tol: float = BEST2_REPEATABILITY_TOL,
    max_shots: int | None = BEST2_MAX_SHOTS,
    midnight_merge_hours: float = DEFAULT_MIDNIGHT_MERGE_HOURS,
) -> list[DailyAggregate]:
    """Group `(timestamps, scores)` by local calendar date (`ts.date()`), sorted chronologically.

    Avoids pseudoreplication and unequal day weighting when multiple shots are taken in one
    sitting. Each photo uses its own timestamp timezone (`ts.tzinfo`) for its calendar date
    (EXIF/XMP capture offset when embedded, or local machine timezone for Photo Booth names
    and file mtimes).

    To avoid splitting a single late-night sitting that runs past midnight (e.g. 23:50 to
    00:07) into two adjacent high-weight days, consecutive shots separated by at most
    `midnight_merge_hours` (default `2.0`; pass `0.0` for strict calendar-date boundaries)
    are kept in the preceding sitting under its starting calendar date.

    Single-shot days preserve their exact timestamp and score; multi-shot days use their
    mean epoch timestamp (preserving the sitting's timezone offset) and the requested
    summary statistic (`mean`, `median`, or `best2`), along with min/max and sample SD.

    For `best2`, each sitting is first capped to its earliest `max_shots` usable shots by
    capture time (default `3`; pass `None` for uncapped) so days with many retakes do not
    drift downward by order-statistic chance. Among those shots, only shots within
    `+/-yaw_window_deg` (default `5.0`) of their median head yaw compete when yaw data are
    available, and the daily score is the mean of the two lowest eligible shots (or the lone
    eligible shot). A `best2` day is marked `confirmed=True` only when at least 2 eligible
    shots are within `yaw_window_deg` of the median yaw (or any >=2 shots when yaw is
    unavailable) and the two lowest agree within `repeatability_tol` (default `0.5`). If an
    even-count sitting splits wider than `2 * yaw_window_deg` with no shots inside the
    window, it falls back to the sitting's two lowest (capped) scores and marks
    `confirmed=False`.
    """
    if len(timestamps) != len(scores):
        raise ValueError("timestamps and scores must have equal length")
    if yaws is not None and len(yaws) != len(timestamps):
        raise ValueError("yaws must have the same length as timestamps")
    if stat not in ("mean", "median", "best2"):
        raise ValueError(f"stat must be 'mean', 'median', or 'best2', got {stat!r}")
    if not math.isfinite(yaw_window_deg) or yaw_window_deg < 0.0:
        raise ValueError("yaw_window_deg must be finite and non-negative")
    if not math.isfinite(repeatability_tol) or repeatability_tol < 0.0:
        raise ValueError("repeatability_tol must be finite and non-negative")
    if max_shots is not None and max_shots < 2:
        raise ValueError("max_shots must be >= 2 or None")
    if not math.isfinite(midnight_merge_hours) or midnight_merge_hours < 0.0:
        raise ValueError("midnight_merge_hours must be finite and non-negative")
    if not timestamps:
        return []

    ordered: list[tuple[datetime, float, float | None]] = []
    yaw_iter: Sequence[float | None] = yaws if yaws is not None else (None,) * len(timestamps)
    for ts, sc, yaw in zip(timestamps, scores, yaw_iter, strict=True):
        val = float(sc)
        if not math.isfinite(val):
            raise ValueError("scores must be finite")
        yaw_val: float | None = None
        if yaw is not None:
            yaw_val = float(yaw)
            if not math.isfinite(yaw_val):
                raise ValueError("yaws must be finite when provided")
        ordered.append((ts, val, yaw_val))

    groups = group_by_sitting(
        ordered, timestamp=lambda p: p[0], midnight_merge_hours=midnight_merge_hours
    )

    aggregates: list[DailyAggregate] = []
    for day, day_items in groups:
        vals = [v for _, v, _ in day_items]
        count = len(vals)
        confirmed = True
        if count == 1:
            rep_ts = day_items[0][0]
            center = vals[0]
            std_dev: float | None = None
            if stat == "best2":
                confirmed = False
        else:
            mean_epoch = sum(t.timestamp() for t, _, _ in day_items) / count
            tz = day_items[0][0].tzinfo
            rep_ts = (
                datetime.fromtimestamp(mean_epoch, tz=tz)
                if tz is not None
                else datetime.fromtimestamp(mean_epoch)
            )
            std_dev = statistics.stdev(vals)
            if stat == "mean":
                center = statistics.mean(vals)
            elif stat == "median":
                center = statistics.median(vals)
            else:
                # Cap each sitting to its first max_shots usable shots (by capture time) before
                # the yaw window so high-count sittings do not drift lower by chance (#40).
                capped = day_items[:max_shots] if max_shots is not None else day_items
                capped_vals = [v for _, v, _ in capped]
                posed_yaws = [y for _, _, y in capped if y is not None]
                if posed_yaws:
                    median_yaw = statistics.median(posed_yaws)
                    in_window = [
                        sc
                        for _, sc, y in capped
                        if y is not None and abs(y - median_yaw) <= yaw_window_deg + 1e-9
                    ]
                    if len(in_window) >= 2:
                        in_window.sort()
                        center = 0.5 * (in_window[0] + in_window[1])
                        confirmed = (in_window[1] - in_window[0]) <= repeatability_tol + 1e-9
                    elif len(in_window) == 1:
                        center = in_window[0]
                        confirmed = False
                    else:
                        capped_sorted = sorted(capped_vals)
                        center = 0.5 * (capped_sorted[0] + capped_sorted[1])
                        confirmed = False
                else:
                    capped_sorted = sorted(capped_vals)
                    center = 0.5 * (capped_sorted[0] + capped_sorted[1])
                    confirmed = (capped_sorted[1] - capped_sorted[0]) <= repeatability_tol + 1e-9

        aggregates.append(
            DailyAggregate(
                day=day,
                timestamp=rep_ts,
                count=count,
                value=float(center),
                min_value=min(vals),
                max_value=max(vals),
                std_dev=std_dev,
                confirmed=confirmed,
            )
        )
    return aggregates

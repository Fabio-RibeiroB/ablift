from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from decimal import Decimal
from statistics import NormalDist
from typing import Any, Literal, NamedTuple

import numpy as np

from .models import VariantInput

# Largest supported magnitude of a sum or sum of squares: its square (and the product of two
# of them, as in the Cauchy-Schwarz and variance checks) must stay below the largest double.
MAX_AGGREGATE_MAGNITUDE = 1e150

# Smallest supported significance level. Quantiles are taken at 1 - alpha / 2, which rounds
# to 1 below about 2e-16 and loses tail precision well before that (relative error near 1e-5
# at 1e-10 after a 19-way Bonferroni split, 1e-1 at 1e-15).
MIN_ALPHA = 1e-10


def check_alpha_floor(alpha: float) -> None:
    """Reject an ``alpha`` (already in (0, 1)) too small for the normal and t quantiles."""
    if alpha < MIN_ALPHA:
        raise ValueError(
            f"alpha {alpha:g} is below the supported minimum of {MIN_ALPHA:g}: the normal and t "
            "quantiles at 1 - alpha/2 lose precision that far into the tail, and fail below "
            f"about 2e-16. Use an alpha of at least {MIN_ALPHA:g}."
        )


def interval_level(alpha: float) -> float:
    """``1 - alpha`` without binary rounding noise: 0.93 at alpha 0.07, not 0.9299999999999999.

    Subtracts in decimal from alpha's shortest repr, so the level reads as the alpha the caller
    typed. Alpha below float precision gives 1.0.
    """
    return float(Decimal(1) - Decimal(repr(float(alpha))))


def _describe_number(value: float) -> str:
    """``value`` exactly enough to tell it apart from any other, even past the float range."""
    if isinstance(value, int) and abs(value) > 10**21:
        return f"a {len(str(abs(value)))}-digit integer"
    return repr(value) if isinstance(value, float) else str(value)


def check_aggregate_magnitude(value: float, what: str) -> None:
    """Reject a finite aggregate too large to square, naming it as ``what``."""
    if abs(value) > MAX_AGGREGATE_MAGNITUDE:
        raise ValueError(
            f"{what} is {_describe_number(value)}, beyond the supported magnitude of "
            f"{MAX_AGGREGATE_MAGNITUDE:.0e}. Rescale the values (for example to thousands of "
            "the unit); statistical results do not depend on the unit."
        )


def check_count_magnitude(value: int, what: str) -> None:
    """Reject a count (visitors, conversions) too large to square, naming it as ``what``."""
    if abs(value) > MAX_AGGREGATE_MAGNITUDE:
        raise ValueError(
            f"{what} is {_describe_number(value)}, beyond the largest supported count of "
            f"{MAX_AGGREGATE_MAGNITUDE:.0e}. Check that the column holds a count of users or "
            "events."
        )


_EPS = sys.float_info.epsilon
# Slack for the consistency checks below, on top of the n-ulp summation bound: the squares and
# products of single values, and the centring and comparison done here.
_CONSISTENCY_ULPS = 16
# Relative floor on those tolerances: aggregates exported to 10+ significant digits (Excel,
# R's write.csv, a rounded SQL export) carry more error than float64 summation. Still unit-free.
_CONSISTENCY_FLOOR = 1e-9


class _CentredSums(NamedTuple):
    s_yy: float
    s_xx: float
    s_xy: float
    # The first sum that is inconsistent with the others: "y", "x", "xy" (Cauchy-Schwarz) or None.
    inconsistent: Literal["y", "x", "xy"] | None


def _rounding_ss_tolerance(n: int) -> float:
    """Float64 summation rounding bound on a centred sum of squares over ``n`` values."""
    return min((2.0 * n + _CONSISTENCY_ULPS) * _EPS, 1.0)


def _centred_sums(
    n: int, y_sum: float, y_sum_sq: float, x_sum: float, x_sum_sq: float, xy_sum: float
) -> _CentredSums:
    """Centred sums of squares and cross products, checked for consistency up to rounding.

    Summed one value at a time in any order (a SQL ``SUM``, ``numpy.sum``), a
    sum of ``n`` values is off by at most about ``n / 2`` ulps of the sum of their magnitudes
    (Higham, *Accuracy and Stability of Numerical Algorithms*, 4.2), and pairwise summation does
    better. Through ``sum_sq - sum ** 2 / n`` that is under ``1.5 * n`` ulps of the raw sum of
    squares, and ``sqrt(yy * xx)`` bounds the raw cross product. Each tolerance is a multiple of
    those raw sums alone, with no absolute part, so the checks give the same answer in any unit,
    and exact zeros (all sums 0) pass. Past ``n = 2**51`` the bound reaches the raw sums
    themselves, where only the sign of each raw sum of squares can be checked. A relative floor
    of ``_CONSISTENCY_FLOOR`` covers sums rounded on export.
    """
    ulps = max(_rounding_ss_tolerance(n), _CONSISTENCY_FLOOR)
    y_scale = max(abs(y_sum_sq), (y_sum * y_sum) / n)
    x_scale = max(abs(x_sum_sq), (x_sum * x_sum) / n)
    tol_y = ulps * y_scale
    tol_x = ulps * x_scale
    tol_xy = ulps * math.sqrt(y_scale) * math.sqrt(x_scale)

    s_yy_raw = y_sum_sq - (y_sum * y_sum) / n
    s_xx_raw = x_sum_sq - (x_sum * x_sum) / n
    s_xy = xy_sum - (y_sum * x_sum) / n
    s_yy = max(s_yy_raw, 0.0)
    s_xx = max(s_xx_raw, 0.0)
    if y_sum_sq < 0 or s_yy_raw < -tol_y:
        return _CentredSums(s_yy, s_xx, s_xy, "y")
    if x_sum_sq < 0 or s_xx_raw < -tol_x:
        return _CentredSums(s_yy, s_xx, s_xy, "x")
    # The true centred sums are within the tolerances of these, and obey |s_xy| <= sqrt(s_yy *
    # s_xx). Square roots taken one at a time, so tiny or huge sums neither underflow nor overflow.
    if abs(s_xy) > math.sqrt(s_yy + tol_y) * math.sqrt(s_xx + tol_x) + tol_xy:
        return _CentredSums(s_yy, s_xx, s_xy, "xy")
    return _CentredSums(s_yy, s_xx, s_xy, None)


# Relative shortfall of a sum of squares below ``sum**2 / n`` still put down to rounding. Looser
# than ``_CONSISTENCY_FLOOR``: ARPU aggregates are often exported to 7-9 significant digits, and
# a shortfall this small only clamps a variance that is already about zero.
_SUM_OF_SQUARES_ROUNDING = 1e-6


def sum_of_squares_is_feasible(n: int, total: float, total_sq: float) -> bool:
    """Whether ``n`` real values can have this sum and sum of squares, up to rounding.

    Any ``n`` values satisfy ``total_sq >= total**2 / n``; a sum of squares well below that is a
    variance, a centred sum, or the wrong column, not rounding error. Unit-free.
    """
    floor = (total * total) / n
    tol = max(_rounding_ss_tolerance(n), _SUM_OF_SQUARES_ROUNDING) * max(abs(total_sq), floor)
    return total_sq >= 0 and total_sq - floor >= -tol


def validate_ratio_aggregates(
    n: int,
    num_sum: float,
    num_sum_sq: float,
    den_sum: float,
    den_sum_sq: float,
    num_den_sum: float,
    *,
    label: str = "variant",
) -> tuple[float, float, float]:
    """Validate ratio sufficient statistics and return centered sums ``(s_yy, s_xx, s_xy)``.

    Enforces ``n >= 2``, ``den_sum > 0``, finite numeric inputs, non-negative second moments,
    and the Cauchy-Schwarz inequality ``s_xy**2 <= s_xx * s_yy`` (up to floating-point tolerance).
    """
    if isinstance(n, bool) or n < 2:
        raise ValueError(f"{label}: ratio metric requires at least 2 visitors, got {n!r}.")

    fields = (
        ("numerator_sum", num_sum),
        ("numerator_sum_squares", num_sum_sq),
        ("denominator_sum", den_sum),
        ("denominator_sum_squares", den_sum_sq),
        ("numerator_denominator_sum", num_den_sum),
    )
    for field_name, value in fields:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{label}: {field_name} must be a finite number.")
    for field_name, value in fields:
        check_aggregate_magnitude(value, f"{label}: {field_name}")

    if den_sum <= 0:
        raise ValueError(f"{label}: denominator_sum must be positive for ratio metrics.")

    s_yy, s_xx, s_xy, inconsistent = _centred_sums(
        n, num_sum, num_sum_sq, den_sum, den_sum_sq, num_den_sum
    )
    if inconsistent == "y":
        raise ValueError(
            f"{label}: numerator_sum_squares ({num_sum_sq}) is inconsistent with "
            f"numerator_sum ({num_sum}) and visitors ({n})."
        )
    if inconsistent == "x":
        raise ValueError(
            f"{label}: denominator_sum_squares ({den_sum_sq}) is inconsistent with "
            f"denominator_sum ({den_sum}) and visitors ({n})."
        )
    if inconsistent == "xy":
        raise ValueError(
            f"{label}: numerator_denominator_sum ({num_den_sum}) violates Cauchy-Schwarz "
            "bounds for the given numerator and denominator sums."
        )

    return s_yy, s_xx, s_xy


def ratio_mean_and_var(
    n: int,
    num_sum: float,
    num_sum_sq: float,
    den_sum: float,
    den_sum_sq: float,
    num_den_sum: float,
    *,
    label: str = "variant",
) -> tuple[float, float]:
    """Ratio estimate ``sum(Y) / sum(X)`` and its first-order bivariate Delta-method variance.

    Implements Deng, Knoblich & Lu (2018):
        Var(Y_bar / X_bar) = (s_Y^2 - 2 * R * s_XY + R^2 * s_X^2) / (n * X_bar^2)
    where s_Y^2, s_X^2, s_XY are unbiased sample variances/covariance across ``n`` units.
    """
    s_yy, s_xx, s_xy = validate_ratio_aggregates(
        n,
        num_sum,
        num_sum_sq,
        den_sum,
        den_sum_sq,
        num_den_sum,
        label=label,
    )
    return _ratio_delta(n, num_sum, den_sum, s_yy, s_xx, s_xy)


def _ratio_delta(
    n: int, num_sum: float, den_sum: float, s_yy: float, s_xx: float, s_xy: float
) -> tuple[float, float]:
    """Ratio ``num_sum / den_sum`` and its Delta-method variance from centred sums."""
    ratio = num_sum / den_sum
    dof = n - 1
    var_y = s_yy / dof
    var_x = s_xx / dof
    cov_xy = s_xy / dof
    # Divide by n * x_bar^2 = den_sum^2 / n one factor at a time: x_bar^2 underflows to 0 for
    # tiny denominators, while den_sum is validated positive.
    spread = var_y - 2.0 * ratio * cov_xy + (ratio * ratio) * var_x
    delta_var = spread / den_sum * n / den_sum
    return float(ratio), float(max(delta_var, 0.0))


def _ratio_sums(v: VariantInput) -> tuple[float, float, float, float, float]:
    """A ratio arm's five raw sums, which validation has already checked."""
    return (
        float(v.numerator_sum or 0.0),
        float(v.numerator_sum_squares or 0.0),
        float(v.denominator_sum or 0.0),
        float(v.denominator_sum_squares or 0.0),
        float(v.numerator_denominator_sum or 0.0),
    )


def ratio_centred_sums(v: VariantInput, *, label: str) -> tuple[float, float, float]:
    """A ratio arm's centred ``(s_yy, s_xx, s_xy)``: exact from raw rows when they were centred.

    The raw sums still pass :func:`validate_ratio_aggregates`, so a row-level arm gets the same
    checks as an aggregated one.
    """
    centred = validate_ratio_aggregates(v.visitors, *_ratio_sums(v), label=label)
    return centred if v.ratio_centred_sums is None else v.ratio_centred_sums


def ratio_arm_mean_and_var(v: VariantInput, *, label: str) -> tuple[float, float]:
    """A ratio arm's estimate and Delta-method variance, exact from raw rows when centred."""
    num_sum, _, den_sum, _, _ = _ratio_sums(v)
    return _ratio_delta(v.visitors, num_sum, den_sum, *ratio_centred_sums(v, label=label))


def normal_sf(z: float) -> float:
    """Upper-tail probability ``P(Z >= z)`` of a standard normal.

    Uses ``erfc`` so the result keeps full relative precision far into the tail, where
    ``1 - cdf(z)`` cancels to 0.0 (from about ``z = 8.3``).
    """
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def normal_two_sided_p(z: float) -> float:
    """Two-sided p-value ``P(|Z| >= |z|)`` of a standard normal statistic."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def delta_ratio_z_test(
    control_ratio: float,
    control_var: float,
    treatment_ratio: float,
    treatment_var: float,
) -> tuple[float, float | None, float]:
    """Two-sided asymptotic z-test for a difference of two independent ratio estimators.

    Returns ``(raw_p_value, z_statistic, standard_error)``.
    """
    diff = treatment_ratio - control_ratio
    total_var = max(control_var + treatment_var, 0.0)
    if total_var <= 0.0:
        if diff == 0.0:
            return 1.0, 0.0, 0.0
        return 0.0, None, 0.0
    se = math.sqrt(total_var)
    z_stat = diff / se
    raw_p = normal_two_sided_p(z_stat)
    return float(raw_p), float(z_stat), float(se)


def fieller_interval(
    num: float, den: float, num_se: float, den_se: float, cov: float, q: float
) -> tuple[float, float] | None:
    """Fieller (1954) interval for ``E[num] / E[den]`` from jointly normal estimates.

    The interval is ``{r : (num - r * den)^2 <= q^2 * Var(num - r * den)}``, the ratios that a
    level-``q`` z-test of ``E[num] - r * E[den] = 0`` does not reject. It is bounded exactly when
    ``|den| > q * den_se``, i.e. when the denominator's own interval excludes 0; otherwise the
    set is unbounded and this returns ``None``. In the notation of Franz (2007), with
    ``g = q^2 * den_se^2 / den^2`` and ``r = num / den``::

        (r - g * cov / den_se^2 +/- (q / |den|) * sqrt(num_se^2 - 2 r cov + r^2 den_se^2
                                                        - g * (num_se^2 - cov^2 / den_se^2)))
        / (1 - g)

    ``cov`` must be consistent with the standard errors (``|cov| <= num_se * den_se``); rounding
    beyond that is clamped. The inputs are first rescaled by powers of two (exactly), so the
    arithmetic neither overflows nor depends on the unit; ``None`` also when the bounds
    themselves overflow.
    """
    if not all(math.isfinite(v) for v in (num, den, num_se, den_se, cov)):
        return None
    # Unbounded (or q invalid) unless q * den_se < |den|; checked before any rescaling.
    if not (q >= 0.0 and q * den_se < abs(den)):
        return None
    e_num, e_den = math.frexp(max(abs(num), num_se))[1], math.frexp(den)[1]
    try:
        num, num_se = math.ldexp(num, -e_num), math.ldexp(num_se, -e_num)
        den, den_se = math.ldexp(den, -e_den), math.ldexp(den_se, -e_den)
        cov = math.ldexp(cov, -e_num - e_den)
    except OverflowError:
        return None
    # Now |num|, num_se <= 1 and 0.5 <= |den| < 1: work in units of den.
    r = num / den
    a = abs(num_se / den)
    b = abs(den_se / den)
    s12 = cov / den / den
    # |cov| <= num_se * den_se for any covariance matrix; clamp what rounding leaves beyond it.
    s12 = math.copysign(min(abs(s12), a * b), s12)
    qb = q * b
    if not qb < 1.0:
        return None
    one_minus_g = (1.0 - qb) * (1.0 + qb)
    # The quadratic (1 - g) x^2 - 2 m x + c <= 0, with m = r - q^2 s12 and c = r^2 - q^2 a^2.
    # Its discriminant over q^2 is (1 - g) (a^2 - s12^2 / b^2) + b^2 (r - s12 / b^2)^2, a sum of
    # two terms that are never negative (Cauchy-Schwarz), so nothing cancels.
    if b > 0.0:
        partial = max(a * a - (s12 / b) * (s12 / b), 0.0)
        shift = r * b - s12 / b
        disc = one_minus_g * partial + shift * shift
    else:
        disc = a * a
    half = q * math.sqrt(disc)
    m = r - q * q * s12
    c = (r - q * a) * (r + q * a)
    # The root on m's side, then the other from the product of roots (Vieta), which does not
    # cancel when 1 - g is tiny.
    far = m + math.copysign(half, m)
    if far == 0.0:
        low = high = 0.0
    else:
        low, high = sorted((far / one_minus_g, c / far))
    try:
        return math.ldexp(low, e_num - e_den), math.ldexp(high, e_num - e_den)
    except OverflowError:
        return None


def welch_fieller_df(
    t_var: float, t_df: float, c_var: float, c_df: float, den_var: float, cov: float
) -> float:
    """Smallest Welch-Satterthwaite degrees of freedom of ``num - r * den`` over every ``r``.

    ``num`` is a treatment part minus a control part (variances ``t_var`` and ``c_var``, with
    ``t_df`` and ``c_df`` degrees of freedom), ``den`` a control mean with variance ``den_var``
    and ``Cov(num, den) = cov``. The control part of ``num - r * den`` has variance
    ``v(r) = c_var - 2 r cov + r^2 den_var``, and the Welch df is ``1 / f(w)`` with
    ``f(w) = (1 - w)^2 / t_df + w^2 / c_df`` and ``w = v(r) / (t_var + v(r))``. ``f`` is convex,
    so over the range of ``w`` (from its value at the minimum of ``v`` up to 1, as ``r`` grows)
    the df is smallest at one end. A Fieller interval at ``t`` for this df contains every ratio
    that a Welch test at the ratio's own df accepts, which need not be an interval itself.
    """

    def welch_df(w: float) -> float:
        return 1.0 / ((1.0 - w) * (1.0 - w) / t_df + w * w / c_df)

    # v_min = c_var - cov^2 / den_var = c_var (1 - rho^2), without squaring the covariance (it
    # underflows at small scales, while the variances themselves do not).
    if den_var > 0.0 and c_var > 0.0:
        rho = min(abs(cov) / (math.sqrt(c_var) * math.sqrt(den_var)), 1.0)
        v_min = c_var * (1.0 - rho) * (1.0 + rho)
    else:
        v_min = c_var if den_var <= 0.0 else 0.0
    total = t_var + v_min
    w_min = v_min / total if total > 0.0 else 1.0
    return min(welch_df(w_min), c_df) if den_var > 0.0 else welch_df(w_min)


def winsorize_pooled(
    groups: dict[str, np.ndarray], quantile: float
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Cap row-level ARPU outcomes at the pooled ``quantile`` across all variants.

    Pooling prevents any treatment arm from shifting its own upper cap (post-treatment
    selection bias). Returns ``(capped_groups, diagnostics)``.
    """
    if (
        isinstance(quantile, bool)
        or not isinstance(quantile, (int, float))
        or not math.isfinite(quantile)
        or not (0.5 < float(quantile) < 1.0)
    ):
        raise ValueError(
            f"winsorize quantile must be a finite number strictly between 0.5 and 1.0, got {quantile!r}."
        )
    q = float(quantile)
    non_empty = [arr for arr in groups.values() if arr.size > 0]
    if not non_empty:
        raise ValueError("Cannot winsorize empty variant data.")

    pooled = np.concatenate(non_empty)
    cap = float(np.quantile(pooled, q))
    capped_groups: dict[str, np.ndarray] = {}
    per_variant_capped: dict[str, int] = {}
    total_capped = 0
    for name, arr in groups.items():
        capped = np.minimum(arr, cap)
        n_capped = int(np.sum(arr > cap))
        capped_groups[name] = capped
        per_variant_capped[name] = n_capped
        total_capped += n_capped

    pooled_capped = np.concatenate([arr for arr in capped_groups.values() if arr.size > 0])
    raw_var = float(np.var(pooled, ddof=1)) if pooled.size >= 2 else 0.0
    capped_var = float(np.var(pooled_capped, ddof=1)) if pooled_capped.size >= 2 else 0.0
    var_reduction = max(0.0, 1.0 - capped_var / raw_var) if raw_var > 0.0 else 0.0

    diagnostics: dict[str, Any] = {
        "quantile": q,
        "cap_value": cap,
        "capped_count": total_capped,
        "capped_rate": float(total_capped / pooled.size),
        "per_variant_capped": per_variant_capped,
        "variance_reduction_ratio": float(var_reduction),
    }
    return capped_groups, diagnostics


def _sample_skewness_and_kurtosis(values: np.ndarray) -> tuple[float, float]:
    """Return Fisher-Pearson skewness g1 and excess kurtosis g2 (0.0 when degenerate)."""
    if values.size < 3:
        return 0.0, 0.0
    centered = values - float(np.mean(values))
    m2 = float(np.mean(centered * centered))
    if m2 <= 1e-24:
        return 0.0, 0.0
    m3 = float(np.mean(centered**3))
    m4 = float(np.mean(centered**4))
    skew = m3 / (m2**1.5)
    excess_kurtosis = (m4 / (m2 * m2)) - 3.0
    return float(skew), float(excess_kurtosis)


def row_level_tail_diagnostics(groups: dict[str, np.ndarray]) -> dict[str, Any]:
    """Compute skewness, max/mean ratio, and Kohavi CLT adequacy diagnostics for row-level ARPU.

    Flags ``heavy_tailed=True`` when any arm (or pooled data) has ``|skewness| > 2.0`` and
    sample size below Kohavi's CLT threshold ``355 * skewness^2``, or when ``max(|y|) / |mean| > 20``.
    """
    non_empty = {name: arr for name, arr in groups.items() if arr.size > 0}
    if not non_empty:
        return {
            "source": "row_level",
            "heavy_tailed": False,
            "pooled_skewness": 0.0,
            "pooled_excess_kurtosis": 0.0,
            "max_arm_skewness": 0.0,
            "max_to_mean_ratio": 0.0,
            "kohavi_min_n": 0.0,
            "min_arm_n": 0,
        }

    pooled = np.concatenate(list(non_empty.values()))
    pooled_skew, pooled_kurt = _sample_skewness_and_kurtosis(pooled)

    max_abs_skew = abs(pooled_skew)
    max_to_mean = 0.0
    heavy_by_clt = abs(pooled_skew) > 2.0 and pooled.size < 355.0 * (pooled_skew**2)
    min_arm_n = min(int(arr.size) for arr in non_empty.values())

    for arr in non_empty.values():
        arm_skew, _ = _sample_skewness_and_kurtosis(arr)
        max_abs_skew = max(max_abs_skew, abs(arm_skew))
        if abs(arm_skew) > 2.0 and arr.size < 355.0 * (arm_skew**2):
            heavy_by_clt = True
        mean_abs = abs(float(np.mean(arr)))
        if mean_abs > 1e-12:
            ratio = float(np.max(np.abs(arr))) / mean_abs
            max_to_mean = max(max_to_mean, ratio)

    heavy_tailed = bool(heavy_by_clt or max_to_mean > 20.0)
    return {
        "source": "row_level",
        "heavy_tailed": heavy_tailed,
        "pooled_skewness": float(pooled_skew),
        "pooled_excess_kurtosis": float(pooled_kurt),
        "max_arm_skewness": float(max_abs_skew),
        "max_to_mean_ratio": float(max_to_mean),
        "kohavi_min_n": float(355.0 * (max_abs_skew**2)),
        "min_arm_n": min_arm_n,
    }


def aggregated_arpu_tail_diagnostics(
    variants: list[tuple[str, int, float, float]],
) -> dict[str, Any]:
    """Estimate heavy-tail risk from aggregated ARPU moments ``(name, n, sum, sum_sq)``.

    Flags ``heavy_tailed=True`` when any arm has sample coefficient of variation ``sd / |mean| > 3.0``.
    """
    per_variant_cv: dict[str, float] = {}
    for name, n, rev_sum, rev_sum_sq in variants:
        if n < 2:
            per_variant_cv[name] = 0.0
            continue
        mean = rev_sum / n
        if abs(mean) <= 1e-12:
            per_variant_cv[name] = 0.0
            continue
        centered = max(rev_sum_sq - (rev_sum * rev_sum) / n, 0.0)
        sd = math.sqrt(centered / (n - 1))
        per_variant_cv[name] = float(sd / abs(mean))

    max_cv = max(per_variant_cv.values(), default=0.0)
    return {
        "source": "aggregated",
        "heavy_tailed": bool(max_cv > 3.0),
        "max_cv": float(max_cv),
        "per_variant_cv": per_variant_cv,
    }


# The bracketing order statistics of a sample quantile sit at the ranks of its 95% binomial
# interval, whatever alpha the comparison uses: they estimate a standard error, not an interval.
QUANTILE_BRACKET_Z = NormalDist().inv_cdf(0.975)
# Fewest distinct values a tied bracket may hold (tie-free brackets always pass).
QUANTILE_MIN_DISTINCT = 7


def _quantile_bracket(n: int, p: float) -> tuple[int, int] | None:
    """1-based ranks ``(L, U)`` of the order statistics bracketing the ``p``-quantile of ``n``
    values, ``n p -/+ z sqrt(n p (1 - p))`` rounded outwards, or ``None`` when either falls
    outside the sample."""
    half = QUANTILE_BRACKET_Z * math.sqrt(n * p * (1.0 - p))
    lo = math.floor(n * p - half)
    hi = math.ceil(n * p + half)
    return (lo, hi) if lo >= 1 and hi <= n else None


def min_quantile_sample(p: float) -> int:
    """Fewest values whose bracketing order statistics for the ``p``-quantile both exist."""
    # L >= 1 needs n p - b sqrt(n) >= 1 and U <= n needs n (1 - p) - b sqrt(n) >= 0, with
    # b = z sqrt(p (1 - p)): solve each for sqrt(n), then step past floating-point rounding.
    b = QUANTILE_BRACKET_Z * math.sqrt(p * (1.0 - p))
    root_lo = (b + math.sqrt(b * b + 4.0 * p)) / (2.0 * p)
    root_hi = b / (1.0 - p)
    n = max(2, math.ceil(max(root_lo, root_hi) ** 2) - 2)
    while _quantile_bracket(n, p) is None:
        n += 1
    return n


def quantile_and_variance(values: Any, p: float, *, label: str) -> tuple[float, float]:
    """Sample ``p``-quantile of ``values`` and the asymptotic variance of that estimate.

    The estimate interpolates linearly between order statistics (Hyndman-Fan type 7, the
    default of NumPy, pandas, Excel's PERCENTILE.INC and SQL's percentile_cont). Its variance
    is ``p (1 - p) / (n f(q)^2)``, with the density ``f`` at the quantile estimated from the
    order statistics at the ranks of the quantile's 95% binomial interval: the standard error
    is that interval's width over ``2 z`` (Deng, Knoblich & Lu 2018; Liu et al. 2019), a
    Siddiqui-type sparsity estimate that needs only a sort. Rows are taken as independent
    observations, one per randomization unit, from a distribution with a positive density at
    the quantile.

    Rounded values break that assumption when the bracket spans only a few distinct values:
    the estimate then jumps between neighbouring values while the bracket stays narrow, and
    at n = 1e6 integer-ms latency gives false positives about half the time. With at least
    ``QUANTILE_MIN_DISTINCT`` distinct values in each bracket, simulated false-positive rates
    are back at the nominal 5%, so fewer, when ties cause it, is an input error.
    """
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    bracket = _quantile_bracket(n, p)
    if bracket is None:
        raise ValueError(
            f"{label}: the {p:g} quantile needs at least {min_quantile_sample(p):,} values per "
            f"arm to estimate its standard error, got {n:,}."
        )
    ordered = np.sort(arr)
    lo, hi = bracket
    window = ordered[lo - 1 : hi]
    distinct = int(np.count_nonzero(np.diff(window))) + 1
    if distinct < min(QUANTILE_MIN_DISTINCT, window.size):
        shown = ", ".join(repr(float(v)) for v in np.unique(window))
        raise ValueError(
            f"{label}: the {p:g} quantile's standard error needs at least "
            f"{QUANTILE_MIN_DISTINCT} distinct values around it, but the {window.size:,} values "
            f"there take only {distinct} ({shown}). Values recorded too coarsely for this many "
            "rows (latency in whole milliseconds over a million users, say) or a quantile in a "
            "block of identical values cause this; record finer-grained values."
        )
    se = (float(window[-1]) - float(window[0])) / (2.0 * QUANTILE_BRACKET_Z)
    var = se * se
    if var < sys.float_info.min:
        raise ValueError(
            f"{label}: the values near the {p:g} quantile are too small to square without "
            "losing precision. Rescale them (for example to a smaller unit); results do not "
            "depend on the unit."
        )
    return float(np.quantile(ordered, p)), var


# Resampled observations per bootstrap run (resamples x rows): about 10 s of CPU at the limit.
MAX_BOOTSTRAP_DRAWS = 1_000_000_000


def bootstrap_mean_diff_ci(
    control: np.ndarray,
    treatment: np.ndarray,
    *,
    n_bootstrap: int,
    alpha: float = 0.05,
    seed: int = 7,
) -> tuple[float, float]:
    """Chunked vectorized percentile bootstrap CI for ``mean(treatment) - mean(control)``."""
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 100:
        raise ValueError(f"bootstrap_samples must be an integer >= 100, got {n_bootstrap!r}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    if control.size < 2 or treatment.size < 2:
        raise ValueError("Bootstrap CI requires at least 2 observations per arm.")
    rows = control.size + treatment.size
    if n_bootstrap * rows > MAX_BOOTSTRAP_DRAWS:
        raise ValueError(
            f"bootstrap_samples={n_bootstrap:,} over {rows:,} rows exceeds the "
            f"{MAX_BOOTSTRAP_DRAWS:,} resampled-row limit (minutes of CPU); use at most "
            f"{max(100, MAX_BOOTSTRAP_DRAWS // rows):,}. 10,000 resamples is usually enough."
        )

    rng = np.random.default_rng(seed)
    n_c = control.size
    n_t = treatment.size
    diffs = np.empty(n_bootstrap, dtype=float)
    # Keep peak temporary allocation bounded (~8 MB max per chunk) even on large row tables.
    max_elems = 1_000_000
    chunk_size = max(1, min(n_bootstrap, max_elems // max(n_c, n_t)))

    offset = 0
    while offset < n_bootstrap:
        step = min(chunk_size, n_bootstrap - offset)
        c_idx = rng.integers(0, n_c, size=(step, n_c))
        t_idx = rng.integers(0, n_t, size=(step, n_t))
        diffs[offset : offset + step] = treatment[t_idx].mean(axis=1) - control[c_idx].mean(axis=1)
        offset += step

    lo, hi = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(lo), float(hi)


class CupedSums(NamedTuple):
    """Per-arm sufficient statistics for CUPED: outcome Y and pre-experiment covariate X."""

    name: str
    is_control: bool
    n: int
    y_sum: float
    y_sum_sq: float
    x_sum: float
    x_sum_sq: float
    xy_sum: float


class CupedArm(NamedTuple):
    """CUPED-adjusted arm moments: mean, sample variance, centered sum of squares, size.

    ``pool_loading`` is the arm's loading ``L' theta_k`` on a standard normal shift of the
    pooled covariate mean, with ``L L' = S_x / N`` (see :func:`_slope_spread_vars`). A
    treatment's ``var`` and ``ss`` already include its share of the difference from the
    control's loading, ``|a_j - a_c|^2 n_j``; joint posterior draws need the loadings.
    ``var`` and ``ss`` also include ``var_scale``, the degrees-of-freedom correction for the
    arm's own slope (1 for none, and for cross-fitting); ``theta_x_se`` is the standard error
    of the adjustment ``theta_k' X_bar_k``. For a treatment, ``control_cov`` and
    ``control_spread`` are what the relative interval needs from the control's own rows (0 for
    the control; see :func:`_control_terms`).
    """

    mean: float
    var: float
    ss: float
    n: int
    theta_x_se: float = 0.0
    pool_loading: tuple[float, ...] = ()
    var_scale: float = 1.0
    control_cov: float = 0.0
    control_spread: float = 0.0


def validate_cuped_aggregates(
    n: int,
    y_sum: float,
    y_sum_sq: float,
    x_sum: float,
    x_sum_sq: float,
    xy_sum: float,
    *,
    label: str = "variant",
) -> tuple[float, float, float]:
    """Validate CUPED sufficient statistics and return centered sums ``(s_yy, s_xx, s_xy)``.

    Enforces ``n >= 2``, finite numeric inputs, non-negative second moments, and
    Cauchy-Schwarz bounds ``s_xy^2 <= s_xx * s_yy`` (up to floating-point tolerance).
    """
    if isinstance(n, bool) or n < 2:
        raise ValueError(f"{label}: CUPED requires at least 2 visitors, got {n!r}.")

    fields = (
        ("outcome_sum", y_sum),
        ("outcome_sum_squares", y_sum_sq),
        ("covariate_sum", x_sum),
        ("covariate_sum_squares", x_sum_sq),
        ("outcome_covariate_sum", xy_sum),
    )
    for field_name, value in fields:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{label}: {field_name} must be a finite number.")
    for field_name, value in fields:
        check_aggregate_magnitude(value, f"{label}: {field_name}")

    s_yy, s_xx, s_xy, inconsistent = _centred_sums(n, y_sum, y_sum_sq, x_sum, x_sum_sq, xy_sum)
    if inconsistent == "y":
        raise ValueError(
            f"{label}: outcome sum of squares ({y_sum_sq}) is inconsistent with "
            f"outcome sum ({y_sum}) and visitors ({n})."
        )
    if inconsistent == "x":
        raise ValueError(
            f"{label}: covariate_sum_squares ({x_sum_sq}) is inconsistent with "
            f"covariate_sum ({x_sum}) and visitors ({n})."
        )
    if inconsistent == "xy":
        raise ValueError(
            f"{label}: outcome_covariate_sum ({xy_sum}) violates Cauchy-Schwarz bounds "
            "for the given outcome and covariate sums."
        )
    return s_yy, s_xx, s_xy


_ZERO_VARIANCE_ULPS = 64


def mean_and_var_from_aggregates(
    n: int, value_sum: float, value_sum_squares: float
) -> tuple[float, float]:
    """Mean and sample variance from ``n``, the sum and the sum of squares.

    For an arm where every user spent the same amount, the centred sum of squares is pure
    rounding error: a few ulps of ``value_sum_squares`` when the aggregates come from pairwise
    summation (``np.sum``, warehouses). Below ``_ZERO_VARIANCE_ULPS * eps * value_sum_squares``
    it is reported as zero variance, so 1000 x 0.70 is exact rather than a round-off variance of
    about 1e-13 and a Welch t of about 1e9. The bound must stay this tight: one scaled by ``n``
    would erase real variance at A/B scale (1e6 users paying 9.99, ~100 paying 10.00).
    Rounding that slips past it still gives a huge t, and so p of about 0 or 1, not a crash.
    """
    mean = value_sum / max(n, 1)
    if n <= 1:
        return mean, 0.0
    centered = value_sum_squares - (value_sum * value_sum) / n
    if centered <= _ZERO_VARIANCE_ULPS * _EPS * abs(value_sum_squares):
        return mean, 0.0
    return mean, centered / (n - 1)


def arpu_mean_and_var(v: VariantInput) -> tuple[float, float]:
    """An ARPU arm's mean and sample variance, exact from raw rows when they were centred."""
    total = float(v.revenue_sum or 0.0)
    if v.revenue_centred_ss is None:
        return mean_and_var_from_aggregates(v.visitors, total, float(v.revenue_sum_squares or 0.0))
    n = v.visitors
    return total / n, (v.revenue_centred_ss / (n - 1) if n > 1 else 0.0)


def _hidden_arpu_variance(v: VariantInput) -> float:
    """Sample variance an ARPU arm's aggregates may hide behind the zero-variance rule.

    A centred sum of squares under the rounding floor of :func:`mean_and_var_from_aggregates`
    may be exactly 0 or any value up to that floor: revenue far from zero relative to its spread.
    """
    n = v.visitors
    if v.revenue_centred_ss is not None or n <= 1:
        return 0.0
    total, total_sq = float(v.revenue_sum or 0.0), float(v.revenue_sum_squares or 0.0)
    if mean_and_var_from_aggregates(n, total, total_sq)[1] > 0.0:
        return 0.0
    return _ZERO_VARIANCE_ULPS * _EPS * abs(total_sq) / (n - 1)


# The variance that rounding may hide must raise a comparison's standard error by less than this
# fraction of the larger of that standard error and the difference.
_HIDDEN_SE_FRACTION = 1e-3


def check_arpu_precision(control: VariantInput, treatment: VariantInput, label: str) -> None:
    """Reject ARPU sums whose centred variance is lost to float64 cancellation.

    Revenue values far from zero with a small spread (``1e7 + {0, 1}``) leave a centred sum of
    squares far below the rounding error of ``revenue_sum_squares``. Read as zero variance, a
    real difference became p = 0 with a zero-width interval. Constant arms (every user paid
    0.70 vs 0.80) keep zero variance: there the standard error rounding could add is negligible
    beside the difference. Equal means give no such scale, so a variance both arms may hide
    is rejected there too. A pair with a one-visitor arm is never tested (issue #243), so
    there is no standard error for the hidden variance to fake and nothing to reject.
    """
    if control.visitors < 2 or treatment.visitors < 2:
        return
    hidden = sum(_hidden_arpu_variance(v) / v.visitors for v in (control, treatment))
    if hidden == 0.0:
        return
    (c_mean, c_var), (t_mean, t_var) = arpu_mean_and_var(control), arpu_mean_and_var(treatment)
    diff = t_mean - c_mean
    measured = c_var / control.visitors + t_var / treatment.visitors
    se = math.sqrt(measured)
    se_increase = hidden / (math.sqrt(measured + hidden) + se)
    if se_increase <= _HIDDEN_SE_FRACTION * max(se, abs(diff)):
        return
    raise ValueError(
        f"{label}revenue_sum_squares cannot resolve the variance of {control.name} vs "
        f"{treatment.name}: the spread of revenue is too small beside its size (control mean "
        f"about {c_mean:.6g}), so float64 rounding of the sums of squares hides it. That happens "
        "when values sit far from zero with a small spread, or when every user paid the same "
        "nonzero amount, which the sums cannot tell apart from a lost spread. Pass row-level "
        "data, which ablift "
        "centres exactly, or subtract the same constant from every revenue value before "
        "aggregating (the absolute lift and p-value do not change; the relative lift does)."
    )


def _hidden_ratio_variance(v: VariantInput) -> float:
    """Delta-method variance a ratio arm's raw sums may hide or add through float64 rounding.

    Each centred sum ``sum_sq - sum**2 / n`` is uncertain by the rounding of the raw sums it
    cancels: about ``sqrt(n)`` ulps for ``n`` values added one at a time (a SQL ``SUM``), the
    spread of ``n`` independent roundings. The worst case of :func:`_centred_sums`, ``2n`` ulps,
    would reject exact sums over a billion users. Digits dropped on export are not covered. A
    centred sum counts only when that uncertainty exceeds
    ``_HIDDEN_SE_FRACTION`` of the sum itself (of ``sqrt(s_yy * s_xx)`` for the cross product):
    the cancellation of a large offset. Well-resolved sums whose Delta-method spread cancels
    (a numerator proportional to the denominator) carry real zero variance and add nothing.
    Zero for row-level arms, whose sums were centred exactly.
    """
    n = v.visitors
    if v.ratio_centred_sums is not None or n <= 1:
        return 0.0
    num_sum, num_sq, den_sum, den_sq, _ = _ratio_sums(v)
    s_yy, s_xx, _ = ratio_centred_sums(v, label=f"Variant {v.name!r}")
    ulps = (math.sqrt(n) + _CONSISTENCY_ULPS) * _EPS
    err_y = ulps * max(abs(num_sq), num_sum * (num_sum / n))
    err_x = ulps * max(abs(den_sq), den_sum * (den_sum / n))
    err_xy = math.sqrt(err_y) * math.sqrt(err_x)
    ratio = abs(num_sum / den_sum)

    def unresolved(err: float, centred: float) -> float:
        return err if err > _HIDDEN_SE_FRACTION * centred else 0.0

    spread = (
        unresolved(err_y, s_yy)
        + 2.0 * ratio * unresolved(err_xy, math.sqrt(s_yy) * math.sqrt(s_xx))
        + ratio * ratio * unresolved(err_x, s_xx)
    )
    return spread / (n - 1) / den_sum * n / den_sum


def check_ratio_precision(control: VariantInput, treatment: VariantInput, label: str) -> None:
    """Reject ratio sums whose centred variance is lost to float64 cancellation (issue #402).

    Numerators and denominators far from zero with a small spread (``1e9 + {0, 1}``) leave
    centred sums far below the rounding error of the raw sums of squares and cross products.
    Read from those sums, the Delta-method variance came out zero (p = 0 with a zero-width
    interval) or many times too large. As in :func:`check_arpu_precision`, reject when the
    variance rounding may hide or add would move the standard error by more than
    ``_HIDDEN_SE_FRACTION`` of the larger of that standard error and the difference.
    """
    hidden = _hidden_ratio_variance(control) + _hidden_ratio_variance(treatment)
    if hidden == 0.0:
        return
    c_ratio, c_var = ratio_arm_mean_and_var(control, label=f"Variant {control.name!r}")
    t_ratio, t_var = ratio_arm_mean_and_var(treatment, label=f"Variant {treatment.name!r}")
    se = math.sqrt(c_var + t_var)
    se_increase = hidden / (math.sqrt(c_var + t_var + hidden) + se)
    if se_increase <= _HIDDEN_SE_FRACTION * max(se, abs(t_ratio - c_ratio)):
        return
    raise ValueError(
        f"{label}ratio sums cannot resolve the variance of {control.name} vs "
        f"{treatment.name}: the numerator and denominator vary too little beside their size "
        f"(control numerator mean about {float(control.numerator_sum or 0.0) / control.visitors:.6g}"
        f", denominator mean about {float(control.denominator_sum or 0.0) / control.visitors:.6g}"
        "), so float64 rounding of numerator_sum_squares, denominator_sum_squares and "
        "numerator_denominator_sum hides it. Pass row-level data (one row per unit with its "
        "numerator and denominator), which ablift centres exactly."
    )


def _mean_rounding_error(n1: int, mean1: float, n2: int, mean2: float) -> float:
    """Scale-relative rounding bound on ``mean2 - mean1`` for two arms of sizes ``n1``, ``n2``."""
    return (n1 + n2 + _CONSISTENCY_ULPS) * _EPS * max(abs(mean1), abs(mean2))


def _constant_shift_threshold(
    n1: int, mean1: float, ss_tol1: float, n2: int, mean2: float, ss_tol2: float
) -> float:
    """Largest mean difference a covariate that looks constant could show by chance.

    A centred sum of squares at or below its rounding bound ``ss_tol`` may be exactly 0 or any
    variance up to that bound (a large offset relative to the spread), so a difference only
    proves imbalance when it exceeds 10 standard errors of that hidden variance.
    """
    hidden_se = math.sqrt(ss_tol1 / (n1 * (n1 - 1)) + ss_tol2 / (n2 * (n2 - 1)))
    return max(_mean_rounding_error(n1, mean1, n2, mean2), 10.0 * hidden_se)


# A row-level column whose spread is within this many ulps of its mean is constant up to
# rounding (0.3 beside 0.1 + 0.2).
_ROW_CONSTANT_ULPS = 4


class _CentredArm(NamedTuple):
    """One arm's centred CUPED moments, from uncentred aggregates or from raw rows.

    Covariate means are also held as offsets from an origin shared by all arms (0 for
    aggregates), so differences between arms keep full precision on a large constant offset.
    """

    name: str
    is_control: bool
    n: int
    y_mean: float
    s_yy: float
    x_mean: np.ndarray
    x_offset: np.ndarray
    x_offset_sum: np.ndarray
    s_xx: np.ndarray
    s_xy: np.ndarray
    # Rounding bounds: a centred sum of squares at or below these is not evidence of variance.
    y_tol: float
    x_tol: np.ndarray
    # Rounding error of ``x_mean`` beyond what summing ``x_offset`` adds.
    x_mean_floor: np.ndarray


class _PooledArms(NamedTuple):
    n: int
    x_offset: np.ndarray
    s_yy: float
    s_xx: np.ndarray
    s_xy: np.ndarray
    y_tol: float
    x_tol: np.ndarray


def _pool_arms(arms: Sequence[_CentredArm]) -> _PooledArms:
    """Within-arm sums of the centred moments, and the pooled covariate mean offset."""
    p = arms[0].x_offset.size
    total_n = 0
    total_x = np.zeros(p, dtype=float)
    s_yy = 0.0
    s_xx = np.zeros((p, p), dtype=float)
    s_xy = np.zeros(p, dtype=float)
    y_tol = 0.0
    x_tol = np.zeros(p, dtype=float)
    for arm in arms:
        total_n += arm.n
        total_x += arm.x_offset_sum
        s_yy += arm.s_yy
        s_xx += arm.s_xx
        s_xy += arm.s_xy
        y_tol += arm.y_tol
        x_tol += arm.x_tol
    return _PooledArms(total_n, total_x / max(total_n, 1), s_yy, s_xx, s_xy, y_tol, x_tol)


def _check_slope_dof(arm: _CentredArm, rank: int, what: str = "the sample size") -> int:
    """Residual degrees of freedom ``n - 1 - rank`` an arm's own slope leaves; must be positive."""
    dof = arm.n - 1 - rank
    if rank > 0 and dof <= 0:
        raise ValueError(
            f"CUPED with effective rank {rank} in variant {arm.name!r} has too many covariates "
            f"for {what} (each arm fits its own slope, so its n - 1 = {arm.n - 1} must "
            f"exceed {rank})."
        )
    return dof


def _dof_scale(arm: _CentredArm, rank: int) -> float:
    """``(n - 1) / (n - 1 - rank)``, the factor :func:`_residual_ss` applies; 1 for rank 0."""
    return 1.0 if rank == 0 else (arm.n - 1) / _check_slope_dof(arm, rank)


def _residual_ss(arm: _CentredArm, adj_ss: float, rank: int) -> float:
    """``adj_ss`` rescaled to ``n - 1`` degrees of freedom from the ``n - 1 - rank`` left."""
    if rank == 0:
        return adj_ss
    return adj_ss * (arm.n - 1) / _check_slope_dof(arm, rank)


def _pool_loadings(
    arms: Sequence[_CentredArm], thetas: Sequence[np.ndarray], pooled: _PooledArms
) -> list[np.ndarray]:
    """Each arm's loading ``a_k = L' theta_k`` on the chance shift of the pooled covariate mean.

    ``L L' = S_x / N``, with ``S_x`` the pooled within-arm covariate covariance, so the shift
    ``X_bar_pool - mu_X`` moves arm ``k``'s adjusted mean by ``a_k . z`` for a standard normal
    ``z`` shared by all arms. ``L`` is the square root of the correlation matrix with each
    covariate's scale put back, so covariates of very different scales keep their precision.
    """
    dof = pooled.n - len(arms)
    if dof <= 0:
        return [np.zeros_like(theta) for theta in thetas]
    cov = pooled.s_xx / dof / pooled.n
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    inv_sd = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 0.0)
    corr = (cov * inv_sd[:, None]) * inv_sd[None, :]
    eigvals, eigvecs = np.linalg.eigh(0.5 * (corr + corr.T))
    root = eigvecs * np.sqrt(np.clip(eigvals, 0.0, None))
    return [root.T @ (sd * theta) for theta in thetas]


def _slope_spread_vars(arms: Sequence[_CentredArm], loadings: Sequence[np.ndarray]) -> list[float]:
    """Variance each arm takes on because its slope differs from the control's (Lin 2013).

    With a slope ``theta_k`` per arm and every arm centred on the pooled covariate mean,
    treatment ``j`` minus control has variance ``v_j / n_j + v_c / n_c + d' S_x d / N``:
    ``v_k`` is arm ``k``'s residual variance about its own slope, ``d = theta_j - theta_c``,
    ``S_x`` the pooled within-arm covariate covariance, and the last term, ``|a_j - a_c|^2``
    in :func:`_pool_loadings`, the chance shift of the pooled mean. Adding
    ``|a_j - a_c|^2 n_j`` to treatment ``j``'s variance, and nothing to the control's, keeps
    each comparison's variance the sum of its two arms'.
    """
    control = next((load for arm, load in zip(arms, loadings, strict=True) if arm.is_control), None)
    if control is None:
        return [0.0] * len(arms)
    return [
        0.0 if arm.is_control else float(np.sum((load - control) ** 2)) * arm.n
        for arm, load in zip(arms, loadings, strict=True)
    ]


def _control_terms(
    arms: Sequence[_CentredArm], thetas: Sequence[np.ndarray], n_total: int
) -> list[tuple[float, float]]:
    """Per treatment, the pooled covariate mean's part in ``Cov(D, Y_bar_c)`` and in ``D``.

    ``D`` holds ``d' X_bar_pool`` with ``d = theta_t - theta_c``, and ``X_bar_pool`` holds the
    control's ``(n_c / N) X_bar_c``. So ``Cov(d' X_bar_pool, Y_bar_c) = d' S_xy,c / ((n_c - 1) N)``
    and that share of ``d' X_bar_pool`` has variance ``n_c d' S_x,c d / ((n_c - 1) N^2)``, both
    from the control's own centred sums with no model. The pooled ``S_x`` of
    :func:`_pool_loadings` can differ from the control's enough, with heavy-tailed covariates in
    small arms, to imply a correlation beyond 1. ``(0, 0)`` for the control.
    """
    control = next(
        ((arm, theta) for arm, theta in zip(arms, thetas, strict=True) if arm.is_control), None
    )
    if control is None or control[0].n < 2:
        return [(0.0, 0.0)] * len(arms)
    c_arm, c_theta = control
    terms: list[tuple[float, float]] = []
    for arm, theta in zip(arms, thetas, strict=True):
        if arm.is_control:
            terms.append((0.0, 0.0))
            continue
        d = np.asarray(theta, dtype=float) - np.asarray(c_theta, dtype=float)
        cov = float(d @ c_arm.s_xy) / (c_arm.n - 1) / n_total
        quad = max(float(d @ (c_arm.s_xx @ d)), 0.0)
        terms.append((cov, quad / (c_arm.n - 1) * c_arm.n / n_total / n_total))
    return terms


def _variance_reduction_pct(arms: Sequence[_CentredArm], arm_stats: dict[str, CupedArm]) -> float:
    """Percentage fall in the variance of the treatment-minus-control differences.

    Adjusted against unadjusted, summed over the treatments (with two arms, the variance of
    the one difference). Negative when adjusting added variance.
    """
    n_treat = sum(not arm.is_control for arm in arms)
    unadjusted = 0.0
    adjusted = 0.0
    for arm in arms:
        times = n_treat if arm.is_control else 1
        unadjusted += times * (arm.s_yy / (arm.n - 1)) / arm.n
        adjusted += times * arm_stats[arm.name].var / arm.n
    if unadjusted <= 0.0:
        return 0.0
    return min((1.0 - adjusted / unadjusted) * 100.0, 100.0)


# Share of the outcome's within-arm variance that CUPED covariates may remove before they look
# like the outcome itself or a value measured after assignment (issue #156). Pre-experiment
# covariates remove about half (Deng, Xu, Kohavi & Walker 2013); at 0.99 the residual standard
# deviation is a tenth of the outcome's, a correlation of 0.995 for one covariate.
COVARIATE_LEAKAGE_R_SQUARED = 0.99


def _covariate_leakage_suspected(residual_ss: float, pooled_s_yy: float) -> bool:
    """Whether the covariates leave at most 1% of the outcome's within-arm variance.

    ``residual_ss`` sums the arms' adjusted sums of squares on ``n - 1`` degrees of freedom
    (see :func:`_residual_ss`; out-of-fold when cross-fitted), so slopes fitted on few rows do
    not count as explained variance. ``pooled_s_yy`` must be above its rounding bound.
    """
    return bool(residual_ss <= (1.0 - COVARIATE_LEAKAGE_R_SQUARED) * pooled_s_yy)


def _control_theta(arms: Sequence[_CentredArm], thetas: Sequence[np.ndarray]) -> np.ndarray:
    return next(
        (theta for arm, theta in zip(arms, thetas, strict=True) if arm.is_control), thetas[0]
    )


def _row_arm(
    name: str,
    is_control: bool,
    n: int,
    y_mean: float,
    s_yy: float,
    origin: np.ndarray,
    x_offset: np.ndarray,
    s_xx: np.ndarray,
    s_xy: np.ndarray,
) -> _CentredArm:
    """A centred arm from moments of raw rows, whose only noise is that of the values."""
    ulps = _ROW_CONSTANT_ULPS * _EPS
    x_mean = origin + x_offset
    x_floor = ulps * np.abs(x_mean)
    # Squared by multiplying: a float ``**`` raises OverflowError, and connectors get here
    # before the engine has rejected values of unsupported magnitude.
    y_floor = ulps * abs(y_mean)
    return _CentredArm(
        name,
        is_control,
        n,
        y_mean,
        s_yy,
        x_mean,
        x_offset,
        x_offset * n,
        s_xx,
        s_xy,
        y_tol=n * y_floor * y_floor,
        x_tol=n * x_floor**2,
        x_mean_floor=x_floor,
    )


def _centre_columns(values: np.ndarray, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column means of ``values - origin`` and the residuals about them, centred in two passes.

    The second pass removes the rounding error of the first mean. Constant columns are exact.
    """
    shifted = values - origin
    first = shifted.mean(axis=0)
    residuals = shifted - first
    second = residuals.mean(axis=0)
    residuals -= second
    constant = values.min(axis=0) == values.max(axis=0)
    residuals[:, constant] = 0.0
    return np.where(constant, shifted[0], first + second), residuals


def _centre_values(values: np.ndarray) -> tuple[float, np.ndarray]:
    """The mean of a 1D array and the residuals about it, centred as in :func:`_centre_columns`."""
    mean = float(np.mean(values))
    _, residuals = _centre_columns(values[:, None], np.array([mean]))
    return mean, residuals[:, 0]


def row_centred_ss(values: np.ndarray) -> float:
    """Centred sum of squares of raw values, exact on a large constant offset (0 if constant)."""
    _, residuals = _centre_values(values)
    return float(residuals @ residuals)


def row_ratio_centred_sums(num: np.ndarray, den: np.ndarray) -> tuple[float, float, float]:
    """Centred ``(s_yy, s_xx, s_xy)`` of raw numerators and denominators, exact on an offset."""
    _, yc = _centre_values(num)
    _, xc = _centre_values(den)
    return float(yc @ yc), float(xc @ xc), float(yc @ xc)


def _centre_rows(
    name: str, is_control: bool, y: np.ndarray, x: np.ndarray, origin: np.ndarray
) -> _CentredArm:
    """Centre one arm's outcomes ``y`` (n,) and covariates ``x`` (n, p)."""
    y_mean, yc = _centre_values(y)
    x_offset, xc = _centre_columns(x, origin)
    s_xx = xc.T @ xc
    return _row_arm(
        name,
        is_control,
        int(y.size),
        y_mean,
        float(yc @ yc),
        origin,
        x_offset,
        0.5 * (s_xx + s_xx.T),
        xc.T @ yc,
    )


def row_level_cuped_moments(
    arms: Sequence[tuple[str, np.ndarray, np.ndarray]],
) -> tuple[list[float], dict[str, dict[str, Any]]]:
    """Centred CUPED moments of raw rows: ``(covariate_origin, {name: moments})``.

    Each entry of ``arms`` is ``(name, y, x)`` with ``x`` of shape ``(n, p)``. Subtracting
    ``sum(x) ** 2 / n`` from ``sum(x * x)`` loses the whole spread of a covariate with a large
    constant offset (a timestamp, a high account balance), so rows are centred directly.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        origin = np.mean(np.vstack([x for _, _, x in arms]), axis=0)
        moments: dict[str, dict[str, Any]] = {}
        for name, y, x in arms:
            arm = _centre_rows(name, False, y, x, origin)
            moments[name] = {
                "n": arm.n,
                "s_yy": arm.s_yy,
                "x_offset": arm.x_offset.tolist(),
                "s_xx": arm.s_xx.tolist(),
                "s_xy": arm.s_xy.tolist(),
            }
    return origin.tolist(), moments


def compute_row_level_cuped(
    variants: Sequence[CupedSums] | Sequence[MultiCupedSums],
    covariate_origin: Sequence[float],
    arm_moments: dict[str, dict[str, Any]],
    *,
    covariate_names: Sequence[str] | None = None,
) -> tuple[dict[str, CupedArm], dict[str, Any]]:
    """CUPED from :func:`row_level_cuped_moments` instead of the uncentred sums in ``variants``.

    The sums are only checked for magnitude: on a large offset their rounding error exceeds the
    covariate's spread, so they can neither give nor validate the centred moments.
    """
    origin = np.asarray(covariate_origin, dtype=float)
    p = origin.size
    multi = False
    arms: list[_CentredArm] = []
    for entry in variants:
        label = f"Variant {entry.name!r}"
        if isinstance(entry, MultiCupedSums):
            multi = True
            sums = [
                ("covariate_sums", entry.x_sums),
                ("outcome_covariate_sums", entry.xy_sums),
                *(("covariate_gram", row) for row in entry.x_gram),
            ]
            if len(entry.x_sums) != p:
                raise ValueError(f"{label}: row-level CUPED moments do not match covariate_sums.")
        else:
            sums = [
                ("covariate_sum", [entry.x_sum]),
                ("covariate_sum_squares", [entry.x_sum_sq]),
                ("outcome_covariate_sum", [entry.xy_sum]),
            ]
            if p != 1:
                raise ValueError(f"{label}: row-level CUPED moments do not match covariate_sum.")
        for field_name, values in [
            ("outcome_sum", [entry.y_sum]),
            ("outcome_sum_squares", [entry.y_sum_sq]),
            *sums,
        ]:
            for value in values:
                _check_finite_scalar(value, f"{label}: {field_name}")
        if entry.n < 2:
            raise ValueError(f"{label}: CUPED requires at least 2 visitors, got {entry.n!r}.")
        moments = arm_moments.get(entry.name)
        if moments is None:
            raise ValueError(f"Row-level CUPED moments are missing for variant {entry.name!r}.")
        if moments["n"] != entry.n:
            raise ValueError(
                f"Row-level CUPED count for variant {entry.name!r} does not match visitors."
            )
        arms.append(
            _row_arm(
                entry.name,
                entry.is_control,
                entry.n,
                entry.y_sum / entry.n,
                float(moments["s_yy"]),
                origin,
                np.asarray(moments["x_offset"], dtype=float),
                np.asarray(moments["s_xx"], dtype=float),
                np.asarray(moments["s_xy"], dtype=float),
            )
        )
    if multi:
        return _adjust_multivariate(arms, origin, validate_covariate_names(covariate_names, p))
    return _adjust_univariate(arms, origin)


def compute_cuped_adjustment(
    variants: list[CupedSums],
) -> tuple[dict[str, CupedArm], dict[str, Any]]:
    """Compute CUPED-adjusted arm moments and diagnostics, with a slope per arm.

    Each arm ``k`` is adjusted by its own within-arm slope (Lin 2013):
        theta_k = S_{xy,k} / S_{xx,k},   Y_adj_k = Y_bar_k - theta_k (X_bar_k - X_bar_pool)
    so the slopes are invariant to treatment-effect shifts in Y. The adjusted treatment effects
    equal the treatment coefficients of the interacted OLS fit ``Y ~ arm * (X - X_bar_pool)``,
    which, unlike one pooled slope (Deng et al. 2013; Freedman 2008), is asymptotically never
    less precise than the unadjusted difference, whatever the split. See
    :func:`_slope_spread_vars` for the variance.
    """
    arms: list[_CentredArm] = []
    for name, is_ctrl, n, y_sum, y_sum_sq, x_sum, x_sum_sq, xy_sum in variants:
        s_yy, s_xx, s_xy = validate_cuped_aggregates(
            n, y_sum, y_sum_sq, x_sum, x_sum_sq, xy_sum, label=f"Variant {name!r}"
        )
        # Per-arm summation rounding bounds on the raw sums of squares: a pooled centred sum
        # below this is rounding noise, not variance (issue #103). Purely relative.
        tol = _rounding_ss_tolerance(n)
        x_bar = np.array([x_sum / n])
        arms.append(
            _CentredArm(
                name,
                is_ctrl,
                n,
                y_sum / n,
                s_yy,
                x_bar,
                x_bar,
                np.array([float(x_sum)]),
                np.array([[s_xx]]),
                np.array([s_xy]),
                y_tol=tol * abs(y_sum_sq),
                x_tol=np.array([tol * abs(x_sum_sq)]),
                x_mean_floor=np.zeros(1),
            )
        )
    return _adjust_univariate(arms, np.zeros(1))


def _constant_covariate_threshold(control: _CentredArm, treatment: _CentredArm, j: int) -> float:
    """Largest mean difference in covariate ``j`` that two constant-looking arms may show."""
    return max(
        _constant_shift_threshold(
            control.n,
            float(control.x_offset[j]),
            float(control.x_tol[j]),
            treatment.n,
            float(treatment.x_offset[j]),
            float(treatment.x_tol[j]),
        ),
        float(control.x_mean_floor[j]),
        float(treatment.x_mean_floor[j]),
    )


def _adjust_univariate(
    arms: Sequence[_CentredArm], origin: np.ndarray
) -> tuple[dict[str, CupedArm], dict[str, Any]]:
    pooled = _pool_arms(arms)
    pooled_s_yy = pooled.s_yy
    y_has_var = pooled_s_yy > pooled.y_tol
    pool_offset = float(pooled.x_offset[0])

    thetas: list[np.ndarray] = []
    ranks: list[int] = []
    for arm in arms:
        s_xx = float(arm.s_xx[0, 0])
        fitted = s_xx > float(arm.x_tol[0]) and arm.s_yy > arm.y_tol
        thetas.append(np.array([float(arm.s_xy[0]) / s_xx if fitted else 0.0]))
        ranks.append(int(fitted))
    loadings = _pool_loadings(arms, thetas, pooled)
    spread = _slope_spread_vars(arms, loadings)
    control_terms = _control_terms(arms, thetas, pooled.n)

    arm_stats: dict[str, CupedArm] = {}
    total_adj_ss = 0.0
    total_residual_ss = 0.0
    control: _CentredArm | None = None
    treatments: list[_CentredArm] = []

    for arm, theta_k, rank, extra, loading, (c_cov, c_spread) in zip(
        arms, thetas, ranks, spread, loadings, control_terms, strict=True
    ):
        n = arm.n
        theta = float(theta_k[0])
        s_yy, s_xx, s_xy = arm.s_yy, float(arm.s_xx[0, 0]), float(arm.s_xy[0])
        adj_mean = arm.y_mean - theta * (float(arm.x_offset[0]) - pool_offset)
        adj_ss_raw = max(s_yy - 2.0 * theta * s_xy + (theta * theta) * s_xx, 0.0)
        residual_ss = _residual_ss(arm, adj_ss_raw, rank)
        adj_ss = residual_ss + extra * (n - 1)
        adj_var = adj_ss / (n - 1)
        x_var = s_xx / (n - 1)
        theta_x_se = abs(theta) * math.sqrt(x_var / n) if theta != 0.0 and x_var > 0.0 else 0.0
        arm_stats[arm.name] = CupedArm(
            float(adj_mean),
            float(adj_var),
            float(adj_ss),
            n,
            float(theta_x_se),
            tuple(float(a) for a in loading),
            _dof_scale(arm, rank),
            c_cov,
            c_spread,
        )
        total_adj_ss += adj_ss_raw
        total_residual_ss += residual_ss

        if arm.is_control:
            control = arm
        else:
            treatments.append(arm)

    if y_has_var and any(ranks):
        r_squared = min(max(1.0 - total_adj_ss / pooled_s_yy, 0.0), 1.0)
        var_red_pct = _variance_reduction_pct(arms, arm_stats)
        leakage = _covariate_leakage_suspected(total_residual_ss, pooled_s_yy)
    else:
        r_squared = 0.0
        var_red_pct = 0.0
        leakage = False

    # Pre-experiment covariate balance check (Bonferroni-adjusted across treatments).
    min_balance_p = 1.0
    if control is not None and treatments:
        cn = control.n
        c_sxx = float(control.s_xx[0, 0])
        n_treat = len(treatments)
        for treatment in treatments:
            tn = treatment.n
            t_sxx = float(treatment.s_xx[0, 0])
            se_x_sq = (c_sxx / (cn - 1) / cn) + (t_sxx / (tn - 1) / tn)
            diff_x = float(treatment.x_offset[0]) - float(control.x_offset[0])
            # Per pair: another, much larger arm must not make these two look constant.
            is_const = (
                c_sxx <= float(control.x_tol[0]) and t_sxx <= float(treatment.x_tol[0])
            ) or se_x_sq <= 0.0
            if is_const:
                shift = _constant_covariate_threshold(control, treatment, 0)
                raw_p = 1.0 if abs(diff_x) <= shift else 0.0
            else:
                z = diff_x / math.sqrt(se_x_sq)
                raw_p = normal_two_sided_p(z)
            adj_p = min(1.0, raw_p * n_treat)
            min_balance_p = min(min_balance_p, adj_p)

    diagnostics: dict[str, Any] = {
        "enabled": True,
        "theta": float(_control_theta(arms, thetas)[0]),
        "theta_by_arm": {arm.name: float(t[0]) for arm, t in zip(arms, thetas, strict=True)},
        "r_squared": float(r_squared),
        "variance_reduction_pct": float(var_red_pct),
        "pooled_covariate_mean": float(origin[0] + pool_offset),
        "covariate_balance_p_value": float(min_balance_p),
        "covariate_imbalanced": bool(min_balance_p < 0.001),
        "covariate_leakage_suspected": leakage,
    }
    return arm_stats, diagnostics


def chi2_survival(x: float, df: int) -> float:
    """Exact upper-tail probability of a chi-square distribution with integer ``df``."""
    if math.isnan(x):
        return math.nan
    if x <= 0:
        return 1.0
    if math.isinf(x):
        return 0.0
    half = x / 2.0
    if df % 2 == 0:
        terms = (i * math.log(half) - math.lgamma(i + 1) for i in range(df // 2))
        tail = 0.0
    else:
        terms = ((i - 0.5) * math.log(half) - math.lgamma(i + 0.5) for i in range(1, (df + 1) // 2))
        tail = math.erfc(math.sqrt(half))
    return min(1.0, tail + sum(math.exp(t - half) for t in terms))


def chi2_contingency_2xk(row_a: Sequence[int], row_b: Sequence[int]) -> tuple[float, float]:
    """2xK Pearson chi-square test of independence (no Yates correction).

    Matches ``scipy.stats.chi2_contingency([row_a, row_b], correction=False)`` and returns
    ``(chi2_statistic, p_value)``. Returns ``(0.0, 1.0)`` when fewer than 2 columns exist or
    either row sums to 0.
    """
    if len(row_a) != len(row_b):
        raise ValueError("Contingency table rows must have equal length.")
    k = len(row_a)
    if k < 2:
        return 0.0, 1.0
    total_a = float(sum(row_a))
    total_b = float(sum(row_b))
    grand_total = total_a + total_b
    if total_a <= 0.0 or total_b <= 0.0 or grand_total <= 0.0:
        return 0.0, 1.0
    chi2 = 0.0
    for a, b in zip(row_a, row_b, strict=True):
        col_total = float(a + b)
        if col_total <= 0.0:
            continue
        exp_a = col_total * (total_a / grand_total)
        exp_b = col_total * (total_b / grand_total)
        if exp_a > 0.0:
            chi2 += ((a - exp_a) ** 2) / exp_a
        if exp_b > 0.0:
            chi2 += ((b - exp_b) ** 2) / exp_b
    return chi2, chi2_survival(chi2, k - 1)


def _betacf(x: float, a: float, b: float) -> float:
    """Continued fraction for the regularized incomplete beta function (Lentz's method)."""
    max_iter = 200
    eps = 3.0e-15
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


def _betainc(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    bt = 0.0 if log_bt < -745.0 else math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return min(max(bt * _betacf(x, a, b) / a, 0.0), 1.0)
    return min(max(1.0 - bt * _betacf(1.0 - x, b, a) / b, 0.0), 1.0)


# Above this many denominator degrees of freedom x = df2 / (df2 + z) rounds towards 1 and the
# incomplete beta degrades (wrong in the first digit by df2 = 1e15). Measured against mpmath for
# df1 <= 30, the shifted chi-square limit is accurate to 3e-8 from here and to 1e-13 from
# df2 = 1e10; its error grows with df1.
_F_LARGE_DF2 = 4e6


def f_survival(f_stat: float, df1: int, df2: float) -> float:
    """Upper-tail probability ``P(F_{df1, df2} >= f_stat)``.

    Measured against mpmath for ``df1 <= 30``: relative error below 1e-7 when the probability is
    under 0.99, and absolute error below 1e-5 closer to 1.
    """
    if f_stat <= 0.0:
        return 1.0
    if df1 <= 0 or df2 <= 0.0:
        return 0.0
    z = df1 * f_stat
    if math.isinf(z):
        return 0.0
    if df2 >= _F_LARGE_DF2:
        # I_x(a, b) -> Q(b, (a + (b - 1) / 2) * -log x) as a grows, with a = df2 / 2,
        # b = df1 / 2 and -log x = log1p(z / df2), the leading term of DiDonato & Morris
        # (1992) BGRAT; Q(df1 / 2, w) = chi2_survival(2 w, df1).
        shift = df2 + 0.5 * df1 - 1.0
        return chi2_survival(shift * math.log1p(z / df2), df1)
    x = df2 / (df2 + z)
    return float(_betainc(x, 0.5 * df2, 0.5 * df1))


class MultiCupedSums(NamedTuple):
    """Per-arm sufficient statistics for multivariate CUPED: outcome Y and covariate vector X."""

    name: str
    is_control: bool
    n: int
    y_sum: float
    y_sum_sq: float
    x_sums: Sequence[float]
    x_gram: Sequence[Sequence[float]]
    xy_sums: Sequence[float]


def validate_covariate_names(
    covariate_names: Sequence[str] | None,
    p: int,
) -> list[str]:
    """Validate optional ``covariate_names`` of length ``p`` and return normalized names."""
    if covariate_names is None:
        return [f"x{j + 1}" for j in range(p)]
    if isinstance(covariate_names, (str, bytes)) or not isinstance(covariate_names, Sequence):
        raise ValueError("covariate_names must be a list of non-empty distinct strings.")
    if len(covariate_names) != p:
        raise ValueError(
            f"covariate_names length ({len(covariate_names)}) must match covariate dimension ({p})."
        )
    cleaned: list[str] = []
    seen: set[str] = set()
    for idx, raw in enumerate(covariate_names):
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"covariate_names[{idx}] must be a non-empty string.")
        name = raw.strip()
        if name in seen:
            raise ValueError(f"Duplicate name {name!r} in covariate_names.")
        seen.add(name)
        cleaned.append(name)
    return cleaned


def _check_finite_scalar(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number.")
    check_aggregate_magnitude(value, what)
    return float(value)


def validate_multivariate_cuped_aggregates(
    n: int,
    y_sum: float,
    y_sum_sq: float,
    x_sums: Sequence[float],
    x_gram: Sequence[Sequence[float]],
    xy_sums: Sequence[float],
    *,
    label: str = "variant",
) -> tuple[float, np.ndarray, np.ndarray]:
    """Validate multivariate CUPED sufficient statistics and return centered ``(s_yy, s_xx, s_xy)``.

    Enforces ``n >= 2``, finite numeric inputs within magnitude bounds, exact shapes
    ``(p,)``, ``(p, p)``, ``(p,)``, symmetry of ``covariate_gram``, non-negative centered
    sums of squares, pairwise Cauchy-Schwarz bounds, and positive semi-definiteness of the
    ``(p + 1) x (p + 1)`` centered augmented Gram matrix (up to scale-invariant rounding tolerance).
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise ValueError(f"{label}: CUPED requires at least 2 visitors, got {n!r}.")

    y_s = _check_finite_scalar(y_sum, f"{label}: outcome_sum")
    y_sq = _check_finite_scalar(y_sum_sq, f"{label}: outcome_sum_squares")

    if isinstance(x_sums, (str, bytes)) or not isinstance(x_sums, Sequence) or len(x_sums) == 0:
        raise ValueError(f"{label}: covariate_sums must be a non-empty list of finite numbers.")
    p = len(x_sums)
    if isinstance(xy_sums, (str, bytes)) or not isinstance(xy_sums, Sequence) or len(xy_sums) != p:
        raise ValueError(
            f"{label}: outcome_covariate_sums must be a list of length {p} matching covariate_sums."
        )
    if isinstance(x_gram, (str, bytes)) or not isinstance(x_gram, Sequence) or len(x_gram) != p:
        raise ValueError(
            f"{label}: covariate_gram must be a {p}x{p} symmetric matrix matching covariate_sums."
        )

    x_arr = np.empty(p, dtype=float)
    xy_arr = np.empty(p, dtype=float)
    gram = np.empty((p, p), dtype=float)
    for j in range(p):
        x_arr[j] = _check_finite_scalar(x_sums[j], f"{label}: covariate_sums[{j}]")
        xy_arr[j] = _check_finite_scalar(xy_sums[j], f"{label}: outcome_covariate_sums[{j}]")
        row = x_gram[j]
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) != p:
            raise ValueError(f"{label}: covariate_gram row {j} must be a list of length {p}.")
        for k in range(p):
            gram[j, k] = _check_finite_scalar(row[k], f"{label}: covariate_gram[{j}][{k}]")

    for j in range(p):
        for k in range(j + 1, p):
            g_jk = float(gram[j, k])
            g_kj = float(gram[k, j])
            sym_tol = 1e-9 * max(abs(g_jk), abs(g_kj), 1.0)
            if abs(g_jk - g_kj) > sym_tol:
                raise ValueError(
                    f"{label}: covariate_gram must be symmetric "
                    f"(entry [{j}][{k}]={g_jk} differs from [{k}][{j}]={g_kj})."
                )
    gram = 0.5 * (gram + gram.T)

    ulps = max(_rounding_ss_tolerance(n), _CONSISTENCY_FLOOR)
    y_mean = y_s / n
    y_scale = max(abs(y_sq), abs(y_mean * y_s))
    tol_y = ulps * y_scale
    s_yy_raw = y_sq - y_mean * y_s
    if y_sq < 0.0 or s_yy_raw < -tol_y:
        raise ValueError(
            f"{label}: outcome sum of squares ({y_sum_sq}) is inconsistent with "
            f"outcome sum ({y_sum}) and visitors ({n})."
        )
    s_yy = max(s_yy_raw, 0.0)

    x_means = x_arr / n
    x_scales = np.empty(p, dtype=float)
    tol_x = np.empty(p, dtype=float)
    for j in range(p):
        g_jj = float(gram[j, j])
        x_scale_j = max(abs(g_jj), abs(float(x_means[j]) * float(x_arr[j])))
        x_scales[j] = x_scale_j
        tol_x_j = ulps * x_scale_j
        tol_x[j] = tol_x_j
        s_xx_jj_raw = g_jj - float(x_means[j]) * float(x_arr[j])
        if g_jj < 0.0 or s_xx_jj_raw < -tol_x_j:
            raise ValueError(
                f"{label}: covariate_gram[{j}][{j}] ({g_jj}) is inconsistent with "
                f"covariate_sums[{j}] ({float(x_arr[j])}) and visitors ({n})."
            )

    s_xx = gram - np.outer(x_means, x_arr)
    s_xx = 0.5 * (s_xx + s_xx.T)
    for j in range(p):
        if s_xx[j, j] < 0.0:
            s_xx[j, j] = 0.0
    s_xy = xy_arr - y_mean * x_arr

    # Pairwise Cauchy-Schwarz checks (identical to single-covariate CUPED when p == 1).
    sqrt_y = math.sqrt(s_yy + tol_y)
    sqrt_y_scale = math.sqrt(y_scale)
    for j in range(p):
        sqrt_xj = math.sqrt(float(s_xx[j, j]) + float(tol_x[j]))
        sqrt_xj_scale = math.sqrt(float(x_scales[j]))
        if abs(float(s_xy[j])) > sqrt_y * sqrt_xj + ulps * sqrt_y_scale * sqrt_xj_scale:
            raise ValueError(
                f"{label}: outcome_covariate_sums[{j}] ({float(xy_arr[j])}) violates "
                "Cauchy-Schwarz bounds for the given outcome and covariate sums."
            )
        for k in range(j + 1, p):
            sqrt_xk = math.sqrt(float(s_xx[k, k]) + float(tol_x[k]))
            sqrt_xk_scale = math.sqrt(float(x_scales[k]))
            if abs(float(s_xx[j, k])) > sqrt_xj * sqrt_xk + ulps * sqrt_xj_scale * sqrt_xk_scale:
                raise ValueError(
                    f"{label}: covariate_gram[{j}][{k}] ({float(gram[j, k])}) violates "
                    "Cauchy-Schwarz bounds for the given covariate sums."
                )

    # Scale-invariant PSD check on the (p + 1) x (p + 1) centered augmented Gram matrix.
    if p >= 2:
        aug = np.empty((p + 1, p + 1), dtype=float)
        aug[0, 0] = s_yy
        aug[0, 1:] = s_xy
        aug[1:, 0] = s_xy
        aug[1:, 1:] = s_xx
        tols = np.empty(p + 1, dtype=float)
        tols[0] = tol_y
        tols[1:] = tol_x
        diag_reg = np.diag(aug) + (p + 1) * tols
        for a in range(p + 1):
            if diag_reg[a] == 0.0 and bool(np.any(aug[a, :] != 0.0)):
                raise ValueError(
                    f"{label}: covariate/outcome centered Gram matrix is not positive semi-definite."
                )
        pos = np.flatnonzero(diag_reg > 0.0)
        if pos.size >= 2:
            inv_d = 1.0 / np.sqrt(diag_reg[pos])
            aug_reg = aug[np.ix_(pos, pos)].copy()
            aug_reg[np.arange(pos.size), np.arange(pos.size)] = diag_reg[pos]
            norm_mat = (aug_reg * inv_d[:, None]) * inv_d[None, :]
            norm_mat = 0.5 * (norm_mat + norm_mat.T)
            min_eig = float(np.linalg.eigvalsh(norm_mat)[0])
            if min_eig < -1e-7:
                raise ValueError(
                    f"{label}: covariate/outcome centered Gram matrix is not positive "
                    f"semi-definite (normalized minimum eigenvalue {min_eig:.3e})."
                )

    return float(s_yy), s_xx, s_xy


def _solve_scaled_ols(
    pooled_s_xx: np.ndarray,
    pooled_s_xy: np.ndarray,
    pooled_s_yy: float,
    y_tol: float,
    x_tol: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Scale-invariant pseudoinverse OLS solve ``S_XX theta = S_XY`` via standardized eigendecomposition."""
    p = pooled_s_xy.size
    theta = np.zeros(p, dtype=float)
    y_has_var = pooled_s_yy > y_tol
    active = np.flatnonzero(np.diag(pooled_s_xx) > x_tol)
    if not y_has_var or active.size == 0:
        return theta, 0

    s_xx_act = pooled_s_xx[np.ix_(active, active)]
    s_xy_act = pooled_s_xy[active]
    d = np.sqrt(np.diag(s_xx_act))
    inv_d = 1.0 / d
    r_xx = (s_xx_act * inv_d[:, None]) * inv_d[None, :]
    r_xx = 0.5 * (r_xx + r_xx.T)
    r_xy = s_xy_act * inv_d

    eigvals, eigvecs = np.linalg.eigh(r_xx)
    max_eig = float(eigvals[-1])
    if max_eig <= 0.0:
        return theta, 0
    keep = eigvals > 1e-10 * max_eig
    effective_rank = int(np.count_nonzero(keep))
    if effective_rank == 0:
        return theta, 0

    v_k = eigvecs[:, keep]
    theta_scaled = v_k @ ((v_k.T @ r_xy) / eigvals[keep])
    theta[active] = theta_scaled * inv_d
    return theta, effective_rank


def _krishnamoorthy_yu_df(parts: list[tuple[np.ndarray, int]]) -> float:
    """Degrees of freedom of Hotelling's T^2 with unequal arm covariances.

    ``parts`` holds each arm's covariance of the mean, whitened by their sum, and its size
    (Krishnamoorthy & Yu, 2004). Equals ``n1 + n2 - 2`` for equal sizes and covariances, and
    falls towards the smaller arm's ``n - 1`` as that arm dominates the variance.
    """
    q = parts[0][0].shape[0]
    spread = sum((float(np.trace(a @ a)) + float(np.trace(a)) ** 2) / (n - 1) for a, n in parts)
    return q * (q + 1) / spread


def _multivariate_balance_diagnostics(
    control: _CentredArm | None,
    treatments: Sequence[_CentredArm],
    pooled_s_xx: np.ndarray,
    pooled_dof: int,
) -> tuple[float, list[float]]:
    """Bonferroni-adjusted joint Hotelling T^2 / F balance p-value and per-covariate z-test p-values."""
    p = pooled_s_xx.shape[0]
    min_joint_p = 1.0
    per_cov_p = [1.0] * p
    if control is None or not treatments:
        return min_joint_p, per_cov_p

    cn, cx_sxx, cx_tol = control.n, control.s_xx, control.x_tol
    c_cov_mean = cx_sxx / (cn * (cn - 1))
    n_treat = len(treatments)

    for treatment in treatments:
        tn, tx_sxx, tx_tol = treatment.n, treatment.s_xx, treatment.x_tol
        d = treatment.x_offset - control.x_offset
        v_mat = c_cov_mean + tx_sxx / (tn * (tn - 1))
        v_mat = 0.5 * (v_mat + v_mat.T)
        diag_v = np.diag(v_mat)

        is_const = np.empty(p, dtype=bool)
        mean_tol = np.empty(p, dtype=float)
        for j in range(p):
            se_sq = float(diag_v[j])
            const_j = (
                float(cx_sxx[j, j]) <= float(cx_tol[j]) and float(tx_sxx[j, j]) <= float(tx_tol[j])
            ) or se_sq <= 0.0
            is_const[j] = const_j
            mean_tol[j] = _constant_covariate_threshold(control, treatment, j)

        # Per-covariate univariate normal z-test (matches single-covariate CUPED identically).
        for j in range(p):
            diff_j = float(d[j])
            if bool(is_const[j]):
                raw_pj = 1.0 if abs(diff_j) <= float(mean_tol[j]) else 0.0
            else:
                z = diff_j / math.sqrt(float(diag_v[j]))
                raw_pj = normal_two_sided_p(z)
            per_cov_p[j] = min(per_cov_p[j], min(1.0, raw_pj * n_treat))

        # Joint balance test on non-constant covariates; constant covariates with
        # |diff| <= mean_tol are excluded, while a real deterministic shift yields p = 0.
        if bool(np.any(is_const & (np.abs(d) > mean_tol))):
            raw_joint = 0.0
        else:
            pos = np.flatnonzero(~is_const)
            if pos.size == 0:
                raw_joint = 1.0
            else:
                # An arm with no more rows than covariates has a singular covariance, which
                # would leave its own variance out of some directions. Pool all arms instead.
                pooled = pos.size > 1 and min(cn, tn) <= pos.size
                if pooled:
                    v_mat = pooled_s_xx / pooled_dof * (1.0 / cn + 1.0 / tn)
                    v_mat = 0.5 * (v_mat + v_mat.T)
                inv_sd = 1.0 / np.sqrt(np.diag(v_mat)[pos])
                d_std = d[pos] * inv_sd
                corr_v = (v_mat[np.ix_(pos, pos)] * inv_sd[:, None]) * inv_sd[None, :]
                corr_v = 0.5 * (corr_v + corr_v.T)
                eigvals, eigvecs = np.linalg.eigh(corr_v)
                max_eig = float(eigvals[-1])
                if max_eig <= 0.0:
                    raw_joint = 1.0 if float(np.linalg.norm(d_std)) == 0.0 else 0.0
                else:
                    keep = eigvals > 1e-10 * max_eig
                    dropped_imbalance = False
                    for m in np.flatnonzero(~keep):
                        proj_m = abs(float(eigvecs[:, m] @ d_std))
                        lam_m = max(float(eigvals[m]), 0.0)
                        if proj_m > max(1e-2, 10.0 * math.sqrt(lam_m)):
                            dropped_imbalance = True
                            break
                    if dropped_imbalance:
                        raw_joint = 0.0
                    else:
                        proj = eigvecs[:, keep].T @ d_std
                        wald_stat = float(np.sum((proj * proj) / eigvals[keep]))
                        df_v = int(np.count_nonzero(keep))
                        nu: float = pooled_dof
                        if df_v > 1 and not pooled:
                            white = eigvecs[:, keep] / np.sqrt(eigvals[keep])
                            nu = _krishnamoorthy_yu_df(
                                [
                                    (white.T @ (part * np.outer(inv_sd, inv_sd)) @ white, n)
                                    for part, n in (
                                        (c_cov_mean[np.ix_(pos, pos)], cn),
                                        (tx_sxx[np.ix_(pos, pos)] / (tn * (tn - 1)), tn),
                                    )
                                ]
                            )
                        if df_v == 1:
                            raw_joint = normal_two_sided_p(math.sqrt(max(wald_stat, 0.0)))
                        else:
                            # nu > df_v - 1 holds for both choices of nu.
                            df2 = nu - df_v + 1
                            f_stat = (df2 / (nu * df_v)) * wald_stat
                            raw_joint = f_survival(f_stat, df_v, df2)

        min_joint_p = min(min_joint_p, min(1.0, raw_joint * n_treat))

    return float(min_joint_p), [float(pv) for pv in per_cov_p]


def _per_covariate_diagnostics(
    names: list[str],
    theta: np.ndarray,
    x_pool: np.ndarray,
    pooled_s_yy: float,
    pooled_s_xx: np.ndarray,
    pooled_s_xy: np.ndarray,
    y_tol: float,
    x_tol: np.ndarray,
    per_cov_balance_p: list[float],
) -> list[dict[str, Any]]:
    y_has_var = pooled_s_yy > y_tol
    out: list[dict[str, Any]] = []
    for j, cov_name in enumerate(names):
        s_xx_jj = float(pooled_s_xx[j, j])
        if y_has_var and s_xx_jj > float(x_tol[j]):
            r_j = float(pooled_s_xy[j]) / math.sqrt(s_xx_jj) / math.sqrt(pooled_s_yy)
            marg_r2 = min(r_j * r_j, 1.0)
        else:
            marg_r2 = 0.0
        out.append(
            {
                "name": cov_name,
                "theta": float(theta[j]),
                "pooled_mean": float(x_pool[j]),
                "marginal_r_squared": float(marg_r2),
                "balance_p_value": float(per_cov_balance_p[j]),
            }
        )
    return out


def compute_multivariate_cuped_adjustment(
    variants: list[MultiCupedSums],
    *,
    covariate_names: Sequence[str] | None = None,
) -> tuple[dict[str, CupedArm], dict[str, Any]]:
    """Compute multivariate CUPED-adjusted arm moments and diagnostics, with a slope per arm.

    Solves each arm's within-arm OLS problem ``S_XX,k theta_k = S_XY,k`` in standardized
    coordinates via eigendecomposition/SVD pseudoinverse so collinear or differently scaled
    covariates are handled cleanly (see :func:`compute_cuped_adjustment` for why per arm). For
    ``p == 1`` this reproduces :func:`compute_cuped_adjustment` to machine precision. Each
    arm's residual sum of squares is scaled by ``(n_k - 1) / (n_k - 1 - r_k)`` for the
    ``r_k`` slopes fitted on it, so adjusted variances remain unbiased.
    """
    if not variants:
        raise ValueError("Multivariate CUPED requires at least 2 variants.")

    first_sums = variants[0].x_sums
    if (
        isinstance(first_sums, (str, bytes))
        or not isinstance(first_sums, Sequence)
        or not first_sums
    ):
        raise ValueError(
            f"Variant {variants[0].name!r}: covariate_sums must be a non-empty list of finite numbers."
        )
    p = len(first_sums)
    names = validate_covariate_names(covariate_names, p)

    arms: list[_CentredArm] = []
    for entry in variants:
        if (
            isinstance(entry.x_sums, (str, bytes))
            or not isinstance(entry.x_sums, Sequence)
            or len(entry.x_sums) != p
        ):
            raise ValueError(
                f"Variant {entry.name!r}: covariate_sums length must match other variants ({p})."
            )
        s_yy, s_xx, s_xy = validate_multivariate_cuped_aggregates(
            entry.n,
            entry.y_sum,
            entry.y_sum_sq,
            entry.x_sums,
            entry.x_gram,
            entry.xy_sums,
            label=f"Variant {entry.name!r}",
        )
        x_sums_arr = np.asarray(entry.x_sums, dtype=float)
        x_bar = x_sums_arr / entry.n
        tol = _rounding_ss_tolerance(entry.n)
        gram_diag = np.array([abs(float(entry.x_gram[j][j])) for j in range(p)], dtype=float)
        arms.append(
            _CentredArm(
                entry.name,
                entry.is_control,
                entry.n,
                entry.y_sum / entry.n,
                s_yy,
                x_bar,
                x_bar,
                x_sums_arr,
                s_xx,
                s_xy,
                y_tol=tol * abs(entry.y_sum_sq),
                x_tol=tol * gram_diag,
                x_mean_floor=np.zeros(p),
            )
        )
    return _adjust_multivariate(arms, np.zeros(p), names)


def _adjust_multivariate(
    arms: Sequence[_CentredArm], origin: np.ndarray, names: list[str]
) -> tuple[dict[str, CupedArm], dict[str, Any]]:
    p = origin.size
    pooled = _pool_arms(arms)
    total_n, pool_offset, pooled_s_yy, pooled_s_xx, pooled_s_xy, y_tol, x_tol = pooled
    pooled_dof = total_n - len(arms)
    x_pool = origin + pool_offset
    y_has_var = pooled_s_yy > y_tol

    fits = [_solve_scaled_ols(arm.s_xx, arm.s_xy, arm.s_yy, arm.y_tol, arm.x_tol) for arm in arms]
    thetas = [theta for theta, _ in fits]
    effective_rank = max(rank for _, rank in fits)
    loadings = _pool_loadings(arms, thetas, pooled)
    spread = _slope_spread_vars(arms, loadings)
    control_terms = _control_terms(arms, thetas, total_n)

    arm_stats: dict[str, CupedArm] = {}
    total_adj_ss_raw = 0.0
    total_adj_ss = 0.0
    control: _CentredArm | None = None
    treatments: list[_CentredArm] = []

    for arm, (theta, rank), extra, loading, (c_cov, c_spread) in zip(
        arms, fits, spread, loadings, control_terms, strict=True
    ):
        n, s_yy, s_xx, s_xy = arm.n, arm.s_yy, arm.s_xx, arm.s_xy
        adj_mean = arm.y_mean - float(theta @ (arm.x_offset - pool_offset))
        adj_ss_raw = max(
            s_yy - 2.0 * float(theta @ s_xy) + float(theta @ (s_xx @ theta)),
            0.0,
        )
        residual_ss = _residual_ss(arm, adj_ss_raw, rank)
        adj_ss = residual_ss + extra * (n - 1)
        adj_var = adj_ss / (n - 1)
        var_theta_x = max(float(theta @ (s_xx @ theta)), 0.0) / (n * (n - 1))
        theta_x_se = math.sqrt(var_theta_x) if var_theta_x > 0.0 else 0.0
        arm_stats[arm.name] = CupedArm(
            float(adj_mean),
            float(adj_var),
            float(adj_ss),
            n,
            float(theta_x_se),
            tuple(float(a) for a in loading),
            _dof_scale(arm, rank),
            c_cov,
            c_spread,
        )
        total_adj_ss_raw += adj_ss_raw
        total_adj_ss += residual_ss

        if arm.is_control:
            control = arm
        else:
            treatments.append(arm)

    if y_has_var and effective_rank > 0:
        r_squared = min(max(1.0 - total_adj_ss_raw / pooled_s_yy, 0.0), 1.0)
        adjusted_r_squared = 1.0 - total_adj_ss / pooled_s_yy
        var_red_pct = _variance_reduction_pct(arms, arm_stats)
        leakage = _covariate_leakage_suspected(total_adj_ss, pooled_s_yy)
    else:
        r_squared = 0.0
        adjusted_r_squared = 0.0
        var_red_pct = 0.0
        leakage = False

    min_balance_p, per_cov_balance_p = _multivariate_balance_diagnostics(
        control, treatments, pooled_s_xx, pooled_dof
    )
    control_theta = _control_theta(arms, thetas)
    per_cov_diag = _per_covariate_diagnostics(
        names,
        control_theta,
        x_pool,
        pooled_s_yy,
        pooled_s_xx,
        pooled_s_xy,
        y_tol,
        x_tol,
        per_cov_balance_p,
    )

    diagnostics: dict[str, Any] = {
        "enabled": True,
        "n_covariates": p,
        "effective_rank": effective_rank,
        "cross_fitted": False,
        "folds": None,
        "theta": [float(t) for t in control_theta],
        "theta_by_arm": {
            arm.name: [float(t) for t in theta] for arm, theta in zip(arms, thetas, strict=True)
        },
        "r_squared": float(r_squared),
        "adjusted_r_squared": float(adjusted_r_squared),
        "variance_reduction_pct": float(var_red_pct),
        "pooled_covariate_mean": [float(m) for m in x_pool],
        "covariate_balance_p_value": float(min_balance_p),
        "covariate_imbalanced": bool(min_balance_p < 0.001),
        "covariate_leakage_suspected": leakage,
        "covariates": per_cov_diag,
    }
    return arm_stats, diagnostics


# Overflow shows up as inf or NaN moments, which the engine rejects by name.
@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def compute_cross_fitted_cuped(
    arms_data: Sequence[tuple[str, bool, np.ndarray, np.ndarray]],
    *,
    n_folds: int,
    seed: int = 7,
    covariate_names: Sequence[str] | None = None,
) -> tuple[dict[str, CupedArm], dict[str, Any]]:
    """Compute K-fold cross-fitted CUPED-adjusted arm moments and diagnostics on row-level data.

    Stratifies fold assignment by arm using ``np.random.default_rng(seed)``, fits each arm's
    own OLS slope ``theta_k^{(-f)}`` (see :func:`compute_cuped_adjustment`) and the pooled
    mean ``x_pool^{(-f)}`` strictly on the ``K - 1`` training folds, and evaluates adjusted
    outcomes out-of-fold. Prevents in-sample variance-reduction optimism and preserves Type I
    error even with many noisy covariates.
    """
    if isinstance(n_folds, bool) or not isinstance(n_folds, int) or n_folds < 2:
        raise ValueError(f"cuped_folds must be an integer >= 2, got {n_folds!r}.")
    if len(arms_data) < 2:
        raise ValueError("Cross-fitted CUPED requires at least 2 variants.")

    parsed_arms: list[tuple[str, bool, np.ndarray, np.ndarray]] = []
    seen_names: set[str] = set()
    p: int | None = None
    for name, is_ctrl, raw_y, raw_x in arms_data:
        if name in seen_names:
            raise ValueError(f"Duplicate variant name {name!r} in cross-fitted CUPED.")
        seen_names.add(name)
        y_arr = np.asarray(raw_y, dtype=float)
        x_arr = np.asarray(raw_x, dtype=float)
        if y_arr.ndim != 1:
            raise ValueError(f"Variant {name!r}: outcome array must be 1D.")
        if x_arr.ndim == 1:
            x_arr = x_arr[:, None]
        if x_arr.ndim != 2 or x_arr.shape[0] != y_arr.size or x_arr.shape[1] < 1:
            raise ValueError(
                f"Variant {name!r}: covariate array shape {x_arr.shape} does not match outcomes ({y_arr.size},)."
            )
        if p is None:
            p = int(x_arr.shape[1])
        elif int(x_arr.shape[1]) != p:
            raise ValueError(
                f"Variant {name!r}: covariate dimension ({x_arr.shape[1]}) differs from {p}."
            )
        if not np.isfinite(y_arr).all() or not np.isfinite(x_arr).all():
            raise ValueError(f"Variant {name!r}: cross-fitted CUPED requires finite values.")
        if y_arr.size < max(2, n_folds):
            raise ValueError(
                f"Variant {name!r} has {y_arr.size} observations, fewer than --cuped-folds={n_folds}."
            )
        parsed_arms.append((name, is_ctrl, y_arr, x_arr))

    assert p is not None
    names = validate_covariate_names(covariate_names, p)
    n_arms = len(parsed_arms)

    rng = np.random.default_rng(seed)
    fold_ids: dict[str, np.ndarray] = {}
    for name, _, y_arr, _ in parsed_arms:
        n_k = y_arr.size
        perm = rng.permutation(n_k)
        fids = np.empty(n_k, dtype=np.intp)
        fids[perm] = np.arange(n_k) % n_folds
        fold_ids[name] = fids

    y_adj_by_arm: dict[str, np.ndarray] = {
        name: np.empty(y_arr.size, dtype=float) for name, _, y_arr, _ in parsed_arms
    }
    g_hat_by_arm: dict[str, np.ndarray] = {
        name: np.empty(y_arr.size, dtype=float) for name, _, y_arr, _ in parsed_arms
    }

    fold_thetas: list[list[np.ndarray]] = []
    fold_ranks: list[int] = []

    for f in range(n_folds):
        # Centre about the training-fold origin, so large covariate offsets lose no precision.
        x_origin_f = np.mean(
            np.vstack([x_arr[fold_ids[name] != f] for name, _, _, x_arr in parsed_arms]),
            axis=0,
        )
        train_arms = [
            _centre_rows(
                name,
                is_ctrl,
                y_arr[fold_ids[name] != f],
                x_arr[fold_ids[name] != f],
                x_origin_f,
            )
            for name, is_ctrl, y_arr, x_arr in parsed_arms
        ]
        train = _pool_arms(train_arms)
        thetas_f: list[np.ndarray] = []
        rank_f = 0
        for arm in train_arms:
            theta_k, rank_k = _solve_scaled_ols(arm.s_xx, arm.s_xy, arm.s_yy, arm.y_tol, arm.x_tol)
            _check_slope_dof(arm, rank_k, f"the training folds of {n_folds}-fold cross-fitting")
            thetas_f.append(theta_k)
            rank_f = max(rank_f, rank_k)
        fold_thetas.append(thetas_f)
        fold_ranks.append(rank_f)

        for (name, _, y_arr, x_arr), theta_f in zip(parsed_arms, thetas_f, strict=True):
            val_mask = fold_ids[name] == f
            g_val = ((x_arr[val_mask] - x_origin_f) - train.x_offset) @ theta_f
            g_hat_by_arm[name][val_mask] = g_val
            y_adj_by_arm[name][val_mask] = y_arr[val_mask] - g_val

    # Full-sample moments for diagnostics and balance test, plus out-of-fold CupedArm summaries.
    x_origin_all = np.mean(np.vstack([x_arr for _, _, _, x_arr in parsed_arms]), axis=0)
    arms = [
        _centre_rows(name, is_ctrl, y_arr, x_arr, x_origin_all)
        for name, is_ctrl, y_arr, x_arr in parsed_arms
    ]
    pooled = _pool_arms(arms)
    total_n, pool_offset, pooled_s_yy, pooled_s_xx, pooled_s_xy, y_tol, x_tol = pooled
    thetas = list(np.mean(fold_thetas, axis=0))
    loadings = _pool_loadings(arms, thetas, pooled)
    spread = _slope_spread_vars(arms, loadings)
    control_terms = _control_terms(arms, thetas, total_n)
    arm_stats: dict[str, CupedArm] = {}
    total_adj_ss = 0.0
    # Each fold adjusts about its own training means, which shifts every residual in that fold
    # by the same constant. That shift is cross-fitting noise, not outcome the covariates
    # missed, so the leakage check sums residuals centred within each validation fold.
    total_within_fold_ss = 0.0
    control: _CentredArm | None = None
    treatments: list[_CentredArm] = []

    for arm, extra, loading, (c_cov, c_spread) in zip(
        arms, spread, loadings, control_terms, strict=True
    ):
        n_k = arm.n
        y_adj = y_adj_by_arm[arm.name]
        g_hat = g_hat_by_arm[arm.name]
        # Centred like the outcomes, so an unadjusted arm's two sums of squares agree.
        adj_mean, adj_c = _centre_values(y_adj)
        oof_ss = float(adj_c @ adj_c)
        adj_ss = oof_ss + extra * (n_k - 1)
        adj_var = adj_ss / (n_k - 1)
        _, g_c = _centre_values(g_hat)
        var_g = float(g_c @ g_c) / (n_k * (n_k - 1))
        theta_x_se = math.sqrt(var_g) if var_g > 0.0 else 0.0
        arm_stats[arm.name] = CupedArm(
            adj_mean,
            adj_var,
            adj_ss,
            n_k,
            theta_x_se,
            tuple(float(a) for a in loading),
            control_cov=c_cov,
            control_spread=c_spread,
        )
        total_adj_ss += oof_ss
        if n_k > n_folds:
            within_ss = 0.0
            for f in range(n_folds):
                _, fold_c = _centre_values(y_adj[fold_ids[arm.name] == f])
                within_ss += float(fold_c @ fold_c)
            # Centring each fold spends one degree of freedom per fold; rescale to n - 1
            # like the pooled outcome sum of squares it is compared with.
            total_within_fold_ss += within_ss * (n_k - 1) / (n_k - n_folds)
        else:
            total_within_fold_ss += oof_ss

        if arm.is_control:
            control = arm
        else:
            treatments.append(arm)

    x_pool = x_origin_all + pool_offset
    theta_avg = _control_theta(arms, thetas)
    effective_rank = int(round(float(np.mean(fold_ranks))))
    # With no usable covariate in any fold the outcomes are unadjusted: exactly no reduction.
    if pooled_s_yy > y_tol and any(fold_ranks):
        oof_r2 = 1.0 - total_adj_ss / pooled_s_yy
        r_squared = min(max(oof_r2, 0.0), 1.0)
        var_red_pct = _variance_reduction_pct(arms, arm_stats)
        leakage = _covariate_leakage_suspected(total_within_fold_ss, pooled_s_yy)
    else:
        oof_r2 = 0.0
        r_squared = 0.0
        var_red_pct = 0.0
        leakage = False

    min_balance_p, per_cov_balance_p = _multivariate_balance_diagnostics(
        control, treatments, pooled_s_xx, total_n - n_arms
    )
    per_cov_diag = _per_covariate_diagnostics(
        names,
        theta_avg,
        x_pool,
        pooled_s_yy,
        pooled_s_xx,
        pooled_s_xy,
        y_tol,
        x_tol,
        per_cov_balance_p,
    )

    diagnostics: dict[str, Any] = {
        "enabled": True,
        "n_covariates": p,
        "effective_rank": effective_rank,
        "cross_fitted": True,
        "folds": int(n_folds),
        "theta": float(theta_avg[0]) if p == 1 else [float(t) for t in theta_avg],
        "theta_by_arm": {
            arm.name: float(theta[0]) if p == 1 else [float(t) for t in theta]
            for arm, theta in zip(arms, thetas, strict=True)
        },
        "r_squared": float(r_squared),
        "adjusted_r_squared": float(oof_r2),
        "variance_reduction_pct": float(var_red_pct),
        "pooled_covariate_mean": float(x_pool[0]) if p == 1 else [float(m) for m in x_pool],
        "covariate_balance_p_value": float(min_balance_p),
        "covariate_imbalanced": bool(min_balance_p < 0.001),
        "covariate_leakage_suspected": leakage,
        "covariates": per_cov_diag,
    }
    return arm_stats, diagnostics


CORRECTIONS = ("none", "bonferroni", "holm", "bh", "ebh")
# Error rate each correction controls at ``alpha``.
CORRECTION_ERROR_RATES = {
    "none": "none",
    "bonferroni": "fwer",
    "holm": "fwer",
    "bh": "fdr",
    "ebh": "fdr",
}


def adjust_p_values(p_values: list[float], correction: str) -> list[float]:
    """Multiplicity-adjusted p-values, in input order.

    ``holm`` is the Holm (1979) step-down and ``bh`` the Benjamini-Hochberg (1995) step-up,
    each made monotone in the raw p-value, so a hypothesis is rejected at level ``alpha``
    exactly when its adjusted p-value is ``<= alpha``. Matches statsmodels ``multipletests``
    (``holm``, ``fdr_bh``, ``bonferroni``). A NaN p-value stays NaN and still counts towards
    ``m``, ranked after every real one, so it leaves the others as if it were 1 (where
    statsmodels' ``fdr_bh`` would turn every result into NaN).
    """
    m = len(p_values)
    if correction == "none":
        return list(p_values)
    if correction == "bonferroni":
        return [p if math.isnan(p) else min(1.0, p * m) for p in p_values]
    order = sorted((i for i in range(m) if not math.isnan(p_values[i])), key=lambda i: p_values[i])
    adjusted = list(p_values)
    if correction == "holm":
        running = 0.0
        for rank, i in enumerate(order):  # smallest first; multiplier m, m-1, ..., 1
            running = max(running, min(1.0, (m - rank) * p_values[i]))
            adjusted[i] = running
        return adjusted
    if correction == "bh":
        running = 1.0
        for rank in range(len(order) - 1, -1, -1):  # largest first; multiplier m/k
            i = order[rank]
            # p / (k/m) rather than p * m / k: never rounds below the raw p-value.
            running = min(running, p_values[i] / ((rank + 1) / m))
            adjusted[i] = running
        return adjusted
    raise ValueError(
        f"Unknown correction {correction!r}; expected one of {', '.join(CORRECTIONS)}."
    )


def e_bh_adjusted_p_values(e_values: list[float]) -> list[float]:
    """e-BH (Wang & Ramdas 2022) adjusted p-values from e-values, in input order.

    e-BH rejects the k* largest e-values, k* = max{k : e_(k) >= m / (alpha k)}. That is
    Benjamini-Hochberg applied to ``min(1, 1/e)``, and it controls the FDR at ``alpha`` under
    any dependence between the e-values. Decide with :func:`e_value_threshold`, which applies
    the rule to the e-values themselves; these p-values can round to one ulp above ``alpha``
    at an exact tie.
    """
    return adjust_p_values([min(1.0, 1.0 / e) if e > 0 else 1.0 for e in e_values], "bh")


def e_value_threshold(e_values: list[float], alpha: float, correction: str) -> float:
    """The e-value cut-off ``correction`` applies to these e-values at level ``alpha``.

    Hypothesis ``i`` is rejected exactly when ``e_values[i] >= threshold``. The rule runs on
    the e-values, never on rounded ``1/e`` p-values, so an exact tie such as ``e = m/alpha``
    is decided the way the procedure states it. With ``m`` e-values, ranked largest first:

    - ``none``: ``1/alpha``; ``bonferroni``: ``1/(alpha/m)``.
    - ``holm``: step down while ``e_(k) >= 1/(alpha/(m-k+1))``; with ``r`` rejections the
      cut-off is ``1/(alpha/max(m-r, 1))``. The first step is Bonferroni's.
    - ``bh`` and ``ebh``: e-BH (Wang & Ramdas 2022), ``k* = max{k : e_(k) >= 1/(alpha k/m)}``
      and the cut-off ``1/(alpha max(k*, 1)/m)``.

    Every cut-off is ``1/(alpha * a / b)`` for integers ``a, b``, so ``bonferroni``'s
    matches the Bonferroni-only releases bit for bit. NaN e-values are never rejected.
    """
    m = max(len(e_values), 1)
    if correction == "none":
        return 1.0 / alpha
    if correction == "bonferroni":
        return 1.0 / (alpha / m)
    ranked = sorted((e for e in e_values if not math.isnan(e)), reverse=True)
    if correction == "holm":
        rejected = 0
        while rejected < len(ranked) and ranked[rejected] >= 1.0 / (alpha / (m - rejected)):
            rejected += 1
        return 1.0 / (alpha / max(m - rejected, 1))
    if correction in {"bh", "ebh"}:
        k_star = max(
            (k for k in range(1, len(ranked) + 1) if ranked[k - 1] >= 1.0 / (alpha * k / m)),
            default=0,
        )
        return 1.0 / (alpha * max(k_star, 1) / m)
    raise ValueError(
        f"Unknown correction {correction!r}; expected one of {', '.join(CORRECTIONS)}."
    )


def default_sequential_tau(
    metric: str, control_mean: float, treatment_mean: float, se: float = 0.0
) -> float:
    """Default mSPRT mixing scale ``tau``, shared by ``analyze`` and the planners.

    10% of the average absolute mean of the two arms, for every metric. Averaging rather than
    taking the larger mean keeps tau from growing with the difference under test: for same-sign
    means ``max(|c|, |t|) = |average| + |t - c| / 2``, which inflated the type-I error. A control
    of 0 and one of 1e-6 give nearly the same test (issues #95, #101), so a zero-control
    error-rate guardrail can still detect a regression.

    ARPU and ratios have a unit (a currency, say), so tau carries it, with no absolute floor:
    rescaling the data by ``k`` rescales tau by ``k`` and leaves the verdict unchanged (issues
    #81, #93). Only when both means are 0 does it fall back to 10% of the standard error ``se``.
    Means so small that 5% of them underflows give a tau of 0, not that fallback (issue #287).

    A conversion rate has no unit, so an absolute floor of 1e-6 is harmless. It only matters
    when both rates are (nearly) 0, and taking the maximum keeps tau continuous there.
    """
    average_scale = 0.05 * (abs(control_mean) + abs(treatment_mean))
    if metric == "conversion_rate":
        return max(average_scale, 1e-6)
    if control_mean == 0 and treatment_mean == 0:
        return 0.1 * se
    return average_scale


def default_sequential_tau_is_degenerate(
    metric: str, control_mean: float, treatment_mean: float
) -> bool:
    """Whether ``default_sequential_tau`` fell back to a floor instead of the data's scale.

    True when both means are 0 (an ARPU or ratio tau then comes from the standard error, or is
    0) or a conversion tau is at its 1e-6 floor. Such a tau says nothing about the effect sizes
    to expect, so ``--state`` does not fix it for later looks (nor one from sparse conversions;
    see ``engine._default_tau_is_pinnable``).
    """
    average_scale = 0.05 * (abs(control_mean) + abs(treatment_mean))
    if metric == "conversion_rate":
        return average_scale <= 1e-6
    return average_scale == 0.0


# Share of the per-user standard deviation sqrt(p (1 - p)) below which a conversion
# guardrail's default tau does not fall. It overtakes 10% of the rate below a ~1% average rate.
GUARDRAIL_TAU_SD_SHARE = 0.01


def default_guardrail_sequential_tau(
    metric: str, control_mean: float, treatment_mean: float, se: float = 0.0
) -> float:
    """Default mSPRT mixing scale ``tau`` for a statistical guardrail (issue #106).

    Guardrails at rare rates (errors, crashes) guard against large relative jumps, often from a
    control of about 0. There 10% of the rate shrinks as ``p`` while the noise shrinks only as
    ``sqrt(p)``, so detecting a rise from a zero control took about 55 events. For conversion
    rates tau is therefore at least 1% of the per-user standard deviation at the average rate,
    ``0.01 * sqrt(p (1 - p))``. That floor only binds below a ~1% average rate, so guardrails
    at common rates keep ``default_sequential_tau`` exactly.

    Like the 10% default it depends on the data only through the average of the two rates.
    With equal arm sizes that average carries no information on their difference under the
    null; with uneven arms it does, a little. It is checked against a tau fixed in advance at
    the true rate across balanced and uneven splits in ``tests/test_sequential_tau.py``.
    ARPU and ratio guardrails use ``default_sequential_tau`` unchanged.
    """
    tau = default_sequential_tau(metric, control_mean, treatment_mean, se)
    if metric != "conversion_rate":
        return tau
    average = 0.5 * (control_mean + treatment_mean)
    return max(tau, GUARDRAIL_TAU_SD_SHARE * math.sqrt(average * (1.0 - average)))

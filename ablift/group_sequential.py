"""Group-sequential boundaries from a Lan-DeMets alpha-spending function.

A group-sequential test looks at the data a few times, at information fractions
``0 < t_1 < ... < t_K <= 1`` of a planned maximum sample size, and rejects H0 at the first
look where ``|Z_k| >= c_k``. The spending function ``alpha(t)`` sets how much of the type I
error may be spent by information ``t`` (Lan & DeMets 1983): each boundary ``c_k`` solves

    P(|Z_j| < c_j for j < k, |Z_k| >= c_k) = alpha(t_k) - alpha(t_{k-1})    under H0,

so the boundaries depend only on the looks already taken, and the looks need not be equally
spaced or fixed in number. ``alpha(1) = alpha``, so a look at the planned maximum spends the
rest.

The probabilities come from the recursive numerical integration of Armitage, McPherson & Rowe
(1969) on the grid of Jennison & Turnbull (2000, section 19.2): ``Z_k sqrt(t_k)`` is a Brownian
motion with drift, so the density of ``Z_k`` on the continuation region is one integral of the
density at the look before.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .planning import DurationPlan, _msprt_conversion_variances, allocate_split
from .state import (
    _ARM_FIELDS,
    _CONFIG_FIELDS,
    _COUNT_ARM_FIELDS,
    _CUPED_SETTINGS_FIELDS,
    COUNT_FIELDS,
    STATE_SCHEMA_VERSION,
    LookHistory,
    StateError,
    _count,
    _cuped_settings,
    _is_int,
    _is_number,
    _is_str_list,
    _uses_cuped,
)

if TYPE_CHECKING:
    from .models import AnalysisInput, AnalysisResult, ComparisonResult

SPENDING_FUNCTIONS = ("obrien-fleming", "pocock")

# Grid density of Jennison & Turnbull (2000, section 19.2.1). They report r = 16 accurate to
# about 1e-6 in the error probabilities; 32 keeps boundaries well inside the 1e-3 of published
# tables at a cost of milliseconds. Closely spaced looks need a finer grid (see _grid_density).
_GRID_R = 32
# The smallest share of the information so far a look must add, (t_k - t_{k-1}) / t_k. Below it
# the transition density between looks is too narrow to integrate on a grid of practical size,
# and a look that close to the one before adds nothing worth analyzing.
MIN_INFORMATION_STEP = 1e-3
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
# Where _log_upper_tail switches from erfc to the asymptotic series. erfc is still accurate
# here, and the series truncated after its x^-10 term is within 10395 x^-12 (2e-14) relative.
_ASYMPTOTIC_TAIL_FROM = 30.0
# Beyond |z| = 38 the normal tail underflows to 0, so no boundary after the first look is ever
# larger. The first look's crossing probability is a closed-form tail, taken in logs, so its
# bracket doubles from here instead.
_MAX_CRITICAL = 38.0


def alpha_spent(t: float, alpha: float, spending: str) -> float:
    """Cumulative two-sided type I error the spending function allows by information ``t``.

    Each side spends ``alpha / 2`` by Lan & DeMets' one-sided functions, as gsDesign, rpact and
    DeMets & Lan (1994) do for a symmetric two-sided test. ``obrien-fleming``: ``2 (2 - 2
    Phi(z_{1 - alpha/4} / sqrt(t)))``, which spends almost nothing early. ``pocock``: ``alpha
    log(1 + (e - 1) t)``, which spends evenly.
    """
    return alpha if t >= 1.0 else math.exp(_log_alpha_spent(t, alpha, spending))


def _log_alpha_spent(t: float, alpha: float, spending: str) -> float:
    """``log(alpha_spent(t, alpha, spending))``, finite where ``alpha_spent`` underflows to 0.

    An early O'Brien-Fleming look at a small ``alpha`` spends less than the smallest float
    (``4 (1 - Phi(38.5))`` at ``t = 0.01``, ``alpha = 2.4e-4``), yet its boundary is finite.
    """
    if t <= 0.0:
        return -math.inf
    if t >= 1.0:
        return math.log(alpha)
    if spending == "obrien-fleming":
        z = -NormalDist().inv_cdf(alpha / 4.0)
        return math.log(4.0) + float(_log_upper_tail(np.array([z / math.sqrt(t)]))[0])
    if spending == "pocock":
        return math.log(alpha) + math.log(math.log1p((math.e - 1.0) * t))
    raise ValueError(f"spending must be one of {', '.join(SPENDING_FUNCTIONS)}, got {spending!r}.")


def _upper_tail(x: np.ndarray) -> np.ndarray:
    """``1 - Phi(x)`` elementwise, accurate in both tails until it underflows near ``x = 38``."""
    return np.array([0.5 * math.erfc(v / math.sqrt(2.0)) for v in x.ravel()]).reshape(x.shape)


def _log_upper_tail(x: np.ndarray) -> np.ndarray:
    """``log(1 - Phi(x))`` elementwise, finite for every finite ``x``.

    Past ``_ASYMPTOTIC_TAIL_FROM`` it is the asymptotic series ``log(phi(x) / x) + log(1 - x^-2
    + 3 x^-4 - 15 x^-6 + 105 x^-8 - 945 x^-10)`` (Abramowitz & Stegun 26.2.12).
    """
    # Below 0 the tail is near 1, so take log1p of the other tail, 1 - Phi(|x|).
    tail = _upper_tail(np.abs(x))
    with np.errstate(divide="ignore"):
        out = np.where(x < 0.0, np.log1p(-tail), np.log(tail))
    far = x > _ASYMPTOTIC_TAIL_FROM
    if far.any():
        v = x[far]
        w = 1.0 / (v * v)
        series = 1.0 + w * (-1.0 + w * (3.0 + w * (-15.0 + w * (105.0 - 945.0 * w))))
        out[far] = -0.5 * v * v - np.log(v) - _LOG_SQRT_2PI + np.log(series)
    return out


def _grid_density(fractions: Sequence[float]) -> int:
    """The grid parameter ``r`` that resolves every transition between ``fractions``.

    The density of ``Z_k`` given ``Z_{k-1}`` has standard deviation ``sqrt((t_k - t_{k-1}) /
    t_k)`` on the ``Z_k`` scale (and a wider one on the ``Z_{k-1}`` scale). The grid's central
    spacing, ``3 / (2 r)``, is kept below a third of the narrowest such deviation.
    """
    narrowest = min(
        (math.sqrt((t - prev) / t) for prev, t in itertools.pairwise(fractions)), default=1.0
    )
    return max(_GRID_R, math.ceil(4.5 / narrowest))


def _grid(mean: float, low: float, high: float, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Points and Simpson weights for integrating over ``(low, high)``, centred on ``mean``.

    Jennison & Turnbull (2000, section 19.2.1): uniform spacing within 3 of the mean and
    logarithmic spacing out to ``3 + 4 log r`` beyond it, cut at the boundaries, with the
    midpoints added for Simpson's rule.
    """
    i = np.arange(1, 6 * r, dtype=float)
    x = np.where(
        i < r,
        mean - 3.0 - 4.0 * np.log(r / i),
        np.where(
            i <= 5 * r,
            mean - 3.0 + 3.0 * (i - r) / (2.0 * r),
            mean + 3.0 + 4.0 * np.log(r / np.maximum(6 * r - i, 1.0)),
        ),
    )
    inside = x[(x > low) & (x < high)]
    ends = [v for v in (low, high) if math.isfinite(v)]
    odd = np.unique(np.concatenate([inside, ends])) if ends else inside
    if odd.size < 2:
        odd = np.array([low, high])
    mids = 0.5 * (odd[:-1] + odd[1:])
    points = np.empty(2 * odd.size - 1)
    points[0::2], points[1::2] = odd, mids
    widths = odd[1:] - odd[:-1]
    weights = np.zeros_like(points)
    weights[0:-1:2] += widths / 6.0
    weights[2::2] += widths / 6.0
    weights[1::2] = 4.0 * widths / 6.0
    return points, weights


class _Recursion:
    """The density of ``Z_k`` on the continuation region, look by look.

    ``drift`` is ``theta sqrt(I_max)``: ``Z_k`` has mean ``drift sqrt(t_k)`` (0 under H0).
    """

    def __init__(self, drift: float = 0.0, r: int = _GRID_R) -> None:
        self.drift = drift
        self.r = r
        self.t_prev = 0.0
        self.points: np.ndarray | None = None
        self.mass: np.ndarray | None = None  # weight times density at each point

    def crossing(self, t: float, critical: float) -> tuple[float, float]:
        """P(stopped at no earlier look, Z at ``t`` >= ``critical``), and the same <= -critical."""
        if not math.isfinite(critical):
            return 0.0, 0.0
        if self.points is None:
            mean = self.drift * math.sqrt(t)
            upper = _upper_tail(np.array([critical - mean]))[0]
            lower = _upper_tail(np.array([critical + mean]))[0]
            return float(upper), float(lower)
        assert self.mass is not None
        dt = t - self.t_prev
        shift = self.points * math.sqrt(self.t_prev) + self.drift * dt
        sd = math.sqrt(dt)
        cut = critical * math.sqrt(t)
        upper = float(self.mass @ _upper_tail((cut - shift) / sd))
        lower = float(self.mass @ _upper_tail((cut + shift) / sd))
        return upper, lower

    def log_crossing(self, t: float, critical: float) -> float:
        """``log`` of the sum of ``crossing``'s two probabilities.

        Finite at the first look, a closed-form tail, however small. At later looks the grid's
        tails underflow near ``critical = 38``, where it is ``-inf``.
        """
        if self.points is None and math.isfinite(critical):
            mean = self.drift * math.sqrt(t)
            tails = _log_upper_tail(np.array([critical - mean, critical + mean]))
            return float(np.logaddexp(tails[0], tails[1]))
        upper, lower = self.crossing(t, critical)
        spent = upper + lower
        return math.log(spent) if spent > 0.0 else -math.inf

    def advance(self, t: float, critical: float) -> None:
        """Move to the look at ``t``, continuing where ``|Z| < critical``."""
        points, weights = _grid(self.drift * math.sqrt(t), -critical, critical, self.r)
        if self.points is None:
            density = _INV_SQRT_2PI * np.exp(-0.5 * (points - self.drift * math.sqrt(t)) ** 2)
        else:
            assert self.mass is not None
            dt = t - self.t_prev
            sd = math.sqrt(dt)
            u = (
                points[:, None] * math.sqrt(t)
                - self.points[None, :] * math.sqrt(self.t_prev)
                - self.drift * dt
            ) / sd
            density = (math.sqrt(t) / sd) * _INV_SQRT_2PI * (np.exp(-0.5 * u * u) @ self.mass)
        self.points, self.mass, self.t_prev = points, weights * density, t


def _bracketed_root(
    f: Callable[[float], float], low: float, high: float, tol: float
) -> tuple[float, float]:
    """Shrink ``[low, high]``, where ``f(low) > 0 >= f(high)``, to width ``tol`` around a root.

    The Illinois variant of false position (superlinear for the smooth functions here), with
    bisection wherever ``f`` is infinite. Returns the final ``(low, high)``, so a caller can
    keep the end on the side it needs.
    """
    f_low, f_high = f(low), f(high)
    side = 0
    for _ in range(200):
        if high - low <= tol:
            break
        if math.isfinite(f_low) and math.isfinite(f_high) and f_low != f_high:
            mid = high - f_high * (high - low) / (f_high - f_low)
            if not low < mid < high:
                mid = 0.5 * (low + high)
        else:
            mid = 0.5 * (low + high)
        f_mid = f(mid)
        if f_mid > 0.0:
            low, f_low = mid, f_mid
            if side == 1:
                f_high *= 0.5
            side = 1
        else:
            high, f_high = mid, f_mid
            if side == -1:
                f_low *= 0.5
            side = -1
    return low, high


def _solve_critical(recursion: _Recursion, t: float, log_target: float) -> float:
    """The ``c`` at which the two-sided crossing probability at ``t`` is ``exp(log_target)``.

    In logs: an early O'Brien-Fleming look can spend less than the smallest float, and the
    first look's boundary is then found however large it is. A later look whose target
    underflows gets ``inf`` and one whose boundary would pass ``_MAX_CRITICAL`` gets that, as
    the grid's tails underflow there.
    """
    first = recursion.points is None
    if log_target == -math.inf or (not first and math.exp(log_target) == 0.0):
        return math.inf

    def excess(c: float) -> float:
        return recursion.log_crossing(t, c) - log_target

    if excess(0.0) <= 0.0:
        return 0.0
    high = _MAX_CRITICAL
    while excess(high) > 0.0:
        if not first:
            return _MAX_CRITICAL
        high *= 2.0
    low, high = _bracketed_root(excess, 0.0, high, 1e-10)
    return 0.5 * (low + high)


def _log_increment(log_now: float, log_before: float) -> float:
    """``log(exp(log_now) - exp(log_before))``, ``-inf`` when nothing is added."""
    if log_now <= log_before:
        return -math.inf
    return log_now + math.log1p(-math.exp(log_before - log_now))


def boundaries(
    fractions: Sequence[float], alpha: float, spending: str, *, final: bool = False
) -> tuple[list[float], list[float]]:
    """Two-sided critical values ``c_k`` for looks at information ``fractions``.

    ``fractions`` must increase strictly from above 0. Spending uses ``min(t, 1)`` and the
    correlation between looks the information reached, so a test that overran its planned
    maximum stays exact. ``final`` makes the last look spend what is left of ``alpha`` whatever
    its fraction (the planned maximum sample size was reached with less information than
    planned). Returns the critical values and the cumulative alpha spent at each look. A look
    that may spend nothing (one after alpha is spent, or a later look whose share underflows to
    0) gets ``inf``: it cannot reject. The first look always spends something, so its boundary is
    finite even where the cumulative alpha it reports underflows to 0.
    """
    _check_fractions(fractions)
    recursion = _Recursion(r=_grid_density(fractions))
    critical: list[float] = []
    cumulative: list[float] = []
    log_before = -math.inf
    for k, t in enumerate(fractions):
        time = 1.0 if final and k == len(fractions) - 1 else min(t, 1.0)
        log_spent = _log_alpha_spent(time, alpha, spending)
        c = _solve_critical(recursion, t, _log_increment(log_spent, log_before))
        critical.append(c)
        cumulative.append(alpha_spent(time, alpha, spending))
        recursion.advance(t, c)
        log_before = log_spent
    return critical, cumulative


def crossing_probabilities(
    fractions: Sequence[float], critical: Sequence[float], drift: float = 0.0
) -> list[tuple[float, float]]:
    """P(first crossing at look k, above ``c_k``) and P(first crossing at k, below ``-c_k``).

    ``drift`` is the mean of ``Z`` at ``t = 1``; 0 gives the probabilities under H0.
    """
    _check_fractions(fractions)
    recursion = _Recursion(drift, _grid_density(fractions))
    out = []
    for t, c in zip(fractions, critical, strict=True):
        out.append(recursion.crossing(t, c))
        recursion.advance(t, c)
    return out


def drift_for_power(fractions: Sequence[float], critical: Sequence[float], power: float) -> float:
    """The drift at which the boundaries reject above with probability ``power``.

    The maximum sample size of a group-sequential design is ``(drift / (z_{1-alpha/2} +
    z_power))^2`` times the fixed-horizon one (the inflation factor ``R`` of Jennison & Turnbull
    2000, chapter 2). Only upper crossings count, as in the fixed-horizon sample size.
    """

    def shortfall(drift: float) -> float:
        return power - sum(up for up, _ in crossing_probabilities(fractions, critical, drift))

    high = 1.0
    while shortfall(high) > 0.0:
        high *= 2.0
    low, high = _bracketed_root(shortfall, 0.0, high, 1e-10)
    return 0.5 * (low + high)


# Repeated p-values below this are reported as it.
_P_FLOOR = 1e-300


def repeated_p_value(
    fractions: Sequence[float],
    z: float,
    alpha: float,
    critical: float,
    spending: str,
    *,
    final: bool = False,
) -> float:
    """The smallest level at which the boundaries over ``fractions`` reject ``z`` at the last.

    The repeated p-value of Jennison & Turnbull (2000, section 9.1): boundaries from the same
    spending function at level ``a`` reject ``|z|`` exactly when ``a`` is at least it. ``critical``
    is the boundary at ``alpha``, so the p-value is at most ``alpha`` exactly when ``|z| >=
    critical``, whatever the rounding in the search.
    """
    z = abs(z)

    def margin(log_level: float) -> float:
        """Positive while the boundary at ``exp(log_level)`` does not reject ``z``."""
        return boundaries(fractions, math.exp(log_level), spending, final=final)[0][-1] - z

    crossed = z >= critical
    if crossed:
        low, high = math.log(_P_FLOOR), math.log(alpha)
        if margin(low) <= 0.0:
            return _P_FLOOR
    else:
        low, high = math.log(alpha), 0.0
        if margin(high) > 0.0:
            return 1.0
    # The level that rejects (high), within a relative 1e-6 of the smallest one. exp(log(alpha))
    # need not be alpha, so the side of alpha is pinned to the decision.
    p = math.exp(_bracketed_root(margin, low, high, 1e-6)[1])
    return min(p, alpha) if crossed else max(p, math.nextafter(alpha, 1.0))


def _power_design(
    fractions: Sequence[float], critical: Sequence[float], power: float, scale: float = 1.0
) -> tuple[float, float]:
    """The drift that reaches ``power``, and the expected stopping fraction at that drift.

    The statistic is ``scale * W`` with ``W`` of unit variance, so it rejects when ``|W| >= c /
    scale``: ``scale`` is ``sd_true / se_test`` for a test whose standard error is not the
    estimator's true one (1 when it is).
    """
    scaled = [c / scale for c in critical]
    drift = drift_for_power(fractions, scaled, power)
    stops = [up + low for up, low in crossing_probabilities(fractions, scaled, drift)]
    expected = sum(p * t for p, t in zip(stops, fractions, strict=True)) + (1.0 - sum(stops))
    return drift, expected


def group_sequential_duration(
    fixed: DurationPlan, *, looks: int, spending: str, daily_total_traffic: int
) -> DurationPlan:
    """The maximum sample size of a group-sequential test with ``looks`` equal looks.

    ``fixed`` is the fixed-horizon plan for the same assumptions; its Bonferroni alpha per
    comparison is the level the boundaries are computed at, as in ``analyze``. For ARPU the
    plan is ``R`` times the fixed one, ``R = (drift / (z_{1-alpha/2} + z_power))^2`` (Jennison &
    Turnbull 2000, chapter 2). A conversion test's standard error is the larger of the pooled
    null and the unpooled one, as in ``analyze`` (``sequential_conversion_se``), so its maximum
    sample size is solved for that statistic directly: with a skewed split or a large lift the
    two-proportion plan scaled by ``R`` would fall short of the power asked for.
    """
    if isinstance(looks, bool) or not isinstance(looks, int) or not 1 <= looks <= MAX_LOOKS:
        raise ValueError(f"looks must be a whole number from 1 to {MAX_LOOKS}, got {looks!r}.")
    if spending not in SPENDING_FUNCTIONS:
        raise ValueError(
            f"spending must be one of {', '.join(SPENDING_FUNCTIONS)}, got {spending!r}."
        )
    assert fixed.n_per_variant is not None and fixed.n_total is not None
    alpha = fixed.diagnostics["alpha_per_comparison"]
    power = fixed.assumptions["power"]
    fractions = [k / looks for k in range(1, looks + 1)]
    critical, _ = boundaries(fractions, alpha, spending)
    proportions = fixed.assumptions.get("expected_split")
    n_variants = fixed.assumptions["n_variants"]
    if fixed.assumptions["metric"] == "conversion_rate":
        p1, p2 = fixed.diagnostics["p_control"], fixed.diagnostics["p_treatment"]
        variance_factor = 1.0 - fixed.assumptions.get("cuped_r_squared", 0.0)
        weights = (
            [(1.0, 1.0)] if proportions is None else [(proportions[0], p) for p in proportions[1:]]
        )
        required, expected = 0.0, 1.0
        for w_c, w_t in weights:
            v_test, v_true = _msprt_conversion_variances(p1, p2, w_c, w_t)
            drift, stop = _power_design(fractions, critical, power, math.sqrt(v_true / v_test))
            n = drift**2 * v_true * variance_factor / (p2 - p1) ** 2
            if n > required:
                required, expected = n, stop
    else:
        drift, expected = _power_design(fractions, critical, power)
        z_fixed = NormalDist().inv_cdf(1.0 - alpha / 2.0) + NormalDist().inv_cdf(power)
        inflation = (drift / z_fixed) ** 2
        required = inflation * (fixed.n_per_variant if proportions is None else fixed.n_total)
    if proportions is None:
        n_per_variant = max(2, math.ceil(required))
        n_by_variant = [n_per_variant] * n_variants
        n_total = n_per_variant * n_variants
        estimated_days = n_per_variant / (daily_total_traffic / n_variants)
    else:
        n_by_variant = allocate_split(required, proportions)
        n_total = sum(n_by_variant)
        n_per_variant = n_by_variant[0]
        estimated_days = n_total / daily_total_traffic
    return DurationPlan(
        method=GROUP_SEQUENTIAL,
        estimated_days=estimated_days,
        n_per_variant=n_per_variant,
        n_by_variant=n_by_variant,
        n_total=n_total,
        assumptions={**fixed.assumptions, "looks": looks, "spending": spending},
        diagnostics={
            **fixed.diagnostics,
            "fixed_horizon_n_per_variant": fixed.n_per_variant,
            "fixed_horizon_n_total": fixed.n_total,
            "group_sequential_inflation": n_total / fixed.n_total,
            "critical_values": critical,
            "expected_n_total_at_mde": expected * n_total,
            "note": (
                "Maximum sample size for looks at equal fractions of n_total; pass n_total to "
                "'analyze --method group-sequential --max-n-total'. The test stops at the first "
                "look past its boundary, after expected_n_total_at_mde visitors on average when "
                "the true effect is the MDE."
            ),
        },
    )


def _check_fractions(fractions: Sequence[float]) -> None:
    previous = 0.0
    for t in fractions:
        if not (math.isfinite(t) and t > previous):
            raise ValueError(
                f"Information fractions must increase strictly from above 0, got {list(fractions)}."
            )
        if (t - previous) / t < MIN_INFORMATION_STEP:
            raise ValueError(
                f"Each look must add at least {MIN_INFORMATION_STEP:.1%} of the information so "
                f"far, got {list(fractions)}."
            )
        previous = t


GROUP_SEQUENTIAL = "group-sequential"
DEFAULT_SPENDING = "obrien-fleming"
# The corrections whose per-comparison alpha the boundaries can be computed at.
CORRECTIONS = ("none", "bonferroni")
MAX_LOOKS = 50

_REQUIRED = (
    "state_schema_version",
    "method",
    *_CONFIG_FIELDS,
    "treatments",
    "spending",
    "max_n_total",
    "created_at",
    "looks",
)
_LOOK_FIELDS = ("look_number", "timestamp", "arms", "n_total", "final_look", "comparisons")
_COMPARISON_NUMBERS = {
    "information_fraction",
    "alpha_spent",
    "z",
    "repeated_p_value",
    "absolute_lift",
}
_COMPARISON_INTERVAL = {"ci_low", "ci_high", "running_ci_low", "running_ci_high"}  # or null
# p_value and significant are both null for an ARPU arm with fewer than 2 visitors (#243).
_COMPARISON_FIELDS = {
    *_COMPARISON_NUMBERS,
    *_COMPARISON_INTERVAL,
    "critical_value",
    "p_value",
    "significant",
}


def _information(visitors: dict[str, int], control: str, treatment: str) -> float:
    """A comparison's information in visitors, ``1 / (1/n_c + 1/n_t)`` (0 with an empty arm)."""
    n_c, n_t = visitors[control], visitors[treatment]
    return 0.0 if n_c <= 0 or n_t <= 0 else 1.0 / (1.0 / n_c + 1.0 / n_t)


def information_fractions(
    looks: Sequence[dict[str, int]], control: str, treatment: str, max_n_total: int
) -> list[float]:
    """Each look's information fraction for one comparison, from its visitors per arm.

    The planned maximum information is what the comparison would have at ``max_n_total`` with
    the first look's traffic split, so at the first look the fraction is ``n_total /
    max_n_total``, and while the split holds it stays the share of the planned visitors. When
    the split changes (a ramp from 90/10 to 50/50, say), information stops growing in step with
    visitors, and the fraction follows the information: a boundary spent on the visitor count
    would then be computed for the wrong correlation between looks.
    """
    first = looks[0]
    planned = _information(first, control, treatment) * max_n_total / sum(first.values())
    return [_information(arms, control, treatment) / planned for arms in looks]


class GroupSequentialHistory(LookHistory):
    """The looks of one group-sequential test, read from (and written to) ``path``.

    The first look fixes the plan (``max_n_total`` and ``spending``) with the experiment's
    configuration. Each comparison's boundaries are recomputed from its recorded information
    fractions (see ``information_fractions``), so they depend only on the looks already taken.
    The look at or past ``max_n_total`` visitors is the last, and spends what is left of alpha.

    Use: ``open`` the file, ``check`` this look against it (which sets ``critical_values``),
    pass the history to ``engine.analyze`` (which calls ``decide`` and ``look_settings``), then
    ``record`` the result and write the returned JSON to ``path``.
    """

    def __init__(self, path: str, data: dict[str, Any] | None) -> None:
        # Not LookHistory.__init__: a group-sequential test has no mSPRT tau to pin.
        self.path = path
        self._data = data
        self.mismatches: list[str] = []
        self.forced = False
        self.spending: str = DEFAULT_SPENDING if data is None else data["spending"]
        self.max_n_total: int | None = None if data is None else data["max_n_total"]
        self.n_total = 0
        self.final = False
        self.alpha_level = 0.0
        self.fractions: dict[str, list[float]] = {}
        self.critical: dict[str, list[float]] = {}
        self.spent: dict[str, list[float]] = {}
        self._own_p: dict[str, float] = {}

    @staticmethod
    def _validate_data(data: Any, path: str) -> None:
        _validate(data, path)

    @property
    def compromised(self) -> bool:
        """Never: a group-sequential look cannot be forced past a mismatch."""
        return False

    @classmethod
    def open(
        cls, path: str, *, max_n_total: int | None, spending: str | None
    ) -> GroupSequentialHistory:
        """Read ``path`` (missing: the first look) with this look's plan options.

        The first look needs ``max_n_total``; later looks take the plan from the file, and a
        plan option that disagrees with it is an error.
        """
        history = cls.load(path)
        assert isinstance(history, GroupSequentialHistory)
        if max_n_total is not None and (
            isinstance(max_n_total, bool) or not isinstance(max_n_total, int) or max_n_total < 2
        ):
            raise StateError(f"--max-n-total must be a whole number >= 2, got {max_n_total!r}.")
        if spending is not None and spending not in SPENDING_FUNCTIONS:
            raise StateError(
                f"--spending must be one of {', '.join(SPENDING_FUNCTIONS)}, got {spending!r}."
            )
        if history._data is None:
            if max_n_total is None:
                raise StateError(
                    "The first look of a group-sequential test needs --max-n-total: the planned "
                    "maximum number of visitors across all arms (n_total from 'ablift duration "
                    "--method group-sequential')."
                )
            history.max_n_total = max_n_total
            history.spending = spending or DEFAULT_SPENDING
            return history
        for flag, given, recorded in (
            ("--max-n-total", max_n_total, history.max_n_total),
            ("--spending", spending, history.spending),
        ):
            if given is not None and given != recorded:
                raise StateError(
                    f"{flag} {given} does not match the {recorded} recorded in {path} at the "
                    "first look: the plan of a group-sequential test is fixed when it starts. "
                    f"Drop {flag}, or start a new state file for a new test."
                )
        return history

    def check(self, inp: AnalysisInput, *, correction: str, force: bool) -> None:
        """Check this look continues the test, and set each comparison's fraction and boundary.

        Raises ``StateError`` when it does not: there is no ``--force``, since a boundary
        computed from a broken history controls nothing.
        """
        if force:
            raise StateError(
                "--force does not apply to --method group-sequential: its boundaries assume every "
                "look continues the same test."
            )
        if correction not in CORRECTIONS:
            raise ValueError(
                f"--method group-sequential supports the corrections {', '.join(CORRECTIONS)}, "
                f"not {correction!r}."
            )
        assert self.max_n_total is not None
        if self._data is not None:
            mismatches = self._config_mismatches(inp, correction) + self._count_mismatches(inp)
            if mismatches:
                listed = "\n".join(f"  - {m}" for m in mismatches)
                raise StateError(
                    f"This look does not continue the group-sequential test in {self.path} "
                    f"(look {self.look_number}):\n{listed}\n"
                    "Every look must analyze the cumulative data of the same experiment with the "
                    "same settings, or the boundaries no longer control the type I error."
                )
            if len(self.looks) >= MAX_LOOKS:
                raise StateError(
                    f"The test in {self.path} has had {MAX_LOOKS} looks, the most a "
                    "group-sequential test supports: its boundaries are for a few scheduled "
                    "looks. To check results continuously, start a new state file with "
                    "--method sequential, which stays valid at any number of looks."
                )
            last = self.looks[-1]
            if last["final_look"]:
                raise StateError(
                    f"The test in {self.path} reached its planned maximum (max_n_total "
                    f"{self.max_n_total}) at look {last['look_number']} and is over; that look's "
                    "verdict is final. Start a new state file for a new test."
                )
        control = next(v.name for v in inp.variants if v.is_control)
        treatments = [v.name for v in inp.variants if not v.is_control]
        visitors = [
            *(
                {arm: counts["visitors"] for arm, counts in look["arms"].items()}
                for look in self.looks
            ),
            {v.name: v.visitors for v in inp.variants},
        ]
        self.n_total = sum(visitors[-1].values())
        self.final = self.n_total >= self.max_n_total
        self.alpha_level = inp.alpha if correction == "none" else inp.alpha / len(treatments)
        for name in treatments:
            fractions = information_fractions(visitors, control, name, self.max_n_total)
            if fractions[0] <= 0.0:
                raise StateError(
                    f"The first look of {self.path} has no visitors in {control} or {name}, so "
                    "the comparison has no information to plan from."
                )
            if len(fractions) > 1 and (
                (fractions[-1] - fractions[-2]) / fractions[-1] < MIN_INFORMATION_STEP
            ):
                raise StateError(
                    f"Look {self.look_number} adds almost no information for {name} since look "
                    f"{self.look_number - 1} of {self.path} (less than "
                    f"{MIN_INFORMATION_STEP:.1%}): wait for more visitors in {control} and {name}."
                )
            self.fractions[name] = fractions
            self.critical[name], self.spent[name] = boundaries(
                fractions, self.alpha_level, self.spending, final=self.final
            )

    @property
    def critical_values(self) -> dict[str, float]:
        """Each comparison's two-sided boundary on ``|z|`` at this look (``inf``: none)."""
        return {name: critical[-1] for name, critical in self.critical.items()}

    def decide(self, comparisons: list[ComparisonResult], correction: str) -> None:
        """Set each comparison's repeated p-value and verdict, kept from its first crossing.

        A treatment that crossed its boundary at an earlier look stays significant: the design
        rejects H0 at the first crossing. ``raw_p_value`` is the smallest repeated p-value over
        the looks so far and ``p_value`` its Bonferroni adjustment, so ``significant`` is
        ``raw_p_value <= alpha_per_comparison``. A comparison with no z-statistic (an ARPU arm
        with fewer than 2 visitors) has no p-value or verdict; the ledger records it as z = 0.
        """
        m = len(comparisons)
        for comp in comparisons:
            own = repeated_p_value(
                self.fractions[comp.treatment],
                comp.test_statistic or 0.0,
                self.alpha_level,
                self.critical[comp.treatment][-1],
                self.spending,
                final=self.final,
            )
            self._own_p[comp.treatment] = own
            if comp.test_statistic is None:
                continue
            raw = min([own, *self._earlier(comp.treatment, "repeated_p_value")])
            comp.raw_p_value = raw
            comp.p_value = raw if correction == "none" else min(1.0, raw * m)
            comp.significant = raw <= self.alpha_level

    def _earlier(self, treatment: str, field: str) -> list[Any]:
        return [look["comparisons"][treatment][field] for look in self.looks]

    def _first_crossing(self, treatment: str) -> int | None:
        for look in self.looks:
            if look["comparisons"][treatment]["repeated_p_value"] <= self.alpha_level:
                return look["look_number"]
        return self.look_number if self._own_p[treatment] <= self.alpha_level else None

    def running_intervals(
        self, comparisons: list[ComparisonResult]
    ) -> dict[str, dict[str, float | None]]:
        """Per treatment, the intersection of the repeated confidence intervals so far.

        The repeated intervals cover the true difference at every look at once (Jennison &
        Turnbull 2000, chapter 9), so their running intersection does too. Null when no look
        has an interval, or when they do not overlap.
        """
        out: dict[str, dict[str, float | None]] = {}
        for comp in comparisons:
            intervals = list(
                zip(
                    self._earlier(comp.treatment, "ci_low"),
                    self._earlier(comp.treatment, "ci_high"),
                    strict=True,
                )
            )
            intervals.append((comp.ci_low, comp.ci_high))
            bounded = [(lo, hi) for lo, hi in intervals if lo is not None and hi is not None]
            low = max((lo for lo, _ in bounded), default=None)
            high = min((hi for _, hi in bounded), default=None)
            if low is None or high is None or low > high:
                low = high = None
            out[comp.treatment] = {"ci_low": low, "ci_high": high}
        return out

    def look_settings(self, comparisons: list[ComparisonResult]) -> dict[str, Any]:
        """The ``analysis_settings.group_sequential`` object for this look."""
        names = [c.treatment for c in comparisons]
        return {
            "spending": self.spending,
            "max_n_total": self.max_n_total,
            "look_number": self.look_number,
            "n_total": self.n_total,
            "final_look": self.final,
            "alpha_per_comparison": self.alpha_level,
            "information_fractions": {name: self.fractions[name][-1] for name in names},
            "alpha_spent": {name: self.spent[name][-1] for name in names},
            "critical_values": {name: _finite(self.critical[name][-1]) for name in names},
            "previous_looks": [dict(look) for look in self.looks],
            "repeated_p_values": {name: self._own_p[name] for name in names},
            "first_crossing_look": {name: self._first_crossing(name) for name in names},
            "running_intervals": self.running_intervals(comparisons),
        }

    def record(
        self,
        inp: AnalysisInput,
        result: AnalysisResult,
        *,
        correction: str,
        now: datetime | None = None,
    ) -> str:
        """The state file's new content: the history with ``result`` appended as a look."""
        gs = result.analysis_settings.group_sequential
        if gs is None:
            raise ValueError("record() needs a result analyzed with this history.")
        stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        data: dict[str, Any]
        if self._data is None:
            data = {
                "state_schema_version": STATE_SCHEMA_VERSION,
                "method": GROUP_SEQUENTIAL,
                "experiment_name": inp.experiment_name,
                "primary_metric": inp.primary_metric,
                "alpha": inp.alpha,
                "correction": correction,
                "control_variant": result.control_variant,
                "cuped": _uses_cuped(inp),
                "treatments": [c.treatment for c in result.comparisons],
                "spending": self.spending,
                "max_n_total": self.max_n_total,
                "created_at": stamp,
                "looks": [],
            }
            cuped = _cuped_settings(inp)
            if cuped is not None:
                data["cuped_settings"] = cuped
        else:
            data = {**self._data, "looks": list(self.looks)}
        fields = COUNT_FIELDS.get(inp.primary_metric, ("visitors",))
        intervals = gs["running_intervals"]
        data["looks"].append(
            {
                "look_number": self.look_number,
                "timestamp": stamp,
                "arms": {v.name: {f: _count(v, f) for f in fields} for v in inp.variants},
                "n_total": self.n_total,
                "final_look": self.final,
                "comparisons": {
                    c.treatment: {
                        "information_fraction": self.fractions[c.treatment][-1],
                        "alpha_spent": self.spent[c.treatment][-1],
                        "critical_value": _finite(self.critical[c.treatment][-1]),
                        "z": c.test_statistic or 0.0,
                        "repeated_p_value": self._own_p[c.treatment],
                        "p_value": c.p_value,
                        "significant": c.significant,
                        "absolute_lift": c.absolute_lift,
                        "ci_low": c.ci_low,
                        "ci_high": c.ci_high,
                        "running_ci_low": intervals[c.treatment]["ci_low"],
                        "running_ci_high": intervals[c.treatment]["ci_high"],
                    }
                    for c in result.comparisons
                },
            }
        )
        # Never write a file the loader (and the schema) would reject at the next look.
        _validate(data, self.path)
        return json.dumps(data, indent=2) + "\n"


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _validate(data: Any, path: str) -> None:
    """Raise ``StateError`` unless ``data`` is a group-sequential state file this module reads."""

    def fail(msg: str) -> StateError:
        return StateError(f"State file {path} is not a usable group-sequential state file: {msg}")

    if not isinstance(data, dict):
        raise fail("it must hold a JSON object.")
    if data.get("method") == "bayesian":
        raise fail(
            "it records a bayesian test; analyze it with --method bayesian, or start a new "
            "state file."
        )
    if data.get("method") != GROUP_SEQUENTIAL:
        raise fail(
            "it records a sequential (mSPRT) test; analyze it with --method sequential, or "
            "start a new state file."
        )
    version = data.get("state_schema_version")
    if version != STATE_SCHEMA_VERSION:
        raise fail(
            f"unsupported state_schema_version {version!r} (this ablift reads "
            f"{STATE_SCHEMA_VERSION!r})."
        )
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise fail(f"missing field(s) {', '.join(missing)}.")
    for key in ("experiment_name", "control_variant", "created_at"):
        if not isinstance(data[key], str):
            raise fail(f"{key} must be a string.")
    if data["primary_metric"] not in COUNT_FIELDS:
        raise fail(f"primary_metric must be one of {', '.join(COUNT_FIELDS)}.")
    if data["correction"] not in CORRECTIONS:
        raise fail(f"correction must be one of {', '.join(CORRECTIONS)}.")
    if not _is_number(data["alpha"]) or not 0 < data["alpha"] < 1:
        raise fail("alpha must be a number between 0 and 1.")
    if not isinstance(data["cuped"], bool):
        raise fail("cuped must be true or false.")
    cuped = data.get("cuped_settings")
    if cuped is not None and (
        not isinstance(cuped, dict) or set(cuped) != set(_CUPED_SETTINGS_FIELDS)
    ):
        raise fail(f"cuped_settings must have exactly {', '.join(_CUPED_SETTINGS_FIELDS)}.")
    if not _is_str_list(data["treatments"]) or not data["treatments"]:
        raise fail("treatments must be a non-empty list of variant names.")
    if data["spending"] not in SPENDING_FUNCTIONS:
        raise fail(f"spending must be one of {', '.join(SPENDING_FUNCTIONS)}.")
    if not _is_int(data["max_n_total"]) or data["max_n_total"] < 2:
        raise fail("max_n_total must be a whole number >= 2.")
    looks: Any = data["looks"]
    if not isinstance(looks, list) or not looks:
        raise fail("looks must be a non-empty list.")
    if len(looks) > MAX_LOOKS:
        raise fail(f"it records {len(looks)} looks, more than the {MAX_LOOKS} supported.")
    arms = [data["control_variant"], *data["treatments"]]
    for i, look in enumerate(cast("list[Any]", looks)):
        problem = _look_problem(look, i + 1, arms)
        if problem:
            raise fail(f"looks[{i}]{problem}")
        if look["n_total"] != sum(counts["visitors"] for counts in look["arms"].values()):
            raise fail(f"looks[{i}].n_total must be the visitors of its arms.")
        if look["final_look"] != (look["n_total"] >= data["max_n_total"]):
            raise fail(f"looks[{i}].final_look must say whether n_total reached max_n_total.")
        if i < len(looks) - 1 and look["final_look"]:
            raise fail(f"looks[{i}] is the final look, so no look may follow it.")
    visitors = [{arm: c["visitors"] for arm, c in look["arms"].items()} for look in looks]
    for name in data["treatments"]:
        fractions = information_fractions(
            visitors, data["control_variant"], name, data["max_n_total"]
        )
        recorded = [look["comparisons"][name]["information_fraction"] for look in looks]
        if recorded != fractions:
            raise fail(
                f"the information_fraction of {name} must follow from the arms' visitors and "
                "max_n_total."
            )
        try:
            _check_fractions(fractions)
        except ValueError as exc:
            raise fail(f"the looks of {name}: {exc}") from exc


def _look_problem(look: Any, number: int, arms_expected: list[str]) -> str | None:
    """What is wrong with one recorded look, or None."""
    if not isinstance(look, dict):
        return " must be an object."
    if set(look) != set(_LOOK_FIELDS):
        return f" must have exactly the fields {', '.join(_LOOK_FIELDS)}."
    if not _is_int(look["look_number"]) or look["look_number"] != number:
        return f".look_number must be {number}."
    if not isinstance(look["timestamp"], str):
        return ".timestamp must be a string."
    if not _is_int(look["n_total"]) or look["n_total"] < 1:
        return ".n_total must be a whole number >= 1."
    if not isinstance(look["final_look"], bool):
        return ".final_look must be true or false."
    arms: Any = look["arms"]
    if not isinstance(arms, dict) or set(arms) != set(arms_expected):
        return f".arms must have an entry for exactly {', '.join(arms_expected)}."
    for arm, counts in arms.items():
        if (
            not isinstance(counts, dict)
            or "visitors" not in counts
            or not set(counts) <= _ARM_FIELDS
            or not all(
                _is_int(v) and v >= 0 if k in _COUNT_ARM_FIELDS else _is_number(v)
                for k, v in counts.items()
            )
        ):
            return (
                f".arms.{arm} must map visitors (and conversions) to whole numbers >= 0, "
                "and revenue_sum, numerator_sum or denominator_sum to numbers."
            )
    comparisons: Any = look["comparisons"]
    if not isinstance(comparisons, dict) or set(comparisons) != set(arms_expected[1:]):
        return ".comparisons must have an entry for exactly the treatments."
    for name, comp in comparisons.items():
        if (
            not isinstance(comp, dict)
            or set(comp) != _COMPARISON_FIELDS
            or not (
                (comp["p_value"] is None and comp["significant"] is None)
                or (
                    _is_number(comp["p_value"])
                    and 0 <= comp["p_value"] <= 1
                    and isinstance(comp["significant"], bool)
                )
            )
            or not all(_is_number(comp[k]) for k in _COMPARISON_NUMBERS)
            or not all(comp[k] is None or _is_number(comp[k]) for k in _COMPARISON_INTERVAL)
            or not (comp["critical_value"] is None or _is_number(comp["critical_value"]))
            or not 0 <= comp["alpha_spent"] < 1
            or not 0 <= comp["repeated_p_value"] <= 1
        ):
            return (
                f".comparisons.{name} must hold numeric {', '.join(sorted(_COMPARISON_NUMBERS))} "
                "(alpha_spent and repeated_p_value in [0, 1]), critical_value as a number or "
                f"null, {', '.join(sorted(_COMPARISON_INTERVAL))} as numbers or null, and "
                "p_value in [0, 1] with significant true or false, or both null."
            )
    return None

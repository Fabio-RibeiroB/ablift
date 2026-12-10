from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from statistics import NormalDist
from typing import Any

import numpy as np

from .bayesian import sample_mean_posterior_from_moments
from .models import DEFAULT_MAX_EXPECTED_LOSS, DEFAULT_MAX_RELATIVE_EXPECTED_LOSS
from .parsing import MAX_POSTERIOR_DRAWS
from .stats import check_alpha_floor, default_sequential_tau, normal_sf


@dataclass
class DurationPlan:
    method: str
    estimated_days: float | None
    n_per_variant: int | None
    n_by_variant: list[int] | None
    n_total: int | None
    assumptions: dict
    diagnostics: dict
    clustering: dict[str, Any] | None = None
    recommended_weeks: int | None = field(init=False)
    recommended_days: int | None = field(init=False)

    def __post_init__(self) -> None:
        # Whole weeks, at least one, so every day of the week is sampled equally often (#180).
        # The 1e-9 keeps a float quotient such as 21.000000000000004 days at 3 weeks.
        if self.estimated_days is None:
            self.recommended_weeks = self.recommended_days = None
            return
        self.recommended_weeks = max(1, math.ceil(self.estimated_days / 7 - 1e-9))
        self.recommended_days = 7 * self.recommended_weeks
        if self.estimated_days < 7:
            self.diagnostics["weekly_cycle_note"] = (
                f"The sample size is reached in {self.estimated_days:.3g} days, before a full "
                "weekly cycle; run at least 7 days so every day of the week is measured."
            )


@dataclass(frozen=True)
class ClusterDesign:
    """Whole clusters of members (accounts and their users, say) are randomized together.

    ``design_effect`` is how much the variance of the ratio-metric estimate, cluster outcome
    totals over member counts, exceeds that of the same number of independently randomized
    members. With mean cluster size ``m``, coefficient of variation ``cv`` of the sizes and
    intraclass correlation ``icc`` it is ``1 + ((1 + cv**2) * m - 1) * icc`` (Eldridge, Ashby
    & Kerry 2006), which is Kish's ``1 + (m - 1) * icc`` when every cluster has ``m`` members.
    """

    icc: float
    cluster_size: float
    cluster_size_cv: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("icc", self.icc),
            ("cluster_size", self.cluster_size),
            ("cluster_size_cv", self.cluster_size_cv),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}.")
        if not (math.isfinite(self.icc) and 0.0 <= self.icc <= 1.0):
            raise ValueError(f"icc must be in [0, 1], got {self.icc!r}.")
        if not (math.isfinite(self.cluster_size) and self.cluster_size >= 1.0):
            raise ValueError(
                f"cluster_size (the mean members per cluster) must be at least 1, "
                f"got {self.cluster_size!r}."
            )
        if not (math.isfinite(self.cluster_size_cv) and self.cluster_size_cv >= 0.0):
            raise ValueError(f"cluster_size_cv must be at least 0, got {self.cluster_size_cv!r}.")
        if not math.isfinite(self.design_effect):
            raise ValueError("cluster_size and cluster_size_cv give an infinite design effect.")

    @property
    def design_effect(self) -> float:
        cv = self.cluster_size_cv
        return 1.0 + ((1.0 + cv * cv) * self.cluster_size - 1.0) * self.icc

    def summary(self, n_by_variant: Sequence[int] | None) -> dict[str, Any]:
        """The ``clustering`` output block: the design effect and whole clusters per arm."""
        clusters = (
            None
            if n_by_variant is None
            else [math.ceil(n / self.cluster_size) for n in n_by_variant]
        )
        return {
            "icc": float(self.icc),
            "cluster_size": float(self.cluster_size),
            "cluster_size_cv": float(self.cluster_size_cv),
            "design_effect": self.design_effect,
            "design_effect_formula": (
                "1 + (m - 1) * icc"
                if self.cluster_size_cv == 0.0
                else "1 + ((1 + cv^2) * m - 1) * icc"
            ),
            "clusters_by_variant": clusters,
            "clusters_total": None if clusters is None else sum(clusters),
        }


def _variance_factor(r2: float, cluster_design: ClusterDesign | None) -> tuple[float, bool]:
    """The outcome-variance multiplier, and whether CUPED or a cluster design applies one.

    A cluster-randomized test is analysed as a ratio metric on one row per cluster, which takes
    no CUPED covariates, so the two never combine.
    """
    if cluster_design is None:
        return 1.0 - r2, r2 > 0.0
    if r2 > 0.0:
        raise ValueError(
            "cuped_r_squared does not apply to a cluster-randomized plan: the ratio-metric "
            "analysis of one row per cluster takes no CUPED covariates. Set it to 0 (also in "
            "[tool.ablift])."
        )
    return cluster_design.design_effect, True


def _conversion_tau_metric(cluster_design: ClusterDesign | None) -> str:
    """The ``default_sequential_tau`` rule of the analysis a conversion plan is for.

    A clustered conversion test is analysed as a ratio metric, whose default has no 1e-6 floor.
    """
    return "conversion_rate" if cluster_design is None else "ratio"


def _clustering(
    cluster_design: ClusterDesign | None, n_by_variant: Sequence[int] | None
) -> dict[str, Any] | None:
    return None if cluster_design is None else cluster_design.summary(n_by_variant)


def _largest_remainder(floors: list[int], remainders: Sequence[Any], extra: int) -> list[int]:
    """Add a visitor to the ``extra`` arms with the largest remainders; lower index wins ties."""
    order = sorted(range(len(floors)), key=lambda i: (remainders[i], -i), reverse=True)
    for i in order[:extra]:
        floors[i] += 1
    return floors


def _integer_weights(proportions: Sequence[float]) -> list[int]:
    """The proportions as exact integer weights over one common power-of-two denominator."""
    ratios = [Fraction(p) for p in proportions]
    denominator = max(r.denominator for r in ratios)
    return [r.numerator * (denominator // r.denominator) for r in ratios]


# Below this total, apportion_n keeps its original float quotas (and their results). At
# and above it, float rounding can move a small arm's share, so quotas are exact.
_FLOAT_APPORTION_LIMIT = 2**32


def apportion_n(n_total: int, proportions: Sequence[float]) -> list[int]:
    """Allocate ``n_total`` across variants using largest-remainder apportionment.

    Below ``_FLOAT_APPORTION_LIMIT`` visitors, float quotas decide the split, as they always
    have: a 0.9/0.1 split of 5 visitors ties at 4.5/0.5 and gives [5, 0]. From that total up,
    quotas are exact integer ratios of the float proportions, so the arms always sum to
    ``n_total``, even above 2**53.
    """
    if n_total < _FLOAT_APPORTION_LIMIT:
        exact = [n_total * p for p in proportions]
        floors = [math.floor(x) for x in exact]
        remainders = [x - f for x, f in zip(exact, floors, strict=True)]
        return _largest_remainder(floors, remainders, n_total - sum(floors))
    weights = _integer_weights(proportions)
    total = sum(weights)
    split = [divmod(n_total * w, total) for w in weights]
    floors = [f for f, _ in split]
    # The exact quotas sum to n_total, so 0 <= extra < len(weights).
    return _largest_remainder(floors, [r for _, r in split], n_total - sum(floors))


# Most totals allocate_split tries inside its bracket before jumping to the top of it.
_ALLOCATE_SCAN_LIMIT = 200_000


def allocate_split(n_total_required: float, proportions: Sequence[float]) -> list[int]:
    """Smallest total, split by ``apportion_n``, giving every arm its required share.

    ``ablift power`` splits a total with the same ``apportion_n``, so feeding the planned
    total back into ``power`` reproduces these exact arm sizes.

    With ``k`` arms, arm ``i`` gets ``floor(q)`` or ``floor(q) + 1`` of its quota ``q``. The
    extra visitor needs ``frac(q) >= 1/k`` and is certain once ``frac(q) > (k-1)/k``, which
    brackets the smallest total between two closed-form totals, at most one apart for two
    arms. The bracket uses exact quotas and is widened to cover float rounding in
    ``apportion_n`` below ``_FLOAT_APPORTION_LIMIT``. When it is still wider than
    ``_ALLOCATE_SCAN_LIMIT`` (three or more arms with an arm below about one in 300,000
    visitors), the search jumps to the top of the bracket: that total gives every arm its
    share but can exceed the smallest one by up to about ``(k-2) / (k * smallest_share)``.
    """
    weights = _integer_weights(proportions)
    total = sum(weights)
    k = len(weights)
    need = [math.ceil(max(2.0, n_total_required * p)) for p in proportions]
    floor_total = max(math.ceil(n_total_required), 2 * k)
    # q >= m - 1 + 1/k  <=>  n >= ((m-1)k + 1) * total / (k * w); ceil via negated floor division.
    low = max(
        floor_total,
        *(-(-((m - 1) * k + 1) * total // (k * w)) for m, w in zip(need, weights, strict=True)),
    )
    # q > m - 1/k  <=>  n > (mk - 1) * total / (k * w).
    high = max(
        floor_total,
        *((m * k - 1) * total // (k * w) + 1 for m, w in zip(need, weights, strict=True)),
    )
    # Below _FLOAT_APPORTION_LIMIT, float remainders sum to the number of extra visitors
    # only within n * (2k + 1) * 2**-53, which moves the smallest arm's crossover by up to
    # that over its share. Widen the bracket by twice that there, plus two totals for
    # rounding; above it, the quotas are exact.
    slack = 2
    if low < _FLOAT_APPORTION_LIMIT:
        float_n = min(high, _FLOAT_APPORTION_LIMIT)
        slack += -(-float_n * (4 * k + 2) * total // (min(weights) << 53))
    low = max(floor_total, low - slack)
    high += slack
    scan = range(low, min(high, low + _ALLOCATE_SCAN_LIMIT))
    for n_total in itertools.chain(scan, itertools.count(high)):
        arms = apportion_n(n_total, proportions)
        if all(n >= m for n, m in zip(arms, need, strict=True)):
            return arms
    raise AssertionError("unreachable: itertools.count never ends")


def _resolve_split(expected_split: Sequence[float] | None, n_variants: int) -> list[float] | None:
    """Validate and normalize traffic split weights into proportions summing to 1."""
    if expected_split is None:
        return None
    if isinstance(expected_split, (str, bytes)) or not isinstance(expected_split, Sequence):
        raise ValueError(
            "expected_split must be a sequence of positive weights in variant order (control first)."
        )
    if len(expected_split) != n_variants:
        raise ValueError(
            f"expected_split has {len(expected_split)} weight(s), but n_variants is {n_variants}."
        )
    weights: list[float] = []
    for idx, raw in enumerate(expected_split):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"expected_split[{idx}] must be a positive number, got {raw!r}.")
        val = float(raw)
        if not math.isfinite(val) or val <= 0:
            raise ValueError(
                f"expected_split[{idx}] must be a finite positive number, got {raw!r}."
            )
        weights.append(val)
    total = sum(weights)
    if not math.isfinite(total) or total <= 0:
        raise ValueError("expected_split weights sum must be finite and positive.")
    proportions = [w / total for w in weights]
    if any(not math.isfinite(p) or p <= 0 or p >= 1 for p in proportions):
        raise ValueError("expected_split weights produce a degenerate traffic proportion.")
    return proportions


def _z(p: float) -> float:
    return NormalDist().inv_cdf(p)


def _validate_baseline_rate(baseline_rate: float) -> None:
    if not 0 < baseline_rate < 1:
        raise ValueError("baseline_rate must be in (0, 1).")


def _require_one_mde(relative_mde: float | None, absolute_mde: float | None) -> None:
    if (relative_mde is None) == (absolute_mde is None):
        raise ValueError("Give exactly one of relative_mde or absolute_mde.")


def _mde_assumptions(
    baseline: float, relative_mde: float | None, absolute_mde: float | None
) -> dict[str, Any]:
    """``relative_mde`` as given or implied (null at a zero baseline), plus any absolute_mde."""
    if absolute_mde is None:
        return {"relative_mde": relative_mde}
    return {
        "relative_mde": implied_relative_mde(absolute_mde, baseline),
        "absolute_mde": absolute_mde,
    }


def implied_relative_mde(absolute_mde: float, baseline: float) -> float | None:
    """``absolute_mde / baseline``, or None when no finite relative lift exists (a 0 baseline)."""
    if baseline == 0:
        return None
    relative = absolute_mde / baseline
    # A subnormal baseline such as 1e-320 overflows the ratio, and JSON has no Infinity.
    return relative if math.isfinite(relative) else None


def _effect(
    baseline_rate: float, relative_mde: float | None, absolute_mde: float | None = None
) -> tuple[float, float, float]:
    _validate_baseline_rate(baseline_rate)
    _require_one_mde(relative_mde, absolute_mde)
    p1 = baseline_rate
    if absolute_mde is None:
        assert relative_mde is not None
        if not math.isfinite(relative_mde) or relative_mde == 0:
            raise ValueError("relative_mde must be non-zero and finite.")
        p2 = baseline_rate * (1 + relative_mde)
        name, mde, allowed = "relative_mde", relative_mde, f"(-1, {1 / baseline_rate - 1:+g})"
    else:
        if not math.isfinite(absolute_mde) or absolute_mde == 0:
            raise ValueError("absolute_mde must be non-zero and finite.")
        p2 = baseline_rate + absolute_mde
        name, mde, allowed = (
            "absolute_mde",
            absolute_mde,
            f"({-baseline_rate:+g}, {1 - baseline_rate:+g})",
        )
    if not 0 < p2 < 1:
        # Clamping here used to plan for a different lift than the one asked for.
        raise ValueError(
            f"{name} {mde:+g} puts the treatment rate at {p2:g}, outside (0, 1); "
            f"with baseline_rate {baseline_rate:g} it must be in {allowed}."
        )
    return p1, p2, abs(p2 - p1)


def validate_sequential_tau(tau: float, *, default_from: str | None = None) -> float:
    """A planning tau must be positive and finite (the boundary never squares it).

    ``default_from`` names the baseline a default tau was derived from, so the error blames
    that input rather than a ``--sequential-tau`` the user never passed.
    """
    if not math.isfinite(tau) or tau <= 0:
        if default_from is not None:
            raise ValueError(
                f"{default_from} is too large or too small in magnitude to plan a sequential "
                f"test (its default sequential_tau would be {tau:g}). Rescale the values, for "
                "example to thousands of the unit; the plan does not depend on the unit."
            )
        raise ValueError(f"sequential_tau must be positive and finite, got {tau!r}.")
    return tau


def _arpu_sd(baseline_mean: float, baseline_sd: float | None, baseline_cv: float | None) -> float:
    if baseline_sd is not None and baseline_cv is not None:
        raise ValueError("Specify either baseline_sd or baseline_cv, not both.")
    if baseline_sd is None and baseline_cv is None:
        raise ValueError("Specify either baseline_sd or baseline_cv.")
    if baseline_sd is not None:
        if not math.isfinite(baseline_sd) or baseline_sd <= 0:
            raise ValueError("baseline_sd must be positive.")
        return float(baseline_sd)
    assert baseline_cv is not None
    if not math.isfinite(baseline_cv) or baseline_cv <= 0:
        raise ValueError("baseline_cv must be positive.")
    if baseline_mean == 0:
        raise ValueError(
            "baseline_cv needs a non-zero baseline_mean (sd = |mean| * cv); give the "
            "standard deviation with --baseline-sd instead."
        )
    return abs(baseline_mean) * float(baseline_cv)


def _arpu_effect(
    baseline_mean: float,
    relative_mde: float | None,
    baseline_sd: float | None = None,
    baseline_cv: float | None = None,
    absolute_mde: float | None = None,
) -> tuple[float, float, float, float]:
    _require_one_mde(relative_mde, absolute_mde)
    if not math.isfinite(baseline_mean):
        raise ValueError("baseline_mean must be finite.")
    mu1 = float(baseline_mean)
    if absolute_mde is None:
        assert relative_mde is not None
        if baseline_mean == 0:
            raise ValueError(
                "baseline_mean must be non-zero for a relative_mde; plan a zero baseline "
                "with the difference in means (--absolute-mde)."
            )
        if not math.isfinite(relative_mde) or relative_mde == 0:
            raise ValueError("relative_mde must be non-zero.")
        mu2 = mu1 * (1.0 + relative_mde)
        delta = abs(mu1 * relative_mde)
    else:
        if not math.isfinite(absolute_mde) or absolute_mde == 0:
            raise ValueError("absolute_mde must be non-zero and finite.")
        mu2 = mu1 + absolute_mde
        delta = abs(absolute_mde)
    sd = _arpu_sd(baseline_mean, baseline_sd, baseline_cv)
    if not (math.isfinite(mu2) and math.isfinite(sd) and delta > 0):
        raise ValueError(
            "baseline_mean, the MDE and the baseline sd give a planned mean or effect "
            "outside the float range; rescale the values (the plan does not depend on the unit)."
        )
    return mu1, mu2, delta, sd


def reject_zero_baseline_default_tau(baseline_mean: float) -> None:
    """The default sequential_tau scales with the arm means, so a zero baseline gives it none.

    ``analyze`` would derive it from observed means that are mostly noise around 0, so no
    default here describes the test that will run (#181).
    """
    if baseline_mean == 0:
        raise ValueError(
            "With baseline_mean 0 the default sequential_tau (10% of the average mean) has no "
            "scale; pass --sequential-tau in metric units, and the same value to analyze."
        )


def _validate_common(daily_total_traffic: int, n_variants: int, alpha: float, power: float):
    if daily_total_traffic <= 0:
        raise ValueError("daily_total_traffic must be positive.")
    if n_variants < 2:
        raise ValueError("n_variants must be at least 2 (control plus one treatment).")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1).")
    check_alpha_floor(alpha)
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1).")


# 100 years. The day search builds a list of candidate days, so an unbounded horizon such as
# 1e30 used to leak OverflowError; no real experiment runs longer than this.
MAX_PLAN_DAYS = 36_500


def _validate_bayesian_targets(
    prob_threshold: float, assurance_target: float, max_days: int, sims: int, posterior_draws: int
):
    """Reject Bayesian plan knobs no plan can honour, with ``analyze``'s message and exit code."""
    for name, value in (("prob_threshold", prob_threshold), ("assurance_target", assurance_target)):
        if isinstance(value, bool) or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError(f"{name} must be in (0, 1).")
    if isinstance(max_days, bool) or max_days < 1:
        raise ValueError("max_days must be at least 1.")
    if max_days > MAX_PLAN_DAYS:
        raise ValueError(f"max_days must be at most {MAX_PLAN_DAYS:,} (100 years), got {max_days}.")
    # Each simulated day holds two (sims, posterior_draws) float64 arrays at once.
    if sims * posterior_draws > MAX_POSTERIOR_DRAWS:
        raise ValueError(
            f"sims x posterior_draws = {sims * posterior_draws:,} is over the limit of "
            f"{MAX_POSTERIOR_DRAWS:,} simulated posterior draws; lower sims or posterior_draws "
            "(the defaults, 300 and 2,000, use 600,000)."
        )


def _validate_cuped_r_squared(cuped_r_squared: float) -> float:
    if isinstance(cuped_r_squared, bool) or not isinstance(cuped_r_squared, (int, float)):
        raise ValueError(f"cuped_r_squared must be a number in [0, 1), got {cuped_r_squared!r}.")
    r2 = float(cuped_r_squared)
    if not math.isfinite(r2) or not (0.0 <= r2 < 1.0):
        raise ValueError(f"cuped_r_squared must be in [0, 1), got {cuped_r_squared!r}.")
    return r2


def _msprt_conversion_variances(p1: float, p2: float, w1: float, w2: float) -> tuple[float, float]:
    """``(v_test, v_true)`` for the sequential conversion test at rates ``p1, p2``.

    ``v_true`` is the asymptotic variance of ``p2_hat - p1_hat``; ``v_test`` is the larger of
    the pooled null variance and ``v_true``, matching ``sequential_conversion_se``. When
    ``w1, w2`` are arm sample sizes these are variances; when they are split proportions (or
    ``1, 1`` for equal arms) these are unit variances to divide by ``n_total`` (or ``n``).
    """
    v_true = p1 * (1.0 - p1) / w1 + p2 * (1.0 - p2) / w2
    p_bar = (w1 * p1 + w2 * p2) / (w1 + w2)
    v_pool = p_bar * (1.0 - p_bar) * (1.0 / w1 + 1.0 / w2)
    return max(v_pool, v_true), v_true


def _msprt_boundary(v: float, tau: float, alpha_adj: float, *, tau_scale: float = 1.0) -> float:
    """``c`` such that the mSPRT rejects exactly when ``|delta_hat| >= c``.

    The mixture likelihood ratio sqrt(v / (v + tau**2)) exp(tau**2 d**2 / (2 v (v + tau**2)))
    reaches 1/alpha at
        c**2 = 2 v (1 + x**2) (log(1/alpha) + 0.5 log1p(1 / x**2)),   x = sqrt(v) / tau.
    It is evaluated in logs, never forming tau**2, x**2 above 1, or the ratio ``tau /
    tau_scale`` itself (an explicit tau in metric units over an sd in the same units), so no
    inputs in the float range over- or underflow partway (#160). Every term added is
    positive, so nothing cancels even with alpha within 1e-16 of 1.
    """
    s = math.sqrt(v)
    log_s = math.log(s)
    log_x = log_s - (math.log(tau) - math.log(tau_scale))
    log_inv_alpha = -math.log(alpha_adj)  # accurate even as alpha -> 1
    if log_x >= 0:  # x >= 1: write 1 + x**2 = x**2 (1 + y**2) with y = 1 / x <= 1
        y2 = math.exp(-2.0 * log_x)
        half_log1p = 0.5 * math.log1p(y2)
        log_c = log_s + log_x + half_log1p + 0.5 * math.log(2.0 * (log_inv_alpha + half_log1p))
    else:  # x < 1: 0.5 log1p(1 / x**2) = log(1 / x) + 0.5 log1p(x**2)
        half_log1p = 0.5 * math.log1p(math.exp(2.0 * log_x))
        log_c = log_s + half_log1p + 0.5 * math.log(2.0 * (log_inv_alpha - log_x + half_log1p))
    try:
        return math.exp(log_c)
    except OverflowError:  # the true c is past the largest double: zero power
        return math.inf


def _msprt_power_for_variance(
    v: float,
    delta: float,
    tau: float,
    alpha_adj: float,
    *,
    v_true: float | None = None,
    tau_scale: float = 1.0,
) -> float:
    """Probability the mSPRT has rejected when the test uses variance ``v``.

    ``v_true`` is the true variance of the difference estimator under the alternative (equal
    to ``v`` when omitted). ``tau / tau_scale`` is the mixing sd in the units of ``v`` and
    ``delta``. Evaluated at the final sample size only, which lower-bounds the probability of
    having crossed at any earlier look, so the resulting duration is slightly conservative.
    """
    c = _msprt_boundary(v, tau, alpha_adj, tau_scale=tau_scale)
    sd = math.sqrt(v if v_true is None else v_true)
    nd = NormalDist()
    return normal_sf((c - delta) / sd) + nd.cdf((-c - delta) / sd)


def _search_msprt_n(
    unit_variance: float,
    delta: float,
    tau: float,
    alpha_adj: float,
    power: float,
    *,
    unit_true_variance: float | None = None,
    tau_scale: float = 1.0,
    tau_given: bool = False,
) -> int:
    def pwr(n: int) -> float:
        v_true = None if unit_true_variance is None else unit_true_variance / n
        return _msprt_power_for_variance(
            unit_variance / n, delta, tau, alpha_adj, v_true=v_true, tau_scale=tau_scale
        )

    lo, hi = 2, 2
    while pwr(hi) < power:
        hi *= 2
        if hi > 10**12:
            if tau_given:
                raise ValueError(
                    f"No sample size up to 10^12 per arm gives the mSPRT {power:g} power with "
                    f"sequential_tau={tau:g} against an effect of {abs(delta) * tau_scale:g}: "
                    "power collapses when tau is far from the effect. Set --sequential-tau near "
                    "the effect size, or omit it to use the default."
                )
            raise ValueError("Effect is too small to detect with any realistic sample size.")
    while lo < hi:
        mid = (lo + hi) // 2
        if pwr(mid) >= power:
            hi = mid
        else:
            lo = mid + 1
    return lo


def fixed_horizon_duration_conversion(
    baseline_rate: float,
    relative_mde: float | None,
    daily_total_traffic: int,
    n_variants: int = 2,
    alpha: float = 0.05,
    power: float = 0.8,
    expected_split: Sequence[float] | None = None,
    cuped_r_squared: float = 0.0,
    absolute_mde: float | None = None,
    cluster_design: ClusterDesign | None = None,
) -> DurationPlan:
    """Classic two-sided two-proportion sample size, Bonferroni-adjusted for A/B/n.

    Only valid if you look at the data once, at the planned end date.
    """
    _validate_common(daily_total_traffic, n_variants, alpha, power)
    r2 = _validate_cuped_r_squared(cuped_r_squared)
    vf, scaled = _variance_factor(r2, cluster_design)
    proportions = _resolve_split(expected_split, n_variants)
    p1, p2, delta = _effect(baseline_rate, relative_mde, absolute_mde)
    alpha_adj = alpha / (n_variants - 1)

    z_alpha = _z(1 - alpha_adj / 2)
    z_beta = _z(power)
    if proportions is None:
        p_bar = 0.5 * (p1 + p2)
        # A clustered test is analysed as a ratio metric, whose z-test uses unpooled variances.
        null_var = (
            2 * p_bar * (1 - p_bar) if cluster_design is None else p1 * (1 - p1) + p2 * (1 - p2)
        )
        numerator = (
            z_alpha * math.sqrt(null_var) + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
        ) ** 2
        if scaled:
            numerator *= vf
        # ablift power needs at least 2 per arm; a near-perfect CUPED R² can plan fewer.
        n_per_variant = max(2, int(math.ceil(numerator / (delta**2))))
        n_by_variant = [n_per_variant] * n_variants
        n_total = n_per_variant * n_variants
        estimated_days = n_per_variant / (daily_total_traffic / n_variants)
    else:
        p_c = proportions[0]
        v_c = p1 * (1 - p1)
        v_t = p2 * (1 - p2)
        n_total_required = 0.0
        for p_j in proportions[1:]:
            p_bar = (p_c * p1 + p_j * p2) / (p_c + p_j)
            inv_sum = 1.0 / p_c + 1.0 / p_j
            null_var = (
                p_bar * (1 - p_bar) * inv_sum if cluster_design is None else v_c / p_c + v_t / p_j
            )
            numerator = (
                z_alpha * math.sqrt(null_var) + z_beta * math.sqrt(v_c / p_c + v_t / p_j)
            ) ** 2
            if scaled:
                numerator *= vf
            n_total_required = max(n_total_required, numerator / (delta**2))
        n_by_variant = allocate_split(n_total_required, proportions)
        n_total = sum(n_by_variant)
        n_per_variant = n_by_variant[0]
        estimated_days = n_total / daily_total_traffic

    assumptions: dict[str, Any] = {
        "metric": "conversion_rate",
        "baseline_rate": baseline_rate,
        **_mde_assumptions(baseline_rate, relative_mde, absolute_mde),
        "alpha": alpha,
        "power": power,
        "daily_total_traffic": daily_total_traffic,
        "n_variants": n_variants,
    }
    if proportions is not None:
        assumptions["expected_split"] = proportions
    if r2 > 0.0:
        assumptions["cuped_r_squared"] = r2

    return DurationPlan(
        method="fixed_horizon",
        estimated_days=estimated_days,
        n_per_variant=n_per_variant,
        n_by_variant=n_by_variant,
        n_total=n_total,
        assumptions=assumptions,
        clustering=_clustering(cluster_design, n_by_variant),
        diagnostics={
            "p_control": p1,
            "p_treatment": p2,
            "absolute_delta": delta,
            "alpha_per_comparison": alpha_adj,
        },
    )


def sequential_duration_conversion(
    baseline_rate: float,
    relative_mde: float | None,
    daily_total_traffic: int,
    n_variants: int = 2,
    alpha: float = 0.05,
    power: float = 0.8,
    sequential_tau: float | None = None,
    expected_split: Sequence[float] | None = None,
    cuped_r_squared: float = 0.0,
    absolute_mde: float | None = None,
    cluster_design: ClusterDesign | None = None,
) -> DurationPlan:
    """Sample size for the mSPRT used by ``ablift analyze --method sequential``.

    Finds the smallest sample size at which the always-valid test reaches the requested power
    for every treatment arm. You may look at the results as often as you like before then.
    """
    _validate_common(daily_total_traffic, n_variants, alpha, power)
    r2 = _validate_cuped_r_squared(cuped_r_squared)
    vf, scaled = _variance_factor(r2, cluster_design)
    proportions = _resolve_split(expected_split, n_variants)
    p1, p2, delta = _effect(baseline_rate, relative_mde, absolute_mde)
    alpha_adj = alpha / (n_variants - 1)
    if sequential_tau is not None:
        tau = validate_sequential_tau(sequential_tau)
    else:
        tau = validate_sequential_tau(
            default_sequential_tau(_conversion_tau_metric(cluster_design), p1, p2),
            default_from="baseline_rate",
        )

    if proportions is None:
        unit_test_var, unit_true_var = _msprt_conversion_variances(p1, p2, 1.0, 1.0)
        if cluster_design is not None:  # the ratio metric's SE is unpooled
            unit_test_var = unit_true_var
        if scaled:
            unit_test_var *= vf
            unit_true_var *= vf
        n_per_variant = _search_msprt_n(
            unit_test_var,
            p2 - p1,
            tau,
            alpha_adj,
            power,
            unit_true_variance=unit_true_var,
            tau_given=sequential_tau is not None,
        )
        n_by_variant = [n_per_variant] * n_variants
        n_total = n_per_variant * n_variants
        estimated_days = n_per_variant / (daily_total_traffic / n_variants)
    else:
        p_c = proportions[0]
        n_total_required = 0
        for p_j in proportions[1:]:
            u_test, u_true = _msprt_conversion_variances(p1, p2, p_c, p_j)
            if cluster_design is not None:
                u_test = u_true
            if scaled:
                u_test *= vf
                u_true *= vf
            n_total_required = max(
                n_total_required,
                _search_msprt_n(
                    u_test,
                    p2 - p1,
                    tau,
                    alpha_adj,
                    power,
                    unit_true_variance=u_true,
                    tau_given=sequential_tau is not None,
                ),
            )
        n_by_variant = allocate_split(n_total_required, proportions)
        n_total = sum(n_by_variant)
        n_per_variant = n_by_variant[0]
        estimated_days = n_total / daily_total_traffic

    fixed = fixed_horizon_duration_conversion(
        baseline_rate,
        relative_mde,
        daily_total_traffic,
        n_variants,
        alpha,
        power,
        expected_split=expected_split,
        cuped_r_squared=r2,
        absolute_mde=absolute_mde,
        cluster_design=cluster_design,
    )
    inflation = (
        n_per_variant / max(fixed.n_per_variant or 1, 1)
        if proportions is None
        else n_total / max(fixed.n_total or 1, 1)
    )

    assumptions: dict[str, Any] = {
        "metric": "conversion_rate",
        "baseline_rate": baseline_rate,
        **_mde_assumptions(baseline_rate, relative_mde, absolute_mde),
        "alpha": alpha,
        "power": power,
        "daily_total_traffic": daily_total_traffic,
        "n_variants": n_variants,
        "sequential_tau": tau,
    }
    if proportions is not None:
        assumptions["expected_split"] = proportions
    if r2 > 0.0:
        assumptions["cuped_r_squared"] = r2

    return DurationPlan(
        method="sequential",
        estimated_days=estimated_days,
        n_per_variant=n_per_variant,
        n_by_variant=n_by_variant,
        n_total=n_total,
        assumptions=assumptions,
        clustering=_clustering(cluster_design, n_by_variant),
        diagnostics={
            "p_control": p1,
            "p_treatment": p2,
            "absolute_delta": delta,
            "alpha_per_comparison": alpha_adj,
            "fixed_horizon_n_per_variant": fixed.n_per_variant,
            "sequential_inflation": inflation,
            "note": (
                "Upper bound: the test may stop earlier if the true effect is larger than the MDE."
            ),
        },
    )


_ASSURANCE_Z = 3.0
_MAX_ASSURANCE_BATCHES = 16


@dataclass(frozen=True)
class _Assurance:
    """A simulated assurance: ``ships`` of ``sims`` simulated experiments met the thresholds.

    ``clears_target`` is True when the estimate is at least ``_ASSURANCE_Z`` standard errors,
    taken at the target, above the target.
    """

    ships: int
    sims: int
    clears_target: bool

    @property
    def estimate(self) -> float:
        return self.ships / self.sims

    @property
    def mc_se(self) -> float:
        a = self.estimate
        return math.sqrt(a * (1.0 - a) / self.sims)


def _assurance_diagnostics(selected: _Assurance | None) -> dict[str, Any]:
    return {
        "assurance_at_selected_day": selected.estimate if selected else None,
        "assurance_mc_se": selected.mc_se if selected else None,
        "assurance_sims_at_selected_day": selected.sims if selected else None,
    }


def _estimate_assurance(target: float, ships_in_batch: Callable[[], int], sims: int) -> _Assurance:
    """Simulate batches of ``sims`` experiments until the estimate is clear of ``target``.

    The total doubles after each look until the estimate sits ``_ASSURANCE_Z`` standard errors
    (taken at ``target``) from the target, or ``_MAX_ASSURANCE_BATCHES`` batches have run. Days
    far from the target stop after one batch; only days near the boundary pay for more. A day
    still within that margin after the last batch does not clear the target, so the search favors later days.
    """
    ships, batches = 0, 0
    while True:
        for _ in range(max(batches, 1)):
            ships += ships_in_batch()
        batches = max(2 * batches, 1)
        n = batches * sims
        margin = ships / n - target
        z_se = _ASSURANCE_Z * math.sqrt(target * (1.0 - target) / n)
        if abs(margin) >= z_se or batches >= _MAX_ASSURANCE_BATCHES:
            return _Assurance(ships, n, clears_target=margin >= z_se)


def _first_day_reaching(
    target: float, days: list[int], ships_on: Callable[[int], int], sims: int
) -> tuple[int, _Assurance] | None:
    """Earliest day whose simulated assurance clears ``target``, or None within ``days``.

    ``ships_on(day)`` simulates ``sims`` experiments of that day's size and counts how many
    ship. Assurance rises with sample size, so this doubles the index until the target is
    cleared and then bisects, needing O(log len(days)) days instead of one per day.
    """
    cache: dict[int, _Assurance] = {}

    def clears(i: int) -> bool:
        if i not in cache:
            cache[i] = _estimate_assurance(target, lambda: ships_on(days[i]), sims)
        return cache[i].clears_target

    if not days:
        return None
    lo, hi = -1, 0
    while not clears(hi):
        if hi == len(days) - 1:
            return None
        lo, hi = hi, min(2 * hi + 1, len(days) - 1)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if clears(mid):
            hi = mid
        else:
            lo = mid
    return days[hi], cache[hi]


def _ships(
    c_draws: np.ndarray,
    t_draws: np.ndarray,
    t_beats_c: np.ndarray,
    prob_threshold: float,
    max_expected_loss: float,
) -> int:
    """Number of simulated experiments (rows) that meet the Bayesian ship thresholds."""
    p_win = (t_draws > c_draws).mean(axis=1)
    expected_loss = np.maximum(c_draws - t_draws, 0.0).mean(axis=1)
    return int(
        np.count_nonzero(
            (p_win >= prob_threshold) & (expected_loss <= max_expected_loss) & t_beats_c
        )
    )


def _expected_loss_cutoff(
    baseline: float,
    max_expected_loss: float | None,
    max_relative_expected_loss: float | None,
    *,
    metric: str = "conversion_rate",
) -> tuple[float, dict[str, Any]]:
    """Absolute expected-loss cutoff for a plan, plus the assumptions describing it.

    A relative threshold is applied to ``|baseline|``: the control value the plan expects,
    which is what ``analyze`` multiplies it by when the data match the plan. When neither
    threshold is supplied, ``arpu`` and ``ratio`` default to ``max_relative_expected_loss =
    0.01`` (1% of ``|baseline|``) while ``conversion_rate`` keeps absolute ``0.001``,
    matching ``analyze --recommend``.
    """
    if max_expected_loss is not None and max_relative_expected_loss is not None:
        raise ValueError(
            "Specify either max_expected_loss or max_relative_expected_loss, not both."
        )
    implicit_relative = (
        max_expected_loss is None
        and max_relative_expected_loss is None
        and metric in {"arpu", "ratio"}
    )
    if max_relative_expected_loss is not None:
        name = "max_relative_expected_loss"
        value = max_relative_expected_loss
        relative = True
    elif implicit_relative:
        name = "max_relative_expected_loss"
        value = DEFAULT_MAX_RELATIVE_EXPECTED_LOSS
        relative = True
    else:
        name = "max_expected_loss"
        value = DEFAULT_MAX_EXPECTED_LOSS if max_expected_loss is None else max_expected_loss
        relative = False
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be non-negative and finite.")
    if relative and baseline == 0:
        if implicit_relative:
            raise ValueError(
                f"With baseline 0 the default max_relative_expected_loss ({value:g}) "
                "needs a non-zero baseline; give max_expected_loss in metric units instead."
            )
        raise ValueError(
            "max_relative_expected_loss needs a non-zero baseline; give max_expected_loss "
            "in metric units instead."
        )
    cutoff = float(value) * abs(baseline) if relative else float(value)
    return cutoff, {
        "expected_loss_threshold": "relative" if relative else "absolute",
        "max_expected_loss": cutoff,
        "max_relative_expected_loss": float(value) if relative else None,
    }


def bayesian_duration_conversion(
    baseline_rate: float,
    relative_mde: float | None,
    daily_total_traffic: int,
    n_variants: int = 2,
    prob_threshold: float = 0.95,
    max_expected_loss: float | None = None,
    assurance_target: float = 0.8,
    max_days: int = 60,
    step_days: int = 1,
    sims: int = 300,
    posterior_draws: int = 2000,
    seed: int = 7,
    expected_split: Sequence[float] | None = None,
    max_relative_expected_loss: float | None = None,
    cuped_r_squared: float = 0.0,
    absolute_mde: float | None = None,
    cluster_design: ClusterDesign | None = None,
) -> DurationPlan:
    _validate_bayesian_targets(prob_threshold, assurance_target, max_days, sims, posterior_draws)
    rng = np.random.default_rng(seed)
    r2 = _validate_cuped_r_squared(cuped_r_squared)
    vf, scaled = _variance_factor(r2, cluster_design)
    p_control, p_treatment, _ = _effect(baseline_rate, relative_mde, absolute_mde)
    loss_cutoff, loss_assumptions = _expected_loss_cutoff(
        p_control,
        max_expected_loss,
        max_relative_expected_loss,
        metric=_conversion_tau_metric(cluster_design),
    )

    if daily_total_traffic <= 0:
        raise ValueError("daily_total_traffic must be positive.")
    if n_variants < 2:
        raise ValueError("n_variants must be at least 2 (control plus one treatment).")
    proportions = _resolve_split(expected_split, n_variants)

    daily_per_variant = daily_total_traffic / n_variants
    candidates = list(range(max(step_days, 1), max_days + 1, max(step_days, 1)))

    def n_by_variant_on(day: int) -> list[int]:
        if proportions is None:
            n = int(max(1, round(day * daily_per_variant)))
            return [n] * n_variants
        return [int(max(1, round(day * daily_total_traffic * p))) for p in proportions]

    if not scaled:

        def ships_on(day: int) -> int:
            ns = n_by_variant_on(day)
            n_c = ns[0]
            n_t = min(ns[1:])
            c = rng.binomial(n_c, p_control, size=(sims, 1))
            t = rng.binomial(n_t, p_treatment, size=(sims, 1))
            c_draws = rng.beta(1 + c, 1 + (n_c - c), size=(sims, posterior_draws))
            t_draws = rng.beta(1 + t, 1 + (n_t - t), size=(sims, posterior_draws))
            t_beats_c = (t > c)[:, 0] if n_c == n_t else ((t / n_t) > (c / n_c))[:, 0]
            ships = _ships(c_draws, t_draws, t_beats_c, prob_threshold, loss_cutoff)
            # Like the other planners, a day with under 2 per arm cannot be the plan. The draws
            # above still run so the random stream, and every plan of 2 or more, is unchanged.
            return 0 if n_c < 2 or n_t < 2 else ships
    else:
        var_c = p_control * (1.0 - p_control) * vf
        var_t = p_treatment * (1.0 - p_treatment) * vf
        sd_c = math.sqrt(var_c)
        sd_t = math.sqrt(var_t)

        def ships_on(day: int) -> int:
            ns = n_by_variant_on(day)
            n_c = ns[0]
            n_t = min(ns[1:])
            if n_c < 2 or n_t < 2:
                return 0
            c_mean = rng.normal(p_control, sd_c / math.sqrt(n_c), size=(sims, 1))
            t_mean = rng.normal(p_treatment, sd_t / math.sqrt(n_t), size=(sims, 1))
            c_ss = var_c * rng.chisquare(n_c - 1, size=(sims, 1))
            t_ss = var_t * rng.chisquare(n_t - 1, size=(sims, 1))
            shape = (sims, posterior_draws)
            c_draws = sample_mean_posterior_from_moments(n_c, c_mean, c_ss, shape, rng)
            t_draws = sample_mean_posterior_from_moments(n_t, t_mean, t_ss, shape, rng)
            return _ships(c_draws, t_draws, (t_mean > c_mean)[:, 0], prob_threshold, loss_cutoff)

    found = _first_day_reaching(assurance_target, candidates, ships_on, sims)
    selected_day = float(found[0]) if found else None
    selected_assurance = found[1] if found else None
    selected_by_variant = n_by_variant_on(found[0]) if found else None
    selected_n = selected_by_variant[0] if selected_by_variant is not None else None
    selected_total = sum(selected_by_variant) if selected_by_variant is not None else None

    assumptions: dict[str, Any] = {
        "metric": "conversion_rate",
        "baseline_rate": baseline_rate,
        **_mde_assumptions(baseline_rate, relative_mde, absolute_mde),
        "daily_total_traffic": daily_total_traffic,
        "n_variants": n_variants,
        "prob_threshold": prob_threshold,
        **loss_assumptions,
        "assurance_target": assurance_target,
        "max_days": max_days,
        "step_days": step_days,
        "sims": sims,
        "posterior_draws": posterior_draws,
    }
    if proportions is not None:
        assumptions["expected_split"] = proportions
    if r2 > 0.0:
        assumptions["cuped_r_squared"] = r2

    return DurationPlan(
        method="bayesian",
        estimated_days=selected_day,
        n_per_variant=selected_n,
        n_by_variant=selected_by_variant,
        n_total=selected_total,
        assumptions=assumptions,
        clustering=_clustering(cluster_design, selected_by_variant),
        diagnostics={
            **_assurance_diagnostics(selected_assurance),
            "p_control": p_control,
            "p_treatment": p_treatment,
        },
    )


def fixed_horizon_duration_arpu(
    baseline_mean: float,
    relative_mde: float | None,
    daily_total_traffic: int,
    baseline_sd: float | None = None,
    baseline_cv: float | None = None,
    n_variants: int = 2,
    alpha: float = 0.05,
    power: float = 0.8,
    expected_split: Sequence[float] | None = None,
    cuped_r_squared: float = 0.0,
    absolute_mde: float | None = None,
    cluster_design: ClusterDesign | None = None,
) -> DurationPlan:
    """Two-sided two-sample z sample size for ARPU, Bonferroni-adjusted for A/B/n.

    Only valid if you look at the data once, at the planned end date.
    """
    _validate_common(daily_total_traffic, n_variants, alpha, power)
    r2 = _validate_cuped_r_squared(cuped_r_squared)
    proportions = _resolve_split(expected_split, n_variants)
    mu1, mu2, delta, sd = _arpu_effect(
        baseline_mean, relative_mde, baseline_sd, baseline_cv, absolute_mde
    )
    vf, scaled = _variance_factor(r2, cluster_design)
    sd_eff = sd * math.sqrt(vf) if scaled else sd
    alpha_adj = alpha / (n_variants - 1)

    z_alpha = _z(1 - alpha_adj / 2)
    z_beta = _z(power)
    if proportions is None:
        # At least 2 users, like the sequential search: a huge standardised effect gave 0.
        n_per_variant = max(2, int(math.ceil(2.0 * ((z_alpha + z_beta) * sd_eff / delta) ** 2)))
        n_by_variant = [n_per_variant] * n_variants
        n_total = n_per_variant * n_variants
        estimated_days = n_per_variant / (daily_total_traffic / n_variants)
    else:
        p_c = proportions[0]
        base = ((z_alpha + z_beta) * sd_eff / delta) ** 2
        n_total_required = max(base * (1.0 / p_c + 1.0 / p_j) for p_j in proportions[1:])
        n_by_variant = allocate_split(n_total_required, proportions)
        n_total = sum(n_by_variant)
        n_per_variant = n_by_variant[0]
        estimated_days = n_total / daily_total_traffic

    assumptions: dict[str, Any] = {
        "metric": "arpu",
        "baseline_mean": mu1,
        "baseline_sd": sd,
        **_mde_assumptions(baseline_mean, relative_mde, absolute_mde),
        "alpha": alpha,
        "power": power,
        "daily_total_traffic": daily_total_traffic,
        "n_variants": n_variants,
    }
    if baseline_cv is not None:
        assumptions["baseline_cv"] = baseline_cv
    if proportions is not None:
        assumptions["expected_split"] = proportions
    if r2 > 0.0:
        assumptions["cuped_r_squared"] = r2

    return DurationPlan(
        method="fixed_horizon",
        estimated_days=estimated_days,
        n_per_variant=n_per_variant,
        n_by_variant=n_by_variant,
        n_total=n_total,
        assumptions=assumptions,
        clustering=_clustering(cluster_design, n_by_variant),
        diagnostics={
            "mean_control": mu1,
            "mean_treatment": mu2,
            "baseline_sd": sd,
            "absolute_delta": delta,
            "alpha_per_comparison": alpha_adj,
        },
    )


def sequential_duration_arpu(
    baseline_mean: float,
    relative_mde: float | None,
    daily_total_traffic: int,
    baseline_sd: float | None = None,
    baseline_cv: float | None = None,
    n_variants: int = 2,
    alpha: float = 0.05,
    power: float = 0.8,
    sequential_tau: float | None = None,
    expected_split: Sequence[float] | None = None,
    cuped_r_squared: float = 0.0,
    absolute_mde: float | None = None,
    cluster_design: ClusterDesign | None = None,
) -> DurationPlan:
    """Sample size for the ARPU mSPRT used by ``ablift analyze --method sequential``.

    Finds the smallest sample size at which the always-valid test reaches the requested power
    for every treatment arm. You may look at the results as often as you like before then.
    """
    _validate_common(daily_total_traffic, n_variants, alpha, power)
    r2 = _validate_cuped_r_squared(cuped_r_squared)
    proportions = _resolve_split(expected_split, n_variants)
    mu1, mu2, delta, sd = _arpu_effect(
        baseline_mean, relative_mde, baseline_sd, baseline_cv, absolute_mde
    )
    vf, scaled = _variance_factor(r2, cluster_design)
    sd_eff = sd * math.sqrt(vf) if scaled else sd
    alpha_adj = alpha / (n_variants - 1)
    # The analysis default at the planned means, so the plan is for the test that will run.
    if sequential_tau is not None:
        tau = validate_sequential_tau(sequential_tau)
    else:
        reject_zero_baseline_default_tau(mu1)
        tau = validate_sequential_tau(
            default_sequential_tau("arpu", mu1, mu2), default_from="baseline_mean"
        )

    if proportions is None:
        # In units of sd_eff the plan is unit-free, and sd_eff**2 cannot under- or overflow.
        # The validated delta, not mu2 - mu1: a 0.2 difference on a 1e15 baseline cancels.
        n_per_variant = _search_msprt_n(
            2.0,
            delta / sd_eff,
            tau,
            alpha_adj,
            power,
            tau_scale=sd_eff,
            tau_given=sequential_tau is not None,
        )
        n_by_variant = [n_per_variant] * n_variants
        n_total = n_per_variant * n_variants
        estimated_days = n_per_variant / (daily_total_traffic / n_variants)
    else:
        p_c = proportions[0]
        var = 1.0  # in units of sd_eff, as above
        n_total_required = max(
            _search_msprt_n(
                var * (1.0 / p_c + 1.0 / p_j),
                delta / sd_eff,
                tau,
                alpha_adj,
                power,
                tau_scale=sd_eff,
                tau_given=sequential_tau is not None,
            )
            for p_j in proportions[1:]
        )
        n_by_variant = allocate_split(n_total_required, proportions)
        n_total = sum(n_by_variant)
        n_per_variant = n_by_variant[0]
        estimated_days = n_total / daily_total_traffic

    fixed = fixed_horizon_duration_arpu(
        baseline_mean,
        relative_mde,
        daily_total_traffic,
        baseline_sd=baseline_sd,
        baseline_cv=baseline_cv,
        n_variants=n_variants,
        alpha=alpha,
        power=power,
        expected_split=expected_split,
        cuped_r_squared=r2,
        absolute_mde=absolute_mde,
        cluster_design=cluster_design,
    )
    inflation = (
        n_per_variant / max(fixed.n_per_variant or 1, 1)
        if proportions is None
        else n_total / max(fixed.n_total or 1, 1)
    )

    assumptions: dict[str, Any] = {
        "metric": "arpu",
        "baseline_mean": mu1,
        "baseline_sd": sd,
        **_mde_assumptions(baseline_mean, relative_mde, absolute_mde),
        "alpha": alpha,
        "power": power,
        "daily_total_traffic": daily_total_traffic,
        "n_variants": n_variants,
        "sequential_tau": tau,
    }
    if baseline_cv is not None:
        assumptions["baseline_cv"] = baseline_cv
    if proportions is not None:
        assumptions["expected_split"] = proportions
    if r2 > 0.0:
        assumptions["cuped_r_squared"] = r2

    return DurationPlan(
        method="sequential",
        estimated_days=estimated_days,
        n_per_variant=n_per_variant,
        n_by_variant=n_by_variant,
        n_total=n_total,
        assumptions=assumptions,
        clustering=_clustering(cluster_design, n_by_variant),
        diagnostics={
            "mean_control": mu1,
            "mean_treatment": mu2,
            "baseline_sd": sd,
            "absolute_delta": delta,
            "alpha_per_comparison": alpha_adj,
            "fixed_horizon_n_per_variant": fixed.n_per_variant,
            "sequential_inflation": inflation,
            "note": (
                "Upper bound: the test may stop earlier if the true effect is larger than the MDE."
            ),
        },
    )


def bayesian_duration_arpu(
    baseline_mean: float,
    relative_mde: float | None,
    daily_total_traffic: int,
    baseline_sd: float | None = None,
    baseline_cv: float | None = None,
    n_variants: int = 2,
    prob_threshold: float = 0.95,
    max_expected_loss: float | None = None,
    assurance_target: float = 0.8,
    max_days: int = 60,
    step_days: int = 1,
    sims: int = 300,
    posterior_draws: int = 2000,
    seed: int = 7,
    expected_split: Sequence[float] | None = None,
    max_relative_expected_loss: float | None = None,
    cuped_r_squared: float = 0.0,
    absolute_mde: float | None = None,
    cluster_design: ClusterDesign | None = None,
) -> DurationPlan:
    """Simulation-based Bayesian assurance for ARPU using the Normal-Inverse-Gamma posterior."""
    _validate_bayesian_targets(prob_threshold, assurance_target, max_days, sims, posterior_draws)
    rng = np.random.default_rng(seed)
    r2 = _validate_cuped_r_squared(cuped_r_squared)
    mu_control, mu_treatment, _, sd = _arpu_effect(
        baseline_mean, relative_mde, baseline_sd, baseline_cv, absolute_mde
    )
    loss_cutoff, loss_assumptions = _expected_loss_cutoff(
        mu_control,
        max_expected_loss,
        max_relative_expected_loss,
        metric="arpu",
    )

    if daily_total_traffic <= 0:
        raise ValueError("daily_total_traffic must be positive.")
    if n_variants < 2:
        raise ValueError("n_variants must be at least 2 (control plus one treatment).")
    proportions = _resolve_split(expected_split, n_variants)

    daily_per_variant = daily_total_traffic / n_variants
    candidates = list(range(max(step_days, 1), max_days + 1, max(step_days, 1)))

    vf, scaled = _variance_factor(r2, cluster_design)
    sd_eff = sd * math.sqrt(vf) if scaled else sd
    var = sd_eff * sd_eff

    def n_by_variant_on(day: int) -> list[int]:
        if proportions is None:
            n = int(max(1, round(day * daily_per_variant)))
            return [n] * n_variants
        return [int(max(1, round(day * daily_total_traffic * p))) for p in proportions]

    def ships_on(day: int) -> int:
        ns = n_by_variant_on(day)
        n_c = ns[0]
        n_t = min(ns[1:])
        if n_c < 2 or n_t < 2:
            return 0
        # Exact sufficient statistics for normal data in O(1) regardless of n:
        # x_bar ~ N(mu, sd^2 / n) independently of centered SS ~ sd^2 * chi2(n - 1).
        c_mean = rng.normal(mu_control, sd_eff / math.sqrt(n_c), size=(sims, 1))
        t_mean = rng.normal(mu_treatment, sd_eff / math.sqrt(n_t), size=(sims, 1))
        c_ss = var * rng.chisquare(n_c - 1, size=(sims, 1))
        t_ss = var * rng.chisquare(n_t - 1, size=(sims, 1))
        shape = (sims, posterior_draws)
        c_draws = sample_mean_posterior_from_moments(n_c, c_mean, c_ss, shape, rng)
        t_draws = sample_mean_posterior_from_moments(n_t, t_mean, t_ss, shape, rng)
        return _ships(c_draws, t_draws, (t_mean > c_mean)[:, 0], prob_threshold, loss_cutoff)

    found = _first_day_reaching(assurance_target, candidates, ships_on, sims)
    selected_day = float(found[0]) if found else None
    selected_assurance = found[1] if found else None
    selected_by_variant = n_by_variant_on(found[0]) if found else None
    selected_n = selected_by_variant[0] if selected_by_variant is not None else None
    selected_total = sum(selected_by_variant) if selected_by_variant is not None else None

    assumptions: dict[str, Any] = {
        "metric": "arpu",
        "baseline_mean": mu_control,
        "baseline_sd": sd,
        **_mde_assumptions(baseline_mean, relative_mde, absolute_mde),
        "daily_total_traffic": daily_total_traffic,
        "n_variants": n_variants,
        "prob_threshold": prob_threshold,
        **loss_assumptions,
        "assurance_target": assurance_target,
        "max_days": max_days,
        "step_days": step_days,
        "sims": sims,
        "posterior_draws": posterior_draws,
    }
    if baseline_cv is not None:
        assumptions["baseline_cv"] = baseline_cv
    if proportions is not None:
        assumptions["expected_split"] = proportions
    if r2 > 0.0:
        assumptions["cuped_r_squared"] = r2

    return DurationPlan(
        method="bayesian",
        estimated_days=selected_day,
        n_per_variant=selected_n,
        n_by_variant=selected_by_variant,
        n_total=selected_total,
        assumptions=assumptions,
        clustering=_clustering(cluster_design, selected_by_variant),
        diagnostics={
            **_assurance_diagnostics(selected_assurance),
            "mean_control": mu_control,
            "mean_treatment": mu_treatment,
            "baseline_sd": sd,
        },
    )

"""Power analysis for a fixed sample size: achieved power, or the minimum detectable effect.

``ablift duration`` answers "how many users do I need?". This module answers the other two
questions with the same formulas, so the three always agree:

- given a sample size (``n_per_variant`` or ``n_total`` with ``expected_split``) and
  ``relative_mde`` -> the power of the test (worst-case treatment arm);
- given a sample size and a target ``power`` -> the smallest detectable relative lift.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from .planning import (
    _arpu_effect,
    _effect,
    _msprt_conversion_variances,
    _msprt_power_for_variance,
    _resolve_split,
    _validate_baseline_rate,
    _validate_cuped_r_squared,
    _z,
    apportion_n,
    validate_sequential_tau,
)
from .stats import default_sequential_tau

_ND = NormalDist()


@dataclass
class PowerResult:
    solved_for: str  # "power" or "relative_mde"
    method: str  # "fixed_horizon" or "sequential"
    power: float
    relative_mde: float
    absolute_mde: float
    n_per_variant: int
    n_by_variant: list[int]
    n_total: int
    assumptions: dict[str, Any]


def _fixed_power_conversion(
    n_c: int,
    n_t: int,
    p1: float,
    p2: float,
    alpha_adj: float,
    *,
    variance_factor: float = 1.0,
) -> float:
    """Power of the two-sided two-proportion z-test (both rejection tails)."""
    if n_c == n_t:  # equal arms: keep the pre-split expression so results are bit-identical
        p_bar = 0.5 * (p1 + p2)
        if variance_factor == 1.0:
            null_term = _z(1 - alpha_adj / 2) * math.sqrt(2 * p_bar * (1 - p_bar))
            spread = math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
        else:
            null_term = _z(1 - alpha_adj / 2) * math.sqrt(2 * p_bar * (1 - p_bar) * variance_factor)
            spread = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) * variance_factor)
        shift = abs(p2 - p1) * math.sqrt(n_c)
        return _ND.cdf((shift - null_term) / spread) + _ND.cdf((-shift - null_term) / spread)
    p_bar = (n_c * p1 + n_t * p2) / (n_c + n_t)
    se0 = math.sqrt(p_bar * (1 - p_bar) * (1.0 / n_c + 1.0 / n_t) * variance_factor)
    se1 = math.sqrt((p1 * (1 - p1) / n_c + p2 * (1 - p2) / n_t) * variance_factor)
    crit = _z(1 - alpha_adj / 2) * se0
    delta = abs(p2 - p1)
    return _ND.cdf((delta - crit) / se1) + _ND.cdf((-delta - crit) / se1)


def _fixed_power_means(n_c: int, n_t: int, delta: float, sd: float, alpha_adj: float) -> float:
    """Power of the two-sided two-sample z-test for means with equal arm variances."""
    if n_c == n_t:  # equal arms: keep the pre-split expression so results are bit-identical
        shift = abs(delta) * math.sqrt(n_c / (2.0 * sd * sd))
    else:
        shift = abs(delta) / (sd * math.sqrt(1.0 / n_c + 1.0 / n_t))
    z_alpha = _z(1 - alpha_adj / 2)
    return _ND.cdf(shift - z_alpha) + _ND.cdf(-shift - z_alpha)


def _validate_common_power(n_variants: int, alpha: float, power: float | None) -> None:
    if n_variants < 2:
        raise ValueError("n_variants must be at least 2 (control plus one treatment).")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1).")
    if power is not None and not 0 < power < 1:
        raise ValueError("power must be in (0, 1).")


def _resolve_arm_sizes(
    n_per_variant: int | None,
    n_total: int | None,
    n_variants: int,
    proportions: list[float] | None,
) -> tuple[int, list[int], int]:
    if (n_per_variant is None) == (n_total is None):
        raise ValueError("Give exactly one of n_per_variant or n_total.")
    if proportions is not None and n_per_variant is not None:
        raise ValueError("Use n_total (not n_per_variant) with expected_split.")

    if n_per_variant is not None:
        if isinstance(n_per_variant, bool) or n_per_variant < 2:
            raise ValueError("n_per_variant must be at least 2.")
        n_by_variant = [n_per_variant] * n_variants
        return n_per_variant, n_by_variant, n_per_variant * n_variants

    assert n_total is not None
    min_total = 2 * n_variants
    if isinstance(n_total, bool) or n_total < min_total:
        raise ValueError(f"n_total must be at least {min_total} (at least 2 users per variant).")
    weights = proportions if proportions is not None else [1.0 / n_variants] * n_variants
    n_by_variant = apportion_n(n_total, weights)
    if any(n < 2 for n in n_by_variant):
        raise ValueError(
            f"Every variant must receive at least 2 users; got {n_by_variant} for n_total={n_total}."
        )
    return n_by_variant[0], n_by_variant, n_total


def power_analysis(
    *,
    metric: str,
    method: str,
    n_per_variant: int | None = None,
    n_total: int | None = None,
    expected_split: Sequence[float] | None = None,
    relative_mde: float | None = None,
    power: float | None = None,
    baseline_rate: float | None = None,
    baseline_mean: float | None = None,
    baseline_sd: float | None = None,
    baseline_cv: float | None = None,
    n_variants: int = 2,
    alpha: float = 0.05,
    sequential_tau: float | None = None,
    cuped_r_squared: float = 0.0,
) -> PowerResult:
    """Solve for power (when ``relative_mde`` is given) or for the MDE (when ``power`` is)."""
    if (relative_mde is None) == (power is None):
        raise ValueError("Give exactly one of relative_mde (to get power) or power (to get MDE).")
    if method not in {"fixed", "sequential"}:
        raise ValueError("method must be 'fixed' or 'sequential'.")
    if metric not in {"conversion_rate", "arpu"}:
        raise ValueError("metric must be 'conversion_rate' or 'arpu'.")
    _validate_common_power(n_variants, alpha, power)
    r2 = _validate_cuped_r_squared(cuped_r_squared)
    vf = 1.0 - r2
    proportions = _resolve_split(expected_split, n_variants)
    resolved_n_per_variant, n_by_variant, resolved_n_total = _resolve_arm_sizes(
        n_per_variant, n_total, n_variants, proportions
    )
    n_c = n_by_variant[0]
    treatment_ns = n_by_variant[1:]
    alpha_adj = alpha / (n_variants - 1)

    if sequential_tau is not None:
        validate_sequential_tau(sequential_tau)

    if metric == "conversion_rate":
        if baseline_rate is None:
            raise ValueError("baseline_rate is required for conversion_rate.")
        _validate_baseline_rate(baseline_rate)
        baseline = baseline_rate

        def tau_at(mde: float) -> float:
            if sequential_tau is not None:
                return sequential_tau
            p1, p2, _ = _effect(baseline_rate, mde)
            return default_sequential_tau("conversion_rate", p1, p2)

        def effect(mde: float) -> tuple[float, float]:
            p1, p2, delta = _effect(baseline_rate, mde)
            tau = tau_at(mde)
            if method == "fixed":
                achieved = min(
                    _fixed_power_conversion(n_c, n_t, p1, p2, alpha_adj, variance_factor=vf)
                    for n_t in treatment_ns
                )
                return achieved, delta
            achieved = min(
                _msprt_power_for_variance(
                    v_test * vf if r2 > 0.0 else v_test,
                    p2 - p1,
                    tau,
                    alpha_adj,
                    v_true=v_true * vf if r2 > 0.0 else v_true,
                )
                for n_t in treatment_ns
                for v_test, v_true in (_msprt_conversion_variances(p1, p2, n_c, n_t),)
            )
            return achieved, delta

        # A lift cannot push the treatment rate to 100%.
        max_mde = (1 - 1e-6) / baseline_rate - 1
    else:
        if baseline_mean is None:
            raise ValueError("baseline_mean is required for arpu.")
        baseline = baseline_mean

        def tau_at(mde: float) -> float:
            if sequential_tau is not None:
                return sequential_tau
            # The analysis default at the planned means, so the plan is for the test that runs.
            mu1, mu2, _, _ = _arpu_effect(baseline_mean, mde, baseline_sd, baseline_cv)
            return default_sequential_tau("arpu", mu1, mu2)

        def effect(mde: float) -> tuple[float, float]:
            _, _, delta, sd = _arpu_effect(baseline_mean, mde, baseline_sd, baseline_cv)
            sd_eff = sd * math.sqrt(vf) if r2 > 0.0 else sd
            # In units of sd_eff the power is unit-free, and sd_eff**2 cannot under- or
            # overflow (#160: a mean of 1e160 used to give power NaN).
            z_delta = delta / sd_eff
            if method == "fixed":
                achieved = min(
                    _fixed_power_means(n_c, n_t, z_delta, 1.0, alpha_adj) for n_t in treatment_ns
                )
                return achieved, delta
            achieved = min(
                _msprt_power_for_variance(
                    1.0 / n_c + 1.0 / n_t, z_delta, tau_at(mde), alpha_adj, tau_scale=sd_eff
                )
                for n_t in treatment_ns
            )
            return achieved, delta

        # Search no further than a planned mean the float range holds (a 1e303 baseline
        # cannot grow by +1e6x).
        max_mde = min(1e6, sys.float_info.max / abs(baseline_mean) * (1 - 1e-12) - 1)

    unchecked_effect = effect

    def effect(mde: float) -> tuple[float, float]:  # noqa: F811 - wraps either branch
        achieved, delta = unchecked_effect(mde)
        if not math.isfinite(achieved):
            # A NaN power compares False with everything, so the MDE bisection used to run to
            # max_mde and report it as the answer.
            raise ValueError(
                "Power is not computable for these inputs; check that the baseline values "
                "and lift are on a sensible scale."
            )
        return achieved, delta

    if relative_mde is not None:
        achieved, delta = effect(relative_mde)
        solved_for, mde, target = "power", relative_mde, achieved
    else:
        assert power is not None
        if max_mde <= 0:
            raise ValueError(
                f"baseline_rate {baseline:.10g} leaves no room for a positive lift: the "
                "treatment rate must stay below 1. Give --relative-mde (a negative lift) to "
                "get the power instead."
            )
        if effect(max_mde)[0] < power:
            size_desc = (
                f"{resolved_n_per_variant:,} users per variant"
                if n_per_variant is not None
                else f"{resolved_n_total:,} total users ({n_by_variant})"
            )
            raise ValueError(
                f"No lift up to {max_mde:+.0%} reaches power {power:.0%} with "
                f"{size_desc}; increase the sample size."
            )
        lo, hi = 0.0, max_mde
        for _ in range(200):  # power rises with the lift; bisect to float precision
            mid = 0.5 * (lo + hi)
            if mid in (lo, hi):
                break
            if effect(mid)[0] >= power:
                hi = mid
            else:
                lo = mid
        mde = hi
        achieved, delta = effect(mde)
        solved_for, target = "relative_mde", achieved

    assumptions: dict[str, Any] = {
        "metric": metric,
        "n_per_variant": resolved_n_per_variant,
        "n_total": resolved_n_total,
        "n_variants": n_variants,
        "alpha": alpha,
        "alpha_per_comparison": alpha_adj,
    }
    if proportions is not None:
        assumptions["expected_split"] = proportions
    if metric == "conversion_rate":
        assumptions["baseline_rate"] = baseline
    else:
        assumptions["baseline_mean"] = baseline
        # At the solved lift: re-deriving it at +100% overflowed a mean near the float max.
        assumptions["baseline_sd"] = _arpu_effect(baseline, mde, baseline_sd, baseline_cv)[3]
    if method == "sequential":
        assumptions["sequential_tau"] = tau_at(mde)
    if power is not None:
        assumptions["target_power"] = power
    if r2 > 0.0:
        assumptions["cuped_r_squared"] = r2

    return PowerResult(
        solved_for=solved_for,
        method="fixed_horizon" if method == "fixed" else "sequential",
        power=float(target),
        relative_mde=float(mde),
        absolute_mde=float(delta),
        n_per_variant=resolved_n_per_variant,
        n_by_variant=n_by_variant,
        n_total=resolved_n_total,
        assumptions=assumptions,
    )

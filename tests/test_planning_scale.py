"""Sequential and ARPU planning do not depend on the unit, across the whole float range (#160).

Plans depend only on the standardised effect ``delta / sd`` and ``tau / sd``, so rescaling the
baseline mean and sd by ``c`` (and an explicit tau by ``c``) must leave every sample size and
power unchanged. Squaring ``sd`` or ``tau`` in the original unit used to underflow or overflow:
a mean of 1e-160 planned 2 users per arm, and 1e160 returned power NaN.
"""

import math
from typing import Any

import pytest

from ablift.planning import (
    _msprt_power_for_variance,
    fixed_horizon_duration_arpu,
    sequential_duration_arpu,
    sequential_duration_conversion,
)
from ablift.power import power_analysis

SCALES = [1e-160, 1e-6, 1.0, 1e6, 1e160]


def _reference_boundary_power(v, delta, tau, alpha, v_true=None):
    """The textbook form of the mSPRT power, valid wherever nothing overflows."""
    t2 = tau * tau
    c = math.sqrt(2 * v * (v + t2) / t2 * (math.log(1 / alpha) + 0.5 * math.log((v + t2) / v)))
    sd = math.sqrt(v if v_true is None else v_true)
    from statistics import NormalDist

    nd = NormalDist()
    return (1 - nd.cdf((c - delta) / sd)) + nd.cdf((-c - delta) / sd)


@pytest.mark.parametrize("v", [1e-8, 1e-4, 0.01, 1.0, 100.0])
@pytest.mark.parametrize("tau", [1e-3, 0.05, 1.0, 30.0])
@pytest.mark.parametrize("delta", [0.0, 0.01, 0.3, 5.0])
def test_scale_free_boundary_matches_the_textbook_form(v, tau, delta):
    got = _msprt_power_for_variance(v, delta, tau, 0.05)
    want = _reference_boundary_power(v, delta, tau, 0.05)
    assert got == pytest.approx(want, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("v", [1e-300, 1e-30, 1.0, 1e30, 1e300])
@pytest.mark.parametrize("tau", [1e-200, 1e-3, 1.0, 1e150, 1e300])
def test_boundary_power_is_a_probability_at_any_scale(v, tau):
    p = _msprt_power_for_variance(v, math.sqrt(v), tau, 0.05)
    assert 0.0 <= p <= 1.0


def test_huge_explicit_tau_still_plans():
    # tau = 1e150: (v + t2) / v used to overflow, reporting the effect as undetectable.
    plan = sequential_duration_conversion(0.04, 0.05, 10_000, sequential_tau=1e150)
    assert plan.n_per_variant is not None
    assert 1e6 < plan.n_per_variant < 1e9


@pytest.mark.parametrize("scale", SCALES)
def test_sequential_arpu_plan_is_unit_free(scale):
    ref = sequential_duration_arpu(1.0, 0.05, 1000, baseline_cv=1.0)
    plan = sequential_duration_arpu(scale, 0.05, 1000, baseline_cv=1.0)
    assert plan.n_per_variant == ref.n_per_variant
    fixed_n = plan.diagnostics["fixed_horizon_n_per_variant"]
    assert isinstance(fixed_n, int)
    assert plan.n_per_variant > fixed_n


@pytest.mark.parametrize("scale", SCALES)
def test_sequential_arpu_plan_with_explicit_tau_is_unit_free(scale):
    ref = sequential_duration_arpu(1.0, 0.05, 1000, baseline_sd=1.0, sequential_tau=0.1)
    plan = sequential_duration_arpu(
        scale, 0.05, 1000, baseline_sd=scale, sequential_tau=0.1 * scale
    )
    assert plan.n_per_variant == ref.n_per_variant


@pytest.mark.parametrize("scale", SCALES)
def test_fixed_arpu_plan_is_unit_free(scale):
    ref = fixed_horizon_duration_arpu(1.0, 0.05, 1000, baseline_cv=1.0)
    plan = fixed_horizon_duration_arpu(scale, 0.05, 1000, baseline_cv=1.0)
    assert plan.n_per_variant == ref.n_per_variant


@pytest.mark.parametrize("method", ["fixed", "sequential"])
@pytest.mark.parametrize("scale", SCALES)
def test_arpu_power_is_unit_free_and_finite(method, scale):
    kwargs: dict[str, Any] = {
        "metric": "arpu",
        "method": method,
        "n_per_variant": 1000,
        "baseline_cv": 1.0,
    }
    ref = power_analysis(baseline_mean=1.0, relative_mde=0.1, **kwargs)
    got = power_analysis(baseline_mean=scale, relative_mde=0.1, **kwargs)
    assert math.isfinite(got.power)
    assert got.power == pytest.approx(ref.power, rel=1e-9)
    mde_ref = power_analysis(baseline_mean=1.0, power=0.8, **kwargs)
    mde = power_analysis(baseline_mean=scale, power=0.8, **kwargs)
    assert mde.relative_mde == pytest.approx(mde_ref.relative_mde, rel=1e-6)

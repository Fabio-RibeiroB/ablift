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


# --- PR #162 review: ratios of extreme scales must not crash or mislead ---


def _cli(*args: str):
    from click.testing import CliRunner

    from ablift.cli import cli

    return CliRunner().invoke(cli, list(args))


def _json(result) -> dict[str, Any]:
    import json

    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def test_tau_far_below_the_sd_is_undetectable_not_a_crash():
    # tau / sd underflowed to 0 and raised ZeroDivisionError.
    result = _cli("duration", "--metric", "arpu", "--method", "sequential",
                  "--baseline-mean", "1e100", "--baseline-cv", "1", "--relative-mde", "0.1",
                  "--daily-traffic", "1000", "--sequential-tau", "1e-300")  # fmt: skip
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "too small to detect" in result.output


def test_tau_far_above_the_sd_still_plans():
    # tau / sd overflowed to inf, so a 1e9-sd effect was called undetectable.
    plan = _json(_cli("duration", "--metric", "arpu", "--method", "sequential",
                      "--baseline-mean", "1", "--baseline-sd", "1e-10", "--relative-mde", "0.1",
                      "--daily-traffic", "1000", "--sequential-tau", "1e300"))  # fmt: skip
    assert plan["n_per_variant"] == 2


def test_boundary_has_no_premature_cutoff():
    # s / tau = 1e200: the true boundary is about 2.45e200 sd, far below a 1e201 effect.
    got = _json(_cli("power", "--metric", "arpu", "--method", "sequential",
                     "--baseline-mean", "1e202", "--baseline-sd", "1", "--relative-mde", "0.1",
                     "--n-per-variant", "2", "--sequential-tau", "1e-200"))  # fmt: skip
    assert got["power"] == pytest.approx(1.0)


def test_alpha_near_one_does_not_cancel_the_boundary():
    args = ["power", "--metric", "conversion_rate", "--method", "sequential",
            "--baseline-rate", "0.05", "--n-per-variant", "1000",
            "--alpha", "0.9999999999999999", "--sequential-tau", "1e-100"]  # fmt: skip
    assert _json(_cli(*args, "--relative-mde", "0.1"))["power"] == pytest.approx(0.0, abs=1e-9)
    result = _cli(*args, "--power", "0.8")
    assert isinstance(result.exception, SystemExit), repr(result.exception)


@pytest.mark.parametrize("alpha", [1e-300, 1e-10, 0.05, 0.5, 0.9999999999999999])
@pytest.mark.parametrize("x", [1e-300, 1e-160, 1e-20, 1.0, 1e20, 1e160, 1e300])
def test_boundary_satisfies_the_mixture_likelihood_ratio(alpha, x):
    # Lambda(c) = sqrt(v / (v + tau^2)) exp(tau^2 c^2 / (2 v (v + tau^2))) = 1 / alpha, checked
    # in logs with v = 1 and tau = 1 / x: log Lambda = -0.5 log1p(1/x^2) + c^2 / (2 (1 + x^2)).
    from ablift.planning import _msprt_boundary

    c = _msprt_boundary(1.0, 1.0 / x, alpha)
    assert math.isfinite(c) and c > 0
    # 0.5 log1p(1/x^2), without forming 1/x^2 (it overflows for x = 1e-300).
    half_log1p_inv = 0.5 * math.log1p(x**-2) if x >= 1 else -math.log(x) + 0.5 * math.log1p(x * x)
    if c >= 1e150:
        return  # c * c would overflow; the finite-c cases cover the identity
    log_lambda = -half_log1p_inv + c * c / (2 * (1 + x * x))
    assert log_lambda == pytest.approx(-math.log(alpha), rel=1e-9, abs=1e-12)


def test_fixed_arpu_plan_never_below_two_users():
    plan = _json(_cli("duration", "--metric", "arpu", "--method", "fixed",
                      "--baseline-mean", "1e300", "--baseline-sd", "1e-10", "--relative-mde", "0.1",
                      "--daily-traffic", "1000"))  # fmt: skip
    assert plan["n_per_variant"] >= 2


# --- PR #162 re-check: the top of the float range ---


def test_boundary_just_below_float_max_is_finite():
    # log c in (709, 709.78): exp fits in a double, so the boundary must not become inf.
    from ablift.planning import _msprt_boundary

    c = _msprt_boundary(1e300, 2.5e-8, 0.05)  # true c = v / tau * sqrt(2 log 20) = 9.8e307
    assert math.isfinite(c) and c > 8e307
    got = _json(_cli("power", "--metric", "arpu", "--method", "sequential",
                     "--baseline-mean", "1e307", "--baseline-sd", "0.1", "--relative-mde", "1",
                     "--n-per-variant", "2", "--sequential-tau", "2.72e-309"))  # fmt: skip
    assert got["power"] == pytest.approx(1.0)


def test_power_reports_the_sd_without_planning_a_doubled_mean():
    # The assumptions block re-derived the sd at a +100% lift, overflowing a 1e308 mean.
    got = _json(_cli("power", "--metric", "arpu", "--method", "fixed",
                     "--baseline-mean", "1e308", "--baseline-sd", "1e300", "--relative-mde", "-0.5",
                     "--n-per-variant", "1000"))  # fmt: skip
    assert got["power"] == pytest.approx(1.0)
    assert got["assumptions"]["baseline_sd"] == 1e300


def test_mde_solve_caps_the_search_inside_the_float_range():
    # The search started at a +1e6 lift, whose planned mean overflows for a 1e303 baseline.
    got = _json(_cli("power", "--metric", "arpu", "--method", "fixed",
                     "--baseline-mean", "1e303", "--baseline-sd", "1e303", "--power", "0.8",
                     "--n-per-variant", "1000"))  # fmt: skip
    ref = _json(_cli("power", "--metric", "arpu", "--method", "fixed",
                     "--baseline-mean", "1", "--baseline-sd", "1", "--power", "0.8",
                     "--n-per-variant", "1000"))  # fmt: skip
    assert got["relative_mde"] == pytest.approx(ref["relative_mde"], rel=1e-9)

"""The default mSPRT mixing scale ``sequential_tau`` (issues #93, #95 and #101).

The default is 10% of the average absolute mean of the two arms. It is unit-free
(rescaling the data rescales it), continuous in the data, and shared by ``analyze`` and the
planners, so a plan and the analysis it is for use the same test.
"""

from __future__ import annotations

import json
import math
from statistics import NormalDist

import numpy as np
import pytest
from click.testing import CliRunner

from ablift.cli import cli
from ablift.engine import adjusted_difference_se, analyze, msprt_statistic, parse_payload
from ablift.planning import sequential_duration_arpu, sequential_duration_conversion
from ablift.power import power_analysis
from ablift.stats import default_sequential_tau


def _zero_vs_tiny_control(control_sum: float) -> dict:
    """Issue #95: 1000 users per arm, a treatment mean of 0.1 and a control of ~0 revenue."""
    return {
        "method": "sequential",
        "primary_metric": "arpu",
        "variants": [
            {
                "name": "control",
                "is_control": True,
                "visitors": 1000,
                "revenue_sum": control_sum,
                "revenue_sum_squares": control_sum**2,
            },
            {
                "name": "treatment",
                "visitors": 1000,
                "revenue_sum": 100.0,
                "revenue_sum_squares": 1000.0,
            },
        ],
    }


def test_zero_and_tiny_control_mean_give_the_same_sequential_test():
    zero = analyze(parse_payload(_zero_vs_tiny_control(0.0))).comparisons[0]
    tiny = analyze(parse_payload(_zero_vs_tiny_control(1e-6))).comparisons[0]
    assert zero.e_value is not None and tiny.e_value is not None
    assert math.isclose(zero.e_value, tiny.e_value, rel_tol=1e-6)
    assert zero.p_value is not None and tiny.p_value is not None
    assert math.isclose(zero.p_value, tiny.p_value, rel_tol=1e-6)
    assert zero.ci_low is not None and tiny.ci_low is not None
    assert zero.ci_high is not None and tiny.ci_high is not None
    assert math.isclose(zero.ci_low, tiny.ci_low, rel_tol=1e-5)
    assert math.isclose(zero.ci_high, tiny.ci_high, rel_tol=1e-5)
    # A finite, informative interval rather than +/- 24 million.
    assert tiny.ci_high - tiny.ci_low < 1.0


@pytest.mark.parametrize("metric", ["arpu", "ratio"])
def test_default_tau_is_continuous_at_a_zero_control_mean(metric):
    at_zero = default_sequential_tau(metric, 0.0, 0.1, 0.05)
    for c_mean in (1e-300, 1e-12, 1e-9, -1e-9):
        assert math.isclose(
            default_sequential_tau(metric, c_mean, 0.1, 0.05), at_zero, rel_tol=1e-6
        )
    assert at_zero == pytest.approx(0.005)


@pytest.mark.parametrize("metric", ["arpu", "ratio"])
def test_default_tau_is_ten_percent_of_the_average_absolute_mean(metric):
    assert default_sequential_tau(metric, 10.0, 12.0, 0.5) == pytest.approx(1.1)
    assert default_sequential_tau(metric, 12.0, 10.0, 0.5) == pytest.approx(1.1)
    assert default_sequential_tau(metric, -10.0, 4.0, 0.5) == pytest.approx(0.7)
    # Both means zero: the difference is zero too, so only the interval width depends on it.
    assert default_sequential_tau(metric, 0.0, 0.0, 0.5) == pytest.approx(0.05)


def test_default_tau_for_conversion_rates_is_ten_percent_of_the_average_rate():
    """Issue #101: the same averaged rule as ARPU, so a zero control does not collapse tau."""
    assert default_sequential_tau("conversion_rate", 0.05, 0.08, 0.01) == pytest.approx(0.0065)
    assert default_sequential_tau("conversion_rate", 0.08, 0.05, 0.01) == pytest.approx(0.0065)
    assert default_sequential_tau("conversion_rate", 0.0, 0.3, 0.01) == pytest.approx(0.015)
    # Both rates 0: a tiny absolute floor (rates have no unit), whatever the standard error.
    assert default_sequential_tau("conversion_rate", 0.0, 0.0, 0.01) == 1e-6


def test_default_conversion_tau_is_continuous_at_a_zero_control_rate():
    at_zero = default_sequential_tau("conversion_rate", 0.0, 0.1)
    for c_rate in (1e-300, 1e-12, 1e-9):
        assert math.isclose(
            default_sequential_tau("conversion_rate", c_rate, 0.1), at_zero, rel_tol=1e-6
        )
    # The floor joins the averaged rule continuously as both rates shrink to 0.
    for c_rate, t_rate in ((1e-5, 1e-5), (1e-6, 3e-5), (0.0, 1e-9)):
        tau = default_sequential_tau("conversion_rate", c_rate, t_rate)
        assert tau == pytest.approx(max(0.05 * (c_rate + t_rate), 1e-6))


def _conversion_payload(control: tuple[int, int], treatment: tuple[int, int]) -> dict:
    return {
        "method": "sequential",
        "primary_metric": "conversion_rate",
        "variants": [
            {
                "name": "control",
                "is_control": True,
                "visitors": control[1],
                "conversions": control[0],
            },
            {"name": "treatment", "visitors": treatment[1], "conversions": treatment[0]},
        ],
    }


def test_zero_control_primary_conversion_lift_is_significant():
    """Issue #101: 0/2000 vs 60/2000 (z ~ 7.7) was not significant, e = 1.0001, with tau = 1e-6."""
    comp = analyze(parse_payload(_conversion_payload((0, 2000), (60, 2000)))).comparisons[0]
    assert comp.significant
    assert comp.e_value is not None and comp.e_value > 20
    assert comp.ci_low is not None and comp.ci_low > 0
    assert comp.ci_high is not None and comp.ci_high < 0.1


@pytest.mark.parametrize("max_relative_change", [0.5, 0.0])
def test_zero_control_conversion_guardrail_fails_on_a_regression(max_relative_change):
    """Issue #101: an error rate going from 0/10000 to 1000/10000 must fail its guardrail."""
    payload = _conversion_payload((500, 10_000), (510, 10_000))
    payload["guardrails"] = [
        {
            "name": "errors",
            "metric": "conversion_rate",
            "direction": "decrease",
            "max_relative_change": max_relative_change,
            "variants": [
                {"name": "control", "conversions": 0},
                {"name": "treatment", "conversions": 1000},
            ],
        }
    ]
    (guardrail,) = analyze(parse_payload(payload)).guardrails
    assert not guardrail.passed, guardrail.reason
    assert guardrail.reason.startswith("Statistically significant regression"), guardrail.reason
    assert guardrail.comparison is not None and guardrail.comparison.significant


# Issue #93: the same experiment in dollars and in nano-dollars, as (mean, sd).
DOLLARS = (12.5, 25.0)
NANO_DOLLARS = (1.25e-08, 2.5e-08)


def test_sequential_arpu_duration_does_not_depend_on_currency_unit():
    """Issue #93: the 1e-6 tau floor made nano-dollar plans twice as long."""

    def plan(mean: float, sd: float) -> tuple[int | None, float | None]:
        result = sequential_duration_arpu(mean, 0.05, 50_000, baseline_sd=sd)
        return result.n_per_variant, result.estimated_days

    assert plan(*NANO_DOLLARS) == plan(*DOLLARS)


def test_sequential_arpu_power_does_not_depend_on_currency_unit():
    def power(mean: float, sd: float) -> float:
        return power_analysis(
            method="sequential",
            metric="arpu",
            n_per_variant=52_713,
            relative_mde=0.05,
            baseline_mean=mean,
            baseline_sd=sd,
        ).power

    def mde(mean: float, sd: float) -> float:
        return power_analysis(
            method="sequential",
            metric="arpu",
            n_per_variant=52_713,
            power=0.8,
            baseline_mean=mean,
            baseline_sd=sd,
        ).relative_mde

    assert math.isclose(power(*NANO_DOLLARS), power(*DOLLARS), rel_tol=1e-9)
    assert math.isclose(mde(*NANO_DOLLARS), mde(*DOLLARS), rel_tol=1e-9)


@pytest.mark.parametrize("relative_mde", [0.05, -0.05])
def test_arpu_plan_uses_the_analysis_default_tau(relative_mde):
    plan = sequential_duration_arpu(12.5, relative_mde, 50_000, baseline_sd=25.0)
    mu1, mu2 = 12.5, 12.5 * (1 + relative_mde)
    expected = default_sequential_tau("arpu", mu1, mu2, 0.0)
    assert plan.assumptions["sequential_tau"] == expected
    assert expected == pytest.approx(0.1 * (mu1 + mu2) / 2)
    power = power_analysis(
        method="sequential",
        metric="arpu",
        n_per_variant=10_000,
        relative_mde=relative_mde,
        baseline_mean=12.5,
        baseline_sd=25.0,
    )
    assert power.assumptions["sequential_tau"] == expected


@pytest.mark.parametrize("relative_mde", [0.1, -0.1, 2.0])
def test_conversion_plan_uses_the_analysis_default_tau(relative_mde):
    """Issue #101: duration and power use the tau `analyze` uses at the planned rates."""
    p1 = 0.04
    p2 = p1 * (1 + relative_mde)
    expected = default_sequential_tau("conversion_rate", p1, p2)
    assert expected == pytest.approx(0.05 * (p1 + p2))
    plan = sequential_duration_conversion(p1, relative_mde, 50_000)
    assert plan.assumptions["sequential_tau"] == expected
    power = power_analysis(
        method="sequential",
        metric="conversion_rate",
        n_per_variant=10_000,
        relative_mde=relative_mde,
        baseline_rate=p1,
    )
    assert power.assumptions["sequential_tau"] == expected

    # Data observed exactly at the planned rates get the e-value the plan assumed.
    n = 100_000
    observed = _conversion_payload((round(p1 * n), n), (round(p2 * n), n))
    comp = analyze(parse_payload(observed)).comparisons[0]
    se = adjusted_difference_se(round(p1 * n), n, round(p2 * n), n)
    assert comp.e_value == pytest.approx(msprt_statistic(p2 - p1, se, expected), rel=1e-12)


def test_conversion_mde_solve_evaluates_the_default_tau_at_each_candidate_mde():
    """The conversion default depends on the planned treatment rate, so the bisection must
    recompute it. With 300 users per arm at a 1% baseline the solved lift is several hundred
    percent, so a tau fixed at the baseline (0.1 * p1) would be far from the one at the solved
    rates."""

    def plan(power: float | None = None, relative_mde: float | None = None):
        return power_analysis(
            method="sequential",
            metric="conversion_rate",
            n_per_variant=300,
            power=power,
            relative_mde=relative_mde,
            baseline_rate=0.01,
        )

    solved = plan(power=0.8)
    mde = solved.relative_mde
    assert mde > 2
    p1, p2 = 0.01, 0.01 * (1 + mde)
    tau = default_sequential_tau("conversion_rate", p1, p2)
    assert solved.assumptions["sequential_tau"] == tau
    assert plan(relative_mde=mde).power == pytest.approx(0.8, abs=1e-6)
    # Independently of the solver: the mSPRT with the analysis tau at the solved rates has the
    # target power. A tau frozen at any other lift during the bisection lands elsewhere.
    v = (p1 * (1 - p1) + p2 * (1 - p2)) / 300
    assert _msprt_power(v, p2 - p1, tau, 0.05) == pytest.approx(0.8, abs=1e-6)


def _msprt_power(v: float, delta: float, tau: float, alpha: float) -> float:
    """P(e-value >= 1/alpha) for a Normal difference estimate with variance ``v``: the mixture
    likelihood ratio sqrt(v/(v+tau^2)) exp(d^2 tau^2 / (2 v (v+tau^2))) crosses 1/alpha when
    |d| exceeds the bound below."""
    t2 = tau * tau
    bound = math.sqrt(2 * v * (v + t2) / t2 * (math.log(1 / alpha) + 0.5 * math.log((v + t2) / v)))
    sd = math.sqrt(v)
    return 1 - NormalDist(delta, sd).cdf(bound) + NormalDist(delta, sd).cdf(-bound)


def _cli_json(args: list[str]) -> dict:
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


@pytest.mark.parametrize(("mean", "sd"), [("12.5", "25.0"), ("1.25e-08", "2.5e-08")])
def test_cli_plans_match_the_issue_93_dollar_numbers(mean, sd):
    base = ["--metric", "arpu", "--method", "sequential", "--baseline-mean", mean]
    base += ["--baseline-sd", sd, "--relative-mde", "0.05"]
    dollars_n = sequential_duration_arpu(12.5, 0.05, 50_000, baseline_sd=25.0).n_per_variant
    duration = _cli_json(["duration", *base, "--daily-traffic", "50000"])
    assert duration["n_per_variant"] == dollars_n
    power = _cli_json(["power", *base, "--n-per-variant", str(dollars_n)])
    assert power["power"] == pytest.approx(0.8, abs=0.01)


def test_mde_solve_evaluates_the_default_tau_at_each_candidate_mde():
    """The default tau depends on the planned treatment mean, so the bisection must recompute it.

    With 50 users per arm and a CV of 30 the solved lift is huge (about +4,500%), so a tau fixed
    at the baseline would be far from the one `analyze` uses at the solved means.
    """

    def plan(power: float | None = None, relative_mde: float | None = None):
        return power_analysis(
            method="sequential",
            metric="arpu",
            n_per_variant=50,
            power=power,
            relative_mde=relative_mde,
            baseline_mean=10.0,
            baseline_cv=30.0,
        )

    solved = plan(power=0.8)
    mde = solved.relative_mde
    assert mde > 10
    assert solved.assumptions["sequential_tau"] == default_sequential_tau(
        "arpu", 10.0, 10.0 * (1 + mde)
    )
    assert plan(relative_mde=mde).power == pytest.approx(0.8, abs=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize(("rate", "n_max"), [(0.001, 20_000), (0.01, 100_000)])
def test_default_conversion_tau_keeps_type_i_error_under_alpha_at_small_rates(rate, n_max):
    """Issue #101: the default tau now depends on the observed treatment rate, so check the
    always-valid test still holds alpha under the null with repeated looks, built from the same
    pieces `analyze` uses. Seeded; in 2,000 runs a rate of 0.05 has a Monte Carlo SE of 0.005,
    and the observed rates are far below it (0.0 and 0.0135; see the PR for 5,000-20,000-run
    tables)."""
    rng = np.random.default_rng(101)
    reps, looks, alpha = 2000, 20, 0.05
    step = n_max // looks
    control = rng.binomial(step, rate, size=(reps, looks)).cumsum(axis=1)
    treatment = rng.binomial(step, rate, size=(reps, looks)).cumsum(axis=1)
    rejections = 0
    for xc_path, xt_path in zip(control, treatment, strict=True):
        for look, (xc, xt) in enumerate(zip(xc_path, xt_path, strict=True), start=1):
            n = step * look
            c, t = xc / n, xt / n
            se = adjusted_difference_se(int(xc), n, int(xt), n)
            tau = default_sequential_tau("conversion_rate", c, t, se)
            if msprt_statistic(t - c, se, tau) >= 1 / alpha:
                rejections += 1
                break
    assert rejections / reps < alpha

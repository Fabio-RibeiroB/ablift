"""The default mSPRT mixing scale ``sequential_tau`` (issues #93 and #95).

For a continuous metric the default is 10% of the average absolute mean of the two arms. It is unit-free
(rescaling the data rescales it), continuous in the data, and shared by ``analyze`` and the
planners, so a plan and the analysis it is for use the same test.
"""

from __future__ import annotations

import json
import math

import pytest
from click.testing import CliRunner

from ablift.cli import cli
from ablift.engine import analyze, parse_payload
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


def test_default_tau_for_conversion_rates_is_unchanged():
    assert default_sequential_tau("conversion_rate", 0.05, 0.08, 0.01) == pytest.approx(0.005)
    assert default_sequential_tau("conversion_rate", 0.0, 0.3, 0.01) == 1e-6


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


def test_conversion_plan_tau_is_unchanged():
    plan = sequential_duration_conversion(0.04, 0.1, 50_000)
    assert plan.assumptions["sequential_tau"] == pytest.approx(0.004)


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

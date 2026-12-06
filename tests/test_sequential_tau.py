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
from ablift.engine import (
    adjusted_difference_se,
    analyze,
    msprt_statistic,
    parse_payload,
    sequential_conversion_se,
)
from ablift.planning import sequential_duration_arpu, sequential_duration_conversion
from ablift.power import power_analysis
from ablift.stats import default_guardrail_sequential_tau, default_sequential_tau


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
    # No jump where the 1e-6 floor takes over (both rates near 2e-5) or as both shrink to 0.
    for c_rate, t_rate in ((1e-5, 1e-5), (1e-6, 3e-5), (0.0, 1e-9), (0.0, 0.0)):
        tau = default_sequential_tau("conversion_rate", c_rate, t_rate)
        nudged = default_sequential_tau("conversion_rate", c_rate + 1e-12, t_rate + 1e-12)
        assert math.isclose(tau, nudged, rel_tol=1e-6)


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
        relative_mde = power_analysis(
            method="sequential",
            metric="arpu",
            n_per_variant=52_713,
            power=0.8,
            baseline_mean=mean,
            baseline_sd=sd,
        ).relative_mde
        assert relative_mde is not None
        return relative_mde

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
    se = sequential_conversion_se(round(p1 * n), n, round(p2 * n), n)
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
    v_true = (p1 * (1 - p1) + p2 * (1 - p2)) / 300
    p_bar = 0.5 * (p1 + p2)
    v_test = max(2 * p_bar * (1 - p_bar) / 300, v_true)
    assert _msprt_power(v_test, p2 - p1, tau, 0.05, v_true=v_true) == pytest.approx(0.8, abs=1e-6)


def _msprt_power(
    v: float, delta: float, tau: float, alpha: float, *, v_true: float | None = None
) -> float:
    """P(e-value >= 1/alpha) for a Normal difference estimate with test variance ``v`` and true
    variance ``v_true``: the mixture likelihood ratio
    sqrt(v/(v+tau^2)) exp(d^2 tau^2 / (2 v (v+tau^2))) crosses 1/alpha when |d| exceeds the
    bound below."""
    t2 = tau * tau
    bound = math.sqrt(2 * v * (v + t2) / t2 * (math.log(1 / alpha) + 0.5 * math.log((v + t2) / v)))
    sd = math.sqrt(v if v_true is None else v_true)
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


def _sequential_conversion_se_vectorised(xc, nc, xt, nt):
    total = nc + nt + 2.0
    p_pool = (xc + xt + 1.0) / total
    q_pool = (nc - xc + nt - xt + 1.0) / total
    se_pool = np.sqrt(p_pool * q_pool * (1.0 / nc + 1.0 / nt))
    pc, pt = (xc + 1.0) / (nc + 2.0), (xt + 1.0) / (nt + 2.0)
    se_ac = np.sqrt(pc * (1.0 - pc) / (nc + 2.0) + pt * (1.0 - pt) / (nt + 2.0))
    return np.maximum(se_pool, se_ac)


def _first_look_rejections(
    tau_rule,
    *,
    rate,
    n_max,
    looks,
    reps,
    seed,
    alpha=0.05,
    n_treatment_max=None,
    rate_treatment=None,
    center=0.0,
):
    """Whether each replicate ever crosses ``1/alpha`` around ``center`` over ``looks`` looks.

    ``n_max`` is the control arm's final size and ``n_treatment_max`` the treatment's (equal
    by default). With ``rate_treatment=None`` and ``center=0.0`` this is null Type I error;
    with ``rate_treatment=p_t`` and ``center=p_t - rate`` this is H1 always-valid CI
    miscoverage. Vectorised copies of `sequential_conversion_se` and `msprt_statistic`
    (checked against them below), so 20,000 replicates x 200 looks takes seconds.
    """
    rng = np.random.default_rng(seed)
    step_c = n_max // looks
    step_t = (n_max if n_treatment_max is None else n_treatment_max) // looks
    p_t = rate if rate_treatment is None else rate_treatment
    nc = step_c * np.arange(1, looks + 1)
    nt = step_t * np.arange(1, looks + 1)
    xc = rng.binomial(step_c, rate, size=(reps, looks)).cumsum(axis=1)
    xt = rng.binomial(step_t, p_t, size=(reps, looks)).cumsum(axis=1)
    se = _sequential_conversion_se_vectorised(xc, nc, xt, nt)
    c, t = xc / nc, xt / nt
    tau = tau_rule(c, t)
    h = np.hypot(se, tau)
    a = np.abs((t - c) - center) / se * (tau / h)
    log_e = np.log(se / h) + 0.5 * a * a
    for i, j in zip(rng.integers(reps, size=50), rng.integers(looks, size=50), strict=True):
        assert se[i, j] == pytest.approx(
            sequential_conversion_se(int(xc[i, j]), int(nc[j]), int(xt[i, j]), int(nt[j]))
        )
        e = msprt_statistic((t[i, j] - c[i, j]) - center, se[i, j], tau[i, j])
        assert np.exp(log_e[i, j]) == pytest.approx(e, rel=1e-9)
    return (log_e >= math.log(1 / alpha)).any(axis=1)


def _checked_tau_rule(vectorised, scalar):
    """``vectorised`` applied to whole arrays, spot-checked against the library's ``scalar``
    rule on random cells and at the smallest and largest tau (a per-cell Python loop over
    20,000 x 200 cells took ~20 s)."""

    def rule(c, t):
        tau = vectorised(c, t)
        cells = [*np.random.default_rng(0).integers(c.size, size=50), tau.argmin(), tau.argmax()]
        for k in cells:
            expected = scalar("conversion_rate", c.flat[k], t.flat[k])
            assert tau.flat[k] == pytest.approx(expected, rel=1e-12), (c.flat[k], t.flat[k])
        return tau

    return rule


def _default_tau_vectorised(c, t):
    return np.maximum(0.05 * (np.abs(c) + np.abs(t)), 1e-6)


def _guardrail_tau_vectorised(c, t):
    avg = 0.5 * (c + t)
    return np.maximum(_default_tau_vectorised(c, t), 0.01 * np.sqrt(avg * (1 - avg)))


@pytest.mark.slow
def test_default_conversion_tau_is_as_valid_as_a_tau_fixed_at_the_true_rate():
    """Issue #101: the default tau now depends on the observed treatment rate. The mSPRT is so
    conservative that "type-I below alpha" cannot tell a valid rule from an invalid one, so
    compare, on the same null data, with an oracle tau fixed in advance at the true rate (exactly
    anytime-valid). The default must not reject more often than the oracle beyond Monte Carlo
    error, and the same check must catch an adaptive rule that is known to be invalid."""
    rate, reps = 0.01, 20_000
    design = {"rate": rate, "n_max": 1_000_000, "looks": 200, "reps": reps, "seed": 101}

    default = _checked_tau_rule(_default_tau_vectorised, default_sequential_tau)

    oracle = _first_look_rejections(
        lambda c, t: np.full_like(c, default_sequential_tau("conversion_rate", rate, rate)),
        **design,
    )

    def excess(rule) -> tuple[float, float]:
        diff = _first_look_rejections(rule, **design).astype(float) - oracle
        return diff.mean(), 3 * diff.std(ddof=1) / math.sqrt(reps)

    assert oracle.mean() < 0.05
    gap, bound = excess(default)
    assert gap <= bound, (gap, bound)
    # A tau chosen from the observed difference itself is invalid: the check must see it.
    gap, bound = excess(lambda c, t: np.maximum(np.abs(t - c), 1e-6))
    assert gap > bound, (gap, bound)


def _rare_event_floor(c: float, t: float) -> float:
    avg = 0.5 * (c + t)
    return 0.01 * math.sqrt(avg * (1 - avg))


def test_guardrail_conversion_tau_floors_at_one_percent_of_the_per_user_sd():
    """Issue #106: below a ~1% rate, 10% of the rate shrinks faster than the noise (as p, not
    sqrt(p)), so a jump from a zero or near-zero control needed ~55 events to detect."""
    for c, t in ((0.0, 0.004), (0.0003, 0.004), (0.004, 0.0003), (0.0, 1e-6)):
        assert default_guardrail_sequential_tau("conversion_rate", c, t) == pytest.approx(
            _rare_event_floor(c, t)
        )
    # At and above the crossover (avg / (1 - avg) = 0.01) it is the 10% default exactly.
    for c, t in ((0.0101, 0.0101), (0.02, 0.03), (0.3, 0.34)):
        rule = default_guardrail_sequential_tau("conversion_rate", c, t)
        assert rule == default_sequential_tau("conversion_rate", c, t)
    # Symmetric, continuous at the crossover and at 0, and never below the 1e-6 floor.
    assert default_guardrail_sequential_tau("conversion_rate", 0.0, 0.0) == 1e-6
    crossover = 1 / 101
    for c, t in ((crossover, crossover), (0.0, 0.0), (0.0, 0.003)):
        tau = default_guardrail_sequential_tau("conversion_rate", c, t)
        nudged = default_guardrail_sequential_tau("conversion_rate", c + 1e-12, t + 1e-12)
        assert math.isclose(tau, nudged, rel_tol=1e-5)


@pytest.mark.parametrize("metric", ["arpu", "ratio"])
def test_guardrail_tau_for_means_is_the_usual_default(metric):
    for args in ((10.0, 12.0, 0.5), (0.0, 1e-4, 0.5), (0.0, 0.0, 0.5)):
        assert default_guardrail_sequential_tau(metric, *args) == default_sequential_tau(
            metric, *args
        )


def test_sequential_conversion_se_properties():
    """Issue #119: sequential_conversion_se is symmetric, positive, and prevents small-arm
    variance collapse while never shrinking below the unpooled Agresti-Caffo SE."""
    cases = [
        (0, 10, 0, 10),
        (10, 10, 10, 10),
        (0, 90_000, 0, 10_000),
        (35, 112_500, 0, 12_500),
        (3, 10_000, 40, 10_000),
        (900_000, 900_000, 100_000, 100_000),
        (1, 9, 0, 1),
    ]
    for x1, n1, x2, n2 in cases:
        se = sequential_conversion_se(x1, n1, x2, n2)
        assert math.isfinite(se) and se > 0
        assert se == pytest.approx(sequential_conversion_se(x2, n2, x1, n1), rel=1e-15)
        assert se == pytest.approx(sequential_conversion_se(n1 - x1, n1, n2 - x2, n2), rel=1e-15)
        assert se >= adjusted_difference_se(x1, n1, x2, n2)

    # Early rare-rate 90/10 look with 0 events in the small arm: unpooled Agresti-Caffo collapses,
    # while sequential_conversion_se stays at the pooled null SE (~1.7x larger).
    unpooled = adjusted_difference_se(35, 112_500, 0, 12_500)
    seq_se = sequential_conversion_se(35, 112_500, 0, 12_500)
    assert seq_se > 1.5 * unpooled


def test_sequential_conversion_ci_agrees_with_e_value_under_uneven_splits():
    """e_value >= 1/alpha iff 0 is outside [ci_low, ci_high], including uneven splits."""
    for c, t, tau in (
        ((35, 112_500), (0, 12_500), 0.0003),
        ((30, 90_000), (15, 10_000), 0.001),
        ((200, 90_000), (0, 10_000), 0.002),
        ((0, 90_000), (25, 10_000), 0.002),
    ):
        payload = {**_conversion_payload(c, t), "sequential_tau": tau}
        comp = analyze(parse_payload(payload)).comparisons[0]
        assert comp.ci_low is not None and comp.ci_high is not None
        excludes_zero = comp.ci_low > 0.0 or comp.ci_high < 0.0
        assert excludes_zero == comp.significant


@pytest.mark.slow
@pytest.mark.parametrize(
    ("rate", "n_control", "n_treatment"),
    [
        (0.0003, 1_000_000, 1_000_000),
        (0.0003, 100_000, 100_000),
        (0.002, 1_000_000, 1_000_000),
        # Issue #119: uneven traffic splits (90/10, 80/20, 95/5) at rare rates.
        (0.0003, 900_000, 100_000),
        (0.0003, 800_000, 200_000),
        (0.0003, 9_500_000, 500_000),
        (0.0001, 9_000_000, 1_000_000),
        (0.002, 900_000, 100_000),
    ],
)
def test_rare_event_guardrail_tau_is_as_valid_as_a_tau_fixed_at_the_true_rate(
    rate, n_control, n_treatment
):
    """Issues #106 and #119: the same oracle check as above for the guardrail default, at rare
    rates where its floor is active, across balanced and uneven splits. It must not reject more
    often than a tau fixed in advance at the true rate, and on the same data the check must catch
    an invalid rule."""
    reps = 20_000
    design = {
        "rate": rate,
        "n_max": n_control,
        "n_treatment_max": n_treatment,
        "looks": 200,
        "reps": reps,
        "seed": 106,
    }
    tau_at_truth = default_guardrail_sequential_tau("conversion_rate", rate, rate)
    assert tau_at_truth == pytest.approx(_rare_event_floor(rate, rate))
    oracle = _first_look_rejections(lambda c, t: np.full_like(c, tau_at_truth), **design)
    rule = _checked_tau_rule(_guardrail_tau_vectorised, default_guardrail_sequential_tau)

    def excess(tau_rule) -> tuple[float, float]:
        diff = _first_look_rejections(tau_rule, **design).astype(float) - oracle
        return diff.mean(), 3 * diff.std(ddof=1) / math.sqrt(reps)

    assert oracle.mean() < 0.05
    gap, bound = excess(rule)
    assert gap <= bound, (gap, bound)
    # A tau chosen from the observed difference itself is invalid: the check must see it.
    gap, bound = excess(lambda c, t: np.maximum(np.abs(t - c), 1e-6))
    assert gap > bound, (gap, bound)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("rate", "n_control", "n_treatment", "tau"),
    [
        # Unpooled Agresti-Caffo exceeded alpha (~6.5-7.0%) on 90/10 and 95/5.
        (0.0003, 900_000, 100_000, 0.0003),
        (0.0003, 950_000, 50_000, 0.0003),
        (0.05, 90_000, 10_000, 0.05),
        # Pure pooled SE exceeded alpha (~6-10%) on 95/5 and 99/1 due to small-arm right skew.
        (0.0003, 950_000, 50_000, 0.003),
        (0.0003, 990_000, 10_000, 0.003),
    ],
)
def test_uneven_split_explicit_tau_controls_type_one_error(rate, n_control, n_treatment, tau):
    """Issue #119: Type I error stays <= alpha at uneven splits for explicit fixed tau."""
    rejected = _first_look_rejections(
        lambda c, t: np.full_like(c, tau),
        rate=rate,
        n_max=n_control,
        n_treatment_max=n_treatment,
        looks=200,
        reps=20_000,
        seed=119,
    )
    assert rejected.mean() < 0.05


@pytest.mark.slow
@pytest.mark.parametrize(
    ("p_control", "p_treatment", "n_control", "n_treatment"),
    [
        # Small arm has a much higher true rate: pure pooled SE underestimates variance and
        # miscovers ~22% and ~65% of runs; max(pooled, unpooled) keeps miscoverage <= alpha.
        (0.001, 0.005, 90_000, 10_000),
        (0.01, 0.10, 90_000, 10_000),
    ],
)
def test_uneven_split_always_valid_ci_covers_true_lift_under_h1(
    p_control, p_treatment, n_control, n_treatment
):
    """Issue #119: taking max(pooled, unpooled) preserves always-valid CI coverage under H1."""
    tau = default_guardrail_sequential_tau("conversion_rate", p_control, p_treatment)
    miscovered = _first_look_rejections(
        lambda c, t: np.full_like(c, tau),
        rate=p_control,
        rate_treatment=p_treatment,
        center=p_treatment - p_control,
        n_max=n_control,
        n_treatment_max=n_treatment,
        looks=200,
        reps=20_000,
        seed=119,
    )
    assert miscovered.mean() < 0.05

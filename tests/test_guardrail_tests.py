"""Statistical guardrail tests: the opt-in non-inferiority test (issue #172) and one harm-test
level for every method (issue #173), checked against statsmodels, scipy and closed forms."""

from __future__ import annotations

import json
import math
import re
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner
from scipy import integrate, stats
from statsmodels.stats.proportion import confint_proportions_2indep
from statsmodels.stats.proportion import test_proportions_2indep as proportions_2indep_test

from ablift.cli import cli
from ablift.decision import guardrail_test_level
from ablift.engine import analyze, compute_input_hash, parse_payload
from ablift.models import AnalysisResult
from ablift.reporting import build_markdown_report
from ablift.schemas import build_analyze_input_schema, build_analyze_output_schema

METHODS = ["fixed", "sequential", "bayesian"]


def run(payload: dict[str, Any]) -> AnalysisResult:
    return analyze(parse_payload(payload))


def issue_172_payload(method: str = "fixed", **guardrail: Any) -> dict[str, Any]:
    """The example from issue #172: crash rate 2.0% -> 2.4% against a 5% limit."""
    return {
        "experiment_name": "guardrail-burden",
        "method": method,
        "primary_metric": "conversion_rate",
        "variants": [
            {"name": "control", "is_control": True, "visitors": 5000, "conversions": 500},
            {"name": "treatment", "visitors": 5000, "conversions": 600},
        ],
        "guardrails": [
            {
                "name": "crash_rate",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.05,
                "variants": [
                    {"name": "control", "conversions": 100},
                    {"name": "treatment", "conversions": 120},
                ],
                **guardrail,
            }
        ],
        "decision_policy": {"enabled": True},
    }


def issue_173_payload(method: str) -> dict[str, Any]:
    """The example from issue #173: arm ``d`` moves the crash rate from 2.00% to 2.35%."""
    return {
        "experiment_name": "guardrail-alpha",
        "method": method,
        "primary_metric": "conversion_rate",
        "variants": [
            {"name": "control", "is_control": True, "visitors": 20000, "conversions": 2000},
            {"name": "a", "visitors": 20000, "conversions": 2010},
            {"name": "b", "visitors": 20000, "conversions": 2020},
            {"name": "c", "visitors": 20000, "conversions": 2000},
            {"name": "d", "visitors": 20000, "conversions": 2030},
        ],
        "guardrails": [
            {
                "name": "crash_rate",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.0,
                "variants": [
                    {"name": "control", "conversions": 400},
                    {"name": "a", "conversions": 400},
                    {"name": "b", "conversions": 405},
                    {"name": "c", "conversions": 398},
                    {"name": "d", "conversions": 470},
                ],
            }
        ],
    }


def two_arm_payload(
    method: str,
    control: tuple[int, int],
    treatment: tuple[int, int],
    *,
    direction: str = "decrease",
    max_relative_change: float = 0.05,
    alpha: float = 0.05,
    **guardrail: Any,
) -> dict[str, Any]:
    """A flat primary metric with one conversion guardrail of ``(conversions, visitors)``."""
    return {
        "method": method,
        "alpha": alpha,
        "variants": [
            {"name": "control", "is_control": True, "visitors": control[1], "conversions": 100},
            {"name": "treatment", "visitors": treatment[1], "conversions": 100},
        ],
        "guardrails": [
            {
                "name": "errors",
                "metric": "conversion_rate",
                "direction": direction,
                "max_relative_change": max_relative_change,
                "variants": [
                    {"name": "control", "conversions": control[0]},
                    {"name": "treatment", "conversions": treatment[0]},
                ],
                **guardrail,
            }
        ],
    }


# --- Issue #172: non-inferiority ---------------------------------------------------------


def test_issue_172_example_still_passes_the_default_harm_test() -> None:
    """Existing guardrails keep their behaviour: no proven regression, so it passes."""
    result = run(issue_172_payload())
    (g,) = result.guardrails
    assert g.passed and g.test == "harm"
    # The harm test passes, but the data do not rule out the 20% rise either.
    assert g.outcome == "inconclusive"
    assert g.reason.startswith("No statistically significant regression beyond 5.00%")
    assert result.recommendation is not None
    assert result.recommendation.action == "ship_treatment"


@pytest.mark.parametrize(
    ("method", "action"),
    [
        ("fixed", "do_not_ship"),
        ("sequential", "continue_collecting_data"),
        ("bayesian", "continue_collecting_data"),
    ],
)
def test_issue_172_example_is_inconclusive_under_non_inferiority(method: str, action: str) -> None:
    payload = issue_172_payload(method, test="non_inferiority")
    if method == "bayesian":
        payload["decision_policy"] = {"enabled": True, "bayes_prob_beats_control": 0.95}
    result = run(payload)
    (g,) = result.guardrails
    assert not g.passed and g.test == "non_inferiority" and g.outcome == "inconclusive"
    assert g.reason.startswith("Inconclusive: no statistically significant regression")
    assert not result.guardrails_passed
    # Inconclusive holds the ship decision instead of reading as a failed guardrail.
    assert "guardrail_inconclusive" in result.risk_flags
    assert "guardrail_failure" not in result.risk_flags
    rec = result.recommendation
    assert rec is not None and rec.action == action
    assert "guardrail_inconclusive" in rec.risk_flags
    assert "crash_rate" in rec.rationale
    report = build_markdown_report(result)
    assert "non-inferiority guardrail is inconclusive" in report
    assert "1 of 1 guardrail inconclusive" in report


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("direction", ["decrease", "increase"])
def test_non_inferiority_passes_when_the_data_rule_out_the_margin(
    method: str, direction: str
) -> None:
    # 200,000 users per arm and equal rates: the margin of 20% of 2% is ~9 standard errors.
    payload = two_arm_payload(
        method,
        (4000, 200_000),
        (4000, 200_000),
        direction=direction,
        max_relative_change=0.2,
        test="non_inferiority",
    )
    payload["decision_policy"] = {"enabled": True}
    result = run(payload)
    (g,) = result.guardrails
    assert g.passed and g.outcome == "non_inferior", g.reason
    assert g.reason.startswith("Non-inferior within 20.00%")
    assert "guardrail_inconclusive" not in result.risk_flags


@pytest.mark.parametrize("method", METHODS)
def test_non_inferiority_fails_on_a_proven_regression(method: str) -> None:
    payload = two_arm_payload(method, (4000, 200_000), (5000, 200_000), test="non_inferiority")
    result = run(payload)
    (g,) = result.guardrails
    assert not g.passed and g.outcome == "regressed"
    assert g.reason.startswith("Statistically significant regression")
    assert "guardrail_failure" in result.risk_flags
    assert "guardrail_inconclusive" not in result.risk_flags


@pytest.mark.parametrize("direction", ["decrease", "increase"])
@pytest.mark.parametrize("limit", [0.05, 0.5])
@pytest.mark.parametrize("treatment", [2000, 3000, 3900, 4000, 4100, 5000, 7000])
def test_fixed_relative_margin_matches_the_statsmodels_risk_ratio_score_test(
    direction: str, limit: float, treatment: int
) -> None:
    """A relative margin is a hypothesis on the risk ratio: treatment / control against 1 + r
    (``decrease``) or 1 - r (``increase``), one-sided at alpha (issue #172)."""
    n, alpha = 100_000, 0.05
    payload = two_arm_payload(
        "fixed",
        (4000, n),
        (treatment, n),
        direction=direction,
        max_relative_change=limit,
        alpha=alpha,
        test="non_inferiority",
    )
    (g,) = run(payload).guardrails
    # The comparison is still the Newcombe interval for the difference, at 1 - 2 alpha.
    low, high = confint_proportions_2indep(
        treatment, n, 4000, n, method="newcomb", compare="diff", alpha=2 * alpha
    )
    assert g.comparison is not None
    assert (g.comparison.ci_low, g.comparison.ci_high) == pytest.approx((low, high), rel=1e-9)

    def score_p(value: float, alternative: str) -> float:
        return proportions_2indep_test(
            treatment,
            n,
            4000,
            n,
            value=value,
            compare="ratio",
            method="score",
            alternative=alternative,
        ).pvalue

    bound = 1 + limit if direction == "decrease" else 1 - limit
    harm, safe = ("larger", "smaller") if direction == "decrease" else ("smaller", "larger")
    regressed, ruled_out = score_p(bound, harm) < alpha, score_p(bound, safe) < alpha
    assert g.passed == ruled_out, g.reason
    assert g.outcome == (
        "regressed" if regressed else "non_inferior" if ruled_out else "inconclusive"
    ), g.reason

    # The bound the reason quotes: estimate +/- z * the score test's standard error at the
    # boundary, from statsmodels' own statistic.
    k = 1 + limit if direction == "decrease" else 1 - limit
    statistic = proportions_2indep_test(
        treatment, n, 4000, n, value=k, compare="ratio", method="score"
    ).statistic
    estimate = treatment / n - k * 4000 / n
    if statistic == 0:  # the estimate is exactly at the boundary, so the statistic holds no se
        return
    se = estimate / statistic
    z = stats.norm.ppf(1 - alpha)
    quoted = estimate + (z if "upper bound" in g.reason else -z) * se
    shown = re.search(r"bound (-?[0-9.e-]+) ", g.reason)
    assert shown is not None and float(shown.group(1)) == pytest.approx(quoted, rel=1e-5)


def test_fixed_relative_margin_is_calibrated_at_the_boundary() -> None:
    """At the relative boundary the non-inferiority test passes about alpha of the time, even
    with a 100% margin. Comparing the interval for treatment - control with r times the
    observed control passed 0.12 of the time (independent review of issue #172)."""
    from ablift.decision import _relative_contrast_interval
    from ablift.models import AnalysisInput, VariantInput

    rng = np.random.default_rng(11)
    n, p_c, limit, alpha, reps = 200_000, 0.02, 1.0, 0.05, 20_000
    c_x = rng.binomial(n, p_c, reps)
    t_x = rng.binomial(n, p_c * (1 + limit), reps)
    inp = AnalysisInput(experiment_name="sim", method="fixed", variants=[])
    passes = 0
    for c, t in zip(c_x, t_x, strict=True):
        interval = _relative_contrast_interval(
            inp,
            "conversion_rate",
            VariantInput("control", n, int(c), is_control=True),
            VariantInput("treatment", n, int(t)),
            1 + limit,
            alpha,
            None,
        )
        assert interval is not None
        passes += interval[1] < 0
    rate = passes / reps
    assert abs(rate - alpha) < 4 * math.sqrt(alpha * (1 - alpha) / reps), rate


@pytest.mark.parametrize("method", METHODS)
def test_a_relative_margin_counts_the_controls_noise(method: str) -> None:
    """The review's counterexample: 4100 -> 8000 of 200,000 against a 100% margin. The risk
    ratio score test gives p = 0.096, so non-inferiority is not shown; it used to ship."""
    payload = two_arm_payload(
        method, (4100, 200_000), (8000, 200_000), max_relative_change=1.0, test="non_inferiority"
    )
    payload["variants"][1]["conversions"] = 300
    payload["decision_policy"] = {"enabled": True, "bayes_prob_beats_control": 0.95}
    result = run(payload)
    (g,) = result.guardrails
    assert g.outcome == "inconclusive", g.reason
    assert result.recommendation is not None
    assert not result.recommendation.action.startswith("ship_")


def test_fixed_arpu_relative_margin_matches_scipy_welch_on_the_scaled_control() -> None:
    n, mean, sd, limit = 4000, 10.0, 8.0, 0.05
    rng = np.random.default_rng(7)
    control, treatment = rng.normal(mean, sd, n), rng.normal(mean + 0.1, sd, n)

    def arm(name: str, x: np.ndarray) -> dict[str, Any]:
        return {"name": name, "visitors": n, "revenue_sum": x.sum(), "revenue_sum_squares": x @ x}

    payload = {
        "method": "fixed",
        "variants": [
            {"name": "control", "is_control": True, "visitors": n, "conversions": 100},
            {"name": "treatment", "visitors": n, "conversions": 100},
        ],
        "guardrails": [
            {
                "name": "latency",
                "metric": "arpu",
                "direction": "decrease",
                "max_relative_change": limit,
                "test": "non_inferiority",
                "variants": [arm("control", control), arm("treatment", treatment)],
            }
        ],
    }
    (g,) = run(payload).guardrails
    # Welch's test of treatment against the control scaled by 1 + r is the contrast test.
    scaled = stats.ttest_ind(treatment, (1 + limit) * control, equal_var=False, alternative="less")
    upper = scaled.confidence_interval(confidence_level=0.95).high
    shown = re.search(r"upper bound (-?[0-9.e-]+) ", g.reason)
    assert shown is not None and float(shown.group(1)) == pytest.approx(upper, rel=1e-5)
    assert g.passed == (upper < 0) == (scaled.pvalue < 0.05)


def _beta_prob_ratio_above(a: tuple[int, int], b: tuple[int, int], k: float) -> float:
    """P(p_t > k * p_c) under Beta(1 + x, 1 + n - x) posteriors, by quadrature."""
    post_c = stats.beta(1 + a[0], 1 + a[1] - a[0])
    post_t = stats.beta(1 + b[0], 1 + b[1] - b[0])
    lo, hi = post_c.ppf(1e-12), post_c.ppf(1 - 1e-12)
    value, _ = integrate.quad(lambda p: post_c.pdf(p) * post_t.sf(k * p), lo, hi, limit=200)
    return value


@pytest.mark.parametrize("limit", [0.05, 1.0])
def test_bayesian_relative_margin_reads_the_posterior_of_the_ratio(limit: float) -> None:
    control, treatment = (100, 5000), (120, 5000)
    payload = issue_172_payload("bayesian", test="non_inferiority", max_relative_change=limit)
    (g,) = run(payload).guardrails
    shown = re.search(r"P\(regressed >=? [0-9.]+%\)=([0-9.]+)", g.reason)
    assert shown is not None
    expected = _beta_prob_ratio_above(control, treatment, 1 + limit)
    assert float(shown.group(1)) == pytest.approx(expected, abs=0.01)


def test_fisher_margin_zero_harm_test_is_one_sided() -> None:
    """Half a two-sided Fisher p is not one-sided for an unbalanced table: 1/10 vs 0/100 has
    two-sided p = 0.091 and one-sided p = 0.091, so no regression at alpha 0.05."""
    payload = two_arm_payload(
        "fixed", (1, 10), (0, 100), direction="increase", max_relative_change=0.0
    )
    for arm in payload["variants"]:
        arm["conversions"] = 1
    (g,) = run(payload).guardrails
    expected = stats.fisher_exact([[0, 100], [1, 9]], alternative="less").pvalue
    assert expected == pytest.approx(1 / 11)
    assert g.passed and g.outcome == "inconclusive", g.reason
    assert f"one-sided Fisher p={expected:.6g}" in g.reason


@pytest.mark.parametrize("x", [(0, 10, 3, 10), (2, 50, 9, 40), (1, 200, 0, 30)])
def test_fisher_one_sided_p_matches_scipy(x: tuple[int, int, int, int]) -> None:
    from ablift.decision import _fisher_one_sided_p
    from ablift.models import VariantInput

    c, t = VariantInput("c", x[1], x[0]), VariantInput("t", x[3], x[2])
    table = [[x[2], x[3] - x[2]], [x[0], x[1] - x[0]]]
    for higher, alternative in ((True, "greater"), (False, "less")):
        expected = stats.fisher_exact(table, alternative=alternative).pvalue
        assert _fisher_one_sided_p(c, t, higher) == pytest.approx(expected, rel=1e-9)


def test_bayesian_non_inferiority_excludes_the_boundary_atom() -> None:
    """Identical all-zero ARPU arms put every posterior draw of the difference at 0, the
    boundary: P(diff > 0) = 0 does not show diff < 0. Fixed and sequential say inconclusive."""
    zero = {"revenue_sum": 0.0, "revenue_sum_squares": 0.0}
    for method in METHODS:
        payload = issue_172_payload(method, test="non_inferiority", metric="arpu")
        payload["guardrails"][0]["variants"] = [
            {"name": "control", **zero},
            {"name": "treatment", **zero},
        ]
        (g,) = run(payload).guardrails
        assert g.outcome == "inconclusive", (method, g.reason)


@pytest.mark.parametrize("method", ["fixed", "sequential"])
def test_inconclusive_loser_does_not_hold_a_safe_winner(method: str) -> None:
    payload = {
        "method": method,
        "variants": [
            {"name": "control", "is_control": True, "visitors": 200_000, "conversions": 8000},
            {"name": "v1", "visitors": 200_000, "conversions": 8000},
            {"name": "v2", "visitors": 200_000, "conversions": 9000},
        ],
        "guardrails": [
            {
                "name": "errors",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.2,
                "test": "non_inferiority",
                "variants": [
                    {"name": "control", "conversions": 4000},
                    {"name": "v1", "visitors": 2000, "conversions": 40},
                    {"name": "v2", "conversions": 4000},
                ],
            }
        ],
        "decision_policy": {"enabled": True},
    }
    result = run(payload)
    outcomes = {g.variant: g.outcome for g in result.guardrails}
    assert outcomes == {"v1": "inconclusive", "v2": "non_inferior"}
    assert result.recommendation is not None
    assert result.recommendation.action == "ship_v2"
    assert "guardrail_inconclusive" in result.risk_flags


def test_srm_stop_labels_an_inconclusive_guardrail_as_inconclusive() -> None:
    payload = issue_172_payload(test="non_inferiority")
    payload["variants"][1]["visitors"] = 6000
    payload["guardrails"][0]["variants"][1]["visitors"] = 6000
    rec = run(payload).recommendation
    assert rec is not None and rec.action == "investigate_data_quality"
    assert rec.risk_flags == ["srm_detected", "guardrail_inconclusive"]


def test_test_is_rejected_on_a_threshold_guardrail() -> None:
    payload = issue_172_payload()
    payload["guardrails"] = [
        {
            "name": "latency",
            "control": 1.0,
            "treatment": 1.0,
            "direction": "decrease",
            "max_relative_change": 0.05,
            "test": "non_inferiority",
        }
    ]
    with pytest.raises(ValueError, match="'test' requires 'variants'"):
        run(payload)


def test_unknown_test_exits_1(tmp_path) -> None:
    path = tmp_path / "in.json"
    path.write_text(json.dumps(issue_172_payload(test="equivalence")))
    result = CliRunner().invoke(cli, ["analyze", str(path), "--no-config"])
    assert result.exit_code == 1
    assert "test" in result.output


def test_schema_documents_the_test_and_outcome() -> None:
    defs = build_analyze_input_schema()["$defs"]
    test = defs["StatisticalGuardrailInput"]["properties"]["test"]
    assert test["enum"] == ["harm", "non_inferiority", None]
    assert "test" not in defs["ThresholdGuardrailInput"]["properties"]
    output = build_analyze_output_schema()["$defs"]["GuardrailResult"]["properties"]
    assert output["outcome"]["enum"] == ["regressed", "non_inferior", "inconclusive", None]


def test_input_hash_ignores_an_unset_test() -> None:
    plain = compute_input_hash(parse_payload(issue_172_payload()))
    assert plain == compute_input_hash(parse_payload(issue_172_payload(test=None)))
    assert plain != compute_input_hash(parse_payload(issue_172_payload(test="non_inferiority")))


def test_threshold_guardrails_have_no_test_or_outcome() -> None:
    payload = issue_172_payload()
    payload["guardrails"] = [
        {
            "name": "latency",
            "control": 1.0,
            "treatment": 1.0,
            "direction": "decrease",
            "max_relative_change": 0.05,
        }
    ]
    (g,) = run(payload).guardrails
    assert g.test is None and g.outcome is None


# --- Issue #173: one harm-test level -----------------------------------------------------


def test_issue_173_example_agrees_across_fixed_and_bayesian() -> None:
    """Arm d's crash rate rise (one-sided p ~0.008) used to pass fixed (Bonferroni, alpha/8)
    and fail Bayesian (one-sided alpha)."""
    for method in ("fixed", "bayesian"):
        result = run(issue_173_payload(method))
        assert {g.variant: g.passed for g in result.guardrails} == {
            "a": True,
            "b": True,
            "c": True,
            "d": False,
        }, method


def test_fixed_margin_zero_harm_test_is_one_sided_alpha_uncorrected() -> None:
    (*_, d) = run(issue_173_payload("fixed")).guardrails
    assert d.comparison is not None and d.comparison.raw_p_value is not None
    # The z-test for 400/20000 vs 470/20000, one-sided towards harm.
    p_c, p_t, n = 400 / 20000, 470 / 20000, 20000
    pooled = (p_c + p_t) / 2
    z = (p_t - p_c) / math.sqrt(pooled * (1 - pooled) * 2 / n)
    assert d.comparison.raw_p_value == pytest.approx(2 * stats.norm.sf(z), rel=1e-9)
    assert stats.norm.sf(z) < 0.05 < 8 * stats.norm.sf(z)  # fails now, passed under Bonferroni
    assert d.comparison.p_value == d.comparison.raw_p_value
    assert "two-sided at 0.1" in d.reason


@pytest.mark.parametrize("method", ["fixed", "sequential"])
@pytest.mark.parametrize("correction", ["none", "bonferroni", "holm", "bh"])
def test_harm_level_does_not_depend_on_arms_or_correction(method: str, correction: str) -> None:
    def verdict(extra_arms: int) -> list[bool]:
        # One-sided p ~0.011: below alpha, above Bonferroni's alpha / (2m) once m = 4.
        payload = two_arm_payload(method, (4000, 100_000), (4200, 100_000), max_relative_change=0.0)
        payload["correction"] = correction
        for i in range(extra_arms):
            name = f"extra{i}"
            payload["variants"].append({"name": name, "visitors": 100_000, "conversions": 100})
            payload["guardrails"][0]["variants"].append({"name": name, "conversions": 4000})
        return [g.passed for g in run(payload).guardrails if g.variant == "treatment"]

    assert verdict(0) == verdict(3) == [method != "fixed"]


def test_bayesian_harm_test_uses_alpha_not_the_policy_threshold() -> None:
    """The ship threshold no longer moves the guardrail's harm level (issue #173)."""
    payload = two_arm_payload(
        "bayesian", (4000, 100_000), (4120, 100_000), max_relative_change=0.0, alpha=0.05
    )
    payload["decision_policy"] = {"enabled": True, "bayes_prob_beats_control": 0.8}
    payload["random_seed"] = 3
    (g,) = run(payload).guardrails
    shown = re.search(r"=([0-9.]+) [<>]", g.reason)
    assert shown is not None
    prob = float(shown.group(1))
    assert 0.8 <= prob < 0.95, g.reason  # failed under the 0.8 policy threshold before
    assert g.passed and "< 0.950" in g.reason


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.2, 0.5, 0.6, 0.99])
def test_guardrail_level_is_alpha_capped_at_one_half(alpha: float) -> None:
    assert guardrail_test_level(alpha) == min(alpha, 0.5)
    for method in METHODS:
        payload = two_arm_payload(method, (4000, 100_000), (4100, 100_000), alpha=alpha)
        payload["guardrails"][0]["test"] = "non_inferiority"
        (g,) = run(payload).guardrails
        # Harm and non-inferiority can never both be shown.
        assert g.outcome in {"regressed", "non_inferior", "inconclusive"}


def test_report_without_a_policy_calls_an_inconclusive_guardrail_inconclusive() -> None:
    payload = issue_172_payload(test="non_inferiority")
    payload["decision_policy"] = {"enabled": False}
    report = build_markdown_report(run(payload))
    assert "non-inferiority guardrails are inconclusive" in report
    assert "guardrails failed" not in report


def test_report_names_the_real_reason_when_a_held_flag_is_only_informational() -> None:
    """A losing treatment is not shipped because it lost, whatever its guardrail says."""
    payload = issue_172_payload(test="non_inferiority")
    payload["variants"][1]["conversions"] = 400
    result = run(payload)
    rec = result.recommendation
    assert rec is not None and rec.action == "do_not_ship"
    assert "guardrail_inconclusive" in rec.risk_flags
    report = build_markdown_report(result)
    assert "guardrail is inconclusive" not in report
    assert "underperformed" in report


def _exact_ni_rate(
    n_c: int, n_t: int, p_c: float, p_t: float, limit: float, direction: str
) -> float:
    """Exact chance a fixed conversion guardrail shows non-inferiority, over every table."""
    total = 0.0
    for x_c in range(n_c + 1):
        w_c = stats.binom.pmf(x_c, n_c, p_c)
        if w_c < 1e-12:
            continue
        for x_t in range(n_t + 1):
            w = w_c * stats.binom.pmf(x_t, n_t, p_t)
            if w < 1e-12:
                continue
            payload = two_arm_payload(
                "fixed",
                (x_c, n_c),
                (x_t, n_t),
                direction=direction,
                max_relative_change=limit,
                test="non_inferiority",
            )
            for arm in payload["variants"]:
                arm["conversions"] = 1
            (g,) = run(payload).guardrails
            total += w * (g.outcome == "non_inferior")
    return total


@pytest.mark.slow
@pytest.mark.parametrize(
    ("n_c", "n_t", "p_c", "p_t", "limit", "direction"),
    [
        # The re-check's exact cases for the Agresti-Caffo Wald contrast: 0.087, 0.089, 0.086.
        (50, 50, 1 / 1.05, 1.0, 0.05, "decrease"),
        (500, 50, 2 / 3, 1.0, 0.5, "decrease"),
        (100, 500, 1.0, 0.95, 0.05, "increase"),
        # The third review: sparse at the boundary (0.6 expected treatment events) though not
        # at equal rates, 0.101 under the equal-rate sparsity rule.
        (500, 30, 0.2, 0.02, 0.9, "increase"),
    ],
)
def test_sparse_conversion_non_inferiority_keeps_its_level_exactly(
    n_c: int, n_t: int, p_c: float, p_t: float, limit: float, direction: str
) -> None:
    rate = _exact_ni_rate(n_c, n_t, p_c, p_t, limit, direction)
    assert rate <= 0.0525, rate


@pytest.mark.slow
@pytest.mark.parametrize("direction", ["decrease", "increase"])
def test_relative_margin_on_a_control_near_zero_keeps_its_level(direction: str) -> None:
    """With both true means 0, the observed control's sign is a coin flip. Taking it as known
    passed non-inferiority 0.075 of the time with a 100% margin (independent re-check)."""
    rng = np.random.default_rng(13)
    n, reps = 500, 3000
    passes = 0
    for _ in range(reps):
        arms = []
        for name in ("control", "treatment"):
            x = rng.normal(0.0, 1.0, n)
            arms.append(
                {"name": name, "visitors": n, "revenue_sum": x.sum(), "revenue_sum_squares": x @ x}
            )
        payload = issue_172_payload(
            test="non_inferiority", metric="arpu", direction=direction, max_relative_change=0.9
        )
        payload["guardrails"][0]["variants"] = arms
        (g,) = run(payload).guardrails
        passes += g.outcome == "non_inferior"
    assert passes / reps <= 0.05 + 3 * math.sqrt(0.05 * 0.95 / reps), passes / reps


def test_an_uncertain_control_sign_is_decided_under_both_readings() -> None:
    payload = issue_172_payload(test="non_inferiority", metric="arpu", max_relative_change=0.5)
    payload["guardrails"][0]["variants"] = [
        {"name": "control", "visitors": 400, "revenue_sum": 4.0, "revenue_sum_squares": 400.0},
        {"name": "treatment", "visitors": 400, "revenue_sum": -40.0, "revenue_sum_squares": 400.0},
    ]
    (g,) = run(payload).guardrails
    assert "treatment - 1.5 or 0.5 x control" in g.reason, g.reason


def test_increase_non_inferiority_needs_a_margin_below_one() -> None:
    payload = issue_172_payload(test="non_inferiority", direction="increase", max_relative_change=1)
    with pytest.raises(ValueError, match="max_relative_change below 1"):
        run(payload)
    payload["guardrails"][0]["test"] = "harm"
    (g,) = run(payload).guardrails  # a harm guardrail may still allow a fall to 0
    assert g.passed and g.reason.endswith("(no interval)")


def test_arpu_contrast_survives_tiny_units() -> None:
    """Squaring per-arm variances underflowed to a ZeroDivisionError at 1e-90 units."""

    def outcome(scale: float) -> str | None:
        arms = [
            {
                "name": name,
                "visitors": 100,
                "revenue_sum": 100 * 10.0 * scale,
                "revenue_sum_squares": (99 * 4.0 + 100 * 10.0**2) * scale**2,
            }
            for name in ("control", "treatment")
        ]
        payload = issue_172_payload(test="non_inferiority", metric="arpu")
        payload["guardrails"][0]["variants"] = arms
        (g,) = run(payload).guardrails
        return g.outcome

    assert outcome(1.0) == outcome(1e-90) == "non_inferior"


@pytest.mark.parametrize("limit", [1e-12, 0.01, 0.05])
def test_sparse_harm_verdict_does_not_appear_as_the_margin_grows(limit: float) -> None:
    """50/50 -> 46/50: Fisher at a margin of 0 does not show a fall, so no larger margin may."""

    def outcome(margin: float) -> str | None:
        payload = two_arm_payload(
            "fixed", (50, 50), (46, 50), direction="increase", max_relative_change=margin
        )
        for arm in payload["variants"]:
            arm["conversions"] = 1
        (g,) = run(payload).guardrails
        return g.outcome

    assert outcome(0.0) == outcome(limit) == "inconclusive"


def test_bayesian_reason_shows_the_probability_non_inferiority_used() -> None:
    zero = {"revenue_sum": 0.0, "revenue_sum_squares": 0.0}
    payload = issue_172_payload("bayesian", test="non_inferiority", metric="arpu")
    payload["guardrails"][0]["variants"] = [
        {"name": "control", **zero},
        {"name": "treatment", **zero},
    ]
    (g,) = run(payload).guardrails
    assert "P(regressed >= 5.00%)=1.000 > 0.050" in g.reason, g.reason


@pytest.mark.parametrize(("control", "treatment"), [((27, 30), (76, 100)), ((12, 20), (40, 100))])
def test_fixed_non_inferiority_does_not_jump_as_the_margin_leaves_zero(
    control: tuple[int, int], treatment: tuple[int, int]
) -> None:
    """Newcombe at a margin of 0 and the score test above it disagreed on these tables."""

    def outcome(margin: float) -> str | None:
        payload = two_arm_payload(
            "fixed", control, treatment, max_relative_change=margin, test="non_inferiority"
        )
        for arm in payload["variants"]:
            arm["conversions"] = 1
        (g,) = run(payload).guardrails
        return g.outcome

    assert outcome(0.0) == outcome(1e-12)


@pytest.mark.parametrize(
    ("control", "treatment", "limit"), [((25, 50), (0, 50), 0.999), ((0, 500), (0, 5), 0.0)]
)
def test_bayesian_non_inferiority_needs_a_success_in_the_treatment(
    control: tuple[int, int], treatment: tuple[int, int], limit: float
) -> None:
    """A Beta posterior rules out a fall to 0 by its prior alone (P(unsafe) 0.025 and 0.012)."""
    payload = two_arm_payload(
        "bayesian",
        control,
        treatment,
        direction="increase",
        max_relative_change=limit,
        test="non_inferiority",
    )
    for arm in payload["variants"]:
        arm["conversions"] = 0
    (g,) = run(payload).guardrails
    assert g.outcome == "inconclusive", g.reason
    assert "the treatment has no successes" in g.reason


def test_signed_metrics_may_allow_a_fall_of_100_percent() -> None:
    """Control -10, margin 100%: -20 is the boundary, so -2 is non-inferior."""
    payload = issue_172_payload(
        test="non_inferiority", metric="arpu", direction="increase", max_relative_change=1.0
    )
    payload["guardrails"][0]["variants"] = [
        {
            "name": "control",
            "visitors": 400,
            "revenue_sum": -4000.0,
            "revenue_sum_squares": 41600.0,
        },
        {
            "name": "treatment",
            "visitors": 400,
            "revenue_sum": -800.0,
            "revenue_sum_squares": 3200.0,
        },
    ]
    (g,) = run(payload).guardrails
    assert g.outcome == "non_inferior", g.reason

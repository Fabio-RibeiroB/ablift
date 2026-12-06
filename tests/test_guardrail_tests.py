"""Statistical guardrail tests: one harm-test level for every method (issue #173), checked
against statsmodels, scipy and closed forms."""

from __future__ import annotations

import math
import re
from typing import Any

import pytest
from scipy import stats

from ablift.decision import guardrail_test_level
from ablift.engine import analyze, parse_payload
from ablift.models import AnalysisResult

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
    assert g.passed, g.reason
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


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.2, 0.5, 0.6, 0.99])
def test_guardrail_level_is_alpha_capped_at_one_half(alpha: float) -> None:
    assert guardrail_test_level(alpha) == min(alpha, 0.5)
    for method in METHODS:
        payload = two_arm_payload(method, (4000, 100_000), (4100, 100_000), alpha=alpha)
        (g,) = run(payload).guardrails
        assert g.comparison is not None

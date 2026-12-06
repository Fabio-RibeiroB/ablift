"""Multiple-comparison corrections: none, bonferroni, holm, bh and ebh (issue #45).

Holm and Benjamini-Hochberg are checked against statsmodels, e-BH against a hand computation
of Wang & Ramdas (2022), and the error-rate guarantees by seeded simulation.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner
from hypothesis import given
from hypothesis import strategies as st
from statsmodels.stats.multitest import multipletests

from ablift.cli import cli
from ablift.engine import _apply_correction, analyze, parse_payload
from ablift.models import AnalysisResult, ComparisonResult
from ablift.stats import adjust_p_values, e_bh_adjusted_p_values, e_value_threshold

ALPHA = 0.05
P_VALUES = st.lists(
    st.one_of(st.floats(0.0, 1.0), st.sampled_from([0.0, 0.01, 0.05, 1.0])),
    min_size=1,
    max_size=12,
)


# --- the adjustments themselves -------------------------------------------------------------


@pytest.mark.parametrize(("ours", "theirs"), [("holm", "holm"), ("bh", "fdr_bh")])
@pytest.mark.slow
def test_matches_statsmodels_on_random_vectors(ours: str, theirs: str) -> None:
    rng = np.random.default_rng(45)
    for _ in range(50):
        m = int(rng.integers(1, 15))
        # Mix uniform p-values with tiny ones and exact ties, where step-down/up order matters.
        p = rng.uniform(size=m) ** rng.choice([1.0, 4.0])
        if m > 2:
            p[1] = p[0]
        expected = multipletests(p, alpha=ALPHA, method=theirs)[1]
        np.testing.assert_allclose(adjust_p_values(list(p), ours), expected, rtol=1e-12)


@given(P_VALUES)
@pytest.mark.slow
def test_matches_statsmodels_property(p: list[float]) -> None:
    for ours, theirs in (("holm", "holm"), ("bh", "fdr_bh"), ("bonferroni", "bonferroni")):
        expected = multipletests(p, method=theirs)[1]
        np.testing.assert_allclose(adjust_p_values(p, ours), expected, rtol=1e-12, atol=1e-300)


@given(P_VALUES)
def test_none_leaves_p_values_alone(p: list[float]) -> None:
    assert adjust_p_values(p, "none") == p


@given(P_VALUES)
def test_holm_is_never_less_powerful_than_bonferroni(p: list[float]) -> None:
    holm = adjust_p_values(p, "holm")
    bonferroni = adjust_p_values(p, "bonferroni")
    assert all(h <= b for h, b in zip(holm, bonferroni, strict=True))
    for alpha in (0.01, 0.05, 0.1):
        assert {i for i, b in enumerate(bonferroni) if b <= alpha} <= {
            i for i, h in enumerate(holm) if h <= alpha
        }


@given(P_VALUES)
def test_bh_is_at_most_holm(p: list[float]) -> None:
    bh = adjust_p_values(p, "bh")
    holm = adjust_p_values(p, "holm")
    assert all(b <= h * (1 + 1e-12) for b, h in zip(bh, holm, strict=True))


@given(P_VALUES)
def test_adjusted_p_values_are_monotone_and_bounded(p: list[float]) -> None:
    for correction in ("bonferroni", "holm", "bh"):
        adjusted = adjust_p_values(p, correction)
        assert all(raw <= adj <= 1.0 for raw, adj in zip(p, adjusted, strict=True))
        # A smaller raw p-value never gets a larger adjusted one.
        order = sorted(range(len(p)), key=lambda i: p[i])
        assert all(adjusted[a] <= adjusted[b] for a, b in itertools.pairwise(order))


def test_unknown_correction_is_rejected() -> None:
    with pytest.raises(ValueError, match="correction"):
        adjust_p_values([0.01], "hommel")
    with pytest.raises(ValueError, match="correction"):
        e_value_threshold([20.0], ALPHA, "hommel")


@pytest.mark.parametrize(("ours", "theirs"), [("bonferroni", "bonferroni"), ("holm", "holm")])
def test_nan_matches_statsmodels(ours: str, theirs: str) -> None:
    p = [0.01, math.nan, 0.03, 0.04]
    expected = multipletests(p, method=theirs)[1]
    np.testing.assert_allclose(adjust_p_values(p, ours), expected, rtol=1e-12)


@pytest.mark.parametrize("correction", ["none", "bonferroni", "holm", "bh"])
def test_nan_stays_nan_and_leaves_the_others_alone(correction: str) -> None:
    # A NaN still counts towards m and ranks last, so the others come out as if it were 1.
    # (statsmodels' fdr_bh would make every entry NaN.)
    adjusted = adjust_p_values([0.01, math.nan, 0.03, 0.04], correction)
    as_one = adjust_p_values([0.01, 1.0, 0.03, 0.04], correction)
    assert math.isnan(adjusted[1])
    assert [adjusted[i] for i in (0, 2, 3)] == [as_one[i] for i in (0, 2, 3)]
    if correction == "bh":
        assert adjusted[0] == pytest.approx(0.04)
        assert adjusted[2] == adjusted[3] == pytest.approx(0.04 * 4 / 3)


def test_e_value_threshold_rejects_a_nan_e_value_never() -> None:
    for correction in ("none", "bonferroni", "holm", "bh", "ebh"):
        threshold = e_value_threshold([math.nan, 1e6], ALPHA, correction)
        assert not math.nan >= threshold
        assert threshold <= 1e6


def test_e_bh_matches_hand_computation() -> None:
    # Wang & Ramdas (2022): with e-values sorted e_(1) >= ... >= e_(m), reject the k* largest,
    # k* = max{k : e_(k) >= m / (alpha k)}. Here m = 5, so the cut-offs are 100/k:
    # k=1: 90 < 100, k=2: 60 >= 50, k=3: 40 >= 33.3, k=4: 3 < 25, k=5: 0.5 < 20 -> k* = 3.
    # The step-up rejects the top e-value too, though it alone misses 100.
    e_values = [3.0, 90.0, 0.5, 40.0, 60.0]
    adjusted = e_bh_adjusted_p_values(e_values)
    # Adjusted p for rank k is min over j >= k of m / (j e_(j)), capped at 1:
    # ranks 1-3: min(5/90, 5/120, 5/120, ...) = 1/24; rank 4: 5/12; rank 5: 1.
    expected = [5 / 12, 1 / 24, 1.0, 1 / 24, 1 / 24]
    assert adjusted == pytest.approx(expected, rel=1e-12)
    assert [a <= ALPHA for a in adjusted] == [False, True, False, True, True]


@given(st.lists(st.floats(0.0, 1e6), min_size=1, max_size=12))
def test_e_bh_rejects_exactly_the_paper_set(e_values: list[float]) -> None:
    m = len(e_values)
    ranked = sorted(e_values, reverse=True)
    k_star = max((k for k in range(1, m + 1) if ranked[k - 1] * ALPHA * k >= m), default=0)
    expected = {i for i, e in enumerate(e_values) if k_star and e >= ranked[k_star - 1]}
    adjusted = e_bh_adjusted_p_values(e_values)
    rejected = {i for i, a in enumerate(adjusted) if a <= ALPHA}
    # Ties straddling the boundary aside (excluded by the tolerance), the sets agree.
    boundary = [e for e in e_values if math.isclose(e * ALPHA * (k_star or 1), m, rel_tol=1e-9)]
    if not boundary:
        assert rejected == expected


@given(st.lists(st.floats(0.0, 1e6), min_size=1, max_size=12), st.sampled_from([0.01, 0.05, 0.1]))
def test_e_value_threshold_rejects_exactly_the_paper_sets(
    e_values: list[float], alpha: float
) -> None:
    """Each procedure's rejections, computed straight from the e-values, with no rounding slack."""
    m = len(e_values)
    ranked = sorted(e_values, reverse=True)

    def top(r: int) -> set[int]:
        return {i for i, e in enumerate(e_values) if r and e >= ranked[r - 1]}

    holm = 0
    while holm < m and ranked[holm] >= 1.0 / (alpha / (m - holm)):
        holm += 1
    k_star = max((k for k in range(1, m + 1) if ranked[k - 1] >= 1.0 / (alpha * k / m)), default=0)
    expected = {
        "none": {i for i, e in enumerate(e_values) if e >= 1.0 / alpha},
        "bonferroni": {i for i, e in enumerate(e_values) if e >= 1.0 / (alpha / m)},
        "holm": top(holm),
        "bh": top(k_star),
        "ebh": top(k_star),
    }
    for correction, rejected in expected.items():
        threshold = e_value_threshold(e_values, alpha, correction)
        assert {i for i, e in enumerate(e_values) if e >= threshold} == rejected, correction
    assert expected["bonferroni"] <= expected["holm"] <= expected["bh"]


def test_an_exact_e_bh_tie_is_rejected() -> None:
    # e-BH rejects at e >= m / (alpha k). With m = 3 and alpha = 0.01, e = 300 sits exactly on
    # the k = 1 cut-off, but BH on the rounded 1/e gives an adjusted p of 0.010000000000000002.
    e_values = [300.0, 1.0, 1.0]
    assert e_bh_adjusted_p_values(e_values)[0] > 0.01
    assert e_value_threshold(e_values, 0.01, "ebh") == 300.0
    for correction in ("bh", "ebh", "bonferroni", "holm"):
        comparisons = [
            ComparisonResult(
                treatment=f"arm{i}",
                control="arm0",
                metric="conversion_rate",
                control_rate=0.1,
                treatment_rate=0.1,
                absolute_lift=0.0,
                relative_lift=0.0,
                raw_p_value=min(1.0, 1.0 / e),
                e_value=e,
            )
            for i, e in enumerate(e_values, start=1)
        ]
        _apply_correction(comparisons, correction, 0.01, sequential=True)
        assert [c.significant for c in comparisons] == [True, False, False], correction
        for comp in comparisons:
            assert comp.e_value is not None and comp.e_threshold is not None
            assert comp.significant == (comp.e_value >= comp.e_threshold)


# --- the engine -----------------------------------------------------------------------------


def run(payload: dict[str, Any]) -> AnalysisResult:
    return analyze(parse_payload(payload))


def conversion_payload(
    method: str, conversions: list[int], correction: str | None = None, visitors: int = 100_000
) -> dict[str, Any]:
    """Control first; every arm has ``visitors`` users."""
    payload: dict[str, Any] = {
        "method": method,
        "alpha": ALPHA,
        "variants": [
            {"name": f"arm{i}", "visitors": visitors, "conversions": x, "is_control": i == 0}
            for i, x in enumerate(conversions)
        ],
    }
    if correction is not None:
        payload["correction"] = correction
    return payload


def raw_p_values(
    comparisons: list[ComparisonResult] | list[ComparisonResult | None],
) -> list[float]:
    raw = []
    for comp in comparisons:
        assert comp is not None and comp.raw_p_value is not None
        raw.append(comp.raw_p_value)
    return raw


def e_values_of(comparisons: list[ComparisonResult]) -> list[float]:
    values = []
    for comp in comparisons:
        assert comp.e_value is not None
        values.append(comp.e_value)
    return values


FIVE_ARMS = [5_000, 5_210, 4_750, 5_260, 5_020]


@pytest.mark.parametrize("correction", ["none", "bonferroni", "holm", "bh"])
def test_fixed_p_value_is_the_adjusted_raw_p_value(correction: str) -> None:
    result = run(conversion_payload("fixed", FIVE_ARMS, correction))
    expected = adjust_p_values(raw_p_values(result.comparisons), correction)
    for comp, adj in zip(result.comparisons, expected, strict=True):
        assert comp.p_value == pytest.approx(adj, rel=1e-12)
        assert comp.significant == (comp.p_value <= ALPHA)
    mc = result.analysis_settings.multiple_comparisons
    assert mc["correction"] == correction
    assert mc["n_comparisons"] == 4
    assert (
        mc["error_rate"]
        == {"none": "none", "bonferroni": "fwer", "holm": "fwer", "bh": "fdr"}[correction]
    )
    assert mc["alpha_per_comparison"] == (ALPHA if correction == "none" else ALPHA / 4)


def test_fixed_default_is_still_bonferroni() -> None:
    result = run(conversion_payload("fixed", FIVE_ARMS))
    assert result.analysis_settings.multiple_comparisons["correction"] == "bonferroni"
    explicit = run(conversion_payload("fixed", FIVE_ARMS, "bonferroni"))
    assert result.comparisons == explicit.comparisons


def test_none_uses_unadjusted_intervals() -> None:
    none = run(conversion_payload("fixed", FIVE_ARMS, "none")).comparisons[0]
    bonferroni = run(conversion_payload("fixed", FIVE_ARMS, "bonferroni")).comparisons[0]
    assert none.p_value == none.raw_p_value
    assert none.ci_low is not None and bonferroni.ci_low is not None
    assert none.ci_high is not None and bonferroni.ci_high is not None
    assert bonferroni.ci_low < none.ci_low < none.ci_high < bonferroni.ci_high


@pytest.mark.parametrize("correction", ["none", "bonferroni", "holm", "bh", "ebh"])
def test_sequential_significance_follows_adjusted_p_and_e_threshold(correction: str) -> None:
    result = run(conversion_payload("sequential", [5_000, 5_400, 4_700, 5_330, 5_020], correction))
    raw = []
    for comp in result.comparisons:
        assert comp.e_value is not None and comp.e_threshold is not None
        assert comp.p_value is not None and comp.raw_p_value is not None
        assert comp.raw_p_value == pytest.approx(min(1.0, 1.0 / comp.e_value), rel=1e-12)
        assert comp.significant == (comp.e_value >= comp.e_threshold)
        assert comp.significant == (comp.p_value <= ALPHA)  # no exact tie here
        raw.append(comp.raw_p_value)
    expected = adjust_p_values(raw, "bh" if correction == "ebh" else correction)
    assert [c.p_value for c in result.comparisons] == pytest.approx(expected, rel=1e-12)
    assert result.analysis_settings.multiple_comparisons["correction"] == correction


@pytest.mark.parametrize(("correction", "m"), [(None, 4), ("bonferroni", 4), ("none", 1)])
def test_sequential_bonferroni_and_none_keep_the_previous_arithmetic(
    correction: str | None, m: int
) -> None:
    """Bit for bit what the Bonferroni-only release computed, so default output is unchanged."""
    result = run(conversion_payload("sequential", [5_000, 5_400, 4_700, 5_330, 5_020], correction))
    alpha_adj = ALPHA / m
    for comp in result.comparisons:
        assert comp.e_value is not None
        assert comp.e_threshold == 1.0 / alpha_adj
        assert comp.p_value == min(1.0, (ALPHA / alpha_adj) / comp.e_value)
        assert comp.significant == (comp.e_value >= 1.0 / alpha_adj)


def test_sequential_ebh_equals_bh_on_always_valid_p_values() -> None:
    arms = [5_000, 5_400, 4_700, 5_330, 5_020]
    ebh = run(conversion_payload("sequential", arms, "ebh"))
    bh = run(conversion_payload("sequential", arms, "bh"))
    assert ebh.comparisons == bh.comparisons
    assert ebh.analysis_settings.multiple_comparisons["error_rate"] == "fdr"


def test_sequential_ebh_rejects_the_hand_computed_set() -> None:
    result = run(conversion_payload("sequential", [5_000, 5_400, 4_700, 5_330, 5_020], "ebh"))
    e_values = e_values_of(result.comparisons)
    m = len(e_values)
    ranked = sorted(e_values, reverse=True)
    k_star = max((k for k in range(1, m + 1) if ranked[k - 1] * ALPHA * k >= m), default=0)
    assert [c.significant for c in result.comparisons] == [
        bool(k_star) and e >= ranked[k_star - 1] for e in e_values
    ]
    assert 0 < k_star < m  # the example exercises a partial rejection


def test_holm_ships_where_bonferroni_cannot() -> None:
    # Raw p: arm1 (worse) ~0.0094, arm2 (better) ~0.042. Bonferroni: 0.019 and 0.084; Holm
    # lets arm2 through at 0.042 once arm1 is rejected.
    arms = [5_000, 4_750, 5_200]
    bonferroni = run(conversion_payload("fixed", arms, "bonferroni") | {"decision_policy": {}})
    holm = run(conversion_payload("fixed", arms, "holm") | {"decision_policy": {}})
    assert [c.significant for c in bonferroni.comparisons] == [True, False]
    assert [c.significant for c in holm.comparisons] == [True, True]
    assert bonferroni.recommendation is not None and holm.recommendation is not None
    assert bonferroni.recommendation.action == "do_not_ship"
    assert holm.recommendation.action == "ship_arm2"
    assert "other_variant_significantly_worse" in holm.recommendation.risk_flags
    p = holm.comparisons[1].p_value
    assert p is not None
    assert holm.recommendation.evidence.kind == "p_value"
    assert holm.recommendation.evidence.value == pytest.approx(p)


def test_bh_ships_where_holm_cannot() -> None:
    arms = [5_000, 5_200, 5_200]  # both raw p ~0.042
    holm = run(conversion_payload("fixed", arms, "holm") | {"decision_policy": {}})
    bh = run(conversion_payload("fixed", arms, "bh") | {"decision_policy": {}})
    assert not any(c.significant for c in holm.comparisons)
    assert all(c.significant for c in bh.comparisons)
    assert holm.recommendation is not None and bh.recommendation is not None
    assert holm.recommendation.action == "do_not_ship"
    assert bh.recommendation.action.startswith("ship_")


def test_secondary_metrics_use_the_correction_and_guardrails_none() -> None:
    sub_variants = [
        {"name": f"arm{i}", "conversions": x} for i, x in enumerate([5_000, 4_750, 5_200])
    ]
    payload = conversion_payload("fixed", [5_000, 5_010, 4_990], "holm")
    payload["secondary_metrics"] = [
        {"name": "clicks", "metric": "conversion_rate", "variants": sub_variants}
    ]
    payload["guardrails"] = [
        {
            "name": "errors",
            "metric": "conversion_rate",
            "direction": "decrease",
            "max_relative_change": 0.0,
            "variants": sub_variants,
        }
    ]
    result = run(payload)
    secondary = result.secondary_metrics[0].comparisons
    expected = adjust_p_values(raw_p_values(secondary), "holm")
    assert [c.p_value for c in secondary] == pytest.approx(expected, rel=1e-12)
    guardrail = [g.comparison for g in result.guardrails]
    raw = raw_p_values(guardrail)
    assert [c.p_value for c in guardrail if c is not None] == pytest.approx(raw, rel=1e-12)
    # Issue #173: each arm's guardrail is tested one-sided at alpha, uncorrected across arms.
    # arm2's 4% rise (raw two-sided p ~0.042, one-sided ~0.021) fails it; under the old
    # Bonferroni rule (0.084 against 0.05) it passed.
    assert [c.significant for c in secondary] == [True, True]
    assert [g.passed for g in result.guardrails] == [True, False]


GUARDRAIL_CORRECTIONS = [("fixed", c) for c in ("none", "bonferroni", "holm", "bh")] + [
    ("sequential", c) for c in ("none", "bonferroni", "holm", "bh", "ebh")
]


@pytest.mark.parametrize(("method", "correction"), GUARDRAIL_CORRECTIONS)
def test_guardrail_verdict_does_not_jump_as_the_margin_leaves_zero(
    method: str, correction: str
) -> None:
    """Regression: a 1-basis-point margin used to flip the verdict under holm and bh.

    A margin-0 guardrail followed the correction's ``significant`` while a positive margin
    used the Bonferroni interval. arm2's 4% rise (fixed raw p ~0.042) failed the margin-0
    guardrail under Holm and BH yet passed at margin 0.0001.
    """

    def guardrails(margin: float) -> list[tuple[bool, str]]:
        payload = conversion_payload(method, [5_000, 5_010, 4_990], correction)
        payload["guardrails"] = [
            {
                "name": "errors",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": margin,
                "variants": [
                    {"name": f"arm{i}", "conversions": x}
                    for i, x in enumerate([5_000, 5_600, 5_200])
                ],
            }
        ]
        return [(g.passed, g.reason) for g in run(payload).guardrails]

    at_zero, just_above = guardrails(0.0), guardrails(0.0001)
    assert [passed for passed, _ in at_zero] == [passed for passed, _ in just_above]
    # Issue #173: the guardrail ignores the correction, so only the method matters.
    arm2_fails = method == "fixed"
    assert [passed for passed, _ in at_zero] == [False, not arm2_fails]
    # The reason quotes what decided: the p-value at margin 0, the interval bound otherwise.
    for passed, reason in at_zero:
        assert "(p=" in reason
        assert reason.startswith("No statistically" if passed else "Statistically")
    for passed, reason in just_above:
        assert "interval lower bound" in reason and "p=" not in reason
        assert ("<=" in reason) == passed


def test_guardrail_reason_never_quotes_a_p_value_against_the_verdict() -> None:
    # The Bonferroni p-value against zero is below alpha, but the rise is inside the 5% margin.
    payload = conversion_payload("fixed", [5_000, 5_010])
    payload["guardrails"] = [
        {
            "name": "errors",
            "metric": "conversion_rate",
            "direction": "increase",
            "max_relative_change": 0.05,
            "variants": [
                {"name": f"arm{i}", "conversions": x} for i, x in enumerate([5_000, 4_800])
            ],
        }
    ]
    (guardrail,) = run(payload).guardrails
    assert guardrail.comparison is not None and guardrail.comparison.significant
    assert guardrail.passed
    assert guardrail.reason.startswith("No statistically significant regression beyond 5.00% (")
    assert "interval upper bound" in guardrail.reason and ">=" in guardrail.reason


def test_bayesian_rejects_a_correction() -> None:
    payload = conversion_payload("bayesian", FIVE_ARMS, "holm") | {"samples": 2_000}
    with pytest.raises(ValueError, match="correction only applies"):
        run(payload)
    explicit_none = run(conversion_payload("bayesian", FIVE_ARMS, "none") | {"samples": 2_000})
    assert explicit_none.analysis_settings.multiple_comparisons == {
        "correction": "none",
        "n_comparisons": 4,
        "credible_level": 0.95,
    }


def test_fixed_rejects_ebh() -> None:
    with pytest.raises(ValueError, match="'ebh' needs e-values"):
        run(conversion_payload("fixed", FIVE_ARMS, "ebh"))


def test_unknown_correction_in_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="correction must be one of"):
        run(conversion_payload("fixed", FIVE_ARMS, "hochberg"))


@st.composite
def corrected_experiment(draw: st.DrawFn) -> dict[str, Any]:
    """A 2-8 arm conversion test with effects near the decision boundaries, and a correction."""
    method = draw(st.sampled_from(["fixed", "sequential"]))
    corrections = ["none", "bonferroni", "holm", "bh"] + (["ebh"] if method == "sequential" else [])
    n = draw(st.integers(min_value=200, max_value=200_000))
    base = draw(st.floats(min_value=0.01, max_value=0.5))
    se = math.sqrt(2 * base * (1 - base) / n)
    rates = [base] + [
        min(max(base + draw(st.floats(-6.0, 6.0)) * se, 0.0), 1.0)
        for _ in range(draw(st.integers(1, 7)))
    ]
    return conversion_payload(
        method, [round(n * r) for r in rates], draw(st.sampled_from(corrections)), visitors=n
    )


@given(corrected_experiment())
def test_significance_follows_the_adjusted_p_value(payload: dict[str, Any]) -> None:
    result = run(payload)
    correction = payload["correction"]
    raw = raw_p_values(result.comparisons)
    expected = adjust_p_values(raw, "bh" if correction == "ebh" else correction)
    sequential = payload["method"] == "sequential"
    threshold = (
        e_value_threshold(e_values_of(result.comparisons), ALPHA, correction)
        if sequential
        else None
    )
    for comp, adj in zip(result.comparisons, expected, strict=True):
        assert comp.p_value == pytest.approx(adj, rel=1e-9, abs=1e-300)
        if sequential:
            # Decided in e-space; the adjusted p-value agrees away from an exact tie.
            assert comp.e_value is not None and comp.e_threshold == threshold
            assert comp.significant == (comp.e_value >= comp.e_threshold)
            if not math.isclose(comp.p_value, ALPHA, rel_tol=1e-12):
                assert comp.significant == (comp.p_value <= ALPHA)
        else:
            assert comp.significant == (comp.p_value <= ALPHA)
    bonferroni = run(payload | {"correction": "bonferroni"})
    holm = run(payload | {"correction": "holm"})
    bh = run(payload | {"correction": "bh"})
    for b, h, f in zip(bonferroni.comparisons, holm.comparisons, bh.comparisons, strict=True):
        assert not b.significant or h.significant  # Holm never loses a Bonferroni rejection
        assert not h.significant or f.significant  # nor BH a Holm one


# --- error-rate guarantees by simulation ----------------------------------------------------
#
# Each guarantee is checked with a negative control: the same seeded design run with
# ``none`` must break the bound, or the test could not tell a correction from no correction.


def _error_rates(rejected: list[bool], null: list[bool]) -> tuple[bool, float]:
    """(any false rejection, false discovery proportion) of one rejection set."""
    false = sum(r and n for r, n in zip(rejected, null, strict=True))
    return false > 0, false / max(sum(rejected), 1)


def _simulate(
    method: str,
    correction: str,
    true_lifts: list[float],
    *,
    reps: int,
    seed: int,
    visitors: int = 20_000,
    base: float = 0.1,
) -> tuple[float, float]:
    """Monte Carlo (FWER, FDR) of ``correction`` over ``reps`` seeded single-look experiments."""
    rng = np.random.default_rng(seed)
    null = [lift == 0.0 for lift in true_lifts]
    any_false, fdp = 0, 0.0
    for _ in range(reps):
        rates = [base, *(base * (1.0 + lift) for lift in true_lifts)]
        conversions = [int(x) for x in rng.binomial(visitors, rates)]
        payload = conversion_payload(method, conversions, correction, visitors=visitors)
        false, proportion = _error_rates(
            [bool(c.significant) for c in run(payload).comparisons], null
        )
        any_false += false
        fdp += proportion
    return any_false / reps, fdp / reps


SEQUENTIAL_CORRECTIONS = ("none", "bonferroni", "holm", "bh", "ebh")


@functools.cache
def _simulate_optional_stopping(
    true_lifts: tuple[float, ...],
    *,
    alpha: float,
    reps: int,
    seed: int,
    looks: int = 20,
    visitors_per_look: int = 2_000,
    base: float = 0.1,
) -> dict[str, tuple[float, float]]:
    """Monte Carlo (FWER, FDR) per correction when peeking and stopping at the first rejection.

    Each replicate adds ``visitors_per_look`` users per arm per look and re-runs the analysis
    on the cumulative counts. Each correction stops at its own first look with a rejection (or
    after ``looks``) and is scored on the rejections at that look. The engine's e-values are
    computed once per look and each correction's verdict is the engine's rule
    ``e_value >= e_value_threshold(...)``, which ``test_significance_follows_the_adjusted_p_value``
    pins to ``analyze``; that keeps one engine run per look rather than one per correction.
    """
    rng = np.random.default_rng(seed)
    null = [lift == 0.0 for lift in true_lifts]
    rates = [base, *(base * (1.0 + lift) for lift in true_lifts)]
    any_false = dict.fromkeys(SEQUENTIAL_CORRECTIONS, 0)
    fdp = dict.fromkeys(SEQUENTIAL_CORRECTIONS, 0.0)
    for _ in range(reps):
        cumulative = np.cumsum(rng.binomial(visitors_per_look, rates, size=(looks, len(rates))), 0)
        final: dict[str, list[bool]] = {}
        for look in range(looks):
            payload = conversion_payload(
                "sequential",
                [int(x) for x in cumulative[look]],
                "none",
                visitors=visitors_per_look * (look + 1),
            )
            e_values = e_values_of(run(payload | {"alpha": alpha}).comparisons)
            for correction in SEQUENTIAL_CORRECTIONS:
                if correction in final:
                    continue
                threshold = e_value_threshold(e_values, alpha, correction)
                rejected = [e >= threshold for e in e_values]
                if any(rejected) or look == looks - 1:
                    final[correction] = rejected
            if len(final) == len(SEQUENTIAL_CORRECTIONS):
                break
        for correction, rejected in final.items():
            false, proportion = _error_rates(rejected, null)
            any_false[correction] += false
            fdp[correction] += proportion
    return {c: (any_false[c] / reps, fdp[c] / reps) for c in SEQUENTIAL_CORRECTIONS}


def _upper(rate: float, reps: int) -> float:
    """Alpha plus three binomial standard errors: the seeded estimate's allowed slack."""
    return rate + 3.0 * math.sqrt(rate * (1.0 - rate) / reps)


GLOBAL_NULL = [0.0] * 9  # 10 arms: a control and nine identical treatments
# 19 arms: fourteen null, four real effects. With fewer nulls, uncorrected tests already keep
# the FDR near alpha, and the FDR checks below could not fail.
MIXED = [0.0] * 14 + [0.08, 0.1, -0.08, 0.12]


@pytest.mark.parametrize("correction", ["bonferroni", "holm", "bh", "none"])
def test_fixed_error_rates_under_the_global_null(correction: str) -> None:
    reps = 800
    fwer, fdr = _simulate("fixed", correction, GLOBAL_NULL, reps=reps, seed=1)
    # Under the global null every rejection is false, so FDR == FWER.
    assert fdr == fwer
    if correction == "none":  # about 1 - 0.95**9 = 0.37 minus the shared-control correlation
        assert fwer > 0.2 > _upper(ALPHA, reps)
    else:
        assert fwer <= _upper(ALPHA, reps)


@pytest.mark.parametrize(
    ("correction", "rate"), [("holm", "fwer"), ("bh", "fdr"), ("none", "fwer"), ("none", "fdr")]
)
def test_fixed_error_rates_with_real_effects(correction: str, rate: str) -> None:
    reps = 600
    fwer, fdr = _simulate("fixed", correction, MIXED, reps=reps, seed=2)
    observed = {"fwer": fwer, "fdr": fdr}[rate]
    if correction == "none":
        assert observed > _upper(ALPHA, reps)  # about 0.34 and 0.13
    else:
        assert observed <= _upper(ALPHA, reps)


def test_bh_finds_more_real_effects_than_holm() -> None:
    def discoveries(correction: str) -> int:
        rng = np.random.default_rng(3)
        total = 0
        for _ in range(200):
            rates = [0.1, *(0.1 * (1.0 + lift) for lift in MIXED)]
            conversions = [int(x) for x in rng.binomial(20_000, rates)]
            result = run(conversion_payload("fixed", conversions, correction, visitors=20_000))
            total += sum(bool(c.significant) for c in result.comparisons)
        return total

    assert discoveries("bonferroni") <= discoveries("holm") < discoveries("bh")


# Peeking at 20 looks and stopping at the first rejection. A single look at the mSPRT is so
# conservative that even uncorrected tests stay under the bound; optional stopping is where the
# corrections earn their keep, and what the sequential guarantee is about.
SEQ_REPS = 400
SEQ_GLOBAL_NULL = (0.0,) * 14
# Small real effects, so the nulls get many looks to cross first. At alpha 0.1, where the
# uncorrected FDR clears the bound by a wide margin in a run this size.
SEQ_MIXED = (0.0,) * 19 + (0.05, -0.05, 0.06)
SEQ_MIXED_ALPHA = 0.1


@pytest.mark.parametrize("correction", SEQUENTIAL_CORRECTIONS)
@pytest.mark.slow
def test_sequential_optional_stopping_under_the_global_null(correction: str) -> None:
    rates = _simulate_optional_stopping(SEQ_GLOBAL_NULL, alpha=ALPHA, reps=SEQ_REPS, seed=5)
    fwer, fdr = rates[correction]
    assert fdr == fwer
    if correction == "none":
        assert fwer > _upper(ALPHA, SEQ_REPS)  # about 0.14
    else:
        assert fwer <= _upper(ALPHA, SEQ_REPS)


@pytest.mark.parametrize(
    ("correction", "rate"),
    [
        ("bonferroni", "fwer"),
        ("holm", "fwer"),
        ("bh", "fdr"),
        ("ebh", "fdr"),
        ("none", "fwer"),
        ("none", "fdr"),
    ],
)
@pytest.mark.slow
def test_sequential_optional_stopping_with_real_effects(correction: str, rate: str) -> None:
    rates = _simulate_optional_stopping(SEQ_MIXED, alpha=SEQ_MIXED_ALPHA, reps=SEQ_REPS, seed=6)
    fwer, fdr = rates[correction]
    observed = {"fwer": fwer, "fdr": fdr}[rate]
    if correction == "none":
        assert observed > _upper(SEQ_MIXED_ALPHA, SEQ_REPS)  # about 0.2 and 0.18
    else:
        assert observed <= _upper(SEQ_MIXED_ALPHA, SEQ_REPS)


# --- CLI ------------------------------------------------------------------------------------


@pytest.fixture
def five_arm_json(tmp_path: Path) -> Path:
    path = tmp_path / "five_arms.json"
    path.write_text(json.dumps(conversion_payload("fixed", FIVE_ARMS)), encoding="utf-8")
    return path


def invoke(*args: str) -> Any:
    return CliRunner().invoke(cli, ["analyze", "--no-config", *args])


@pytest.mark.parametrize("correction", ["none", "bonferroni", "holm", "bh"])
def test_cli_fixed_correction(five_arm_json: Path, correction: str) -> None:
    result = invoke(str(five_arm_json), "--correction", correction)
    assert result.exit_code == 0, result.output
    out = json.loads(result.stdout)
    mc = out["analysis_settings"]["multiple_comparisons"]
    assert mc["correction"] == correction and mc["n_comparisons"] == 4
    raw = [c["raw_p_value"] for c in out["comparisons"]]
    assert [c["p_value"] for c in out["comparisons"]] == pytest.approx(
        adjust_p_values(raw, correction), rel=1e-12
    )


@pytest.mark.parametrize("correction", ["none", "bonferroni", "holm", "bh", "ebh"])
def test_cli_sequential_correction(five_arm_json: Path, correction: str) -> None:
    result = invoke(str(five_arm_json), "--method", "sequential", "--correction", correction)
    assert result.exit_code == 0, result.output
    out = json.loads(result.stdout)
    assert out["analysis_settings"]["multiple_comparisons"]["correction"] == correction
    for comp in out["comparisons"]:
        assert comp["significant"] == (comp["p_value"] <= ALPHA)


def test_cli_flag_overrides_the_input_field(tmp_path: Path) -> None:
    path = tmp_path / "in.json"
    path.write_text(json.dumps(conversion_payload("fixed", FIVE_ARMS, "bh")), encoding="utf-8")
    result = invoke(str(path), "--correction", "holm")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["analysis_settings"]["multiple_comparisons"]["correction"] == (
        "holm"
    )


def test_cli_correction_on_csv_input() -> None:
    csv = Path(__file__).resolve().parents[1] / "examples" / "conversion_multivariant.csv"
    result = invoke(str(csv), "--method", "fixed", "--correction", "bh")
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["analysis_settings"]["multiple_comparisons"]["correction"] == (
        "bh"
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--correction", "holm"], "--correction holm only applies to --method sequential"),
        (["--method", "fixed", "--correction", "ebh"], "--correction ebh needs mSPRT e-values"),
        (["--method", "fixed", "--correction", "hommel"], "Invalid value for '--correction'"),
    ],
)
def test_cli_usage_errors_exit_two(five_arm_json: Path, args: list[str], message: str) -> None:
    path = five_arm_json
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["method"] = "bayesian"
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = invoke(str(path), *args)
    assert result.exit_code == 2, result.output
    assert message in result.output
    assert "Traceback" not in result.output


def test_cli_bayesian_accepts_an_explicit_none(five_arm_json: Path) -> None:
    # Consistent with a Bayesian input file, which already accepts correction "none".
    result = invoke(
        str(five_arm_json), "--method", "bayesian", "--samples", "2000", "--correction", "none"
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["analysis_settings"]["multiple_comparisons"] == {
        "correction": "none",
        "n_comparisons": 4,
        "credible_level": 0.95,
    }


def test_cli_ebh_in_a_fixed_input_file_exits_one(tmp_path: Path) -> None:
    path = tmp_path / "in.json"
    path.write_text(json.dumps(conversion_payload("fixed", FIVE_ARMS, "ebh")), encoding="utf-8")
    result = invoke(str(path))
    assert result.exit_code == 1, result.output
    assert "'ebh' needs e-values" in result.output


def test_cli_method_override_drops_the_files_ebh(tmp_path: Path) -> None:
    path = tmp_path / "in.json"
    payload = conversion_payload("sequential", FIVE_ARMS, "ebh")
    path.write_text(json.dumps(payload), encoding="utf-8")
    fixed = invoke(str(path), "--method", "fixed")
    assert fixed.exit_code == 0, fixed.output
    mc = json.loads(fixed.stdout)["analysis_settings"]["multiple_comparisons"]
    assert mc["correction"] == "bonferroni"
    bayesian = invoke(str(path), "--method", "bayesian", "--samples", "2000")
    assert bayesian.exit_code == 0, bayesian.output


def test_project_config_correction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[tool.ablift]\ncorrection = "holm"\n')
    (tmp_path / "in.json").write_text(json.dumps(conversion_payload("fixed", FIVE_ARMS)))
    runner = CliRunner()
    fixed = runner.invoke(cli, ["analyze", "in.json"])
    assert fixed.exit_code == 0, fixed.output
    mc = json.loads(fixed.stdout)["analysis_settings"]["multiple_comparisons"]
    assert mc["correction"] == "holm"
    # A project default is not an explicit request, so a Bayesian run ignores it.
    bayesian = runner.invoke(
        cli, ["analyze", "in.json", "--method", "bayesian", "--samples", "2000"]
    )
    assert bayesian.exit_code == 0, bayesian.output

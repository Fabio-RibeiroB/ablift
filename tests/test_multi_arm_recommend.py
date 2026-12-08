"""Tests for issue #305: multi-arm Bayesian gate, default expected-loss scale,
and inconclusive non-inferiority guardrails with a clean runner-up.
"""

from __future__ import annotations

from typing import Any

import pytest

from ablift.engine import analyze, parse_payload
from ablift.reporting import build_markdown_report


def _conv_variants(n: int, counts: dict[str, int]) -> list[dict[str, Any]]:
    return [
        {"name": name, "visitors": n, "conversions": conv, "is_control": idx == 0}
        for idx, (name, conv) in enumerate(counts.items())
    ]


def _arpu_variants(
    n: int, means: dict[str, float], sd: float, scale: float = 1.0
) -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "is_control": idx == 0,
            "visitors": n,
            "revenue_sum": n * mean * scale,
            "revenue_sum_squares": ((n - 1) * sd**2 + n * mean**2) * scale**2,
        }
        for idx, (name, mean) in enumerate(means.items())
    ]


def _ratio_variants(control_num: float, treat_num: float) -> list[dict[str, Any]]:
    return [
        {
            "name": "control",
            "is_control": True,
            "visitors": 5000,
            "numerator_sum": control_num,
            "numerator_sum_squares": max(control_num * 1.2, 1000.0),
            "denominator_sum": 10000.0,
            "denominator_sum_squares": 25000.0,
            "numerator_denominator_sum": control_num * 2.4,
        },
        {
            "name": "v1",
            "is_control": False,
            "visitors": 5000,
            "numerator_sum": treat_num,
            "numerator_sum_squares": max(treat_num * 1.2, 1000.0),
            "denominator_sum": 10000.0,
            "denominator_sum_squares": 25000.0,
            "numerator_denominator_sum": treat_num * 2.4,
        },
    ]


def _run_bayes(variants: list[dict[str, Any]], metric: str = "conversion_rate", **policy: Any):
    payload: dict[str, Any] = {
        "experiment_name": "multi_arm_recommend",
        "method": "bayesian",
        "primary_metric": metric,
        "samples": 20_000,
        "random_seed": 42,
        "variants": variants,
        "decision_policy": {"enabled": True, **policy},
    }
    return analyze(parse_payload(payload))


# --- Point 1: Multi-arm Bayesian ship gate ---------------------------------------------------


def test_four_arm_bayesian_holds_when_pairwise_passes_but_multi_arm_loss_exceeds_threshold():
    # Three strong variants all beat control (~5% vs ~6%), passing pairwise P(win) >= 0.95
    # and pairwise expected_loss <= 0.001, yet their multi-arm expected loss against each
    # other stays above 0.001.
    variants = _conv_variants(
        10_000,
        {"control": 500, "v1": 605, "v2": 602, "v3": 598},
    )
    res = _run_bayes(variants, max_expected_loss=0.001)

    for comp in res.comparisons:
        assert comp.probability_beats_control is not None
        assert comp.expected_loss is not None
        assert comp.multi_arm_expected_loss is not None
        assert comp.probability_beats_control >= 0.95
        assert comp.expected_loss <= 0.001
        assert comp.multi_arm_expected_loss > 0.001

    assert res.recommendation is not None
    assert res.recommendation.action == "continue_collecting_data"
    assert "multi-arm expected" in res.recommendation.rationale.lower()


def test_four_arm_bayesian_ships_clear_standout_when_multi_arm_loss_clears_threshold():
    variants = _conv_variants(
        10_000,
        {"control": 500, "v1": 750, "v2": 550, "v3": 520},
    )
    res = _run_bayes(variants, max_expected_loss=0.001)
    v1 = next(c for c in res.comparisons if c.treatment == "v1")
    assert v1.multi_arm_expected_loss is not None
    assert v1.multi_arm_expected_loss <= 0.001

    assert res.recommendation is not None
    assert res.recommendation.action == "ship_v1"


def test_two_arm_bayesian_outcome_unchanged_and_multi_arm_loss_equals_pairwise():
    ship_res = _run_bayes(_conv_variants(10_000, {"control": 500, "v1": 605}))
    (ship_comp,) = ship_res.comparisons
    assert ship_comp.multi_arm_expected_loss == pytest.approx(ship_comp.expected_loss, abs=0.0)
    assert ship_res.recommendation is not None
    assert ship_res.recommendation.action == "ship_v1"

    hold_res = _run_bayes(_conv_variants(10_000, {"control": 500, "v1": 530}))
    (hold_comp,) = hold_res.comparisons
    assert hold_comp.multi_arm_expected_loss == pytest.approx(hold_comp.expected_loss, abs=0.0)
    assert hold_res.recommendation is not None
    assert hold_res.recommendation.action == "continue_collecting_data"


# --- Point 2: Expected-loss default scale & scale-mismatch diagnostic -----------------------


def test_arpu_bayesian_default_uses_one_percent_relative_expected_loss():
    variants = _arpu_variants(20_000, {"control": 120.0, "v1": 122.7}, sd=150.0)
    res = _run_bayes(variants, metric="arpu")

    thresholds = res.analysis_settings.decision_policy["thresholds"]
    assert thresholds["expected_loss_threshold"] == "relative"
    assert thresholds["max_relative_expected_loss"] == pytest.approx(0.01)
    assert thresholds["max_expected_loss"] == pytest.approx(1.2)
    assert res.recommendation is not None
    assert res.recommendation.action == "ship_v1"
    assert "expected_loss_scale_mismatch" not in res.risk_flags

    # Unit invariance out of the box when rescaled (e.g. dollars -> cents).
    scaled = _run_bayes(
        _arpu_variants(20_000, {"control": 120.0, "v1": 122.7}, sd=150.0, scale=100.0),
        metric="arpu",
    )
    assert scaled.recommendation is not None
    assert scaled.recommendation.action == "ship_v1"
    assert scaled.analysis_settings.decision_policy["thresholds"][
        "max_expected_loss"
    ] == pytest.approx(120.0)


def test_arpu_explicit_absolute_threshold_overrides_relative_default():
    variants = _arpu_variants(20_000, {"control": 120.0, "v1": 122.7}, sd=150.0)
    res = _run_bayes(variants, metric="arpu", max_expected_loss=0.001)

    thresholds = res.analysis_settings.decision_policy["thresholds"]
    assert thresholds == {
        "bayes_prob_beats_control": 0.95,
        "expected_loss_threshold": "absolute",
        "max_expected_loss": 0.001,
        "max_relative_expected_loss": None,
    }
    assert res.recommendation is not None
    assert res.recommendation.action == "continue_collecting_data"


def test_ratio_bayesian_default_uses_one_percent_relative_expected_loss():
    res = _run_bayes(_ratio_variants(2500.0, 2600.0), metric="ratio")
    thresholds = res.analysis_settings.decision_policy["thresholds"]
    assert thresholds["expected_loss_threshold"] == "relative"
    assert thresholds["max_relative_expected_loss"] == pytest.approx(0.01)
    assert thresholds["max_expected_loss"] == pytest.approx(0.01 * 0.25)
    assert "expected_loss_scale_mismatch" not in res.risk_flags


def test_arpu_and_ratio_zero_control_degrade_to_relative_expected_loss_undefined():
    zero_arpu = [
        {
            "name": "control",
            "is_control": True,
            "visitors": 5000,
            "revenue_sum": 0.0,
            "revenue_sum_squares": 20_000.0,
        },
        {
            "name": "v1",
            "is_control": False,
            "visitors": 5000,
            "revenue_sum": 2_000.0,
            "revenue_sum_squares": 22_000.0,
        },
    ]
    arpu_res = _run_bayes(zero_arpu, metric="arpu")
    assert arpu_res.recommendation is not None
    assert arpu_res.recommendation.action == "continue_collecting_data"
    assert "relative_expected_loss_undefined" in arpu_res.risk_flags
    assert "relative_expected_loss_undefined" in arpu_res.recommendation.risk_flags
    arpu_t = arpu_res.analysis_settings.decision_policy["thresholds"]
    assert arpu_t["expected_loss_threshold"] == "relative"
    assert arpu_t["max_relative_expected_loss"] == pytest.approx(0.01)
    assert arpu_t["max_expected_loss"] is None

    ratio_res = _run_bayes(_ratio_variants(0.0, 500.0), metric="ratio")
    assert ratio_res.recommendation is not None
    assert ratio_res.recommendation.action == "continue_collecting_data"
    assert "relative_expected_loss_undefined" in ratio_res.risk_flags
    ratio_t = ratio_res.analysis_settings.decision_policy["thresholds"]
    assert ratio_t["expected_loss_threshold"] == "relative"
    assert ratio_t["max_relative_expected_loss"] == pytest.approx(0.01)
    assert ratio_t["max_expected_loss"] is None


def test_rare_conversion_rate_emits_diagnostic_scale_mismatch_flag_and_report_warning():
    # 0.03% funnel: default 0.001 > 0.5 * 0.0003 = 0.00015 -> diagnostic flag + report warning,
    # while keeping the same absolute cutoff and ship decision.
    rare = _conv_variants(50_000, {"control": 15, "v1": 26})
    res = _run_bayes(rare)

    thresholds = res.analysis_settings.decision_policy["thresholds"]
    assert thresholds == {
        "bayes_prob_beats_control": 0.95,
        "expected_loss_threshold": "absolute",
        "max_expected_loss": 0.001,
        "max_relative_expected_loss": None,
    }
    assert res.recommendation is not None
    assert res.recommendation.action == "ship_v1"
    assert "expected_loss_scale_mismatch" in res.risk_flags
    assert "expected_loss_scale_mismatch" in res.recommendation.risk_flags

    report = build_markdown_report(res)
    assert "expected_loss_scale_mismatch" in report
    assert "Expected-loss scale warning" in report


def test_scale_mismatch_not_emitted_when_explicit_or_in_scale_or_recommend_off():
    rare = _conv_variants(50_000, {"control": 15, "v1": 26})

    explicit_abs = _run_bayes(rare, max_expected_loss=0.001)
    assert "expected_loss_scale_mismatch" not in explicit_abs.risk_flags

    explicit_rel = _run_bayes(rare, max_relative_expected_loss=0.01)
    assert "expected_loss_scale_mismatch" not in explicit_rel.risk_flags

    no_rec = analyze(
        parse_payload({"method": "bayesian", "samples": 4000, "random_seed": 42, "variants": rare})
    )
    assert no_rec.recommendation is None
    assert "expected_loss_scale_mismatch" not in no_rec.risk_flags

    # Control rate = 0.002 -> 0.5 * 0.002 == 0.001 (not strictly exceeded).
    boundary = _run_bayes(_conv_variants(50_000, {"control": 100, "v1": 150}))
    assert "expected_loss_scale_mismatch" not in boundary.risk_flags

    # Normal conversion rate (5%).
    normal = _run_bayes(_conv_variants(10_000, {"control": 500, "v1": 605}))
    assert "expected_loss_scale_mismatch" not in normal.risk_flags


# --- Point 3: Inconclusive non-inferiority guardrail with clean runner-up -------------------


def _three_arm_ni_payload(
    method: str,
    *,
    primary: dict[str, int],
    guardrail: dict[str, int],
    n: int = 100_000,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "experiment_name": f"ni_runner_up_{method}",
        "method": method,
        "primary_metric": "conversion_rate",
        "variants": _conv_variants(n, primary),
        "guardrails": [
            {
                "name": "crash_rate",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.10,
                "test": "non_inferiority",
                "variants": [
                    {"name": name, "visitors": n, "conversions": conv}
                    for name, conv in guardrail.items()
                ],
            }
        ],
        "decision_policy": {"enabled": True},
    }
    if method == "bayesian":
        payload["samples"] = 20_000
        payload["random_seed"] = 42
    return payload


def test_three_arm_fixed_with_inconclusive_guardrail_leader_ships_clean_runner_up():
    from ablift.models import GUARDRAIL_HOLD_NOTE

    payload = _three_arm_ni_payload(
        "fixed",
        primary={"control": 10_000, "leader": 13_100, "runner_up": 13_050},
        guardrail={"control": 2_000, "leader": 2_160, "runner_up": 1_900},
    )
    res = analyze(parse_payload(payload))

    gr = {g.variant: g for g in res.guardrails}
    assert gr["leader"].outcome == "inconclusive" and not gr["leader"].passed
    assert gr["runner_up"].outcome == "non_inferior" and gr["runner_up"].passed

    rec = res.recommendation
    assert rec is not None
    assert rec.action == "ship_runner_up"
    assert GUARDRAIL_HOLD_NOTE not in rec.rationale
    assert "leader" in rec.rationale
    assert "crash_rate" in rec.rationale
    assert "guardrail_inconclusive" in res.risk_flags
    assert "guardrail_inconclusive" in rec.risk_flags


@pytest.mark.parametrize("method", ["sequential", "bayesian"])
def test_three_arm_sequential_and_bayesian_hold_inconclusive_leader_and_name_clean_runner_up(
    method: str,
):
    from ablift.models import GUARDRAIL_HOLD_NOTE

    payload = _three_arm_ni_payload(
        method,
        primary={"control": 10_000, "leader": 13_100, "runner_up": 13_050},
        guardrail={"control": 2_000, "leader": 2_160, "runner_up": 1_900},
    )
    res = analyze(parse_payload(payload))

    gr = {g.variant: g for g in res.guardrails}
    assert gr["leader"].outcome == "inconclusive" and not gr["leader"].passed
    assert gr["runner_up"].outcome == "non_inferior" and gr["runner_up"].passed

    rec = res.recommendation
    assert rec is not None
    assert rec.action == "continue_collecting_data"
    assert GUARDRAIL_HOLD_NOTE in rec.rationale
    assert "leader" in rec.rationale
    assert "crash_rate" in rec.rationale
    assert "runner_up" in rec.rationale
    assert "guardrail_inconclusive" in res.risk_flags
    assert "guardrail_inconclusive" in rec.risk_flags


def test_three_arm_fixed_holds_when_no_clean_qualifying_runner_up_exists():
    from ablift.models import GUARDRAIL_HOLD_NOTE

    payload = _three_arm_ni_payload(
        "fixed",
        primary={"control": 10_000, "leader": 13_100, "flat": 10_020},
        guardrail={"control": 2_000, "leader": 2_160, "flat": 1_900},
    )
    res = analyze(parse_payload(payload))
    rec = res.recommendation
    assert rec is not None
    assert rec.action == "do_not_ship"
    assert GUARDRAIL_HOLD_NOTE in rec.rationale
    assert "leader" in rec.rationale
    assert "guardrail_inconclusive" in rec.risk_flags


def test_three_arm_fixed_ships_clean_leader_without_claiming_runner_up_was_held_leader():
    payload = _three_arm_ni_payload(
        "fixed",
        primary={"control": 10_000, "leader": 13_100, "runner_up": 13_050},
        guardrail={"control": 2_000, "leader": 1_900, "runner_up": 2_160},
    )
    res = analyze(parse_payload(payload))
    rec = res.recommendation
    assert rec is not None
    assert rec.action == "ship_leader"
    assert "runner_up" not in rec.rationale


@pytest.mark.parametrize("method", ["sequential", "bayesian"])
def test_three_arm_sequential_and_bayesian_hold_without_naming_non_qualifying_arm(method: str):
    payload = _three_arm_ni_payload(
        method,
        primary={"control": 10_000, "leader": 13_100, "flat": 10_020},
        guardrail={"control": 2_000, "leader": 2_160, "flat": 1_900},
    )
    res = analyze(parse_payload(payload))
    rec = res.recommendation
    assert rec is not None
    assert rec.action == "continue_collecting_data"
    assert "flat" not in rec.rationale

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


def test_two_strong_qualifying_arms_with_high_mutual_regret_still_hold():
    # Both v1 and v2 strongly beat control (passing pairwise bar), but are nearly tied so
    # their mutual regret exceeds 0.001, so neither ships.
    variants = [
        {"name": "control", "visitors": 10_000, "conversions": 500, "is_control": True},
        {"name": "v1", "visitors": 10_000, "conversions": 650},
        {"name": "v2", "visitors": 10_000, "conversions": 648},
    ]
    res = _run_bayes(variants, max_expected_loss=0.001)
    for comp in res.comparisons:
        assert comp.probability_beats_control is not None
        assert comp.probability_beats_control >= 0.95
        assert comp.expected_loss is not None
        assert comp.expected_loss <= 0.001
        assert comp.multi_arm_expected_loss is not None
        assert comp.multi_arm_expected_loss > 0.001
    assert res.recommendation is not None
    assert res.recommendation.action == "continue_collecting_data"
    assert "multi-arm expected" in res.recommendation.rationale.lower()


def test_noisy_non_qualifying_arm_does_not_block_standout_among_qualifying_arms():
    # Four-arm test: v1 and v2 both pass the pairwise bar, with v1 clearly dominating v2
    # (regret vs {control, v1, v2} <= 0.001), while noisy_high (2/20) fails the pairwise bar
    # and inflates all-arm multi_arm_expected_loss above 0.001. v1 must still ship.
    payload: dict[str, Any] = {
        "experiment_name": "standout_plus_noisy",
        "method": "bayesian",
        "primary_metric": "conversion_rate",
        "expected_split": [10_000, 10_000, 10_000, 20],
        "variants": [
            {"name": "control", "visitors": 10_000, "conversions": 500, "is_control": True},
            {"name": "v1", "visitors": 10_000, "conversions": 750},
            {"name": "v2", "visitors": 10_000, "conversions": 600},
            {"name": "noisy_high", "visitors": 20, "conversions": 2},
        ],
        "decision_policy": {
            "enabled": True,
            "bayes_prob_beats_control": 0.95,
            "max_expected_loss": 0.001,
        },
        "samples": 25_000,
        "random_seed": 7,
    }
    res = analyze(parse_payload(payload))
    by_name = {c.treatment: c for c in res.comparisons}
    for name in ("v1", "v2"):
        prob, loss = by_name[name].probability_beats_control, by_name[name].expected_loss
        assert prob is not None and prob >= 0.95
        assert loss is not None and loss <= 0.001
    noisy_prob = by_name["noisy_high"].probability_beats_control
    assert noisy_prob is not None and noisy_prob < 0.95
    # All-arm multi_arm_expected_loss is inflated by noisy_high above 0.001...
    assert by_name["v1"].multi_arm_expected_loss is not None
    assert by_name["v1"].multi_arm_expected_loss > 0.001
    # ...yet regret against qualifying arms {control, v1, v2} clears 0.001, so v1 ships.
    assert res.recommendation is not None
    assert res.recommendation.action == "ship_v1"
    # The rationale names the regret the gate used, not only the inflated all-arm value.
    assert "regret vs control and qualifying arms=" in res.recommendation.rationale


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


def test_bayesian_duration_arpu_defaults_to_one_percent_relative_expected_loss():
    from ablift.planning import bayesian_duration_arpu

    def plan(
        mean: float = 120.0,
        sd: float = 150.0,
        max_expected_loss: float | None = None,
        max_relative_expected_loss: float | None = None,
    ):
        return bayesian_duration_arpu(
            mean,
            0.03,
            4_000,
            baseline_sd=sd,
            max_days=30,
            sims=120,
            posterior_draws=600,
            seed=7,
            max_expected_loss=max_expected_loss,
            max_relative_expected_loss=max_relative_expected_loss,
        )

    default_plan = plan()
    explicit_rel = plan(max_relative_expected_loss=0.01)

    assert default_plan.assumptions["expected_loss_threshold"] == "relative"
    assert default_plan.assumptions["max_relative_expected_loss"] == pytest.approx(0.01)
    assert default_plan.assumptions["max_expected_loss"] == pytest.approx(1.2)
    assert default_plan.estimated_days == explicit_rel.estimated_days
    assert default_plan.n_per_variant == explicit_rel.n_per_variant

    # Unit invariance out of the box when rescaled (e.g. dollars -> cents).
    scaled = plan(mean=120.0 * 100.0, sd=150.0 * 100.0)
    assert scaled.estimated_days == default_plan.estimated_days
    assert scaled.assumptions["max_expected_loss"] == pytest.approx(120.0)

    # Explicit absolute threshold overrides the relative default.
    explicit_abs = plan(max_expected_loss=0.001)
    assert explicit_abs.assumptions["expected_loss_threshold"] == "absolute"
    assert explicit_abs.assumptions["max_relative_expected_loss"] is None
    assert explicit_abs.assumptions["max_expected_loss"] == pytest.approx(0.001)


def test_bayesian_duration_arpu_zero_baseline_without_threshold_requires_absolute_loss():
    from ablift.planning import bayesian_duration_arpu

    with pytest.raises(ValueError, match="max_expected_loss"):
        bayesian_duration_arpu(0.0, None, 20_000, baseline_sd=5.0, absolute_mde=0.25)


def test_bayesian_duration_ratio_clustered_defaults_to_relative_while_conversion_stays_absolute():
    from ablift.planning import ClusterDesign, bayesian_duration_conversion

    clustered = bayesian_duration_conversion(
        0.04,
        0.1,
        50_000,
        cluster_design=ClusterDesign(0.02, 25.0),
        max_days=10,
        sims=40,
        posterior_draws=300,
    )
    assert clustered.assumptions["expected_loss_threshold"] == "relative"
    assert clustered.assumptions["max_relative_expected_loss"] == pytest.approx(0.01)
    assert clustered.assumptions["max_expected_loss"] == pytest.approx(0.0004)

    unclustered = bayesian_duration_conversion(
        0.04, 0.1, 50_000, max_days=10, sims=40, posterior_draws=300
    )
    assert unclustered.assumptions["expected_loss_threshold"] == "absolute"
    assert unclustered.assumptions["max_relative_expected_loss"] is None
    assert unclustered.assumptions["max_expected_loss"] == pytest.approx(0.001)


def test_duration_cli_and_analyze_share_arpu_default_threshold():
    import json

    from click.testing import CliRunner

    from ablift.cli import cli

    res = CliRunner().invoke(
        cli,
        [
            "duration",
            "--no-config",
            "--method",
            "bayesian",
            "--metric",
            "arpu",
            "--baseline-mean",
            "120",
            "--baseline-sd",
            "150",
            "--relative-mde",
            "0.03",
            "--daily-traffic",
            "4000",
            "--max-days",
            "20",
        ],
    )
    assert res.exit_code == 0, res.output
    planned = json.loads(res.stdout)["assumptions"]
    analyzed = _run_bayes(
        _arpu_variants(20_000, {"control": 120.0, "v1": 122.7}, sd=150.0), metric="arpu"
    ).analysis_settings.decision_policy["thresholds"]
    assert planned["expected_loss_threshold"] == analyzed["expected_loss_threshold"] == "relative"
    assert planned["max_relative_expected_loss"] == analyzed["max_relative_expected_loss"] == 0.01
    assert planned["max_expected_loss"] == pytest.approx(analyzed["max_expected_loss"])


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


def test_fixed_runner_up_report_matches_ship_action_and_omits_guardrail_hold_note():
    from ablift.models import GUARDRAIL_HOLD_NOTE

    payload = _three_arm_ni_payload(
        "fixed",
        primary={"control": 10_000, "leader": 13_100, "runner_up": 13_050},
        guardrail={"control": 2_000, "leader": 2_160, "runner_up": 1_900},
    )
    res = analyze(parse_payload(payload))
    rec = res.recommendation
    assert rec is not None
    assert rec.action == "ship_runner_up"
    assert GUARDRAIL_HOLD_NOTE not in rec.rationale

    report = build_markdown_report(res)
    assert "- **Decision**: Ship `runner_up`" in report
    assert "- Recommendation: `ship_runner_up`" in report
    assert GUARDRAIL_HOLD_NOTE not in report
    assert "Do not ship yet" not in report
    assert "Do not ship" not in report
    assert "Keep running" not in report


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


def test_bayesian_clean_runner_up_failing_multi_arm_loss_gate_is_not_named_as_qualifying():
    from ablift.models import GUARDRAIL_HOLD_NOTE

    # runner_up beats control cleanly on both pairwise thresholds and passes the guardrail,
    # yet trails leader by ~1 pp so its multi-arm expected loss against {control, leader,
    # runner_up} exceeds the 0.001 cutoff. It must NOT be named as a qualifying runner-up.
    payload = _three_arm_ni_payload(
        "bayesian",
        primary={"control": 10_000, "leader": 13_500, "runner_up": 12_500},
        guardrail={"control": 2_000, "leader": 2_160, "runner_up": 1_900},
    )
    res = analyze(parse_payload(payload))
    by_name = {c.treatment: c for c in res.comparisons}
    gr = {g.variant: g for g in res.guardrails}
    assert gr["leader"].outcome == "inconclusive" and not gr["leader"].passed
    assert gr["runner_up"].outcome == "non_inferior" and gr["runner_up"].passed

    # runner_up passes pairwise thresholds, but fails the multi-arm gate.
    assert by_name["runner_up"].probability_beats_control is not None
    assert by_name["runner_up"].probability_beats_control >= 0.95
    assert by_name["runner_up"].expected_loss is not None
    assert by_name["runner_up"].expected_loss <= 0.001
    assert by_name["runner_up"].multi_arm_expected_loss is not None
    assert by_name["runner_up"].multi_arm_expected_loss > 0.001

    # leader passes the multi-arm gate, so the hold is for leader's inconclusive guardrail.
    assert by_name["leader"].multi_arm_expected_loss is not None
    assert by_name["leader"].multi_arm_expected_loss <= 0.001

    rec = res.recommendation
    assert rec is not None
    assert rec.action == "continue_collecting_data"
    assert GUARDRAIL_HOLD_NOTE in rec.rationale
    assert "leader" in rec.rationale
    assert "runner_up" not in rec.rationale
    assert "qualifying runner-up" not in rec.rationale.lower()

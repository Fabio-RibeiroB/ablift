"""`recommendation.evidence` names the kind of number it holds on every path (issue #175).

A p-value is never reported as `1 - p` "confidence", and a deterministic rule never reports a
statistic, so a consumer can label the value without checking `method`.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.decision import _FREQUENTIST_EVIDENCE_KIND, _frequentist_evidence_kind, recommend
from ablift.engine import analyze, parse_payload
from ablift.models import AnalysisResult
from ablift.schemas import get_schema


def run(method: str, control: tuple[int, int], treatment: tuple[int, int], **extra: Any):
    payload = {
        "method": method,
        "decision_policy": {"enabled": True},
        "variants": [
            {"name": "control", "visitors": control[0], "conversions": control[1]},
            {"name": "v1", "visitors": treatment[0], "conversions": treatment[1]},
        ],
        **extra,
    }
    payload["variants"][0]["is_control"] = True
    return analyze(parse_payload(payload))


def evidence_of(result: AnalysisResult) -> dict[str, Any]:
    out = result.to_dict()
    assert validate_json_schema(out, get_schema("analyze-output")) == []
    rec = out["recommendation"]
    assert "decision_confidence" not in rec
    return rec["evidence"]


@pytest.mark.parametrize(
    ("control", "treatment", "action"),
    [
        ((100_000, 4_000), (100_000, 4_600), "ship_v1"),
        ((10_000, 400), (10_000, 410), "continue_collecting_data"),
        ((100_000, 4_600), (100_000, 4_000), "do_not_ship"),
    ],
)
def test_bayesian_evidence_is_the_posterior_probability_beats_control(control, treatment, action):
    res = run("bayesian", control, treatment)
    assert res.recommendation is not None and res.recommendation.action == action
    assert evidence_of(res) == {
        "kind": "probability_beats_control",
        "value": res.comparisons[0].probability_beats_control,
    }


@pytest.mark.parametrize(
    ("method", "kind", "control", "treatment", "action"),
    [
        ("fixed", "p_value", (100_000, 4_000), (100_000, 4_600), "ship_v1"),
        ("fixed", "p_value", (100_000, 4_000), (100_000, 4_010), "do_not_ship"),
        ("fixed", "p_value", (100_000, 4_600), (100_000, 4_000), "do_not_ship"),
        ("sequential", "always_valid_p_value", (100_000, 4_000), (100_000, 4_600), "ship_v1"),
        (
            "sequential",
            "always_valid_p_value",
            (100_000, 4_000),
            (100_000, 4_010),
            "continue_collecting_data",
        ),
        (
            "sequential",
            "always_valid_p_value",
            (100_000, 4_600),
            (100_000, 4_000),
            "stop_and_rollback",
        ),
    ],
)
def test_frequentist_evidence_is_the_adjusted_p_value_itself(
    method, kind, control, treatment, action
):
    res = run(method, control, treatment)
    assert res.recommendation is not None and res.recommendation.action == action
    assert evidence_of(res) == {"kind": kind, "value": res.comparisons[0].p_value}


@pytest.mark.parametrize(
    ("method", "action"),
    [("sequential", "continue_collecting_data"), ("fixed", "do_not_ship")],
)
def test_inconclusive_evidence_skips_a_significant_loser(method, action):
    # a is significantly worse and b is flat, so neither ships nor rolls back. The evidence is
    # b's p-value, not a's 2.9e-6, which would read as decisive on an action that is not.
    payload = {
        "method": method,
        "decision_policy": {"enabled": True},
        "variants": [
            {"name": "control", "is_control": True, "visitors": 100_000, "conversions": 4_400},
            {"name": "a", "visitors": 100_000, "conversions": 3_900},
            {"name": "b", "visitors": 100_000, "conversions": 4_400},
        ],
    }
    inp = parse_payload(payload)
    res = analyze(inp)
    assert res.recommendation is not None and res.recommendation.action == action
    a, b = res.comparisons
    assert a.significant and a.absolute_lift < 0
    assert b.p_value is not None and b.p_value > inp.alpha
    assert evidence_of(res)["value"] == b.p_value


def test_an_unlabelled_method_cannot_borrow_a_p_value_kind():
    # A new frequentist method (group-sequential, #209) has to name its own kind.
    payload = {
        "method": "sequential",
        "decision_policy": {"enabled": True},
        "variants": [
            {"name": "control", "is_control": True, "visitors": 100_000, "conversions": 4_000},
            {"name": "v1", "visitors": 100_000, "conversions": 4_010},
        ],
    }
    inp = parse_payload(payload)
    res = analyze(inp)
    with pytest.raises(ValueError, match="group_sequential"):
        recommend(replace(inp, method="group_sequential"), res.comparisons, True, res.srm)


def test_group_sequential_evidence_is_a_repeated_p_value_not_an_always_valid_one():
    # Its p-value comes from the alpha-spending boundary: valid at the planned looks only.
    assert _frequentist_evidence_kind("group-sequential") == "repeated_p_value"
    assert len(set(_FREQUENTIST_EVIDENCE_KIND.values())) == len(_FREQUENTIST_EVIDENCE_KIND)
    out = run("sequential", (100_000, 4_000), (100_000, 4_600)).to_dict()
    out["recommendation"]["evidence"] = {"kind": "repeated_p_value", "value": 0.01}
    assert validate_json_schema(out, get_schema("analyze-output")) == []


@pytest.mark.parametrize("method", ["bayesian", "sequential", "fixed"])
def test_srm_failure_evidence_is_the_srm_p_value(method):
    res = run(method, (70_000, 2_800), (30_000, 1_200))
    assert res.recommendation is not None
    assert res.recommendation.action == "investigate_data_quality"
    assert evidence_of(res) == {"kind": "srm_p_value", "value": res.srm.p_value}


@pytest.mark.parametrize("method", ["bayesian", "sequential", "fixed"])
def test_guardrail_failure_is_a_rule_with_no_statistic(method):
    guardrail = {"name": "latency", "control": 200, "treatment": 300, "max_relative_change": 0.1}
    res = run(method, (100_000, 4_000), (100_000, 4_600), guardrails=[guardrail])
    assert res.recommendation is not None and res.recommendation.action == "do_not_ship"
    assert evidence_of(res) == {"kind": "rule", "value": None}


@pytest.mark.parametrize("method", ["bayesian", "sequential", "fixed"])
def test_statistical_guardrail_failing_every_treatment_is_a_rule(method):
    guardrail = {
        "name": "bounce_rate",
        "metric": "conversion_rate",
        "direction": "decrease",
        "max_relative_change": 0.03,
        "variants": [
            {"name": "control", "visitors": 100_000, "conversions": 30_000},
            {"name": "v1", "visitors": 100_000, "conversions": 34_000},
        ],
    }
    res = run(method, (100_000, 4_000), (100_000, 4_600), guardrails=[guardrail])
    assert res.recommendation is not None and res.recommendation.action == "do_not_ship"
    assert res.recommendation.rationale.startswith("All treatments failed guardrails")
    assert evidence_of(res) == {"kind": "rule", "value": None}


def test_unit_flags_are_a_rule_with_no_statistic():
    rows = "".join(f"{i},{'control' if i % 2 else 'v1'},{i % 3 == 0:d}\n" for i in range(40))
    rows += "2,control,0\n"  # unit 2 appears in both arms
    res = CliRunner().invoke(
        cli,
        [
            "analyze",
            "-",
            "--no-config",
            "--method",
            "fixed",
            "--recommend",
            "--columns",
            "variant=group,outcome=converted,unit=user_id",
        ],
        input="user_id,group,converted\n" + rows,
    )
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout)
    assert validate_json_schema(out, get_schema("analyze-output")) == []
    assert "cross_arm_units" in out["recommendation"]["risk_flags"]
    assert out["recommendation"]["action"] == "investigate_data_quality"
    assert out["recommendation"]["evidence"] == {"kind": "rule", "value": None}


@pytest.mark.parametrize(
    "evidence",
    [
        {"kind": "rule", "value": 1.0},
        {"kind": "p_value", "value": None},
        {"kind": "confidence", "value": 0.96},
    ],
)
def test_schema_rejects_a_mislabelled_value(evidence):
    out = run("fixed", (100_000, 4_000), (100_000, 4_600)).to_dict()
    out["recommendation"]["evidence"] = evidence
    assert validate_json_schema(out, get_schema("analyze-output")) != []

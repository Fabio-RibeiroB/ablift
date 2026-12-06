"""The Markdown report states every recommendation action the engine can produce."""

from __future__ import annotations

import pytest

from ablift.engine import analyze, parse_payload
from ablift.reporting import build_markdown_report


def payload(method: str, control: tuple[int, int], treatment: tuple[int, int]) -> dict:
    return {
        "method": method,
        "decision_policy": {"enabled": True},
        "variants": [
            {
                "name": "control",
                "visitors": control[0],
                "conversions": control[1],
                "is_control": True,
            },
            {"name": "v1", "visitors": treatment[0], "conversions": treatment[1]},
        ],
    }


@pytest.mark.parametrize(
    ("method", "control", "treatment", "action"),
    [
        ("sequential", (100_000, 4_000), (100_000, 4_600), "ship_v1"),
        ("sequential", (100_000, 4_000), (100_000, 4_010), "continue_collecting_data"),
        ("sequential", (100_000, 4_600), (100_000, 4_000), "stop_and_rollback"),
        ("fixed", (100_000, 4_600), (100_000, 4_000), "do_not_ship"),
        ("bayesian", (100_000, 4_600), (100_000, 4_000), "do_not_ship"),
        ("fixed", (70_000, 2_800), (30_000, 1_200), "investigate_data_quality"),
    ],
)
def test_report_states_each_recommendation_action(
    method: str, control: tuple[int, int], treatment: tuple[int, int], action: str
) -> None:
    result = analyze(parse_payload(payload(method, control, treatment)))
    assert result.recommendation is not None
    assert result.recommendation.action == action

    report = build_markdown_report(result)
    assert f"- Recommendation: `{action}`" in report
    assert f"- Rationale: {result.recommendation.rationale}" in report
    assert f"- Next best action: {result.recommendation.next_best_action}" in report
    evidence = result.recommendation.evidence
    assert f"- Decision evidence: `{evidence.kind}` = {evidence.value:.4f}" in report
    assert "Decision confidence" not in report

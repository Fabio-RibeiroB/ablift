"""Regressions from fuzzing the CLI: each input once crashed or returned a silently wrong answer.

Every case must now fail cleanly: a non-zero exit through Click (``SystemExit``), never an
uncaught exception, and never exit 0 with numbers computed from a misread input.
"""

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from ablift.cli import cli

BASE: dict[str, Any] = {
    "variants": [
        {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
        {"name": "t", "visitors": 1000, "conversions": 60},
    ]
}


def _run(args: list[str], stdin: str | None = None):
    return CliRunner().invoke(cli, args, input=stdin)


def _assert_clean_failure(result, match: str) -> None:
    assert result.exit_code != 0, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert match in result.output, result.output


def _analyze(payload: object, *extra: str):
    raw = payload if isinstance(payload, str) else json.dumps(payload)
    return _run(["analyze", "-", *extra], stdin=raw)


def _with_control(**fields: Any) -> dict[str, Any]:
    payload = copy.deepcopy(BASE)
    payload["variants"][0].update(fields)
    return payload


# --- analyze: inputs the published schema rejects but the parser used to accept ---


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"visitors": True}, "visitors must be a positive integer"),
        ({"visitors": 100.5}, "visitors must be a positive integer"),
        ({"visitors": "1000"}, "visitors must be a positive integer"),
        ({"conversions": 5.5}, "conversions must be a non-negative integer"),
        ({"conversions": "5"}, "conversions must be a non-negative integer"),
        ({"is_control": "false"}, "is_control must be true or false"),
        ({"name": ""}, "non-empty string"),
    ],
)
def test_analyze_rejects_mistyped_variant_fields(fields, match):
    _assert_clean_failure(_analyze(_with_control(**fields)), match)


def test_analyze_accepts_integral_float_counts():
    # JSON Schema "integer" admits 1000.0; exporters often write counts that way.
    result = _analyze(_with_control(visitors=1000.0, conversions=50.0))
    assert result.exit_code == 0, result.output


def test_analyze_rejects_duplicate_variant_names():
    payload = copy.deepcopy(BASE)
    payload["variants"][1]["name"] = "control"
    _assert_clean_failure(_analyze(payload), "Duplicate variant name")


def test_analyze_rejects_duplicate_variant_names_in_json_file_issue_155(tmp_path: Path):
    # Repro from issue #155: two variants both named "control" in a JSON file.
    dup_file = tmp_path / "dup.json"
    dup_file.write_text(
        json.dumps(
            {
                "variants": [
                    {"name": "control", "visitors": 100, "conversions": 3, "is_control": True},
                    {"name": "control", "visitors": 100, "conversions": 5},
                ]
            }
        ),
        encoding="utf-8",
    )
    result = _run(["analyze", str(dup_file)])
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "control" in result.output, result.output


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("alpha", "0.05", "alpha must be a number"),
        ("samples", "100", "samples must be a positive integer"),
        ("samples", 100.5, "samples must be a positive integer"),
        ("random_seed", "7", "random_seed must be an integer"),
    ],
)
def test_analyze_rejects_mistyped_settings(field, value, match):
    _assert_clean_failure(_analyze({**BASE, field: value}), match)


def test_analyze_rejects_unknown_decision_policy_key():
    # A typo used to enable recommendations at the default 0.95 threshold, silently.
    payload = {**BASE, "decision_policy": {"prob_treshold": 0.5}}
    _assert_clean_failure(_analyze(payload), "prob_treshold")


def test_analyze_rejects_string_decision_policy_enabled():
    payload = {**BASE, "decision_policy": {"enabled": "false"}}
    _assert_clean_failure(_analyze(payload), "decision_policy.enabled must be true or false")


def test_analyze_rejects_output_shaped_decision_policy_with_a_hint():
    # analysis_settings.decision_policy nests thresholds; copied back as input it used to be
    # ignored, so a relative 1% threshold silently became the absolute 0.001 default.
    policy = {"enabled": True, "thresholds": {"max_relative_expected_loss": 0.01}}
    result = _analyze({**BASE, "decision_policy": policy})
    _assert_clean_failure(result, "not under 'thresholds'")


def test_analyze_rejects_impossible_arpu_sum_of_squares():
    # Sum 100 over 100 users needs a sum of squares of at least 100; 1 means negative variance.
    payload = {
        "primary_metric": "arpu",
        "variants": [
            {
                "name": "control",
                "visitors": 100,
                "revenue_sum": 100.0,
                "revenue_sum_squares": 1.0,
                "is_control": True,
            },
            {"name": "t", "visitors": 100, "revenue_sum": 110.0, "revenue_sum_squares": 200.0},
        ],
    }
    _assert_clean_failure(_analyze(payload, "--method", "fixed"), "revenue_sum_squares")


def test_analyze_rejects_deeply_nested_json():
    _assert_clean_failure(_analyze("[" * 100_000 + "]" * 100_000), "nested too deeply")


def test_srm_rejects_deeply_nested_json():
    result = _run(["srm", "--input", "-"], stdin="[" * 100_000 + "]" * 100_000)
    _assert_clean_failure(result, "nested too deeply")

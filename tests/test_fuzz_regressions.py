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
        ("random_seed", "7", "random_seed must be a non-negative integer"),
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


# --- PR #158 review follow-ups ---


@pytest.mark.parametrize(("field", "value"), [("samples", 5000.0), ("random_seed", 7.0)])
def test_analyze_accepts_integral_float_sampling_settings(field, value):
    # JSON Schema "integer" admits 7.0; numpy needs a real int, so it used to crash.
    as_float = _analyze({**BASE, field: value})
    as_int = _analyze({**BASE, field: int(value)})
    assert as_float.exit_code == 0, as_float.output
    strip = ("run_at", "input_hash")
    a, b = json.loads(as_float.stdout), json.loads(as_int.stdout)
    for d in (a, b):
        for key in strip:
            d["analysis_settings"].pop(key)
    assert a == b


def test_analyze_rejects_negative_random_seed():
    _assert_clean_failure(_analyze({**BASE, "random_seed": -1}), "random_seed must be")


@pytest.mark.parametrize(
    "where",
    ["input_interpretation", "experiment_name", "look_id"],
)
def test_analyze_rejects_json_nested_under_the_parse_limit(where):
    # Depth 990 parses, then used to hit RecursionError in dataclasses.asdict. Built as text:
    # json.dumps of it recurses too deeply itself on Python 3.11.
    deep = '{"k": ' * 990 + "{}" + "}" * 990
    raw = json.dumps(BASE)[:-1] + f', "{where}": {deep}}}'
    _assert_clean_failure(_analyze(raw), "nested too deeply")


def test_analyze_rejects_non_string_experiment_name():
    _assert_clean_failure(_analyze({**BASE, "experiment_name": 5}), "experiment_name must be")


def test_state_file_nested_too_deeply_fails_cleanly(tmp_path: Path):
    state = tmp_path / "s.json"
    state.write_text("[" * 100_000 + "]" * 100_000)
    result = _run(
        ["analyze", "-", "--method", "sequential", "--state", str(state)], stdin=json.dumps(BASE)
    )
    _assert_clean_failure(result, "nested too deeply")


@pytest.mark.parametrize("block", ["decision_policy", "decision_thresholds"])
def test_analyze_rejects_string_probability_threshold(block):
    payload = {**BASE, block: {"bayes_prob_beats_control": "0.9"}}
    _assert_clean_failure(_analyze(payload), "bayes_prob_beats_control must be")


def test_analyze_rejects_unknown_decision_thresholds_key():
    payload = {**BASE, "decision_thresholds": {"thresholds": {"max_expected_loss": 0.01}}}
    _assert_clean_failure(_analyze(payload), "Unknown decision_thresholds field(s): thresholds")


def test_python_api_accepts_numpy_counts_and_flags():
    np = pytest.importorskip("numpy")
    from ablift.models import AnalysisInput, VariantInput
    from ablift.parsing import validate_input

    inp = AnalysisInput(
        experiment_name="np",
        method="fixed",
        variants=[
            VariantInput("control", np.int64(1000), np.int64(50), is_control=np.True_),
            VariantInput("t", np.int32(1000), np.int64(60), is_control=np.False_),
        ],
    )
    validate_input(inp)


def test_arpu_error_suggests_more_digits_when_shortfall_is_tiny():
    # 1000 users all paying 0.70, sum of squares rounded down to 4 significant digits.
    payload = {
        "primary_metric": "arpu",
        "variants": [
            {"name": "control", "visitors": 1000.0, "revenue_sum": 700.0,
             "revenue_sum_squares": 489.9, "is_control": True},
            {"name": "t", "visitors": 1000, "revenue_sum": 710.0, "revenue_sum_squares": 600.0},
        ],
    }  # fmt: skip
    result = _analyze(payload, "--method", "fixed")
    _assert_clean_failure(result, "significant digits")
    assert "1000 users" in result.output


# --- #233: a repeated JSON key used to resolve silently to its last value ---


def test_analyze_rejects_duplicate_top_level_key():
    raw = json.dumps(BASE)[:-1] + ', "variants": []}'
    _assert_clean_failure(_analyze(raw), "Duplicate JSON key 'variants'")


def test_analyze_rejects_duplicate_nested_key():
    raw = json.dumps(BASE).replace('"conversions": 50', '"conversions": 50, "conversions": 1')
    _assert_clean_failure(_analyze(raw), "Duplicate JSON key 'conversions'")


def test_srm_rejects_duplicate_key():
    raw = '{"observed": [500, 500], "observed": [1, 999]}'
    _assert_clean_failure(_run(["srm", "--input", "-"], stdin=raw), "Duplicate JSON key 'observed'")


def test_state_file_with_duplicate_key_fails_cleanly(tmp_path: Path):
    state = tmp_path / "s.json"
    state.write_text('{"a": 1, "a": 2}')
    result = _run(
        ["analyze", "-", "--method", "sequential", "--state", str(state)], stdin=json.dumps(BASE)
    )
    _assert_clean_failure(result, "Duplicate JSON key 'a'")


# --- issue #235: variant names normalised the same way on every input path ---


def _two_arms(control: str, treatment: str) -> dict[str, Any]:
    payload = copy.deepcopy(BASE)
    payload["variants"][0]["name"] = control
    payload["variants"][1]["name"] = treatment
    return payload


def test_analyze_strips_json_variant_names_issue_235():
    result = _analyze(_two_arms("  control ", "t\t"), "--method", "fixed")
    assert result.exit_code == 0, result.output
    row = json.loads(result.stdout)["comparisons"][0]
    assert (row["control"], row["treatment"]) == ("control", "t")


def test_analyze_rejects_names_equal_after_stripping_issue_235():
    _assert_clean_failure(
        _analyze(_two_arms(" control", "control"), "--method", "fixed"),
        "Duplicate variant name",
    )


@pytest.mark.parametrize(
    ("control", "treatment"),
    [("New_Checkout", "new_checkout"), ("café", "café")],
)
def test_analyze_rejects_names_differing_only_by_case_or_unicode_form_issue_235(control, treatment):
    result = _analyze(_two_arms(control, treatment), "--method", "fixed")
    _assert_clean_failure(result, "differ only by case or Unicode form")
    assert "rename" in result.output


def test_analyze_rejects_control_characters_in_names_issue_235():
    _assert_clean_failure(
        _analyze(_two_arms("control", "t\u0000x"), "--method", "fixed"),
        "control character",
    )


def test_csv_names_differing_only_by_case_are_rejected_issue_235(tmp_path: Path):
    csv_file = tmp_path / "arms.csv"
    csv_file.write_text(
        "variant,visitors,conversions\ncontrol,1000,50\nNew_Checkout,1000,60\nnew_checkout,1000,55\n",
        encoding="utf-8",
    )
    result = _run(["analyze", str(csv_file), "--method", "fixed"])
    _assert_clean_failure(result, "differ only by case or Unicode form")


@pytest.mark.parametrize("key", [" control", "control"])
def test_expected_split_keys_are_stripped_like_variant_names_issue_235(key):
    payload = _two_arms(" control", "t")
    payload["expected_split"] = {key: 1, "t ": 1}
    result = _analyze(payload, "--method", "fixed")
    assert result.exit_code == 0, result.output


def test_expected_split_keys_equal_after_stripping_are_rejected_issue_235():
    payload = _two_arms("control", "t")
    payload["expected_split"] = {"control": 1, " control": 9, "t": 1}
    _assert_clean_failure(_analyze(payload, "--method", "fixed"), "Duplicate variant name")


@pytest.mark.parametrize(
    ("visitors", "message"),
    [
        ({"control": 500, " control": 600}, "Duplicate variant name"),
        ({"control": 500, "Control": 600}, "differ only by case or Unicode form"),
        ({"control": 500, "t\u0000x": 600}, "control character"),
        ({"control": 500, " ": 600}, "non-empty"),
    ],
)
def test_srm_applies_the_variant_name_rules_issue_235(visitors, message):
    result = _run(["srm", "--input", "-"], stdin=json.dumps({"visitors": visitors}))
    _assert_clean_failure(result, message)


def test_srm_visitors_flag_rejects_names_differing_only_by_case_issue_235():
    result = _run(["srm", "--visitors", "control=500,Control=600"])
    assert result.exit_code == 2, result.output
    assert "differ only by case or Unicode form" in result.output


def test_srm_strips_json_names_to_match_expected_split_issue_235():
    request = {"visitors": {" control": 500, "t": 600}, "expected_split": {"control ": 1, "t": 1}}
    result = _run(["srm", "--input", "-"], stdin=json.dumps(request))
    assert result.exit_code == 0, result.output

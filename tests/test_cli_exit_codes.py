"""The CLI exit-code contract: 0 on success, 1 on bad data, 2 on bad usage, never a traceback.

Command-specific error cases live with their commands (test_power.py, test_schema.py,
test_cli_edge_cases.py); this file checks the contract across commands.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from ablift.cli import cli

CHECKOUT = str(Path(__file__).resolve().parents[1] / "examples" / "checkout_test.csv")


def invoke(args: list[str], stdin: str | None = None) -> Result:
    return CliRunner().invoke(cli, args, input=stdin)


def assert_write_error(result: Result) -> None:
    if result.exit_code == 2:
        # A usage error (e.g. a renamed flag) must fail loudly, not pass as a write error.
        pytest.fail(f"usage error instead of a write error: {result.output}")
    assert_clean_failure(result, 1)


def assert_clean_failure(result: Result, code: int) -> None:
    assert result.exit_code == code, result.output
    # Click raised SystemExit itself: no exception escaped from ablift.
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Error:" in result.output
    assert "Traceback" not in result.output


def test_conversions_above_visitors_exit_one() -> None:
    # Valid usage, impossible data.
    stdin = "variant,visitors,conversions\ncontrol,100,140\nv1,100,10\n"
    assert_clean_failure(
        invoke(["analyze", "--method", "bayesian", "--input", "-", "--input-format", "csv"], stdin),
        1,
    )


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", "--input", CHECKOUT, "--no-such-flag"],
        ["analyze", "--input", CHECKOUT, "--method", "frequentist"],
        ["duration", "--method", "fixed", "--baseline-rate", "0.04"],
    ],
    ids=["unknown-flag", "bad-choice", "missing-duration-assumptions"],
)
def test_bad_usage_exits_two(args: list[str]) -> None:
    assert_clean_failure(invoke(args), 2)


WRITE_ARGS = [
    ["analyze", "--input", CHECKOUT, "--method", "bayesian", "--report"],
    ["srm", "--visitors", "50000,48500", "--output"],
]
WRITE_IDS = ["analyze-report", "srm-output"]


@pytest.mark.parametrize("args", WRITE_ARGS, ids=WRITE_IDS)
def test_unwritable_output_is_a_clean_error(args: list[str], tmp_path: Path) -> None:
    # A path under a regular file cannot be created even by root, unlike a chmod-ed directory.
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("")
    target = blocker / "out.json"
    result = invoke([*args, str(target)])
    assert_write_error(result)
    assert f"Error: Could not write {target}: {blocker} is not a directory" in result.output


@pytest.mark.parametrize(
    "args",
    [["analyze", "--method", "bayesian", "--input", CHECKOUT, "--output"], *WRITE_ARGS],
    ids=["analyze-output", *WRITE_IDS],
)
def test_output_path_that_is_a_directory_is_a_clean_error(args: list[str], tmp_path: Path) -> None:
    result = invoke([*args, str(tmp_path)])
    assert_write_error(result)
    assert f"Error: Could not write {tmp_path}: Is a directory" in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", "{dir}", "--method", "fixed"],
        ["analyze", "--input", "{dir}", "--method", "fixed"],
        ["did", "{dir}"],
        ["did", "--input", "{dir}"],
        ["srm", "--input", "{dir}"],
        ["duration", "--method", "fixed", "--input", "{dir}"],
    ],
    ids=["analyze", "analyze-input", "did", "did-input", "srm", "duration"],
)
def test_input_path_that_is_a_directory_is_a_usage_error(args: list[str], tmp_path: Path) -> None:
    directory = tmp_path / "d.csv"
    directory.mkdir()
    result = invoke([str(directory) if a == "{dir}" else a for a in args])
    assert result.exit_code == 2, result.output
    assert "is a directory" in result.output
    assert "Traceback" not in result.output


GEO_PANEL = str(Path(__file__).resolve().parents[1] / "examples" / "geo_panel.csv")


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", CHECKOUT, "--method", "bayesian", "--samples", "100"],
        ["analyze", CHECKOUT, "--method", "bayesian", "--rope", "0.5,0.1"],
        ["analyze", CHECKOUT, "--method", "fixed", "--winsorize", "0.2"],
        ["analyze", CHECKOUT, "--method", "fixed", "--look-id", "   "],
        ["did", GEO_PANEL, "--alpha", "1.5"],
        ["srm", "--visitors", "100,-5"],
        ["srm", "--visitors", "100,100", "--expected-split", "1,1,1"],
        [
            "duration",
            "--method",
            "fixed",
            "--baseline-rate",
            "0.04",
            "--relative-mde",
            "0.05",
            "--daily-traffic",
            "50000",
            "--expected-split",
            "1,1,1",
        ],
        [
            "power",
            "--method",
            "fixed",
            "--baseline-rate",
            "0.04",
            "--n-total",
            "20000",
            "--relative-mde",
            "0.05",
            "--expected-split",
            "0.5,0.3,0.2",
        ],
    ],
    ids=[
        "analyze-samples",
        "analyze-rope",
        "analyze-winsorize",
        "analyze-look-id",
        "did-alpha",
        "srm-negative-count",
        "srm-split-length",
        "duration-split-length",
        "power-split-length",
    ],
)
def test_out_of_range_values_exit_one_across_commands(args: list[str]) -> None:
    assert_clean_failure(invoke(args), 1)


@pytest.mark.parametrize(
    "payload",
    [
        '{"method": "bogus", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}',
        '{"method": "fixed", "metric": "bogus", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}',
        '{"method": "fixed", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000, "expected_split": [0.5, 0.3, 0.2]}',
        '{"method": "fixed", "baseline_rate": 0.04}',
        '{"baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}',
    ],
    ids=[
        "unknown-method",
        "unknown-metric",
        "bad-split",
        "missing-assumptions",
        "missing-method",
    ],
)
def test_duration_input_file_content_errors_exit_one(payload: str, tmp_path: Path) -> None:
    scenario = tmp_path / "scenario.json"
    scenario.write_text(payload, encoding="utf-8")
    assert_clean_failure(invoke(["duration", "--input", str(scenario)]), 1)

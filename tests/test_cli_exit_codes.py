"""The CLI exit-code contract: 0 on success, 1 on bad data, 2 on bad usage, never a traceback.

Command-specific error cases live with their commands (test_power.py, test_schema.py,
test_cli_edge_cases.py); this file checks the contract across commands.
"""

from __future__ import annotations

import sys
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
    assert_clean_failure(invoke(["analyze", "--input", "-", "--input-format", "csv"], stdin), 1)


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
    ["analyze", "--input", CHECKOUT, "--report"],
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


@pytest.mark.xfail(
    sys.platform == "win32",
    reason="#285: Windows reports a directory target as 'Permission denied'",
    strict=True,
)
def test_output_path_that_is_a_directory_is_a_clean_error(tmp_path: Path) -> None:
    result = invoke(["analyze", "--input", CHECKOUT, "--output", str(tmp_path)])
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

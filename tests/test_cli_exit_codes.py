"""The CLI exit-code contract: 0 on success, 1 on bad data, 2 on bad usage, never a traceback.

Command-specific error cases live with their commands (test_power.py, test_schema.py,
test_cli_edge_cases.py); this file checks the contract across commands.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from ablift.cli import cli

CHECKOUT = str(Path(__file__).resolve().parents[1] / "examples" / "checkout_test.csv")
DURATION = ["duration", "--method", "fixed", "--baseline-rate", "0.04", "--relative-mde", "0.05"]
DURATION += ["--daily-traffic", "10000"]
POWER = ["power", "--method", "fixed", "--baseline-rate", "0.04", "--n-per-variant", "20000"]
POWER += ["--relative-mde", "0.05"]
DID = ["did", str(Path(CHECKOUT).with_name("geo_panel.csv"))]
DID += ["--columns", "unit=region,period=week,outcome=sales,treated=live"]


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


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", "--input", CHECKOUT],
        DURATION,
        POWER,
        ["schema", "analyze-output"],
        ["example-input"],
        ["srm", "--visitors", "100,100"],
        ["doctor"],
    ],
    ids=["analyze", "duration", "power", "schema", "example-input", "srm", "doctor"],
)
def test_success_exits_zero_with_json_on_stdout(args: list[str]) -> None:
    result = invoke(args)
    assert result.exit_code == 0, result.output
    assert isinstance(json.loads(result.stdout), dict)


@pytest.mark.parametrize(
    ("args", "stdin"),
    [
        # Conversions above visitors: valid usage, impossible data.
        (
            ["analyze", "--input", "-", "--input-format", "csv"],
            "variant,visitors,conversions\ncontrol,100,140\nv1,100,10\n",
        ),
        (["analyze", "--input", "-", "--input-format", "json"], '{"variants": ['),
        (["analyze", "--input", "-", "--input-format", "csv"], "variant,visitors,conversions\n"),
    ],
    ids=["conversions-exceed-visitors", "malformed-json", "empty-table"],
)
def test_bad_data_exits_one(args: list[str], stdin: str | None) -> None:
    assert_clean_failure(invoke(args, stdin), 1)


@pytest.mark.parametrize(
    "args",
    [
        ["analyze", "--input", CHECKOUT, "--no-such-flag"],
        ["analyze", "--input", CHECKOUT, "--method", "frequentist"],
        ["duration", "--method", "fixed", "--baseline-rate", "0.04"],
        ["power", "--method", "fixed", "--baseline-rate", "0.04", "--relative-mde", "0.05"],
        ["no-such-command"],
        ["analyze"],
        ["srm", "--visitors", "100"],
        ["doctor", "--json-output", "--text"],
    ],
    ids=[
        "unknown-flag",
        "bad-choice",
        "missing-duration-assumptions",
        "power-without-n",
        "unknown-command",
        "analyze-without-input",
        "srm-single-arm",
        "doctor-conflicting-flags",
    ],
)
def test_bad_usage_exits_two(args: list[str]) -> None:
    assert_clean_failure(invoke(args), 2)


WRITE_ARGS = [
    ["analyze", "--input", CHECKOUT, "--output"],
    ["analyze", "--input", CHECKOUT, "--report"],
    [*DURATION, "--output"],
    [*POWER, "--output"],
    ["schema", "--all", "--output"],
    ["srm", "--visitors", "50000,48500", "--output"],
    [*DID, "--output"],
    [*DID, "--report"],
    [*DID, "--validate-only", "--output"],
]
WRITE_IDS = [
    "analyze-output",
    "analyze-report",
    "duration-output",
    "power-output",
    "schema-output",
    "srm-output",
    "did-output",
    "did-report",
    "did-validate-output",
]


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
@pytest.mark.parametrize("args", WRITE_ARGS, ids=WRITE_IDS)
def test_output_path_that_is_a_directory_is_a_clean_error(args: list[str], tmp_path: Path) -> None:
    result = invoke([*args, str(tmp_path)])
    assert_write_error(result)
    assert f"Error: Could not write {tmp_path}: Is a directory" in result.output


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root can write to read-only dirs"
)
def test_output_in_a_read_only_directory_is_a_clean_error(tmp_path: Path) -> None:
    read_only = tmp_path / "read-only"
    read_only.mkdir()
    read_only.chmod(0o500)
    try:
        target = read_only / "out.json"
        result = invoke([*POWER, "--output", str(target)])
    finally:
        read_only.chmod(0o700)
    assert_write_error(result)
    assert f"Error: Could not write {target}: Permission denied" in result.output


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

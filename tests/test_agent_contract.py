"""Every public subcommand keeps the agent-CLI contract (#313).

stdout carries one JSON object on success and nothing else; diagnostics and
warnings go to stderr; a non-TTY run never emits ANSI escapes. Each case is the
smallest valid invocation of that command, so a change that leaks a warning onto
stdout or starts printing colour fails here instead of in a caller's parser.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from click.testing import CliRunner

from ablift.cli import cli

ANSI = "\x1b["

DID_CSV = """unit,period,outcome,treated
u1,1,10.0,0
u1,2,12.0,1
u2,1,11.0,0
u2,2,13.5,1
u3,1,9.0,0
u3,2,9.5,0
u4,1,10.5,0
u4,2,10.8,0
"""

ANALYZE = {
    "experiment_name": "contract",
    "method": "fixed",
    "primary_metric": "conversion_rate",
    "variants": [
        {"name": "control", "is_control": True, "visitors": 1000, "conversions": 40},
        {"name": "treatment", "is_control": False, "visitors": 1000, "conversions": 46},
    ],
}


def _run(args, stdin=None):
    runner = CliRunner()
    with runner.isolated_filesystem():
        return runner.invoke(cli, args, input=stdin)


def _assert_contract(result):
    assert result.exit_code == 0, result.output
    assert ANSI not in result.stdout, "stdout carries ANSI escapes"
    assert ANSI not in result.stderr, "stderr carries ANSI escapes"
    payload = json.loads(result.stdout)
    assert isinstance(payload, dict), type(payload).__name__
    return payload


def test_analyze():
    payload = _assert_contract(
        _run(["analyze", "--no-config", "-", "--input-format", "json"], stdin=json.dumps(ANALYZE))
    )
    assert payload["method"] == "fixed"


def test_srm():
    payload = _assert_contract(_run(["srm", "--visitors", "1000,1000"]))
    assert "passed" in payload


def test_did():
    payload = _assert_contract(_run(["did", "-"], stdin=DID_CSV))
    assert payload["method"] == "did"


def test_duration():
    payload = _assert_contract(
        _run(
            [
                "duration",
                "--no-config",
                "--method",
                "fixed",
                "--metric",
                "conversion_rate",
                "--baseline-rate",
                "0.04",
                "--relative-mde",
                "0.1",
                "--daily-traffic",
                "2000",
            ]
        )
    )
    assert "estimated_days" in payload


def test_power():
    payload = _assert_contract(
        _run(
            [
                "power",
                "--no-config",
                "--method",
                "fixed",
                "--metric",
                "conversion_rate",
                "--baseline-rate",
                "0.04",
                "--relative-mde",
                "0.1",
                "--n-per-variant",
                "5000",
            ]
        )
    )
    assert "power" in payload


def test_schema():
    payload = _assert_contract(_run(["schema", "analyze-output"]))
    assert payload


def test_doctor():
    payload = _assert_contract(_run(["doctor"]))
    assert isinstance(payload, dict)


def test_example_input():
    payload = _assert_contract(_run(["example-input"]))
    assert "variants" in payload


def test_failed_srm_check_still_exits_zero():
    payload = _assert_contract(_run(["srm", "--visitors", "1000,1500"]))
    assert payload["passed"] is False


def test_diagnostics_go_to_stderr():
    result = _run(["doctor", "--json-output"])
    payload = _assert_contract(result)
    assert isinstance(payload, dict)
    assert "deprecated" in result.stderr


def test_schema_all():
    payload = _assert_contract(_run(["schema", "--all"]))
    assert "analyze-output" in payload["schemas"]


COMMANDS = ["analyze", "srm", "did", "duration", "power", "schema", "doctor", "example-input"]


@pytest.mark.parametrize("command", COMMANDS)
def test_help(command):
    result = _run([command, "--help"])
    assert result.exit_code == 0, result.output
    assert "Usage:" in result.stdout
    assert ANSI not in result.stdout
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("args", "exit_code"),
    [
        (["analyze", "--no-config", "-", "--input-format", "json"], 1),
        (["srm", "--input", "-"], 1),
        (["did", "-"], 1),
        (["schema", "bogus"], 2),
        (["doctor", "--bogus"], 2),
        (["example-input", "--bogus"], 2),
    ],
)
def test_a_refusal_keeps_stdout_clean(args, exit_code):
    """A refusal goes to stderr with a non-zero exit, never a half-written stdout."""
    result = _run(args, stdin="{not json")
    assert result.exit_code == exit_code, result.output
    assert result.stdout == ""
    assert result.stderr.strip() != ""
    assert ANSI not in result.stderr


@pytest.mark.parametrize("command", ["analyze", "srm", "did", "duration", "power"])
def test_missing_input_exits_without_waiting_on_stdin(command, tmp_path):
    """A real process with missing args and closed stdin exits 2 at once, uncoloured."""
    env = {**os.environ, "NO_COLOR": "1"}
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "ablift.cli", command],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            cwd=tmp_path,
            env=env,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"ablift {command} with no input hung")
    assert proc.returncode == 2, proc.stderr
    assert proc.stdout == ""
    assert "Usage:" in proc.stderr
    assert ANSI not in proc.stderr

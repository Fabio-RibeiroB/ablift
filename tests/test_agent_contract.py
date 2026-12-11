"""Every public subcommand keeps the agent-CLI contract (#313).

stdout carries one JSON object on success and nothing else; diagnostics and
warnings go to stderr; a non-TTY run never emits ANSI escapes. Each case is the
smallest valid invocation of that command, so a change that leaks a warning onto
stdout or starts printing colour fails here instead of in a caller's parser.
Refusals pin the documented exit codes (docs/agents.md#exit-codes): usage and
path-clash errors exit 2, value, config and state errors exit 1, and failed
checks or risk flags still exit 0.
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


def _run(args, stdin=None, files=None):
    """Invoke in an empty temporary directory holding only ``files`` (name -> text)."""
    runner = CliRunner()
    with runner.isolated_filesystem():
        for name, text in (files or {}).items():
            with open(name, "w", encoding="utf-8") as fh:
                fh.write(text)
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


def test_doctor_json_output_flag_is_removed():
    result = _run(["doctor", "--json-output"])
    assert result.exit_code == 2, result.output
    assert result.stdout == ""
    assert "No such option: --json-output" in result.stderr


def test_schema_all():
    payload = _assert_contract(_run(["schema", "--all"]))
    assert "analyze-output" in payload["schemas"]


COMMANDS = ["analyze", "srm", "did", "duration", "power", "schema", "doctor", "example-input"]


def test_commands_lists_every_public_subcommand():
    # A new subcommand must join COMMANDS, and so this contract suite, before it ships.
    public = {name for name, command in cli.commands.items() if not command.hidden}
    assert set(COMMANDS) == public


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
    env = {**os.environ, "NO_COLOR": "1", "CLICOLOR": "0"}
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


def _assert_refusal(result, exit_code, message):
    """Exit ``exit_code``, nothing on stdout, the reason on stderr without ANSI."""
    assert result.exit_code == exit_code, result.output
    assert result.stdout == ""
    assert message in result.stderr, result.stderr
    assert ANSI not in result.stderr


ANALYZE_FILE = {"in.json": json.dumps(ANALYZE)}
PLANNING_ARGS = ["--method", "fixed", "--metric", "conversion_rate", "--baseline-rate", "0.04"]
PLANNING_ARGS += ["--relative-mde", "0.1"]
DURATION = ["duration", *PLANNING_ARGS, "--daily-traffic", "2000"]
POWER = ["power", *PLANNING_ARGS, "--n-per-variant", "5000"]
CONFIG = {"pyproject.toml": '[tool.ablift]\nmethod = "fixed"\n'}


@pytest.mark.parametrize(
    ("args", "files", "message"),
    [
        (
            ["analyze", "in.json", "--no-config", "--output", "in.json"],
            ANALYZE_FILE,
            "INPUT and --output",
        ),
        (
            ["analyze", "in.json", "--no-config", "--output", "o.json", "--report", "o.json"],
            ANALYZE_FILE,
            "--output and --report",
        ),
        (
            ["analyze", "in.json", "--no-config", "--method", "sequential", "--state", "in.json"],
            ANALYZE_FILE,
            "INPUT and --state",
        ),
        (
            ["analyze", "in.json", "--output", "pyproject.toml"],
            {**ANALYZE_FILE, **CONFIG},
            "./pyproject.toml",
        ),
        (["did", "in.csv", "--output", "in.csv"], {"in.csv": DID_CSV}, "INPUT and --output"),
        ([*DURATION, "--output", "pyproject.toml"], CONFIG, "./pyproject.toml"),
        (["analyze", "in.json", "--no-config", "--report", "-"], ANALYZE_FILE, "--report '-'"),
    ],
    ids=[
        "input-output",
        "output-report",
        "input-state",
        "analyze-pyproject",
        "did-input-output",
        "duration-pyproject",
        "report-stdout-without-output",
    ],
)
def test_a_path_clash_is_a_usage_error(args, files, message):
    """Two flags naming the same file is an invocation error: exit 2, nothing written."""
    _assert_refusal(_run(args, files=files), 2, message)


@pytest.mark.parametrize(
    "args", [["analyze", "in.json"], DURATION, POWER], ids=["analyze", "duration", "power"]
)
@pytest.mark.parametrize(
    ("config", "message"),
    [
        ("[tool.ablift\n", "could not parse it"),
        ('[tool.ablift]\nmethod = "fixed"\nalpha = "x"\n', "alpha must be"),
        ("[tool.ablift]\nbogus = 1\n", "unknown key"),
    ],
    ids=["unparseable", "wrong-type", "unknown-key"],
)
def test_a_malformed_config_is_a_value_error(args, config, message):
    """A broken ``[tool.ablift]`` table exits 1 and names the fix; it never half-runs."""
    result = _run(args, files={**ANALYZE_FILE, "pyproject.toml": config})
    _assert_refusal(result, 1, message)
    assert "--no-config" in result.stderr


SEQUENTIAL_LOOK = [
    "analyze",
    "in.json",
    "--no-config",
    "--method",
    "sequential",
    "--state",
    "state.json",
]


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ("{not json", "not valid JSON"),
        ("[]", "must hold a JSON object"),
    ],
    ids=["corrupt", "not-an-object"],
)
def test_an_unusable_state_file_is_a_value_error(state, message):
    _assert_refusal(_run(SEQUENTIAL_LOOK, files={**ANALYZE_FILE, "state.json": state}), 1, message)


def test_a_look_that_does_not_continue_the_state_is_a_value_error():
    """Shrinking cumulative counts against the recorded look exits 1 with stdout empty."""
    smaller = {
        **ANALYZE,
        "variants": [
            {"name": "control", "is_control": True, "visitors": 500, "conversions": 20},
            {"name": "treatment", "is_control": False, "visitors": 500, "conversions": 23},
        ],
    }
    runner = CliRunner()
    with runner.isolated_filesystem():
        with open("in.json", "w", encoding="utf-8") as fh:
            json.dump(ANALYZE, fh)
        _assert_contract(runner.invoke(cli, SEQUENTIAL_LOOK))
        with open("in.json", "w", encoding="utf-8") as fh:
            json.dump(smaller, fh)
        _assert_refusal(runner.invoke(cli, SEQUENTIAL_LOOK), 1, "does not continue")


IMBALANCED = {
    **ANALYZE,
    "variants": [
        {"name": "control", "is_control": True, "visitors": 1000, "conversions": 40},
        {"name": "treatment", "is_control": False, "visitors": 1500, "conversions": 46},
    ],
}


def test_validate_only_risk_flags_still_exit_zero():
    """A validation pass that raises a data-quality flag reports it in JSON, exit 0."""
    payload = _assert_contract(
        _run(["analyze", "--no-config", "-", "--validate-only"], stdin=json.dumps(IMBALANCED))
    )
    assert payload["valid"] is True
    assert "srm_detected" in payload["risk_flags"]


def test_failed_aa_check_still_exits_zero():
    payload = _assert_contract(
        _run(["analyze", "--no-config", "-", "--aa"], stdin=json.dumps(IMBALANCED))
    )
    assert payload["aa_check"]["passed"] is False
    assert "aa_validation_failed" in payload["risk_flags"]


def test_report_to_stdout_with_output_file_is_the_one_non_json_success():
    """``--report - --output FILE`` prints Markdown to stdout and the JSON to the file."""
    runner = CliRunner()
    with runner.isolated_filesystem():
        with open("in.json", "w", encoding="utf-8") as fh:
            json.dump(ANALYZE, fh)
        result = runner.invoke(
            cli, ["analyze", "in.json", "--no-config", "--report", "-", "--output", "out.json"]
        )
        assert result.exit_code == 0, result.output
        assert result.stdout.startswith("# ")
        assert ANSI not in result.stdout
        with open("out.json", encoding="utf-8") as fh:
            assert json.load(fh)["method"] == "fixed"


def _stripped_env():
    """PATH plus what Windows needs to start Python; no HOME, config, proxy or colour vars."""
    keep = ("PATH", "SYSTEMROOT", "SystemRoot")
    return {k: v for k, v in os.environ.items() if k in keep}


@pytest.mark.parametrize(
    "args",
    [["schema", "--all"], ["doctor"]] + [[command, "--help"] for command in COMMANDS],
    ids=lambda args: " ".join(args),
)
def test_discovery_works_offline_in_an_empty_directory(args, tmp_path):
    """Schemas, doctor and help need no config, HOME or network (``-I`` ignores cwd and PYTHON* vars)."""
    proc = subprocess.run(
        [sys.executable, "-I", "-m", "ablift.cli", *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        cwd=tmp_path,
        env=_stripped_env(),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    if args[-1] == "--help":
        assert "Usage:" in proc.stdout
    else:
        assert isinstance(json.loads(proc.stdout), dict)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="pty is POSIX-only")
@pytest.mark.parametrize(
    ("args", "exit_code"),
    [
        (["srm", "--visitors", "1000,1500"], 0),
        (["srm", "--help"], 0),
        (["srm", "--visitors", "x"], 1),
        (["analyze", "--bogus"], 2),
    ],
    ids=["success", "help", "exit-1", "exit-2"],
)
def test_no_ansi_on_a_tty_with_no_color_and_clicolor(args, exit_code):
    """Even attached to a terminal, ``NO_COLOR=1 CLICOLOR=0`` keeps every path uncoloured."""
    import pty
    import select
    import time

    primary, secondary = pty.openpty()
    env = {**os.environ, "NO_COLOR": "1", "CLICOLOR": "0"}
    proc = subprocess.Popen(
        [sys.executable, "-m", "ablift.cli", *args],
        stdin=subprocess.DEVNULL,
        stdout=secondary,
        stderr=secondary,
        env=env,
    )
    # Drain the primary while the child runs: macOS pty buffers are smaller than
    # `--help`, and macOS drops unread output once every secondary fd closes, so
    # this process keeps `secondary` open until the final drain (#427).
    output = b""
    deadline = time.monotonic() + 30
    try:
        while True:
            exited = proc.poll() is not None
            while select.select([primary], [], [], 0.05)[0]:
                output += os.read(primary, 65536)
            if exited or time.monotonic() > deadline:
                break
    finally:
        if proc.poll() is None:
            proc.kill()
        os.close(secondary)
        os.close(primary)
    assert proc.wait() == exit_code, output
    assert output.strip()
    assert ANSI.encode() not in output

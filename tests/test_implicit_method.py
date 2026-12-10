"""`analyze` needs a method from --method, the input JSON or [tool.ablift]; it never picks one."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from click.testing import CliRunner

from ablift.cli import cli
from ablift.cli_config import example_payload

CSV = "variant,visitors,conversions\ncontrol,30000,1200\ntreatment,30000,1410\n"
METHODS = ("bayesian", "sequential", "group-sequential", "fixed")
SOURCES = ("--method", '"method"', "[tool.ablift]")


def _run(args: list[str], stdin: str | None = None):
    return CliRunner().invoke(cli, ["analyze", *args], input=stdin)


def _assert_missing_method(res) -> None:
    assert res.exit_code == 2, res.output
    assert res.stdout == ""
    for word in (*METHODS, *SOURCES):
        assert word in res.stderr, word


def _no_method_json() -> str:
    return json.dumps({k: v for k, v in example_payload().items() if k != "method"})


def test_table_without_method_exits_2() -> None:
    _assert_missing_method(_run(["-", "--no-config"], CSV))


def test_json_without_method_exits_2() -> None:
    _assert_missing_method(_run(["-", "--no-config"], _no_method_json()))


def test_table_file_without_method_exits_2_before_reading_it(tmp_path: Path) -> None:
    # The file does not parse as a table, so the method error proves it was never read.
    bad = tmp_path / "data.csv"
    bad.write_text("not,a\nvalid", encoding="utf-8")
    _assert_missing_method(_run([str(bad), "--no-config"]))


def test_state_without_method_exits_2_and_writes_no_state(tmp_path: Path) -> None:
    state = tmp_path / "exp.state.json"
    _assert_missing_method(_run(["-", "--no-config", "--state", str(state)], CSV))
    assert not state.exists()


@pytest.mark.parametrize("value", ["", False, "bogus"])
def test_a_json_method_that_is_not_a_method_is_a_value_error(value: object) -> None:
    payload = {**json.loads(_no_method_json()), "method": value}
    res = _run(["-", "--no-config"], json.dumps(payload))
    assert res.exit_code == 1, res.output
    assert "method must be one of" in res.stderr


@pytest.mark.parametrize("where", ["flag", "json", "config"])
@pytest.mark.parametrize("method", ["bayesian", "fixed", "sequential"])
def test_a_method_from_any_source_runs(
    where: str, method: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    args = ["-"]
    payload = json.loads(_no_method_json())
    if where == "flag":
        args += ["--method", method]
    elif where == "json":
        payload["method"] = method
    else:
        (tmp_path / "pyproject.toml").write_text(
            f'[tool.ablift]\nmethod = "{method}"\n', encoding="utf-8"
        )
    res = _run(args, json.dumps(payload))
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["method"] == method


def test_tests_parse_json_from_stdout_not_mixed_output() -> None:
    # CliRunner's `output` mixes in stderr, where warnings go, so JSON parsed from it breaks
    # as soon as a run warns.
    offenders = [
        f"{path.name}:{i}"
        for path in sorted(Path(__file__).parent.glob("test_*.py"))
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"json\.loads\(\w+\.output\)", line)
    ]
    assert offenders == [], "parse CLI JSON from result.stdout: " + ", ".join(offenders)

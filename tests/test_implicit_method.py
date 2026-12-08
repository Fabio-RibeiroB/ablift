"""`analyze` warns on stderr when it falls back to bayesian without a chosen method."""

from __future__ import annotations

import json
import re
from pathlib import Path

from click.testing import CliRunner

from ablift.cli import IMPLICIT_METHOD_WARNING, cli
from ablift.cli_config import example_payload

CSV = "variant,visitors,conversions\ncontrol,30000,1200\ntreatment,30000,1410\n"


def _stderr(args: list[str], stdin: str | None = None) -> str:
    res = CliRunner().invoke(cli, ["analyze", *args], input=stdin)
    assert res.exit_code == 0, res.output
    return res.stderr


def test_table_without_method_warns() -> None:
    assert IMPLICIT_METHOD_WARNING in _stderr(["-", "--no-config"], CSV)


def test_json_without_method_warns() -> None:
    payload = {k: v for k, v in example_payload().items() if k != "method"}
    assert IMPLICIT_METHOD_WARNING in _stderr(["-", "--no-config"], json.dumps(payload))


def test_flag_or_json_method_is_quiet() -> None:
    assert IMPLICIT_METHOD_WARNING not in _stderr(["-", "--no-config", "--method", "fixed"], CSV)
    assert IMPLICIT_METHOD_WARNING not in _stderr(
        ["-", "--no-config"], json.dumps(example_payload())
    )


def test_tests_parse_json_from_stdout_not_mixed_output() -> None:
    # CliRunner's `output` mixes in stderr, where warnings such as IMPLICIT_METHOD_WARNING go,
    # so JSON parsed from it breaks as soon as a run warns.
    offenders = [
        f"{path.name}:{i}"
        for path in sorted(Path(__file__).parent.glob("test_*.py"))
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"json\.loads\(\w+\.output\)", line)
    ]
    assert offenders == [], "parse CLI JSON from result.stdout: " + ", ".join(offenders)

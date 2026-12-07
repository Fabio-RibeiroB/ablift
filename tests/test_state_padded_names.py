"""Ledgers written by ablift 0.8.0, which kept padded variant names, still continue (#264)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from ablift.cli import cli

METHODS = {
    "sequential": ["--method", "sequential"],
    "group-sequential": ["--method", "group-sequential", "--max-n-total", "20000"],
    "bayesian": ["--method", "bayesian", "--samples", "2000", "--random-seed", "1"],
}


def look(tmp_path: Path, method: str, n: int, *extra: str) -> Result:
    data = tmp_path / "look.json"
    variants = [
        {"name": " control", "is_control": True, "visitors": n, "conversions": n // 10},
        {"name": " B ", "visitors": n, "conversions": n // 8},
    ]
    data.write_text(json.dumps({"experiment_name": "c", "variants": variants}), encoding="utf-8")
    args = ["analyze", str(data), "--no-config", "--state", str(tmp_path / "s.json")]
    return CliRunner().invoke(cli, [*args, *METHODS[method], *extra])


def pad(node: object) -> object:
    """Put the 0.8.0 padding back on every variant name, key or value."""
    names: dict[object, str] = {"control": " control", "B": " B "}
    if isinstance(node, dict):
        return {names.get(k, k): pad(v) for k, v in node.items()}
    if isinstance(node, list):
        return [pad(v) for v in node]
    return names.get(node, node) if isinstance(node, str) else node


@pytest.mark.parametrize("method", list(METHODS))
def test_a_ledger_with_padded_names_takes_its_next_look(tmp_path: Path, method: str) -> None:
    state = tmp_path / "s.json"
    first = look(tmp_path, method, 1000)
    assert first.exit_code == 0, first.output
    state.write_text(json.dumps(pad(json.loads(state.read_text("utf-8")))), encoding="utf-8")
    result = look(tmp_path, method, 2000)
    assert result.exit_code == 0, result.output
    ledger = json.loads(state.read_text(encoding="utf-8"))
    assert [row.get("forced", False) for row in ledger["looks"]] == [False, False]
    for row in ledger["looks"]:
        assert sorted(row.get("arms", row.get("visitors"))) == ["B", "control"]
    if method != "bayesian":
        assert (ledger["control_variant"], ledger["treatments"]) == ("control", ["B"])
    if method == "sequential":
        assert list(ledger["sequential_tau"]) == ["B"]


def test_the_count_check_still_applies_to_a_padded_ledger(tmp_path: Path) -> None:
    state = tmp_path / "s.json"
    assert look(tmp_path, "sequential", 2000).exit_code == 0
    state.write_text(json.dumps(pad(json.loads(state.read_text("utf-8")))), encoding="utf-8")
    result = look(tmp_path, "sequential", 1000)
    assert result.exit_code == 1, result.output
    assert "visitors for B decreased from 2000 to 1000" in result.output

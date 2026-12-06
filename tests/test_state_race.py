"""Two overlapping runs on one --state file never both succeed while one look is lost (#250)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

import ablift.engine as engine
from ablift.cli import cli

LOOKS = Path(__file__).resolve().parents[1] / "examples" / "sequential_looks"
METHODS = {
    "sequential": ["--method", "sequential"],
    "group-sequential": ["--method", "group-sequential", "--max-n-total", "200000"],
    "bayesian": ["--method", "bayesian", "--samples", "2000", "--random-seed", "1"],
}


def look(day: int, method: str, state: Path, *extra: str) -> Result:
    args = ["analyze", str(LOOKS / f"day{day}.csv"), *METHODS[method]]
    args += ["--experiment-name", "c", "--state", str(state), *extra]
    return CliRunner().invoke(cli, args)


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("first_look", [False, True])
def test_a_run_whose_state_changed_mid_run_fails_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str, first_look: bool
) -> None:
    state = tmp_path / "state.json"
    output, report = tmp_path / "out.json", tmp_path / "report.md"
    if not first_look:
        assert look(1, method, state).exit_code == 0
    real_analyze = engine.analyze

    def analyze_while_another_run_records(*args, **kwargs):
        monkeypatch.setattr(engine, "analyze", real_analyze)
        overlapping = look(2, method, state)
        assert overlapping.exit_code == 0, overlapping.output
        return real_analyze(*args, **kwargs)

    monkeypatch.setattr(engine, "analyze", analyze_while_another_run_records)
    slow = look(3, method, state, "--output", str(output), "--report", str(report))

    assert slow.exit_code == 1, slow.output
    assert f"State file {state} changed during this run" in slow.output
    assert "nothing was written. Re-run this look." in slow.output
    assert not output.exists() and not report.exists()
    ledger = json.loads(state.read_text(encoding="utf-8"))
    assert len(ledger["looks"]) == (1 if first_look else 2)
    assert list(tmp_path.glob(".*.tmp")) == []


@pytest.mark.parametrize("method", list(METHODS))
def test_sequential_runs_on_one_state_file_still_record_every_look(
    tmp_path: Path, method: str
) -> None:
    state = tmp_path / "state.json"
    for day in (1, 2, 3):
        assert look(day, method, state).exit_code == 0
    assert len(json.loads(state.read_text(encoding="utf-8"))["looks"]) == 3

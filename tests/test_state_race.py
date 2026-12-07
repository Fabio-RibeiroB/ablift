"""Two overlapping runs on one --state file never both succeed while one look is lost (#250)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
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


# A child process that runs one look but parks after the analysis, once the state file is read,
# until the test releases it: two of them are then two real processes racing for the write.
PARKED_LOOK = """
import sys, time
from pathlib import Path
import ablift.engine as engine
from ablift.cli import cli

ready, go = Path(sys.argv[1]), Path(sys.argv[2])
real_analyze = engine.analyze

def parked(*args, **kwargs):
    result = real_analyze(*args, **kwargs)
    ready.touch()
    deadline = time.monotonic() + 60
    while not go.exists() and time.monotonic() < deadline:
        time.sleep(0.005)
    return result

engine.analyze = parked
cli.main(sys.argv[3:], prog_name="ablift")
"""


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("first_look", [False, True])
def test_two_processes_released_together_record_exactly_one_look(
    tmp_path: Path, method: str, first_look: bool
) -> None:
    state = tmp_path / "state.json"
    if not first_look:
        assert look(1, method, state).exit_code == 0
    go = tmp_path / "go"
    runs = []
    for name in ("a", "b"):
        ready, output = tmp_path / f"{name}.ready", tmp_path / f"{name}.out.json"
        args = ["analyze", str(LOOKS / "day2.csv"), *METHODS[method], "--experiment-name", "c"]
        args += ["--state", str(state), "--output", str(output)]
        proc = subprocess.Popen(
            [sys.executable, "-c", PARKED_LOOK, str(ready), str(go), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        runs.append((proc, ready, output))
    deadline = time.monotonic() + 60
    while not all(ready.exists() for _, ready, _ in runs) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert all(ready.exists() for _, ready, _ in runs), "a look never reached its write"
    go.touch()
    results = [(proc.communicate(timeout=60), proc.returncode, output) for proc, _, output in runs]

    assert sorted(code for _, code, _ in results) == [0, 1], results
    (_, loser_err), _, loser_output = next(r for r in results if r[1] == 1)
    assert f"State file {state} changed during this run" in loser_err
    assert not loser_output.exists()
    ledger = json.loads(state.read_text(encoding="utf-8"))
    assert len(ledger["looks"]) == (1 if first_look else 2)


def test_the_lock_sits_beside_the_file_a_symlinked_state_path_writes(tmp_path: Path) -> None:
    # Runs that reach one state file through a symlink and through its real path must share a
    # lock, so the lock follows the link to the file that is actually replaced.
    real_dir, link_dir = tmp_path / "real", tmp_path / "link"
    real_dir.mkdir()
    link_dir.mkdir()
    (link_dir / "s.json").symlink_to(real_dir / "state.json")
    assert look(1, "sequential", real_dir / "state.json").exit_code == 0
    assert look(2, "sequential", link_dir / "s.json").exit_code == 0
    assert (real_dir / ".state.json.lock").exists()
    assert not (link_dir / ".s.json.lock").exists()

"""--output and --report replace files atomically: a failed write never damages an existing file."""

from __future__ import annotations

import builtins
import errno
import json
import os
import stat
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

import ablift.cli as cli_module
from ablift.cli import cli

CHECKOUT = str(Path(__file__).resolve().parents[1] / "examples" / "checkout_test.csv")
POWER = ["power", "--method", "fixed", "--baseline-rate", "0.04", "--n-per-variant", "20000"]
POWER += ["--relative-mde", "0.05"]
ANALYZE = ["analyze", "--input", CHECKOUT, "--samples", "2000"]
GEO = str(Path(CHECKOUT).with_name("geo_panel.csv"))
DID = ["did", GEO, "--columns", "unit=region,period=week,outcome=sales,treated=live"]
OLD = b'{"old": "result"}\n'
DEV_FULL = Path("/dev/full")
needs_dev_full = pytest.mark.skipif(not DEV_FULL.exists(), reason="no /dev/full on this platform")
not_root = pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root ignores directory permissions"
)


def invoke(args: list[str]) -> Result:
    return CliRunner().invoke(cli, args)


def assert_write_error(result: Result, path: Path | str, reason: str) -> None:
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert f"Error: Could not write {path}: {reason}" in result.output


def existing(path: Path, content: bytes = OLD) -> Path:
    path.write_bytes(content)
    return path


class _FullDisk:
    """A text file that accepts the first half of a write, then fails like a full disk."""

    def __init__(self, real):
        self._real = real

    def write(self, text: str) -> int:
        self._real.write(text[: len(text) // 2])
        self._real.flush()
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self._real.close()


@pytest.fixture
def full_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every file ablift.cli opens for writing runs out of space halfway through."""

    def fake_open(file, mode="r", *args, **kwargs):
        handle = builtins.open(file, mode, *args, **kwargs)  # noqa: SIM115
        return _FullDisk(handle) if any(flag in mode for flag in "wxa") else handle

    monkeypatch.setattr(cli_module, "open", fake_open, raising=False)


def test_write_failing_midway_leaves_existing_file_byte_identical(
    tmp_path: Path, full_disk: None
) -> None:
    target = existing(tmp_path / "out.json")
    result = invoke([*POWER, "--output", str(target)])
    assert_write_error(result, target, "No space left on device")
    assert target.read_bytes() == OLD
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json"]


@pytest.mark.parametrize("command", [ANALYZE, DID], ids=["analyze", "did"])
def test_report_failure_leaves_existing_output_unchanged(
    tmp_path: Path, command: list[str]
) -> None:
    output = existing(tmp_path / "out.json")
    blocker = existing(tmp_path / "not-a-directory", b"")
    report = blocker / "report.md"
    result = invoke([*command, "--output", str(output), "--report", str(report)])
    assert_write_error(result, report, f"{blocker} is not a directory")
    assert output.read_bytes() == OLD
    assert sorted(p.name for p in tmp_path.iterdir()) == ["not-a-directory", "out.json"]


@pytest.mark.parametrize("command", [ANALYZE, DID], ids=["analyze", "did"])
def test_output_failure_leaves_existing_report_unchanged(
    tmp_path: Path, full_disk: None, command: list[str]
) -> None:
    output = existing(tmp_path / "out.json")
    report = existing(tmp_path / "report.md", b"# old report\n")
    result = invoke([*command, "--output", str(output), "--report", str(report)])
    assert result.exit_code == 1, result.output
    assert output.read_bytes() == OLD
    assert report.read_bytes() == b"# old report\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json", "report.md"]


def test_successful_writes_leave_no_temp_files(tmp_path: Path) -> None:
    output = existing(tmp_path / "out.json")
    report = tmp_path / "nested" / "report.md"
    result = invoke([*ANALYZE, "--output", str(output), "--report", str(report)])
    assert result.exit_code == 0, result.output
    assert "comparisons" in json.loads(output.read_text())
    assert report.read_text().startswith("#")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["nested", "out.json"]
    assert [p.name for p in report.parent.iterdir()] == ["report.md"]


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows has no POSIX mode bits; chmod only sets read-only"
)
def test_existing_file_keeps_its_permissions(tmp_path: Path) -> None:
    target = existing(tmp_path / "out.json")
    target.chmod(0o640)
    assert invoke([*POWER, "--output", str(target)]).exit_code == 0
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert target.read_bytes() != OLD


def test_new_file_gets_the_same_mode_as_a_plain_open(tmp_path: Path) -> None:
    reference = tmp_path / "reference"
    reference.write_text("")
    target = tmp_path / "out.json"
    assert invoke([*POWER, "--output", str(target)]).exit_code == 0
    assert stat.S_IMODE(target.stat().st_mode) == stat.S_IMODE(reference.stat().st_mode)


def test_symlinked_output_writes_through_the_link(tmp_path: Path) -> None:
    real = existing(tmp_path / "real.json")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    assert invoke([*POWER, "--output", str(link)]).exit_code == 0
    assert link.is_symlink()
    assert real.read_bytes() != OLD


@not_root
def test_writable_file_in_read_only_directory_is_still_written(tmp_path: Path) -> None:
    # Atomic replacement needs a temp file beside the target; when the directory forbids that,
    # a file the user may write is still written in place, as before.
    folder = tmp_path / "read-only"
    folder.mkdir()
    target = existing(folder / "out.json")
    folder.chmod(0o500)
    try:
        result = invoke([*POWER, "--output", str(target)])
    finally:
        folder.chmod(0o700)
    assert result.exit_code == 0, result.output
    assert target.read_bytes() != OLD


def test_stdout_output_is_unchanged() -> None:
    result = invoke([*POWER, "--output", "-"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)


@needs_dev_full
def test_dev_full_is_a_clean_error_and_stays_a_device() -> None:
    result = invoke([*POWER, "--output", str(DEV_FULL)])
    assert_write_error(result, DEV_FULL, "No space left on device")
    assert stat.S_ISCHR(DEV_FULL.stat().st_mode)


@needs_dev_full
def test_report_to_dev_full_leaves_existing_output_unchanged(tmp_path: Path) -> None:
    output = existing(tmp_path / "out.json")
    result = invoke([*ANALYZE, "--output", str(output), "--report", str(DEV_FULL)])
    assert_write_error(result, DEV_FULL, "No space left on device")
    assert output.read_bytes() == OLD
    assert stat.S_ISCHR(DEV_FULL.stat().st_mode)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.json"]


def _clash_cases(tmp: Path) -> list[tuple[list[str], Path, str]]:
    """(args, file that must survive, flag named in the error) for each command."""
    data = tmp / "in.csv"
    data.write_bytes(Path(CHECKOUT).read_bytes())
    panel = tmp / "panel.csv"
    panel.write_bytes(Path(GEO).read_bytes())
    visits = tmp / "visits.json"
    visits.write_text('{"visitors": [100, 100]}')
    project = tmp / "pyproject.toml"
    project.write_text("[tool.ablift]\n")
    cols = "unit=region,period=week,outcome=sales,treated=live"
    analyze = ["analyze", str(data), "--method", "fixed"]
    return [
        ([*analyze, "--output", str(data)], data, "--output"),
        ([*analyze, "--report", str(data)], data, "--report"),
        ([*analyze, "--validate-only", "--output", str(data)], data, "--output"),
        ([*analyze, "--output", "pyproject.toml"], project, "pyproject.toml"),
        (
            [*analyze, "--output", str(tmp / "r.json"), "--report", str(tmp / "r.json")],
            data,
            "--report",
        ),
        (["did", str(panel), "--columns", cols, "--output", str(panel)], panel, "--output"),
        (["did", str(panel), "--columns", cols, "--report", str(panel)], panel, "--report"),
        (["srm", "--input", str(visits), "--output", str(visits)], visits, "--output"),
        ([*POWER, "--output", "pyproject.toml"], project, "pyproject.toml"),
        (["duration", "--input", str(visits), "--output", str(visits)], visits, "--output"),
        (["analyze", str(data), "--method", "sequential", "--state", str(data)], data, "--state"),
    ]


def test_output_paths_that_clash_with_an_input_or_each_other_exit_2(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for args, keep, flag in _clash_cases(tmp_path):
        before = keep.read_bytes()
        result = invoke(args)
        assert result.exit_code == 2, (args, result.output)
        assert flag in result.output and "must be different files" in result.output, result.output
        assert keep.read_bytes() == before, args
    assert not (tmp_path / "r.json").exists()


@pytest.mark.parametrize("make_link", [os.symlink, os.link], ids=["symlink", "hardlink"])
def test_linked_output_to_the_input_exits_2(tmp_path, make_link):
    data = tmp_path / "in.csv"
    data.write_bytes(Path(CHECKOUT).read_bytes())
    link = tmp_path / "link.json"
    make_link(data, link)
    result = invoke(
        ["analyze", str(data), "--method", "fixed", "--no-config", "--output", str(link)]
    )
    assert result.exit_code == 2, result.output
    assert data.read_bytes() == Path(CHECKOUT).read_bytes()


def test_dev_null_output_is_not_a_clash(tmp_path):
    result = invoke([*ANALYZE, "--output", os.devnull, "--report", os.devnull])
    assert result.exit_code == 0, result.output

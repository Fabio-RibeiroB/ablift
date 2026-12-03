"""Corrupt or malformed .xlsx/.xlsm input fails cleanly: exit 1, ``Error:``, never a traceback."""

from __future__ import annotations

import zipfile
from collections.abc import Callable
from pathlib import Path

import openpyxl
import pytest
from click.testing import CliRunner, Result

from ablift.cli import cli
from ablift.connectors import read_table

SHEET_XML = "xl/worksheets/sheet1.xml"


def invoke(args: list[str]) -> Result:
    return CliRunner().invoke(cli, args)


def save_workbook(path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.append(["variant", "visitors", "conversions"])
    ws.append(["control", 1000, 50])
    ws.append(["treatment", 1000, 60])
    wb.save(path)


def rewrite_member(path: Path, member: str, edit: Callable[[bytes], bytes]) -> None:
    """Replace one archive member of the workbook at ``path`` with ``edit(content)``."""
    with zipfile.ZipFile(path) as source:
        members = {name: source.read(name) for name in source.namelist()}
    members[member] = edit(members[member])
    with zipfile.ZipFile(path, "w") as target:
        for name, content in members.items():
            target.writestr(name, content)


def random_bytes(path: Path) -> None:
    path.write_bytes(bytes(range(256)) * 4)


def empty_file(path: Path) -> None:
    path.write_bytes(b"")


def truncated_archive(path: Path) -> None:
    save_workbook(path)
    path.write_bytes(path.read_bytes()[:200])


def unrelated_zip(path: Path) -> None:
    """A valid zip with no Excel parts: openpyxl raises ``KeyError``."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("hello.txt", "hi")


def no_workbook_part(path: Path) -> None:
    """A package that declares no workbook: openpyxl raises ``OSError``."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>',
        )


def truncated_sheet_xml(path: Path) -> None:
    """The workbook opens; the damage shows only once the rows are read."""
    save_workbook(path)
    rewrite_member(path, SHEET_XML, lambda xml: xml[: xml.index(b"</sheetData>") - 10])


def malformed_workbook_xml(path: Path) -> None:
    save_workbook(path)
    rewrite_member(path, "xl/workbook.xml", lambda xml: b"<workbook")


def corrupt_compressed_data(path: Path) -> None:
    """The zip directory is intact but a member's deflate stream is garbage (``zlib.error``)."""
    save_workbook(path)
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("[Content_Types].xml")
    data = bytearray(path.read_bytes())
    start = info.header_offset + 30 + len(info.filename)
    data[start : start + 8] = b"\xff" * 8
    path.write_bytes(bytes(data))


CORRUPTIONS = [
    random_bytes,
    empty_file,
    truncated_archive,
    unrelated_zip,
    no_workbook_part,
    truncated_sheet_xml,
    malformed_workbook_xml,
    corrupt_compressed_data,
]
COMMANDS = [["analyze"], ["analyze", "--validate-only"], ["did"], ["duration", "--input"]]


@pytest.mark.parametrize("command", COMMANDS, ids=["analyze", "validate-only", "did", "duration"])
@pytest.mark.parametrize("corrupt", CORRUPTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize("suffix", [".xlsx", ".xlsm"])
def test_corrupt_workbook_is_a_clean_error(
    tmp_path: Path, suffix: str, corrupt: Callable[[Path], None], command: list[str]
) -> None:
    path = tmp_path / f"bad{suffix}"
    corrupt(path)

    result = invoke([*command, str(path)])

    assert result.exit_code == 1, result.output
    # Click raised SystemExit itself: no exception escaped from ablift.
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.stderr.startswith("Error: ")
    assert f"Could not read Excel workbook '{path}': " in result.stderr
    assert "Traceback" not in result.output


def test_unopenable_path_stays_an_os_error(tmp_path: Path) -> None:
    # As for CSV: a path problem is not reported as a corrupt workbook.
    with pytest.raises(FileNotFoundError):
        read_table(str(tmp_path / "missing.xlsx"))
    directory = tmp_path / "folder.xlsx"
    directory.mkdir()
    with pytest.raises(OSError):
        read_table(str(directory))


def test_missing_workbook_matches_missing_csv(tmp_path: Path) -> None:
    for command, code in (("analyze", 2), ("did", 1)):
        for name in ("missing.csv", "missing.xlsx"):
            result = invoke([command, str(tmp_path / name)])
            assert result.exit_code == code, result.output
            assert "Could not read Excel workbook" not in result.output


def test_out_of_memory_is_not_reported_as_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def exhausted(*args: object, **kwargs: object) -> None:
        raise MemoryError

    monkeypatch.setattr(openpyxl, "load_workbook", exhausted)
    path = tmp_path / "big.xlsx"
    save_workbook(path)

    result = invoke(["analyze", str(path)])

    assert result.exit_code == 1, result.output
    assert "Ran out of memory" in result.output


@pytest.mark.parametrize("sheet", [None, "nope"], ids=["read", "unknown-sheet"])
def test_workbook_is_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sheet: str | None
) -> None:
    closed: list[bool] = []
    load = openpyxl.load_workbook

    def spying_load(*args, **kwargs):
        wb = load(*args, **kwargs)
        close = wb.close

        def spy() -> None:
            closed.append(True)
            close()

        wb.close = spy
        return wb

    monkeypatch.setattr(openpyxl, "load_workbook", spying_load)
    path = tmp_path / "good.xlsx"
    save_workbook(path)

    if sheet is None:
        assert len(read_table(str(path))) == 2
    else:
        with pytest.raises(ValueError, match="Sheet 'nope' not found"):
            read_table(str(path), sheet=sheet)

    assert closed == [True]

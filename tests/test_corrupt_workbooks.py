"""Corrupt or malformed .xlsx/.xlsm input fails cleanly: exit 1, ``Error:``, never a traceback."""

from __future__ import annotations

import zipfile
from collections.abc import Callable, Sequence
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


def corrupt_compressed_data(path: Path) -> None:
    """The zip directory is intact but a member's deflate stream is garbage (``zlib.error``)."""
    save_workbook(path)
    with zipfile.ZipFile(path) as archive:
        info = archive.getinfo("[Content_Types].xml")
    data = bytearray(path.read_bytes())
    start = info.header_offset + 30 + len(info.filename)
    data[start : start + 8] = b"\xff" * 8
    path.write_bytes(bytes(data))


def password_protected(path: Path) -> None:
    """Excel encrypts a password-protected workbook into an OLE2 compound file, not a zip."""
    path.write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(504))


def csv_text(path: Path) -> None:
    path.write_text("variant,visitors,conversions\ncontrol,1000,50\n", encoding="utf-8")


DAMAGED = "Could not read Excel workbook '{path}': "


@pytest.mark.parametrize(
    ("command", "corrupt", "suffix", "message"),
    [
        pytest.param(
            ["analyze", "--method", "bayesian"],
            random_bytes,
            ".xlsx",
            "This file is not an Excel workbook",
            id="analyze-random-bytes",
        ),
        pytest.param(
            ["analyze", "--method", "bayesian"],
            unrelated_zip,
            ".xlsm",
            "zip archive but not an Excel workbook",
            id="analyze-unrelated-zip",
        ),
        pytest.param(
            ["analyze", "--method", "bayesian"],
            password_protected,
            ".xlsx",
            "password-protected workbook",
            id="analyze-password-protected",
        ),
        pytest.param(
            ["analyze", "--method", "bayesian"],
            csv_text,
            ".xlsx",
            "If it is CSV, rename it to .csv",
            id="csv",
        ),
        pytest.param(
            ["analyze", "--method", "bayesian"],
            no_workbook_part,
            ".xlsx",
            DAMAGED,
            id="analyze-no-workbook",
        ),
        pytest.param(
            ["analyze", "--method", "bayesian"],
            truncated_sheet_xml,
            ".xlsx",
            DAMAGED,
            id="analyze-truncated-sheet",
        ),
        pytest.param(
            ["analyze", "--method", "bayesian"],
            corrupt_compressed_data,
            ".xlsx",
            DAMAGED,
            id="analyze-bad-deflate",
        ),
        pytest.param(["did"], truncated_sheet_xml, ".xlsm", DAMAGED, id="did-truncated-sheet"),
        pytest.param(
            ["duration", "--input"],
            random_bytes,
            ".xlsx",
            "not an Excel workbook",
            id="duration-random-bytes",
        ),
    ],
)
def test_corrupt_workbook_is_a_clean_error(
    tmp_path: Path,
    command: list[str],
    corrupt: Callable[[Path], None],
    suffix: str,
    message: str,
) -> None:
    path = tmp_path / f"bad{suffix}"
    corrupt(path)

    result = invoke([*command, str(path)])

    assert result.exit_code == 1, result.output
    # Click raised SystemExit itself: no exception escaped from ablift.
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.stderr.startswith("Error: ")
    assert message.format(path=path) in result.stderr
    assert "Traceback" not in result.output


HEADER = ["variant", "visitors", "conversions"]
ROWS = [["control", 1000, 50], ["treatment", 1000, 60]]


def write_sheet(path: Path, rows: Sequence[Sequence[object]], merge: str | None = None) -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    for row in rows:
        ws.append(row)
    if merge is not None:
        ws.merge_cells(merge)
    wb.save(path)
    return path


@pytest.mark.parametrize(
    ("rows", "merge", "message"),
    [
        pytest.param(
            [["Checkout test export"], [], HEADER, *ROWS],
            None,
            "Cell B3 holds 'visitors', but column B has no header in row 1. Headers must be on "
            "row 1, one per column: delete any title rows above them",
            id="title-above-header",
        ),
        pytest.param(
            [[], HEADER, *ROWS],
            None,
            "Row 1 of the sheet is empty, but the headers must be on row 1 (the first row with "
            "data is row 2). Delete the empty rows above the headers.",
            id="blank-first-row",
        ),
        pytest.param(
            [
                ["variant", "visitors", "revenue", None, "is_control"],
                ["control", 1000, 4000.0, 90000.0, True],
                ["treatment", 1000, 4100.0, 91000.0, False],
            ],
            "C1:D1",
            "Cell D2 holds 90000, but column D has no header in row 1",
            id="header-merged-over-two-columns",
        ),
        pytest.param(
            [HEADER, *ROWS, [], [None, None, None, "Total: 2000"]],
            None,
            "Cell D5 holds 'Total: 2000', but column D has no header in row 1",
            id="stray-cell-right-of-table",
        ),
        pytest.param(
            [HEADER, *ROWS, ["Notes: exported 2026-12-01"]],
            None,
            "Row 4 has a blank 'visitors' cell: fill in a whole number, or delete the row if it "
            "is a note or total.",
            id="stray-note-row",
        ),
        pytest.param(
            [["visitors", "conversions", "variant"], [1000, 50, "control"], [1000, 60, "b"]],
            None,
            "The first column, 'visitors', holds only numbers but is read as the variant names. "
            "Columns without --columns are read by position",
            id="reordered-columns",
        ),
        pytest.param(
            [HEADER, ["control", 1000, 50], [None, 1000, 55], ["treatment", 1000, 60]],
            "A2:A3",
            "Row 3 has data but its variant cell (column 'variant') is empty. Fill in the variant "
            "name, or delete the row. Rows are numbered as in a spreadsheet, with the header as "
            "row 1. If the name is in a merged cell, unmerge it",
            id="merged-variant-names",
        ),
    ],
)
def test_sheet_layout_errors_name_the_cell_and_the_fix(
    tmp_path: Path, rows: list[list[object]], merge: str | None, message: str
) -> None:
    path = write_sheet(tmp_path / "in.xlsx", rows, merge)

    result = invoke(["analyze", str(path), "--method", "fixed"])

    assert result.exit_code == 1, result.output
    assert message in result.stderr, result.stderr


def test_columns_mapping_ignores_an_unlabelled_column(tmp_path: Path) -> None:
    # --columns reads only the headers it names, so a note beside the table is harmless.
    path = write_sheet(tmp_path / "in.xlsx", [HEADER, *ROWS, [None, None, None, "Total: 2000"]])

    result = invoke(
        [
            "analyze",
            str(path),
            "--method",
            "fixed",
            "--columns",
            "variant=variant,visitors=visitors,conversions=conversions",
        ]
    )

    assert result.exit_code == 0, result.output


def test_merged_header_over_an_empty_column_still_reads(tmp_path: Path) -> None:
    rows = [
        ["variant", "visitors", None, "conversions"],
        ["control", 1000, None, 50],
        ["treatment", 1000, None, 60],
    ]
    path = write_sheet(tmp_path / "in.xlsx", rows, "B1:C1")

    assert [row["conversions"] for row in read_table(str(path))] == [50, 60]


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([HEADER, ["control", 1000, "=B2*0.05"], ["treatment", 1000, 60]], id="agg"),
        pytest.param(
            [["variant", "revenue"], ["control", 1.0], ["control", "=1+1"], ["b", 2.0], ["b", 3.0]],
            id="row-level",
        ),
    ],
)
def test_formula_without_a_saved_result_is_named(tmp_path: Path, rows: list[list[object]]) -> None:
    # openpyxl saves formulas with no cached result, as scripts that write workbooks do; read
    # as values, such a cell is empty, which a row-level outcome would take as a blank.
    path = write_sheet(tmp_path / "in.xlsx", rows)
    ref, formula = ("C2", "=B2*0.05") if len(rows[0]) == 3 else ("B3", "=1+1")

    result = invoke(["analyze", str(path), "--method", "fixed"])

    assert result.exit_code == 1, result.output
    assert (
        f"Cell {ref} holds the formula {formula} but the workbook has no saved result for it"
        in result.stderr
    ), result.stderr
    assert "open it in Excel or LibreOffice and save it" in result.stderr


@pytest.mark.parametrize(
    ("args", "piped"),
    [
        pytest.param(["analyze", "{path}", "--input-format", "csv"], False, id="analyze-file"),
        pytest.param(["analyze", "-", "--input-format", "csv"], True, id="analyze-stdin"),
        pytest.param(["analyze", "-"], True, id="analyze-stdin-no-format"),
        pytest.param(["duration", "--input", "{path}", "--input-format", "csv"], False, id="dur"),
    ],
)
def test_workbook_read_as_text_says_it_is_a_workbook(
    tmp_path: Path, args: list[str], piped: bool
) -> None:
    path = write_sheet(tmp_path / "in.xlsx", [HEADER, *ROWS])

    result = CliRunner().invoke(
        cli,
        [arg.format(path=path) for arg in args] + ["--method", "fixed"],
        input=path.read_bytes() if piped else None,
    )

    assert result.exit_code == 1, result.output
    assert "Input is an Excel workbook, not CSV or JSON text." in result.stderr, result.stderr


def test_unopenable_path_stays_an_os_error(tmp_path: Path) -> None:
    # As for CSV: a path problem is not reported as a corrupt workbook.
    with pytest.raises(FileNotFoundError):
        read_table(str(tmp_path / "missing.xlsx"))
    directory = tmp_path / "folder.xlsx"
    directory.mkdir()
    with pytest.raises(OSError):
        read_table(str(directory))


def test_out_of_memory_is_not_reported_as_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def exhausted(*args: object, **kwargs: object) -> None:
        raise MemoryError

    monkeypatch.setattr(openpyxl, "load_workbook", exhausted)
    path = tmp_path / "big.xlsx"
    save_workbook(path)

    result = invoke(["analyze", str(path), "--method", "bayesian"])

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

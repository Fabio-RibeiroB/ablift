"""Numeric cells follow one rule on every input path (#231).

A cell is a number when it is a finite decimal a spreadsheet would read: an optional sign,
digits with an optional point, and an optional exponent. ``inf``, ``nan``, an exponent that
overflows (``1e400``) and Python-only syntax such as ``1_000`` are input errors that name the
column, the row (as a spreadsheet numbers it, header = row 1) and the cell.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from openpyxl import Workbook

from ablift.cli import cli

BAD_CELLS = ["inf", "-inf", "Infinity", "1e400", "nan", "NaN", "1_000"]


def _invoke(*args: str, stdin: str | None = None) -> tuple[int, str]:
    result = CliRunner().invoke(
        cli, ["analyze", *args, "--no-config", "--method", "fixed"], input=stdin
    )
    return result.exit_code, result.output


def _assert_cell_error(code: int, out: str, column: str, row: int, cell: str) -> None:
    assert code == 1, out
    assert "Traceback" not in out
    assert "convert float" not in out
    assert f"Column '{column}'" in out
    assert f"row {row}" in out
    assert repr(cell) in out


def _aggregated(conversions: str = "4000", visitors: str = "100000") -> str:
    return (
        f"variant,visitors,conversions\ncontrol,100000,4000\ntreatment,{visitors},{conversions}\n"
    )


@pytest.mark.parametrize("cell", BAD_CELLS)
def test_aggregated_csv_conversions_cell(tmp_path: Path, cell: str) -> None:
    path = tmp_path / "agg.csv"
    path.write_text(_aggregated(conversions=cell))
    _assert_cell_error(*_invoke(str(path)), "conversions", 3, cell)


@pytest.mark.parametrize("cell", BAD_CELLS)
def test_aggregated_csv_visitors_cell(tmp_path: Path, cell: str) -> None:
    path = tmp_path / "agg.csv"
    path.write_text(_aggregated(visitors=cell))
    _assert_cell_error(*_invoke(str(path)), "visitors", 3, cell)


@pytest.mark.parametrize("cell", BAD_CELLS)
def test_stdin_cell(cell: str) -> None:
    _assert_cell_error(*_invoke("-", stdin=_aggregated(conversions=cell)), "conversions", 3, cell)


@pytest.mark.parametrize("cell", BAD_CELLS)
def test_xlsx_text_cell(tmp_path: Path, cell: str) -> None:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    for row in (["variant", "visitors", "conversions"], ["control", 100000, cell]):
        ws.append(row)
    ws.append(["treatment", 100000, 4200])
    path = tmp_path / "agg.xlsx"
    wb.save(path)
    _assert_cell_error(*_invoke(str(path)), "conversions", 2, cell)


@pytest.mark.parametrize("cell", BAD_CELLS)
def test_columns_mapping_cell(tmp_path: Path, cell: str) -> None:
    path = tmp_path / "agg.csv"
    path.write_text("arm,n,conv,notes\ncontrol,100000,4000,x\n\ntreatment,100000," + cell + ",y\n")
    code, out = _invoke(str(path), "--columns", "variant=arm,visitors=n,conversions=conv")
    # The empty line still counts: the treatment row is line 4 of the file.
    _assert_cell_error(code, out, "conv", 4, cell)


@pytest.mark.parametrize("cell", BAD_CELLS)
def test_aggregated_revenue_cell(tmp_path: Path, cell: str) -> None:
    path = tmp_path / "arpu.csv"
    path.write_text(
        "variant,visitors,revenue_sum,revenue_sum_squares\n"
        "control,1000,5000,90000\n"
        f"treatment,1000,{cell},95000\n"
    )
    _assert_cell_error(*_invoke(str(path)), "revenue_sum", 3, cell)


@pytest.mark.parametrize("cell", BAD_CELLS)
def test_row_level_outcome_cell(tmp_path: Path, cell: str) -> None:
    lines = ["variant,revenue"]
    lines += [f"control,{v}" for v in (1.5, 2.0, 0.0, 3.25)]
    lines += [f"treatment,{v}" for v in (2.5, 1.0, 0.5)]
    lines.append(f"treatment,{cell}")
    path = tmp_path / "rows.csv"
    path.write_text("\n".join(lines) + "\n")
    _assert_cell_error(*_invoke(str(path)), "revenue", 9, cell)


@pytest.mark.parametrize("cell", ["1e3", "1E+3", "+1000", "1000.0", " 1000 ", ".5e4"])
def test_plain_decimal_and_exponent_cells_still_parse(tmp_path: Path, cell: str) -> None:
    path = tmp_path / "agg.csv"
    path.write_text(_aggregated(visitors=cell, conversions="40"))
    code, out = _invoke(str(path))
    assert code == 0, out
    payload = json.loads(out[out.index("{") :])
    assert payload["srm"]["observed"] == [100000, 5000 if cell == ".5e4" else 1000]


def _did(tmp_path: Path, *, outcome: str = "5", period: str = "2", treated: str = "1") -> str:
    lines = ["geo,week,sales,live"]
    for unit, base in (("a", 1), ("b", 2), ("c", 3), ("d", 5)):
        lines.append(f"{unit},1,{base},0")
        lines.append(f"{unit},2,{base + len(lines)},{1 if unit in 'ab' else 0}")
    lines[2] = f"a,{period},{outcome},{treated}"
    path = tmp_path / "panel.csv"
    path.write_text("\n".join(lines) + "\n")
    result = CliRunner().invoke(
        cli, ["did", str(path), "--columns", "unit=geo,period=week,outcome=sales,treated=live"]
    )
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output
    return result.output


@pytest.mark.parametrize("cell", BAD_CELLS)
def test_did_outcome_cell(tmp_path: Path, cell: str) -> None:
    out = _did(tmp_path, outcome=cell)
    assert f"column 'sales') must be a finite number in data row 2, got {cell!r}" in out


def test_did_treated_cell_rejects_underscores(tmp_path: Path) -> None:
    assert "got '0_1'" in _did(tmp_path, treated="0_1")


def test_did_period_cell_rejects_underscores(tmp_path: Path) -> None:
    path = tmp_path / "panel.csv"
    rows = [
        f"{unit},{period},{i + n},{int(unit in 'ab' and n == 1)}"
        for i, unit in enumerate("abcd")
        for n, period in enumerate(("999", "1_000"))
    ]
    path.write_text("unit,period,outcome,treated\n" + "\n".join(rows) + "\n")
    result = CliRunner().invoke(cli, ["did", str(path)])
    assert result.exit_code == 1, result.output
    assert "Periods must all be numbers" in result.output


@pytest.mark.parametrize(
    "text",
    [
        # A surplus cell, and the empty trailing headers a spreadsheet export can leave.
        "variant,visitors,conversions\ncontrol,100,4\n\ntreatment,100,inf,extra\n",
        "variant,visitors,conversions,,\ncontrol,100,4,,\n\ntreatment,100,inf,,\n",
    ],
    ids=["ragged", "empty-headers"],
)
def test_row_number_counts_blank_lines_in_irregular_csv(tmp_path: Path, text: str) -> None:
    path = tmp_path / "agg.csv"
    path.write_text(text)
    _assert_cell_error(*_invoke(str(path)), "conversions", 4, "inf")

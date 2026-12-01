"""A row with data but no variant name is an input error in CSV and XLSX alike (issue #92).

XLSX used to name such a variant "None" and CSV dropped the row silently. Rows with no data at
all, such as trailing spreadsheet rows or blank CSV lines, are still skipped.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from click.testing import CliRunner, Result
from openpyxl import Workbook

from ablift.cli import cli
from ablift.connectors import build_payload_from_rows

ISSUE_ROWS: list[list[object]] = [
    ["arm", "users", "conv"],
    ["control", 1000, 50],
    ["b", 1000, 65],
    [None, 1000, 70],
]
CLEAN_CSV = "arm,users,conv\ncontrol,1000,50\nb,1000,65\n"


def run(*args: object, input: str | None = None) -> Result:
    return CliRunner().invoke(
        cli, ["analyze", *map(str, args), "--no-config", "--experiment-name", "x"], input=input
    )


def ok(*args: object, input: str | None = None) -> str:
    result = run(*args, input=input)
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    data["analysis_settings"].pop("run_at", None)
    return json.dumps(data, indent=2) + "\n"


def fails(*args: object, input: str | None = None) -> str:
    result = run(*args, input=input)
    assert result.exit_code == 1, result.output
    return result.output


def write_csv(tmp_path: Path, text: str, name: str = "in.csv") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8", newline="")
    return path


def write_xlsx(tmp_path: Path, rows: Sequence[Sequence[object]], name: str = "in.xlsx") -> Path:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    for row in rows:
        ws.append(row)
    path = tmp_path / name
    wb.save(path)
    return path


def assert_names_row(output: str, row: int, column: str = "arm") -> None:
    assert f"Row {row} has data but its variant cell (column '{column}') is empty" in output, output


# --------------------------------------------------------------------------------------------
# Positional reads


def test_issue_repro_xlsx_is_rejected(tmp_path):
    out = fails(write_xlsx(tmp_path, ISSUE_ROWS))
    assert_names_row(out, 4)
    assert "None" not in out


@pytest.mark.parametrize(
    ("text", "row"),
    [
        ("arm,users,conv\ncontrol,1000,50\nb,1000,65\n,1000,70\n", 4),  # the issue's repro
        ("arm,users,conv\ncontrol,1000,50\n  ,1000,70\nb,1000,65\n", 3),  # whitespace only
        ('arm,users,conv\n"control",1000,50\nb,1000,65\n,1000,70\n', 4),  # csv.reader path
        ("arm,users,conv\ncontrol,1000,50\n\nb,1000,65\n\n,1000,70\n", 6),  # blank lines count
        ("arm,users,conv\ncontrol,1000,50\nb,1000,65\n,1000\n", 4),  # ragged rows
        ("arm,outcome\ncontrol,1\nb,0\ncontrol,0\n,1\nb,1\n", 5),  # row-level
    ],
    ids=["issue", "whitespace", "quoted", "blank-lines", "ragged", "row-level"],
)
def test_csv_row_without_variant_is_rejected(tmp_path, text, row):
    column = text.split(",", 1)[0]
    assert_names_row(fails(write_csv(tmp_path, text)), row, column)
    assert_names_row(fails("-", input=text), row, column)


def test_every_offending_row_is_counted(tmp_path):
    text = "arm,users,conv\ncontrol,1000,50\n,1,1\nb,1000,65\n,2,2\n,3,3\n"
    assert "Row 3 has data but" in (out := fails(write_csv(tmp_path, text)))
    assert "(2 more rows like it)" in out


def test_fully_blank_rows_are_still_skipped_csv(tmp_path):
    clean = ok(write_csv(tmp_path, CLEAN_CSV, "clean.csv"))
    plain = "arm,users,conv\n,,\ncontrol,1000,50\n , ,\nb,1000,65\n,,\n\n"
    quoted = 'arm,users,conv\n\n"control",1000,50\n,,\nb,1000,65\n\n,,\n'
    assert ok(write_csv(tmp_path, plain, "plain.csv")) == clean
    assert ok(write_csv(tmp_path, quoted, "quoted.csv")) == clean


def test_fully_blank_rows_are_still_skipped_xlsx(tmp_path):
    clean = ok(write_csv(tmp_path, CLEAN_CSV))
    rows = [*ISSUE_ROWS[:2], [None, None, None], ISSUE_ROWS[2], [" ", "", None], [None, None]]
    assert ok(write_xlsx(tmp_path, rows)) == clean


def test_duration_tables_may_leave_the_first_column_empty(tmp_path):
    """Only analysis tables have a variant column; a duration table's first cell may be blank."""
    path = write_csv(tmp_path, "metric,baseline_rate,relative_mde,daily_traffic\n,0.05,0.1,20000\n")
    result = CliRunner().invoke(cli, ["duration", "--input", str(path), "--method", "fixed"])
    assert result.exit_code == 0, result.output


# --------------------------------------------------------------------------------------------
# --columns


WIDE_ROWS: list[list[object]] = [
    ["experiment", "arm", "users", "conv"],
    ["e1", "control", 1000, 50],
    ["e1", "b", 1000, 65],
    ["e1", None, 1000, 70],
]
MAP = "variant=arm,visitors=users,conversions=conv"


def test_columns_xlsx_row_without_variant_is_rejected(tmp_path):
    assert_names_row(fails(write_xlsx(tmp_path, WIDE_ROWS), "--columns", MAP), 4)


@pytest.mark.parametrize(
    ("text", "row"),
    [
        ("experiment,arm,users,conv\ne1,control,1000,50\ne1,b,1000,65\ne1,,1000,70\n", 4),
        ('experiment,arm,users,conv\n"e1",control,1000,50\ne1,b,1000,65\ne1,,1000,70\n', 4),
        ("experiment,arm,users,conv\ne1,control,1000,50\n\ne1,b,1000,65\ne1,,1000,70\n", 5),
    ],
    ids=["plain", "quoted", "blank-line"],
)
def test_columns_csv_row_without_variant_is_rejected(tmp_path, text, row):
    assert_names_row(fails(write_csv(tmp_path, text), "--columns", MAP), row)
    assert_names_row(fails("-", "--columns", MAP, input=text), row)


def test_columns_fully_blank_rows_are_still_skipped(tmp_path):
    clean = ok(write_csv(tmp_path, CLEAN_CSV))
    csv_text = "experiment,arm,users,conv\ne1,control,1000,50\n,,,\ne1,b,1000,65\n\n"
    assert ok(write_csv(tmp_path, csv_text, "wide.csv"), "--columns", MAP) == clean
    rows = [*WIDE_ROWS[:2], [None, None, None, None], WIDE_ROWS[2], [None, " ", None, None]]
    assert ok(write_xlsx(tmp_path, rows), "--columns", MAP) == clean


def test_in_memory_none_variant_is_an_empty_name_not_none():
    """Rows built in Python skip an unnamed row as CSV text did, rather than naming it "None"."""
    rows = [
        {"arm": "control", "users": 1000, "conv": 50},
        {"arm": "b", "users": 1000, "conv": 65},
        {"arm": None, "users": 1000, "conv": 70},
    ]
    assert [v["name"] for v in build_payload_from_rows(rows)["variants"]] == ["control", "b"]

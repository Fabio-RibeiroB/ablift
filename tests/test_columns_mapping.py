"""`ablift analyze --columns`: named column mapping for wide CSV/XLSX exports (issue #37).

A mapped table is narrowed to its mapped columns, in positional order, and handed to the
positional pipeline, so its output must match the same data pre-narrowed byte for byte.
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import pytest
from click.testing import CliRunner, Result
from openpyxl import Workbook

from ablift.cli import cli
from ablift.connectors import (
    UsageOptionError,
    parse_column_mapping,
    read_csv_text,
    resolve_column_mapping,
)
from ablift.table import Table

WIDE_AGG = (
    "experiment_id,dt,country,variant_name,exposed_users,converters,revenue_sum,rev_sq,is_control\n"
    "exp_1,2026-11-01,GB,control,10000,400,22000.5,150000.25,true\n"
    "exp_1,2026-11-01,GB,treatment,10000,452,23900.0,171000.0,false\n"
    "exp_1,2026-11-01,GB,treatment_b,9900,431,23100.0,160500.5,false\n"
)
NARROW_CONV = (
    "variant_name,exposed_users,converters,is_control\n"
    "control,10000,400,true\ntreatment,10000,452,false\ntreatment_b,9900,431,false\n"
)
NARROW_ARPU = (
    "variant_name,exposed_users,revenue_sum,rev_sq\n"
    "control,10000,22000.5,150000.25\ntreatment,10000,23900.0,171000.0\n"
    "treatment_b,9900,23100.0,160500.5\n"
)
AGG_CONV_MAP = (
    "variant=variant_name,visitors=exposed_users,conversions=converters,is_control=is_control"
)
AGG_ARPU_MAP = (
    "variant=variant_name,visitors=exposed_users,revenue_sum=revenue_sum,revenue_sum_squares=rev_sq"
)


def _row_level(n: int = 400) -> list[str]:
    """Wide and narrow row-level CSVs: conversion, ARPU + covariate, and ratio layouts."""
    wide = ["experiment_id,dt,user_id,country,arm,pre_revenue,revenue,orders,clicks,converted"]
    conv = ["arm,converted"]
    arpu = ["arm,revenue,pre_revenue"]
    ratio = ["arm,clicks,orders"]
    for i in range(n):
        arm = "control" if i % 2 == 0 else "treatment"
        pre = round((i * 37 % 101) / 3, 2)
        rev = round(pre * 0.8 + (i * 13 % 17) + (5 if arm == "treatment" else 0), 2)
        orders = i % 4
        clicks = orders * 2 + i % 3
        converted = int(i % 7 < 2 + (arm == "treatment"))
        wide.append(
            f"exp_9,2026-11-{1 + i % 28:02d},u{i},{['GB', 'US', 'DE'][i % 3]},{arm},{pre},{rev},"
            f"{orders},{clicks},{converted}"
        )
        conv.append(f"{arm},{converted}")
        arpu.append(f"{arm},{rev},{pre}")
        ratio.append(f"{arm},{clicks},{orders}")
    return ["\n".join(lines) + "\n" for lines in (wide, conv, arpu, ratio)]


WIDE_ROWS, NARROW_ROW_CONV, NARROW_ROW_ARPU, NARROW_ROW_RATIO = _row_level()


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def write_xlsx(tmp_path: Path, name: str, text: str) -> Path:
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    for line in text.strip().splitlines():
        cells: list[object] = []
        for cell in line.split(","):
            try:
                cells.append(float(cell) if "." in cell else int(cell))
            except ValueError:
                cells.append(cell)
        ws.append(cells)
    path = tmp_path / name
    wb.save(path)
    return path


def run(*args: object, input: str | None = None) -> Result:
    return CliRunner().invoke(
        cli, ["analyze", *map(str, args), "--no-config", "--experiment-name", "x"], input=input
    )


def ok(*args: object, input: str | None = None) -> str:
    result = run(*args, input=input)
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    data["analysis_settings"].pop("run_at", None)
    return json.dumps(data, indent=2) + "\n"


def fails(code: int, *args: object, input: str | None = None) -> str:
    result = run(*args, input=input)
    assert result.exit_code == code, result.output
    return result.output


# --------------------------------------------------------------------------------------------
# Output matches the same data pre-narrowed to positional columns


@pytest.mark.parametrize(
    ("mapping", "narrow", "extra"),
    [
        (AGG_CONV_MAP, NARROW_CONV, []),
        (AGG_ARPU_MAP, NARROW_ARPU, []),
        (AGG_ARPU_MAP, NARROW_ARPU, ["--method", "fixed"]),
    ],
)
def test_wide_aggregated_csv_matches_narrow(tmp_path, mapping, narrow, extra):
    wide = write(tmp_path, "wide.csv", WIDE_AGG)
    narrow_path = write(tmp_path, "narrow.csv", narrow)
    assert ok(wide, "--columns", mapping, *extra) == ok(narrow_path, *extra)


def test_wide_aggregated_xlsx_matches_narrow(tmp_path):
    wide = write_xlsx(tmp_path, "wide.xlsx", WIDE_AGG)
    narrow = write_xlsx(tmp_path, "narrow.xlsx", NARROW_CONV)
    out = ok(wide, "--columns", AGG_CONV_MAP)
    assert out == ok(narrow)
    roles = json.loads(out)["analysis_settings"]["input_interpretation"]["column_roles"]
    assert roles == {
        "variant": "variant_name",
        "visitors": "exposed_users",
        "conversions": "converters",
        "is_control": "is_control",
    }


def test_wide_aggregated_conversions_and_revenue_matches_narrow(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_AGG)
    narrow = write(
        tmp_path,
        "narrow.csv",
        "variant_name,exposed_users,converters,revenue_sum,rev_sq\n"
        "control,10000,400,22000.5,150000.25\ntreatment,10000,452,23900.0,171000.0\n"
        "treatment_b,9900,431,23100.0,160500.5\n",
    )
    mapping = AGG_ARPU_MAP + ",conversions=converters"
    for metric in ([], ["--primary-metric", "conversion_rate"]):
        assert ok(wide, "--columns", mapping, *metric) == ok(narrow, *metric)


def test_wide_row_level_conversion_matches_narrow(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_ROWS)
    narrow = write(tmp_path, "narrow.csv", NARROW_ROW_CONV)
    out = ok(wide, "--columns", "variant=arm,outcome=converted")
    assert out == ok(narrow)
    assert json.loads(out)["analysis_settings"]["primary_metric"] == "conversion_rate"


def test_wide_row_level_arpu_with_covariate_matches_narrow(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_ROWS)
    narrow = write(tmp_path, "narrow.csv", NARROW_ROW_ARPU)
    out = ok(wide, "--columns", "variant=arm,outcome=revenue,covariate=pre_revenue")
    assert out == ok(narrow, "--covariate-column", "pre_revenue")
    data = json.loads(out)
    assert data["analysis_settings"]["primary_metric"] == "arpu"
    assert "cuped" in data["analysis_settings"]["input_interpretation"]


def test_wide_row_level_arpu_with_winsorize_and_bootstrap_matches_narrow(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_ROWS)
    without_covariate = [line.rsplit(",", 1)[0] for line in NARROW_ROW_ARPU.splitlines()]
    narrow = write(tmp_path, "narrow.csv", "\n".join(without_covariate) + "\n")
    opts = ["--winsorize", "0.95", "--bootstrap-samples", "200", "--method", "fixed"]
    assert ok(wide, "--columns", "variant=arm,outcome=revenue", *opts) == ok(narrow, *opts)


@pytest.mark.parametrize("metric", [[], ["--primary-metric", "ratio"]])
def test_wide_row_level_ratio_matches_narrow(tmp_path, metric):
    """numerator/denominator roles imply --primary-metric ratio when it is not given."""
    wide = write(tmp_path, "wide.csv", WIDE_ROWS)
    narrow = write(tmp_path, "narrow.csv", NARROW_ROW_RATIO)
    out = ok(wide, "--columns", "variant=arm,numerator=clicks,denominator=orders", *metric)
    assert out == ok(narrow, "--primary-metric", "ratio")


def test_wide_aggregated_ratio_matches_narrow(tmp_path):
    header = "id,arm,users,num,num_sq,den,den_sq,num_den,note"
    rows = []
    for i, arm in enumerate(["control", "treatment"]):
        units = [line.split(",") for line in NARROW_ROW_RATIO.splitlines()[1:]]
        pairs = [(float(n), float(d)) for a, n, d in units if a == arm]
        sums = [
            sum(n for n, _ in pairs),
            sum(n * n for n, _ in pairs),
            sum(d for _, d in pairs),
            sum(d * d for _, d in pairs),
            sum(n * d for n, d in pairs),
        ]
        rows.append(f"{i},{arm},{len(pairs)},{','.join(map(str, sums))},note")
    wide = write(tmp_path, "wide.csv", "\n".join([header, *rows]) + "\n")
    narrow = write(
        tmp_path,
        "narrow.csv",
        "\n".join(",".join(line.split(",")[1:8]) for line in [header, *rows]) + "\n",
    )
    mapping = (
        "variant=arm,visitors=users,numerator_sum=num,numerator_sum_squares=num_sq,"
        "denominator_sum=den,denominator_sum_squares=den_sq,numerator_denominator_sum=num_den"
    )
    out = ok(wide, "--columns", mapping)
    assert out == ok(narrow)
    assert json.loads(out)["analysis_settings"]["primary_metric"] == "ratio"


def test_quoted_wide_csv_matches_narrow(tmp_path):
    """Quoted cells take the csv.reader path, which reads every column."""
    quoted = "\n".join(
        ",".join(f'"{cell}"' for cell in line.split(",")) for line in WIDE_ROWS.splitlines()
    )
    wide = write(tmp_path, "wide.csv", quoted + "\n")
    narrow = write(tmp_path, "narrow.csv", NARROW_ROW_ARPU)
    mapping = "variant=arm,outcome=revenue,covariate=pre_revenue"
    assert ok(wide, "--columns", mapping) == ok(narrow, "--covariate-column", "pre_revenue")


def test_mapping_reorders_columns(tmp_path):
    """Roles are found by header, so column order in the file no longer matters."""
    shuffled = write(
        tmp_path,
        "shuffled.csv",
        "converters,note,exposed_users,variant_name\n400,a,10000,control\n452,b,10000,treatment\n",
    )
    narrow = write(
        tmp_path,
        "narrow.csv",
        "variant_name,exposed_users,converters\ncontrol,10000,400\ntreatment,10000,452\n",
    )
    mapping = "variant=variant_name,visitors=exposed_users,conversions=converters"
    assert ok(shuffled, "--columns", mapping) == ok(narrow)


def test_stdin_csv_with_columns(tmp_path):
    narrow = write(tmp_path, "narrow.csv", NARROW_CONV)
    assert ok("-", "--columns", AGG_CONV_MAP, input=WIDE_AGG) == ok(narrow)


def test_headers_and_spec_are_matched_after_stripping_whitespace(tmp_path):
    wide = write(
        tmp_path,
        "wide.csv",
        "id, arm ,users , orders\n1,control,1000,40\n2,treatment,1000,52\n",
    )
    out = ok(wide, "--columns", " variant = arm , visitors=users,conversions= orders")
    roles = json.loads(out)["analysis_settings"]["input_interpretation"]["column_roles"]
    assert roles == {"variant": "arm", "visitors": "users", "conversions": "orders"}


def test_explicit_is_control_column_with_any_header(tmp_path):
    """A mapped is_control may hold 1/0 under any header; positional mode needs a hint."""
    wide = write(
        tmp_path,
        "wide.csv",
        "arm,users,orders,ctrl\ntreatment,1000,52,0\ncontrol,1000,40,1\n",
    )
    data = json.loads(
        ok(wide, "--columns", "variant=arm,visitors=users,conversions=orders,is_control=ctrl")
    )
    assert [c["treatment"] for c in data["comparisons"]] == ["treatment"]
    assert data["comparisons"][0]["control_rate"] == pytest.approx(0.04)


def test_without_is_control_role_the_first_variant_is_control(tmp_path):
    """With --columns, unmapped boolean columns are ignored, never guessed as the control flag."""
    wide = write(
        tmp_path,
        "wide.csv",
        "arm,users,orders,is_control\nnew_flow,1000,52,false\nold_flow,1000,40,true\n",
    )
    data = json.loads(ok(wide, "--columns", "variant=arm,visitors=users,conversions=orders"))
    assert [c["treatment"] for c in data["comparisons"]] == ["old_flow"]


def test_row_level_with_one_row_per_variant_follows_the_mapping(tmp_path):
    """Mapped roles fix the shape: outcome= means row-level even when names do not repeat."""
    wide = write(tmp_path, "wide.csv", "arm,converted,x\ncontrol,1,a\ntreatment,0,b\n")
    out = ok(wide, "--columns", "variant=arm,outcome=converted")
    interp = json.loads(out)["analysis_settings"]["input_interpretation"]
    assert interp["source_type"] == "row_level"
    assert interp["column_roles"] == {"variant": "arm", "outcome": "converted"}


# --------------------------------------------------------------------------------------------
# Errors


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ("variant=arm,visits=users", "Unknown role 'visits'"),
        ("variant=arm,visitors", "expected role=header"),
        ("variant=arm,,visitors=users", "empty entry"),
        ("", "cannot be empty"),
        ("variant=,visitors=users", "empty header"),
        ("variant=arm,variant=users", "Role 'variant' is mapped more than once"),
        ("variant=arm,visitors=arm", "Header 'arm' is mapped to more than one role"),
        ("visitors=users,conversions=orders", "missing required role(s): variant"),
        ("variant=arm,conversions=orders", "missing required role(s): visitors"),
        ("variant=arm", "Map visitors= for aggregated data or outcome= for row-level data"),
        ("variant=arm,visitors=users", "maps no metric roles"),
        ("variant=arm,visitors=users,revenue_sum=rev", "revenue_sum_squares"),
        (
            "variant=arm,visitors=users,numerator_sum=num",
            "missing required role(s): numerator_sum_squares",
        ),
        (
            "variant=arm,visitors=users,conversions=c,numerator_sum=a,numerator_sum_squares=b,"
            "denominator_sum=d,denominator_sum_squares=e,numerator_denominator_sum=f",
            "ratio sums cannot be combined",
        ),
        ("variant=arm,visitors=users,outcome=revenue", "mixes aggregated role(s) visitors"),
        ("variant=arm,outcome=revenue,numerator=clicks", "outcome= cannot be combined"),
        ("variant=arm,numerator=clicks", "missing required role(s): denominator"),
        ("variant=arm,numerator=clicks,denominator=orders,covariate=pre", "covariate"),
    ],
)
def test_invalid_mapping_is_a_usage_error(tmp_path, spec, message):
    wide = write(tmp_path, "wide.csv", WIDE_ROWS)
    assert message in fails(2, wide, "--columns", spec)


def test_unknown_role_lists_valid_roles():
    with pytest.raises(UsageOptionError, match="Valid roles: variant, visitors, conversions"):
        parse_column_mapping("colour=red")


def test_header_not_found_lists_available_headers(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_AGG)
    out = fails(2, wide, "--columns", "variant=variant_name,visitors=users,conversions=orders")
    assert "Header(s) not found: 'users' (visitors), 'orders' (conversions)" in out
    assert "experiment_id, dt, country, variant_name, exposed_users, converters" in out


def test_header_not_found_in_xlsx(tmp_path):
    wide = write_xlsx(tmp_path, "wide.xlsx", WIDE_AGG)
    out = fails(2, wide, "--columns", "variant=arm,visitors=exposed_users,conversions=converters")
    assert "Header(s) not found: 'arm' (variant)" in out


def test_header_ambiguous_after_stripping(tmp_path):
    wide = write(tmp_path, "wide.csv", "arm,users, users,orders\ncontrol,1,2,0\ntreat,1,2,1\n")
    out = fails(2, wide, "--columns", "variant=arm,visitors=users,conversions=orders")
    assert "Header 'users' matches more than one column" in out


def test_ratio_roles_conflict_with_other_primary_metric(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_ROWS)
    out = fails(
        2,
        wide,
        "--columns",
        "variant=arm,numerator=clicks,denominator=orders",
        "--primary-metric",
        "arpu",
    )
    assert "numerator= and denominator= are for --primary-metric ratio" in out


def test_outcome_role_conflicts_with_ratio_metric(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_ROWS)
    out = fails(2, wide, "--columns", "variant=arm,outcome=revenue", "--primary-metric", "ratio")
    assert "map numerator= and denominator= instead of outcome=" in out


def test_aggregated_mapping_on_repeated_variants_is_an_input_error(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_ROWS)
    out = fails(1, wide, "--columns", "variant=arm,visitors=orders,conversions=converted")
    assert "appear in more than one row" in out
    assert "outcome=" in out


def test_non_boolean_is_control_column_is_an_input_error(tmp_path):
    wide = write(tmp_path, "wide.csv", "arm,users,orders,ctrl\ncontrol,1000,40,a\nt,1000,52,b\n")
    out = fails(
        1, wide, "--columns", "variant=arm,visitors=users,conversions=orders,is_control=ctrl"
    )
    assert "Column 'ctrl' (is_control) must hold true/false, yes/no or 1/0 values" in out


def test_existing_validation_messages_still_apply(tmp_path):
    wide = write(tmp_path, "wide.csv", "arm,users,orders\ncontrol,1000,40\nt,1000,1052\n")
    out = fails(1, wide, "--columns", "variant=arm,visitors=users,conversions=orders")
    assert "looks like revenue, not conversions" in out


def test_columns_rejected_for_json_input(tmp_path):
    path = write(
        tmp_path,
        "in.json",
        json.dumps(
            {
                "variants": [
                    {"name": "control", "visitors": 100, "conversions": 4, "is_control": True},
                    {"name": "v1", "visitors": 100, "conversions": 5},
                ]
            }
        ),
    )
    assert "--columns only applies to CSV/XLSX input" in fails(
        2, path, "--columns", "variant=name,visitors=visitors,conversions=conversions"
    )
    assert "--columns only applies to CSV/XLSX input" in fails(
        2, "-", "--columns", "variant=a,outcome=b", input=path.read_text()
    )


# --------------------------------------------------------------------------------------------
# --covariate-column with --columns: an alias for covariate=


def test_covariate_column_is_an_alias_for_the_covariate_role(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_ROWS)
    via_role = ok(wide, "--columns", "variant=arm,outcome=revenue,covariate=pre_revenue")
    via_flag = ok(
        wide, "--columns", "variant=arm,outcome=revenue", "--covariate-column", "pre_revenue"
    )
    same = ok(
        wide,
        "--columns",
        "variant=arm,outcome=revenue,covariate=pre_revenue",
        "--covariate-column",
        " pre_revenue ",
    )
    assert via_role == via_flag == same


def test_covariate_column_conflicting_with_covariate_role(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_ROWS)
    out = fails(
        2,
        wide,
        "--columns",
        "variant=arm,outcome=revenue,covariate=pre_revenue",
        "--covariate-column",
        "orders",
    )
    assert "--covariate-column 'orders' conflicts with covariate=pre_revenue" in out


def test_covariate_column_with_aggregated_mapping(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_AGG)
    out = fails(2, wide, "--columns", AGG_CONV_MAP, "--covariate-column", "revenue_sum")
    assert "mixes aggregated role(s)" in out


# --------------------------------------------------------------------------------------------
# Project config: [tool.ablift.columns]


@contextmanager
def chdir(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def run_in(path: Path, *args: object) -> Result:
    with chdir(path):
        return CliRunner().invoke(cli, ["analyze", *map(str, args), "--experiment-name", "x"])


CONFIG = """
[tool.ablift.columns]
variant = "variant_name"
visitors = "exposed_users"
conversions = "converters"
is_control = "is_control"
"""


def test_config_columns_mapping_applies(tmp_path):
    write(tmp_path, "pyproject.toml", CONFIG)
    write(tmp_path, "wide.csv", WIDE_AGG)
    write(tmp_path, "narrow.csv", NARROW_CONV)
    result = run_in(tmp_path, "wide.csv")
    assert result.exit_code == 0, result.output
    expected = run_in(tmp_path, "narrow.csv", "--no-config")
    data, want = json.loads(result.stdout), json.loads(expected.stdout)
    assert data["analysis_settings"].pop("config_source") == str(tmp_path / "pyproject.toml")
    want["analysis_settings"].pop("config_source")
    data["analysis_settings"].pop("run_at", None)
    want["analysis_settings"].pop("run_at", None)
    assert data == want


def test_cli_columns_replace_config_columns_entirely(tmp_path):
    write(tmp_path, "pyproject.toml", CONFIG)
    write(tmp_path, "wide.csv", WIDE_AGG)
    result = run_in(tmp_path, "wide.csv", "--columns", AGG_ARPU_MAP)
    assert result.exit_code == 0, result.output
    roles = json.loads(result.stdout)["analysis_settings"]["input_interpretation"]["column_roles"]
    assert set(roles) == {"variant", "visitors", "revenue_sum", "revenue_sum_squares"}


def test_config_columns_ignored_for_json_and_with_no_config(tmp_path):
    write(tmp_path, "pyproject.toml", CONFIG)
    write(
        tmp_path,
        "in.json",
        json.dumps(
            {
                "variants": [
                    {"name": "control", "visitors": 100, "conversions": 4, "is_control": True},
                    {"name": "v1", "visitors": 100, "conversions": 5},
                ]
            }
        ),
    )
    write(tmp_path, "narrow.csv", NARROW_CONV.replace("variant_name", "arm"))
    assert run_in(tmp_path, "in.json").exit_code == 0
    # The config maps variant_name, which narrow.csv lacks; --no-config reads it positionally.
    assert run_in(tmp_path, "narrow.csv").exit_code == 2
    assert run_in(tmp_path, "narrow.csv", "--no-config").exit_code == 0


def test_invalid_config_columns_is_a_usage_error(tmp_path):
    write(tmp_path, "pyproject.toml", "[tool.ablift.columns]\nvariant = 3\n")
    write(tmp_path, "wide.csv", WIDE_AGG)
    result = run_in(tmp_path, "wide.csv")
    assert result.exit_code == 2, result.output
    assert "[tool.ablift] columns" in result.output


# --------------------------------------------------------------------------------------------
# Reading only the mapped columns


def test_reader_parses_only_the_mapped_columns_in_role_order():
    mapping = resolve_column_mapping(
        {"columns": "covariate=pre_revenue,outcome=revenue,variant=arm"}
    )
    table = read_csv_text(WIDE_ROWS, mapping)
    assert list(table[0]) == ["arm", "revenue", "pre_revenue"]
    assert isinstance(table, Table)
    assert table.roles == {"variant": "arm", "outcome": "revenue", "covariate": "pre_revenue"}


def test_reader_reports_missing_headers_with_every_available_header():
    with pytest.raises(UsageOptionError, match="Available headers: experiment_id, dt, user_id"):
        read_csv_text(WIDE_ROWS, resolve_column_mapping({"columns": "variant=arm,outcome=nope"}))


def test_parse_column_mapping_accepts_a_table():
    assert parse_column_mapping({"variant": " arm ", "outcome": "rev"}, source="columns") == {
        "variant": "arm",
        "outcome": "rev",
    }


# --------------------------------------------------------------------------------------------
# Review fixes: inputs that used to give a silently wrong answer

DUP_MAP = "variant=arm,visitors=users,conversions=conv"


@pytest.mark.parametrize(
    "header",
    ["arm,users,conv,conv", '"arm",users,conv,conv', "arm,users,conv, conv"],
    ids=["fast-path", "csv-reader-path", "whitespace-variant"],
)
def test_duplicate_mapped_header_in_csv_is_ambiguous(tmp_path, header):
    """A repeated header must not silently pick the last column."""
    path = write(tmp_path, "dup.csv", f"{header}\ncontrol,1000,50,999\nb,1000,65,999\n")
    assert "Header 'conv' matches more than one column" in fails(2, path, "--columns", DUP_MAP)
    assert "Header 'conv' matches more than one column" in fails(
        2, "-", "--columns", DUP_MAP, input=path.read_text()
    )


@pytest.mark.parametrize("second", ["conv", " conv"], ids=["exact", "whitespace-variant"])
def test_duplicate_mapped_header_in_xlsx_is_ambiguous(tmp_path, second):
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    for row in [["arm", "users", "conv", second], ["control", 1000, 50, 999], ["b", 1000, 65, 999]]:
        ws.append(row)
    wb.save(tmp_path / "dup.xlsx")
    out = fails(2, tmp_path / "dup.xlsx", "--columns", DUP_MAP)
    assert "Header 'conv' matches more than one column" in out


def test_duplicate_unmapped_header_is_fine(tmp_path):
    path = write(
        tmp_path, "dup.csv", "arm,note,users,conv,note\ncontrol,a,1000,50,b\nb,c,1000,65,d\n"
    )
    narrow = write(tmp_path, "narrow.csv", "arm,users,conv\ncontrol,1000,50\nb,1000,65\n")
    assert ok(path, "--columns", DUP_MAP) == ok(narrow)


RAGGED = "arm,spend,users,conv,sessions\ncontrol,500,1000,50,3000\nb,12,500,400,60,3100\n"
SHORT = "x,users,conv,arm\n1,1000,50,control\n1,1000,65,b\n1,1000,70\n"


@pytest.mark.parametrize(
    ("text", "line", "cells"),
    [(RAGGED, 3, 6), (SHORT, 4, 3), (RAGGED.replace("control", '"control"'), 3, 6)],
    ids=["long-row", "short-row", "quoted"],
)
def test_row_with_wrong_cell_count_is_rejected(tmp_path, text, line, cells):
    """An unquoted comma in an unmapped column would shift every mapped cell after it."""
    path = write(tmp_path, "rag.csv", text)
    width = len(text.splitlines()[0].split(","))
    want = f"line {line} has {cells} cells but the header has {width}"
    assert want in fails(1, path, "--columns", DUP_MAP)
    assert want in fails(1, "-", "--columns", DUP_MAP, input=text)


def test_blank_lines_are_still_skipped(tmp_path):
    text = "arm,note,users,conv\n\ncontrol,a,1000,50\n\n,,,\nb,b,1000,65\n\n"
    path = write(tmp_path, "blank.csv", text)
    narrow = write(tmp_path, "narrow.csv", "arm,users,conv\ncontrol,1000,50\nb,1000,65\n")
    assert ok(path, "--columns", DUP_MAP) == ok(narrow)


def test_aggregated_ratio_sums_conflict_with_other_primary_metric(tmp_path):
    wide = write(tmp_path, "wide.csv", "arm,n,a,b,c,d,e\ncontrol,10,1,1,1,1,1\nt,10,1,1,1,1,1\n")
    mapping = (
        "variant=arm,visitors=n,numerator_sum=a,numerator_sum_squares=b,"
        "denominator_sum=c,denominator_sum_squares=d,numerator_denominator_sum=e"
    )
    out = fails(2, wide, "--columns", mapping, "--primary-metric", "arpu")
    assert "ratio sums are for --primary-metric ratio, not arpu" in out


def test_covariate_column_index_is_rejected_with_columns(tmp_path):
    wide = write(tmp_path, "wide.csv", WIDE_ROWS)
    out = fails(2, wide, "--columns", "variant=arm,outcome=revenue", "--covariate-column", "6")
    assert "--covariate-column takes a header name with --columns, not an index" in out

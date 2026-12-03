"""`--columns ...,unit=HEADER` flags units repeated within an arm or present in several arms."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from ablift.cli import cli

HEADER = "user_id,group,converted\n"
CLEAN = "".join(f"{i},{'control' if i % 2 else 'treatment'},{i % 3 == 0:d}\n" for i in range(40))
MAP = "variant=group,outcome=converted"


def _run(text: str, mapping: str, *extra: str) -> dict:
    res = CliRunner().invoke(
        cli,
        ["analyze", "-", "--no-config", "--method", "fixed", "--columns", mapping, *extra],
        input=HEADER + text,
    )
    assert res.exit_code == 0, res.output
    return json.loads(res.output)


def test_clean_units_raise_no_flags_and_leave_the_analysis_unchanged():
    with_unit = _run(CLEAN, MAP + ",unit=user_id")
    without = _run(CLEAN, MAP)
    assert with_unit["comparisons"] == without["comparisons"]
    checks = with_unit["analysis_settings"]["input_interpretation"]["unit_checks"]
    assert checks == {
        "unit_column": "user_id",
        "units": 40,
        "duplicate_rows": 0,
        "cross_arm_units": 0,
    }
    assert with_unit["risk_flags"] == []
    assert "unit_checks" not in without["analysis_settings"]["input_interpretation"]


def test_repeated_and_cross_arm_units_are_counted_and_flagged():
    dirty = CLEAN + "1,control,0\n1,control,1\n2,control,0\n"  # 1 repeated twice; 2 in both arms
    out = _run(dirty, MAP + ",unit=user_id")
    checks = out["analysis_settings"]["input_interpretation"]["unit_checks"]
    assert checks["duplicate_rows"] == 2
    assert checks["cross_arm_units"] == 1
    assert {"duplicate_units", "cross_arm_units"} <= set(out["risk_flags"])


def test_validate_only_reports_the_flags_too():
    res = CliRunner().invoke(
        cli,
        ["analyze", "-", "--no-config", "--validate-only", "--columns", MAP + ",unit=user_id"],
        input=HEADER + CLEAN + "2,control,0\n",
    )
    assert res.exit_code == 0, res.output
    assert "cross_arm_units" in json.loads(res.output)["risk_flags"]


def test_unit_is_for_row_level_data_only():
    res = CliRunner().invoke(
        cli,
        ["analyze", "-", "--no-config", "--columns", "variant=g,visitors=n,conversions=c,unit=id"],
        input="id,g,n,c\n1,control,10,1\n2,b,10,2\n",
    )
    assert res.exit_code == 2
    assert "unit=" in res.output


@pytest.mark.parametrize("blank", ["", "  "])
def test_blank_unit_cells_are_ignored(blank):
    out = _run(CLEAN + f"{blank},control,0\n", MAP + ",unit=user_id")
    assert out["analysis_settings"]["input_interpretation"]["unit_checks"]["units"] == 40

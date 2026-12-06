"""`--columns ...,unit=HEADER` flags units repeated within an arm or present in several arms."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.schemas import get_schema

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
    return json.loads(res.stdout)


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
        "blank_units": 0,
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
    assert "cross_arm_units" in json.loads(res.stdout)["risk_flags"]


def test_unit_is_for_row_level_data_only():
    res = CliRunner().invoke(
        cli,
        ["analyze", "-", "--no-config", "--columns", "variant=g,visitors=n,conversions=c,unit=id"],
        input="id,g,n,c\n1,control,10,1\n2,b,10,2\n",
    )
    assert res.exit_code == 2
    assert "unit=" in res.output


@pytest.mark.parametrize("blank", ["", "  "])
def test_blank_unit_cells_are_counted_apart(blank):
    out = _run(CLEAN + f"{blank},control,0\n", MAP + ",unit=user_id")
    checks = out["analysis_settings"]["input_interpretation"]["unit_checks"]
    assert (checks["units"], checks["blank_units"]) == (40, 1)
    assert out["risk_flags"] == ["blank_unit_ids"]


DUP_CSV = (
    "user_id,arm,converted\nu1,control,0\nu2,control,1\nu3,control,0\nu4,control,0\n"
    "u5,treatment,1\nu6,treatment,0\nu7,treatment,1\nu7,treatment,1\n"
)
BLANK_CSV = (
    "user_id,arm,converted\nu1,control,0\n,control,1\n,control,0\nu4,control,0\n"
    "u5,treatment,1\n,treatment,0\nu7,treatment,1\nu8,treatment,1\n"
)
ISSUE_MAP = "unit=user_id,variant=arm,outcome=converted"


def _report(csv: str, tmp_path, *extra: str) -> tuple[dict, str]:
    report = tmp_path / "report.md"
    res = CliRunner().invoke(
        cli,
        ["analyze", "-", "--no-config", "--columns", ISSUE_MAP, "--report", str(report), *extra],
        input=csv,
    )
    assert res.exit_code == 0, res.output
    return json.loads(res.stdout), report.read_text()


def test_report_decision_names_the_unit_flag_not_srm(tmp_path):
    """#163: a duplicate unit, not SRM, sent the recommendation to investigate_data_quality."""
    out, report = _report(DUP_CSV, tmp_path, "--recommend")
    assert out["srm"]["passed"] is True
    assert out["recommendation"]["action"] == "investigate_data_quality"
    decision = next(line for line in report.splitlines() if line.startswith("- **Decision**"))
    assert "sample ratio mismatch" not in decision
    assert "`duplicate_units`" in decision
    assert "repeat within an arm" in decision


def test_report_decision_still_names_srm_when_srm_fired(tmp_path):
    lopsided = "user_id,arm,converted\n" + "".join(
        f"u{i},{'control' if i < 300 else 'treatment'},{i % 4 == 0:d}\n" for i in range(400)
    )
    out, report = _report(lopsided, tmp_path, "--recommend")
    assert out["srm"]["passed"] is False
    decision = next(line for line in report.splitlines() if line.startswith("- **Decision**"))
    assert "sample ratio mismatch" in decision


def test_report_data_quality_section_prints_unit_checks(tmp_path):
    _, report = _report(DUP_CSV, tmp_path)
    section = report.split("## Data Quality", 1)[1].split("\n## ", 1)[0]
    assert (
        "- Unit checks (`user_id`): 7 units, 1 duplicate row, 0 cross-arm units, "
        "0 blank unit ids" in section
    )


def test_report_next_step_without_recommend_addresses_unit_flags(tmp_path):
    _, report = _report(DUP_CSV, tmp_path)
    next_step = next(line for line in report.splitlines() if line.startswith("- **Next step**"))
    assert "Deduplicate" in next_step
    assert "Review the lift" not in next_step


def test_blank_unit_ids_are_counted_and_flagged_without_gating(tmp_path):
    """#188: rows with a blank unit id are reported, flagged, and leave the decision alone."""
    out, report = _report(BLANK_CSV, tmp_path, "--recommend")
    checks = out["analysis_settings"]["input_interpretation"]["unit_checks"]
    assert checks == {
        "unit_column": "user_id",
        "units": 5,
        "duplicate_rows": 0,
        "cross_arm_units": 0,
        "blank_units": 3,
    }
    assert out["risk_flags"] == ["blank_unit_ids"]
    without_unit = CliRunner().invoke(
        cli,
        [
            "analyze",
            "-",
            "--no-config",
            "--recommend",
            "--columns",
            "variant=arm,outcome=converted",
        ],
        input=BLANK_CSV,
    )
    assert without_unit.exit_code == 0, without_unit.output
    baseline = json.loads(without_unit.stdout)["recommendation"]
    assert out["recommendation"]["action"] == baseline["action"] != "investigate_data_quality"
    assert "3 blank unit ids" in report


@pytest.mark.parametrize("method", ["fixed", "bayesian", "sequential"])
@pytest.mark.parametrize(
    ("extra_row", "expected_flag", "expected_phrase"),
    [
        ("1,control,0\n", "duplicate_units", "duplicate units within an arm"),
        ("2,control,0\n", "cross_arm_units", "cross-arm units"),
    ],
)
def test_aa_check_fails_on_duplicate_or_cross_arm_units(
    method: str, extra_row: str, expected_flag: str, expected_phrase: str
) -> None:
    res = CliRunner().invoke(
        cli,
        [
            "analyze",
            "-",
            "--no-config",
            "--method",
            method,
            "--aa",
            "--columns",
            MAP + ",unit=user_id",
        ],
        input=HEADER + CLEAN + extra_row,
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert validate_json_schema(data, get_schema("analyze-output")) == []
    aa = data["aa_check"]
    assert aa["unit_checks_passed"] is False
    assert aa["passed"] is False
    assert expected_phrase in aa["reason"]
    assert {expected_flag, "aa_validation_failed"} <= set(data["risk_flags"])


def test_aa_check_passes_on_clean_or_blank_only_units() -> None:
    clean = _run(CLEAN, MAP + ",unit=user_id", "--aa")
    assert validate_json_schema(clean, get_schema("analyze-output")) == []
    assert clean["aa_check"]["unit_checks_passed"] is True
    assert clean["aa_check"]["passed"] is True

    blank = _run(CLEAN + ",control,0\n", MAP + ",unit=user_id", "--aa")
    assert validate_json_schema(blank, get_schema("analyze-output")) == []
    assert blank["aa_check"]["unit_checks_passed"] is True
    assert blank["aa_check"]["passed"] is True
    assert blank["risk_flags"] == ["blank_unit_ids"]


@pytest.mark.parametrize(
    ("extra_rows", "expected_flag"),
    [
        ("2 ,control,0\n", "cross_arm_units"),  # 2 is in treatment
        (" 1,control,0\n", "duplicate_units"),  # 1 is in control
    ],
)
def test_padded_unit_ids_match_their_unpadded_twin(extra_rows: str, expected_flag: str) -> None:
    """#239: fixed-width CHAR exports pad ids; `2 ` is the same unit as `2`."""
    out = _run(CLEAN + extra_rows, MAP + ",unit=user_id", "--aa")
    checks = out["analysis_settings"]["input_interpretation"]["unit_checks"]
    assert checks["units"] == 40
    assert expected_flag in out["risk_flags"]
    assert out["aa_check"]["unit_checks_passed"] is False


@pytest.mark.parametrize("null", ["NULL", "null", "None", "nan", "NaN", " NULL "])
def test_null_like_unit_ids_count_as_blank_not_duplicates(null: str) -> None:
    """#239: repeated NULL-like ids are missing ids exported as text, not one shared unit."""
    rows = f"{null},control,0\n{null},control,1\n{null},treatment,0\n"
    out = _run(CLEAN + rows, MAP + ",unit=user_id", "--aa")
    checks = out["analysis_settings"]["input_interpretation"]["unit_checks"]
    assert (checks["units"], checks["duplicate_rows"], checks["cross_arm_units"]) == (40, 0, 0)
    assert checks["blank_units"] == 3
    assert out["risk_flags"] == ["blank_unit_ids"]
    assert out["aa_check"]["unit_checks_passed"] is True

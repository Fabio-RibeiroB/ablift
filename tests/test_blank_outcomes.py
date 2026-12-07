"""#237: a row-level row with a blank outcome is skipped on every metric and counted per arm."""

from __future__ import annotations

import json

import numpy as np
import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.schemas import get_schema

BLANKS = ["", "  "]


def _analyze(csv: str, *extra: str, report=None) -> dict:
    args = ["analyze", "-", "--no-config", "--method", "fixed", *extra]
    if report is not None:
        args += ["--report", str(report)]
    res = CliRunner().invoke(cli, args, input=csv)
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout)
    validate_json_schema(out, get_schema("analyze-output"))
    return out


def _conversion_csv(blank: str) -> str:
    """The issue's repro: 3 of control's 93 converters have their outcome blanked."""
    lines = ["variant,converted"]
    for arm, converters in (("control", 93), ("treatment", 110)):
        cells = ["1"] * converters + ["0"] * (1000 - converters)
        if arm == "control":
            cells[:3] = [blank] * 3
        lines += [f"{arm},{c}" for c in cells]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_conversion_outcomes_are_skipped_not_zeroed(blank):
    out = _analyze(_conversion_csv(blank))
    [comp] = out["comparisons"]
    assert comp["control_rate"] == pytest.approx(90 / 997)
    assert out["srm"]["observed"] == [997, 1000]
    interp = out["analysis_settings"]["input_interpretation"]
    assert interp["blank_outcomes"] == {"control": 3, "treatment": 0}
    assert "blank_outcomes" in out["risk_flags"]


def _arpu_csv(blank: str) -> str:
    rows = [f"{'control' if i % 2 else 'treatment'},{(i % 7) * 1.5}" for i in range(400)]
    rows += [f"treatment,{blank}", f"treatment,{blank}", f"control,{blank}"]
    return "variant,revenue\n" + "\n".join(rows) + "\n"


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_arpu_outcomes_are_skipped_and_counted(blank):
    out = _analyze(_arpu_csv(blank), "--primary-metric", "arpu")
    assert out["srm"]["observed"] == [200, 200]
    interp = out["analysis_settings"]["input_interpretation"]
    assert interp["blank_outcomes"] == {"treatment": 2, "control": 1}
    assert "blank_outcomes" in out["risk_flags"]


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_arpu_outcomes_without_a_requested_metric_still_read_as_arpu(blank):
    out = _analyze(_arpu_csv(blank))
    assert out["analysis_settings"]["primary_metric"] == "arpu"
    assert out["analysis_settings"]["input_interpretation"]["blank_outcomes"]["treatment"] == 2


@pytest.mark.parametrize("blank", BLANKS)
def test_blank_quantile_outcomes_are_skipped_and_counted(blank):
    rng = np.random.default_rng(4)
    rows = [
        f"{'control' if i % 2 else 'treatment'},{v:.6f}"
        for i, v in enumerate(rng.lognormal(5.0, 0.6, 400))
    ]
    rows.append(f"control,{blank}")
    csv = "variant,latency_ms\n" + "\n".join(rows) + "\n"
    out = _analyze(csv, "--primary-metric", "quantile", "--quantile", "0.5")
    assert out["srm"]["observed"] == [200, 200]
    assert out["analysis_settings"]["input_interpretation"]["blank_outcomes"] == {
        "treatment": 0,
        "control": 1,
    }


@pytest.mark.parametrize("blank", BLANKS)
@pytest.mark.parametrize("which", ["numerator", "denominator"])
def test_blank_ratio_cells_skip_the_row(blank, which):
    rows = [f"{'control' if i % 2 else 'treatment'},{i % 5},{1 + i % 3}" for i in range(400)]
    rows.append(f"control,{blank},2" if which == "numerator" else f"control,3,{blank}")
    csv = "variant,clicks,sessions\n" + "\n".join(rows) + "\n"
    out = _analyze(csv, "--primary-metric", "ratio")
    assert out["srm"]["observed"] == [200, 200]
    assert out["analysis_settings"]["input_interpretation"]["blank_outcomes"] == {
        "treatment": 0,
        "control": 1,
    }


def test_no_blank_outcomes_add_no_field_or_flag():
    csv = "variant,converted\n" + "".join(
        f"{'control' if i % 2 else 'treatment'},{i % 3 == 0:d}\n" for i in range(400)
    )
    out = _analyze(csv)
    assert "blank_outcomes" not in out["analysis_settings"]["input_interpretation"]
    assert "blank_outcomes" not in out["risk_flags"]


def test_blank_outcomes_do_not_gate_a_recommendation():
    out = _analyze(_conversion_csv(""), "--recommend")
    assert "blank_outcomes" in out["risk_flags"]
    assert out["recommendation"]["action"] != "investigate_data_quality"


def test_blank_outcomes_do_not_fail_an_aa_check():
    csv = "variant,converted\n" + "".join(
        f"{'control' if i % 2 else 'treatment'},{'' if i < 4 else int(i % 5 == 0)}\n"
        for i in range(2000)
    )
    out = _analyze(csv, "--aa")
    assert "blank_outcomes" in out["risk_flags"]
    assert out["aa_check"]["passed"] is True


def test_blank_conversion_outcomes_are_not_reassigned_by_aa_resampling():
    csv = "variant,converted\n" + "".join(
        f"{'control' if i % 2 else 'treatment'},{'' if i >= 40 else i % 2}\n" for i in range(400)
    )
    out = _analyze(csv, "--aa", "--aa-resamples", "100")
    assert out["aa_check"]["resampling"]["arm_sizes"] == {"treatment": 20, "control": 20}


def test_report_data_quality_section_counts_blank_outcomes(tmp_path):
    report = tmp_path / "report.md"
    _analyze(_conversion_csv(""), report=report)
    section = report.read_text().split("## Data Quality", 1)[1].split("\n## ", 1)[0]
    assert "- Blank outcomes skipped: 3 rows (control 3, treatment 0)" in section


@pytest.mark.parametrize(
    "metric, values",
    [
        ("conversion_rate", ["1", "0", "0"]),
        ("arpu", ["4.5", "0", "1"]),
        ("ratio", ["1,2", "0,1", "2,3"]),
    ],
)
def test_a_stratum_with_only_blank_outcomes_is_skipped(metric, values):
    header = "variant,clicks,sessions,geo" if metric == "ratio" else "variant,outcome,geo"
    blank = ",2" if metric == "ratio" else ""
    rows = [
        f"{'control' if i % 2 else 'treatment'},{values[i % 3]},{'uk' if i < 200 else 'de'}"
        for i in range(400)
    ]
    rows += [f"control,{blank},fr", f"treatment,{blank},fr"]
    csv = header + "\n" + "\n".join(rows) + "\n"
    out = _analyze(csv, "--primary-metric", metric, "--stratum-column", "geo")
    assert [s["name"] for s in out["stratified"]["strata"]] == ["uk", "de"]
    assert out["analysis_settings"]["input_interpretation"]["blank_outcomes"] == {
        "treatment": 1,
        "control": 1,
    }


def test_an_arm_with_only_blank_outcomes_is_an_error_that_says_so():
    csv = "variant,converted\n" + "control,\n" * 5 + "treatment,1\ntreatment,0\n" * 10
    res = CliRunner().invoke(cli, ["analyze", "-", "--no-config", "--method", "fixed"], input=csv)
    assert res.exit_code == 1
    assert "'control' has a blank outcome in all 5 of its rows" in res.output

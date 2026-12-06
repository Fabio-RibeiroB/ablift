"""Within-stratum SRM and covariate imbalance gate the recommendation (#164) and A/A check (#165)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.schemas import get_schema

# No treatment effect: each segment converts at the same rate in both arms, but control is
# 80% mobile and treatment 80% desktop. The pooled arms are 10,000 each, so pooled SRM
# passes while both strata fail theirs.
MIX_CSV = (
    "segment,variant,visitors,conversions\n"
    "mobile,control,8000,400\n"
    "mobile,treatment,2000,100\n"
    "desktop,control,2000,400\n"
    "desktop,treatment,8000,1600\n"
)

# Same 80/20 split inside each segment, every cell converting at 10%.
AA_CSV = (
    "segment,variant,visitors,conversions\n"
    "mobile,control,8000,800\n"
    "mobile,treatment,2000,200\n"
    "desktop,control,2000,200\n"
    "desktop,treatment,8000,800\n"
)

IMBALANCED_COVARIATE = {
    "experiment_name": "imbalanced-covariate",
    "method": "fixed",
    "primary_metric": "arpu",
    "variants": [
        {
            "name": "control",
            "is_control": True,
            "visitors": 5000,
            "revenue_sum": 40000,
            "revenue_sum_squares": 369050,
            "covariate_sum": 50000,
            "covariate_sum_squares": 545000,
            "outcome_covariate_sum": 413500,
        },
        {
            "name": "treatment",
            "visitors": 5000,
            "revenue_sum": 56500,
            "revenue_sum_squares": 687500,
            "covariate_sum": 55000,
            "covariate_sum_squares": 650000,
            "outcome_covariate_sum": 635000,
        },
    ],
}


def _run(args: list[str]) -> dict:
    res = CliRunner().invoke(cli, args)
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert validate_json_schema(data, get_schema("analyze-output")) == []
    return data


@pytest.mark.parametrize("method", ["fixed", "bayesian", "sequential"])
def test_stratum_srm_blocks_ship_recommendation(tmp_path: Path, method: str) -> None:
    src = tmp_path / "mix.csv"
    src.write_text(MIX_CSV, encoding="utf-8")
    data = _run(
        [
            "analyze",
            str(src),
            "--no-config",
            "--method",
            method,
            "--stratum-column",
            "segment",
            "--recommend",
        ]
    )
    rec = data["recommendation"]
    assert data["srm"]["passed"] is True
    assert rec["action"] == "investigate_data_quality"
    assert "stratum_srm_detected" in rec["risk_flags"]
    assert "mobile" in rec["rationale"] and "desktop" in rec["rationale"]
    assert rec["evidence"] == {"kind": "rule", "value": None}
    assert data["risk_flags"] == rec["risk_flags"]


def test_stratum_srm_report_does_not_ship_or_blame_pooled_srm(tmp_path: Path) -> None:
    src = tmp_path / "mix.csv"
    src.write_text(MIX_CSV, encoding="utf-8")
    res = CliRunner().invoke(
        cli,
        [
            "analyze",
            str(src),
            "--no-config",
            "--method",
            "fixed",
            "--stratum-column",
            "segment",
            "--recommend",
            "--output",
            str(tmp_path / "out.json"),
            "--report",
            "-",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Ship `treatment`" not in res.output
    assert (
        "investigate data quality first: a stratum fails its sample ratio check (`stratum_srm_detected`)"
        in res.output
    )


@pytest.mark.parametrize("method", ["fixed", "bayesian"])
def test_covariate_imbalance_blocks_ship_recommendation(tmp_path: Path, method: str) -> None:
    src = tmp_path / "imbalanced.json"
    src.write_text(json.dumps({**IMBALANCED_COVARIATE, "method": method}), encoding="utf-8")
    data = _run(["analyze", str(src), "--no-config", "--recommend"])
    rec = data["recommendation"]
    assert rec["action"] == "investigate_data_quality"
    assert rec["risk_flags"] == ["covariate_imbalance"]
    assert rec["evidence"] == {"kind": "rule", "value": None}
    assert data["risk_flags"] == ["covariate_imbalance"]


def test_balanced_strata_still_ship(tmp_path: Path) -> None:
    src = tmp_path / "balanced.csv"
    src.write_text(
        "segment,variant,visitors,conversions\n"
        "mobile,control,5000,250\n"
        "mobile,treatment,5000,350\n"
        "desktop,control,5000,1000\n"
        "desktop,treatment,5000,1150\n",
        encoding="utf-8",
    )
    data = _run(
        [
            "analyze",
            str(src),
            "--no-config",
            "--method",
            "fixed",
            "--stratum-column",
            "segment",
            "--recommend",
        ]
    )
    assert data["recommendation"]["action"] == "ship_treatment"


@pytest.mark.parametrize("method", ["fixed", "bayesian", "sequential"])
def test_aa_check_fails_on_stratum_srm(tmp_path: Path, method: str) -> None:
    src = tmp_path / "aa.csv"
    src.write_text(AA_CSV, encoding="utf-8")
    data = _run(
        [
            "analyze",
            str(src),
            "--no-config",
            "--method",
            method,
            "--stratum-column",
            "segment",
            "--aa",
        ]
    )
    aa = data["aa_check"]
    assert aa["srm_passed"] is True
    assert aa["srm_failed_strata"] == ["mobile", "desktop"]
    assert aa["passed"] is False
    assert "no SRM" not in aa["reason"]
    assert "mobile" in aa["reason"] and "desktop" in aa["reason"]
    assert data["risk_flags"] == ["stratum_srm_detected", "aa_validation_failed"]


def test_aa_check_lists_no_failed_strata_without_strata(tmp_path: Path) -> None:
    src = tmp_path / "aa.csv"
    src.write_text(
        "variant,visitors,conversions\ncontrol,20000,800\ntreatment,20000,805\n",
        encoding="utf-8",
    )
    data = _run(["analyze", str(src), "--no-config", "--method", "fixed", "--aa"])
    assert data["aa_check"]["srm_failed_strata"] == []
    assert data["aa_check"]["unit_checks_passed"] is None
    assert data["aa_check"]["passed"] is True


def test_stratum_srm_report_without_recommend_warns_on_data_quality(tmp_path: Path) -> None:
    src = tmp_path / "mix.csv"
    src.write_text(MIX_CSV, encoding="utf-8")
    res = CliRunner().invoke(
        cli,
        [
            "analyze",
            str(src),
            "--no-config",
            "--method",
            "fixed",
            "--stratum-column",
            "segment",
            "--output",
            str(tmp_path / "out.json"),
            "--report",
            "-",
        ],
    )
    assert res.exit_code == 0, res.output
    status = next(line for line in res.output.splitlines() if line.startswith("- **Status**"))
    next_step = next(line for line in res.output.splitlines() if line.startswith("- **Next step**"))
    assert "Data quality warning" in status
    assert "`stratum_srm_detected`" in status
    assert "within each stratum" in next_step
    assert "Review the detailed metrics" not in next_step


def test_covariate_imbalance_report_without_recommend_warns_on_data_quality(tmp_path: Path) -> None:
    src = tmp_path / "imbalanced.json"
    src.write_text(json.dumps(IMBALANCED_COVARIATE), encoding="utf-8")
    res = CliRunner().invoke(
        cli,
        [
            "analyze",
            str(src),
            "--no-config",
            "--output",
            str(tmp_path / "out.json"),
            "--report",
            "-",
        ],
    )
    assert res.exit_code == 0, res.output
    status = next(line for line in res.output.splitlines() if line.startswith("- **Status**"))
    next_step = next(line for line in res.output.splitlines() if line.startswith("- **Next step**"))
    assert "Data quality warning" in status
    assert "`covariate_imbalance`" in status
    assert "predates assignment" in next_step
    assert "Review the detailed metrics" not in next_step

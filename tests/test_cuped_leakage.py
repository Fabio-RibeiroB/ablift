"""A CUPED covariate that explains nearly all the outcome looks post-treatment (#156)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from ablift.cli import cli


def _rows_csv(path: Path, *, leak: bool) -> Path:
    """Row-level ARPU with a real +1.0 lift. ``leak`` makes the covariate the outcome itself;
    otherwise it is a pre-period value explaining about half the outcome variance."""
    rng = np.random.default_rng(156)
    lines = ["variant,revenue,covariate"]
    for arm, lift in (("control", 0.0), ("treatment", 1.0)):
        pre = rng.normal(10.0, 2.0, 2000)
        outcome = pre + rng.normal(lift, 2.0, 2000)
        cov = outcome if leak else pre
        lines += [f"{arm},{y:.6f},{x:.6f}" for y, x in zip(outcome, cov, strict=True)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _run(args: list[str]) -> dict:
    res = CliRunner().invoke(cli, args)
    assert res.exit_code == 0, res.output
    return json.loads(res.output)


def _analyze(src: Path, *extra: str) -> dict:
    return _run(
        [
            "analyze",
            str(src),
            "--no-config",
            "--method",
            "fixed",
            "--covariate-column",
            "covariate",
            *extra,
        ]
    )


def test_outcome_as_covariate_is_flagged(tmp_path: Path) -> None:
    data = _analyze(_rows_csv(tmp_path / "leak.csv", leak=True))
    cuped = data["analysis_settings"]["input_interpretation"]["cuped"]
    assert cuped["r_squared"] > 0.999
    assert cuped["covariate_leakage_suspected"] is True
    assert "covariate_leakage" in data["risk_flags"]


def test_outcome_as_covariate_blocks_ship(tmp_path: Path) -> None:
    data = _analyze(_rows_csv(tmp_path / "leak.csv", leak=True), "--recommend")
    rec = data["recommendation"]
    assert rec["action"] == "investigate_data_quality"
    assert "covariate_leakage" in rec["risk_flags"]
    assert "predates assignment" in rec["next_best_action"]
    assert "R^2=1" in rec["rationale"]


def test_outcome_as_covariate_fails_aa(tmp_path: Path) -> None:
    data = _analyze(_rows_csv(tmp_path / "leak.csv", leak=True), "--aa")
    assert data["aa_check"]["passed"] is False
    assert "aa_validation_failed" in data["risk_flags"]


def test_outcome_as_covariate_warns_in_report(tmp_path: Path) -> None:
    report = tmp_path / "report.md"
    _analyze(_rows_csv(tmp_path / "leak.csv", leak=True), "--report", str(report))
    text = report.read_text(encoding="utf-8")
    assert "`covariate_leakage`" in text
    assert "Data quality warning" in text


def test_genuine_pre_period_covariate_is_not_flagged(tmp_path: Path) -> None:
    data = _analyze(_rows_csv(tmp_path / "pre.csv", leak=False), "--recommend")
    cuped = data["analysis_settings"]["input_interpretation"]["cuped"]
    assert 0.3 < cuped["r_squared"] < 0.7
    assert cuped["covariate_leakage_suspected"] is False
    assert "covariate_leakage" not in data["risk_flags"]
    assert data["recommendation"]["action"] != "investigate_data_quality"


@pytest.mark.parametrize("folds", ["2", "5"])
def test_cross_fitted_leak_is_flagged(tmp_path: Path, folds: str) -> None:
    data = _analyze(_rows_csv(tmp_path / "leak.csv", leak=True), "--cuped-folds", folds)
    assert "covariate_leakage" in data["risk_flags"]


def test_aggregated_outcome_as_covariate_is_flagged(tmp_path: Path) -> None:
    variants = []
    for name, n, s, ss in (
        ("control", 1000, 10000.0, 104000.0),
        ("treatment", 1000, 11000.0, 125000.0),
    ):
        variants.append(
            {
                "name": name,
                "is_control": name == "control",
                "visitors": n,
                "revenue_sum": s,
                "revenue_sum_squares": ss,
                "covariate_sum": s,
                "covariate_sum_squares": ss,
                "outcome_covariate_sum": ss,
            }
        )
    src = tmp_path / "agg.json"
    src.write_text(
        json.dumps({"method": "fixed", "primary_metric": "arpu", "variants": variants}),
        encoding="utf-8",
    )
    data = _run(["analyze", str(src), "--no-config"])
    assert "covariate_leakage" in data["risk_flags"]


def test_leakage_alone_does_not_claim_the_arms_differ() -> None:
    from ablift.decision import _assignment_imbalance

    rec = _assignment_imbalance(
        None,
        {"covariate_imbalanced": False, "covariate_leakage_suspected": True, "r_squared": 0.97},
    )
    assert rec is not None
    assert rec.risk_flags == ["covariate_leakage"]
    assert "R^2=0.97" in rec.rationale
    assert "differ in who they hold" not in rec.rationale

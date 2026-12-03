"""Data-quality problems must reach the verdict, not only risk_flags."""

from __future__ import annotations

import json

from click.testing import CliRunner

from ablift.cli import cli

DIRTY = (
    "user_id,group,converted\n"
    + "".join(f"{i},{'control' if i % 2 else 'treatment'},{i % 3 == 0:d}\n" for i in range(400))
    + "1,treatment,0\n"
)


def _run(text: str, *args: str) -> dict:
    res = CliRunner().invoke(cli, ["analyze", "-", "--no-config", *args], input=text)
    assert res.exit_code == 0, res.output
    return json.loads(res.output)


def test_unit_problems_turn_a_recommendation_into_investigate_data_quality():
    out = _run(
        DIRTY,
        "--method",
        "fixed",
        "--recommend",
        "--columns",
        "variant=group,outcome=converted,unit=user_id",
    )
    assert out["recommendation"]["action"] == "investigate_data_quality"
    assert "cross_arm_units" in out["recommendation"]["risk_flags"]


def test_unit_problems_lead_the_report_status(tmp_path):
    report = tmp_path / "r.md"
    res = CliRunner().invoke(
        cli,
        [
            "analyze",
            "-",
            "--no-config",
            "--method",
            "fixed",
            "--report",
            str(report),
            "--columns",
            "variant=group,outcome=converted,unit=user_id",
        ],
        input=DIRTY,
    )
    assert res.exit_code == 0, res.output
    assert "Data quality warning" in report.read_text()


def test_a_guessed_control_is_flagged():
    out = _run("variant,visitors,conversions\n1,1000,60\n0,1000,50\n", "--method", "fixed")
    assert "control_inferred" in out["risk_flags"]
    named = _run("variant,visitors,conversions\ncontrol,1000,60\nb,1000,50\n", "--method", "fixed")
    assert "control_inferred" not in named["risk_flags"]

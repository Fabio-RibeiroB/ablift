"""ROPE gating of the recommendation (issue #157), through the CLI as an agent runs it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from ablift.cli import cli

# 3.0% vs 3.1% on 1M visitors per arm: significant, but a +3.3% relative lift.
TRIVIAL = "variant,visitors,conversions\ncontrol,1000000,30000\ntreatment,1000000,31000\n"
# 3.0% vs 3.6% on 20k per arm: a +20% relative lift.
LARGE = "variant,visitors,conversions\ncontrol,20000,600\ntreatment,20000,720\n"
# A -3.75% relative lift: the interval rules out +5% but reaches under -2%.
FUTILE = "variant,visitors,conversions\ncontrol,40000,4000\ntreatment,40000,3850\n"


def run(csv: str, *args: str) -> Result:
    return CliRunner().invoke(cli, ["analyze", "-", "--no-config", "--recommend", *args], input=csv)


def payload(result: Result) -> dict:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


@pytest.mark.parametrize("method", ["bayesian", "fixed", "sequential"])
def test_trivial_lift_inside_the_rope_does_not_ship(method: str) -> None:
    assert payload(run(TRIVIAL, "--method", method))["recommendation"]["action"] == (
        "ship_treatment"
    )
    for flag, value in (("--rope", "0.005"), ("--relative-rope", "0.07")):
        data = payload(run(TRIVIAL, "--method", method, flag, value))
        comp = data["comparisons"][0]
        assert comp["rope_status"] == "equivalent"
        assert data["recommendation"]["action"] == "do_not_ship"
        assert "ROPE" in data["recommendation"]["rationale"]


@pytest.mark.parametrize("method", ["bayesian", "fixed", "sequential"])
def test_lift_clearing_the_rope_ships(method: str) -> None:
    data = payload(run(LARGE, "--method", method, "--relative-rope", "0.05"))
    assert data["recommendation"]["action"] == "ship_treatment"
    assert data["analysis_settings"]["relative_rope"] == [-0.05, 0.05]


@pytest.mark.parametrize("method", ["bayesian", "fixed", "sequential"])
def test_interval_ruling_out_a_meaningful_lift_is_futile(method: str) -> None:
    data = payload(run(FUTILE, "--method", method, "--relative-rope", "-0.02,0.05"))
    assert data["comparisons"][0]["rope_status"] == "futile"
    assert data["recommendation"]["action"] == "do_not_ship"


def test_significant_lift_below_the_rope_bound_holds_under_sequential() -> None:
    # Significant against 0, but the estimate (+3.3%) has not cleared +5% and the
    # always-valid interval still reaches above it: keep collecting, do not ship.
    data = payload(run(TRIVIAL, "--method", "sequential", "--relative-rope", "0.05"))
    assert data["comparisons"][0]["rope_status"] == "inconclusive"
    assert data["recommendation"]["action"] == "continue_collecting_data"


def test_relative_rope_with_a_zero_control_is_undefined() -> None:
    csv = "variant,visitors,conversions\ncontrol,1000,0\ntreatment,1000,5\n"
    data = payload(run(csv, "--method", "sequential", "--relative-rope", "0.05"))
    assert data["comparisons"][0]["rope_status"] == "undefined"
    assert data["recommendation"]["action"] == "continue_collecting_data"
    assert "relative_rope_undefined" in data["recommendation"]["risk_flags"]


def test_rope_without_recommend_is_reported_only() -> None:
    result = CliRunner().invoke(
        cli, ["analyze", "-", "--no-config", "--method", "fixed", "--rope", "0.005"], input=TRIVIAL
    )
    data = payload(result)
    assert data["recommendation"] is None
    assert data["comparisons"][0]["rope_status"] == "equivalent"


def test_no_rope_reports_null_status() -> None:
    assert payload(run(TRIVIAL, "--method", "fixed"))["comparisons"][0]["rope_status"] is None


def test_rope_and_relative_rope_together_exit_2() -> None:
    result = run(TRIVIAL, "--method", "fixed", "--rope", "0.005", "--relative-rope", "0.05")
    assert result.exit_code == 2
    assert "either --rope or --relative-rope" in result.output


def test_malformed_relative_rope_exits_1() -> None:
    result = run(TRIVIAL, "--method", "fixed", "--relative-rope", "0.05,0.01")
    assert result.exit_code == 1
    assert "--relative-rope requires LOW < HIGH" in result.output


def test_relative_rope_from_config_gates_fixed(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.ablift]\nrelative_rope = [-0.05, 0.05]\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        cli, ["analyze", "-", "--method", "fixed", "--recommend"], input=TRIVIAL
    )
    data = payload(result)
    assert data["analysis_settings"]["relative_rope"] == [-0.05, 0.05]
    assert data["recommendation"]["action"] == "do_not_ship"


def test_relative_rope_with_strata_needs_bayesian() -> None:
    csv = "variant,stratum,visitors,conversions\n" + "".join(
        f"{v},{s},10000,{c}\n"
        for s in ("a", "b")
        for v, c in (("control", 300), ("treatment", 330))
    )
    result = run(csv, "--method", "fixed", "--stratum-column", "stratum", "--relative-rope", "0.05")
    assert result.exit_code == 1
    assert "relative_rope" in result.output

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
    if data["comparisons"][0]["rope_status"] == "above_rope":
        assert "overlaps the ROPE" not in data["recommendation"]["rationale"]


# 3.0% vs 3.6% on 40k per arm (+20% relative lift): significant and clears +16% on the
# estimate / posterior median, while the 95% / always-valid interval still overlaps [-16%, +16%].
INCONCLUSIVE_SHIP = "variant,visitors,conversions\ncontrol,40000,1200\ntreatment,40000,1440\n"


@pytest.mark.parametrize("method", ["bayesian", "fixed", "sequential"])
def test_inconclusive_ship_notes_interval_overlap_in_rationale(method: str) -> None:
    extra = ["--samples", "5000", "--random-seed", "7"] if method == "bayesian" else []
    data = payload(run(INCONCLUSIVE_SHIP, "--method", method, "--relative-rope", "0.16", *extra))
    assert data["comparisons"][0]["rope_status"] == "inconclusive"
    assert data["recommendation"]["action"] == "ship_treatment"
    rationale = data["recommendation"]["rationale"]
    assert "overlaps the ROPE" in rationale
    assert "inconclusive" in rationale.lower()

    # Also verify an above_rope ship does not carry the overlap note.
    clear = payload(run(INCONCLUSIVE_SHIP, "--method", method, "--relative-rope", "0.05", *extra))
    assert clear["comparisons"][0]["rope_status"] == "above_rope"
    assert clear["recommendation"]["action"] == "ship_treatment"
    assert "overlaps the ROPE" not in clear["recommendation"]["rationale"]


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
    assert "--relative-rope requires LOW <= 0 < HIGH" in result.output


@pytest.mark.parametrize("flag", ["--rope", "--relative-rope"])
@pytest.mark.parametrize("bounds", ["-0.05,-0.01", "-0.05,0", "0.01,0.05"])
def test_rope_bounds_outside_zero_straddle_exit_1(flag: str, bounds: str) -> None:
    result = run(TRIVIAL, "--method", "fixed", f"{flag}={bounds}")
    assert result.exit_code == 1, result.output
    assert "LOW <= 0 < HIGH" in result.output


@pytest.mark.parametrize("field", ["rope", "relative_rope"])
@pytest.mark.parametrize("bounds", [[-0.05, -0.01], [-0.05, 0.0], [0.01, 0.05]])
def test_json_rope_bounds_outside_zero_straddle_exit_1(field: str, bounds: list[float]) -> None:
    raw = json.dumps(
        {
            "experiment_name": "rope_bounds",
            "method": "fixed",
            "primary_metric": "conversion_rate",
            field: bounds,
            "variants": [
                {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
                {"name": "treatment", "visitors": 1000, "conversions": 70, "is_control": False},
            ],
        }
    )
    result = CliRunner().invoke(cli, ["analyze", "-", "--no-config"], input=raw)
    assert result.exit_code == 1, result.output
    assert "low <= 0 < high" in result.output


@pytest.mark.parametrize("flag", ["--rope", "--relative-rope"])
@pytest.mark.parametrize(
    "bounds,expected", [("0,0.05", [0.0, 0.05]), ("-0.01,0.05", [-0.01, 0.05])]
)
def test_valid_rope_bounds_are_accepted(flag: str, bounds: str, expected: list[float]) -> None:
    data = payload(run(TRIVIAL, "--method", "fixed", f"{flag}={bounds}"))
    key = "rope" if flag == "--rope" else "relative_rope"
    assert data["analysis_settings"][key] == expected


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
    assert result.exit_code == 2
    assert "--relative-rope" in result.output


def test_group_sequential_rejects_relative_rope_and_accepts_absolute_rope(tmp_path: Path) -> None:
    state_rel = tmp_path / "gs_rel.json"
    res_rel = CliRunner().invoke(
        cli,
        [
            "analyze",
            "-",
            "--no-config",
            "--method",
            "group-sequential",
            "--state",
            str(state_rel),
            "--max-n-total",
            "200000",
            "--relative-rope",
            "0.05",
        ],
        input=LARGE,
    )
    assert res_rel.exit_code == 2
    assert "group-sequential" in res_rel.output
    assert "--relative-rope" in res_rel.output
    assert not state_rel.exists()

    state_abs = tmp_path / "gs_abs.json"
    res_abs = CliRunner().invoke(
        cli,
        [
            "analyze",
            "-",
            "--no-config",
            "--method",
            "group-sequential",
            "--state",
            str(state_abs),
            "--max-n-total",
            "200000",
            "--rope",
            "0.001",
        ],
        input=LARGE,
    )
    data = payload(res_abs)
    assert data["comparisons"][0]["rope_status"] in {
        "above_rope",
        "inconclusive",
        "equivalent",
        "futile",
        "below_rope",
    }


@pytest.mark.parametrize("flag,value", [("--rope", "0.002"), ("--relative-rope", "0.05")])
def test_stratified_bayesian_populates_rope_status_and_overall_probabilities(
    flag: str, value: str
) -> None:
    csv = "variant,stratum,visitors,conversions\n" + "".join(
        f"{v},{s},10000,{c}\n"
        for s in ("a", "b")
        for v, c in (("control", 300), ("treatment", 330))
    )
    result = CliRunner().invoke(
        cli,
        [
            "analyze",
            "-",
            "--no-config",
            "--method",
            "bayesian",
            "--samples",
            "2000",
            "--random-seed",
            "7",
            "--stratum-column",
            "stratum",
            flag,
            value,
        ],
        input=csv,
    )
    data = payload(result)
    strat = data["stratified"]
    for stratum in strat["strata"]:
        comp = stratum["comparisons"][0]
        assert comp["rope_status"] is not None
        assert comp["rope_status"] != "undefined"
        probs = (
            comp["probability_below_rope"],
            comp["probability_in_rope"],
            comp["probability_above_rope"],
        )
        assert all(p is not None for p in probs)
        assert sum(probs) == pytest.approx(1.0, abs=1e-6)
    overall = strat["overall"][0]
    assert overall["rope_status"] is not None
    assert overall["rope_status"] != "undefined"
    overall_probs = (
        overall["probability_below_rope"],
        overall["probability_in_rope"],
        overall["probability_above_rope"],
    )
    assert all(p is not None for p in overall_probs)
    assert sum(overall_probs) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("method", ["fixed", "sequential"])
def test_stratified_frequentist_populates_overall_rope_status(method: str) -> None:
    csv = "variant,stratum,visitors,conversions\n" + "".join(
        f"{v},{s},10000,{c}\n"
        for s in ("a", "b")
        for v, c in (("control", 300), ("treatment", 330))
    )
    result = CliRunner().invoke(
        cli,
        [
            "analyze",
            "-",
            "--no-config",
            "--method",
            method,
            "--stratum-column",
            "stratum",
            "--rope",
            "0.002",
        ],
        input=csv,
    )
    data = payload(result)
    strat = data["stratified"]
    for stratum in strat["strata"]:
        assert stratum["comparisons"][0]["rope_status"] is not None
    assert strat["overall"][0]["rope_status"] is not None

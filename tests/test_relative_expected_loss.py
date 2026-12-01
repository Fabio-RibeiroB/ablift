"""Scale-aware Bayesian expected loss: ``max_relative_expected_loss`` (issue #34).

The relative threshold is a fraction of ``|control value|`` (the observed control rate, mean
or ratio), so the ship rule means the same thing for a 0.03% funnel and a $120 ARPU.
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.engine import analyze, parse_payload
from ablift.planning import bayesian_duration_arpu, bayesian_duration_conversion
from ablift.schemas import get_schema


def _arpu_variants(n: int, means: tuple[float, ...], sd: float, scale: float = 1.0) -> list:
    names = ["control", *(f"v{i}" for i in range(1, len(means)))]
    return [
        {
            "name": name,
            "is_control": i == 0,
            "visitors": n,
            "revenue_sum": n * mean * scale,
            "revenue_sum_squares": ((n - 1) * sd**2 + n * mean**2) * scale**2,
        }
        for i, (name, mean) in enumerate(zip(names, means, strict=True))
    ]


def _conversion_variants(n: int, conversions: tuple[int, ...]) -> list:
    names = ["control", *(f"v{i}" for i in range(1, len(conversions)))]
    return [
        {"name": name, "is_control": i == 0, "visitors": n, "conversions": c}
        for i, (name, c) in enumerate(zip(names, conversions, strict=True))
    ]


# $120 ARPU, treatment +$2.70: P(win) ~0.965 but expected loss ~$0.02, far above the
# absolute default of 0.001 (a tenth of a cent) yet far below 1% of ARPU ($1.20).
ARPU_120_VARIANTS = _arpu_variants(20_000, (120.0, 122.7), 150.0)

# 0.03% funnel, 15 vs 26 conversions in 50k each: P(win) ~0.956 and expected loss ~0.75% of
# the baseline rate; the absolute default (0.001, >3x the baseline itself) never binds.
RARE_SMALL = _conversion_variants(50_000, (15, 26))
# Same baseline with far more data: expected loss ~0.16% of the baseline rate.
RARE_LARGE = _conversion_variants(300_000, (90, 118))


def _run(variants: list, metric: str = "conversion_rate", **policy) -> dict:
    payload = {
        "method": "bayesian",
        "primary_metric": metric,
        "variants": variants,
        "decision_policy": {"enabled": True, **policy},
    }
    return analyze(parse_payload(payload)).to_dict()


def _action(result: dict) -> str:
    return result["recommendation"]["action"]


def _thresholds(result: dict) -> dict:
    return result["analysis_settings"]["decision_policy"]["thresholds"]


# --- the issue's two scenarios -------------------------------------------------------------


def test_arpu_120_borderline_ships_under_relative_threshold_only():
    absolute = _run(ARPU_120_VARIANTS, "arpu")
    relative = _run(ARPU_120_VARIANTS, "arpu", max_relative_expected_loss=0.01)

    assert _action(absolute) == "continue_collecting_data"
    assert _action(relative) == "ship_v1"
    loss = relative["comparisons"][0]["expected_loss"]
    assert 0.001 < loss < 1.2


def test_arpu_120_reports_threshold_kind_and_absolute_equivalent():
    t = _thresholds(_run(ARPU_120_VARIANTS, "arpu", max_relative_expected_loss=0.01))
    assert t["expected_loss_threshold"] == "relative"
    assert t["max_relative_expected_loss"] == 0.01
    assert t["max_expected_loss"] == pytest.approx(1.2)


def test_absolute_threshold_reported_when_neither_given():
    t = _thresholds(_run(ARPU_120_VARIANTS, "arpu"))
    assert t == {
        "bayes_prob_beats_control": 0.95,
        "expected_loss_threshold": "absolute",
        "max_expected_loss": 0.001,
        "max_relative_expected_loss": None,
    }


def test_rare_funnel_absolute_default_is_a_no_op_relative_threshold_binds():
    assert _action(_run(RARE_SMALL)) == "ship_v1"
    assert _action(_run(RARE_SMALL, max_relative_expected_loss=0.005)) == (
        "continue_collecting_data"
    )
    # With more data the same relative threshold is met.
    large = _run(RARE_LARGE, max_relative_expected_loss=0.005)
    assert _action(large) == "ship_v1"
    assert _thresholds(large)["max_expected_loss"] == pytest.approx(0.005 * 90 / 300_000)


# --- unit invariance -----------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-9, 1e-6, 1e-4, 1e-3, 1.0, 1e3, 1e6, 1e9])
def test_relative_decision_is_unit_invariant(scale):
    base = _run(
        _arpu_variants(20_000, (120.0, 122.7), 150.0), "arpu", max_relative_expected_loss=0.01
    )
    scaled = _run(
        _arpu_variants(20_000, (120.0, 122.7), 150.0, scale=scale),
        "arpu",
        max_relative_expected_loss=0.01,
    )
    assert _action(scaled) == _action(base) == "ship_v1"
    assert _thresholds(scaled)["max_expected_loss"] == pytest.approx(1.2 * scale)
    assert scaled["comparisons"][0]["probability_beats_control"] == pytest.approx(
        base["comparisons"][0]["probability_beats_control"], abs=1e-12
    )


@pytest.mark.parametrize("scale", [1e-2, 1e2])
def test_relative_continue_is_unit_invariant(scale):
    # 0.01% of ARPU ($0.012) is below the ~$0.02 expected loss at every scale.
    for s in (1.0, scale):
        result = _run(
            _arpu_variants(20_000, (120.0, 122.7), 150.0, scale=s),
            "arpu",
            max_relative_expected_loss=0.0001,
        )
        assert _action(result) == "continue_collecting_data"


def test_negative_control_value_uses_its_magnitude():
    # Net-refund metric: control mean -120 (losses), treatment less negative.
    result = _run(
        _arpu_variants(20_000, (-120.0, -117.3), 150.0), "arpu", max_relative_expected_loss=0.01
    )
    assert _thresholds(result)["max_expected_loss"] == pytest.approx(1.2)
    assert _action(result) == "ship_v1"


def test_multi_arm_uses_the_single_control_as_baseline():
    result = _run(
        _arpu_variants(20_000, (120.0, 122.7, 119.0), 150.0),
        "arpu",
        max_relative_expected_loss=0.01,
    )
    assert _thresholds(result)["max_expected_loss"] == pytest.approx(1.2)
    assert _action(result) == "ship_v1"


def test_ratio_metric_uses_control_ratio():
    variants = [
        {
            "name": "control",
            "is_control": True,
            "visitors": 5000,
            "numerator_sum": 2500.0,
            "numerator_sum_squares": 3000.0,
            "denominator_sum": 10000.0,
            "denominator_sum_squares": 25000.0,
            "numerator_denominator_sum": 6000.0,
        },
        {
            "name": "v1",
            "visitors": 5000,
            "numerator_sum": 2600.0,
            "numerator_sum_squares": 3100.0,
            "denominator_sum": 10000.0,
            "denominator_sum_squares": 25000.0,
            "numerator_denominator_sum": 6200.0,
        },
    ]
    result = _run(variants, "ratio", max_relative_expected_loss=0.02)
    assert _thresholds(result)["max_expected_loss"] == pytest.approx(0.02 * 0.25)


# --- control value of 0 --------------------------------------------------------------------


def test_zero_control_conversions_never_ship_and_say_why():
    result = _run(_conversion_variants(5_000, (0, 40)), max_relative_expected_loss=0.01)
    rec = result["recommendation"]
    assert rec["action"] == "continue_collecting_data"
    assert "relative_expected_loss_undefined" in rec["risk_flags"]
    assert "relative_expected_loss_undefined" in result["risk_flags"]
    assert "control value is 0" in rec["rationale"]
    assert _thresholds(result)["max_expected_loss"] is None
    assert _thresholds(result)["expected_loss_threshold"] == "relative"


def test_zero_control_does_not_block_a_do_not_ship_verdict():
    result = _run(
        [
            {
                "name": "control",
                "is_control": True,
                "visitors": 5_000,
                "revenue_sum": 0.0,
                "revenue_sum_squares": 20_000.0,
            },
            {
                "name": "v1",
                "visitors": 5_000,
                "revenue_sum": -2_000.0,
                "revenue_sum_squares": 22_000.0,
            },
        ],
        "arpu",
        max_relative_expected_loss=0.01,
    )
    assert _action(result) == "do_not_ship"


def test_zero_control_with_absolute_threshold_is_unaffected():
    result = _run(_conversion_variants(5_000, (0, 40)))
    assert "relative_expected_loss_undefined" not in result["risk_flags"]
    assert _thresholds(result)["max_expected_loss"] == 0.001


# --- validation and mutual exclusion -------------------------------------------------------


def test_payload_rejects_both_thresholds():
    with pytest.raises(ValueError, match="not both"):
        _run(RARE_SMALL, max_expected_loss=0.001, max_relative_expected_loss=0.01)


def test_legacy_decision_thresholds_rejects_both():
    payload = {
        "method": "bayesian",
        "variants": RARE_SMALL,
        "decision_thresholds": {"max_expected_loss": 0.001, "max_relative_expected_loss": 0.01},
    }
    with pytest.raises(ValueError, match="not both"):
        analyze(parse_payload(payload))


def test_legacy_decision_thresholds_accepts_relative():
    payload = {
        "method": "bayesian",
        "variants": RARE_LARGE,
        "decision_thresholds": {"max_relative_expected_loss": 0.005},
    }
    result = analyze(parse_payload(payload)).to_dict()
    assert _thresholds(result)["expected_loss_threshold"] == "relative"


@pytest.mark.parametrize("bad", [-0.01, float("inf"), float("nan"), True, "0.01"])
def test_rejects_invalid_relative_threshold(bad):
    with pytest.raises(ValueError, match="max_relative_expected_loss"):
        _run(RARE_SMALL, max_relative_expected_loss=bad)


def test_output_validates_against_schema():
    schema = get_schema("analyze-output")
    for result in (
        _run(ARPU_120_VARIANTS, "arpu", max_relative_expected_loss=0.01),
        _run(_conversion_variants(5_000, (0, 40)), max_relative_expected_loss=0.01),
        _run(ARPU_120_VARIANTS, "arpu"),
    ):
        assert validate_json_schema(result, schema) == []


def test_input_schema_accepts_relative_threshold():
    payload = {
        "method": "bayesian",
        "variants": RARE_SMALL,
        "decision_policy": {"enabled": True, "max_relative_expected_loss": 0.01},
    }
    assert validate_json_schema(payload, get_schema("analyze-input")) == []


# --- CLI: analyze --------------------------------------------------------------------------


@contextmanager
def _in_dir(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


@pytest.fixture
def workdir():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp).resolve()
        (path / "arpu.json").write_text(
            json.dumps({"primary_metric": "arpu", "variants": ARPU_120_VARIANTS}),
            encoding="utf-8",
        )
        (path / "arpu.csv").write_text(
            "variant,visitors,revenue_sum,revenue_sum_squares\n"
            + "\n".join(
                f"{v['name']},{v['visitors']},{v['revenue_sum']},{v['revenue_sum_squares']}"
                for v in ARPU_120_VARIANTS
            )
            + "\n",
            encoding="utf-8",
        )
        with _in_dir(path):
            yield path


def _invoke(*args: str):
    return CliRunner().invoke(cli, list(args))


def _cli_thresholds(*args: str) -> dict:
    result = _invoke("analyze", *args)
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    return {**_thresholds(out), "action": out["recommendation"]["action"]}


@pytest.mark.parametrize("src", ["arpu.json", "arpu.csv"])
def test_cli_flag_applies_relative_threshold_and_implies_recommend(workdir, src):
    t = _cli_thresholds(src, "--primary-metric", "arpu", "--max-relative-expected-loss", "0.01")
    assert t["expected_loss_threshold"] == "relative"
    assert t["max_expected_loss"] == pytest.approx(1.2)
    assert t["action"] == "ship_v1"


def test_cli_rejects_both_flags_with_usage_error(workdir):
    result = _invoke(
        "analyze", "arpu.json", "--max-expected-loss", "0.5", "--max-relative-expected-loss", "0.01"
    )
    assert result.exit_code == 2
    assert "not both" in result.output


def test_cli_rejects_relative_flag_for_frequentist_methods(workdir):
    result = _invoke(
        "analyze", "arpu.json", "--method", "fixed", "--max-relative-expected-loss", "0.01"
    )
    assert result.exit_code == 2
    assert "--max-relative-expected-loss" in result.output


def test_cli_json_input_with_both_is_a_validation_error(workdir):
    payload = {
        "primary_metric": "arpu",
        "variants": ARPU_120_VARIANTS,
        "decision_policy": {"max_expected_loss": 0.5, "max_relative_expected_loss": 0.01},
    }
    (workdir / "both.json").write_text(json.dumps(payload), encoding="utf-8")
    result = _invoke("analyze", "both.json")
    assert result.exit_code == 1
    assert "not both" in result.output


def test_cli_pyproject_relative_threshold(workdir):
    (workdir / "pyproject.toml").write_text(
        "[tool.ablift.decision_policy]\nenabled = true\nmax_relative_expected_loss = 0.01\n",
        encoding="utf-8",
    )
    for src in ("arpu.json", "arpu.csv"):
        t = _cli_thresholds(src, "--primary-metric", "arpu")
        assert t["expected_loss_threshold"] == "relative"
        assert t["action"] == "ship_v1"


def test_cli_pyproject_with_both_is_an_error(workdir):
    (workdir / "pyproject.toml").write_text(
        "[tool.ablift.decision_policy]\nenabled = true\nmax_expected_loss = 0.5\n"
        "max_relative_expected_loss = 0.01\n",
        encoding="utf-8",
    )
    result = _invoke("analyze", "arpu.json")
    assert result.exit_code == 1
    assert "pyproject.toml" in result.output and "not both" in result.output
    # --no-config is the documented escape hatch.
    assert _invoke("analyze", "arpu.json", "--no-config").exit_code == 0


@pytest.mark.parametrize(
    ("config_key", "flag", "expected_kind"),
    [
        ("max_relative_expected_loss = 0.01", "--max-expected-loss", "absolute"),
        ("max_expected_loss = 0.5", "--max-relative-expected-loss", "relative"),
    ],
)
def test_cli_flag_replaces_the_other_threshold_from_config(
    workdir, config_key, flag, expected_kind
):
    (workdir / "pyproject.toml").write_text(
        f"[tool.ablift.decision_policy]\nenabled = true\n{config_key}\n", encoding="utf-8"
    )
    for src in ("arpu.json", "arpu.csv"):
        t = _cli_thresholds(src, "--primary-metric", "arpu", flag, "0.02")
        assert t["expected_loss_threshold"] == expected_kind


def test_input_file_threshold_replaces_the_other_from_config(workdir):
    (workdir / "pyproject.toml").write_text(
        "[tool.ablift.decision_policy]\nenabled = true\nmax_relative_expected_loss = 0.01\n",
        encoding="utf-8",
    )
    payload = {
        "primary_metric": "arpu",
        "variants": ARPU_120_VARIANTS,
        "decision_policy": {"max_expected_loss": 0.5},
    }
    (workdir / "abs.json").write_text(json.dumps(payload), encoding="utf-8")
    t = _cli_thresholds("abs.json")
    assert t["expected_loss_threshold"] == "absolute"
    assert t["max_expected_loss"] == 0.5


def test_cli_flag_replaces_the_other_threshold_from_input_file(workdir):
    payload = {
        "primary_metric": "arpu",
        "variants": ARPU_120_VARIANTS,
        "decision_policy": {"max_expected_loss": 0.5},
    }
    (workdir / "abs.json").write_text(json.dumps(payload), encoding="utf-8")
    t = _cli_thresholds("abs.json", "--max-relative-expected-loss", "0.01")
    assert t["expected_loss_threshold"] == "relative"


def test_markdown_report_names_the_relative_threshold(workdir):
    result = _invoke(
        "analyze",
        "arpu.json",
        "--max-relative-expected-loss",
        "0.01",
        "--output",
        "out.json",
        "--report",
        "-",
    )
    assert result.exit_code == 0, result.output
    assert "Expected-loss threshold: 1.2 (1% of |control value|)" in result.output


# --- duration planning ---------------------------------------------------------------------


def test_conversion_plan_applies_relative_threshold_to_planned_baseline():
    common: dict[str, Any] = {
        "baseline_rate": 0.04,
        "relative_mde": 0.08,
        "daily_total_traffic": 20_000,
        "max_days": 30,
    }
    relative = bayesian_duration_conversion(**common, max_relative_expected_loss=0.005)
    absolute = bayesian_duration_conversion(**common, max_expected_loss=0.005 * 0.04)
    assert relative.estimated_days == absolute.estimated_days
    assert relative.assumptions["max_expected_loss"] == pytest.approx(0.0002)
    assert relative.assumptions["max_relative_expected_loss"] == 0.005
    assert relative.assumptions["expected_loss_threshold"] == "relative"
    assert absolute.assumptions["expected_loss_threshold"] == "absolute"
    assert absolute.assumptions["max_relative_expected_loss"] is None


@pytest.mark.parametrize("scale", [1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e6])
def test_arpu_plan_is_unit_invariant_under_relative_threshold(scale):
    plan = bayesian_duration_arpu(
        baseline_mean=120.0 * scale,
        baseline_sd=150.0 * scale,
        relative_mde=0.03,
        daily_total_traffic=4_000,
        max_relative_expected_loss=0.001,
        max_days=40,
    )
    ref = bayesian_duration_arpu(
        baseline_mean=120.0,
        baseline_sd=150.0,
        relative_mde=0.03,
        daily_total_traffic=4_000,
        max_relative_expected_loss=0.001,
        max_days=40,
    )
    assert plan.estimated_days == ref.estimated_days
    assert plan.estimated_days is not None
    assert plan.assumptions["max_expected_loss"] == pytest.approx(0.12 * scale)


def test_plan_rejects_both_thresholds():
    with pytest.raises(ValueError, match="not both"):
        bayesian_duration_conversion(
            baseline_rate=0.04,
            relative_mde=0.08,
            daily_total_traffic=20_000,
            max_expected_loss=0.001,
            max_relative_expected_loss=0.01,
        )


def test_plan_and_analysis_report_the_same_cutoff(workdir):
    plan = _invoke(
        "duration",
        "--method",
        "bayesian",
        "--metric",
        "arpu",
        "--baseline-mean",
        "120",
        "--baseline-sd",
        "150",
        "--relative-mde",
        "0.03",
        "--daily-traffic",
        "4000",
        "--max-relative-expected-loss",
        "0.01",
        "--max-days",
        "20",
    )
    assert plan.exit_code == 0, plan.output
    planned = json.loads(plan.output)["assumptions"]
    analysed = _cli_thresholds("arpu.json", "--max-relative-expected-loss", "0.01")
    # The analysis data has a $120 control mean, the plan's baseline.
    assert planned["max_expected_loss"] == pytest.approx(analysed["max_expected_loss"])
    assert planned["max_relative_expected_loss"] == analysed["max_relative_expected_loss"]


def test_duration_cli_rejects_both_flags(workdir):
    result = _invoke(
        "duration",
        "--method",
        "bayesian",
        "--baseline-rate",
        "0.04",
        "--relative-mde",
        "0.08",
        "--daily-traffic",
        "20000",
        "--max-expected-loss",
        "0.001",
        "--max-relative-expected-loss",
        "0.01",
    )
    assert result.exit_code == 2
    assert "not both" in result.output


def test_duration_input_file_with_both_is_a_usage_error(workdir):
    (workdir / "plan.json").write_text(
        json.dumps(
            {
                "method": "bayesian",
                "baseline_rate": 0.04,
                "relative_mde": 0.08,
                "daily_traffic": 20_000,
                "max_expected_loss": 0.001,
                "max_relative_expected_loss": 0.01,
            }
        ),
        encoding="utf-8",
    )
    result = _invoke("duration", "--input", "plan.json")
    assert result.exit_code == 2
    assert "not both" in result.output


def test_duration_flag_replaces_the_other_threshold_from_input_file(workdir):
    (workdir / "plan.json").write_text(
        json.dumps(
            {
                "method": "bayesian",
                "baseline_rate": 0.04,
                "relative_mde": 0.08,
                "daily_traffic": 20_000,
                "max_days": 10,
                "max_expected_loss": 0.001,
            }
        ),
        encoding="utf-8",
    )
    result = _invoke("duration", "--input", "plan.json", "--max-relative-expected-loss", "0.01")
    assert result.exit_code == 0, result.output
    assumptions = json.loads(result.output)["assumptions"]
    assert assumptions["expected_loss_threshold"] == "relative"
    assert assumptions["max_expected_loss"] == pytest.approx(0.0004)


def test_duration_relative_flag_rejected_for_frequentist_methods(workdir):
    result = _invoke(
        "duration",
        "--method",
        "fixed",
        "--baseline-rate",
        "0.04",
        "--relative-mde",
        "0.08",
        "--daily-traffic",
        "20000",
        "--max-relative-expected-loss",
        "0.01",
    )
    assert result.exit_code == 2
    assert "--max-relative-expected-loss" in result.output

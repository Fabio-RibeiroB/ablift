from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.engine import analyze, compute_input_hash, parse_payload, validate_analysis_input
from ablift.models import AnalysisInput, DecisionPolicy, VariantInput
from ablift.reporting import build_markdown_report
from ablift.schemas import get_schema

ISO_UTC_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def _base_conversion_payload(**overrides: object) -> dict:
    payload: dict = {
        "experiment_name": "checkout_exp",
        "method": "fixed",
        "primary_metric": "conversion_rate",
        "alpha": 0.05,
        "variants": [
            {"name": "control", "visitors": 20000, "conversions": 800, "is_control": True},
            {"name": "treatment", "visitors": 20000, "conversions": 805, "is_control": False},
        ],
    }
    payload.update(overrides)
    return payload


def _base_arpu_payload(
    *,
    method: str = "fixed",
    ctrl_mean: float = 10.0,
    trt_mean: float = 10.02,
    sd: float = 5.0,
    n: int = 2000,
    **overrides: object,
) -> dict:
    def arm(name: str, mean: float, is_control: bool) -> dict:
        ss = n * (mean * mean) + (n - 1) * (sd * sd) if sd > 0 else n * (mean * mean)
        return {
            "name": name,
            "visitors": n,
            "revenue_sum": n * mean,
            "revenue_sum_squares": ss,
            "is_control": is_control,
        }

    payload: dict = {
        "experiment_name": "arpu_exp",
        "method": method,
        "primary_metric": "arpu",
        "alpha": 0.05,
        "variants": [arm("control", ctrl_mean, True), arm("treatment", trt_mean, False)],
    }
    if method == "bayesian":
        payload["samples"] = 4000
        payload["random_seed"] = 7
    payload.update(overrides)
    return payload


def _cuped_payload(*, imbalanced: bool = False, method: str = "fixed") -> dict:
    n = 1000
    # Control covariate mean = 10.0, sd = 2.0; treatment = 10.01 (balanced) or 12.0 (imbalanced)
    ctrl_x_mean = 10.0
    trt_x_mean = 12.0 if imbalanced else 10.01
    x_sd = 2.0
    y_sd = 4.0
    rho = 0.6

    def arm(name: str, x_mean: float, y_mean: float, is_control: bool) -> dict:
        x_ss = n * (x_mean**2) + (n - 1) * (x_sd**2)
        y_ss = n * (y_mean**2) + (n - 1) * (y_sd**2)
        xy = n * x_mean * y_mean + (n - 1) * (rho * x_sd * y_sd)
        return {
            "name": name,
            "visitors": n,
            "revenue_sum": n * y_mean,
            "revenue_sum_squares": y_ss,
            "covariate_sum": n * x_mean,
            "covariate_sum_squares": x_ss,
            "outcome_covariate_sum": xy,
            "is_control": is_control,
        }

    return {
        "experiment_name": "cuped_exp",
        "method": method,
        "primary_metric": "arpu",
        "alpha": 0.05,
        "variants": [
            arm("control", ctrl_x_mean, 20.0, True),
            arm("treatment", trt_x_mean, 20.02, False),
        ],
    }


# ---------------------------------------------------------------------------
# 1. Look identity (input_hash, look_id, run_at)
# ---------------------------------------------------------------------------


class TestLookIdentity:
    def test_python_same_data_different_look_id_same_hash_and_deterministic(self):
        p1 = _base_conversion_payload(look_id="day-1")
        p2 = _base_conversion_payload(look_id="day-2")
        r1 = analyze(parse_payload(p1))
        r2 = analyze(parse_payload(p2))

        assert SHA256_RE.match(r1.analysis_settings.input_hash)
        assert r1.analysis_settings.input_hash == r2.analysis_settings.input_hash
        assert r1.analysis_settings.look_id == "day-1"
        assert r2.analysis_settings.look_id == "day-2"
        assert r1.analysis_settings.run_at is None
        assert r2.analysis_settings.run_at is None

        # Pure-Python to_dict() remains 100% deterministic across calls.
        assert r1.to_dict() == analyze(parse_payload(p1)).to_dict()

    def test_input_hash_ignores_input_interpretation_and_changes_with_data_or_settings(self):
        inp_a = parse_payload(
            _base_conversion_payload(input_interpretation={"source_type": "json", "path": "a.json"})
        )
        inp_b = parse_payload(
            _base_conversion_payload(
                input_interpretation={"source_type": "csv", "path": "other/b.csv"}
            )
        )
        assert compute_input_hash(inp_a) == compute_input_hash(inp_b)

        inp_changed_data = parse_payload(
            _base_conversion_payload(
                variants=[
                    {"name": "control", "visitors": 20000, "conversions": 800, "is_control": True},
                    {
                        "name": "treatment",
                        "visitors": 20000,
                        "conversions": 806,
                        "is_control": False,
                    },
                ]
            )
        )
        assert compute_input_hash(inp_a) != compute_input_hash(inp_changed_data)

        inp_changed_alpha = parse_payload(_base_conversion_payload(alpha=0.01))
        assert compute_input_hash(inp_a) != compute_input_hash(inp_changed_alpha)

    def test_cli_sets_run_at_and_echoes_distinct_look_id_with_same_input_hash(self, tmp_path: Path):
        src = tmp_path / "exp.json"
        src.write_text(json.dumps(_base_conversion_payload(method="sequential")), encoding="utf-8")
        runner = CliRunner()

        res1 = runner.invoke(cli, ["analyze", str(src), "--no-config", "--look-id", "day-1"])
        res2 = runner.invoke(cli, ["analyze", str(src), "--no-config", "--look-id", "  day-2  "])
        assert res1.exit_code == 0, res1.output
        assert res2.exit_code == 0, res2.output

        d1, d2 = json.loads(res1.output), json.loads(res2.output)
        s1, s2 = d1["analysis_settings"], d2["analysis_settings"]
        assert s1["input_hash"] == s2["input_hash"]
        assert SHA256_RE.match(s1["input_hash"])
        assert s1["look_id"] == "day-1"
        assert s2["look_id"] == "day-2"
        assert ISO_UTC_RE.match(s1["run_at"])
        assert ISO_UTC_RE.match(s2["run_at"])

        schema = get_schema("analyze-output")
        assert validate_json_schema(d1, schema) == []
        assert validate_json_schema(d2, schema) == []

    def test_cli_look_id_works_with_csv_input(self, tmp_path: Path):
        csv_path = tmp_path / "exp.csv"
        csv_path.write_text(
            "variant,visitors,conversions\ncontrol,5000,200\ntreatment,5000,210\n",
            encoding="utf-8",
        )
        runner = CliRunner()
        res = runner.invoke(
            cli, ["analyze", str(csv_path), "--method", "sequential", "--look-id", "week-1"]
        )
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert data["analysis_settings"]["look_id"] == "week-1"
        assert SHA256_RE.match(data["analysis_settings"]["input_hash"])
        assert ISO_UTC_RE.match(data["analysis_settings"]["run_at"])

    @pytest.mark.parametrize("bad_look_id", ["", "   ", 123, True, ["day-1"]])
    def test_invalid_look_id_rejected_in_python(self, bad_look_id: object):
        with pytest.raises(ValueError, match="look_id"):
            parse_payload(_base_conversion_payload(look_id=bad_look_id))

        inp = AnalysisInput(
            experiment_name="x",
            method="fixed",
            primary_metric="conversion_rate",
            variants=[
                VariantInput(name="control", visitors=100, conversions=10, is_control=True),
                VariantInput(name="treatment", visitors=100, conversions=12, is_control=False),
            ],
            look_id=cast(Any, bad_look_id),
        )
        with pytest.raises(ValueError, match="look_id"):
            analyze(inp)

    @pytest.mark.parametrize("bad_flag", ["", "   "])
    def test_invalid_look_id_rejected_on_cli(self, tmp_path: Path, bad_flag: str):
        src = tmp_path / "exp.json"
        src.write_text(json.dumps(_base_conversion_payload()), encoding="utf-8")
        res = CliRunner().invoke(cli, ["analyze", str(src), "--look-id", bad_flag])
        assert res.exit_code == 2
        assert "--look-id" in res.output


# ---------------------------------------------------------------------------
# 2. Fixed-horizon peeking warning (fixed_horizon_peeking)
# ---------------------------------------------------------------------------


class TestFixedHorizonPeekingWarning:
    def test_fixed_with_look_id_flags_peeking_and_propagates_to_recommendation(
        self, tmp_path: Path
    ):
        src = tmp_path / "exp.json"
        src.write_text(json.dumps(_base_conversion_payload(method="fixed")), encoding="utf-8")
        runner = CliRunner()

        res = runner.invoke(
            cli,
            ["analyze", str(src), "--no-config", "--look-id", "day-2", "--recommend"],
        )
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert "fixed_horizon_peeking" in data["risk_flags"]
        assert data["recommendation"] is not None
        assert "fixed_horizon_peeking" in data["recommendation"]["risk_flags"]

    def test_fixed_without_look_id_does_not_flag_peeking(self):
        result = analyze(parse_payload(_base_conversion_payload(method="fixed")))
        assert "fixed_horizon_peeking" not in result.risk_flags

    @pytest.mark.parametrize("method", ["sequential", "bayesian"])
    def test_sequential_and_bayesian_with_look_id_do_not_flag_peeking(self, method: str):
        payload = _base_conversion_payload(method=method, look_id="day-2")
        if method == "bayesian":
            payload["samples"] = 1000
        result = analyze(parse_payload(payload))
        assert "fixed_horizon_peeking" not in result.risk_flags


class TestBayesianRepeatedLooksWarning:
    """#176: stopping a Bayesian test the first look its thresholds are met ships A/A changes
    about four times as often as deciding once, so a tagged look is flagged."""

    def test_bayesian_with_look_id_flags_repeated_looks_and_rewords_next_step(self, tmp_path: Path):
        src = tmp_path / "exp.json"
        payload = _base_conversion_payload(method="bayesian", samples=1000, random_seed=7)
        src.write_text(json.dumps(payload), encoding="utf-8")

        res = CliRunner().invoke(
            cli,
            ["analyze", str(src), "--no-config", "--look-id", "day-2", "--recommend"],
        )
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert "bayesian_repeated_looks" in data["risk_flags"]
        assert "fixed_horizon_peeking" not in data["risk_flags"]
        rec = data["recommendation"]
        assert rec["action"] == "continue_collecting_data"
        assert "bayesian_repeated_looks" in rec["risk_flags"]
        assert "until decision thresholds are reached" not in rec["next_best_action"]
        assert "--method sequential" in rec["next_best_action"]

    def test_bayesian_continue_report_does_not_repeat_duration_advice(self, tmp_path: Path):
        payload = _base_conversion_payload(method="bayesian", samples=1000, look_id="day-2")
        src = tmp_path / "exp.json"
        src.write_text(json.dumps(payload), encoding="utf-8")
        res = CliRunner().invoke(
            cli,
            [
                "analyze",
                str(src),
                "--no-config",
                "--recommend",
                "--output",
                str(tmp_path / "out.json"),
                "--report",
                "-",
            ],
        )
        assert res.exit_code == 0, res.output
        next_step = next(
            line for line in res.output.splitlines() if line.startswith("- **Next step**")
        )
        assert next_step.count("ablift duration") == 1

    def test_validate_only_flags_bayesian_repeated_looks(self):
        payload = _base_conversion_payload(method="bayesian", look_id="day-2")
        out = validate_analysis_input(parse_payload(payload))
        assert "bayesian_repeated_looks" in out["risk_flags"]

    @pytest.mark.parametrize("method", ["sequential", "fixed"])
    def test_other_methods_with_look_id_do_not_flag_bayesian_repeated_looks(self, method: str):
        result = analyze(parse_payload(_base_conversion_payload(method=method, look_id="day-2")))
        assert "bayesian_repeated_looks" not in result.risk_flags

    def test_bayesian_without_look_id_does_not_flag_repeated_looks(self):
        payload = _base_conversion_payload(method="bayesian", samples=1000)
        result = analyze(parse_payload(payload))
        assert "bayesian_repeated_looks" not in result.risk_flags


# ---------------------------------------------------------------------------
# 3. Validate-only / dry-run mode (--validate-only)
# ---------------------------------------------------------------------------


class TestValidateOnlyMode:
    def test_validate_only_skips_bayesian_inference_and_matches_schema(self, tmp_path: Path):
        payload = _base_conversion_payload(method="bayesian", samples=500000, look_id="pre-flight")
        src = tmp_path / "exp.json"
        src.write_text(json.dumps(payload), encoding="utf-8")

        runner = CliRunner()
        with (
            patch("ablift.engine.analyze") as mocked_analyze,
            patch("numpy.random.default_rng") as mocked_rng,
        ):
            res = runner.invoke(cli, ["analyze", str(src), "--no-config", "--validate-only"])

        assert res.exit_code == 0, res.output
        mocked_analyze.assert_not_called()
        mocked_rng.assert_not_called()

        data = json.loads(res.output)
        assert validate_json_schema(data, get_schema("validate-output")) == []
        assert data["valid"] is True
        assert data["experiment_name"] == "checkout_exp"
        assert data["method"] == "bayesian"
        assert data["primary_metric"] == "conversion_rate"
        assert data["control_variant"] == "control"
        assert data["look_id"] == "pre-flight"
        assert SHA256_RE.match(data["input_hash"])
        assert ISO_UTC_RE.match(data["run_at"])
        assert "comparisons" not in data
        assert "recommendation" not in data
        assert data["srm"]["passed"] is True
        assert data["cuped"] is None
        assert data["arpu_tail_diagnostics"] is None
        assert data["risk_flags"] == ["bayesian_repeated_looks"]

    def test_validate_only_surfaces_srm_cuped_tail_and_peeking_risk_flags(self):
        # SRM + fixed_horizon_peeking + sparse_conversions
        sparse_srm = parse_payload(
            {
                "experiment_name": "sparse_srm",
                "method": "fixed",
                "look_id": "day-1",
                "variants": [
                    {"name": "control", "visitors": 5000, "conversions": 1, "is_control": True},
                    {"name": "treatment", "visitors": 3000, "conversions": 1, "is_control": False},
                ],
            }
        )
        out = validate_analysis_input(sparse_srm)
        assert validate_json_schema(out, get_schema("validate-output")) == []
        assert out["srm"]["passed"] is False
        assert "srm_detected" in out["risk_flags"]
        assert "sparse_conversions" in out["risk_flags"]
        assert "fixed_horizon_peeking" in out["risk_flags"]
        assert out["run_at"] is None

        # CUPED covariate imbalance
        cuped_out = validate_analysis_input(parse_payload(_cuped_payload(imbalanced=True)))
        assert validate_json_schema(cuped_out, get_schema("validate-output")) == []
        assert cuped_out["cuped"] is not None
        assert cuped_out["cuped"]["covariate_imbalanced"] is True
        assert "covariate_imbalance" in cuped_out["risk_flags"]

        # Heavy-tailed ARPU (CV > 3.0) + single-visitor Bayesian ARPU
        heavy_arpu = parse_payload(
            _base_arpu_payload(method="fixed", ctrl_mean=1.0, trt_mean=1.0, sd=10.0)
        )
        heavy_out = validate_analysis_input(heavy_arpu)
        assert heavy_out["arpu_tail_diagnostics"] is not None
        assert heavy_out["arpu_tail_diagnostics"]["heavy_tailed"] is True
        assert "heavy_tailed_revenue" in heavy_out["risk_flags"]

        single_visitor_arpu = parse_payload(
            {
                "experiment_name": "tiny_arpu",
                "method": "bayesian",
                "primary_metric": "arpu",
                "variants": [
                    {
                        "name": "control",
                        "visitors": 1,
                        "revenue_sum": 10.0,
                        "revenue_sum_squares": 100.0,
                        "is_control": True,
                    },
                    {
                        "name": "treatment",
                        "visitors": 50,
                        "revenue_sum": 500.0,
                        "revenue_sum_squares": 6000.0,
                        "is_control": False,
                    },
                ],
            }
        )
        tiny_out = validate_analysis_input(single_visitor_arpu)
        assert "insufficient_arpu_variance" in tiny_out["risk_flags"]

    def test_validate_only_csv_and_malformed_input(self, tmp_path: Path):
        csv_path = tmp_path / "good.csv"
        csv_path.write_text(
            "variant,visitors,conversions\ncontrol,1000,50\ntreatment,1000,55\n",
            encoding="utf-8",
        )
        runner = CliRunner()
        res = runner.invoke(cli, ["analyze", str(csv_path), "--validate-only"])
        assert res.exit_code == 0, res.output
        assert validate_json_schema(json.loads(res.output), get_schema("validate-output")) == []

        bad = tmp_path / "bad.json"
        bad.write_text(
            json.dumps(
                {
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 100,
                            "conversions": 150,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 100,
                            "conversions": 10,
                            "is_control": False,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        bad_res = runner.invoke(cli, ["analyze", str(bad), "--validate-only"])
        assert bad_res.exit_code == 1
        assert "Error" in bad_res.output

    def test_validate_only_state_is_read_only(self, tmp_path: Path):
        state_path = tmp_path / "seq.state.json"
        day1 = tmp_path / "day1.json"
        day2 = tmp_path / "day2.json"
        day_smaller = tmp_path / "smaller.json"

        day1.write_text(
            json.dumps(
                _base_conversion_payload(
                    method="sequential",
                    variants=[
                        {
                            "name": "control",
                            "visitors": 1000,
                            "conversions": 50,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 1000,
                            "conversions": 55,
                            "is_control": False,
                        },
                    ],
                )
            ),
            encoding="utf-8",
        )
        day2.write_text(
            json.dumps(
                _base_conversion_payload(
                    method="sequential",
                    variants=[
                        {
                            "name": "control",
                            "visitors": 2000,
                            "conversions": 100,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 2000,
                            "conversions": 115,
                            "is_control": False,
                        },
                    ],
                )
            ),
            encoding="utf-8",
        )
        day_smaller.write_text(
            json.dumps(
                _base_conversion_payload(
                    method="sequential",
                    variants=[
                        {"name": "control", "visitors": 500, "conversions": 25, "is_control": True},
                        {
                            "name": "treatment",
                            "visitors": 500,
                            "conversions": 30,
                            "is_control": False,
                        },
                    ],
                )
            ),
            encoding="utf-8",
        )

        runner = CliRunner()
        # 1) Missing state file must NOT be created by --validate-only
        res0 = runner.invoke(
            cli,
            [
                "analyze",
                str(day1),
                "--method",
                "sequential",
                "--state",
                str(state_path),
                "--validate-only",
            ],
        )
        assert res0.exit_code == 0, res0.output
        assert not state_path.exists()

        # 2) Record look 1 normally
        rec1 = runner.invoke(
            cli, ["analyze", str(day1), "--method", "sequential", "--state", str(state_path)]
        )
        assert rec1.exit_code == 0, rec1.output
        state_before = state_path.read_text(encoding="utf-8")

        # 3) Validating look 2 succeeds and does NOT mutate state file
        res2 = runner.invoke(
            cli,
            [
                "analyze",
                str(day2),
                "--method",
                "sequential",
                "--state",
                str(state_path),
                "--validate-only",
            ],
        )
        assert res2.exit_code == 0, res2.output
        assert state_path.read_text(encoding="utf-8") == state_before

        # 4) Validating decreasing counts fails without mutating state file
        res_bad = runner.invoke(
            cli,
            [
                "analyze",
                str(day_smaller),
                "--method",
                "sequential",
                "--state",
                str(state_path),
                "--validate-only",
            ],
        )
        assert res_bad.exit_code == 1
        assert state_path.read_text(encoding="utf-8") == state_before

        # 5) Validating decreasing counts with --force surfaces state_mismatch without mutating state file
        res_forced = runner.invoke(
            cli,
            [
                "analyze",
                str(day_smaller),
                "--method",
                "sequential",
                "--state",
                str(state_path),
                "--force",
                "--validate-only",
            ],
        )
        assert res_forced.exit_code == 0, res_forced.output
        assert "state_mismatch" in json.loads(res_forced.output)["risk_flags"]
        assert state_path.read_text(encoding="utf-8") == state_before

    def test_validate_only_rejects_report_and_aa(self, tmp_path: Path):
        src = tmp_path / "exp.json"
        src.write_text(json.dumps(_base_conversion_payload()), encoding="utf-8")
        runner = CliRunner()

        r1 = runner.invoke(
            cli, ["analyze", str(src), "--validate-only", "--report", str(tmp_path / "r.md")]
        )
        assert r1.exit_code == 2
        assert "--report" in r1.output

        r2 = runner.invoke(cli, ["analyze", str(src), "--validate-only", "--aa"])
        assert r2.exit_code == 2
        assert "--aa" in r2.output


# ---------------------------------------------------------------------------
# 4. A/A / pre-period validation mode (--aa)
# ---------------------------------------------------------------------------


class TestAaValidationMode:
    @pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
    def test_aa_passes_on_null_conversion_rate_across_methods(self, tmp_path: Path, method: str):
        payload = _base_conversion_payload(method=method)
        if method == "bayesian":
            payload["samples"] = 4000
            payload["random_seed"] = 7
        src = tmp_path / f"aa_{method}.json"
        src.write_text(json.dumps(payload), encoding="utf-8")

        res = CliRunner().invoke(cli, ["analyze", str(src), "--no-config", "--aa"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert validate_json_schema(data, get_schema("analyze-output")) == []
        assert data["recommendation"] is None
        aa = data["aa_check"]
        assert aa is not None
        assert aa["srm_passed"] is True
        assert aa["covariate_balanced"] is None
        assert aa["flagged_variants"] == []
        assert aa["null_preserved"] is True
        assert aa["passed"] is True
        assert "aa_validation_failed" not in data["risk_flags"]

    @pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
    def test_aa_passes_on_null_arpu_across_methods(self, method: str):
        result = analyze(parse_payload(_base_arpu_payload(method=method)), aa_mode=True)
        assert validate_json_schema(result.to_dict(), get_schema("analyze-output")) == []
        assert result.recommendation is None
        assert result.aa_check is not None
        assert result.aa_check["passed"] is True
        assert result.aa_check["null_preserved"] is True
        assert "aa_validation_failed" not in result.risk_flags

    @pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
    def test_aa_passes_on_identical_zero_variance_arpu_arms(self, method: str):
        # Identical zero-variance arms (e.g. every visitor spent 7.0) have P(beats) == 0.0
        # and absolute_lift == ci_low == ci_high == 0.0 — exact null equality, NOT a failure.
        payload = _base_arpu_payload(method=method, ctrl_mean=7.0, trt_mean=7.0, sd=0.0, n=500)
        result = analyze(parse_payload(payload), aa_mode=True)
        assert result.aa_check is not None
        assert result.aa_check["flagged_variants"] == []
        assert result.aa_check["null_preserved"] is True
        assert result.aa_check["passed"] is True
        assert "aa_validation_failed" not in result.risk_flags

    def test_aa_fails_on_srm(self, tmp_path: Path):
        payload = _base_conversion_payload(
            method="fixed",
            variants=[
                {"name": "control", "visitors": 20000, "conversions": 800, "is_control": True},
                {"name": "treatment", "visitors": 18000, "conversions": 720, "is_control": False},
            ],
        )
        src = tmp_path / "srm_aa.json"
        src.write_text(json.dumps(payload), encoding="utf-8")

        res = CliRunner().invoke(cli, ["analyze", str(src), "--no-config", "--aa"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert data["aa_check"]["srm_passed"] is False
        assert data["aa_check"]["null_preserved"] is True
        assert data["aa_check"]["passed"] is False
        assert "srm_detected" in data["risk_flags"]
        assert "aa_validation_failed" in data["risk_flags"]

    @pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
    def test_aa_fails_on_injected_effect_across_methods(self, method: str):
        payload = _base_conversion_payload(
            method=method,
            variants=[
                {"name": "control", "visitors": 20000, "conversions": 800, "is_control": True},
                {"name": "treatment", "visitors": 20000, "conversions": 1000, "is_control": False},
            ],
        )
        if method == "bayesian":
            payload["samples"] = 4000
            payload["random_seed"] = 7
        result = analyze(parse_payload(payload), aa_mode=True)
        assert result.aa_check is not None
        assert result.aa_check["srm_passed"] is True
        assert result.aa_check["flagged_variants"] == ["treatment"]
        assert result.aa_check["null_preserved"] is False
        assert result.aa_check["passed"] is False
        assert "aa_validation_failed" in result.risk_flags

    def test_aa_fails_on_negative_bayesian_effect(self):
        payload = _base_conversion_payload(
            method="bayesian",
            samples=4000,
            random_seed=7,
            variants=[
                {"name": "control", "visitors": 20000, "conversions": 1000, "is_control": True},
                {"name": "treatment", "visitors": 20000, "conversions": 800, "is_control": False},
            ],
        )
        result = analyze(parse_payload(payload), aa_mode=True)
        assert result.aa_check is not None
        assert result.aa_check["flagged_variants"] == ["treatment"]
        assert result.aa_check["passed"] is False
        assert "aa_validation_failed" in result.risk_flags

    def test_aa_cuped_balanced_passes_and_imbalanced_fails(self):
        ok_res = analyze(parse_payload(_cuped_payload(imbalanced=False)), aa_mode=True)
        assert ok_res.aa_check is not None
        assert ok_res.aa_check["covariate_balanced"] is True
        assert ok_res.aa_check["passed"] is True

        bad_res = analyze(parse_payload(_cuped_payload(imbalanced=True)), aa_mode=True)
        assert bad_res.aa_check is not None
        assert bad_res.aa_check["covariate_balanced"] is False
        assert bad_res.aa_check["passed"] is False
        assert "covariate_imbalance" in bad_res.risk_flags
        assert "aa_validation_failed" in bad_res.risk_flags

    def test_aa_bayesian_respects_alpha_threshold(self):
        # Moderate difference where P(beats control) is around ~0.92 (inside 95% CI for alpha=0.05,
        # outside 80% CI for alpha=0.20).
        payload = _base_conversion_payload(
            method="bayesian",
            samples=8000,
            random_seed=7,
            variants=[
                {"name": "control", "visitors": 5000, "conversions": 200, "is_control": True},
                {"name": "treatment", "visitors": 5000, "conversions": 230, "is_control": False},
            ],
        )
        res_05 = analyze(parse_payload({**payload, "alpha": 0.05}), aa_mode=True)
        prob = res_05.comparisons[0].probability_beats_control
        assert prob is not None and 0.90 < prob < 0.975
        assert res_05.aa_check is not None
        assert res_05.aa_check["passed"] is True

        res_20 = analyze(parse_payload({**payload, "alpha": 0.20}), aa_mode=True)
        assert res_20.aa_check is not None
        assert res_20.aa_check["passed"] is False
        assert res_20.aa_check["flagged_variants"] == ["treatment"]

    def test_aa_disables_decision_policy_from_json_and_config(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        payload = _base_conversion_payload(
            method="fixed",
            decision_policy={"enabled": True},
        )
        src = tmp_path / "exp.json"
        src.write_text(json.dumps(payload), encoding="utf-8")

        res = CliRunner().invoke(cli, ["analyze", str(src), "--no-config", "--aa"])
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        assert data["recommendation"] is None
        assert data["analysis_settings"]["decision_policy"]["enabled"] is False

        # Config-enabled decision_policy in pyproject.toml is also disabled under --aa
        (tmp_path / "pyproject.toml").write_text(
            "[tool.ablift.decision_policy]\nenabled = true\n", encoding="utf-8"
        )
        plain_src = tmp_path / "plain.json"
        plain_src.write_text(json.dumps(_base_conversion_payload(method="fixed")), encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        cfg_res = CliRunner().invoke(cli, ["analyze", str(plain_src), "--aa"])
        assert cfg_res.exit_code == 0, cfg_res.output
        cfg_data = json.loads(cfg_res.output)
        assert cfg_data["recommendation"] is None
        assert cfg_data["analysis_settings"]["decision_policy"]["enabled"] is False

        # Also in pure Python
        inp = parse_payload(_base_conversion_payload(method="fixed"))
        inp.decision_policy = DecisionPolicy(enabled=True, thresholds=None, source="input")
        py_res = analyze(inp, aa_mode=True)
        assert py_res.recommendation is None
        assert py_res.analysis_settings.decision_policy["enabled"] is False

    @pytest.mark.parametrize(
        "extra_args",
        [
            ["--validate-only"],
            ["--method", "sequential", "--state", "s.state.json"],
            ["--force"],
            ["--recommend"],
            ["--no-recommend"],
            ["--prob-threshold", "0.95"],
            ["--max-expected-loss", "0.001"],
            ["--max-relative-expected-loss", "0.01"],
        ],
    )
    def test_aa_rejects_conflicting_flags(self, tmp_path: Path, extra_args: list[str]):
        src = tmp_path / "exp.json"
        src.write_text(json.dumps(_base_conversion_payload(method="bayesian")), encoding="utf-8")
        res = CliRunner().invoke(cli, ["analyze", str(src), "--aa", *extra_args])
        assert res.exit_code == 2
        assert "--aa" in res.output

    def test_aa_markdown_report_renders_validation_status(self):
        passed = analyze(parse_payload(_base_conversion_payload(method="fixed")), aa_mode=True)
        md_pass = build_markdown_report(passed)
        assert "**A/A Validation**: Passed" in md_pass
        assert "A/A validation passed: `True`" in md_pass

        failed = analyze(
            parse_payload(
                _base_conversion_payload(
                    method="fixed",
                    variants=[
                        {
                            "name": "control",
                            "visitors": 20000,
                            "conversions": 800,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 20000,
                            "conversions": 1000,
                            "is_control": False,
                        },
                    ],
                )
            ),
            aa_mode=True,
        )
        md_fail = build_markdown_report(failed)
        assert "**A/A Validation**: Failed" in md_fail
        assert "A/A validation passed: `False`" in md_fail

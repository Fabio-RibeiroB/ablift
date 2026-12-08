"""Issue #304: --recommend gating for state_mismatch and blank_outcome_imbalance,
plus non-gating confirmation for diagnostic risk flags."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.schemas import get_schema


def _run_cli(args: list[str], *, input_text: str | None = None) -> dict:
    res = CliRunner().invoke(cli, args, input=input_text)
    assert res.exit_code == 0, res.output
    out = json.loads(res.stdout)
    schema_name = "validate-output" if "--validate-only" in args else "analyze-output"
    assert validate_json_schema(out, get_schema(schema_name)) == []
    return out


def _write_agg_csv(path: Path, control: tuple[int, int], treatment: tuple[int, int]) -> Path:
    path.write_text(
        "variant,visitors,conversions,is_control\n"
        f"control,{control[0]},{control[1]},true\n"
        f"treatment,{treatment[0]},{treatment[1]},false\n",
        encoding="utf-8",
    )
    return path


class TestStateMismatchGating:
    def test_forced_look_with_clear_winner_gates_recommend_to_investigate_data_quality(
        self, tmp_path: Path
    ) -> None:
        state = tmp_path / "exp.state.json"
        look1 = _write_agg_csv(tmp_path / "look1.csv", (10000, 400), (10000, 420))
        look2 = _write_agg_csv(tmp_path / "look2.csv", (5000, 150), (5000, 350))
        report = tmp_path / "report.md"

        _run_cli(
            [
                "analyze",
                str(look1),
                "--no-config",
                "--method",
                "sequential",
                "--experiment-name",
                "checkout",
                "--sequential-tau",
                "0.05",
                "--state",
                str(state),
            ]
        )
        out = _run_cli(
            [
                "analyze",
                str(look2),
                "--no-config",
                "--method",
                "sequential",
                "--experiment-name",
                "checkout",
                "--sequential-tau",
                "0.05",
                "--state",
                str(state),
                "--force",
                "--recommend",
                "--report",
                str(report),
            ]
        )

        assert out["comparisons"][0]["significant"] is True
        assert out["comparisons"][0]["absolute_lift"] > 0
        assert "state_mismatch" in out["risk_flags"]
        assert out["recommendation"]["action"] == "investigate_data_quality"
        assert out["recommendation"]["evidence"] == {"kind": "rule", "value": None}
        assert "state_mismatch" in out["recommendation"]["risk_flags"]
        md = report.read_text(encoding="utf-8")
        assert "state_mismatch" in md
        assert "sample ratio mismatch detected" not in md

    def test_subsequent_clean_look_after_forced_look_still_gates_recommend(
        self, tmp_path: Path
    ) -> None:
        state = tmp_path / "exp.state.json"
        look1 = _write_agg_csv(tmp_path / "look1.csv", (10000, 400), (10000, 420))
        look2 = _write_agg_csv(tmp_path / "look2.csv", (5000, 200), (5000, 210))
        look3 = _write_agg_csv(tmp_path / "look3.csv", (20000, 800), (20000, 1100))

        common = [
            "--no-config",
            "--method",
            "sequential",
            "--experiment-name",
            "checkout",
            "--sequential-tau",
            "0.05",
            "--state",
            str(state),
        ]
        _run_cli(["analyze", str(look1), *common])
        _run_cli(["analyze", str(look2), *common, "--force"])
        out = _run_cli(["analyze", str(look3), *common, "--recommend"])

        assert out["analysis_settings"]["sequential_state"]["forced"] is False
        assert out["comparisons"][0]["significant"] is True
        assert "state_mismatch" in out["risk_flags"]
        assert out["recommendation"]["action"] == "investigate_data_quality"


class TestChi2Contingency2xKReference:
    def test_matches_scipy_chi2_contingency_without_yates_correction(self) -> None:
        from scipy.stats import chi2_contingency

        from ablift.stats import chi2_contingency_2xk

        tables = [
            ([0, 80], [1000, 920]),
            ([3, 0], [997, 1000]),
            ([40, 40], [960, 960]),
            ([10, 50, 12], [990, 950, 988]),
            ([5, 15, 25, 45], [495, 485, 475, 455]),
            ([1, 2], [9, 8]),
            ([12, 34, 56], [100, 250, 400]),
        ]
        for row_a, row_b in tables:
            stat, p_value = chi2_contingency_2xk(row_a, row_b)
            expected_stat, expected_p, expected_df, _ = chi2_contingency(
                [row_a, row_b], correction=False
            )
            assert len(row_a) - 1 == expected_df
            assert stat == pytest.approx(expected_stat, rel=1e-12, abs=1e-12)
            assert p_value == pytest.approx(expected_p, rel=1e-10, abs=1e-15)

    def test_degenerate_all_zero_row_returns_zero_stat_and_unit_p_value(self) -> None:
        from ablift.stats import chi2_contingency_2xk

        stat, p_value = chi2_contingency_2xk([0, 0, 0], [100, 100, 100])
        assert stat == 0.0
        assert p_value == 1.0


def _diff_blanks_csv(*, null_lift: bool = False) -> str:
    """80/1000 blank in treatment vs 0/1000 in control: SRM passes (920 vs 1000, p=0.068),
    while 2x2 blank-rate chi-square is highly significant (p ~ 7e-20)."""
    rows = ["variant,converted"]
    rows += ["control,1"] * 100 + ["control,0"] * 900
    t_conv = 92 if null_lift else 150
    rows += ["treatment,"] * 80 + ["treatment,1"] * t_conv + ["treatment,0"] * (920 - t_conv)
    return "\n".join(rows) + "\n"


def _balanced_blanks_csv(*, null_lift: bool = False) -> str:
    rows = ["variant,converted"]
    rows += ["control,"] * 40 + ["control,1"] * 96 + ["control,0"] * 864
    t_conv = 96 if null_lift else 150
    rows += ["treatment,"] * 40 + ["treatment,1"] * t_conv + ["treatment,0"] * (960 - t_conv)
    return "\n".join(rows) + "\n"


class TestBlankOutcomeImbalance:
    @pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
    def test_differential_blanks_flag_and_gate_recommend_in_every_method(
        self, method: str, tmp_path: Path
    ) -> None:
        from scipy.stats import chi2_contingency

        report = tmp_path / f"{method}_report.md"
        args = [
            "analyze",
            "-",
            "--no-config",
            "--method",
            method,
            "--recommend",
            "--report",
            str(report),
        ]
        if method == "bayesian":
            args += ["--samples", "2000", "--random-seed", "7"]
        out = _run_cli(args, input_text=_diff_blanks_csv())

        assert out["srm"]["passed"] is True
        assert "blank_outcomes" in out["risk_flags"]
        assert "blank_outcome_imbalance" in out["risk_flags"]
        assert out["recommendation"]["action"] == "investigate_data_quality"
        assert out["recommendation"]["evidence"] == {"kind": "rule", "value": None}
        assert "blank_outcome_imbalance" in out["recommendation"]["risk_flags"]

        interp = out["analysis_settings"]["input_interpretation"]
        assert interp["blank_outcomes"] == {"control": 0, "treatment": 80}
        check = interp["blank_outcome_check"]
        expected_stat, expected_p, _, _ = chi2_contingency([[0, 80], [1000, 920]], correction=False)
        assert check["passed"] is False
        assert check["threshold"] == pytest.approx(0.001)
        assert check["degrees_of_freedom"] == 1
        assert check["chi2_statistic"] == pytest.approx(expected_stat, rel=1e-12)
        assert check["p_value"] == pytest.approx(expected_p, rel=1e-10, abs=1e-15)
        assert check["blank_counts"] == {"control": 0, "treatment": 80}
        assert check["total_rows"] == {"control": 1000, "treatment": 1000}
        assert check["blank_rates"] == {
            "control": pytest.approx(0.0),
            "treatment": pytest.approx(0.08),
        }

        md = report.read_text(encoding="utf-8")
        assert "blank_outcome_imbalance" in md
        assert "sample ratio mismatch detected" not in md

    def test_differential_blanks_fail_aa_check(self) -> None:
        out = _run_cli(
            ["analyze", "-", "--no-config", "--method", "fixed", "--aa"],
            input_text=_diff_blanks_csv(null_lift=True),
        )
        assert out["srm"]["passed"] is True
        assert out["aa_check"]["null_preserved"] is True
        assert out["aa_check"]["passed"] is False
        assert "blank" in out["aa_check"]["reason"].lower()
        assert "blank_outcome_imbalance" in out["risk_flags"]
        assert "aa_validation_failed" in out["risk_flags"]

    def test_differential_blanks_flagged_in_validate_only(self) -> None:
        out = _run_cli(
            ["analyze", "-", "--no-config", "--method", "fixed", "--validate-only"],
            input_text=_diff_blanks_csv(),
        )
        assert "blank_outcomes" in out["risk_flags"]
        assert "blank_outcome_imbalance" in out["risk_flags"]

    def test_differential_blanks_in_ratio_and_three_arm_inputs(self) -> None:
        from scipy.stats import chi2_contingency

        # 3-arm ratio CSV with heavy blanks in treatment_b
        rows = ["variant,clicks,sessions"]
        rows += ["control,2,5"] * 500
        rows += ["treatment_a,2,5"] * 498 + ["treatment_a,,5"] * 2
        rows += ["treatment_b,4,5"] * 450 + ["treatment_b,,5"] * 50
        csv_text = "\n".join(rows) + "\n"

        out = _run_cli(
            [
                "analyze",
                "-",
                "--no-config",
                "--method",
                "fixed",
                "--primary-metric",
                "ratio",
                "--recommend",
            ],
            input_text=csv_text,
        )
        assert "blank_outcome_imbalance" in out["risk_flags"]
        assert out["recommendation"]["action"] == "investigate_data_quality"
        check = out["analysis_settings"]["input_interpretation"]["blank_outcome_check"]
        expected_stat, expected_p, expected_df, _ = chi2_contingency(
            [[0, 2, 50], [500, 498, 450]], correction=False
        )
        assert check["degrees_of_freedom"] == expected_df == 2
        assert check["chi2_statistic"] == pytest.approx(expected_stat, rel=1e-12)
        assert check["p_value"] == pytest.approx(expected_p, rel=1e-10, abs=1e-15)

    def test_balanced_blanks_do_not_flag_imbalance_or_gate_recommend_or_aa(self) -> None:
        out_rec = _run_cli(
            ["analyze", "-", "--no-config", "--method", "fixed", "--recommend"],
            input_text=_balanced_blanks_csv(),
        )
        assert "blank_outcomes" in out_rec["risk_flags"]
        assert "blank_outcome_imbalance" not in out_rec["risk_flags"]
        assert out_rec["recommendation"]["action"] == "ship_treatment"
        check = out_rec["analysis_settings"]["input_interpretation"]["blank_outcome_check"]
        assert check["passed"] is True
        assert check["p_value"] == pytest.approx(1.0)
        assert check["blank_rates"] == {
            "control": pytest.approx(0.04),
            "treatment": pytest.approx(0.04),
        }

        out_aa = _run_cli(
            ["analyze", "-", "--no-config", "--method", "fixed", "--aa"],
            input_text=_balanced_blanks_csv(null_lift=True),
        )
        assert "blank_outcomes" in out_aa["risk_flags"]
        assert "blank_outcome_imbalance" not in out_aa["risk_flags"]
        assert out_aa["aa_check"]["passed"] is True


class TestDiagnosticFlagsDoNotGate:
    def test_heavy_tailed_revenue_still_allows_ship(self) -> None:
        # Aggregated ARPU with CV > 3.0 triggers heavy_tailed_revenue, while treatment is a clear winner.
        payload = {
            "experiment_name": "heavy_tail_test",
            "method": "fixed",
            "primary_metric": "arpu",
            "variants": [
                {
                    "name": "control",
                    "visitors": 20000,
                    "revenue_sum": 20000.0,
                    "revenue_sum_squares": 400000.0,  # mean=1, sd~4.36 -> CV > 3
                    "is_control": True,
                },
                {
                    "name": "treatment",
                    "visitors": 20000,
                    "revenue_sum": 30000.0,
                    "revenue_sum_squares": 450000.0,  # mean=1.5, clearly beats control
                    "is_control": False,
                },
            ],
        }
        out = _run_cli(
            ["analyze", "-", "--no-config", "--recommend"],
            input_text=json.dumps(payload),
        )
        assert "heavy_tailed_revenue" in out["risk_flags"]
        assert out["recommendation"]["action"] == "ship_treatment"

    def test_subgroup_interaction_detected_still_allows_ship(self) -> None:
        # Stratified conversion test: positive overall lift, but opposite/strong heterogeneity across strata.
        payload = {
            "experiment_name": "subgroup_test",
            "method": "fixed",
            "primary_metric": "conversion_rate",
            "strata": [
                {
                    "name": "mobile",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 5000,
                            "conversions": 500,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 5000,
                            "conversions": 800,
                            "is_control": False,
                        },
                    ],
                },
                {
                    "name": "desktop",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 5000,
                            "conversions": 500,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 5000,
                            "conversions": 450,
                            "is_control": False,
                        },
                    ],
                },
            ],
        }
        out = _run_cli(
            ["analyze", "-", "--no-config", "--recommend"],
            input_text=json.dumps(payload),
        )
        assert "subgroup_interaction_detected" in out["risk_flags"]
        assert out["recommendation"]["action"] == "ship_treatment"

    def test_bayesian_repeated_looks_still_allows_ship(self, tmp_path: Path) -> None:
        state = tmp_path / "exp.bayes.json"
        look1 = _write_agg_csv(tmp_path / "look1.csv", (5000, 500), (5000, 650))
        look2 = _write_agg_csv(tmp_path / "look2.csv", (10000, 1000), (10000, 1300))
        common = [
            "--no-config",
            "--method",
            "bayesian",
            "--experiment-name",
            "bayes_test",
            "--samples",
            "2000",
            "--random-seed",
            "11",
            "--state",
            str(state),
            "--recommend",
        ]
        _run_cli(["analyze", str(look1), *common])
        out = _run_cli(["analyze", str(look2), *common])
        assert "bayesian_repeated_looks" in out["risk_flags"]
        assert out["recommendation"]["action"] == "ship_treatment"

    def test_fixed_horizon_peeking_still_allows_ship(self, tmp_path: Path) -> None:
        csv_path = _write_agg_csv(tmp_path / "look.csv", (10000, 1000), (10000, 1250))
        out = _run_cli(
            [
                "analyze",
                str(csv_path),
                "--no-config",
                "--method",
                "fixed",
                "--look-id",
                "day-3",
                "--recommend",
            ]
        )
        assert "fixed_horizon_peeking" in out["risk_flags"]
        assert out["recommendation"]["action"] == "ship_treatment"

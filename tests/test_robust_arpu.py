from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.connectors import build_payload_from_rows
from ablift.engine import analyze, parse_payload
from ablift.reporting import build_markdown_report
from ablift.schemas import get_schema
from ablift.stats import (
    aggregated_arpu_tail_diagnostics,
    row_level_tail_diagnostics,
    winsorize_pooled,
)


def _rows_from_arrays(control: np.ndarray, treatment: np.ndarray) -> list[dict[str, str]]:
    return [{"variant": "control", "revenue": f"{v:.6f}"} for v in control] + [
        {"variant": "treatment", "revenue": f"{v:.6f}"} for v in treatment
    ]


class RobustArpuStatsTests(unittest.TestCase):
    def test_pooled_winsorization_reduces_pareto_variance_and_preserves_type_i_error(self):
        rng = np.random.default_rng(2026)
        n_trials = 250
        n_per_arm = 400
        alpha = 0.05
        false_positives = 0
        var_reductions: list[float] = []

        for _ in range(n_trials):
            # Heavy-tailed Pareto(a=2.1) revenue under H0 (identical control & treatment)
            c = rng.pareto(a=2.1, size=n_per_arm) * 10.0
            t = rng.pareto(a=2.1, size=n_per_arm) * 10.0
            capped, diag = winsorize_pooled({"control": c, "treatment": t}, quantile=0.98)
            var_reductions.append(diag["variance_reduction_ratio"])

            payload = {
                "experiment_name": "pareto_h0",
                "method": "fixed",
                "primary_metric": "arpu",
                "alpha": alpha,
                "variants": [
                    {
                        "name": "control",
                        "visitors": n_per_arm,
                        "revenue_sum": float(np.sum(capped["control"])),
                        "revenue_sum_squares": float(np.sum(capped["control"] ** 2)),
                        "is_control": True,
                    },
                    {
                        "name": "treatment",
                        "visitors": n_per_arm,
                        "revenue_sum": float(np.sum(capped["treatment"])),
                        "revenue_sum_squares": float(np.sum(capped["treatment"] ** 2)),
                        "is_control": False,
                    },
                ],
            }
            res = analyze(parse_payload(payload))
            if res.comparisons[0].significant:
                false_positives += 1

        fp_rate = false_positives / n_trials
        # Variance shrinks substantially on Pareto data and Type I error stays near nominal 0.05.
        # Seeded; 250 trials give a Monte Carlo SE of ~0.014 at 5%, so (0.01, 0.09) is ~ +/-3 SE.
        self.assertGreater(float(np.mean(var_reductions)), 0.45)
        self.assertLess(fp_rate, 0.09)
        self.assertGreater(fp_rate, 0.01)

    def test_pooled_cap_shared_across_arms_and_diagnostics_accurate(self):
        c = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        t = np.array([1.0, 2.0, 3.0, 4.0, 500.0])
        capped, diag = winsorize_pooled({"control": c, "treatment": t}, quantile=0.90)
        expected_cap = float(np.quantile(np.concatenate([c, t]), 0.90))

        self.assertAlmostEqual(diag["cap_value"], expected_cap, places=12)
        self.assertEqual(diag["capped_count"], 1)
        self.assertEqual(diag["per_variant_capped"], {"control": 0, "treatment": 1})
        self.assertAlmostEqual(float(np.max(capped["treatment"])), expected_cap, places=12)
        self.assertGreater(diag["variance_reduction_ratio"], 0.9)

    def test_winsorize_pooled_rejects_invalid_quantiles(self):
        groups = {"control": np.array([1.0, 2.0]), "treatment": np.array([1.0, 2.0])}
        for bad in (0.5, 1.0, 0.0, -0.5, 1.2, float("nan"), True):
            with self.assertRaises(ValueError):
                winsorize_pooled(groups, bad)  # type: ignore[arg-type]

    def test_heavy_tail_flag_fires_on_lognormal_and_stays_silent_on_normal(self):
        rng = np.random.default_rng(77)

        # Normal-ish positive revenue -> silent
        normal_c = rng.normal(50.0, 5.0, size=500)
        normal_t = rng.normal(51.0, 5.0, size=500)
        normal_diag = row_level_tail_diagnostics({"control": normal_c, "treatment": normal_t})
        self.assertFalse(normal_diag["heavy_tailed"])

        # Heavy-tailed lognormal revenue -> fires
        heavy_c = rng.lognormal(mean=1.0, sigma=2.2, size=500)
        heavy_t = rng.lognormal(mean=1.0, sigma=2.2, size=500)
        heavy_diag = row_level_tail_diagnostics({"control": heavy_c, "treatment": heavy_t})
        self.assertTrue(heavy_diag["heavy_tailed"])
        self.assertGreater(heavy_diag["max_arm_skewness"], 2.0)

        # Aggregated CV check: low CV silent, high CV (> 3.0) fires
        agg_normal = aggregated_arpu_tail_diagnostics(
            [
                ("control", 500, float(np.sum(normal_c)), float(np.sum(normal_c**2))),
                ("treatment", 500, float(np.sum(normal_t)), float(np.sum(normal_t**2))),
            ]
        )
        self.assertFalse(agg_normal["heavy_tailed"])

        agg_heavy = aggregated_arpu_tail_diagnostics(
            [
                ("control", 500, float(np.sum(heavy_c)), float(np.sum(heavy_c**2))),
                ("treatment", 500, float(np.sum(heavy_t)), float(np.sum(heavy_t**2))),
            ]
        )
        self.assertTrue(agg_heavy["heavy_tailed"])
        self.assertGreater(agg_heavy["max_cv"], 3.0)


class RobustArpuIntegrationAndCliTests(unittest.TestCase):
    def test_heavy_tailed_revenue_risk_flag_in_engine_and_report(self):
        rng = np.random.default_rng(101)
        # Single huge whale in row-level data triggers heavy_tailed_revenue
        c = rng.normal(20.0, 2.0, size=100)
        t = rng.normal(20.0, 2.0, size=100)
        t[0] = 2500.0

        rows = _rows_from_arrays(c, t)
        raw_payload = build_payload_from_rows(rows, defaults={"method": "fixed"})
        raw_res = analyze(parse_payload(raw_payload))
        self.assertEqual(validate_json_schema(raw_res.to_dict(), get_schema("analyze-output")), [])
        self.assertIn("heavy_tailed_revenue", raw_res.risk_flags)
        raw_report = build_markdown_report(raw_res)
        self.assertIn("heavy_tailed_revenue", raw_report)

        # Winsorizing tames the single whale and eliminates the flag
        win_payload = build_payload_from_rows(
            rows, defaults={"method": "fixed", "winsorize": 0.98, "bootstrap_samples": 500}
        )
        win_res = analyze(parse_payload(win_payload))
        self.assertEqual(validate_json_schema(win_res.to_dict(), get_schema("analyze-output")), [])
        self.assertNotIn("heavy_tailed_revenue", win_res.risk_flags)
        self.assertIn("winsorization", win_res.analysis_settings.input_interpretation)
        self.assertIn("bootstrap_ci", win_res.analysis_settings.input_interpretation)

        win_report = build_markdown_report(win_res)
        self.assertIn("Winsorization:", win_report)
        self.assertIn("Bootstrap CI", win_report)

    def test_cli_winsorize_and_bootstrap_end_to_end_and_usage_errors(self):
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Row-level ARPU CSV succeeds with --winsorize and --bootstrap-samples
            row_csv = Path(tmp) / "row_arpu.csv"
            with row_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["variant", "revenue"])
                for i in range(60):
                    w.writerow(["control", 10.0 + (i % 5)])
                    w.writerow(["treatment", 12.0 + (i % 5) if i < 59 else 5000.0])

            ok = runner.invoke(
                cli,
                [
                    "analyze",
                    "--input",
                    str(row_csv),
                    "--method",
                    "fixed",
                    "--winsorize",
                    "0.95",
                    "--bootstrap-samples",
                    "400",
                    "--random-seed",
                    "11",
                ],
            )
            self.assertEqual(ok.exit_code, 0, ok.output)
            out = json.loads(ok.stdout)
            interp = out["analysis_settings"]["input_interpretation"]
            self.assertEqual(interp["winsorization"]["quantile"], 0.95)
            self.assertEqual(interp["bootstrap_ci"]["treatment"]["n_bootstrap"], 400)

            # 2. Aggregated CSV + --winsorize -> exit code 2 usage error
            agg_csv = Path(tmp) / "agg_arpu.csv"
            agg_csv.write_text(
                "variant,visitors,rev_sum,rev_sq\ncontrol,100,1000,20000\ntreatment,100,1100,22000\n",
                encoding="utf-8",
            )
            bad_agg = runner.invoke(
                cli,
                ["analyze", "--method", "bayesian", "--input", str(agg_csv), "--winsorize", "0.99"],
            )
            self.assertEqual(bad_agg.exit_code, 2, bad_agg.output)
            self.assertIn("row-level ARPU", bad_agg.output)

            # 3. Binary row-level conversion CSV + --winsorize -> exit code 2 usage error
            conv_csv = Path(tmp) / "conv.csv"
            conv_csv.write_text(
                "variant,converted\ncontrol,0\ncontrol,1\ntreatment,0\ntreatment,1\n",
                encoding="utf-8",
            )
            bad_conv = runner.invoke(
                cli,
                [
                    "analyze",
                    "--method",
                    "bayesian",
                    "--input",
                    str(conv_csv),
                    "--winsorize",
                    "0.99",
                ],
            )
            self.assertEqual(bad_conv.exit_code, 2, bad_conv.output)
            self.assertIn("row-level ARPU", bad_conv.output)


# The 16-row CSV from issues #166 and #167.
_ISSUE_CSV = (
    "arm,revenue,pre_revenue\n"
    "control,0,1\ncontrol,12,10\ncontrol,5,6\ncontrol,0,0\n"
    "control,30,26\ncontrol,8,9\ncontrol,3,2\ncontrol,15,13\n"
    "treatment,2,1\ntreatment,14,10\ntreatment,7,6\ntreatment,1,0\n"
    "treatment,33,26\ntreatment,9,9\ntreatment,6,2\ntreatment,18,13\n"
)


class BootstrapIntervalLevelTests(unittest.TestCase):
    """The bootstrap CI uses the comparison intervals' level (#166) and skips CUPED (#167)."""

    def _analyze(self, rows, **defaults):
        payload = build_payload_from_rows(rows, defaults={"bootstrap_samples": 400, **defaults})
        return analyze(parse_payload(payload))

    def _three_arm_rows(self):
        rng = np.random.default_rng(5)
        return [
            {"variant": name, "revenue": f"{v:.4f}"}
            for name in ("control", "t1", "t2")
            for v in rng.normal(10.0, 3.0, size=40)
        ]

    def test_bayesian_level_matches_credible_level(self):
        res = self._analyze(self._three_arm_rows(), method="bayesian", alpha=0.01)
        boot = res.analysis_settings.input_interpretation["bootstrap_ci"]
        level = res.analysis_settings.multiple_comparisons["credible_level"]
        self.assertAlmostEqual(level, 0.99)
        for b in boot.values():
            self.assertAlmostEqual(b["confidence_level"], level)

    def test_issue_166_correction_none_gives_99_percent_interval(self):
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "boot.csv"
            path.write_text(_ISSUE_CSV, encoding="utf-8")
            base = [
                "analyze", str(path), "--no-config", "--alpha", "0.01",
                "--primary-metric", "arpu", "--columns", "variant=arm,outcome=revenue",
                "--bootstrap-samples", "2000",
            ]  # fmt: skip
            for method in ("fixed", "sequential"):
                with self.subTest(method=method):
                    none = runner.invoke(cli, [*base, "--method", method, "--correction", "none"])
                    self.assertEqual(none.exit_code, 0, none.output)
                    bonf = runner.invoke(cli, [*base, "--method", method])
                    self.assertEqual(bonf.exit_code, 0, bonf.output)
                    none_ci = json.loads(none.stdout)["analysis_settings"]["input_interpretation"][
                        "bootstrap_ci"
                    ]["treatment"]
                    bonf_ci = json.loads(bonf.stdout)["analysis_settings"]["input_interpretation"][
                        "bootstrap_ci"
                    ]["treatment"]
                    # One treatment: both runs test at 0.01, so both are the same 99% interval.
                    self.assertEqual(none_ci["confidence_level"], 0.99)
                    self.assertEqual(none_ci, bonf_ci)

    def test_bootstrap_matches_welch_interval_at_the_same_level(self):
        # On large normal samples the percentile bootstrap approaches the closed-form Welch
        # interval, which fixed mode reports at 1 - alpha_per_comparison.
        rng = np.random.default_rng(42)
        rows = _rows_from_arrays(rng.normal(10.0, 2.0, 4000), rng.normal(10.3, 2.0, 4000))
        res = self._analyze(
            rows, method="fixed", alpha=0.01, correction="none", bootstrap_samples=20000
        )
        comp = res.comparisons[0]
        boot = res.analysis_settings.input_interpretation["bootstrap_ci"]["treatment"]
        width = comp.ci_high - comp.ci_low
        self.assertAlmostEqual(boot["ci_low"], comp.ci_low, delta=0.03 * width)
        self.assertAlmostEqual(boot["ci_high"], comp.ci_high, delta=0.03 * width)

    def test_report_states_level_and_marks_sequential_as_single_look(self):
        rows = _rows_from_arrays(np.arange(20.0), np.arange(20.0) + 1.0)
        fixed = build_markdown_report(self._analyze(rows, method="fixed", alpha=0.01))
        self.assertIn("Bootstrap CI (absolute lift, 99%, 400 resamples):", fixed)
        self.assertNotIn("single-look", fixed)
        seq = build_markdown_report(self._analyze(rows, method="sequential", alpha=0.05))
        self.assertIn(
            "Bootstrap CI (absolute lift, 95%, 400 resamples; single-look, "
            "not valid across repeated looks):",
            seq,
        )

    def test_report_never_rounds_the_level_up_to_100_percent(self):
        res = self._analyze(self._three_arm_rows(), method="fixed", alpha=0.0001)
        report = build_markdown_report(res)
        self.assertIn("Bootstrap CI (absolute lift, 99.995%, 400 resamples):", report)
        self.assertNotIn("100%", report)
        res = self._analyze(self._three_arm_rows(), method="fixed", alpha=0.05)
        self.assertIn(
            "Bootstrap CI (absolute lift, 97.5%, 400 resamples):", build_markdown_report(res)
        )

    def test_issue_167_bootstrap_with_covariate_is_a_usage_error(self):
        runner = CliRunner()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "boot.csv"
            path.write_text(_ISSUE_CSV, encoding="utf-8")
            base = [
                "analyze", str(path), "--no-config", "--method", "fixed",
                "--primary-metric", "arpu", "--bootstrap-samples", "2000",
            ]  # fmt: skip
            for extra in (
                ["--columns", "variant=arm,outcome=revenue", "--covariate-column", "pre_revenue"],
                ["--columns", "variant=arm,outcome=revenue,covariate=pre_revenue"],
                ["--covariate-column", "pre_revenue"],
            ):
                with self.subTest(extra=extra):
                    out = runner.invoke(cli, [*base, *extra])
                    self.assertEqual(out.exit_code, 2, out.output)
                    self.assertIn("--bootstrap-samples cannot be combined with CUPED", out.output)


if __name__ == "__main__":
    unittest.main()

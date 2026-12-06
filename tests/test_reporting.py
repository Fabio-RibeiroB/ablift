import unittest

from ablift.engine import analyze, parse_payload
from ablift.reporting import _fmt_float, _fmt_pct, build_markdown_report


def _variants(*rows):
    out = []
    for i, (name, visitors, conversions) in enumerate(rows):
        out.append(
            {
                "name": name,
                "visitors": visitors,
                "conversions": conversions,
                "is_control": i == 0,
            }
        )
    return out


def _report(**overrides):
    payload = {
        "experiment_name": "report_exp",
        "method": "bayesian",
        "samples": 2000,
        "random_seed": 3,
        "variants": _variants(("control", 10000, 400), ("v1", 10000, 460)),
    }
    payload.update(overrides)
    if payload["method"] != "bayesian":
        payload.pop("samples")
        payload.pop("random_seed")
    return build_markdown_report(analyze(parse_payload(payload)))


def _arpu_variants():
    return [
        {
            "name": "control",
            "visitors": 1000,
            "conversions": 100,
            "revenue_sum": 5000.0,
            "revenue_sum_squares": 400000.0,
            "is_control": True,
        },
        {
            "name": "v1",
            "visitors": 1000,
            "conversions": 110,
            "revenue_sum": 5600.0,
            "revenue_sum_squares": 450000.0,
            "is_control": False,
        },
    ]


class FormatHelperTests(unittest.TestCase):
    def test_fmt_float_none_is_na(self):
        self.assertEqual(_fmt_float(None), "n/a")

    def test_fmt_float_digits(self):
        self.assertEqual(_fmt_float(0.123456789), "0.123457")
        self.assertEqual(_fmt_float(0.5, 2), "0.50")

    def test_fmt_pct(self):
        self.assertEqual(_fmt_pct(0.04), "4.000%")


class BayesianReportTests(unittest.TestCase):
    def setUp(self):
        self.report = _report()

    def test_title_and_sections(self):
        self.assertTrue(self.report.startswith("# A/B Analysis Report: report_exp"))
        for header in ("## Summary", "## Data Quality", "## Variant Comparisons", "## Guardrails"):
            self.assertIn(header, self.report)

    def test_bayesian_summary_lines(self):
        self.assertIn("- Method: `bayesian`", self.report)
        self.assertIn("- Posterior samples: `2000`", self.report)
        self.assertIn("- Random seed: `3`", self.report)
        self.assertIn("- Prior: Beta(1, 1)", self.report)
        self.assertIn("- Control: `control`", self.report)

    def test_comparison_lines(self):
        self.assertIn("- Treatment: `v1` vs Control: `control`", self.report)
        self.assertIn("95% credible interval (absolute lift): [", self.report)
        self.assertIn("95% credible interval (relative lift): [", self.report)
        self.assertIn("P(treatment > control):", self.report)
        self.assertIn("Expected loss:", self.report)
        self.assertIn("P(best overall):", self.report)
        self.assertIn("Multi-arm expected loss:", self.report)
        self.assertIn("## Joint Posterior Summary", self.report)
        self.assertIn("- `control` (control): P(best)=", self.report)
        self.assertIn("- `v1` (treatment): P(best)=", self.report)

    def test_no_sequential_lines(self):
        for text in ("e-value", "e-threshold", "Always-valid", "mSPRT", "Alpha (family-wise)"):
            self.assertNotIn(text, self.report)

    def test_conversion_formatting_is_percent(self):
        self.assertIn("- Control CR: 4.000%", self.report)
        self.assertIn("- Treatment CR: 4.600%", self.report)
        self.assertIn("- Absolute lift: 0.600%", self.report)
        self.assertIn("- Relative lift: 15.000%", self.report)

    def test_arpu_formatting_is_plain_float(self):
        report = _report(primary_metric="arpu", variants=_arpu_variants())
        self.assertIn("- Control ARPU: 5.000000", report)
        self.assertIn("- Treatment ARPU: 5.600000", report)
        self.assertIn("- Absolute lift: 0.600000", report)
        self.assertNotIn("Control CR", report)
        self.assertIn("`arpu`", report)


class SequentialReportTests(unittest.TestCase):
    def test_sequential_lines(self):
        report = _report(method="sequential", alpha=0.05)
        self.assertIn("- Method: `sequential`", report)
        self.assertIn("- Alpha (family-wise): `0.05`", report)
        self.assertIn("`bonferroni` across 1 comparison(s), alpha per comparison `0.05`", report)
        self.assertIn("e-value:", report)
        self.assertIn("e-threshold:", report)
        self.assertIn("Adjusted always-valid p-value:", report)
        self.assertIn("Always-valid confidence interval (absolute lift): [", report)
        self.assertIn("Significant now:", report)

    def test_sequential_has_no_bayesian_lines(self):
        report = _report(method="sequential")
        for text in (
            "Posterior samples",
            "Priors",
            "credible interval",
            "P(treatment",
            "Expected loss",
            "P(best overall)",
            "Multi-arm expected loss",
            "Joint Posterior Summary",
        ):
            self.assertNotIn(text, report)

    def test_tau_default_text_when_none(self):
        report = _report(method="sequential")
        self.assertIn(
            "mSPRT tau (primary metric): `default (10% of the average arm rate or mean)`", report
        )

    def test_tau_value_when_set(self):
        report = _report(method="sequential", sequential_tau=0.02)
        self.assertIn("mSPRT tau (primary metric): `0.02`", report)

    def test_bonferroni_with_multiple_variants(self):
        report = _report(
            method="sequential",
            alpha=0.06,
            variants=_variants(("control", 10000, 400), ("a", 10000, 420), ("b", 10000, 450)),
        )
        self.assertIn("across 2 comparison(s), alpha per comparison `0.03", report)

    def test_sequential_shows_raw_and_adjusted_p_values(self):
        report = _report(
            method="sequential",
            correction="holm",
            variants=_variants(("control", 10000, 400), ("a", 10000, 420), ("b", 10000, 450)),
        )
        self.assertIn("Raw always-valid p-value:", report)
        self.assertIn("Adjusted always-valid p-value:", report)
        self.assertIn("- Alpha (family-wise): `0.05`", report)

    def test_alpha_label_follows_the_error_rate(self):
        variants = _variants(("control", 10000, 400), ("a", 10000, 420), ("b", 10000, 450))
        for method in ("fixed", "sequential"):
            for correction, label in (
                ("bonferroni", "family-wise"),
                ("holm", "family-wise"),
                ("bh", "false discovery rate"),
                ("none", "per comparison, uncorrected"),
            ):
                with self.subTest(method=method, correction=correction):
                    report = _report(method=method, correction=correction, variants=variants)
                    self.assertIn(f"- Alpha ({label}): `0.05`", report)
        report = _report(method="sequential", correction="ebh", variants=variants)
        self.assertIn("- Alpha (false discovery rate): `0.05`", report)

    def test_sequential_arpu(self):
        report = _report(method="sequential", primary_metric="arpu", variants=_arpu_variants())
        self.assertIn("Control ARPU: 5.000000", report)
        self.assertIn("Adjusted always-valid p-value:", report)


class RecommendationSectionTests(unittest.TestCase):
    def test_no_policy_omits_recommendation_lines(self):
        for method in ("bayesian", "sequential", "fixed"):
            with self.subTest(method=method):
                report = _report(method=method)
                self.assertNotIn("- Recommendation:", report)
                self.assertNotIn("- Decision confidence:", report)
                self.assertIn("- Risk flags: `none`", report)

    def test_with_policy(self):
        report = _report(decision_policy={"enabled": True, "bayes_prob_beats_control": 0.9})
        self.assertNotIn("not_evaluated", report)
        self.assertIn("- Recommendation: `", report)
        self.assertIn("- Rationale:", report)
        self.assertNotIn("No decision policy was provided", report)
        self.assertIn("- Decision evidence: `probability_beats_control` = 0.", report)

    def test_sequential_opt_in_policy_has_recommendation(self):
        report = _report(method="sequential", decision_policy={"enabled": True})
        self.assertNotIn("not_evaluated", report)
        self.assertIn("- Decision evidence: `always_valid_p_value` = 0.", report)
        self.assertNotIn("Decision confidence", report)

    def test_risk_flags_listed(self):
        guardrails = [
            {
                "name": "bounce",
                "control": 0.3,
                "treatment": 0.6,
                "direction": "decrease",
                "max_relative_change": 0.05,
            }
        ]
        report = _report(
            method="sequential", guardrails=guardrails, decision_policy={"enabled": True}
        )
        self.assertIn("- Recommendation: `do_not_ship`", report)
        self.assertIn("- Risk flags: `guardrail_failure`", report)
        self.assertIn(
            "- Decision evidence: `rule` (decided by a guardrail or unit check, not a statistic)",
            report,
        )

    def test_srm_flags_in_report(self):
        report = _report(
            method="sequential",
            variants=_variants(("control", 10000, 400), ("v1", 5000, 200)),
        )
        self.assertIn("- SRM passed: `False`", report)
        self.assertIn("- Risk flags: `srm_detected`", report)
        self.assertNotIn("investigate_data_quality", report)


class GuardrailAndSrmSectionTests(unittest.TestCase):
    def test_no_guardrails(self):
        report = _report()
        self.assertIn("No guardrails provided.", report)
        self.assertIn("- Guardrails passed: `True`", report)

    def test_listed_guardrails_pass_and_fail(self):
        guardrails = [
            {
                "name": "latency",
                "control": 400.0,
                "treatment": 404.0,
                "direction": "decrease",
                "max_relative_change": 0.05,
            },
            {
                "name": "bounce",
                "control": 0.3,
                "treatment": 0.6,
                "direction": "decrease",
                "max_relative_change": 0.05,
            },
        ]
        report = _report(guardrails=guardrails)
        self.assertNotIn("No guardrails provided.", report)
        self.assertIn("- `latency`: pass=`True`", report)
        self.assertIn("- `bounce`: pass=`False`", report)
        self.assertIn("  - direction: `decrease`", report)
        self.assertIn("  - relative change: 100.000%", report)
        self.assertIn("  - allowed: 5.000%", report)
        self.assertIn("  - reason:", report)
        self.assertIn("- Guardrails passed: `False`", report)

    def test_srm_section_values(self):
        result = analyze(
            parse_payload(
                {
                    "method": "sequential",
                    "variants": _variants(("control", 10000, 400), ("v1", 10000, 460)),
                }
            )
        )
        report = build_markdown_report(result)
        self.assertIn("- SRM passed: `True`", report)
        self.assertIn(f"- SRM p-value: {result.srm.p_value:.6f}", report)
        self.assertIn("- SRM expected proportions: 50.000%, 50.000%", report)
        self.assertIn(f"- SRM reason: {result.srm.reason}", report)

    def test_srm_section_shows_configured_unequal_proportions(self):
        report = _report(
            method="sequential",
            expected_split=[0.9, 0.1],
            variants=_variants(("control", 90000, 3600), ("v1", 10000, 460)),
        )
        self.assertIn("- SRM passed: `True`", report)
        self.assertIn("- SRM expected proportions: 90.000%, 10.000%", report)

    def test_srm_perfectly_balanced_has_p_value_one(self):
        # Regression (was a bug): ablift/engine.py:evaluate_srm uses a Wilson-Hilferty approximation that
        # returns p ~= 0.95 (not 1.0) when chi2 == 0 (perfectly balanced traffic).
        result = analyze(
            parse_payload(
                {
                    "method": "sequential",
                    "variants": _variants(("control", 10000, 400), ("v1", 10000, 460)),
                }
            )
        )
        self.assertAlmostEqual(result.srm.p_value, 1.0, places=3)


class MultiVariantReportTests(unittest.TestCase):
    def test_one_block_per_treatment(self):
        for method in ("bayesian", "sequential"):
            report = _report(
                method=method,
                variants=_variants(
                    ("control", 10000, 400), ("a", 10000, 420), ("b", 10000, 450), ("c", 10000, 380)
                ),
            )
            self.assertEqual(report.count("- Treatment: `"), 3, method)
            for name in ("a", "b", "c"):
                self.assertIn(f"- Treatment: `{name}` vs Control: `control`", report)

    def test_report_is_newline_terminated_markdown(self):
        report = _report()
        self.assertTrue(report.endswith("\n"))


def _exec_section(report: str) -> str:
    start = report.index("## Executive Summary\n")
    end = report.index("\n## Summary\n")
    return report[start:end]


class ExecutiveSummaryTests(unittest.TestCase):
    def test_executive_summary_appears_immediately_after_title_and_has_five_bullets(self):
        for method in ("bayesian", "sequential", "fixed"):
            with self.subTest(method=method):
                report = _report(method=method)
                lines = report.splitlines()
                self.assertEqual(lines[0], "# A/B Analysis Report: report_exp")
                self.assertEqual(lines[1], "")
                self.assertEqual(lines[2], "## Executive Summary")
                exec_block = _exec_section(report)
                bullets = [line for line in exec_block.splitlines() if line.startswith("- **")]
                self.assertEqual(len(bullets), 5)
                self.assertTrue(bullets[0].startswith("- **Status**: "))
                self.assertTrue(bullets[1].startswith("- **Lift**: "))
                self.assertTrue(bullets[2].startswith("- **Evidence**: "))
                self.assertTrue(bullets[3].startswith("- **Next step**: "))
                self.assertTrue(bullets[4].startswith("- **Data quality**: "))
                self.assertLess(
                    report.index("## Executive Summary"),
                    report.index("## Summary"),
                )

    def test_recommendation_uses_decision_label_and_no_recommendation_uses_status(self):
        for method in ("bayesian", "sequential", "fixed"):
            with self.subTest(method=method):
                without_rec = _exec_section(_report(method=method))
                self.assertIn("- **Status**:", without_rec)
                self.assertNotIn("- **Decision**:", without_rec)
                self.assertIn("--recommend", without_rec)

                with_rec = _exec_section(_report(method=method, decision_policy={"enabled": True}))
                self.assertIn("- **Decision**:", with_rec)
                self.assertNotIn("- **Status**:", with_rec)

    def test_sequential_interim_ship_and_rollback(self):
        interim = _exec_section(
            _report(
                method="sequential",
                decision_policy={"enabled": True},
                variants=_variants(("control", 10000, 400), ("v1", 10000, 440)),
            )
        )
        self.assertIn("- **Decision**: Keep running", interim)
        self.assertIn("4.40% vs 4.00%", interim)
        self.assertIn("+0.40 pp, +10.0% relative", interim)
        self.assertIn("always-valid interval:", interim)
        self.assertIn("e-value", interim)
        self.assertIn("threshold", interim)
        self.assertIn("ablift duration", interim)
        self.assertIn("20,000 total visitors (10,000 / 10,000 across arms)", interim)

        ship = _exec_section(
            _report(
                method="sequential",
                decision_policy={"enabled": True},
                variants=_variants(("control", 100000, 4000), ("v1", 100000, 4600)),
            )
        )
        self.assertIn("- **Decision**: Ship `v1`.", ship)
        self.assertIn("crossed the significance boundary for `v1`", ship)
        self.assertIn("always-valid p < 0.0001", ship)
        self.assertNotIn("= <", ship)

        rollback = _exec_section(
            _report(
                method="sequential",
                decision_policy={"enabled": True},
                variants=_variants(("control", 100000, 4600), ("v1", 100000, 4000)),
            )
        )
        self.assertIn("- **Decision**: Stop and roll back", rollback)
        self.assertIn("-0.60 pp, -13.0% relative", rollback)
        self.assertIn("crossed the significance boundary against `v1`", rollback)

    def test_fixed_horizon_outcomes(self):
        ship = _exec_section(
            _report(
                method="fixed",
                decision_policy={"enabled": True},
                variants=_variants(("control", 100000, 4000), ("v1", 100000, 4600)),
            )
        )
        self.assertIn("- **Decision**: Ship `v1`.", ship)
        self.assertIn("confidence interval:", ship)
        self.assertIn("Statistically significant positive difference", ship)
        self.assertIn("single planned look only", ship)

        negative = _exec_section(
            _report(
                method="fixed",
                decision_policy={"enabled": True},
                variants=_variants(("control", 100000, 4600), ("v1", 100000, 4000)),
            )
        )
        self.assertIn("- **Decision**: Do not ship — `v1` underperformed `control`.", negative)
        self.assertIn("Statistically significant negative difference", negative)

        inconclusive = _exec_section(
            _report(
                method="fixed",
                decision_policy={"enabled": True},
                variants=_variants(("control", 10000, 400), ("v1", 10000, 410)),
            )
        )
        self.assertIn("- **Decision**: Do not ship (inconclusive)", inconclusive)
        self.assertIn("Not statistically significant", inconclusive)

    def test_bayesian_outcomes_and_expected_loss(self):
        ship = _exec_section(
            _report(
                method="bayesian",
                decision_policy={
                    "enabled": True,
                    "bayes_prob_beats_control": 0.95,
                    "max_expected_loss": 0.01,
                },
                variants=_variants(("control", 10000, 400), ("v1", 10000, 460)),
            )
        )
        self.assertIn("- **Decision**: Ship `v1`.", ship)
        self.assertIn("95% range:", ship)
        self.assertIn("chance of beating `control`", ship)
        self.assertIn("expected loss if wrong:", ship)

        lose = _exec_section(
            _report(
                method="bayesian",
                decision_policy={"enabled": True},
                variants=_variants(("control", 100000, 4600), ("v1", 100000, 4000)),
            )
        )
        self.assertIn("- **Decision**: Do not ship — `v1` underperformed `control`.", lose)

        keep = _exec_section(
            _report(
                method="bayesian",
                decision_policy={"enabled": True},
                variants=_variants(("control", 10000, 400), ("v1", 10000, 410)),
            )
        )
        self.assertIn("- **Decision**: Keep running", keep)
        self.assertIn("ablift duration", keep)

    def test_zero_control_relative_lift_none_across_all_methods(self):
        for method in ("bayesian", "sequential", "fixed"):
            with self.subTest(method=method):
                exec_block = _exec_section(
                    _report(
                        method=method,
                        variants=_variants(("control", 500, 0), ("v1", 500, 10)),
                    )
                )
                self.assertIn("relative lift undefined because control is 0", exec_block)
                self.assertNotIn("n/a%", exec_block)

    def test_multi_arm_summarizes_focal_and_other_arms(self):
        bayes_exec = _exec_section(
            _report(
                method="bayesian",
                variants=_variants(
                    ("control", 10000, 400),
                    ("a", 10000, 420),
                    ("b", 10000, 470),
                    ("c", 10000, 380),
                ),
            )
        )
        self.assertIn("Leading arm `b`", bayes_exec)
        self.assertIn("Other arms vs `control`: `a`", bayes_exec)
        self.assertIn("`c`", bayes_exec)
        self.assertIn("chance of being the best arm overall", bayes_exec)
        self.assertIn(
            "40,000 total visitors (10,000 / 10,000 / 10,000 / 10,000 across arms)", bayes_exec
        )

        seq_win_exec = _exec_section(
            _report(
                method="sequential",
                decision_policy={"enabled": True},
                variants=_variants(
                    ("control", 100000, 4000),
                    ("a", 100000, 3400),
                    ("b", 100000, 4600),
                ),
            )
        )
        self.assertIn("- **Decision**: Ship `b` with caution", seq_win_exec)
        self.assertIn("Winner `b`", seq_win_exec)
        self.assertIn("Other arms vs `control`: `a`", seq_win_exec)
        self.assertIn("Note: `a` performed significantly worse than `control`.", seq_win_exec)
        self.assertIn("`other_variant_significantly_worse`", seq_win_exec)

    def test_srm_failure_with_and_without_recommendation(self):
        no_rec = _exec_section(
            _report(
                method="sequential",
                variants=_variants(("control", 10000, 400), ("v1", 5000, 220)),
            )
        )
        self.assertIn("- **Status**: Data quality warning — sample ratio mismatch detected", no_rec)
        self.assertIn("Audit traffic splitting", no_rec)
        self.assertIn("SRM failed (p < 0.0001; traffic split does not match expected)", no_rec)
        self.assertIn("`srm_detected`", no_rec)
        self.assertNotIn("investigate_data_quality", no_rec)

        with_rec = _exec_section(
            _report(
                method="fixed",
                decision_policy={"enabled": True},
                variants=_variants(("control", 10000, 400), ("v1", 5000, 220)),
            )
        )
        self.assertIn("- **Decision**: Do not ship — investigate data quality first", with_rec)
        self.assertIn("SRM failed (p < 0.0001;", with_rec)

    def test_guardrail_pass_and_fail_in_executive_summary(self):
        passing = _exec_section(
            _report(
                method="bayesian",
                guardrails=[
                    {
                        "name": "latency",
                        "control": 400.0,
                        "treatment": 404.0,
                        "direction": "decrease",
                        "max_relative_change": 0.05,
                    }
                ],
            )
        )
        self.assertIn("1 guardrail passed", passing)
        self.assertIn("no risk flags", passing)

        failing_with_rec = _exec_section(
            _report(
                method="sequential",
                decision_policy={"enabled": True},
                guardrails=[
                    {
                        "name": "latency",
                        "control": 400.0,
                        "treatment": 404.0,
                        "direction": "decrease",
                        "max_relative_change": 0.05,
                    },
                    {
                        "name": "bounce",
                        "control": 0.3,
                        "treatment": 0.6,
                        "direction": "decrease",
                        "max_relative_change": 0.05,
                    },
                ],
            )
        )
        self.assertIn("- **Decision**: Do not ship — guardrail check failed.", failing_with_rec)
        self.assertIn("1 of 2 guardrails failed (`bounce`)", failing_with_rec)
        self.assertIn("`guardrail_failure`", failing_with_rec)

        failing_no_rec = _exec_section(
            _report(
                method="sequential",
                guardrails=[
                    {
                        "name": "bounce",
                        "control": 0.3,
                        "treatment": 0.6,
                        "direction": "decrease",
                        "max_relative_change": 0.05,
                    }
                ],
            )
        )
        self.assertIn("- **Status**: Caution — one or more guardrails failed", failing_no_rec)
        self.assertIn("Investigate the failing guardrail metric(s)", failing_no_rec)

    def test_arpu_executive_summary_formatting(self):
        exec_block = _exec_section(
            _report(
                method="fixed",
                primary_metric="arpu",
                variants=_arpu_variants(),
            )
        )
        self.assertIn("`v1` ARPU: 5.60 vs 5.00 for `control` (+0.60, +12.0% relative;", exec_block)
        self.assertNotIn(" pp", exec_block)

    def test_missing_ci_and_infinite_e_value_render_cleanly(self):
        result = analyze(
            parse_payload(
                {
                    "experiment_name": "edge_exp",
                    "method": "sequential",
                    "variants": _variants(("control", 1000, 40), ("v1", 1000, 45)),
                }
            )
        )
        result.comparisons[0].ci_low = None
        result.comparisons[0].ci_high = None
        result.comparisons[0].e_value = float("inf")
        exec_block = _exec_section(build_markdown_report(result))
        self.assertIn("uncertainty interval unavailable", exec_block)
        self.assertIn("e-value inf", exec_block)


if __name__ == "__main__":
    unittest.main()

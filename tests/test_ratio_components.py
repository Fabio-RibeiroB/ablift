"""Ratio comparisons report which side of the ratio moved (issue #178)."""

from __future__ import annotations

import math
import unittest

import numpy as np
from scipy import stats as sps
from test_schema import validate_json_schema

from ablift.engine import analyze, parse_payload
from ablift.reporting import build_markdown_report
from ablift.schemas import get_schema

# The issue's example: revenue per session where revenue per user rose 1% (5.00 to 5.05) and
# sessions per user rose 30% (2.0 to 2.6), so the ratio fell 22%.
ISSUE_PAYLOAD = {
    "experiment_name": "ratio-drift",
    "method": "fixed",
    "primary_metric": "ratio",
    "variants": [
        {
            "name": "control",
            "is_control": True,
            "visitors": 10000,
            "numerator_sum": 50000,
            "denominator_sum": 20000,
            "numerator_sum_squares": 450000,
            "denominator_sum_squares": 60000,
            "numerator_denominator_sum": 140000,
        },
        {
            "name": "treatment",
            "visitors": 10000,
            "numerator_sum": 50500,
            "denominator_sum": 26000,
            "numerator_sum_squares": 460000,
            "denominator_sum_squares": 98000,
            "numerator_denominator_sum": 175000,
        },
    ],
}


def _run(payload: dict, method: str):
    payload = {**payload, "method": method}
    if method == "bayesian":
        payload |= {"samples": 2000, "random_seed": 1}
    return analyze(parse_payload(payload))


def _ratio_arm(name: str, y: np.ndarray, x: np.ndarray, *, is_control: bool = False) -> dict:
    return {
        "name": name,
        "is_control": is_control,
        "visitors": int(y.size),
        "numerator_sum": float(y.sum()),
        "numerator_sum_squares": float((y * y).sum()),
        "denominator_sum": float(x.sum()),
        "denominator_sum_squares": float((x * x).sum()),
        "numerator_denominator_sum": float((y * x).sum()),
    }


class IssueExampleTests(unittest.TestCase):
    def test_components_show_the_denominator_moved(self) -> None:
        # Closed form: s^2 = (sum_sq - sum^2 / n) / (n - 1), se = sqrt(s_c^2 / n + s_t^2 / n).
        n = 10000
        se_num = math.sqrt(((450000 - 50000**2 / n) + (460000 - 50500**2 / n)) / (n - 1) / n)
        se_den = math.sqrt(((60000 - 20000**2 / n) + (98000 - 26000**2 / n)) / (n - 1) / n)
        out_schema = get_schema("analyze-output")
        for method in ("fixed", "sequential", "bayesian"):
            with self.subTest(method=method):
                result = _run(ISSUE_PAYLOAD, method)
                comp = result.comparisons[0]
                self.assertLess(comp.absolute_lift, 0.0)
                parts = comp.ratio_components
                assert parts is not None
                num, den = parts.numerator, parts.denominator
                self.assertAlmostEqual(num.control_mean, 5.0)
                self.assertAlmostEqual(num.treatment_mean, 5.05)
                self.assertAlmostEqual(num.absolute_lift, 0.05)
                assert num.relative_lift is not None
                self.assertAlmostEqual(num.relative_lift, 0.01)
                self.assertAlmostEqual(num.standard_error, se_num, places=12)
                self.assertAlmostEqual(den.control_mean, 2.0)
                self.assertAlmostEqual(den.treatment_mean, 2.6)
                self.assertAlmostEqual(den.absolute_lift, 0.6)
                assert den.relative_lift is not None
                self.assertAlmostEqual(den.relative_lift, 0.3)
                self.assertAlmostEqual(den.standard_error, se_den, places=12)
                self.assertEqual(validate_json_schema(result.to_dict(), out_schema), [])

    def test_report_shows_both_sides(self) -> None:
        report = build_markdown_report(_run(ISSUE_PAYLOAD, "fixed"))
        self.assertIn("Per unit: numerator 5.05 vs 5.00 (+1.0%), denominator 2.60 vs 2.00", report)
        self.assertIn("(+30.0%)", report)
        self.assertIn("  - Numerator per unit: 5.000000 control, 5.050000 treatment", report)
        self.assertIn("  - Denominator per unit: 2.000000 control, 2.600000 treatment", report)


class ReferenceTests(unittest.TestCase):
    def test_standard_error_matches_scipy_welch(self) -> None:
        rng = np.random.default_rng(178)
        xc = rng.poisson(2.0, 400).astype(float) + 1.0
        yc = rng.gamma(2.0, 2.5, 400) * xc
        xt = rng.poisson(2.6, 300).astype(float) + 1.0
        yt = rng.gamma(2.0, 2.5, 300) * xt
        payload = {
            "experiment_name": "ref",
            "primary_metric": "ratio",
            "variants": [_ratio_arm("c", yc, xc, is_control=True), _ratio_arm("t", yt, xt)],
        }
        parts = _run(payload, "fixed").comparisons[0].ratio_components
        assert parts is not None
        for side, (c, t) in ((parts.numerator, (yc, yt)), (parts.denominator, (xc, xt))):
            welch = sps.ttest_ind(t, c, equal_var=False)
            diff = t.mean() - c.mean()
            self.assertAlmostEqual(side.control_mean, c.mean(), places=10)
            self.assertAlmostEqual(side.treatment_mean, t.mean(), places=10)
            self.assertAlmostEqual(side.absolute_lift, diff, places=10)
            # Welch's t is diff / se, so diff / t recovers scipy's unpooled standard error.
            self.assertAlmostEqual(side.standard_error, diff / welch.statistic, places=10)


class ScopeTests(unittest.TestCase):
    def test_other_metrics_have_no_components(self) -> None:
        payload = {
            "experiment_name": "arpu",
            "primary_metric": "arpu",
            "variants": [
                {
                    "name": "c",
                    "is_control": True,
                    "visitors": 100,
                    "revenue_sum": 500.0,
                    "revenue_sum_squares": 4000.0,
                },
                {"name": "t", "visitors": 100, "revenue_sum": 520.0, "revenue_sum_squares": 4100.0},
            ],
        }
        self.assertIsNone(_run(payload, "fixed").comparisons[0].ratio_components)

    def test_zero_numerator_control_has_no_relative_lift(self) -> None:
        x = np.array([1.0, 2.0, 3.0])
        payload = {
            "experiment_name": "zero",
            "primary_metric": "ratio",
            "variants": [
                _ratio_arm("c", np.zeros(3), x, is_control=True),
                _ratio_arm("t", np.array([1.0, 0.0, 2.0]), x),
            ],
        }
        parts = _run(payload, "fixed").comparisons[0].ratio_components
        assert parts is not None
        self.assertIsNone(parts.numerator.relative_lift)
        self.assertEqual(parts.denominator.relative_lift, 0.0)

    def test_secondary_ratio_metric_has_components(self) -> None:
        payload = {
            "experiment_name": "secondary",
            "primary_metric": "conversion_rate",
            "variants": [
                {"name": "control", "is_control": True, "visitors": 10000, "conversions": 500},
                {"name": "treatment", "visitors": 10000, "conversions": 520},
            ],
            "secondary_metrics": [
                {
                    "name": "revenue_per_session",
                    "metric": "ratio",
                    "variants": ISSUE_PAYLOAD["variants"],
                }
            ],
        }
        comp = _run(payload, "fixed").secondary_metrics[0].comparisons[0]
        assert comp.ratio_components is not None
        self.assertAlmostEqual(comp.ratio_components.denominator.relative_lift or 0.0, 0.3)

    def test_stratified_overall_rows_have_none_but_strata_do(self) -> None:
        strata = [
            {"name": "s1", "variants": ISSUE_PAYLOAD["variants"]},
            {"name": "s2", "variants": ISSUE_PAYLOAD["variants"]},
        ]
        payload = {"experiment_name": "strat", "primary_metric": "ratio", "strata": strata}
        for method in ("fixed", "sequential"):
            with self.subTest(method=method):
                result = _run(payload, method)
                assert result.stratified is not None
                self.assertIsNone(result.stratified.overall[0].ratio_components)
                for stratum in result.stratified.strata:
                    self.assertIsNotNone(stratum.comparisons[0].ratio_components)
                self.assertEqual(
                    validate_json_schema(result.to_dict(), get_schema("analyze-output")), []
                )


if __name__ == "__main__":
    unittest.main()

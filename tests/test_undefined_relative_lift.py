"""Relative lift is undefined when the control rate or mean is 0 (issue #96).

``relative_lift``, ``relative_ci_low`` and ``relative_ci_high`` must then be ``null`` for every
method and every metric block, never a ``1e-12``-denominator sentinel such as ``1e10``.
"""

import json
import math
import unittest
from typing import Any

from click.testing import CliRunner

from ablift.cli import cli
from ablift.engine import analyze, parse_payload
from ablift.reporting import build_markdown_report

METHODS = ("bayesian", "fixed", "sequential")
REL_FIELDS = ("relative_lift", "relative_ci_low", "relative_ci_high")


def _arpu_both_zero(method: str) -> dict:
    payload: dict[str, Any] = {
        "experiment_name": "arpu_zero",
        "method": method,
        "primary_metric": "arpu",
        "variants": [
            {
                "name": "control",
                "visitors": 100,
                "conversions": 0,
                "revenue_sum": 0,
                "revenue_sum_squares": 0,
                "is_control": True,
            },
            {
                "name": "treatment",
                "visitors": 100,
                "conversions": 0,
                "revenue_sum": 0,
                "revenue_sum_squares": 0,
                "is_control": False,
            },
        ],
    }
    if method == "bayesian":
        payload["random_seed"] = 7
    return payload


def _conversion_control_zero(method: str) -> dict:
    payload: dict[str, Any] = {
        "experiment_name": "conv_zero",
        "method": method,
        "primary_metric": "conversion_rate",
        "variants": [
            {"name": "control", "visitors": 1000, "conversions": 0, "is_control": True},
            {"name": "treatment", "visitors": 1000, "conversions": 10, "is_control": False},
        ],
    }
    if method == "bayesian":
        payload["random_seed"] = 7
    return payload


def _run_cli(payload: dict) -> dict:
    result = CliRunner().invoke(
        cli, ["analyze", "-", "--no-config"], input=json.dumps(payload), catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


class PrimaryRelativeLiftTests(unittest.TestCase):
    def assert_relative_null(self, comp: dict, label: str) -> None:
        for field in REL_FIELDS:
            self.assertIn(field, comp, label)
            self.assertIsNone(comp[field], f"{label}: {field}={comp[field]!r}")

    def test_arpu_both_arms_zero_revenue(self):
        for method in METHODS:
            with self.subTest(method=method):
                comp = _run_cli(_arpu_both_zero(method))["comparisons"][0]
                self.assertEqual(comp["absolute_lift"], 0.0)
                self.assert_relative_null(comp, method)

    def test_conversion_control_zero_conversions(self):
        for method in METHODS:
            with self.subTest(method=method):
                comp = _run_cli(_conversion_control_zero(method))["comparisons"][0]
                self.assertAlmostEqual(comp["absolute_lift"], 0.01)
                self.assert_relative_null(comp, method)

    def test_bayesian_arpu_posterior_straddling_zero_has_no_relative_interval(self):
        # Control mean is positive but tiny next to its spread, so posterior draws of the
        # control mean cross 0 and the ratio diff / control has no meaningful quantiles.
        payload = {
            "experiment_name": "arpu_straddle",
            "method": "bayesian",
            "primary_metric": "arpu",
            "random_seed": 7,
            "variants": [
                {
                    "name": "control",
                    "visitors": 100,
                    "conversions": 1,
                    "revenue_sum": 1.0,
                    "revenue_sum_squares": 1.0,
                    "is_control": True,
                },
                {
                    "name": "treatment",
                    "visitors": 100,
                    "conversions": 2,
                    "revenue_sum": 2.0,
                    "revenue_sum_squares": 2.0,
                    "is_control": False,
                },
            ],
        }
        comp = _run_cli(payload)["comparisons"][0]
        self.assertAlmostEqual(comp["relative_lift"], 1.0)
        self.assertIsNone(comp["relative_ci_low"])
        self.assertIsNone(comp["relative_ci_high"])

    def test_nonzero_control_keeps_relative_values(self):
        payload = _conversion_control_zero("bayesian")
        payload["variants"][0]["conversions"] = 20
        payload["variants"][1]["conversions"] = 30
        comp = _run_cli(payload)["comparisons"][0]
        self.assertAlmostEqual(comp["relative_lift"], 0.5)
        self.assertTrue(math.isfinite(comp["relative_ci_low"]))
        self.assertLess(comp["relative_ci_low"], comp["relative_lift"])
        self.assertGreater(comp["relative_ci_high"], comp["relative_lift"])


class SecondaryAndGuardrailRelativeLiftTests(unittest.TestCase):
    def _payload(self, method: str, direction: str = "decrease") -> dict:
        payload = _conversion_control_zero(method)
        payload["variants"][0]["conversions"] = 50
        payload["variants"][1]["conversions"] = 55
        payload["secondary_metrics"] = [
            {
                "name": "refunds",
                "metric": "conversion_rate",
                "variants": [
                    {"name": "control", "conversions": 0},
                    {"name": "treatment", "conversions": 10},
                ],
            }
        ]
        payload["guardrails"] = [
            {
                "name": "errors",
                "metric": "conversion_rate",
                "direction": direction,
                "max_relative_change": 0.5,
                "variants": [
                    {"name": "control", "conversions": 0},
                    {"name": "treatment", "conversions": 10},
                ],
            },
            {
                "name": "crashes_threshold",
                "direction": direction,
                "max_relative_change": 0.5,
                "control": 0.0,
                "treatment": 0.01,
            },
        ]
        return payload

    def test_secondary_and_guardrail_comparisons_are_null(self):
        for method in METHODS:
            with self.subTest(method=method):
                out = _run_cli(self._payload(method))
                sec = out["secondary_metrics"][0]["comparisons"][0]
                for field in REL_FIELDS:
                    self.assertIsNone(sec[field], f"secondary {field}")
                stat, threshold = out["guardrails"]
                for field in REL_FIELDS:
                    self.assertIsNone(stat["comparison"][field], f"guardrail {field}")
                self.assertIsNone(stat["relative_change"])
                self.assertIsNone(threshold["relative_change"])

    def test_relative_margin_on_zero_control_is_zero(self):
        # 0 -> 10 errors per 1000 is an unbounded relative increase: it must fail a
        # lower-is-better guardrail whatever the relative tolerance. Before, a control of 0
        # silently turned the 50% relative margin into an absolute margin of 0.5.
        for method in METHODS:
            with self.subTest(method=method):
                stat, threshold = _run_cli(self._payload(method))["guardrails"]
                self.assertIn("control is 0", stat["reason"])
                if method == "sequential":
                    # The margin is 0, but the default mSPRT tau at a zero conversion
                    # baseline is 1e-6, so the always-valid interval is too wide to detect
                    # the regression (issue #95). Check only that the bound is held to 0.
                    self.assertIn("<= 0;", stat["reason"])
                else:
                    self.assertFalse(stat["passed"], stat["reason"])
                self.assertFalse(threshold["passed"], threshold["reason"])
                self.assertIn("control is 0", threshold["reason"])

    def test_zero_control_improvement_passes(self):
        for method in METHODS:
            with self.subTest(method=method):
                stat, threshold = _run_cli(self._payload(method, direction="increase"))[
                    "guardrails"
                ]
                self.assertTrue(stat["passed"], stat["reason"])
                self.assertTrue(threshold["passed"], threshold["reason"])

    def test_both_arms_zero_guardrail_passes(self):
        for method in METHODS:
            with self.subTest(method=method):
                payload = self._payload(method)
                payload["guardrails"][0]["variants"][1]["conversions"] = 0
                payload["guardrails"][1]["treatment"] = 0.0
                stat, threshold = _run_cli(payload)["guardrails"]
                self.assertTrue(stat["passed"], stat["reason"])
                self.assertTrue(threshold["passed"], threshold["reason"])
                self.assertIsNone(stat["relative_change"])
                self.assertIsNone(threshold["relative_change"])


class ReportRenderingTests(unittest.TestCase):
    def test_report_shows_na_for_undefined_relative_lift(self):
        for method in METHODS:
            with self.subTest(method=method):
                payload = SecondaryAndGuardrailRelativeLiftTests()._payload(method)
                payload["variants"][0]["conversions"] = 0
                report = build_markdown_report(analyze(parse_payload(payload)))
                self.assertIn("Relative lift: n/a", report)
                self.assertIn("relative change: n/a", report)
                self.assertNotIn("credible interval (relative lift)", report)
                self.assertNotIn("1000000000", report)


if __name__ == "__main__":
    unittest.main()

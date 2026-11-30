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

    def test_bayesian_negative_control_mean(self):
        # ARPU dominated by refunds: control mean -0.5, treatment -0.4. Before #96 the
        # Bayesian path divided by max(control, 1e-12), giving relative_lift 1e11.
        sd = 14.0
        n = 100_000
        payload = {
            "experiment_name": "arpu_refunds",
            "method": "bayesian",
            "primary_metric": "arpu",
            "random_seed": 7,
            "variants": [
                {
                    "name": "control",
                    "visitors": n,
                    "conversions": 5000,
                    "revenue_sum": -0.5 * n,
                    "revenue_sum_squares": n * (0.5**2 + sd**2),
                    "is_control": True,
                },
                {
                    "name": "treatment",
                    "visitors": n,
                    "conversions": 5000,
                    "revenue_sum": -0.4 * n,
                    "revenue_sum_squares": n * (0.4**2 + sd**2),
                    "is_control": False,
                },
            ],
        }
        comp = _run_cli(payload)["comparisons"][0]
        # Relative to |control|: moving from -0.5 to -0.4 is a 20% improvement.
        self.assertAlmostEqual(comp["relative_lift"], 0.2)
        self.assertAlmostEqual(comp["relative_ci_low"], -0.05, delta=0.02)
        self.assertAlmostEqual(comp["relative_ci_high"], 0.40, delta=0.02)

    def test_nonzero_control_keeps_relative_values(self):
        payload = _conversion_control_zero("bayesian")
        payload["variants"][0]["conversions"] = 20
        payload["variants"][1]["conversions"] = 30
        comp = _run_cli(payload)["comparisons"][0]
        self.assertAlmostEqual(comp["relative_lift"], 0.5)
        self.assertTrue(math.isfinite(comp["relative_ci_low"]))
        self.assertLess(comp["relative_ci_low"], comp["relative_lift"])
        self.assertGreater(comp["relative_ci_high"], comp["relative_lift"])


def _arpu_arm(name: str, visitors: int, aov: float, *, control: bool = False) -> dict:
    """An ARPU arm with 2% conversion and order values of mean ``aov`` and sd $80."""
    conversions = round(visitors * 0.02)
    return {
        "name": name,
        "visitors": visitors,
        "conversions": conversions,
        "revenue_sum": conversions * aov,
        "revenue_sum_squares": conversions * (aov**2 + 80.0**2),
        "is_control": control,
    }


def _realistic_arpu(visitors: int, seed: int) -> dict:
    # Control mean $1.00 (2% x $50), treatment +15%.
    return {
        "experiment_name": "arpu_realistic",
        "method": "bayesian",
        "primary_metric": "arpu",
        "random_seed": seed,
        "variants": [
            _arpu_arm("control", visitors, 50.0, control=True),
            _arpu_arm("treatment", visitors, 57.5),
        ],
    }


class BayesianRelativeIntervalTests(unittest.TestCase):
    """The relative interval is defined when the control's 95% interval excludes 0
    (Fieller-style), not only when every single posterior draw is on one side of 0."""

    def test_realistic_arpu_interval_is_defined_and_stable_across_seeds(self):
        # P(control mean <= 0) is about 0.04% here: a handful of the draws cross 0, which
        # must not null the interval or make it depend on the seed.
        bounds = []
        for seed in range(1, 6):
            comp = _run_cli(_realistic_arpu(2000, seed))["comparisons"][0]
            low, high = comp["relative_ci_low"], comp["relative_ci_high"]
            self.assertIsNotNone(low, f"seed {seed}")
            self.assertIsNotNone(high, f"seed {seed}")
            self.assertTrue(math.isfinite(low) and math.isfinite(high), f"seed {seed}")
            self.assertLess(low, comp["relative_lift"])
            self.assertGreater(high, comp["relative_lift"])
            bounds.append((low, high))
        # Each bound moves by only a few percent of its size from seed to seed (Monte Carlo
        # noise on a heavy-tailed ratio), never between a number and null.
        for side in zip(*bounds, strict=True):
            spread = (max(side) - min(side)) / abs(sum(side) / len(side))
            self.assertLess(spread, 0.06, bounds)

    def test_control_rarely_below_zero_is_defined(self):
        # n=1000/arm: P(control mean <= 0) is about 1%, under the 2.5% cut-off.
        comp = _run_cli(_realistic_arpu(1000, 1))["comparisons"][0]
        self.assertIsNotNone(comp["relative_ci_low"])
        self.assertIsNotNone(comp["relative_ci_high"])
        self.assertTrue(math.isfinite(comp["relative_ci_low"]))
        self.assertTrue(math.isfinite(comp["relative_ci_high"]))

    def test_control_interval_straddling_zero_is_null(self):
        # n=200/arm: P(control mean <= 0) is about 14%, so the control's 95% interval
        # contains 0 and the ratio has no meaningful interval.
        comp = _run_cli(_realistic_arpu(200, 1))["comparisons"][0]
        self.assertAlmostEqual(comp["relative_lift"], 0.15)
        self.assertIsNone(comp["relative_ci_low"])
        self.assertIsNone(comp["relative_ci_high"])


def _zero_control_secondary_and_guardrails(method: str, direction: str = "decrease") -> dict:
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


class SecondaryAndGuardrailRelativeLiftTests(unittest.TestCase):
    def test_secondary_and_guardrail_comparisons_are_null(self):
        for method in METHODS:
            with self.subTest(method=method):
                out = _run_cli(_zero_control_secondary_and_guardrails(method))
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
                stat, threshold = _run_cli(_zero_control_secondary_and_guardrails(method))[
                    "guardrails"
                ]
                self.assertIn("control is 0", stat["reason"])
                if method == "sequential":
                    # The margin is 0, but the default mSPRT tau at a zero conversion
                    # baseline is 1e-6, so the always-valid interval is too wide to detect
                    # the regression (issue #95). Check only that the margin-0 significance
                    # test decided, as it does for max_relative_change 0.
                    self.assertIn("(p=", stat["reason"])
                else:
                    self.assertFalse(stat["passed"], stat["reason"])
                self.assertFalse(threshold["passed"], threshold["reason"])
                self.assertIn("control is 0", threshold["reason"])

    def test_zero_control_improvement_passes(self):
        for method in METHODS:
            with self.subTest(method=method):
                stat, threshold = _run_cli(
                    _zero_control_secondary_and_guardrails(method, direction="increase")
                )["guardrails"]
                self.assertTrue(stat["passed"], stat["reason"])
                self.assertTrue(threshold["passed"], threshold["reason"])

    def test_both_arms_zero_guardrail_passes(self):
        for method in METHODS:
            with self.subTest(method=method):
                payload = _zero_control_secondary_and_guardrails(method)
                payload["guardrails"][0]["variants"][1]["conversions"] = 0
                payload["guardrails"][1]["treatment"] = 0.0
                stat, threshold = _run_cli(payload)["guardrails"]
                self.assertTrue(stat["passed"], stat["reason"])
                self.assertTrue(threshold["passed"], threshold["reason"])
                self.assertIsNone(stat["relative_change"])
                self.assertIsNone(threshold["relative_change"])


def _zero_control_guardrail(method: str, treatment_errors: int, max_relative_change: float) -> dict:
    payload = _conversion_control_zero(method)
    payload["variants"][0]["conversions"] = 50
    payload["variants"][1]["conversions"] = 55
    payload["guardrails"] = [
        {
            "name": "errors",
            "metric": "conversion_rate",
            "direction": "decrease",
            "max_relative_change": max_relative_change,
            "variants": [
                {"name": "control", "conversions": 0},
                {"name": "treatment", "conversions": treatment_errors},
            ],
        }
    ]
    return payload


class ZeroControlGuardrailLimitTests(unittest.TestCase):
    """With a control of 0 every relative limit is an absolute margin of 0, so the verdict
    must not depend on which relative limit was set."""

    def _guardrail(self, method: str, treatment_errors: int, limit: float) -> dict:
        return _run_cli(_zero_control_guardrail(method, treatment_errors, limit))["guardrails"][0]

    def test_zero_and_nonzero_limits_agree_at_five_errors(self):
        for method in ("fixed", "sequential"):
            with self.subTest(method=method):
                strict = self._guardrail(method, 5, 0.0)
                loose = self._guardrail(method, 5, 0.5)
                self.assertEqual(strict["passed"], loose["passed"], (strict, loose))

    def test_zero_and_nonzero_limits_agree_across_treatment_counts(self):
        for method in ("fixed", "sequential"):
            for k in range(40):
                with self.subTest(method=method, treatment_errors=k):
                    strict = self._guardrail(method, k, 0.0)
                    loose = self._guardrail(method, k, 0.5)
                    self.assertEqual(
                        strict["passed"], loose["passed"], (strict["reason"], loose["reason"])
                    )

    def test_zero_limit_has_no_zero_control_note(self):
        # A limit of 0 already allows no regression; the note would only repeat it.
        for method in METHODS:
            with self.subTest(method=method):
                payload = _zero_control_guardrail(method, 10, 0.0)
                payload["guardrails"].append(
                    {
                        "name": "crashes_threshold",
                        "direction": "decrease",
                        "max_relative_change": 0.0,
                        "control": 0.0,
                        "treatment": 0.01,
                    }
                )
                for guardrail in _run_cli(payload)["guardrails"]:
                    self.assertNotIn("control is 0", guardrail["reason"])


class ReportRenderingTests(unittest.TestCase):
    def test_report_shows_na_for_undefined_relative_lift(self):
        for method in METHODS:
            with self.subTest(method=method):
                payload = _zero_control_secondary_and_guardrails(method)
                payload["variants"][0]["conversions"] = 0
                report = build_markdown_report(analyze(parse_payload(payload)))
                self.assertIn("Relative lift: n/a", report)
                self.assertIn("relative change: n/a", report)
                self.assertNotIn("credible interval (relative lift)", report)
                self.assertNotIn("1000000000", report)

    def test_report_shows_zero_absolute_allowance_when_control_is_zero(self):
        for method in METHODS:
            with self.subTest(method=method):
                report = build_markdown_report(
                    analyze(parse_payload(_zero_control_guardrail(method, 10, 0.5)))
                )
                self.assertIn("allowed: 50.000% (0 absolute: control is 0)", report)

    def test_report_allowance_is_plain_when_control_is_not_zero(self):
        payload = _zero_control_guardrail("fixed", 10, 0.5)
        payload["guardrails"][0]["variants"][0]["conversions"] = 10
        report = build_markdown_report(analyze(parse_payload(payload)))
        self.assertIn("allowed: 50.000%\n", report)


if __name__ == "__main__":
    unittest.main()

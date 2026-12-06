"""Relative lift is undefined when the control rate or mean is 0 (issues #96, #102).

``relative_lift``, ``relative_ci_low`` and ``relative_ci_high`` must then be ``null`` for every
method and every metric block, never a ``1e-12``-denominator sentinel such as ``1e10``, a
floating-point cancellation residue (``0.1 + 0.2 - 0.3``), or a CUPED-shifted zero control.
"""

import json
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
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
                # A sequential test needs about 55 events to detect a rise from a zero control;
                # fixed and Bayesian keep the small-count case.
                {"name": "treatment", "conversions": 60 if method == "sequential" else 10},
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
        # 0 -> 60 errors per 1000 is an unbounded relative increase: it must fail a
        # lower-is-better guardrail whatever the relative tolerance. Before, a control of 0
        # silently turned the 50% relative margin into an absolute margin of 0.5, and the
        # sequential default tau collapsed to 1e-6 at a zero control (issue #101).
        for method in METHODS:
            with self.subTest(method=method):
                stat, threshold = _run_cli(_zero_control_secondary_and_guardrails(method))[
                    "guardrails"
                ]
                self.assertIn("control is 0", stat["reason"])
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


def _cuped_arpu_arm(name: str, is_control: bool, y: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    return {
        "name": name,
        "is_control": is_control,
        "visitors": int(y.size),
        "conversions": int(np.sum(y > 0.0)),
        "revenue_sum": float(np.sum(y)),
        "revenue_sum_squares": float(np.sum(y * y)),
        "covariate_sum": float(np.sum(x)),
        "covariate_sum_squares": float(np.sum(x * x)),
        "outcome_covariate_sum": float(np.sum(y * x)),
    }


def _cuped_cr_arm(name: str, is_control: bool, y: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    return {
        "name": name,
        "is_control": is_control,
        "visitors": int(y.size),
        "conversions": int(np.sum(y > 0.5)),
        "covariate_sum": float(np.sum(x)),
        "covariate_sum_squares": float(np.sum(x * x)),
        "outcome_covariate_sum": float(np.sum(y * x)),
    }


class NearZeroCancellationRelativeLiftTests(unittest.TestCase):
    """Issue #102: control means that are 0 up to summation rounding must yield null relative lift,
    while genuinely tiny positive unit-scaled controls must still produce valid finite lifts."""

    def test_cancelled_refund_sum_is_null_for_every_method(self):
        # 0.1 + 0.2 - 0.3 == 5.551115123125783e-17 in IEEE-754 float64.
        residue = 0.1 + 0.2 - 0.3
        self.assertNotEqual(residue, 0.0)
        for method in METHODS:
            with self.subTest(method=method):
                payload: dict[str, Any] = {
                    "experiment_name": "refund_cancel",
                    "method": method,
                    "primary_metric": "arpu",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 100,
                            "conversions": 2,
                            "revenue_sum": residue,
                            "revenue_sum_squares": 0.1**2 + 0.2**2 + 0.3**2,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 100,
                            "conversions": 20,
                            "revenue_sum": 20.0,
                            "revenue_sum_squares": 40.0,
                            "is_control": False,
                        },
                    ],
                }
                if method == "bayesian":
                    payload["random_seed"] = 7
                comp = _run_cli(payload)["comparisons"][0]
                for field in REL_FIELDS:
                    self.assertIsNone(comp[field], f"{method}: {field}={comp[field]!r}")

    def test_cancelled_refund_row_level_csv_is_null_for_every_method(self):
        rows = [
            "variant,revenue",
            "control,0.1",
            "control,0.2",
            "control,-0.3",
            "treatment,1.0",
            "treatment,2.0",
            "treatment,3.0",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "refunds.csv"
            csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            runner = CliRunner()
            for method in METHODS:
                with self.subTest(method=method):
                    args = ["analyze", str(csv_path), "--method", method, "--no-config"]
                    if method == "bayesian":
                        args += ["--random-seed", "7"]
                    res = runner.invoke(cli, args, catch_exceptions=False)
                    self.assertEqual(res.exit_code, 0, res.output)
                    comp = json.loads(res.stdout)["comparisons"][0]
                    for field in REL_FIELDS:
                        self.assertIsNone(comp[field], f"{method}: {field}={comp[field]!r}")

    def test_large_n_sequential_cancellation_is_null_for_every_method(self):
        # 300,000 rows: 100k x 0.1, 100k x 0.2, 100k x -0.3 summed sequentially leaves ~4.7e-13
        # per-user residue (~9800 ulps of RMS), which must still be treated as 0.
        n = 300_000
        s = 0.0
        for _ in range(100_000):
            s += 0.1
        for _ in range(100_000):
            s += 0.2
        for _ in range(100_000):
            s += -0.3
        self.assertGreater(abs(s), 0.0)
        ss = 100_000 * (0.1**2 + 0.2**2 + 0.3**2)
        for method in METHODS:
            with self.subTest(method=method):
                payload: dict[str, Any] = {
                    "experiment_name": "large_n_cancel",
                    "method": method,
                    "primary_metric": "arpu",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": n,
                            "conversions": 200_000,
                            "revenue_sum": s,
                            "revenue_sum_squares": ss,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": n,
                            "conversions": 200_000,
                            "revenue_sum": 1000.0,
                            "revenue_sum_squares": ss + 100.0,
                            "is_control": False,
                        },
                    ],
                }
                if method == "bayesian":
                    payload["random_seed"] = 7
                comp = _run_cli(payload)["comparisons"][0]
                for field in REL_FIELDS:
                    self.assertIsNone(comp[field], f"{method}: {field}={comp[field]!r}")

    def test_cancelled_ratio_numerator_is_null_for_every_method(self):
        residue = 0.1 + 0.2 - 0.3
        for method in METHODS:
            with self.subTest(method=method):
                payload: dict[str, Any] = {
                    "experiment_name": "ratio_cancel",
                    "method": method,
                    "primary_metric": "ratio",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 100,
                            "numerator_sum": residue,
                            "numerator_sum_squares": 0.14,
                            "denominator_sum": 100.0,
                            "denominator_sum_squares": 100.0,
                            "numerator_denominator_sum": residue,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 100,
                            "numerator_sum": 20.0,
                            "numerator_sum_squares": 40.0,
                            "denominator_sum": 100.0,
                            "denominator_sum_squares": 100.0,
                            "numerator_denominator_sum": 20.0,
                            "is_control": False,
                        },
                    ],
                }
                if method == "bayesian":
                    payload["random_seed"] = 7
                comp = _run_cli(payload)["comparisons"][0]
                for field in REL_FIELDS:
                    self.assertIsNone(comp[field], f"{method}: {field}={comp[field]!r}")

    def test_cancelled_secondary_and_statistical_guardrail_are_null(self):
        residue = 0.1 + 0.2 - 0.3
        for method in METHODS:
            with self.subTest(method=method):
                payload = _conversion_control_zero(method)
                payload["variants"][0]["conversions"] = 50
                payload["variants"][1]["conversions"] = 55
                cancelled_arms = [
                    {
                        "name": "control",
                        "revenue_sum": residue,
                        "revenue_sum_squares": 0.14,
                    },
                    {
                        "name": "treatment",
                        "revenue_sum": 50.0,
                        "revenue_sum_squares": 500.0,
                    },
                ]
                payload["secondary_metrics"] = [
                    {"name": "net_rev", "metric": "arpu", "variants": cancelled_arms}
                ]
                payload["guardrails"] = [
                    {
                        "name": "chargebacks",
                        "metric": "arpu",
                        "direction": "decrease",
                        "max_relative_change": 0.5,
                        "variants": cancelled_arms,
                    }
                ]
                res = analyze(parse_payload(payload))
                out = res.to_dict()
                sec = out["secondary_metrics"][0]["comparisons"][0]
                for field in REL_FIELDS:
                    self.assertIsNone(sec[field], f"{method} secondary {field}")
                gr = out["guardrails"][0]
                self.assertIsNone(gr["relative_change"])
                for field in REL_FIELDS:
                    self.assertIsNone(gr["comparison"][field], f"{method} guardrail {field}")
                self.assertIn("control is 0", gr["reason"])
                report = build_markdown_report(res)
                self.assertIn("allowed: 50.000% (0 absolute: control is 0)", report)

    def test_genuinely_tiny_positive_values_preserve_unit_invariance(self):
        # 1e-9 nano-dollar scale: tiny |mean|, equally tiny RMS -> valid finite relative_lift.
        scale = 1e-9
        for method in METHODS:
            with self.subTest(method=method, shape="uniform"):
                payload: dict[str, Any] = {
                    "experiment_name": "nano_arpu",
                    "method": method,
                    "primary_metric": "arpu",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 1000,
                            "conversions": 1000,
                            "revenue_sum": 1000 * 2.0 * scale,
                            "revenue_sum_squares": 1000 * (2.0 * scale) ** 2,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 1000,
                            "conversions": 1000,
                            "revenue_sum": 1000 * 3.0 * scale,
                            "revenue_sum_squares": 1000 * (3.0 * scale) ** 2,
                            "is_control": False,
                        },
                    ],
                }
                if method == "bayesian":
                    payload["random_seed"] = 7
                comp = _run_cli(payload)["comparisons"][0]
                self.assertIsNotNone(comp["relative_lift"])
                self.assertTrue(math.isfinite(comp["relative_lift"]))
                self.assertAlmostEqual(comp["relative_lift"], 0.5, places=12)

            with self.subTest(method=method, shape="sparse_single_buyer"):
                # Single buyer out of 10,000 paying 1e-9: mean = 1e-13, RMS = 1e-11.
                payload = {
                    "experiment_name": "nano_sparse",
                    "method": method,
                    "primary_metric": "arpu",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 10_000,
                            "conversions": 1,
                            "revenue_sum": 1.0 * scale,
                            "revenue_sum_squares": (1.0 * scale) ** 2,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 10_000,
                            "conversions": 2,
                            "revenue_sum": 2.0 * scale,
                            "revenue_sum_squares": 2.0 * (1.0 * scale) ** 2,
                            "is_control": False,
                        },
                    ],
                }
                if method == "bayesian":
                    payload["random_seed"] = 7
                comp = _run_cli(payload)["comparisons"][0]
                self.assertIsNotNone(comp["relative_lift"])
                self.assertAlmostEqual(comp["relative_lift"], 1.0, places=12)

            with self.subTest(method=method, shape="nano_ratio"):
                payload = {
                    "experiment_name": "nano_ratio",
                    "method": method,
                    "primary_metric": "ratio",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 100,
                            "numerator_sum": 100 * 2.0 * scale,
                            "numerator_sum_squares": 100 * (2.0 * scale) ** 2,
                            "denominator_sum": 100.0,
                            "denominator_sum_squares": 100.0,
                            "numerator_denominator_sum": 100 * 2.0 * scale,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 100,
                            "numerator_sum": 100 * 3.0 * scale,
                            "numerator_sum_squares": 100 * (3.0 * scale) ** 2,
                            "denominator_sum": 100.0,
                            "denominator_sum_squares": 100.0,
                            "numerator_denominator_sum": 100 * 3.0 * scale,
                            "is_control": False,
                        },
                    ],
                }
                if method == "bayesian":
                    payload["random_seed"] = 7
                comp = _run_cli(payload)["comparisons"][0]
                self.assertIsNotNone(comp["relative_lift"])
                self.assertAlmostEqual(comp["relative_lift"], 0.5, places=12)


class CupedRelativeLiftBaselineTests(unittest.TestCase):
    """Issue #102: CUPED relative_lift and Bayesian relative CI divide by the unadjusted control
    mean (Deng et al. 2013), returning null when the unadjusted control is 0 or rounding noise."""

    def test_cuped_all_zero_arpu_control_is_null_even_when_adjusted_control_is_nonzero(self):
        rng = np.random.default_rng(7)
        n = 200
        # Control has slightly higher covariate mean so theta > 0 shifts adjusted control negative.
        # Its outcomes are refunds and charges summing to exactly 0 that track the covariate: each
        # arm has its own slope, so an all-zero control would not be adjusted at all.
        x_c = rng.normal(10.5, 2.0, size=n)
        x_t = rng.normal(10.0, 2.0, size=n)
        y_c = np.where(x_c > np.median(x_c), 1.0, -1.0)
        assert y_c.sum() == 0.0
        y_t = 0.5 * x_t + rng.normal(0.0, 1.0, size=n)

        for method in METHODS:
            with self.subTest(method=method):
                payload: dict[str, Any] = {
                    "experiment_name": "cuped_zero_ctrl_arpu",
                    "method": method,
                    "primary_metric": "arpu",
                    "variants": [
                        _cuped_arpu_arm("control", True, y_c, x_c),
                        _cuped_arpu_arm("treatment", False, y_t, x_t),
                    ],
                }
                if method == "bayesian":
                    payload["random_seed"] = 7
                comp = _run_cli(payload)["comparisons"][0]
                # Confirm CUPED genuinely shifted control_rate away from 0 (negative here).
                self.assertLess(comp["control_rate"], 0.0)
                for field in REL_FIELDS:
                    self.assertIsNone(comp[field], f"{method}: {field}={comp[field]!r}")

    def test_cuped_all_zero_conversion_control_is_null(self):
        rng = np.random.default_rng(11)
        n = 300
        x_c = rng.normal(1.2, 1.0, size=n)
        x_t = rng.normal(0.8, 1.0, size=n)
        y_c = np.zeros(n)
        y_t = (x_t + rng.normal(0.0, 0.5, size=n) > 0.5).astype(float)

        for method in METHODS:
            with self.subTest(method=method):
                payload: dict[str, Any] = {
                    "experiment_name": "cuped_zero_ctrl_cr",
                    "method": method,
                    "primary_metric": "conversion_rate",
                    "variants": [
                        _cuped_cr_arm("control", True, y_c, x_c),
                        _cuped_cr_arm("treatment", False, y_t, x_t),
                    ],
                }
                if method == "bayesian":
                    payload["random_seed"] = 7
                comp = _run_cli(payload)["comparisons"][0]
                # A control with no conversions has no slope of its own, so it stays at 0.
                self.assertEqual(comp["control_rate"], 0.0)
                for field in REL_FIELDS:
                    self.assertIsNone(comp[field], f"{method}: {field}={comp[field]!r}")

    def test_cuped_cancelled_refund_control_is_null(self):
        rng = np.random.default_rng(13)
        n = 100
        x_c = rng.normal(10.5, 2.0, size=n)
        x_t = rng.normal(10.0, 2.0, size=n)
        y_t = 0.5 * x_t + rng.normal(0.0, 1.0, size=n)
        residue = 0.1 + 0.2 - 0.3

        for method in METHODS:
            with self.subTest(method=method):
                payload: dict[str, Any] = {
                    "experiment_name": "cuped_cancel_ctrl",
                    "method": method,
                    "primary_metric": "arpu",
                    "variants": [
                        {
                            "name": "control",
                            "is_control": True,
                            "visitors": n,
                            "conversions": 2,
                            "revenue_sum": residue,
                            "revenue_sum_squares": 0.14,
                            "covariate_sum": float(np.sum(x_c)),
                            "covariate_sum_squares": float(np.sum(x_c * x_c)),
                            "outcome_covariate_sum": float(
                                0.1 * x_c[0] + 0.2 * x_c[1] - 0.3 * x_c[2]
                            ),
                        },
                        _cuped_arpu_arm("treatment", False, y_t, x_t),
                    ],
                }
                if method == "bayesian":
                    payload["random_seed"] = 7
                comp = _run_cli(payload)["comparisons"][0]
                self.assertNotEqual(comp["control_rate"], 0.0)
                for field in REL_FIELDS:
                    self.assertIsNone(comp[field], f"{method}: {field}={comp[field]!r}")

    def test_cuped_positive_control_divides_by_unadjusted_control_mean(self):
        rng = np.random.default_rng(42)
        n = 1000
        # Deliberate covariate difference so adjusted control mean differs noticeably from raw.
        x_c = rng.normal(10.0, 3.0, size=n)
        x_t = rng.normal(12.0, 3.0, size=n)
        y_c = 2.0 * x_c + rng.normal(0.0, 2.0, size=n)
        y_t = 2.0 * x_t + 2.0 + rng.normal(0.0, 2.0, size=n)
        unadj_control = float(np.mean(y_c))

        for method in METHODS:
            with self.subTest(method=method):
                payload: dict[str, Any] = {
                    "experiment_name": "cuped_pos_ctrl",
                    "method": method,
                    "primary_metric": "arpu",
                    "variants": [
                        _cuped_arpu_arm("control", True, y_c, x_c),
                        _cuped_arpu_arm("treatment", False, y_t, x_t),
                    ],
                }
                if method == "bayesian":
                    payload["random_seed"] = 7
                comp = _run_cli(payload)["comparisons"][0]
                # Adjusted control differs substantially from unadjusted control (~22 vs ~20).
                self.assertGreater(abs(comp["control_rate"] - unadj_control), 1.0)
                expected_rel = comp["absolute_lift"] / abs(unadj_control)
                wrong_adj_rel = comp["absolute_lift"] / abs(comp["control_rate"])
                self.assertAlmostEqual(comp["relative_lift"], expected_rel, places=12)
                self.assertGreater(abs(comp["relative_lift"] - wrong_adj_rel), 0.005)
                if method == "bayesian":
                    self.assertIsNotNone(comp["relative_ci_low"])
                    self.assertIsNotNone(comp["relative_ci_high"])
                    # Relative CI must bracket the unadjusted-denominator relative lift.
                    self.assertLess(comp["relative_ci_low"], comp["relative_lift"])
                    self.assertGreater(comp["relative_ci_high"], comp["relative_lift"])
                    ci_mid = 0.5 * (comp["relative_ci_low"] + comp["relative_ci_high"])
                    self.assertAlmostEqual(ci_mid, expected_rel, delta=0.003)

    def test_cuped_negative_control_divides_by_abs_unadjusted_control_mean(self):
        rng = np.random.default_rng(51)
        n = 1000
        x_c = rng.normal(10.0, 3.0, size=n)
        x_t = rng.normal(11.5, 3.0, size=n)
        y_c = -2.0 * x_c + rng.normal(0.0, 2.0, size=n)
        y_t = -2.0 * x_t + 2.0 + rng.normal(0.0, 2.0, size=n)
        unadj_control = float(np.mean(y_c))
        self.assertLess(unadj_control, 0.0)

        for method in METHODS:
            with self.subTest(method=method):
                payload: dict[str, Any] = {
                    "experiment_name": "cuped_neg_ctrl",
                    "method": method,
                    "primary_metric": "arpu",
                    "variants": [
                        _cuped_arpu_arm("control", True, y_c, x_c),
                        _cuped_arpu_arm("treatment", False, y_t, x_t),
                    ],
                }
                if method == "bayesian":
                    payload["random_seed"] = 7
                comp = _run_cli(payload)["comparisons"][0]
                expected_rel = comp["absolute_lift"] / abs(unadj_control)
                self.assertAlmostEqual(comp["relative_lift"], expected_rel, places=12)
                if method == "bayesian":
                    self.assertIsNotNone(comp["relative_ci_low"])
                    self.assertIsNotNone(comp["relative_ci_high"])
                    self.assertLess(comp["relative_ci_low"], comp["relative_lift"])
                    self.assertGreater(comp["relative_ci_high"], comp["relative_lift"])

    def test_cuped_bayesian_relative_ci_matches_delta_method_and_coverage_at_high_r2(self):
        """With high R^2 and a large relative lift (50%), shifting adjusted control draws
        without restoring Var(theta * X_bar_c) under-covers (~47% instead of ~95%).
        Including the orthogonal theta * eps_x term must match the delta-method width
        and achieve nominal ~95% coverage."""
        rng = np.random.default_rng(2026)
        n = 2000
        mu_c = 10.0
        true_rel = 0.50
        true_lift = mu_c * true_rel
        # Y = 5*X + noise with X ~ N(2, 2^2), noise sd = 1 -> R^2 = 100 / 101 ~= 0.99.
        # Check analytical delta-method width on a single large-sample draw first.
        x_c = rng.normal(2.0, 2.0, size=n)
        x_t = rng.normal(2.0, 2.0, size=n)
        y_c = 5.0 * x_c + rng.normal(0.0, 1.0, size=n)
        y_t = 5.0 * x_t + true_lift + rng.normal(0.0, 1.0, size=n)
        payload: dict[str, Any] = {
            "experiment_name": "cuped_bayes_width",
            "method": "bayesian",
            "primary_metric": "arpu",
            "samples": 40_000,
            "random_seed": 7,
            "variants": [
                _cuped_arpu_arm("control", True, y_c, x_c),
                _cuped_arpu_arm("treatment", False, y_t, x_t),
            ],
        }
        comp = analyze(parse_payload(payload)).comparisons[0]
        self.assertIsNotNone(comp.relative_ci_low)
        self.assertIsNotNone(comp.relative_ci_high)
        assert comp.relative_ci_low is not None and comp.relative_ci_high is not None
        actual_width = comp.relative_ci_high - comp.relative_ci_low

        # Delta-method variance of R = D / Y_bar_c where Cov(D, Y_bar_c) = -Var(adj_c):
        # Var(R) = Var(D)/mu^2 + D^2 * Var(Y_bar_c)/mu^4 + 2 * D * Var(adj_c)/mu^3.
        raw_c = float(np.mean(y_c))
        var_yc = float(np.var(y_c, ddof=1)) / n
        res_c = y_c - 5.0 * x_c
        res_t = y_t - 5.0 * x_t
        var_adj_c = float(np.var(res_c, ddof=1)) / n
        var_d = var_adj_c + float(np.var(res_t, ddof=1)) / n
        d = comp.absolute_lift
        delta_var = (
            var_d / (raw_c**2) + (d**2) * var_yc / (raw_c**4) + 2.0 * d * var_adj_c / (raw_c**3)
        )
        expected_width = 2.0 * 1.959963984540054 * math.sqrt(delta_var)
        self.assertAlmostEqual(actual_width, expected_width, delta=0.06 * expected_width)

        # Empirical 95% coverage across 150 simulated experiments must stay near 95%
        # (a shift-only denominator collapses to ~47% here).
        covered = 0
        trials = 150
        for trial in range(trials):
            xc = rng.normal(2.0, 2.0, size=n)
            xt = rng.normal(2.0, 2.0, size=n)
            yc = 5.0 * xc + rng.normal(0.0, 1.0, size=n)
            yt = 5.0 * xt + true_lift + rng.normal(0.0, 1.0, size=n)
            p = {
                "experiment_name": f"cov_{trial}",
                "method": "bayesian",
                "primary_metric": "arpu",
                "samples": 4000,
                "random_seed": trial + 1,
                "variants": [
                    _cuped_arpu_arm("control", True, yc, xc),
                    _cuped_arpu_arm("treatment", False, yt, xt),
                ],
            }
            c0 = analyze(parse_payload(p)).comparisons[0]
            assert c0.relative_ci_low is not None and c0.relative_ci_high is not None
            if c0.relative_ci_low <= true_rel <= c0.relative_ci_high:
                covered += 1
        coverage = covered / trials
        self.assertGreaterEqual(coverage, 0.88, f"Expected ~95% coverage, got {coverage:.3f}")

    def test_cuped_bayesian_fieller_nulls_relative_ci_when_raw_control_crosses_zero(self):
        """Even when the CUPED-adjusted control mean has tiny SE, if the unadjusted control
        mean's 95% interval crosses 0 due to theta * SE(X_bar_c), Fieller must null the
        relative credible interval."""
        rng = np.random.default_rng(99)
        n = 200
        # Y = 10*X + small noise where X ~ N(0.15, 2.0^2) -> raw control mean ~1.5,
        # SE(Y_bar_c) ~= 10 * 2 / sqrt(200) ~= 1.41 (so 95% interval crosses 0!),
        # whereas SE(adj_c) ~= 0.1 / sqrt(200) ~= 0.007 (would falsely pass Fieller without eps_x).
        x_c = rng.normal(0.15, 2.0, size=n)
        x_t = rng.normal(0.15, 2.0, size=n)
        y_c = 10.0 * x_c + rng.normal(0.0, 0.1, size=n)
        y_t = 10.0 * x_t + 0.5 + rng.normal(0.0, 0.1, size=n)
        # Ensure raw control mean is strictly positive (~1.0-2.0) so only denominator spread crosses 0.
        y_c = y_c - float(np.mean(y_c)) + 1.5
        payload: dict[str, Any] = {
            "experiment_name": "cuped_fieller_raw_cross",
            "method": "bayesian",
            "primary_metric": "arpu",
            "samples": 20_000,
            "random_seed": 7,
            "variants": [
                _cuped_arpu_arm("control", True, y_c, x_c),
                _cuped_arpu_arm("treatment", False, y_t, x_t),
            ],
        }
        comp = analyze(parse_payload(payload)).comparisons[0]
        self.assertIsNotNone(comp.relative_lift)
        self.assertIsNone(comp.relative_ci_low)
        self.assertIsNone(comp.relative_ci_high)


if __name__ == "__main__":
    unittest.main()

"""Edge-case and realistic-usage tests for ablift.engine and ablift.planning."""

import math
import unittest
from typing import Any

import numpy as np
import pytest
from scipy.stats import chisquare, fisher_exact, ttest_ind
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from ablift.connectors import build_payload_from_rows
from ablift.engine import (
    always_valid_ci_margin,
    analyze,
    evaluate_guardrails,
    evaluate_srm,
    msprt_statistic,
    parse_payload,
    validate_input,
)
from ablift.models import GuardrailInput, VariantInput
from ablift.planning import (
    bayesian_duration_conversion,
    fixed_horizon_duration_conversion,
    sequential_duration_conversion,
)


def var(name, visitors, conversions=0, control=False, rev=None, sq=None):
    return {
        "name": name,
        "visitors": visitors,
        "conversions": conversions,
        "is_control": control,
        "revenue_sum": rev,
        "revenue_sum_squares": sq,
    }


def build(variants, **kw):
    payload = {"variants": variants}
    payload.update(kw)
    # samples only applies to (and is only accepted for) bayesian runs.
    if payload.get("method", "bayesian") == "bayesian":
        payload.setdefault("samples", 3000)
    # Recommendations are opt-in; these tests exercise the sequential/fixed
    # recommendation logic, so opt in unless a test sets its own policy.
    if payload.get("method", "bayesian") != "bayesian":
        payload.setdefault("decision_policy", {"enabled": True})
    return parse_payload(payload)


def run(variants, **kw):
    return analyze(build(variants, **kw))


def two_arm(c_conv, t_conv, n=100_000, **kw):
    return [var("control", n, c_conv, True), var("v1", n, t_conv)]


def all_finite(testcase, comparison):
    for field in (
        "control_rate",
        "treatment_rate",
        "absolute_lift",
        "relative_lift",
        "p_value",
        "e_value",
        "probability_beats_control",
        "expected_loss",
        "ci_low",
        "ci_high",
        "relative_ci_low",
        "relative_ci_high",
    ):
        value = getattr(comparison, field)
        if value is not None:
            testcase.assertTrue(math.isfinite(value), f"{field}={value}")


class ValidateInputErrors(unittest.TestCase):
    def check(self, variants, message, **kw):
        with self.assertRaises(ValueError) as ctx:
            validate_input(build(variants, **kw))
        self.assertIn(message, str(ctx.exception))

    def test_single_variant(self):
        self.check([var("control", 100, 5, True)], "At least 2 variants")

    def test_no_variants(self):
        self.check([], "At least 2 variants")

    def test_no_control(self):
        self.check([var("a", 100, 5), var("b", 100, 6)], "Exactly one variant")

    def test_two_controls(self):
        self.check([var("a", 100, 5, True), var("b", 100, 6, True)], "Exactly one variant")

    def test_zero_visitors(self):
        self.check([var("control", 0, 0, True), var("v1", 100, 5)], "visitors must be positive")

    def test_negative_visitors(self):
        self.check(
            [var("control", 100, 5, True), var("v1", -5, 0)], "visitors must be positive for v1"
        )

    def test_negative_conversions(self):
        self.check(
            [var("control", 100, -1, True), var("v1", 100, 5)],
            "conversions must be non-negative for control",
        )

    def test_conversions_exceed_visitors(self):
        self.check(
            [var("control", 100, 5, True), var("v1", 100, 101)],
            "conversions cannot exceed visitors for v1",
        )

    def test_alpha_bounds(self):
        for alpha in (0, 1, -0.1, 1.5):
            with self.subTest(alpha=alpha):
                self.check(two_arm(5, 6, 100), "alpha must be in (0, 1)", alpha=alpha)

    def test_unknown_method(self):
        self.check(two_arm(5, 6, 100), "method must be", method="frequentist")

    def test_unknown_metric(self):
        self.check(two_arm(5, 6, 100), "primary_metric must be", primary_metric="aov")

    def test_bad_probability_threshold(self):
        for p in (0, 1, 1.2):
            with self.subTest(p=p):
                self.check(
                    two_arm(5, 6, 100),
                    "bayes_prob_beats_control must be in (0, 1)",
                    decision_policy={"bayes_prob_beats_control": p},
                )

    def test_negative_expected_loss_threshold(self):
        self.check(
            two_arm(5, 6, 100),
            "max_expected_loss must be non-negative",
            decision_thresholds={"max_expected_loss": -0.1},
        )

    def test_enabled_policy_without_thresholds(self):
        inp = build(two_arm(5, 6, 100))
        inp.decision_policy.enabled = True
        inp.decision_policy.thresholds = None
        with self.assertRaisesRegex(ValueError, "thresholds were not provided"):
            validate_input(inp)

    def test_arpu_missing_revenue(self):
        self.check(
            [var("control", 100, 5, True, rev=10.0, sq=20.0), var("v1", 100, 6)],
            "ARPU requires revenue_sum and revenue_sum_squares for v1",
            primary_metric="arpu",
        )

    def test_samples_non_positive(self):
        self.check(two_arm(5, 6, 100), "below the minimum of 1,000", samples=0)

    def test_tau_non_positive(self):
        self.check(
            two_arm(5, 6, 100),
            "sequential_tau must be positive",
            method="sequential",
            sequential_tau=0,
        )

    def test_disabled_policy_skips_threshold_validation(self):
        res = run(two_arm(5, 6, 100), decision_policy={"enabled": False})
        self.assertIsNone(res.recommendation)

    def test_parse_payload_errors(self):
        with self.assertRaisesRegex(ValueError, "missing required field"):
            parse_payload({})
        with self.assertRaisesRegex(ValueError, "JSON object"):
            parse_payload([])  # ty: ignore[invalid-argument-type]
        with self.assertRaisesRegex(ValueError, "Invalid input structure"):
            parse_payload({"variants": [{"name": "a", "visitors": 1, "bogus": 2}]})


class DegenerateData(unittest.TestCase):
    def test_zero_conversions_everywhere_bayesian(self):
        res = run(two_arm(0, 0))
        c = res.comparisons[0]
        all_finite(self, c)
        self.assertEqual(c.absolute_lift, 0.0)
        self.assertAlmostEqual(c.probability_beats_control, 0.5, delta=0.05)
        self.assertGreaterEqual(c.expected_loss, 0.0)

    def test_zero_conversions_everywhere_sequential(self):
        res = run(two_arm(0, 0), method="sequential")
        c = res.comparisons[0]
        all_finite(self, c)
        self.assertFalse(c.significant)
        self.assertEqual(res.recommendation.action, "continue_collecting_data")

    def test_hundred_percent_conversion_in_treatment(self):
        for method in ("bayesian", "sequential"):
            with self.subTest(method=method):
                res = run([var("control", 1000, 50, True), var("v1", 1000, 1000)], method=method)
                c = res.comparisons[0]
                all_finite(self, c)
                self.assertAlmostEqual(c.treatment_rate, 1.0)
                self.assertGreater(c.absolute_lift, 0.9)

    def test_hundred_percent_in_all_arms(self):
        for method in ("bayesian", "sequential"):
            with self.subTest(method=method):
                res = run([var("control", 500, 500, True), var("v1", 500, 500)], method=method)
                all_finite(self, res.comparisons[0])
                self.assertEqual(res.comparisons[0].absolute_lift, 0.0)

    def test_zero_control_conversions_positive_treatment(self):
        res = run([var("control", 1000, 0, True), var("v1", 1000, 10)], method="sequential")
        all_finite(self, res.comparisons[0])
        self.assertEqual(res.comparisons[0].control_rate, 0.0)
        self.assertAlmostEqual(res.comparisons[0].absolute_lift, 0.01)

    def test_tiny_samples_are_finite(self):
        for n, c, t in ((1, 0, 1), (1, 1, 0), (2, 1, 1), (2, 0, 2)):
            for method in ("bayesian", "sequential"):
                with self.subTest(n=n, c=c, t=t, method=method):
                    res = run(two_arm(c, t, n), method=method)
                    all_finite(self, res.comparisons[0])

    def test_tiny_samples_bayesian_never_ships(self):
        for n, c, t in ((1, 0, 1), (2, 0, 2)):
            with self.subTest(n=n):
                res = run(two_arm(c, t, n), decision_policy={"enabled": True})
                self.assertEqual(res.recommendation.action, "continue_collecting_data")

    def test_tiny_samples_sequential_not_significant(self):
        # Regression (was a bug): engine.py two_proportion_test floors the unpooled variance at 1e-18, so
        # 0/1 vs 1/1 (or 0/2 vs 2/2) gives se=1e-9 and an astronomically large e-value:
        # the mSPRT "ships" a variant on one or two users.
        for n, c, t in ((1, 0, 1), (2, 0, 2)):
            res = run(two_arm(c, t, n), method="sequential")
            self.assertFalse(res.comparisons[0].significant, f"n={n}")
            self.assertNotEqual(res.recommendation.action, "ship_v1")

    def test_arpu_zero_variance_bayesian(self):
        # Every user spends exactly 10.
        n = 500
        res = run(
            [
                var("control", n, n, True, rev=10.0 * n, sq=100.0 * n),
                var("v1", n, n, rev=12.0 * n, sq=144.0 * n),
            ],
            primary_metric="arpu",
        )
        c = res.comparisons[0]
        all_finite(self, c)
        self.assertAlmostEqual(c.absolute_lift, 2.0)
        self.assertAlmostEqual(c.relative_lift, 0.2)
        self.assertGreater(c.probability_beats_control, 0.99)

    def test_arpu_zero_variance_sequential(self):
        n = 500
        res = run(
            [
                var("control", n, n, True, rev=10.0 * n, sq=100.0 * n),
                var("v1", n, n, rev=12.0 * n, sq=144.0 * n),
            ],
            primary_metric="arpu",
            method="sequential",
        )
        c = res.comparisons[0]
        all_finite(self, c)
        self.assertTrue(c.significant)
        self.assertEqual(res.recommendation.action, "ship_v1")

    def test_fixed_arpu_constant_spend_arms(self):
        # Every user in an arm pays the same price. Summing 1000 x 0.7 in floating point leaves
        # a ~1e-13 positive "variance", which used to give a Welch t of ~1e9 and
        # "Error: math domain error". It is rounding, so both arms have zero variance and the
        # difference is exact.
        n = 1000
        res = run(
            [
                var("control", n, n, True, rev=699.9999999999999, sq=490.00000000000006),
                var("v1", n, n, rev=24990.000000000007, sq=624500.1000000001),
            ],
            primary_metric="arpu",
            method="fixed",
        )
        c = res.comparisons[0]
        self.assertTrue(c.significant)
        self.assertEqual(c.p_value, 0.0)
        self.assertEqual((c.ci_low, c.ci_high), (c.absolute_lift, c.absolute_lift))

    def test_constant_spend_at_the_same_price_is_not_a_difference(self):
        # 999 x 0.70 and 1000 x 0.70 have means one ulp apart. With zero variance that used to
        # count as an exact, significant difference (p = 0) in the fixed-horizon test. Row-level
        # input knows the variance is exactly 0. As sums the same arms cannot be told from a
        # spread lost to rounding, so they are rejected (#240).
        cases = (
            (0.7, 999, 1000),
            (24.99, 2, 4097),
            (0.1, 2, 3),
            (1e8, 7, 100_001),
            (1e8 + 0.37, 2, 4097),
        )
        for price, n1, n2 in cases:
            rows = [{"arm": "control", "revenue": repr(price)}] * n1 + [
                {"arm": "v1", "revenue": repr(price)}
            ] * n2
            c_sum, t_sum = float(np.full(n1, price).sum()), float(np.full(n2, price).sum())
            c_sq, t_sq = (
                float((np.full(n1, price) ** 2).sum()),
                float((np.full(n2, price) ** 2).sum()),
            )
            for method in ("fixed", "sequential"):
                with self.subTest(price=price, n1=n1, n2=n2, method=method):
                    payload = build_payload_from_rows(
                        rows, defaults={"method": method, "primary_metric": "arpu"}
                    )
                    c = analyze(parse_payload(payload)).comparisons[0]
                    self.assertFalse(c.significant)
                    self.assertEqual(c.p_value, 1.0)
                    assert c.ci_low is not None and c.ci_high is not None
                    self.assertLessEqual(c.ci_low, 0.0)
                    self.assertGreaterEqual(c.ci_high, 0.0)
                    with self.assertRaisesRegex(ValueError, "revenue_sum_squares"):
                        run(
                            [
                                var("control", n1, n1, True, rev=c_sum, sq=c_sq),
                                var("v1", n2, n2, rev=t_sum, sq=t_sq),
                            ],
                            primary_metric="arpu",
                            method=method,
                        )

    def test_tiny_real_variance_at_ab_scale_is_not_collapsed_to_zero(self):
        # 1e6 users per arm paying 9.99, with ~100 paying 10.00: a real variance of about 1e-8
        # (CV ~1e-5). Treating it as rounding error made p = 0 and "significant", while Welch's
        # test on the raw values says p ~ 0.49.
        n = 1_000_000
        control = np.full(n, 9.99)
        control[:100] = 10.00
        treatment = np.full(n, 9.99)
        treatment[:110] = 10.00
        arms = [
            var("control", n, n, True, rev=float(control.sum()), sq=float((control**2).sum())),
            var("v1", n, n, rev=float(treatment.sum()), sq=float((treatment**2).sum())),
        ]
        expected = ttest_ind(treatment, control, equal_var=False).pvalue
        fixed = run(arms, primary_metric="arpu", method="fixed").comparisons[0]
        self.assertAlmostEqual(fixed.p_value, expected, delta=1e-6)
        self.assertFalse(fixed.significant)
        sequential = run(arms, primary_metric="arpu", method="sequential").comparisons[0]
        self.assertFalse(sequential.significant)

    def test_constant_spend_at_different_prices_is_certain_in_every_method(self):
        n = 1000
        arms = [
            var("control", n, n, True, rev=699.9999999999999, sq=490.00000000000006),
            var("v1", n, n, rev=24990.000000000007, sq=624500.1000000001),
        ]
        for method in ("fixed", "sequential", "bayesian"):
            with self.subTest(method=method):
                c = run(arms, primary_metric="arpu", method=method).comparisons[0]
                self.assertAlmostEqual(c.absolute_lift, 24.29, places=9)
                if method == "bayesian":
                    self.assertEqual(c.probability_beats_control, 1.0)
                else:
                    self.assertTrue(c.significant)

    def test_fixed_arpu_denormal_variance_does_not_crash(self):
        # var / n squared underflowed to 0.0 in the Welch-Satterthwaite denominator.
        res = run(
            [
                var("control", 2, 2, True, rev=0.0, sq=0.0),
                var("v1", 2, 2, rev=0.0, sq=2e-175),
            ],
            primary_metric="arpu",
            method="fixed",
        )
        self.assertFalse(res.comparisons[0].significant)
        self.assertEqual(res.comparisons[0].p_value, 1.0)

    def test_arpu_all_zero_revenue(self):
        for method in ("bayesian", "sequential"):
            with self.subTest(method=method):
                res = run(
                    [
                        var("control", 300, 0, True, rev=0.0, sq=0.0),
                        var("v1", 300, 0, rev=0.0, sq=0.0),
                    ],
                    primary_metric="arpu",
                    method=method,
                )
                c = res.comparisons[0]
                all_finite(self, c)
                self.assertEqual(c.absolute_lift, 0.0)

    def test_arpu_single_user_arms_not_significant(self):
        # Regression (was a bug): sequential ARPU: n=1 gives variance 0, se is floored at
        # 1e-9, so a single user per arm is declared significant.
        res = run(
            [var("control", 1, 1, True, rev=5.0, sq=25.0), var("v1", 1, 1, rev=6.0, sq=36.0)],
            primary_metric="arpu",
            method="sequential",
        )
        all_finite(self, res.comparisons[0])
        self.assertFalse(res.comparisons[0].significant)

    def test_arpu_float_rounding_negative_variance_is_clamped(self):
        # sum_squares slightly below sum^2/n due to rounding must not yield NaN.
        res = run(
            [
                var("control", 10, 10, True, rev=30.0, sq=89.9999999),
                var("v1", 10, 10, rev=31.0, sq=96.1),
            ],
            primary_metric="arpu",
            method="sequential",
        )
        all_finite(self, res.comparisons[0])


class ExtremeDesigns(unittest.TestCase):
    """Many arms, lopsided arms, extreme mixing parameters and single outliers."""

    def test_eleven_treatments_use_bonferroni_alpha_over_eleven(self):
        conversions = [400, 400, 410, 420, 430, 440, 450, 460, 470, 480, 500, 520]
        variants = [
            var("control" if i == 0 else f"v{i}", 10_000, x, i == 0)
            for i, x in enumerate(conversions)
        ]
        m = len(conversions) - 1
        fixed = run(variants, method="fixed", decision_policy={"enabled": False})
        self.assertAlmostEqual(
            fixed.analysis_settings.multiple_comparisons["alpha_per_comparison"], 0.05 / m
        )
        for comp, x in zip(fixed.comparisons, conversions[1:], strict=True):
            _, ref_p = proportions_ztest([x, 400], [10_000, 10_000])
            ref_lo, ref_hi = confint_proportions_2indep(
                x, 10_000, 400, 10_000, method="newcombe", compare="diff", alpha=0.05 / m
            )
            assert comp.raw_p_value is not None and comp.p_value is not None
            self.assertAlmostEqual(comp.raw_p_value, float(ref_p), places=10)
            self.assertAlmostEqual(comp.p_value, min(1.0, float(ref_p) * m), places=10)
            self.assertEqual(comp.significant, float(ref_p) * m <= 0.05)
            assert comp.ci_low is not None and comp.ci_high is not None
            self.assertAlmostEqual(comp.ci_low, float(ref_lo), places=10)
            self.assertAlmostEqual(comp.ci_high, float(ref_hi), places=10)
        # 520 vs 400 of 10k: raw p ~= 1e-4 rejects at 0.05/11; 460 vs 400 (raw p ~= 0.04) does not.
        by = {c.treatment: c.significant for c in fixed.comparisons}
        self.assertEqual((by["v11"], by["v7"]), (True, False))

        sequential = run(variants, method="sequential", decision_policy={"enabled": False})
        for comp in sequential.comparisons:
            assert comp.e_threshold is not None
            self.assertAlmostEqual(comp.e_threshold, m / 0.05)

    def test_tiny_arm_next_to_huge_arm_uses_fisher_exact(self):
        res = run(
            [var("control", 10**7, 4 * 10**5, True), var("v1", 50, 6)],
            method="fixed",
            expected_split=[10**7, 50],
        )
        comp = res.comparisons[0]
        expected = fisher_exact([[6, 44], [4 * 10**5, 10**7 - 4 * 10**5]]).pvalue
        assert comp.raw_p_value is not None
        self.assertAlmostEqual(comp.raw_p_value, float(expected), places=10)
        self.assertIsNone(comp.test_statistic)
        self.assertIn("sparse_conversions", res.risk_flags)
        self.assertTrue(res.srm.passed)

    def test_extreme_sequential_tau(self):
        variants = two_arm(4000, 4600)
        default = run(variants, method="sequential").comparisons[0]
        self.assertTrue(default.significant)
        # tau -> 0 puts all prior mass on "no effect": the e-value tends to 1 and never rejects.
        tiny = run(variants, method="sequential", sequential_tau=1e-9).comparisons[0]
        assert tiny.e_value is not None
        self.assertAlmostEqual(tiny.e_value, 1.0, places=6)
        self.assertFalse(tiny.significant)
        # A huge tau spreads the prior so thin that a 15% lift is no longer conclusive.
        huge = run(variants, method="sequential", sequential_tau=1e6).comparisons[0]
        self.assertFalse(huge.significant)
        for comp in (tiny, huge):
            all_finite(self, comp)
            assert comp.ci_low is not None and comp.ci_high is not None
            self.assertLess(comp.ci_low, comp.absolute_lift)
            self.assertGreater(comp.ci_high, comp.absolute_lift)

    def test_single_whale_does_not_make_arpu_significant(self):
        rng = np.random.default_rng(8)
        n = 10_000
        control = rng.exponential(10.0, n)
        treatment = rng.exponential(10.0, n)
        treatment[0] = 1e6  # one customer spends 100x the whole arm's typical total
        variants = [
            var("control", n, n, True, float(control.sum()), float((control**2).sum())),
            var("v1", n, n, rev=float(treatment.sum()), sq=float((treatment**2).sum())),
        ]
        fixed = run(variants, primary_metric="arpu", method="fixed").comparisons[0]
        ref = ttest_ind(treatment, control, equal_var=False)
        assert fixed.raw_p_value is not None
        self.assertAlmostEqual(fixed.raw_p_value, float(ref.pvalue), places=8)
        self.assertFalse(fixed.significant)
        sequential = run(variants, primary_metric="arpu", method="sequential").comparisons[0]
        self.assertFalse(sequential.significant)


class SrmBehaviour(unittest.TestCase):
    def test_srm_assumes_equal_split_documented(self):
        # An intentional 90/10 rollout is indistinguishable from an SRM here: the check
        # always compares against an equal split.
        srm = evaluate_srm([VariantInput("a", 90_000), VariantInput("b", 10_000)])
        self.assertFalse(srm.passed)
        self.assertEqual(srm.expected, [50_000.0, 50_000.0])

    def test_mild_imbalance_passes(self):
        srm = evaluate_srm([VariantInput("a", 50_000), VariantInput("b", 50_300)])
        self.assertTrue(srm.passed)
        self.assertAlmostEqual(srm.p_value, chisquare([50_000, 50_300]).pvalue, places=12)

    def test_perfect_split_p_value_is_one(self):
        # Regression (was a bug): engine.py evaluate_srm: Wilson-Hilferty with chi2=0 is clamped to x=1e-12
        # and yields p~0.95 for a perfectly equal split (exact chi-square p-value is 1.0).
        srm = evaluate_srm([VariantInput("a", 1000), VariantInput("b", 1000)])
        self.assertTrue(srm.passed)
        self.assertEqual(srm.p_value, 1.0)

    def test_three_arm_srm(self):
        srm = evaluate_srm(
            [VariantInput("a", 10_000), VariantInput("b", 10_000), VariantInput("c", 7_000)]
        )
        self.assertFalse(srm.passed)
        self.assertEqual(srm.expected, [9_000.0, 9_000.0, 9_000.0])
        self.assertAlmostEqual(srm.p_value, chisquare([10_000, 10_000, 7_000]).pvalue, places=12)

    def test_srm_extreme_imbalance_underflows_to_zero_not_negative(self):
        srm = evaluate_srm([VariantInput("a", 1), VariantInput("b", 10**9)])
        self.assertEqual(srm.p_value, chisquare([1, 10**9]).pvalue)  # both underflow to 0.0
        self.assertFalse(srm.passed)


class SrmExpectedSplitTests(unittest.TestCase):
    def test_unequal_90_10_passes_with_expected_split_list_and_allows_shipping(self):
        res = run(
            [var("control", 90_000, 3600, True), var("v1", 10_000, 500)],
            method="sequential",
            expected_split=[0.9, 0.1],
        )
        self.assertTrue(res.srm.passed)
        self.assertAlmostEqual(res.srm.p_value, 1.0, places=6)
        self.assertEqual(res.srm.expected, [90_000.0, 10_000.0])
        self.assertEqual(res.srm.expected_proportions, [0.9, 0.1])
        self.assertEqual(res.recommendation.action, "ship_v1")
        self.assertEqual(res.recommendation.risk_flags, [])

    def test_unequal_90_10_skewed_fails_with_srm_detected(self):
        res = run(
            [var("control", 85_000, 3400, True), var("v1", 15_000, 750)],
            method="sequential",
            expected_split=[90, 10],
        )
        self.assertFalse(res.srm.passed)
        self.assertEqual(res.srm.expected, [90_000.0, 10_000.0])
        self.assertEqual(res.srm.expected_proportions, [0.9, 0.1])
        self.assertEqual(res.recommendation.action, "investigate_data_quality")
        self.assertIn("srm_detected", res.recommendation.risk_flags)

    def test_expected_split_dict_matches_by_variant_name_regardless_of_key_order(self):
        res = run(
            [
                var("control", 50_000, 2000, True),
                var("v1", 25_000, 1000),
                var("v2", 25_000, 1050),
            ],
            expected_split={"v2": 25, "control": 50, "v1": 25},
        )
        self.assertTrue(res.srm.passed)
        self.assertAlmostEqual(res.srm.p_value, 1.0, places=6)
        self.assertEqual(res.srm.expected_proportions, [0.5, 0.25, 0.25])
        self.assertEqual(res.srm.expected, [50_000.0, 25_000.0, 25_000.0])

    def test_per_variant_expected_share_normalizes_and_passes(self):
        variants = [
            {**var("control", 80_000, 3200, True), "expected_share": 80},
            {**var("v1", 20_000, 900), "expected_share": 20},
        ]
        res = run(variants, method="sequential")
        self.assertTrue(res.srm.passed)
        self.assertAlmostEqual(res.srm.p_value, 1.0, places=6)
        self.assertEqual(res.srm.expected_proportions, [0.8, 0.2])
        self.assertEqual(res.srm.expected, [80_000.0, 20_000.0])

    def test_per_variant_expected_share_skewed_fails_srm(self):
        variants = [
            {**var("control", 50_000, 2000, True), "expected_share": 0.8},
            {**var("v1", 50_000, 2200), "expected_share": 0.2},
        ]
        res = run(variants, method="sequential")
        self.assertFalse(res.srm.passed)
        self.assertEqual(res.recommendation.action, "investigate_data_quality")
        self.assertIn("srm_detected", res.recommendation.risk_flags)

    def test_rejects_both_expected_split_and_expected_share(self):
        variants = [
            {**var("control", 8000, 320, True), "expected_share": 0.8},
            {**var("v1", 2000, 90), "expected_share": 0.2},
        ]
        with self.assertRaisesRegex(ValueError, "Cannot specify both"):
            run(variants, expected_split=[0.8, 0.2])

    def test_rejects_partial_expected_share(self):
        variants = [
            {**var("control", 8000, 320, True), "expected_share": 0.8},
            var("v1", 2000, 90),
        ]
        with self.assertRaisesRegex(ValueError, "all variants or none"):
            run(variants)

    def test_rejects_invalid_expected_share_values(self):
        for bad in (0, 0.0, -0.5, float("nan"), float("inf"), float("-inf"), "0.5", True, False):
            with self.subTest(bad=bad):
                variants = [
                    {**var("control", 5000, 200, True), "expected_share": 0.5},
                    {**var("v1", 5000, 210), "expected_share": bad},
                ]
                with self.assertRaises(ValueError):
                    run(variants)

    def test_rejects_invalid_expected_split_list_values_and_lengths(self):
        for bad in (
            [],
            [0.5],
            [0.5, 0.25, 0.25],
            [0.5, 0],
            [0.5, -0.5],
            [0.5, float("nan")],
            [0.5, float("inf")],
            [0.5, float("-inf")],
            [0.5, "0.5"],
            [0.5, None],
            [True, False],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run(two_arm(40, 45, 1000), expected_split=bad)

    def test_rejects_invalid_expected_split_dict(self):
        for bad, pattern in (
            ({}, "missing variant"),
            ({"control": 0.5}, "missing variant"),
            ({"control": 0.5, "v1": 0.3, "extra": 0.2}, "unknown variant"),
            ({"control": 0.5, "typo": 0.5}, "unknown variant"),
            ({"control": 0.5, "v1": 0}, "finite positive"),
            ({"control": 0.5, "v1": -1}, "finite positive"),
            ({"control": 0.5, "v1": float("nan")}, "finite positive"),
            ({"control": 0.5, "v1": float("inf")}, "finite positive"),
            ({"control": 0.5, "v1": "0.5"}, "positive number"),
            ({"control": 0.5, "v1": True}, "positive number"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, pattern):
                run(two_arm(40, 45, 1000), expected_split=bad)

    def test_rejects_non_list_non_dict_expected_split(self):
        for bad in ("0.5,0.5", 0.5, True):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "list of positive weights or a mapping"),
            ):
                run(two_arm(40, 45, 1000), expected_split=bad)

    def test_rejects_overflowing_or_underflowing_weight_ratios(self):
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            run(two_arm(40, 45, 1000), expected_split=[1e308, 1e308])
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            run(two_arm(40, 45, 1000), expected_split=[1e300, 1e-300])

    def test_default_equal_split_sets_expected_proportions_in_output_dict(self):
        res = run([var("control", 1000, 40, True), var("v1", 1000, 45), var("v2", 1000, 50)])
        srm_dict = res.to_dict()["srm"]
        self.assertIn("expected_proportions", srm_dict)
        self.assertEqual(len(srm_dict["expected_proportions"]), 3)
        for p in srm_dict["expected_proportions"]:
            self.assertAlmostEqual(p, 1.0 / 3.0, places=12)


class SequentialRecommendations(unittest.TestCase):
    def arms(self, *convs, n=100_000):
        names = ["control"] + [f"v{i}" for i in range(1, len(convs))]
        return [var(nm, n, c, i == 0) for i, (nm, c) in enumerate(zip(names, convs, strict=True))]

    def test_ships_winner_when_other_arm_not_significant(self):
        res = run(self.arms(4000, 4500, 4010), method="sequential")
        sig = {c.treatment: c.significant for c in res.comparisons}
        self.assertEqual(sig, {"v1": True, "v2": False})
        self.assertEqual(res.recommendation.action, "ship_v1")
        self.assertEqual(res.recommendation.risk_flags, [])

    def test_ships_best_of_two_winners(self):
        res = run(self.arms(4000, 4400, 4600), method="sequential")
        self.assertEqual(res.recommendation.action, "ship_v2")

    def test_winner_with_loser_flags_other_variant_worse(self):
        res = run(self.arms(4000, 4500, 3500), method="sequential")
        self.assertEqual(res.recommendation.action, "ship_v1")
        self.assertIn("other_variant_significantly_worse", res.recommendation.risk_flags)

    def test_stop_and_rollback_when_all_arms_worse(self):
        res = run(self.arms(4000, 3500, 3400), method="sequential")
        self.assertTrue(all(c.significant for c in res.comparisons))
        self.assertEqual(res.recommendation.action, "stop_and_rollback")
        self.assertEqual(res.recommendation.evidence.kind, "always_valid_p_value")
        self.assertLess(res.recommendation.evidence.value, 0.01)

    def test_single_significant_loser_in_two_arm_test_rolls_back(self):
        res = run(self.arms(4000, 3500), method="sequential")
        self.assertEqual(res.recommendation.action, "stop_and_rollback")

    def test_some_worse_but_not_all_continues_with_flag(self):
        res = run(self.arms(4000, 3500, 4005), method="sequential")
        self.assertEqual(res.recommendation.action, "continue_collecting_data")
        self.assertIn("some_variants_significantly_worse", res.recommendation.risk_flags)

    def test_nothing_significant_continues(self):
        res = run(self.arms(4000, 4020, 3990), method="sequential")
        self.assertEqual(res.recommendation.action, "continue_collecting_data")
        self.assertEqual(res.recommendation.risk_flags, [])
        self.assertTrue(all(not c.significant for c in res.comparisons))

    def test_sequential_arpu_clear_winner(self):
        rng = np.random.default_rng(3)
        n = 5000
        ctrl = rng.gamma(2.0, 5.0, n)
        trt = rng.gamma(2.0, 6.0, n)
        res = run(
            [
                var(
                    "control",
                    n,
                    int((ctrl > 0).sum()),
                    True,
                    float(ctrl.sum()),
                    float((ctrl**2).sum()),
                ),
                var("v1", n, int((trt > 0).sum()), False, float(trt.sum()), float((trt**2).sum())),
            ],
            primary_metric="arpu",
            method="sequential",
        )
        self.assertTrue(res.comparisons[0].significant)
        self.assertGreater(res.comparisons[0].absolute_lift, 0)
        self.assertEqual(res.recommendation.action, "ship_v1")

    def test_sequential_arpu_identical_not_significant(self):
        res = run(
            [
                var("control", 1000, 1000, True, rev=10_000.0, sq=120_000.0),
                var("v1", 1000, 1000, rev=10_000.0, sq=120_000.0),
            ],
            primary_metric="arpu",
            method="sequential",
        )
        self.assertFalse(res.comparisons[0].significant)
        self.assertAlmostEqual(res.comparisons[0].p_value, 1.0, delta=0.2)

    def test_custom_tau_changes_evalue(self):
        small = run(self.arms(4000, 4100), method="sequential", sequential_tau=0.0001)
        big = run(self.arms(4000, 4100), method="sequential", sequential_tau=0.05)
        self.assertNotEqual(small.comparisons[0].e_value, big.comparisons[0].e_value)


class BayesianBehaviour(unittest.TestCase):
    policy = {"decision_policy": {"bayes_prob_beats_control": 0.95, "max_expected_loss": 0.001}}

    def test_do_not_ship_for_clear_loser(self):
        res = run(two_arm(4000, 3500), **self.policy)
        self.assertEqual(res.recommendation.action, "do_not_ship")
        self.assertLess(res.comparisons[0].probability_beats_control, 0.01)
        self.assertEqual(res.recommendation.evidence.kind, "probability_beats_control")
        self.assertEqual(
            res.recommendation.evidence.value, res.comparisons[0].probability_beats_control
        )

    def test_continue_for_inconclusive(self):
        res = run(two_arm(400, 410, 10_000), **self.policy)
        self.assertEqual(res.recommendation.action, "continue_collecting_data")
        # "continue" reports the leading arm's P(win) as its evidence.
        self.assertEqual(res.recommendation.evidence.kind, "probability_beats_control")
        self.assertEqual(
            res.recommendation.evidence.value, res.comparisons[0].probability_beats_control
        )
        self.assertTrue(0.3 < res.recommendation.evidence.value < 0.9)

    def test_ship_requires_low_expected_loss(self):
        # High P(win) but a loose-enough loss cap is required: tighten it to zero.
        res = run(
            two_arm(4000, 4300),
            decision_policy={"bayes_prob_beats_control": 0.95, "max_expected_loss": 0.0},
        )
        self.assertEqual(res.recommendation.action, "continue_collecting_data")

    def test_same_seed_deterministic_different_seed_differs(self):
        a = run(two_arm(400, 430, 10_000), random_seed=11).comparisons[0]
        b = run(two_arm(400, 430, 10_000), random_seed=11).comparisons[0]
        c = run(two_arm(400, 430, 10_000), random_seed=12).comparisons[0]
        self.assertEqual(a, b)
        self.assertNotEqual(a.probability_beats_control, c.probability_beats_control)
        self.assertAlmostEqual(a.probability_beats_control, c.probability_beats_control, delta=0.05)

    def test_identical_arms_p_win_near_half(self):
        res = run(two_arm(2000, 2000), samples=5000)
        self.assertAlmostEqual(res.comparisons[0].probability_beats_control, 0.5, delta=0.05)
        self.assertGreater(res.comparisons[0].expected_loss, 0.0)

    def test_expected_loss_non_negative_and_complementary(self):
        res = run(
            [var("control", 5000, 250, True), var("v1", 5000, 300), var("v2", 5000, 200)],
            samples=5000,
        )
        by = {c.treatment: c for c in res.comparisons}
        for c in by.values():
            self.assertGreaterEqual(c.expected_loss, 0.0)
        self.assertLess(by["v1"].expected_loss, by["v2"].expected_loss)
        self.assertGreater(by["v1"].probability_beats_control, by["v2"].probability_beats_control)

    def test_credible_interval_contains_observed_lift(self):
        c = run(two_arm(400, 460, 10_000), samples=5000).comparisons[0]
        self.assertLess(c.ci_low, c.absolute_lift)
        self.assertGreater(c.ci_high, c.absolute_lift)
        self.assertLess(c.relative_ci_low, c.relative_ci_high)

    def test_arpu_posterior_mean_close_to_sample_mean(self):
        rng = np.random.default_rng(5)
        n = 4000
        x = rng.gamma(2.0, 4.0, n)
        y = x.copy()
        res = run(
            [
                var("control", n, n, True, float(x.sum()), float((x**2).sum())),
                var("v1", n, n, False, float(y.sum()) * 1.1, float((y**2).sum()) * 1.21),
            ],
            primary_metric="arpu",
            samples=5000,
        )
        c = res.comparisons[0]
        self.assertAlmostEqual(c.control_rate, x.mean())
        self.assertAlmostEqual(c.treatment_rate, 1.1 * x.mean())
        # Posterior mean of the difference ~ observed difference; CI must bracket it.
        self.assertLess(c.ci_low, c.absolute_lift)
        self.assertGreater(c.ci_high, c.absolute_lift)
        self.assertGreater(c.probability_beats_control, 0.95)

    def test_arpu_identical_arms_p_win_near_half(self):
        res = run(
            [
                var("control", 2000, 100, True, rev=10_000.0, sq=90_000.0),
                var("v1", 2000, 100, rev=10_000.0, sq=90_000.0),
            ],
            primary_metric="arpu",
            samples=5000,
        )
        self.assertAlmostEqual(res.comparisons[0].probability_beats_control, 0.5, delta=0.06)


class GuardrailTests(unittest.TestCase):
    def eval(self, **kw):
        inp = build(two_arm(5, 6, 100), guardrails=[dict(name="g", **kw)])
        return evaluate_guardrails(inp)[0]

    def test_decrease_direction_pass_and_fail(self):
        ok = self.eval(control=100, treatment=104, direction="decrease", max_relative_change=0.05)
        bad = self.eval(control=100, treatment=106, direction="decrease", max_relative_change=0.05)
        self.assertTrue(ok.passed)
        self.assertFalse(bad.passed)
        self.assertAlmostEqual(bad.relative_change, 0.06)
        self.assertIn("allowed increase", bad.reason)

    def test_increase_direction_pass_and_fail(self):
        ok = self.eval(control=100, treatment=96, direction="increase", max_relative_change=0.05)
        bad = self.eval(control=100, treatment=90, direction="increase", max_relative_change=0.05)
        self.assertTrue(ok.passed)
        self.assertFalse(bad.passed)
        self.assertIn("allowed decrease", bad.reason)

    def test_direction_is_normalised(self):
        g = self.eval(control=100, treatment=100, direction="  INCREASE ")
        self.assertEqual(g.direction, "increase")

    def test_invalid_direction(self):
        with self.assertRaisesRegex(ValueError, "direction must be 'increase' or 'decrease' for g"):
            self.eval(control=1, treatment=1, direction="sideways")

    def test_control_zero_allows_no_change_in_the_bad_direction(self):
        # A relative change from 0 is undefined (null), and any rise from 0 is unbounded in
        # relative terms, so it fails however large the relative tolerance (issue #96).
        worse = self.eval(control=0, treatment=0.005, direction="decrease", max_relative_change=0.5)
        self.assertFalse(worse.passed)
        self.assertIsNone(worse.relative_change)
        self.assertIn("control is 0", worse.reason)
        fine = self.eval(control=0, treatment=0, direction="decrease")
        self.assertTrue(fine.passed)
        self.assertIsNone(fine.relative_change)
        better = self.eval(control=0, treatment=-0.005, direction="decrease")
        self.assertTrue(better.passed)

    def test_negative_control_uses_abs(self):
        g = self.eval(control=-100, treatment=-90, direction="increase", max_relative_change=0.0)
        self.assertAlmostEqual(g.relative_change, 0.1)
        self.assertTrue(g.passed)

    def test_zero_tolerance_default(self):
        g = self.eval(control=100, treatment=100.01)
        self.assertFalse(g.passed)

    def test_guardrail_failure_overrides_winner(self):
        res = run(
            two_arm(4000, 4500),
            method="sequential",
            guardrails=[
                {"name": "latency", "control": 200, "treatment": 300, "max_relative_change": 0.1}
            ],
        )
        self.assertTrue(res.comparisons[0].significant)
        self.assertFalse(res.guardrails_passed)
        self.assertEqual(res.recommendation.action, "do_not_ship")
        self.assertIn("guardrail_failure", res.recommendation.risk_flags)
        self.assertEqual(res.recommendation.evidence.kind, "rule")
        self.assertIsNone(res.recommendation.evidence.value)

    def test_guardrail_failure_without_policy_is_a_risk_flag_not_a_recommendation(self):
        for method in ("bayesian", "sequential", "fixed"):
            with self.subTest(method=method):
                res = run(
                    two_arm(4000, 4500),
                    method=method,
                    decision_policy={"enabled": False},
                    guardrails=[{"name": "g", "control": 1, "treatment": 2}],
                )
                self.assertIsNone(res.recommendation)
                self.assertFalse(res.guardrails_passed)
                self.assertEqual(res.risk_flags, ["guardrail_failure"])

    def test_guardrail_failure_applies_to_bayesian_with_policy(self):
        res = run(
            two_arm(4000, 4500),
            decision_policy={"enabled": True},
            guardrails=[{"name": "g", "control": 1, "treatment": 2}],
        )
        self.assertEqual(res.recommendation.action, "do_not_ship")

    def test_srm_overrides_guardrail(self):
        res = run(
            [var("control", 70_000, 2800, True), var("v1", 30_000, 1500)],
            decision_policy={"enabled": True},
            guardrails=[{"name": "g", "control": 1, "treatment": 5}],
        )
        self.assertEqual(res.recommendation.action, "investigate_data_quality")
        self.assertEqual(res.recommendation.risk_flags, ["srm_detected", "guardrail_failure"])

    def test_invalid_direction_surfaces_through_analyze(self):
        with self.assertRaises(ValueError):
            run(
                two_arm(5, 6, 100),
                guardrails=[{"name": "g", "control": 1, "treatment": 1, "direction": "up"}],
            )

    def test_guardrail_dataclass_defaults(self):
        g = GuardrailInput("x", 1.0, 1.0)
        self.assertEqual((g.direction, g.max_relative_change), ("decrease", 0.0))


class MsprtMath(unittest.TestCase):
    def test_non_positive_se_or_tau_returns_neutral(self):
        self.assertEqual(msprt_statistic(0.5, 0.0, 0.1), 1.0)
        self.assertEqual(msprt_statistic(0.5, -1.0, 0.1), 1.0)
        self.assertEqual(msprt_statistic(0.5, 0.1, 0.0), 1.0)
        self.assertEqual(msprt_statistic(0.5, 0.1, -0.1), 1.0)

    def test_margin_infinite_for_invalid_inputs(self):
        self.assertEqual(always_valid_ci_margin(0.0, 0.1, 0.05), float("inf"))
        self.assertEqual(always_valid_ci_margin(0.1, 0.0, 0.05), float("inf"))

    def test_zero_effect_evalue_below_one(self):
        e = msprt_statistic(0.0, 0.01, 0.01)
        self.assertLess(e, 1.0)
        self.assertGreater(e, 0.0)
        self.assertAlmostEqual(e, math.sqrt(0.5))  # sqrt(v/(v+t2)) with v == t2

    def test_symmetric_in_sign(self):
        self.assertAlmostEqual(
            msprt_statistic(0.02, 0.01, 0.02), msprt_statistic(-0.02, 0.01, 0.02)
        )

    def test_overflow_safe_for_huge_effects(self):
        e = msprt_statistic(1e6, 1e-3, 0.1)
        self.assertTrue(math.isfinite(e))
        self.assertGreater(e, 1e100)
        e2 = msprt_statistic(1e300, 1e-6, 1e-3)
        self.assertTrue(math.isfinite(e2))

    def test_huge_effect_end_to_end_is_finite(self):
        res = run(
            [var("control", 10**9, 1, True), var("v1", 10**9, 5 * 10**8)], method="sequential"
        )
        c = res.comparisons[0]
        all_finite(self, c)
        self.assertTrue(c.significant)
        self.assertEqual(c.p_value, 1.0 / c.e_value)

    def test_margin_shrinks_with_smaller_se(self):
        self.assertLess(
            always_valid_ci_margin(0.001, 0.01, 0.05), always_valid_ci_margin(0.01, 0.01, 0.05)
        )

    def test_margin_wider_for_smaller_alpha(self):
        self.assertGreater(
            always_valid_ci_margin(0.01, 0.01, 0.001), always_valid_ci_margin(0.01, 0.01, 0.05)
        )


class RealisticScenarios(unittest.TestCase):
    def test_three_arm_checkout_test_one_winner(self):
        n = 200_000
        # 4.0% baseline; variant A +5% relative (not clearly), variant B +10% relative.
        variants = [
            var("control", n, 8000, True),
            var("one_page", n, 8100),
            var("express_pay", n, 8800),
        ]
        bayes = run(
            variants,
            samples=4000,
            decision_policy={"bayes_prob_beats_control": 0.95, "max_expected_loss": 0.0005},
        )
        by = {c.treatment: c for c in bayes.comparisons}
        self.assertTrue(bayes.srm.passed)
        self.assertGreater(by["express_pay"].probability_beats_control, 0.999)
        self.assertLess(by["one_page"].probability_beats_control, 0.8)
        self.assertAlmostEqual(by["express_pay"].relative_lift, 0.10)
        self.assertEqual(bayes.recommendation.action, "ship_express_pay")

        seq = run(variants, method="sequential")
        sig = {c.treatment: c.significant for c in seq.comparisons}
        self.assertEqual(sig, {"one_page": False, "express_pay": True})
        self.assertEqual(seq.recommendation.action, "ship_express_pay")
        # Bonferroni with two treatments.
        self.assertAlmostEqual(seq.comparisons[0].e_threshold, 40.0)
        self.assertAlmostEqual(
            seq.analysis_settings.multiple_comparisons["alpha_per_comparison"], 0.025
        )

    def test_revenue_test_zero_inflated_lognormal(self):
        rng = np.random.default_rng(2024)
        n = 20_000

        def arm(rate, mu):
            buys = rng.random(n) < rate
            return np.where(buys, rng.lognormal(mu, 1.0, n), 0.0)

        ctrl = arm(0.05, 3.0)
        trt = arm(0.05, 3.15)  # about +16% order value
        tie = arm(0.05, 3.0)

        def v(name, x, is_ctrl=False):
            return var(name, n, int((x > 0).sum()), is_ctrl, float(x.sum()), float((x**2).sum()))

        variants = [v("control", ctrl, True), v("bigger_basket", trt), v("same", tie)]
        res = run(variants, primary_metric="arpu", samples=4000)
        by = {c.treatment: c for c in res.comparisons}
        all_finite(self, by["bigger_basket"])
        self.assertAlmostEqual(by["bigger_basket"].control_rate, ctrl.mean())
        self.assertGreater(by["bigger_basket"].absolute_lift, 0)
        self.assertGreater(
            by["bigger_basket"].probability_beats_control, by["same"].probability_beats_control
        )
        self.assertGreater(by["bigger_basket"].ci_high, by["bigger_basket"].ci_low)

        seq = run(variants, primary_metric="arpu", method="sequential")
        for c in seq.comparisons:
            all_finite(self, c)
        # Heavy-tailed revenue: the lift is real but noisy, so the test must not be
        # more confident about the null arm than the improved arm.
        sby = {c.treatment: c for c in seq.comparisons}
        self.assertGreaterEqual(sby["same"].p_value, sby["bigger_basket"].p_value)

    def test_dominated_variant_in_realistic_test(self):
        res = run(
            [var("control", 200_000, 8000, True), var("bad_ui", 200_000, 7200)],
            samples=3000,
            decision_policy={"enabled": True},
        )
        self.assertEqual(res.recommendation.action, "do_not_ship")
        self.assertAlmostEqual(res.comparisons[0].relative_lift, -0.10)

    def test_to_dict_is_json_safe(self):
        import json

        res = run(two_arm(4000, 4500), method="sequential")
        json.dumps(res.to_dict(), allow_nan=False)


class PlanningEdgeCases(unittest.TestCase):
    def test_tiny_mde_gives_huge_n(self):
        plan = fixed_horizon_duration_conversion(0.04, 0.001, 100_000)
        assert plan.n_per_variant is not None and plan.estimated_days is not None
        self.assertGreater(plan.n_per_variant, 10_000_000)
        self.assertGreater(plan.estimated_days, 100)

    def test_sequential_tiny_mde_either_huge_or_clean_error(self):
        try:
            plan = sequential_duration_conversion(0.04, 1e-7, 100_000)
        except ValueError as exc:
            self.assertIn("too small", str(exc))
        else:
            assert plan.n_per_variant is not None
            self.assertGreater(plan.n_per_variant, 10**9)

    def test_negative_relative_mde_is_symmetric_ish(self):
        up = fixed_horizon_duration_conversion(0.05, 0.10, 10_000)
        down = fixed_horizon_duration_conversion(0.05, -0.10, 10_000)
        assert up.n_per_variant is not None and down.n_per_variant is not None
        self.assertEqual(down.diagnostics["p_treatment"], 0.05 * 0.9)
        self.assertGreater(down.diagnostics["absolute_delta"], 0)
        self.assertAlmostEqual(up.n_per_variant, down.n_per_variant, delta=0.2 * up.n_per_variant)
        seq = sequential_duration_conversion(0.05, -0.10, 10_000)
        assert seq.n_per_variant is not None
        self.assertGreater(seq.n_per_variant, 0)

    def test_mde_outside_rate_range_is_rejected_not_clamped(self):
        # -200% would be a negative rate; clamping it planned for a different lift than asked.
        for mde in (-2.0, -1.0, 19.0):
            with self.subTest(mde=mde), self.assertRaisesRegex(ValueError, "treatment rate"):
                fixed_horizon_duration_conversion(0.05, mde, 10_000)

    def test_n_variants_one_errors_everywhere(self):
        for fn in (fixed_horizon_duration_conversion, sequential_duration_conversion):
            with (
                self.subTest(fn=fn.__name__),
                self.assertRaisesRegex(ValueError, "n_variants must be at least 2"),
            ):
                fn(0.04, 0.1, 1000, n_variants=1)
        with self.assertRaisesRegex(ValueError, "n_variants must be at least 2"):
            bayesian_duration_conversion(0.04, 0.1, 1000, n_variants=1)

    def test_alpha_and_power_validation(self):
        cases: tuple[tuple[dict[str, Any], str], ...] = (
            ({"alpha": 0.0}, "alpha"),
            ({"alpha": 1.0}, "alpha"),
            ({"power": 0.0}, "power"),
            ({"power": 1.0}, "power"),
        )
        for fn in (fixed_horizon_duration_conversion, sequential_duration_conversion):
            for kw, msg in cases:
                with (
                    self.subTest(fn=fn.__name__, kw=kw),
                    self.assertRaisesRegex(ValueError, msg),
                ):
                    fn(0.04, 0.1, 1000, **kw)

    def test_traffic_and_baseline_validation(self):
        with self.assertRaisesRegex(ValueError, "daily_total_traffic"):
            fixed_horizon_duration_conversion(0.04, 0.1, 0)
        with self.assertRaisesRegex(ValueError, "daily_total_traffic"):
            bayesian_duration_conversion(0.04, 0.1, -5)
        for b in (0.0, 1.0, -0.1):
            with (
                self.subTest(baseline=b),
                self.assertRaisesRegex(ValueError, "baseline_rate"),
            ):
                fixed_horizon_duration_conversion(b, 0.1, 1000)

    def test_sequential_tau_override_changes_n(self):
        default = sequential_duration_conversion(0.04, 0.10, 20_000)
        # The default is 10% of the average planned rate: 0.05 * (0.04 + 0.044).
        tight = sequential_duration_conversion(0.04, 0.10, 20_000, sequential_tau=0.0042)
        wide = sequential_duration_conversion(0.04, 0.10, 20_000, sequential_tau=0.5)
        self.assertAlmostEqual(default.assumptions["sequential_tau"], 0.0042, places=15)
        self.assertEqual(tight.assumptions["sequential_tau"], 0.0042)
        self.assertEqual(tight.n_per_variant, default.n_per_variant)
        self.assertNotEqual(wide.n_per_variant, default.n_per_variant)
        assert wide.n_per_variant is not None and default.n_per_variant is not None
        self.assertGreater(wide.n_per_variant, default.n_per_variant)

    def test_sequential_negative_tau_rejected(self):
        with self.assertRaisesRegex(ValueError, "sequential_tau must be positive"):
            sequential_duration_conversion(0.04, 0.1, 1000, sequential_tau=-1)

    def test_sequential_needs_more_than_fixed(self):
        plan = sequential_duration_conversion(0.04, 0.10, 20_000)
        self.assertGreater(plan.diagnostics["sequential_inflation"], 1.0)
        self.assertEqual(plan.method, "sequential")

    def test_estimated_days_scale_with_traffic(self):
        a = fixed_horizon_duration_conversion(0.04, 0.1, 10_000)
        b = fixed_horizon_duration_conversion(0.04, 0.1, 20_000)
        self.assertEqual(a.n_per_variant, b.n_per_variant)
        assert a.estimated_days is not None and b.estimated_days is not None
        self.assertAlmostEqual(a.estimated_days, 2 * b.estimated_days)

    def test_bayesian_max_days_too_small_returns_none(self):
        plan = bayesian_duration_conversion(
            0.04, 0.02, 2000, max_days=2, sims=40, posterior_draws=300
        )
        self.assertIsNone(plan.estimated_days)
        self.assertIsNone(plan.n_per_variant)
        self.assertIsNone(plan.diagnostics["assurance_at_selected_day"])

    def test_bayesian_easy_effect_found_early(self):
        plan = bayesian_duration_conversion(
            0.10, 0.5, 20_000, max_days=10, sims=40, posterior_draws=500, seed=1
        )
        assert plan.estimated_days is not None
        self.assertLessEqual(plan.estimated_days, 10)
        self.assertGreaterEqual(plan.diagnostics["assurance_at_selected_day"], 0.8)

    def test_bayesian_zero_max_days(self):
        with self.assertRaisesRegex(ValueError, "max_days must be at least 1"):
            bayesian_duration_conversion(0.04, 0.1, 1000, max_days=0, sims=5)

    def test_zero_mde_rejected(self):
        for fn in (fixed_horizon_duration_conversion, sequential_duration_conversion):
            with self.assertRaisesRegex(ValueError, "relative_mde must be non-zero"):
                fn(0.04, 0.0, 1000)


def _payload(**extra: Any) -> dict[str, Any]:
    return {
        "method": "fixed",
        "variants": [
            {"name": "c", "visitors": 1000, "conversions": 40, "is_control": True},
            {"name": "v", "visitors": 1000, "conversions": 50},
        ],
        **extra,
    }


def _guardrail(**fields: Any) -> dict[str, Any]:
    return _payload(guardrails=[{"name": "latency", **fields}])


def _secondary(**fields: Any) -> dict[str, Any]:
    return _payload(secondary_metrics=[{"name": "atc", "metric": "conversion_rate", **fields}])


SUB_C = {"name": "c", "conversions": 10}
SUB_V = {"name": "v", "conversions": 12}


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (_payload(guardrails={"name": "x"}), "'guardrails' must be a list"),
        (_payload(guardrails=["latency"]), "Each guardrail entry must be a JSON object"),
        (_payload(secondary_metrics={"name": "x"}), "'secondary_metrics' must be a list"),
        (_payload(secondary_metrics=[1]), "Each secondary_metrics entry must be a JSON object"),
        (_secondary(variants=[SUB_C, SUB_V], extra=1), "unknown field"),
        (_payload(decision_policy=True), "'decision_policy' must be a JSON object"),
        (_secondary(variants=[]), "non-empty 'variants' list"),
        (_secondary(variants=["c", "v"]), "entries must be JSON objects"),
        (_secondary(variants=[{"conversions": 1}, SUB_V]), "non-empty string 'name'"),
        (_secondary(variants=[SUB_C, {"name": "zz", "conversions": 1}]), "unknown variant"),
        (_secondary(variants=[{**SUB_C, "is_control": False}, SUB_V]), "contradicts primary"),
        (_secondary(variants=[{"name": "c"}, SUB_V]), "requires 'conversions'"),
        (_secondary(variants=[SUB_C]), "missing variant"),
        (_secondary(variants=[SUB_C, SUB_V, SUB_V]), "duplicate variant names"),
        (_secondary(variants=[SUB_C, {**SUB_V, "visitors": 0}]), "visitors must be positive"),
        (_secondary(variants=[SUB_C, {**SUB_V, "conversions": -1}]), "non-negative"),
        (_secondary(variants=[SUB_C, {**SUB_V, "conversions": 5000}]), "cannot exceed"),
        (
            _secondary(metric="arpu", variants=[{"name": "c"}, {"name": "v"}]),
            "ARPU requires revenue_sum",
        ),
        (
            _secondary(
                metric="arpu",
                variants=[
                    {"name": "c", "revenue_sum": 1.0, "revenue_sum_squares": float("nan")},
                    {"name": "v", "revenue_sum": 1.0, "revenue_sum_squares": 1.0},
                ],
            ),
            "revenue_sum_squares must be a finite number",
        ),
        (_secondary(metric="clicks", variants=[SUB_C, SUB_V]), "metric must be"),
        (
            _payload(
                secondary_metrics=[
                    {"name": " ", "metric": "conversion_rate", "variants": [SUB_C, SUB_V]}
                ]
            ),
            "non-empty string",
        ),
        (_guardrail(name=" ", control=1.0, treatment=1.0), "'name' must be a non-empty string"),
        (_guardrail(control=1.0, treatment=1.0, max_relative_change=-0.1), "non-negative"),
        (_guardrail(control=1.0, treatment=1.0, metric="conversion_rate"), "'metric' requires"),
        (_guardrail(control=1.0), "requires numeric 'control' and 'treatment'"),
        (_guardrail(control=1.0, treatment=float("inf")), "treatment must be a finite number"),
        (
            _guardrail(control=1.0, variants=[SUB_C, SUB_V], metric="conversion_rate"),
            "cannot specify both",
        ),
        (_guardrail(variants=[SUB_C, SUB_V]), "requires 'metric'"),
    ],
)
def test_malformed_nested_payloads_name_the_problem(payload: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        analyze(parse_payload(payload))


if __name__ == "__main__":
    unittest.main()


def test_posterior_mean_draws_broadcast_moments_wider_than_num_samples():
    # Regression: an in-place buffer rewrite once rejected moments wider than num_samples,
    # which the docstring promises.
    import numpy as np

    from ablift.engine import sample_mean_posterior_from_moments

    wide = sample_mean_posterior_from_moments(
        100, np.array([[1.0], [2.0]]), np.array([[50.0], [60.0]]), 1000, np.random.default_rng(1)
    )
    assert wide.shape == (2, 1000)


def test_bayesian_probabilities_are_plain_floats_in_the_python_api():
    # Regression: probability_beats_control leaked numpy.float64 into the public dataclasses.
    from ablift import analyze, parse_payload
    from ablift.cli import example_payload

    result = analyze(parse_payload(example_payload()))
    for comparison in result.comparisons:
        assert type(comparison.probability_beats_control) is float

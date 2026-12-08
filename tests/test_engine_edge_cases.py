"""Edge-case and realistic-usage tests for ablift.engine and ablift.planning."""

import math
import unittest
from typing import Any

import numpy as np
import pytest
from scipy.stats import fisher_exact, ttest_ind
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from ablift.connectors import build_payload_from_rows
from ablift.engine import (
    analyze,
    evaluate_guardrails,
    evaluate_srm,
    msprt_statistic,
    parse_payload,
    validate_input,
)
from ablift.models import VariantInput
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

    def test_no_control(self):
        self.check([var("a", 100, 5), var("b", 100, 6)], "Exactly one variant")

    def test_zero_visitors(self):
        self.check([var("control", 0, 0, True), var("v1", 100, 5)], "visitors must be positive")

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

    def test_arpu_missing_revenue(self):
        self.check(
            [var("control", 100, 5, True, rev=10.0, sq=20.0), var("v1", 100, 6)],
            "ARPU requires revenue_sum and revenue_sum_squares for v1",
            primary_metric="arpu",
        )

    def test_tau_non_positive(self):
        self.check(
            two_arm(5, 6, 100),
            "sequential_tau must be positive",
            method="sequential",
            sequential_tau=0,
        )

    def test_parse_payload_errors(self):
        with self.assertRaisesRegex(ValueError, "missing required field"):
            parse_payload({})
        with self.assertRaisesRegex(ValueError, "JSON object"):
            parse_payload([])  # ty: ignore[invalid-argument-type]
        with self.assertRaisesRegex(ValueError, "Invalid input structure"):
            parse_payload({"variants": [{"name": "a", "visitors": 1, "bogus": 2}]})


class DegenerateData(unittest.TestCase):
    def test_hundred_percent_conversion_in_treatment(self):
        for method in ("bayesian", "sequential"):
            with self.subTest(method=method):
                res = run([var("control", 1000, 50, True), var("v1", 1000, 1000)], method=method)
                c = res.comparisons[0]
                all_finite(self, c)
                self.assertAlmostEqual(c.treatment_rate, 1.0)
                self.assertGreater(c.absolute_lift, 0.9)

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
        # Exact sums: np.sum's rounding varies across numpy versions, enough to move p by ~2e-6.
        arms = [
            var("control", n, n, True, rev=math.fsum(control), sq=math.fsum(control**2)),
            var("v1", n, n, rev=math.fsum(treatment), sq=math.fsum(treatment**2)),
        ]
        expected = ttest_ind(treatment, control, equal_var=False).pvalue
        fixed = run(arms, primary_metric="arpu", method="fixed").comparisons[0]
        self.assertAlmostEqual(fixed.p_value, expected, delta=1e-6)
        self.assertFalse(fixed.significant)
        sequential = run(arms, primary_metric="arpu", method="sequential").comparisons[0]
        self.assertFalse(sequential.significant)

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

    def test_perfect_split_p_value_is_one(self):
        # Regression (was a bug): engine.py evaluate_srm: Wilson-Hilferty with chi2=0 is clamped to x=1e-12
        # and yields p~0.95 for a perfectly equal split (exact chi-square p-value is 1.0).
        srm = evaluate_srm([VariantInput("a", 1000), VariantInput("b", 1000)])
        self.assertTrue(srm.passed)
        self.assertEqual(srm.p_value, 1.0)


class SrmExpectedSplitTests(unittest.TestCase):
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

    def test_rejects_overflowing_or_underflowing_weight_ratios(self):
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            run(two_arm(40, 45, 1000), expected_split=[1e308, 1e308])
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            run(two_arm(40, 45, 1000), expected_split=[1e300, 1e-300])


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

    def test_some_worse_but_not_all_continues_with_flag(self):
        res = run(self.arms(4000, 3500, 4005), method="sequential")
        self.assertEqual(res.recommendation.action, "continue_collecting_data")
        self.assertIn("some_variants_significantly_worse", res.recommendation.risk_flags)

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

    def test_srm_overrides_guardrail(self):
        res = run(
            [var("control", 70_000, 2800, True), var("v1", 30_000, 1500)],
            decision_policy={"enabled": True},
            guardrails=[{"name": "g", "control": 1, "treatment": 5}],
        )
        self.assertEqual(res.recommendation.action, "investigate_data_quality")
        self.assertEqual(res.recommendation.risk_flags, ["srm_detected", "guardrail_failure"])


class MsprtMath(unittest.TestCase):
    def test_zero_effect_evalue_below_one(self):
        e = msprt_statistic(0.0, 0.01, 0.01)
        self.assertLess(e, 1.0)
        self.assertGreater(e, 0.0)
        self.assertAlmostEqual(e, math.sqrt(0.5))  # sqrt(v/(v+t2)) with v == t2

    def test_overflow_safe_for_huge_effects(self):
        e = msprt_statistic(1e6, 1e-3, 0.1)
        self.assertTrue(math.isfinite(e))
        self.assertGreater(e, 1e100)
        e2 = msprt_statistic(1e300, 1e-6, 1e-3)
        self.assertTrue(math.isfinite(e2))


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


class PlanningEdgeCases(unittest.TestCase):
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
        (_secondary(variants=[{**SUB_C, "is_control": False}, SUB_V]), "contradicts primary"),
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
        (_guardrail(control=1.0, treatment=float("inf")), "treatment must be a finite number"),
    ],
)
def test_malformed_nested_payloads_name_the_problem(payload: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        analyze(parse_payload(payload))


if __name__ == "__main__":
    unittest.main()

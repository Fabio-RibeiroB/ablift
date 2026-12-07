"""Tests for configurable Bayesian priors and ROPE (issue #54)."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast

import numpy as np
from click.testing import CliRunner
from scipy import stats

from ablift.cli import cli
from ablift.engine import (
    _parse_payload,
    analyze,
    compute_input_hash,
    sample_mean_posterior_from_moments,
    validate_input,
)
from ablift.models import (
    AnalysisInput,
    BayesianPriors,
    BetaPrior,
    DecisionPolicy,
    DecisionThresholds,
    GuardrailInput,
    NigPrior,
    SecondaryMetricInput,
    VariantInput,
)
from ablift.reporting import build_markdown_report


def _conv_variants() -> list[VariantInput]:
    return [
        VariantInput(name="control", visitors=500, conversions=25, is_control=True),
        VariantInput(name="treatment", visitors=500, conversions=35, is_control=False),
    ]


def _arpu_variants() -> list[VariantInput]:
    # control: n=200, mean=10.0, ss = 200 * 25.0 = 5000.0 -> sum_sq = 200*100 + 5000 = 25000
    # treatment: n=200, mean=11.0, ss = 200 * 25.0 = 5000.0 -> sum_sq = 200*121 + 5000 = 29200
    return [
        VariantInput(
            name="control",
            visitors=200,
            revenue_sum=2000.0,
            revenue_sum_squares=25000.0,
            is_control=True,
        ),
        VariantInput(
            name="treatment",
            visitors=200,
            revenue_sum=2200.0,
            revenue_sum_squares=29200.0,
            is_control=False,
        ),
    ]


def _cuped_conv_variants() -> list[VariantInput]:
    return [
        VariantInput(
            name="control",
            visitors=400,
            conversions=40,
            covariate_sum=40.0,
            covariate_sum_squares=40.0,
            outcome_covariate_sum=24.0,
            is_control=True,
        ),
        VariantInput(
            name="treatment",
            visitors=400,
            conversions=56,
            covariate_sum=40.0,
            covariate_sum_squares=40.0,
            outcome_covariate_sum=28.0,
            is_control=False,
        ),
    ]


def _ratio_variants() -> list[VariantInput]:
    return [
        VariantInput(
            name="control",
            visitors=500,
            numerator_sum=1000.0,
            numerator_sum_squares=3500.0,
            denominator_sum=500.0,
            denominator_sum_squares=800.0,
            numerator_denominator_sum=1300.0,
            is_control=True,
        ),
        VariantInput(
            name="treatment",
            visitors=500,
            numerator_sum=1120.0,
            numerator_sum_squares=4100.0,
            denominator_sum=500.0,
            denominator_sum_squares=800.0,
            numerator_denominator_sum=1420.0,
            is_control=False,
        ),
    ]


class DefaultEquivalenceAndMathTests(unittest.TestCase):
    def test_explicit_default_beta_matches_omitted_bit_for_bit(self):
        base = AnalysisInput(
            experiment_name="beta_default",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            samples=10000,
            random_seed=42,
        )
        explicit = AnalysisInput(
            experiment_name="beta_default",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            priors=BayesianPriors(beta=BetaPrior(alpha_prior=1.0, beta_prior=1.0)),
            samples=10000,
            random_seed=42,
        )
        r_base = analyze(base)
        r_exp = analyze(explicit)

        c_base = r_base.comparisons[0]
        c_exp = r_exp.comparisons[0]
        self.assertEqual(c_base.probability_beats_control, c_exp.probability_beats_control)
        self.assertEqual(c_base.expected_loss, c_exp.expected_loss)
        self.assertEqual(c_base.ci_low, c_exp.ci_low)
        self.assertEqual(c_base.ci_high, c_exp.ci_high)
        self.assertIsNone(r_base.analysis_settings.rope)
        self.assertIsNone(c_base.probability_in_rope)
        self.assertIsNone(c_base.probability_above_rope)
        self.assertIsNone(c_base.probability_below_rope)
        self.assertEqual(
            r_exp.analysis_settings.priors,
            {"family": "beta_binomial", "alpha_prior": 1.0, "beta_prior": 1.0},
        )

    def test_nig_default_kappa0_is_bit_for_bit_identical(self):
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        d1 = sample_mean_posterior_from_moments(
            n=100,
            mean=12.5,
            ss=400.0,
            num_samples=5000,
            rng=rng1,
            alpha0=1e-6,
            beta0=4e-6,
            mu0=0.0,
        )
        d2 = sample_mean_posterior_from_moments(
            n=100,
            mean=12.5,
            ss=400.0,
            num_samples=5000,
            rng=rng2,
            alpha0=1e-6,
            beta0=4e-6,
            mu0=0.0,
            kappa0=None,
        )
        np.testing.assert_array_equal(d1, d2)

    def test_beta_custom_prior_matches_analytical_posterior_and_shrinks_small_n(self):
        # Strong prior Beta(50, 950) (mean 0.05) on small sample: control 1/10, treatment 3/10
        alpha_p, beta_p = 50.0, 950.0
        n_c, k_c = 10, 1
        n_t, k_t = 10, 3
        variants = [
            VariantInput(name="control", visitors=n_c, conversions=k_c, is_control=True),
            VariantInput(name="treatment", visitors=n_t, conversions=k_t, is_control=False),
        ]
        res_uninf = analyze(
            AnalysisInput(
                experiment_name="beta_shrink",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=variants,
                samples=30000,
                random_seed=7,
            )
        )
        res_inf = analyze(
            AnalysisInput(
                experiment_name="beta_shrink",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=variants,
                priors=BayesianPriors(beta=BetaPrior(alpha_prior=alpha_p, beta_prior=beta_p)),
                samples=30000,
                random_seed=7,
            )
        )

        # Observed point estimates remain unchanged
        c_uninf = res_uninf.comparisons[0]
        c_inf = res_inf.comparisons[0]
        self.assertAlmostEqual(c_inf.control_rate, 0.1, places=12)
        self.assertAlmostEqual(c_inf.treatment_rate, 0.3, places=12)
        self.assertAlmostEqual(c_inf.absolute_lift, 0.2, places=12)

        # Informative prior shrinks credible interval width dramatically
        assert c_uninf.ci_low is not None and c_uninf.ci_high is not None
        assert c_inf.ci_low is not None and c_inf.ci_high is not None
        assert c_inf.probability_beats_control is not None
        width_uninf = c_uninf.ci_high - c_uninf.ci_low
        width_inf = c_inf.ci_high - c_inf.ci_low
        self.assertLess(width_inf, width_uninf * 0.2)

        # Analytical posterior difference distribution via independent scipy draws
        rng = np.random.default_rng(999)
        ref_c = stats.beta.rvs(alpha_p + k_c, beta_p + (n_c - k_c), size=200000, random_state=rng)
        ref_t = stats.beta.rvs(alpha_p + k_t, beta_p + (n_t - k_t), size=200000, random_state=rng)
        ref_diff = ref_t - ref_c
        ref_q025, ref_q975 = np.quantile(ref_diff, [0.025, 0.975])
        ref_pbeat = float(np.mean(ref_diff > 0))
        self.assertAlmostEqual(c_inf.ci_low, float(ref_q025), delta=0.002)
        self.assertAlmostEqual(c_inf.ci_high, float(ref_q975), delta=0.002)
        self.assertAlmostEqual(c_inf.probability_beats_control, ref_pbeat, delta=0.015)

        self.assertEqual(
            res_inf.analysis_settings.priors,
            {"family": "beta_binomial", "alpha_prior": alpha_p, "beta_prior": beta_p},
        )

    def test_nig_custom_prior_matches_analytical_student_t_marginal(self):
        mu0, kappa0, alpha0, beta0 = 15.0, 20.0, 5.0, 200.0
        for n, mean, ss in ((25, 10.0, 625.0), (1, 10.0, 0.0)):
            kappa_n = kappa0 + n
            mu_n = (kappa0 * mu0 + n * mean) / kappa_n
            alpha_n = alpha0 + 0.5 * n
            beta_n = beta0 + 0.5 * ss + (kappa0 * n / (2.0 * kappa_n)) * ((mean - mu0) ** 2)
            df = 2.0 * alpha_n
            scale = math.sqrt(beta_n / (alpha_n * kappa_n))

            rng = np.random.default_rng(17)
            draws = sample_mean_posterior_from_moments(
                n=n,
                mean=mean,
                ss=ss,
                num_samples=40000,
                rng=rng,
                mu0=mu0,
                kappa0=kappa0,
                alpha0=alpha0,
                beta0=beta0,
            )
            expected_q025, expected_q50, expected_q975 = stats.t.ppf(
                [0.025, 0.5, 0.975], df=df, loc=mu_n, scale=scale
            )
            q025, q50, q975 = np.quantile(draws, [0.025, 0.5, 0.975])
            self.assertAlmostEqual(float(np.mean(draws)), mu_n, delta=0.05 * scale)
            self.assertAlmostEqual(float(q50), float(expected_q50), delta=0.05 * scale)
            self.assertAlmostEqual(float(q025), float(expected_q025), delta=0.08 * scale)
            self.assertAlmostEqual(float(q975), float(expected_q975), delta=0.08 * scale)

    def test_custom_nig_on_arpu_single_visitor_and_cuped(self):
        nig = NigPrior(mu0=10.0, kappa0=5.0, alpha0=3.0, beta0=75.0)
        # Single-visitor arm with custom NIG uses the custom prior directly (while keeping data-quality flag)
        single_variants = [
            VariantInput(
                name="control",
                visitors=1,
                revenue_sum=10.0,
                revenue_sum_squares=100.0,
                is_control=True,
            ),
            VariantInput(
                name="treatment",
                visitors=1,
                revenue_sum=12.0,
                revenue_sum_squares=144.0,
                is_control=False,
            ),
        ]
        res_single = analyze(
            AnalysisInput(
                experiment_name="single_v_nig",
                method="bayesian",
                primary_metric="arpu",
                variants=single_variants,
                priors=BayesianPriors(nig=nig),
                samples=10000,
                random_seed=7,
            )
        )
        self.assertIn("insufficient_arpu_variance", res_single.risk_flags)
        self.assertEqual(
            res_single.analysis_settings.priors,
            {
                "family": "normal_inverse_gamma",
                "mu0": 10.0,
                "kappa0": 5.0,
                "alpha0": 3.0,
                "beta0": 75.0,
                "beta0_scale": "fixed",
            },
        )
        c_single = res_single.comparisons[0]
        assert c_single.ci_low is not None and c_single.ci_high is not None
        self.assertTrue(math.isfinite(c_single.ci_low))
        self.assertTrue(math.isfinite(c_single.ci_high))

        # CUPED conversion_rate with custom NIG
        cuped_nig = NigPrior(mu0=0.1, kappa0=10.0, alpha0=3.0, beta0=0.5)
        res_cuped = analyze(
            AnalysisInput(
                experiment_name="cuped_nig",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=_cuped_conv_variants(),
                priors=BayesianPriors(nig=cuped_nig),
                rope=(-0.01, 0.01),
                samples=10000,
                random_seed=7,
            )
        )
        self.assertEqual(res_cuped.analysis_settings.priors["beta0_scale"], "fixed")
        self.assertEqual(res_cuped.analysis_settings.priors["mu0"], 0.1)
        self.assertEqual(res_cuped.analysis_settings.rope, [-0.01, 0.01])
        comp = res_cuped.comparisons[0]
        assert comp.probability_below_rope is not None
        assert comp.probability_in_rope is not None
        assert comp.probability_above_rope is not None
        self.assertAlmostEqual(
            comp.probability_below_rope + comp.probability_in_rope + comp.probability_above_rope,
            1.0,
            places=12,
        )

    def test_large_n_convergence_diminishes_prior_effect(self):
        variants = [
            VariantInput(name="control", visitors=200000, conversions=10000, is_control=True),
            VariantInput(name="treatment", visitors=200000, conversions=10600, is_control=False),
        ]
        r_def = analyze(
            AnalysisInput(
                experiment_name="large_n",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=variants,
                samples=20000,
                random_seed=7,
            )
        )
        r_custom = analyze(
            AnalysisInput(
                experiment_name="large_n",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=variants,
                priors=BayesianPriors(beta=BetaPrior(alpha_prior=10.0, beta_prior=90.0)),
                samples=20000,
                random_seed=7,
            )
        )
        c_def = r_def.comparisons[0]
        c_custom = r_custom.comparisons[0]
        assert c_def.probability_beats_control is not None
        assert c_custom.probability_beats_control is not None
        assert c_def.ci_low is not None and c_custom.ci_low is not None
        self.assertAlmostEqual(
            c_def.probability_beats_control,
            c_custom.probability_beats_control,
            delta=0.005,
        )
        self.assertAlmostEqual(c_def.ci_low, c_custom.ci_low, delta=0.0005)


class RopeBehaviorTests(unittest.TestCase):
    def test_rope_partition_across_all_bayesian_metrics(self):
        cases = [
            ("conversion_rate", _conv_variants(), (-0.01, 0.01)),
            ("arpu", _arpu_variants(), (-0.5, 0.5)),
            ("conversion_rate", _cuped_conv_variants(), (-0.005, 0.02)),
            ("ratio", _ratio_variants(), (-0.1, 0.1)),
        ]
        for metric, variants, rope in cases:
            with self.subTest(metric=metric, rope=rope):
                res = analyze(
                    AnalysisInput(
                        experiment_name=f"rope_{metric}",
                        method="bayesian",
                        primary_metric=metric,
                        variants=variants,
                        rope=rope,
                        samples=10000,
                        random_seed=7,
                    )
                )
                self.assertEqual(res.analysis_settings.rope, [rope[0], rope[1]])
                comp = res.comparisons[0]
                assert comp.probability_below_rope is not None
                assert comp.probability_in_rope is not None
                assert comp.probability_above_rope is not None
                for p in (
                    comp.probability_below_rope,
                    comp.probability_in_rope,
                    comp.probability_above_rope,
                ):
                    self.assertGreaterEqual(p, 0.0)
                    self.assertLessEqual(p, 1.0)
                self.assertAlmostEqual(
                    comp.probability_below_rope
                    + comp.probability_in_rope
                    + comp.probability_above_rope,
                    1.0,
                    places=12,
                )

    def test_rope_directional_and_zero_variance_boundaries(self):
        # Strong positive lift -> above ROPE near 1.0
        pos = analyze(
            AnalysisInput(
                experiment_name="rope_pos",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=[
                    VariantInput(name="control", visitors=10000, conversions=500, is_control=True),
                    VariantInput(name="t", visitors=10000, conversions=900, is_control=False),
                ],
                rope=(-0.01, 0.01),
                samples=10000,
                random_seed=7,
            )
        ).comparisons[0]
        assert pos.probability_above_rope is not None and pos.probability_in_rope is not None
        self.assertGreater(pos.probability_above_rope, 0.99)
        self.assertLess(pos.probability_in_rope, 0.01)

        # Strong negative lift -> below ROPE near 1.0
        neg = analyze(
            AnalysisInput(
                experiment_name="rope_neg",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=[
                    VariantInput(name="control", visitors=10000, conversions=900, is_control=True),
                    VariantInput(name="t", visitors=10000, conversions=500, is_control=False),
                ],
                rope=(-0.01, 0.01),
                samples=10000,
                random_seed=7,
            )
        ).comparisons[0]
        assert neg.probability_below_rope is not None
        self.assertGreater(neg.probability_below_rope, 0.99)

        # Zero-variance zero-mean equal ARPU arms: diff == 0.0 for all draws; inclusive endpoints
        zero_var = [
            VariantInput(
                name="control",
                visitors=50,
                revenue_sum=0.0,
                revenue_sum_squares=0.0,
                is_control=True,
            ),
            VariantInput(
                name="t",
                visitors=50,
                revenue_sum=0.0,
                revenue_sum_squares=0.0,
                is_control=False,
            ),
        ]
        for rope, expected in (
            ((-0.1, 0.1), (0.0, 1.0, 0.0)),
            ((0.0, 0.1), (0.0, 1.0, 0.0)),
            ((-0.1, 0.0), (0.0, 1.0, 0.0)),
            ((0.1, 0.2), (1.0, 0.0, 0.0)),
            ((-0.2, -0.1), (0.0, 0.0, 1.0)),
        ):
            comp = analyze(
                AnalysisInput(
                    experiment_name="rope_zero",
                    method="bayesian",
                    primary_metric="arpu",
                    variants=zero_var,
                    rope=rope,
                    samples=2000,
                    random_seed=7,
                )
            ).comparisons[0]
            self.assertEqual(
                (
                    comp.probability_below_rope,
                    comp.probability_in_rope,
                    comp.probability_above_rope,
                ),
                expected,
            )

    def test_rope_is_informational_and_does_not_alter_recommendation(self):
        policy = DecisionPolicy(
            enabled=True,
            thresholds=DecisionThresholds(bayes_prob_beats_control=0.95, max_expected_loss=0.01),
        )
        variants = [
            VariantInput(name="control", visitors=10000, conversions=500, is_control=True),
            VariantInput(name="t", visitors=10000, conversions=600, is_control=False),
        ]
        r_no_rope = analyze(
            AnalysisInput(
                experiment_name="rec_check",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=variants,
                decision_policy=policy,
                samples=10000,
                random_seed=7,
            )
        )
        r_wide_rope = analyze(
            AnalysisInput(
                experiment_name="rec_check",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=variants,
                decision_policy=policy,
                rope=(-0.5, 0.5),
                samples=10000,
                random_seed=7,
            )
        )
        assert r_no_rope.recommendation is not None and r_wide_rope.recommendation is not None
        p_in = r_wide_rope.comparisons[0].probability_in_rope
        assert p_in is not None
        self.assertEqual(r_no_rope.recommendation.action, "ship_t")
        self.assertEqual(r_wide_rope.recommendation.action, r_no_rope.recommendation.action)
        self.assertGreater(p_in, 0.99)

    def test_submetric_isolation_priors_and_rope_do_not_leak(self):
        secondary = [
            SecondaryMetricInput(
                name="sec_conv",
                metric="conversion_rate",
                variants=[
                    VariantInput(name="control", visitors=500, conversions=50, is_control=True),
                    VariantInput(name="treatment", visitors=500, conversions=65, is_control=False),
                ],
            )
        ]
        guardrails = [
            GuardrailInput(
                name="err_rate",
                direction="decrease",
                max_relative_change=0.1,
                metric="conversion_rate",
                variants=[
                    VariantInput(name="control", visitors=500, conversions=10, is_control=True),
                    VariantInput(name="treatment", visitors=500, conversions=11, is_control=False),
                ],
            )
        ]
        base = analyze(
            AnalysisInput(
                experiment_name="iso",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=_conv_variants(),
                secondary_metrics=secondary,
                guardrails=guardrails,
                samples=10000,
                random_seed=7,
            )
        )
        with_pr = analyze(
            AnalysisInput(
                experiment_name="iso",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=_conv_variants(),
                secondary_metrics=secondary,
                guardrails=guardrails,
                priors=BayesianPriors(beta=BetaPrior(alpha_prior=50.0, beta_prior=950.0)),
                rope=(-0.01, 0.01),
                samples=10000,
                random_seed=7,
            )
        )

        # Primary has ROPE; secondary & guardrail do not and stay identical to baseline
        self.assertIsNotNone(with_pr.comparisons[0].probability_in_rope)

        sec_base = base.secondary_metrics[0].comparisons[0]
        sec_pr = with_pr.secondary_metrics[0].comparisons[0]
        self.assertIsNone(sec_pr.probability_in_rope)
        self.assertIsNone(sec_pr.probability_above_rope)
        self.assertIsNone(sec_pr.probability_below_rope)
        self.assertEqual(sec_base.probability_beats_control, sec_pr.probability_beats_control)
        self.assertEqual(sec_base.ci_low, sec_pr.ci_low)

        g_base = base.guardrails[0].comparison
        g_pr = with_pr.guardrails[0].comparison
        assert g_base is not None and g_pr is not None
        self.assertIsNone(g_pr.probability_in_rope)
        self.assertEqual(g_base.probability_beats_control, g_pr.probability_beats_control)
        self.assertEqual(g_base.ci_low, g_pr.ci_low)


class ValidationAndHashTests(unittest.TestCase):
    def test_validate_input_rejects_method_and_family_mismatches(self):
        # Non-Bayesian rejects priors & rope
        for method in ("fixed", "sequential"):
            with self.assertRaisesRegex(ValueError, "only apply when method is 'bayesian'"):
                validate_input(
                    AnalysisInput(
                        experiment_name="m",
                        method=method,
                        primary_metric="conversion_rate",
                        variants=_conv_variants(),
                        priors=BayesianPriors(beta=BetaPrior(2.0, 18.0)),
                    )
                )
            with self.assertRaisesRegex(ValueError, "only applies when method is 'bayesian'"):
                validate_input(
                    AnalysisInput(
                        experiment_name="m",
                        method=method,
                        primary_metric="conversion_rate",
                        variants=_conv_variants(),
                        rope=(-0.01, 0.01),
                    )
                )

        # Empty BayesianPriors
        with self.assertRaisesRegex(ValueError, "beta.*nig"):
            validate_input(
                AnalysisInput(
                    experiment_name="e",
                    method="bayesian",
                    primary_metric="conversion_rate",
                    variants=_conv_variants(),
                    priors=BayesianPriors(),
                )
            )

        # Family mismatches
        with self.assertRaisesRegex(ValueError, "Beta"):
            validate_input(
                AnalysisInput(
                    experiment_name="f1",
                    method="bayesian",
                    primary_metric="conversion_rate",
                    variants=_conv_variants(),
                    priors=BayesianPriors(nig=NigPrior(0.0, 1.0, 2.0, 1.0)),
                )
            )
        with self.assertRaisesRegex(ValueError, "Normal-Inverse-Gamma"):
            validate_input(
                AnalysisInput(
                    experiment_name="f2",
                    method="bayesian",
                    primary_metric="arpu",
                    variants=_arpu_variants(),
                    priors=BayesianPriors(beta=BetaPrior(2.0, 18.0)),
                )
            )
        with self.assertRaisesRegex(ValueError, "CUPED"):
            validate_input(
                AnalysisInput(
                    experiment_name="f3",
                    method="bayesian",
                    primary_metric="conversion_rate",
                    variants=_cuped_conv_variants(),
                    priors=BayesianPriors(beta=BetaPrior(2.0, 18.0)),
                )
            )
        with self.assertRaisesRegex(ValueError, "Delta-method"):
            validate_input(
                AnalysisInput(
                    experiment_name="f4",
                    method="bayesian",
                    primary_metric="ratio",
                    variants=_ratio_variants(),
                    priors=BayesianPriors(nig=NigPrior(0.0, 1.0, 2.0, 1.0)),
                )
            )

    def test_validate_and_parse_numeric_constraints(self):
        # Direct Python numeric checks
        for bad_prior in (
            BayesianPriors(beta=BetaPrior(0.0, 1.0)),
            BayesianPriors(beta=BetaPrior(1.0, -1.0)),
            BayesianPriors(beta=BetaPrior(float("nan"), 1.0)),
            BayesianPriors(beta=BetaPrior(True, 1.0)),  # type: ignore[arg-type]
        ):
            with self.assertRaises(ValueError):
                validate_input(
                    AnalysisInput(
                        experiment_name="b",
                        method="bayesian",
                        primary_metric="conversion_rate",
                        variants=_conv_variants(),
                        priors=bad_prior,
                    )
                )

        for bad_nig in (
            BayesianPriors(nig=NigPrior(float("inf"), 1.0, 1.0, 1.0)),
            BayesianPriors(nig=NigPrior(0.0, 0.0, 1.0, 1.0)),
            BayesianPriors(nig=NigPrior(0.0, 1.0, -1.0, 1.0)),
            BayesianPriors(nig=NigPrior(0.0, 1.0, 1.0, 0.0)),
            BayesianPriors(nig=NigPrior(False, 1.0, 1.0, 1.0)),  # type: ignore[arg-type]
        ):
            with self.assertRaises(ValueError):
                validate_input(
                    AnalysisInput(
                        experiment_name="n",
                        method="bayesian",
                        primary_metric="arpu",
                        variants=_arpu_variants(),
                        priors=bad_nig,
                    )
                )

        for bad_rope in ((0.01, 0.01), (0.02, 0.01), (float("nan"), 0.1), (0.0, True)):
            with self.assertRaises(ValueError):
                validate_input(
                    AnalysisInput(
                        experiment_name="r",
                        method="bayesian",
                        primary_metric="conversion_rate",
                        variants=_conv_variants(),
                        rope=bad_rope,  # type: ignore[arg-type]
                    )
                )

        # Payload parsing rejections
        base_payload = {
            "experiment_name": "p",
            "method": "bayesian",
            "primary_metric": "conversion_rate",
            "variants": [
                {"name": "control", "visitors": 100, "conversions": 10, "is_control": True},
                {"name": "treatment", "visitors": 100, "conversions": 12, "is_control": False},
            ],
        }
        for patch in (
            {"priors": {}},
            {"priors": {"unknown": {}}},
            {"priors": {"beta": {"alpha_prior": 1.0}}},
            {"priors": {"beta": {"alpha_prior": 1.0, "beta_prior": 1.0, "extra": 2.0}}},
            {"priors": {"nig": {"mu0": 0.0, "kappa0": 1.0, "alpha0": 1.0}}},
            {"rope": [0.01]},
            {"rope": [0.01, 0.01]},
            {"rope": "not-a-list"},
        ):
            with self.assertRaises(ValueError, msg=f"Expected rejection for {patch!r}"):
                _parse_payload({**base_payload, **patch})

    def test_input_hash_changes_with_priors_and_rope(self):
        base = AnalysisInput(
            experiment_name="hash_test",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            samples=10000,
            random_seed=7,
        )
        with_prior = AnalysisInput(
            experiment_name="hash_test",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            priors=BayesianPriors(beta=BetaPrior(2.0, 18.0)),
            samples=10000,
            random_seed=7,
        )
        with_rope = AnalysisInput(
            experiment_name="hash_test",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            rope=(-0.01, 0.01),
            samples=10000,
            random_seed=7,
        )
        hashes = {
            compute_input_hash(base),
            compute_input_hash(with_prior),
            compute_input_hash(with_rope),
        }
        self.assertEqual(len(hashes), 3)

    def test_input_hash_canonicalizes_prior_and_rope_numeric_types(self):
        beta_int = AnalysisInput(
            experiment_name="hash_canon",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            priors=BayesianPriors(beta=BetaPrior(2, 18)),
            rope=(-1, 1),
            samples=10000,
            random_seed=7,
        )
        beta_float = AnalysisInput(
            experiment_name="hash_canon",
            method="bayesian",
            primary_metric="conversion_rate",
            variants=_conv_variants(),
            priors=BayesianPriors(beta=BetaPrior(2.0, 18.0)),
            rope=cast(Any, [-1.0, 1.0]),
            samples=10000,
            random_seed=7,
        )
        self.assertEqual(compute_input_hash(beta_int), compute_input_hash(beta_float))

        nig_int = AnalysisInput(
            experiment_name="hash_canon_nig",
            method="bayesian",
            primary_metric="arpu",
            variants=_arpu_variants(),
            priors=BayesianPriors(nig=NigPrior(10, 1, 2, 50)),
            rope=(-1, 2),
            samples=10000,
            random_seed=7,
        )
        nig_float = AnalysisInput(
            experiment_name="hash_canon_nig",
            method="bayesian",
            primary_metric="arpu",
            variants=_arpu_variants(),
            priors=BayesianPriors(nig=NigPrior(10.0, 1.0, 2.0, 50.0)),
            rope=cast(Any, [-1.0, 2.0]),
            samples=10000,
            random_seed=7,
        )
        self.assertEqual(compute_input_hash(nig_int), compute_input_hash(nig_float))


class InformativePriorRecommendationTests(unittest.TestCase):
    def test_informative_prior_ship_when_posterior_wins_despite_negative_observed_lift(self):
        # Prior Beta(10, 990) (mean 0.01) shrinks small control arm (30/200 -> 0.15 observed)
        # strongly downward while large treatment arm (2800/20000 -> 0.14 observed) stays near 0.14.
        # Observed absolute_lift = -0.01 < 0, yet posterior P(win) ~ 1.0 and expected_loss ~ 0.0.
        res = analyze(
            AnalysisInput(
                experiment_name="prior_ship",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=[
                    VariantInput(name="control", visitors=200, conversions=30, is_control=True),
                    VariantInput(
                        name="treatment", visitors=20000, conversions=2800, is_control=False
                    ),
                ],
                expected_split=[200, 20000],
                priors=BayesianPriors(beta=BetaPrior(10.0, 990.0)),
                decision_policy=DecisionPolicy(
                    enabled=True,
                    thresholds=DecisionThresholds(
                        bayes_prob_beats_control=0.95, max_expected_loss=0.001
                    ),
                ),
                samples=20000,
                random_seed=7,
            )
        )
        comp = res.comparisons[0]
        assert comp.probability_beats_control is not None and comp.expected_loss is not None
        assert res.recommendation is not None
        self.assertLess(comp.absolute_lift, 0.0)
        self.assertGreater(comp.probability_beats_control, 0.999)
        self.assertLess(comp.expected_loss, 0.001)
        self.assertEqual(res.recommendation.action, "ship_treatment")

    def test_informative_prior_do_not_ship_when_posterior_loses_despite_positive_observed_lift(
        self,
    ):
        # Mirror case: large control (2800/20000 -> 0.14), small treatment (30/200 -> 0.15).
        # Observed absolute_lift = +0.01 > 0, yet posterior P(win) ~ 0.0 and expected_loss > 0.
        res = analyze(
            AnalysisInput(
                experiment_name="prior_reject",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=[
                    VariantInput(name="control", visitors=20000, conversions=2800, is_control=True),
                    VariantInput(name="treatment", visitors=200, conversions=30, is_control=False),
                ],
                expected_split=[20000, 200],
                priors=BayesianPriors(beta=BetaPrior(10.0, 990.0)),
                decision_policy=DecisionPolicy(
                    enabled=True,
                    thresholds=DecisionThresholds(
                        bayes_prob_beats_control=0.95, max_expected_loss=0.001
                    ),
                ),
                samples=20000,
                random_seed=7,
            )
        )
        comp = res.comparisons[0]
        assert comp.probability_beats_control is not None and comp.expected_loss is not None
        assert res.recommendation is not None
        self.assertGreater(comp.absolute_lift, 0.0)
        self.assertLess(comp.probability_beats_control, 0.001)
        self.assertGreater(comp.expected_loss, 0.0)
        self.assertEqual(res.recommendation.action, "do_not_ship")

    def test_identical_zero_variance_arpu_arms_continue_not_do_not_ship(self):
        for mean_val in (7.0, 0.0):
            with self.subTest(mean_val=mean_val):
                n = 50
                rev_sum = n * mean_val
                rev_sq = n * (mean_val**2)
                # Row-level input centres the values exactly (revenue_centred_ss); sums alone
                # at 7.0 are rejected because rounding could hide a spread (#240).
                res = analyze(
                    AnalysisInput(
                        experiment_name="zero_var_equal",
                        method="bayesian",
                        primary_metric="arpu",
                        variants=[
                            VariantInput(
                                name="control",
                                visitors=n,
                                revenue_sum=rev_sum,
                                revenue_sum_squares=rev_sq,
                                revenue_centred_ss=0.0,
                                is_control=True,
                            ),
                            VariantInput(
                                name="treatment",
                                visitors=n,
                                revenue_sum=rev_sum,
                                revenue_sum_squares=rev_sq,
                                revenue_centred_ss=0.0,
                                is_control=False,
                            ),
                        ],
                        decision_policy=DecisionPolicy(
                            enabled=True,
                            thresholds=DecisionThresholds(
                                bayes_prob_beats_control=0.95, max_expected_loss=0.01
                            ),
                        ),
                        samples=5000,
                        random_seed=7,
                    )
                )
                assert res.recommendation is not None
                self.assertEqual(res.recommendation.action, "continue_collecting_data")


class CliConfigAndReportingTests(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()

    def test_cli_flags_and_errors(self):
        conv_csv = (
            "variant,visitors,conversions,is_control\ncontrol,500,25,true\ntreatment,500,35,false\n"
        )
        # Symmetric half-width --rope 0.005 and --prior-beta
        res = self.runner.invoke(
            cli,
            [
                "analyze",
                "-",
                "--no-config",
                "--method",
                "bayesian",
                "--samples",
                "5000",
                "--prior-beta",
                "2,18",
                "--rope",
                "0.005",
            ],
            input=conv_csv,
        )
        self.assertEqual(res.exit_code, 0, res.output)
        out = json.loads(res.stdout)
        self.assertEqual(
            out["analysis_settings"]["priors"],
            {"family": "beta_binomial", "alpha_prior": 2.0, "beta_prior": 18.0},
        )
        self.assertEqual(out["analysis_settings"]["rope"], [-0.005, 0.005])
        comp = out["comparisons"][0]
        self.assertAlmostEqual(
            comp["probability_below_rope"]
            + comp["probability_in_rope"]
            + comp["probability_above_rope"],
            1.0,
            places=12,
        )

        # Asymmetric explicit --rope=-0.002,0.01
        res_asym = self.runner.invoke(
            cli,
            [
                "analyze",
                "-",
                "--no-config",
                "--method",
                "bayesian",
                "--samples",
                "5000",
                "--rope=-0.002,0.01",
            ],
            input=conv_csv,
        )
        self.assertEqual(res_asym.exit_code, 0, res_asym.output)
        self.assertEqual(json.loads(res_asym.stdout)["analysis_settings"]["rope"], [-0.002, 0.01])

        # Usage errors (exit 2)
        for bad_args in (
            ["--method", "fixed", "--prior-beta", "2,18"],
            ["--method", "sequential", "--prior-nig", "0,1,2,10"],
            ["--method", "fixed", "--rope", "0.01"],
            ["--method", "bayesian", "--prior-beta", "2,18", "--prior-nig", "0,1,2,10"],
            ["--method", "bayesian", "--prior-beta", "2"],
            ["--method", "bayesian", "--prior-beta", "0,18"],
            ["--method", "bayesian", "--prior-nig", "0,1,2"],
            ["--method", "bayesian", "--rope", "0"],
            ["--method", "bayesian", "--rope=-0.01"],
            ["--method", "bayesian", "--rope", "0.02,0.01"],
        ):
            r = self.runner.invoke(cli, ["analyze", "-", "--no-config", *bad_args], input=conv_csv)
            self.assertEqual(r.exit_code, 2, f"{bad_args}: {r.output}")

    def test_cli_method_override_drops_json_bayesian_priors_and_rope(self):
        payload = {
            "experiment_name": "override_drop",
            "method": "bayesian",
            "primary_metric": "conversion_rate",
            "variants": [
                {"name": "control", "visitors": 500, "conversions": 25, "is_control": True},
                {"name": "treatment", "visitors": 500, "conversions": 35, "is_control": False},
            ],
            "priors": {"beta": {"alpha_prior": 2.0, "beta_prior": 18.0}},
            "rope": [-0.01, 0.01],
            "samples": 2000,
        }
        res = self.runner.invoke(
            cli,
            ["analyze", "-", "--no-config", "--method", "fixed"],
            input=json.dumps(payload),
        )
        self.assertEqual(res.exit_code, 0, res.output)
        out = json.loads(res.stdout)
        self.assertEqual(out["analysis_settings"]["priors"], {"family": "not_applicable"})
        self.assertIsNone(out["analysis_settings"]["rope"])
        self.assertIsNone(out["comparisons"][0]["probability_in_rope"])

    def test_config_dual_priors_filtering_and_precedence(self):
        toml_body = (
            "[tool.ablift]\n"
            'method = "bayesian"\n'
            "samples = 3000\n\n"
            "[tool.ablift.priors.beta]\n"
            "alpha_prior = 2.0\n"
            "beta_prior = 18.0\n\n"
            "[tool.ablift.priors.nig]\n"
            "mu0 = 10.0\n"
            "kappa0 = 1.0\n"
            "alpha0 = 2.0\n"
            "beta0 = 50.0\n\n"
            "[tool.ablift.rope]\n"
            "conversion_rate = [-0.01, 0.01]\n"
            "arpu = [-0.5, 0.5]\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "pyproject.toml").write_text(toml_body, encoding="utf-8")

            conv_csv = tmp_path / "conv.csv"
            conv_csv.write_text(
                "variant,visitors,conversions,is_control\ncontrol,500,25,true\nt,500,35,false\n",
                encoding="utf-8",
            )
            arpu_csv = tmp_path / "arpu.csv"
            arpu_csv.write_text(
                "variant,visitors,revenue_sum,revenue_sum_squares,is_control\n"
                "control,200,2000,25000,true\n"
                "t,200,2200,29200,false\n",
                encoding="utf-8",
            )
            cuped_conv_csv = tmp_path / "cuped_conv_rows.csv"
            conv_rows = ["variant,converted,pre_cov"]
            for i in range(40):
                conv_rows.append(f"control,{1 if i % 4 == 0 else 0},{i % 5}")
                conv_rows.append(f"t,{1 if i % 3 == 0 else 0},{i % 5}")
            cuped_conv_csv.write_text("\n".join(conv_rows) + "\n", encoding="utf-8")

            cuped_arpu_csv = tmp_path / "cuped_arpu_rows.csv"
            arpu_rows = ["variant,revenue,pre_cov"]
            for i in range(40):
                arpu_rows.append(f"control,{10.0 + (i % 5) * 2.0},{i % 5}")
                arpu_rows.append(f"t,{11.0 + (i % 5) * 2.0},{i % 5}")
            cuped_arpu_csv.write_text("\n".join(arpu_rows) + "\n", encoding="utf-8")

            old_cwd = os.getcwd()
            os.chdir(tmp_path)
            try:
                # 1. Conversion CSV (and stdin CSV) picks config beta + conversion_rate ROPE
                r_conv = self.runner.invoke(cli, ["analyze", str(conv_csv)])
                self.assertEqual(r_conv.exit_code, 0, r_conv.output)
                d_conv = json.loads(r_conv.stdout)
                self.assertEqual(
                    d_conv["analysis_settings"]["priors"],
                    {"family": "beta_binomial", "alpha_prior": 2.0, "beta_prior": 18.0},
                )
                self.assertEqual(d_conv["analysis_settings"]["rope"], [-0.01, 0.01])

                r_stdin_csv = self.runner.invoke(
                    cli, ["analyze", "-"], input=arpu_csv.read_text(encoding="utf-8")
                )
                self.assertEqual(r_stdin_csv.exit_code, 0, r_stdin_csv.output)
                d_stdin_arpu = json.loads(r_stdin_csv.stdout)
                self.assertEqual(d_stdin_arpu["analysis_settings"]["rope"], [-0.5, 0.5])
                self.assertEqual(
                    d_stdin_arpu["analysis_settings"]["priors"]["beta0_scale"], "fixed"
                )

                # 2. Raw ARPU CSV picks config nig + arpu ROPE
                r_arpu = self.runner.invoke(cli, ["analyze", str(arpu_csv)])
                self.assertEqual(r_arpu.exit_code, 0, r_arpu.output)
                d_arpu = json.loads(r_arpu.stdout)
                self.assertEqual(
                    d_arpu["analysis_settings"]["priors"]["family"], "normal_inverse_gamma"
                )
                self.assertEqual(d_arpu["analysis_settings"]["priors"]["mu0"], 10.0)
                self.assertEqual(d_arpu["analysis_settings"]["priors"]["beta0_scale"], "fixed")
                self.assertEqual(d_arpu["analysis_settings"]["rope"], [-0.5, 0.5])

                # 3. CUPED ARPU CSV picks config nig + arpu ROPE
                r_cuped_arpu = self.runner.invoke(
                    cli, ["analyze", str(cuped_arpu_csv), "--covariate-column", "pre_cov"]
                )
                self.assertEqual(r_cuped_arpu.exit_code, 0, r_cuped_arpu.output)
                d_cuped_arpu = json.loads(r_cuped_arpu.stdout)
                self.assertEqual(
                    d_cuped_arpu["analysis_settings"]["priors"]["family"],
                    "cuped_normal_inverse_gamma",
                )
                self.assertEqual(
                    d_cuped_arpu["analysis_settings"]["priors"]["beta0_scale"], "fixed"
                )
                self.assertEqual(d_cuped_arpu["analysis_settings"]["priors"]["mu0"], 10.0)
                self.assertEqual(d_cuped_arpu["analysis_settings"]["rope"], [-0.5, 0.5])

                # 4. CUPED conversion_rate does NOT auto-apply currency-scale config priors.nig
                # (matches --no-config posterior identically), while still getting conversion_rate ROPE
                r_cuped_conv = self.runner.invoke(
                    cli, ["analyze", str(cuped_conv_csv), "--covariate-column", "pre_cov"]
                )
                self.assertEqual(r_cuped_conv.exit_code, 0, r_cuped_conv.output)
                d_cuped_conv = json.loads(r_cuped_conv.stdout)
                r_cuped_noconfig = self.runner.invoke(
                    cli,
                    [
                        "analyze",
                        str(cuped_conv_csv),
                        "--no-config",
                        "--method",
                        "bayesian",
                        "--samples",
                        "3000",
                        "--covariate-column",
                        "pre_cov",
                    ],
                )
                self.assertEqual(r_cuped_noconfig.exit_code, 0, r_cuped_noconfig.output)
                d_cuped_noconfig = json.loads(r_cuped_noconfig.stdout)
                self.assertEqual(
                    d_cuped_conv["analysis_settings"]["priors"],
                    d_cuped_noconfig["analysis_settings"]["priors"],
                )
                self.assertEqual(
                    d_cuped_conv["analysis_settings"]["priors"]["beta0_scale"],
                    "pooled_sample_variance",
                )
                self.assertEqual(
                    d_cuped_conv["comparisons"][0]["probability_beats_control"],
                    d_cuped_noconfig["comparisons"][0]["probability_beats_control"],
                )
                self.assertEqual(d_cuped_conv["analysis_settings"]["rope"], [-0.01, 0.01])

                # Explicit --prior-nig still works on CUPED conversion_rate
                r_cuped_cli_nig = self.runner.invoke(
                    cli,
                    [
                        "analyze",
                        str(cuped_conv_csv),
                        "--covariate-column",
                        "pre_cov",
                        "--prior-nig",
                        "0.1,5,3,0.2",
                    ],
                )
                self.assertEqual(r_cuped_cli_nig.exit_code, 0, r_cuped_cli_nig.output)
                d_cuped_cli_nig = json.loads(r_cuped_cli_nig.stdout)
                self.assertEqual(
                    d_cuped_cli_nig["analysis_settings"]["priors"]["beta0_scale"], "fixed"
                )
                self.assertEqual(d_cuped_cli_nig["analysis_settings"]["priors"]["mu0"], 0.1)

                # Explicit JSON priors.nig on CUPED conversion_rate also works, while omitted JSON
                # priors does not pull currency-scale config priors.nig
                cuped_conv_json = {
                    "experiment_name": "cuped_conv_json",
                    "primary_metric": "conversion_rate",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 400,
                            "conversions": 40,
                            "covariate_sum": 40.0,
                            "covariate_sum_squares": 40.0,
                            "outcome_covariate_sum": 24.0,
                            "is_control": True,
                        },
                        {
                            "name": "t",
                            "visitors": 400,
                            "conversions": 56,
                            "covariate_sum": 40.0,
                            "covariate_sum_squares": 40.0,
                            "outcome_covariate_sum": 28.0,
                            "is_control": False,
                        },
                    ],
                }
                r_cuped_json_cfg = self.runner.invoke(
                    cli, ["analyze", "-"], input=json.dumps(cuped_conv_json)
                )
                self.assertEqual(r_cuped_json_cfg.exit_code, 0, r_cuped_json_cfg.output)
                self.assertEqual(
                    json.loads(r_cuped_json_cfg.stdout)["analysis_settings"]["priors"][
                        "beta0_scale"
                    ],
                    "pooled_sample_variance",
                )
                r_cuped_json_explicit = self.runner.invoke(
                    cli,
                    ["analyze", "-"],
                    input=json.dumps(
                        {
                            **cuped_conv_json,
                            "priors": {
                                "nig": {"mu0": 0.1, "kappa0": 5.0, "alpha0": 3.0, "beta0": 0.2}
                            },
                        }
                    ),
                )
                self.assertEqual(r_cuped_json_explicit.exit_code, 0, r_cuped_json_explicit.output)
                self.assertEqual(
                    json.loads(r_cuped_json_explicit.stdout)["analysis_settings"]["priors"][
                        "beta0_scale"
                    ],
                    "fixed",
                )

                # 5. Ratio JSON drops both config priors AND unconfigured ratio ROPE
                ratio_json = {
                    "experiment_name": "ratio_cfg",
                    "primary_metric": "ratio",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 500,
                            "numerator_sum": 1000.0,
                            "numerator_sum_squares": 3500.0,
                            "denominator_sum": 500.0,
                            "denominator_sum_squares": 800.0,
                            "numerator_denominator_sum": 1300.0,
                            "is_control": True,
                        },
                        {
                            "name": "t",
                            "visitors": 500,
                            "numerator_sum": 1120.0,
                            "numerator_sum_squares": 4100.0,
                            "denominator_sum": 500,
                            "denominator_sum_squares": 800.0,
                            "numerator_denominator_sum": 1420.0,
                            "is_control": False,
                        },
                    ],
                }
                r_ratio = self.runner.invoke(cli, ["analyze", "-"], input=json.dumps(ratio_json))
                self.assertEqual(r_ratio.exit_code, 0, r_ratio.output)
                d_ratio = json.loads(r_ratio.stdout)
                self.assertEqual(
                    d_ratio["analysis_settings"]["priors"]["family"], "delta_normal_asymptotic"
                )
                self.assertIsNone(d_ratio["analysis_settings"]["rope"])

                # 6. Fixed / sequential drop config priors & rope
                r_fixed = self.runner.invoke(cli, ["analyze", str(conv_csv), "--method", "fixed"])
                self.assertEqual(r_fixed.exit_code, 0, r_fixed.output)
                self.assertIsNone(json.loads(r_fixed.stdout)["analysis_settings"]["rope"])

                # 7. Precedence: JSON overrides config; CLI overrides both
                json_override = {
                    "experiment_name": "prec",
                    "method": "bayesian",
                    "primary_metric": "conversion_rate",
                    "variants": [
                        {"name": "control", "visitors": 500, "conversions": 25, "is_control": True},
                        {"name": "t", "visitors": 500, "conversions": 35, "is_control": False},
                    ],
                    "priors": {"beta": {"alpha_prior": 5.0, "beta_prior": 45.0}},
                    "rope": [-0.02, 0.02],
                }
                r_json = self.runner.invoke(cli, ["analyze", "-"], input=json.dumps(json_override))
                self.assertEqual(r_json.exit_code, 0, r_json.output)
                d_json = json.loads(r_json.stdout)
                self.assertEqual(d_json["analysis_settings"]["priors"]["alpha_prior"], 5.0)
                self.assertEqual(d_json["analysis_settings"]["rope"], [-0.02, 0.02])

                r_cli = self.runner.invoke(
                    cli,
                    ["analyze", "-", "--prior-beta", "9,91", "--rope", "0.03"],
                    input=json.dumps(json_override),
                )
                self.assertEqual(r_cli.exit_code, 0, r_cli.output)
                d_cli = json.loads(r_cli.stdout)
                self.assertEqual(d_cli["analysis_settings"]["priors"]["alpha_prior"], 9.0)
                self.assertEqual(d_cli["analysis_settings"]["rope"], [-0.03, 0.03])

                # 8. Explicit mismatched JSON prior is STILL rejected even with valid config
                bad_json = dict(json_override)
                bad_json["priors"] = {
                    "nig": {"mu0": 0.0, "kappa0": 1.0, "alpha0": 2.0, "beta0": 1.0}
                }
                r_bad = self.runner.invoke(cli, ["analyze", "-"], input=json.dumps(bad_json))
                self.assertEqual(r_bad.exit_code, 1, r_bad.output)
            finally:
                os.chdir(old_cwd)

    def test_config_flat_rope_scoping_and_malformed_rope_table(self):
        conv_csv_text = (
            "variant,visitors,conversions,is_control\ncontrol,500,25,true\nt,500,35,false\n"
        )
        arpu_csv_text = (
            "variant,visitors,revenue_sum,revenue_sum_squares,is_control\n"
            "control,200,2000,25000,true\n"
            "t,200,2200,29200,false\n"
        )
        arpu_json = {
            "experiment_name": "arpu_flat_rope",
            "primary_metric": "arpu",
            "variants": [
                {
                    "name": "control",
                    "visitors": 200,
                    "revenue_sum": 2000.0,
                    "revenue_sum_squares": 25000.0,
                    "is_control": True,
                },
                {
                    "name": "t",
                    "visitors": 200,
                    "revenue_sum": 2200.0,
                    "revenue_sum_squares": 29200.0,
                    "is_control": False,
                },
            ],
        }
        conv_json = {
            "experiment_name": "conv_flat_rope",
            "primary_metric": "conversion_rate",
            "variants": [
                {"name": "control", "visitors": 500, "conversions": 25, "is_control": True},
                {"name": "t", "visitors": 500, "conversions": 35, "is_control": False},
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            conv_csv = tmp_path / "conv.csv"
            conv_csv.write_text(conv_csv_text, encoding="utf-8")
            arpu_csv = tmp_path / "arpu.csv"
            arpu_csv.write_text(arpu_csv_text, encoding="utf-8")
            pyproject = tmp_path / "pyproject.toml"

            old_cwd = os.getcwd()
            os.chdir(tmp_path)
            try:
                # Flat rope without config primary_metric applies to conversion_rate only
                pyproject.write_text(
                    '[tool.ablift]\nmethod = "bayesian"\nsamples = 2000\nrope = [-0.005, 0.005]\n',
                    encoding="utf-8",
                )
                r_conv = self.runner.invoke(cli, ["analyze", str(conv_csv)])
                self.assertEqual(r_conv.exit_code, 0, r_conv.output)
                self.assertEqual(
                    json.loads(r_conv.stdout)["analysis_settings"]["rope"], [-0.005, 0.005]
                )
                r_arpu_csv = self.runner.invoke(cli, ["analyze", str(arpu_csv)])
                self.assertEqual(r_arpu_csv.exit_code, 0, r_arpu_csv.output)
                self.assertIsNone(json.loads(r_arpu_csv.stdout)["analysis_settings"]["rope"])
                r_arpu_json = self.runner.invoke(cli, ["analyze", "-"], input=json.dumps(arpu_json))
                self.assertEqual(r_arpu_json.exit_code, 0, r_arpu_json.output)
                self.assertIsNone(json.loads(r_arpu_json.stdout)["analysis_settings"]["rope"])

                # Flat rope with primary_metric = "arpu" applies to ARPU, drops on conversion_rate
                pyproject.write_text(
                    "[tool.ablift]\n"
                    'method = "bayesian"\n'
                    'primary_metric = "arpu"\n'
                    "samples = 2000\n"
                    "rope = [-0.5, 0.5]\n",
                    encoding="utf-8",
                )
                r_arpu2 = self.runner.invoke(cli, ["analyze", str(arpu_csv)])
                self.assertEqual(r_arpu2.exit_code, 0, r_arpu2.output)
                self.assertEqual(
                    json.loads(r_arpu2.stdout)["analysis_settings"]["rope"], [-0.5, 0.5]
                )
                r_conv_json = self.runner.invoke(cli, ["analyze", "-"], input=json.dumps(conv_json))
                self.assertEqual(r_conv_json.exit_code, 0, r_conv_json.output)
                self.assertIsNone(json.loads(r_conv_json.stdout)["analysis_settings"]["rope"])

                # Malformed [tool.ablift.rope] table (empty or unknown metric key) fails cleanly
                for bad_toml in (
                    '[tool.ablift]\nmethod = "bayesian"\n[tool.ablift.rope]\n',
                    '[tool.ablift]\nmethod = "bayesian"\n[tool.ablift.rope]\nrevenue = [-1, 1]\n',
                ):
                    pyproject.write_text(bad_toml, encoding="utf-8")
                    r_bad_csv = self.runner.invoke(cli, ["analyze", str(conv_csv)])
                    self.assertEqual(r_bad_csv.exit_code, 1, r_bad_csv.output)
                    r_bad_json = self.runner.invoke(
                        cli, ["analyze", "-"], input=json.dumps(conv_json)
                    )
                    self.assertEqual(r_bad_json.exit_code, 1, r_bad_json.output)
            finally:
                os.chdir(old_cwd)

    def test_markdown_report_includes_rope_only_when_configured(self):
        base = analyze(
            AnalysisInput(
                experiment_name="md_no_rope",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=_conv_variants(),
                samples=5000,
                random_seed=7,
            )
        )
        md_base = build_markdown_report(base)
        self.assertNotIn("ROPE", md_base)

        with_rope = analyze(
            AnalysisInput(
                experiment_name="md_with_rope",
                method="bayesian",
                primary_metric="conversion_rate",
                variants=_conv_variants(),
                priors=BayesianPriors(beta=BetaPrior(2.0, 18.0)),
                rope=(-0.005, 0.005),
                samples=5000,
                random_seed=7,
            )
        )
        md_rope = build_markdown_report(with_rope)
        self.assertIn("ROPE (absolute lift):", md_rope)
        self.assertIn("P(< ROPE / in ROPE / > ROPE):", md_rope)
        self.assertIn("- Prior: Beta(2, 18) on each arm's conversion rate", md_rope)


if __name__ == "__main__":
    unittest.main()

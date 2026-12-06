from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from click.testing import CliRunner
from openpyxl import Workbook
from scipy import stats

from ablift.cli import cli
from ablift.engine import analyze, compute_input_hash, parse_payload
from ablift.reporting import build_markdown_report


def _conv_strata_payload(
    *,
    method: str = "fixed",
    strata_spec: list[tuple[str, int, int, int, int]],
    include_variants: bool = False,
    correction: str | None = None,
    alpha: float = 0.05,
    samples: int = 10000,
    random_seed: int = 7,
    sequential_tau: float | None = None,
    priors: dict | None = None,
    rope: list[float] | None = None,
) -> dict:
    strata = [
        {
            "name": name,
            "variants": [
                {"name": "control", "visitors": n_c, "conversions": x_c, "is_control": True},
                {"name": "treatment", "visitors": n_t, "conversions": x_t, "is_control": False},
            ],
        }
        for name, n_c, x_c, n_t, x_t in strata_spec
    ]
    payload: dict = {
        "experiment_name": "strat_conv",
        "method": method,
        "primary_metric": "conversion_rate",
        "alpha": alpha,
        "strata": strata,
    }
    if include_variants:
        payload["variants"] = [
            {
                "name": "control",
                "visitors": sum(s[1] for s in strata_spec),
                "conversions": sum(s[2] for s in strata_spec),
                "is_control": True,
            },
            {
                "name": "treatment",
                "visitors": sum(s[3] for s in strata_spec),
                "conversions": sum(s[4] for s in strata_spec),
                "is_control": False,
            },
        ]
    if correction is not None:
        payload["correction"] = correction
    if method == "bayesian":
        payload["samples"] = samples
        payload["random_seed"] = random_seed
        if priors is not None:
            payload["priors"] = priors
        if rope is not None:
            payload["rope"] = rope
    if method == "sequential" and sequential_tau is not None:
        payload["sequential_tau"] = sequential_tau
    return payload


def _arpu_stats(values: np.ndarray) -> tuple[int, float, float]:
    return int(values.size), float(np.sum(values)), float(np.sum(values * values))


def _ratio_stats(num: np.ndarray, den: np.ndarray) -> dict[str, float | int]:
    return {
        "visitors": int(num.size),
        "numerator_sum": float(np.sum(num)),
        "numerator_sum_squares": float(np.sum(num * num)),
        "denominator_sum": float(np.sum(den)),
        "denominator_sum_squares": float(np.sum(den * den)),
        "numerator_denominator_sum": float(np.sum(num * den)),
    }


class StratifiedMathAccuracyTests(unittest.TestCase):
    def test_balanced_strata_conversion_matches_pooled_across_methods(self) -> None:
        spec = [
            ("mobile", 5000, 200, 5000, 250),
            ("desktop", 5000, 400, 5000, 450),
        ]
        for method in ("fixed", "sequential", "bayesian"):
            with self.subTest(method=method):
                res = analyze(parse_payload(_conv_strata_payload(method=method, strata_spec=spec)))
                self.assertIsNotNone(res.stratified)
                strat = res.stratified
                assert strat is not None
                self.assertEqual([s.name for s in strat.strata], ["mobile", "desktop"])
                self.assertAlmostEqual(sum(s.weight for s in strat.strata), 1.0, places=12)
                self.assertAlmostEqual(strat.strata[0].weight, 0.5, places=12)
                self.assertAlmostEqual(strat.strata[1].weight, 0.5, places=12)
                # Pooled lift is +1.0 pp; stratum-weighted overall lift is also +1.0 pp.
                self.assertAlmostEqual(res.comparisons[0].absolute_lift, 0.01, places=12)
                self.assertAlmostEqual(strat.overall[0].absolute_lift, 0.01, places=12)
                if method == "bayesian":
                    self.assertIsNotNone(strat.bayesian_arms)
                    assert strat.bayesian_arms is not None
                    self.assertAlmostEqual(
                        sum(a.probability_best for a in strat.bayesian_arms), 1.0, places=4
                    )
                else:
                    self.assertIsNone(strat.bayesian_arms)

    def test_simpsons_paradox_recovered_conversion_rate(self) -> None:
        # Mobile (low CR: 4% control -> 6% treatment, +2pp lift) gets mostly treatment.
        # Desktop (high CR: 20% control -> 22% treatment, +2pp lift) gets mostly control.
        # Pooled CR: control = (40+1800)/10000 = 18.4%, treatment = (540+220)/10000 = 7.6% -> -10.8pp!
        # Stratum-weighted lift: 0.5*(+2pp) + 0.5*(+2pp) = +2.0pp!
        spec = [
            ("mobile", 1000, 40, 9000, 540),
            ("desktop", 9000, 1800, 1000, 220),
        ]
        res = analyze(parse_payload(_conv_strata_payload(method="fixed", strata_spec=spec)))
        assert res.stratified is not None
        self.assertLess(res.comparisons[0].absolute_lift, -0.05)
        self.assertAlmostEqual(res.stratified.overall[0].absolute_lift, 0.02, places=12)
        self.assertTrue(res.stratified.overall[0].significant)
        # Pooled SRM passes (10000 vs 10000), but within-stratum SRM fails!
        self.assertTrue(res.srm.passed)
        self.assertFalse(res.stratified.strata[0].srm.passed)
        self.assertFalse(res.stratified.strata[1].srm.passed)
        self.assertIn("stratum_srm_detected", res.risk_flags)
        self.assertIn("stratum_srm_detected", res.stratified.risk_flags)
        # Effect is identical (+2pp) in both strata -> no interaction.
        self.assertFalse(res.stratified.interactions[0].contrasts[0].significant)
        self.assertNotIn("subgroup_interaction_detected", res.risk_flags)

    def test_conversion_fixed_interaction_and_cochran_q_against_scipy(self) -> None:
        spec = [
            ("mobile", 4000, 200, 4000, 320),  # 5% -> 8%, lift = +3%
            ("desktop", 6000, 600, 6000, 600),  # 10% -> 10%, lift = 0%
        ]
        res = analyze(parse_payload(_conv_strata_payload(method="fixed", strata_spec=spec)))
        assert res.stratified is not None
        inter = res.stratified.interactions[0]
        c = inter.contrasts[0]

        p_c1, p_t1 = 200 / 4000, 320 / 4000
        p_c2, p_t2 = 600 / 6000, 600 / 6000
        d1, d2 = p_t1 - p_c1, p_t2 - p_c2
        v1 = p_c1 * (1 - p_c1) / 4000 + p_t1 * (1 - p_t1) / 4000
        v2 = p_c2 * (1 - p_c2) / 6000 + p_t2 * (1 - p_t2) / 6000

        expected_contrast = d2 - d1
        expected_se = math.sqrt(v1 + v2)
        expected_z = expected_contrast / expected_se
        expected_p = float(2.0 * stats.norm.sf(abs(expected_z)))
        z_crit = float(stats.norm.ppf(0.975))

        self.assertAlmostEqual(c.contrast, expected_contrast, places=12)
        self.assertAlmostEqual(c.se or 0.0, expected_se, places=12)
        self.assertAlmostEqual(c.test_statistic or 0.0, expected_z, places=10)
        self.assertAlmostEqual(c.raw_p_value or 0.0, expected_p, places=10)
        self.assertAlmostEqual(c.p_value or 0.0, expected_p, places=10)
        self.assertAlmostEqual(c.ci_low or 0.0, expected_contrast - z_crit * expected_se, places=10)
        self.assertAlmostEqual(
            c.ci_high or 0.0, expected_contrast + z_crit * expected_se, places=10
        )
        self.assertTrue(c.significant)

        # Cochran's Q for S=2 equals z^2.
        w1, w2 = 1.0 / v1, 1.0 / v2
        ivw = (w1 * d1 + w2 * d2) / (w1 + w2)
        expected_q = w1 * (d1 - ivw) ** 2 + w2 * (d2 - ivw) ** 2
        expected_q_p = float(stats.chi2.sf(expected_q, df=1))
        self.assertEqual(inter.omnibus_df, 1)
        self.assertAlmostEqual(inter.omnibus_q or 0.0, expected_q, places=10)
        self.assertAlmostEqual(inter.omnibus_p_value or 0.0, expected_q_p, places=10)
        self.assertTrue(inter.omnibus_significant)
        self.assertIn("subgroup_interaction_detected", res.risk_flags)

        # Stratum-weighted overall SE and p-value vs scipy.
        wt1, wt2 = 8000 / 20000, 12000 / 20000
        ov = res.stratified.overall[0]
        ov_lift = wt1 * d1 + wt2 * d2
        ov_se = math.sqrt(wt1**2 * v1 + wt2**2 * v2)
        ov_z = ov_lift / ov_se
        self.assertAlmostEqual(ov.absolute_lift, ov_lift, places=12)
        self.assertAlmostEqual(ov.test_statistic or 0.0, ov_z, places=10)
        self.assertAlmostEqual(ov.p_value or 0.0, float(2.0 * stats.norm.sf(abs(ov_z))), places=10)

    def test_arpu_fixed_welch_t_overall_and_interaction_against_scipy(self) -> None:
        rng = np.random.default_rng(123)
        c1 = rng.normal(10.0, 4.0, size=600)
        t1 = rng.normal(12.5, 4.5, size=600)
        c2 = rng.normal(30.0, 6.0, size=400)
        t2 = rng.normal(29.5, 6.0, size=400)

        strata = []
        for s_name, c_arr, t_arr in (("low_tier", c1, t1), ("high_tier", c2, t2)):
            nc, sc, ssc = _arpu_stats(c_arr)
            nt, st, sst = _arpu_stats(t_arr)
            strata.append(
                {
                    "name": s_name,
                    "variants": [
                        {
                            "name": "control",
                            "visitors": nc,
                            "revenue_sum": sc,
                            "revenue_sum_squares": ssc,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": nt,
                            "revenue_sum": st,
                            "revenue_sum_squares": sst,
                            "is_control": False,
                        },
                    ],
                }
            )
        payload = {
            "experiment_name": "arpu_strat",
            "method": "fixed",
            "primary_metric": "arpu",
            "strata": strata,
        }
        res = analyze(parse_payload(payload))
        assert res.stratified is not None

        # Manual Welch-Satterthwaite across the 4 independent arm samples for interaction contrast.
        def m_v_n(a: np.ndarray) -> tuple[float, float, int]:
            return float(np.mean(a)), float(np.var(a, ddof=1)), int(a.size)

        mc1, vc1, nc1 = m_v_n(c1)
        mt1, vt1, nt1 = m_v_n(t1)
        mc2, vc2, nc2 = m_v_n(c2)
        mt2, vt2, nt2 = m_v_n(t2)

        d1 = mt1 - mc1
        d2 = mt2 - mc2
        terms = [
            (vc1 / nc1, nc1 - 1),
            (vt1 / nt1, nt1 - 1),
            (vc2 / nc2, nc2 - 1),
            (vt2 / nt2, nt2 - 1),
        ]
        var_int = sum(v for v, _ in terms)
        df_int = (var_int**2) / sum((v**2) / d for v, d in terms)
        t_int = (d2 - d1) / math.sqrt(var_int)
        p_int = float(2.0 * stats.t.sf(abs(t_int), df_int))
        t_crit = float(stats.t.ppf(0.975, df_int))

        contrast = res.stratified.interactions[0].contrasts[0]
        self.assertAlmostEqual(contrast.contrast, d2 - d1, places=10)
        self.assertAlmostEqual(contrast.se or 0.0, math.sqrt(var_int), places=10)
        self.assertAlmostEqual(contrast.degrees_of_freedom or 0.0, df_int, places=8)
        self.assertAlmostEqual(contrast.test_statistic or 0.0, t_int, places=10)
        self.assertAlmostEqual(contrast.p_value or 0.0, p_int, places=10)
        self.assertAlmostEqual(
            contrast.ci_low or 0.0, (d2 - d1) - t_crit * math.sqrt(var_int), places=10
        )
        self.assertTrue(contrast.significant)

        # Also check weighted overall Welch-Satterthwaite df & t-stat.
        w1, w2 = 1200 / 2000, 800 / 2000
        ov_terms = [
            ((w1**2) * vc1 / nc1, nc1 - 1),
            ((w1**2) * vt1 / nt1, nt1 - 1),
            ((w2**2) * vc2 / nc2, nc2 - 1),
            ((w2**2) * vt2 / nt2, nt2 - 1),
        ]
        var_ov = sum(v for v, _ in ov_terms)
        df_ov = (var_ov**2) / sum((v**2) / d for v, d in ov_terms)
        t_ov = (w1 * d1 + w2 * d2) / math.sqrt(var_ov)
        ov = res.stratified.overall[0]
        self.assertAlmostEqual(ov.absolute_lift, w1 * d1 + w2 * d2, places=10)
        self.assertAlmostEqual(ov.degrees_of_freedom or 0.0, df_ov, places=8)
        self.assertAlmostEqual(ov.test_statistic or 0.0, t_ov, places=10)
        self.assertAlmostEqual(
            ov.p_value or 0.0, float(2.0 * stats.t.sf(abs(t_ov), df_ov)), places=10
        )

    def test_ratio_stratified_across_all_methods(self) -> None:
        rng = np.random.default_rng(77)

        def make_arm(mean_den: float, rate: float, n: int) -> dict[str, float | int]:
            den = rng.poisson(mean_den, size=n).astype(float) + 1.0
            num = rng.binomial(den.astype(int), rate).astype(float)
            return _ratio_stats(num, den)

        strata = [
            {
                "name": "s1",
                "variants": [
                    {"name": "control", "is_control": True, **make_arm(10, 0.10, 800)},
                    {"name": "treatment", "is_control": False, **make_arm(10, 0.14, 800)},
                ],
            },
            {
                "name": "s2",
                "variants": [
                    {"name": "control", "is_control": True, **make_arm(10, 0.10, 800)},
                    {"name": "treatment", "is_control": False, **make_arm(10, 0.10, 800)},
                ],
            },
        ]
        for method in ("fixed", "sequential", "bayesian"):
            with self.subTest(method=method):
                payload: dict = {
                    "experiment_name": "ratio_strat",
                    "method": method,
                    "primary_metric": "ratio",
                    "strata": strata,
                }
                if method == "bayesian":
                    payload["samples"] = 10000
                    payload["random_seed"] = 11
                res = analyze(parse_payload(payload))
                assert res.stratified is not None
                self.assertEqual(len(res.stratified.strata), 2)
                self.assertEqual(len(res.stratified.overall), 1)
                self.assertEqual(len(res.stratified.interactions), 1)
                c = res.stratified.interactions[0].contrasts[0]
                self.assertLess(c.contrast, -0.02)
                if method == "fixed":
                    self.assertTrue(c.significant)
                    self.assertIsNotNone(res.stratified.interactions[0].omnibus_q)
                elif method == "sequential":
                    self.assertIsNotNone(c.e_value)
                    self.assertIsNone(res.stratified.interactions[0].omnibus_q)
                else:
                    assert c.probability_positive is not None
                    self.assertLess(c.probability_positive, 0.01)
                    self.assertIn("subgroup_interaction_detected", res.risk_flags)

    def test_bayesian_interaction_matches_independent_beta_reference_and_supports_priors_rope(
        self,
    ) -> None:
        spec = [
            ("s1", 3000, 150, 3000, 240),  # 5% -> 8% (+3pp)
            ("s2", 3000, 300, 3000, 270),  # 10% -> 9% (-1pp)
        ]
        payload = _conv_strata_payload(
            method="bayesian",
            strata_spec=spec,
            samples=20000,
            random_seed=42,
            priors={"beta": {"alpha_prior": 2.0, "beta_prior": 18.0}},
            rope=[-0.005, 0.005],
        )
        res1 = analyze(parse_payload(payload))
        res2 = analyze(parse_payload(payload))
        # Deterministic with random_seed.
        self.assertEqual(res1.to_dict(), res2.to_dict())
        assert res1.stratified is not None

        # Independent scipy reference draws for posterior P(lift_s2 > lift_s1).
        rng = np.random.default_rng(999)
        c1 = stats.beta.rvs(2 + 150, 18 + 2850, size=40000, random_state=rng)
        t1 = stats.beta.rvs(2 + 240, 18 + 2760, size=40000, random_state=rng)
        c2 = stats.beta.rvs(2 + 300, 18 + 2700, size=40000, random_state=rng)
        t2 = stats.beta.rvs(2 + 270, 18 + 2730, size=40000, random_state=rng)
        ref_diff = (t2 - c2) - (t1 - c1)
        ref_prob = float(np.mean(ref_diff > 0.0))

        contrast = res1.stratified.interactions[0].contrasts[0]
        self.assertIsNone(res1.stratified.interactions[0].omnibus_q)
        self.assertAlmostEqual(contrast.probability_positive or 0.0, ref_prob, delta=0.01)
        self.assertLess(contrast.ci_high or 0.0, 0.0)
        self.assertIn("subgroup_interaction_detected", res1.risk_flags)
        # ROPE probabilities populated on stratum-weighted overall.
        ov = res1.stratified.overall[0]
        self.assertIsNotNone(ov.probability_in_rope)
        self.assertAlmostEqual(
            (ov.probability_below_rope or 0.0)
            + (ov.probability_in_rope or 0.0)
            + (ov.probability_above_rope or 0.0),
            1.0,
            places=6,
        )

    def test_gelman_stern_no_false_interaction_when_one_stratum_sig_and_one_ns(self) -> None:
        # Stratum A: 10.0% -> 11.4% (n=2500/arm, p ~ 0.11 or let's make A p ~ 0.025, B p ~ 0.35)
        # A: 10.0% (250/2500) -> 12.0% (300/2500), lift = +2.0%, SE ~ 0.88%, z ~ 2.27, p ~ 0.023
        # B: 10.0% (250/2500) -> 10.9% (272/2500), lift = +0.88%, SE ~ 0.87%, z ~ 1.01, p ~ 0.31
        # Interaction contrast = -1.12%, SE ~ 1.24%, z ~ -0.90, p ~ 0.37 -> NOT significant!
        spec = [
            ("stratum_a", 2500, 250, 2500, 300),
            ("stratum_b", 2500, 250, 2500, 272),
        ]
        res = analyze(parse_payload(_conv_strata_payload(method="fixed", strata_spec=spec)))
        assert res.stratified is not None
        self.assertTrue(res.stratified.strata[0].comparisons[0].significant)
        self.assertFalse(res.stratified.strata[1].comparisons[0].significant)
        inter = res.stratified.interactions[0]
        self.assertFalse(inter.omnibus_significant)
        self.assertFalse(inter.contrasts[0].significant)
        self.assertGreater(inter.contrasts[0].p_value or 0.0, 0.20)
        self.assertNotIn("subgroup_interaction_detected", res.risk_flags)

    def test_interaction_type_i_error_calibration_under_null(self) -> None:
        # 500 replicates under identical true lift (+1.5pp) across 2 strata with different baselines.
        rng = np.random.default_rng(2026)
        n = 2000
        reps = 500
        c1 = rng.binomial(n, 0.08, size=reps)
        t1 = rng.binomial(n, 0.095, size=reps)
        c2 = rng.binomial(n, 0.18, size=reps)
        t2 = rng.binomial(n, 0.195, size=reps)
        rejections = 0
        for i in range(reps):
            payload = _conv_strata_payload(
                method="fixed",
                strata_spec=[
                    ("a", n, int(c1[i]), n, int(t1[i])),
                    ("b", n, int(c2[i]), n, int(t2[i])),
                ],
            )
            res = analyze(parse_payload(payload))
            assert res.stratified is not None
            if res.stratified.interactions[0].contrasts[0].significant:
                rejections += 1
        fp_rate = rejections / reps
        self.assertGreaterEqual(fp_rate, 0.02)
        self.assertLessEqual(fp_rate, 0.085)

    def test_three_strata_and_multiplicity_corrections_abn(self) -> None:
        strata = [
            {
                "name": "us",
                "variants": [
                    {"name": "control", "visitors": 3000, "conversions": 300, "is_control": True},
                    {"name": "v1", "visitors": 3000, "conversions": 390, "is_control": False},
                    {"name": "v2", "visitors": 3000, "conversions": 310, "is_control": False},
                ],
            },
            {
                "name": "eu",
                "variants": [
                    {"name": "control", "visitors": 3000, "conversions": 300, "is_control": True},
                    {"name": "v1", "visitors": 3000, "conversions": 315, "is_control": False},
                    {"name": "v2", "visitors": 3000, "conversions": 312, "is_control": False},
                ],
            },
            {
                "name": "apac",
                "variants": [
                    {"name": "control", "visitors": 3000, "conversions": 300, "is_control": True},
                    {"name": "v1", "visitors": 3000, "conversions": 285, "is_control": False},
                    {"name": "v2", "visitors": 3000, "conversions": 308, "is_control": False},
                ],
            },
        ]
        pvals_by_corr: dict[str, list[float]] = {}
        for corr in ("none", "bh", "holm", "bonferroni"):
            res = analyze(
                parse_payload(
                    {
                        "experiment_name": "abn_3strata",
                        "method": "fixed",
                        "primary_metric": "conversion_rate",
                        "correction": corr,
                        "strata": strata,
                    }
                )
            )
            assert res.stratified is not None
            self.assertEqual(len(res.stratified.interactions), 2)
            v1_inter = res.stratified.interactions[0]
            self.assertEqual(v1_inter.treatment, "v1")
            self.assertEqual(v1_inter.omnibus_df, 2)
            self.assertEqual(len(v1_inter.contrasts), 3)
            pvals_by_corr[corr] = [c.p_value or 1.0 for c in v1_inter.contrasts]

        for i in range(3):
            self.assertLessEqual(pvals_by_corr["none"][i], pvals_by_corr["bh"][i] + 1e-12)
            self.assertLessEqual(pvals_by_corr["bh"][i], pvals_by_corr["holm"][i] + 1e-12)
            self.assertLessEqual(pvals_by_corr["holm"][i], pvals_by_corr["bonferroni"][i] + 1e-12)

        # Sequential with ebh and bonferroni across 3 strata.
        for corr in ("bonferroni", "holm", "bh", "ebh"):
            res_seq = analyze(
                parse_payload(
                    {
                        "experiment_name": "abn_3strata_seq",
                        "method": "sequential",
                        "primary_metric": "conversion_rate",
                        "correction": corr,
                        "strata": strata,
                    }
                )
            )
            assert res_seq.stratified is not None
            v1_seq = res_seq.stratified.interactions[0]
            self.assertIsNone(v1_seq.omnibus_q)
            self.assertEqual(len(v1_seq.contrasts), 3)
            for c in v1_seq.contrasts:
                self.assertIsNotNone(c.e_value)
                self.assertIsNotNone(c.e_threshold)
                self.assertIsNotNone(c.p_value)
                self.assertIsNotNone(c.sequential_tau)

    def test_sequential_interaction_power_and_sequential_tau(self) -> None:
        # 1. Conversion: 0.00 vs +0.06 lift at 10% base rate, n=5000/arm.
        conv_spec = [
            ("stratum_a", 5000, 500, 5000, 500),  # 10% -> 10% (0.00 lift)
            ("stratum_b", 5000, 500, 5000, 800),  # 10% -> 16% (+0.06 lift)
        ]
        res_conv = analyze(
            parse_payload(_conv_strata_payload(method="sequential", strata_spec=conv_spec))
        )
        assert res_conv.stratified is not None
        c_conv = res_conv.stratified.interactions[0].contrasts[0]
        self.assertTrue(c_conv.significant)
        self.assertGreater(c_conv.e_value or 0.0, 1000.0)
        # c_mean_ab = 0.10, t_mean_ab = 0.13 -> default tau = 0.05 * (0.10 + 0.13) = 0.0115
        self.assertAlmostEqual(c_conv.sequential_tau or 0.0, 0.0115, places=12)
        self.assertIn("subgroup_interaction_detected", res_conv.risk_flags)

        # Fixed and Bayesian interaction contrasts emit sequential_tau=None.
        for non_seq in ("fixed", "bayesian"):
            res_other = analyze(
                parse_payload(
                    _conv_strata_payload(method=non_seq, strata_spec=conv_spec, samples=5000)
                )
            )
            assert res_other.stratified is not None
            self.assertIsNone(res_other.stratified.interactions[0].contrasts[0].sequential_tau)

        # 2. ARPU: clear interaction detected by sequential mode.
        rng = np.random.default_rng(314)
        c1 = rng.normal(10.0, 4.0, size=600)
        t1 = rng.normal(13.0, 4.0, size=600)
        c2 = rng.normal(30.0, 5.0, size=600)
        t2 = rng.normal(30.0, 5.0, size=600)
        arpu_strata = []
        for s_name, c_arr, t_arr in (("low", c1, t1), ("high", c2, t2)):
            nc, sc, ssc = _arpu_stats(c_arr)
            nt, st, sst = _arpu_stats(t_arr)
            arpu_strata.append(
                {
                    "name": s_name,
                    "variants": [
                        {
                            "name": "control",
                            "visitors": nc,
                            "revenue_sum": sc,
                            "revenue_sum_squares": ssc,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": nt,
                            "revenue_sum": st,
                            "revenue_sum_squares": sst,
                            "is_control": False,
                        },
                    ],
                }
            )
        res_arpu = analyze(
            parse_payload(
                {
                    "experiment_name": "seq_arpu_inter",
                    "method": "sequential",
                    "primary_metric": "arpu",
                    "strata": arpu_strata,
                }
            )
        )
        assert res_arpu.stratified is not None
        c_arpu = res_arpu.stratified.interactions[0].contrasts[0]
        self.assertTrue(c_arpu.significant)
        self.assertGreater(c_arpu.sequential_tau or 0.0, 0.0)

        # 3. Ratio: clear interaction detected by sequential mode.
        def make_ratio_arm(mean_den: float, rate: float, n: int) -> dict[str, float | int]:
            den = rng.poisson(mean_den, size=n).astype(float) + 1.0
            num = rng.binomial(den.astype(int), rate).astype(float)
            return _ratio_stats(num, den)

        ratio_strata = [
            {
                "name": "s1",
                "variants": [
                    {"name": "control", "is_control": True, **make_ratio_arm(10, 0.10, 1000)},
                    {"name": "treatment", "is_control": False, **make_ratio_arm(10, 0.16, 1000)},
                ],
            },
            {
                "name": "s2",
                "variants": [
                    {"name": "control", "is_control": True, **make_ratio_arm(10, 0.10, 1000)},
                    {"name": "treatment", "is_control": False, **make_ratio_arm(10, 0.10, 1000)},
                ],
            },
        ]
        res_ratio = analyze(
            parse_payload(
                {
                    "experiment_name": "seq_ratio_inter",
                    "method": "sequential",
                    "primary_metric": "ratio",
                    "strata": ratio_strata,
                }
            )
        )
        assert res_ratio.stratified is not None
        c_ratio = res_ratio.stratified.interactions[0].contrasts[0]
        self.assertTrue(c_ratio.significant)
        self.assertGreater(c_ratio.sequential_tau or 0.0, 0.0)

    def test_combined_ratio_estimator_balanced_strata_matches_pooled_and_explicit_se(self) -> None:
        # Balanced strata (n_c = n_t within each stratum, 600 vs 400 across strata),
        # with starkly different denominators per visitor across strata (mean ~2 vs ~20).
        rng = np.random.default_rng(2025)
        c1_den = rng.poisson(2.0, size=600).astype(float) + 1.0
        c1_num = rng.binomial(c1_den.astype(int), 0.08).astype(float)
        t1_den = rng.poisson(2.0, size=600).astype(float) + 1.0
        t1_num = rng.binomial(t1_den.astype(int), 0.12).astype(float)

        c2_den = rng.poisson(20.0, size=400).astype(float) + 1.0
        c2_num = rng.binomial(c2_den.astype(int), 0.25).astype(float)
        t2_den = rng.poisson(20.0, size=400).astype(float) + 1.0
        t2_num = rng.binomial(t2_den.astype(int), 0.28).astype(float)

        strata = [
            {
                "name": "light_users",
                "variants": [
                    {"name": "control", "is_control": True, **_ratio_stats(c1_num, c1_den)},
                    {"name": "treatment", "is_control": False, **_ratio_stats(t1_num, t1_den)},
                ],
            },
            {
                "name": "heavy_users",
                "variants": [
                    {"name": "control", "is_control": True, **_ratio_stats(c2_num, c2_den)},
                    {"name": "treatment", "is_control": False, **_ratio_stats(t2_num, t2_den)},
                ],
            },
        ]

        for method in ("fixed", "sequential", "bayesian"):
            with self.subTest(method=method):
                payload: dict = {
                    "experiment_name": "combined_ratio_balanced",
                    "method": method,
                    "primary_metric": "ratio",
                    "strata": strata,
                }
                if method == "bayesian":
                    payload["samples"] = 10000
                    payload["random_seed"] = 17
                res = analyze(parse_payload(payload))
                assert res.stratified is not None
                pooled = res.comparisons[0]
                overall = res.stratified.overall[0]
                self.assertAlmostEqual(overall.control_rate, pooled.control_rate, places=12)
                self.assertAlmostEqual(overall.treatment_rate, pooled.treatment_rate, places=12)
                self.assertAlmostEqual(overall.absolute_lift, pooled.absolute_lift, places=12)
                self.assertAlmostEqual(
                    overall.relative_lift or 0.0, pooled.relative_lift or 0.0, places=12
                )

                if method == "fixed":
                    # Verify combined Delta-method SE explicitly against sample variances/covariances.
                    stratum_weights = [1200 / 2000, 800 / 2000]

                    def combined_var(
                        arms: list[tuple[np.ndarray, np.ndarray]],
                        wts: list[float],
                    ) -> tuple[float, float]:
                        x_bar = sum(
                            w * float(np.mean(x)) for w, (x, _) in zip(wts, arms, strict=True)
                        )
                        d_bar = sum(
                            w * float(np.mean(d)) for w, (_, d) in zip(wts, arms, strict=True)
                        )
                        r = x_bar / d_bar
                        var = 0.0
                        for w, (x, d) in zip(wts, arms, strict=True):
                            s2_x = float(np.var(x, ddof=1))
                            s2_d = float(np.var(d, ddof=1))
                            s_xd = float(np.cov(x, d, ddof=1)[0, 1])
                            spread = max(s2_x - 2.0 * r * s_xd + (r * r) * s2_d, 0.0)
                            var += (w * w / x.size) * spread / (d_bar * d_bar)
                        return r, var

                    rc, vc = combined_var([(c1_num, c1_den), (c2_num, c2_den)], stratum_weights)
                    rt, vt = combined_var([(t1_num, t1_den), (t2_num, t2_den)], stratum_weights)
                    se_exp = math.sqrt(vc + vt)
                    z_exp = (rt - rc) / se_exp
                    p_exp = float(2.0 * stats.norm.sf(abs(z_exp)))
                    z_crit = float(stats.norm.ppf(0.975))

                    self.assertAlmostEqual(overall.test_statistic or 0.0, z_exp, places=10)
                    self.assertAlmostEqual(overall.p_value or 0.0, p_exp, places=10)
                    self.assertAlmostEqual(
                        overall.ci_low or 0.0, (rt - rc) - z_crit * se_exp, places=10
                    )
                    self.assertAlmostEqual(
                        overall.ci_high or 0.0, (rt - rc) + z_crit * se_exp, places=10
                    )

    def test_bayesian_arpu_single_visitor_stratum_flags_insufficient_arpu_variance(self) -> None:
        # Pooled control has 51 visitors (>= 2), but stratum s1 control has only 1 visitor.
        payload = {
            "experiment_name": "bayes_arpu_single_visitor_stratum",
            "method": "bayesian",
            "primary_metric": "arpu",
            "samples": 5000,
            "random_seed": 7,
            "strata": [
                {
                    "name": "s1",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 1,
                            "revenue_sum": 10.0,
                            "revenue_sum_squares": 100.0,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 50,
                            "revenue_sum": 600.0,
                            "revenue_sum_squares": 8000.0,
                            "is_control": False,
                        },
                    ],
                },
                {
                    "name": "s2",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 50,
                            "revenue_sum": 500.0,
                            "revenue_sum_squares": 6000.0,
                            "is_control": True,
                        },
                        {
                            "name": "treatment",
                            "visitors": 50,
                            "revenue_sum": 550.0,
                            "revenue_sum_squares": 7000.0,
                            "is_control": False,
                        },
                    ],
                },
            ],
        }
        res = analyze(parse_payload(payload))
        assert res.stratified is not None
        self.assertIn("insufficient_arpu_variance", res.stratified.risk_flags)
        self.assertIn("insufficient_arpu_variance", res.risk_flags)
        self.assertEqual(res.risk_flags.count("insufficient_arpu_variance"), 1)


class StratifiedInputsValidationAndCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = CliRunner()

    def test_json_with_and_without_top_level_variants_match_and_mismatch_rejected(self) -> None:
        spec = [("a", 2000, 100, 2000, 130), ("b", 2000, 200, 2000, 210)]
        without_v = _conv_strata_payload(method="fixed", strata_spec=spec, include_variants=False)
        with_v = _conv_strata_payload(method="fixed", strata_spec=spec, include_variants=True)
        inp_a = parse_payload(without_v)
        inp_b = parse_payload(with_v)
        self.assertEqual(compute_input_hash(inp_a), compute_input_hash(inp_b))
        self.assertEqual(analyze(inp_a).to_dict(), analyze(inp_b).to_dict())

        # Mismatch between variants and strata raises ValueError.
        bad = _conv_strata_payload(method="fixed", strata_spec=spec, include_variants=True)
        bad["variants"][0]["conversions"] += 1
        with self.assertRaisesRegex(ValueError, "conversions"):
            analyze(parse_payload(bad))

    def test_validation_errors(self) -> None:
        # Fewer than 2 strata
        with self.assertRaisesRegex(ValueError, "at least 2"):
            analyze(
                parse_payload(_conv_strata_payload(strata_spec=[("only_one", 100, 10, 100, 12)]))
            )

        # Duplicate stratum name
        with self.assertRaisesRegex(ValueError, "Duplicate stratum"):
            analyze(
                parse_payload(
                    _conv_strata_payload(
                        strata_spec=[("dup", 100, 10, 100, 12), ("dup", 100, 15, 100, 18)]
                    )
                )
            )

        # Missing variant in one stratum
        bad_missing = _conv_strata_payload(
            strata_spec=[("a", 100, 10, 100, 12), ("b", 100, 15, 100, 18)]
        )
        bad_missing["strata"][1]["variants"] = [
            {"name": "control", "visitors": 100, "conversions": 15, "is_control": True},
            {"name": "other", "visitors": 100, "conversions": 18, "is_control": False},
        ]
        with self.assertRaisesRegex(ValueError, "unknown variant"):
            analyze(parse_payload(bad_missing))

        # CUPED + strata rejected
        bad_cuped = _conv_strata_payload(
            strata_spec=[("a", 100, 10, 100, 12), ("b", 100, 15, 100, 18)]
        )
        for v in bad_cuped["strata"][0]["variants"]:
            v["covariate_sum"] = 50.0
            v["covariate_sum_squares"] = 100.0
            v["outcome_covariate_sum"] = 5.0
        with self.assertRaisesRegex(ValueError, "CUPED"):
            analyze(parse_payload(bad_cuped))

    def test_csv_row_level_and_aggregated_and_columns_and_xlsx(self) -> None:
        # 1. Aggregated CSV with stratum first vs last
        agg_first = (
            "segment,variant,visitors,conversions\n"
            "mobile,control,2000,100\n"
            "mobile,treatment,2000,140\n"
            "desktop,control,2000,200\n"
            "desktop,treatment,2000,205\n"
        )
        agg_last = (
            "variant,visitors,conversions,segment\n"
            "control,2000,100,mobile\n"
            "treatment,2000,140,mobile\n"
            "control,2000,200,desktop\n"
            "treatment,2000,205,desktop\n"
        )
        r1 = self.runner.invoke(
            cli,
            ["analyze", "-", "--no-config", "--method", "fixed", "--stratum-column", "segment"],
            input=agg_first,
        )
        self.assertEqual(r1.exit_code, 0, r1.output)
        r2 = self.runner.invoke(
            cli,
            ["analyze", "-", "--no-config", "--method", "fixed", "--stratum-column", "4"],
            input=agg_last,
        )
        self.assertEqual(r2.exit_code, 0, r2.output)
        d1, d2 = json.loads(r1.stdout), json.loads(r2.stdout)
        self.assertEqual(d1["stratified"], d2["stratified"])

        # 2. Row-level CSV via --stratum-column and via --columns ...,stratum=...
        rows = ["variant,converted,segment,extra"]
        for seg, c_conv, t_conv in (("mobile", 10, 20), ("desktop", 30, 32)):
            for i in range(100):
                rows.append(f"control,{1 if i < c_conv else 0},{seg},x")
                rows.append(f"treatment,{1 if i < t_conv else 0},{seg},x")
        row_csv = "\n".join(rows) + "\n"

        r_col = self.runner.invoke(
            cli,
            [
                "analyze",
                "-",
                "--no-config",
                "--method",
                "fixed",
                "--columns",
                "variant=variant,outcome=converted,stratum=segment",
            ],
            input=row_csv,
        )
        self.assertEqual(r_col.exit_code, 0, r_col.output)
        d_col = json.loads(r_col.stdout)
        self.assertEqual([s["name"] for s in d_col["stratified"]["strata"]], ["mobile", "desktop"])
        self.assertAlmostEqual(d_col["stratified"]["overall"][0]["absolute_lift"], 0.06, places=10)

        # 3. Row-level ARPU CSV via --stratum-column by index
        arpu_rows = ["variant,revenue,segment"]
        for i in range(50):
            arpu_rows.append(f"control,{10.0 + (i % 5)},low")
            arpu_rows.append(f"treatment,{13.0 + (i % 5)},low")
            arpu_rows.append(f"control,{20.0 + (i % 5)},high")
            arpu_rows.append(f"treatment,{20.0 + (i % 5)},high")
        r_arpu = self.runner.invoke(
            cli,
            ["analyze", "-", "--no-config", "--method", "fixed", "--stratum-column", "3"],
            input="\n".join(arpu_rows) + "\n",
        )
        self.assertEqual(r_arpu.exit_code, 0, r_arpu.output)
        d_arpu = json.loads(r_arpu.stdout)
        self.assertAlmostEqual(d_arpu["stratified"]["overall"][0]["absolute_lift"], 1.5, places=10)
        self.assertTrue(d_arpu["stratified"]["interactions"][0]["contrasts"][0]["significant"])

        # 4. Row-level ratio CSV with --columns ...,stratum=...
        ratio_rows = ["arm,clicks,sessions,region"]
        for i in range(40):
            ratio_rows.append(f"control,{1 + (i % 2)},10,us")
            ratio_rows.append(f"treatment,{2 + (i % 2)},10,us")
            ratio_rows.append(f"control,{1 + (i % 2)},10,eu")
            ratio_rows.append(f"treatment,{1 + (i % 2)},10,eu")
        r_ratio = self.runner.invoke(
            cli,
            [
                "analyze",
                "-",
                "--no-config",
                "--method",
                "fixed",
                "--columns",
                "variant=arm,numerator=clicks,denominator=sessions,stratum=region",
            ],
            input="\n".join(ratio_rows) + "\n",
        )
        self.assertEqual(r_ratio.exit_code, 0, r_ratio.output)
        d_ratio = json.loads(r_ratio.stdout)
        self.assertEqual(d_ratio["analysis_settings"]["primary_metric"], "ratio")
        self.assertEqual(len(d_ratio["stratified"]["strata"]), 2)

        # 5. XLSX aggregated with --stratum-column
        with tempfile.TemporaryDirectory() as tmp:
            xlsx_path = Path(tmp) / "strat.xlsx"
            wb = Workbook()
            ws = wb.active
            assert ws is not None
            ws.append(["segment", "variant", "visitors", "conversions"])
            ws.append(["mobile", "control", 2000, 100])
            ws.append(["mobile", "treatment", 2000, 140])
            ws.append(["desktop", "control", 2000, 200])
            ws.append(["desktop", "treatment", 2000, 205])
            wb.save(xlsx_path)

            r_xlsx = self.runner.invoke(
                cli,
                [
                    "analyze",
                    str(xlsx_path),
                    "--no-config",
                    "--method",
                    "fixed",
                    "--stratum-column",
                    "segment",
                ],
            )
            self.assertEqual(r_xlsx.exit_code, 0, r_xlsx.output)
            self.assertEqual(json.loads(r_xlsx.stdout)["stratified"], d1["stratified"])

    def test_incompatible_cli_flags_and_blank_stratum_and_duplicate_pairs(self) -> None:
        agg_csv = (
            "segment,variant,visitors,conversions\n"
            "mobile,control,1000,50\n"
            "mobile,treatment,1000,60\n"
            "desktop,control,1000,100\n"
            "desktop,treatment,1000,105\n"
        )
        # --stratum-column with JSON rejected (exit 2)
        res_json = self.runner.invoke(
            cli,
            ["analyze", "-", "--no-config", "--stratum-column", "segment"],
            input=json.dumps(
                _conv_strata_payload(strata_spec=[("a", 100, 10, 100, 12), ("b", 100, 15, 100, 18)])
            ),
        )
        self.assertEqual(res_json.exit_code, 2, res_json.output)

        # Incompatible flags with --stratum-column (exit 2)
        with tempfile.TemporaryDirectory() as tmp:
            state_file = str(Path(tmp) / "exp.state.json")
            for extra in (
                ["--method", "sequential", "--state", state_file],
                ["--covariate-column", "pre"],
                ["--winsorize", "0.99"],
                ["--bootstrap-samples", "200"],
            ):
                res = self.runner.invoke(
                    cli,
                    ["analyze", "-", "--no-config", "--stratum-column", "segment", *extra],
                    input=agg_csv,
                )
                self.assertEqual(res.exit_code, 2, f"{extra}: {res.output}")

            # JSON strata + --state rejected (exit 2)
            res_state_json = self.runner.invoke(
                cli,
                ["analyze", "-", "--no-config", "--method", "sequential", "--state", state_file],
                input=json.dumps(
                    _conv_strata_payload(
                        method="sequential",
                        strata_spec=[("a", 100, 10, 100, 12), ("b", 100, 15, 100, 18)],
                    )
                ),
            )
            self.assertEqual(res_state_json.exit_code, 2, res_state_json.output)

        # Conflicting --stratum-column vs --columns stratum=
        res_conflict = self.runner.invoke(
            cli,
            [
                "analyze",
                "-",
                "--no-config",
                "--columns",
                "variant=variant,visitors=visitors,conversions=conversions,stratum=segment",
                "--stratum-column",
                "other",
            ],
            input=agg_csv,
        )
        self.assertEqual(res_conflict.exit_code, 2, res_conflict.output)

        # Blank stratum cell rejected (exit 1), including when stratum column is first (CSV & XLSX)
        blank_csv = (
            "variant,visitors,conversions,segment\n"
            "control,1000,50,mobile\n"
            "treatment,1000,60,\n"
            "control,1000,100,desktop\n"
            "treatment,1000,105,desktop\n"
        )
        res_blank = self.runner.invoke(
            cli,
            ["analyze", "-", "--no-config", "--method", "fixed", "--stratum-column", "segment"],
            input=blank_csv,
        )
        self.assertEqual(res_blank.exit_code, 1, res_blank.output)
        self.assertIn("Stratum column 'segment'", res_blank.output)

        blank_first_csv = (
            "segment,variant,visitors,conversions\n"
            "mobile,control,1000,50\n"
            ",treatment,1000,60\n"
            "desktop,control,1000,100\n"
            "desktop,treatment,1000,105\n"
        )
        res_blank_first = self.runner.invoke(
            cli,
            ["analyze", "-", "--no-config", "--method", "fixed", "--stratum-column", "segment"],
            input=blank_first_csv,
        )
        self.assertEqual(res_blank_first.exit_code, 1, res_blank_first.output)
        self.assertIn("Stratum column 'segment'", res_blank_first.output)
        self.assertNotIn("variant cell", res_blank_first.output)

        with tempfile.TemporaryDirectory() as tmp:
            xlsx_blank = Path(tmp) / "blank_stratum_first.xlsx"
            wb = Workbook()
            ws = wb.active
            assert ws is not None
            ws.append(["segment", "variant", "visitors", "conversions"])
            ws.append(["mobile", "control", 1000, 50])
            ws.append(["", "treatment", 1000, 60])
            ws.append(["desktop", "control", 1000, 100])
            ws.append(["desktop", "treatment", 1000, 105])
            wb.save(xlsx_blank)
            res_xlsx_blank = self.runner.invoke(
                cli,
                [
                    "analyze",
                    str(xlsx_blank),
                    "--no-config",
                    "--method",
                    "fixed",
                    "--stratum-column",
                    "segment",
                ],
            )
            self.assertEqual(res_xlsx_blank.exit_code, 1, res_xlsx_blank.output)
            self.assertIn("Stratum column 'segment'", res_xlsx_blank.output)
            self.assertNotIn("variant cell", res_xlsx_blank.output)

        # Duplicate (stratum, variant) pair with --columns aggregated rejected (exit 1)
        dup_csv = (
            "segment,variant,visitors,conversions\n"
            "mobile,control,500,25\n"
            "mobile,control,500,25\n"
            "mobile,treatment,1000,60\n"
            "desktop,control,1000,100\n"
            "desktop,treatment,1000,105\n"
        )
        res_dup = self.runner.invoke(
            cli,
            [
                "analyze",
                "-",
                "--no-config",
                "--columns",
                "stratum=segment,variant=variant,visitors=visitors,conversions=conversions",
            ],
            input=dup_csv,
        )
        self.assertEqual(res_dup.exit_code, 1, res_dup.output)

    def test_validate_only_surfaces_stratum_srm_and_report_renders(self) -> None:
        # Simpson-like imbalanced allocation -> pooled SRM passes, stratum SRM fails.
        payload = _conv_strata_payload(
            method="fixed",
            strata_spec=[("mobile", 1000, 40, 9000, 540), ("desktop", 9000, 1800, 1000, 220)],
        )
        val = self.runner.invoke(
            cli,
            ["analyze", "-", "--no-config", "--validate-only"],
            input=json.dumps(payload),
        )
        self.assertEqual(val.exit_code, 0, val.output)
        val_doc = json.loads(val.stdout)
        self.assertTrue(val_doc["valid"])
        self.assertTrue(val_doc["srm"]["passed"])
        self.assertIn("stratum_srm_detected", val_doc["risk_flags"])

        # Markdown report for all 3 methods includes Stratified Analysis sections.
        for method in ("fixed", "sequential", "bayesian"):
            res = analyze(
                parse_payload(
                    _conv_strata_payload(
                        method=method,
                        strata_spec=[
                            ("mobile", 2000, 100, 2000, 160),
                            ("desktop", 2000, 200, 2000, 205),
                        ],
                        samples=5000,
                    )
                )
            )
            md = build_markdown_report(res)
            self.assertIn("## Stratified Analysis", md)
            self.assertIn("### Stratum-Weighted Overall", md)
            self.assertIn("### Per-Stratum Summary", md)
            self.assertIn("### Subgroup Interaction Test & Contrasts", md)
            if method == "fixed":
                self.assertIn("Cochran's Q", md)
                self.assertIn("omnibus heterogeneity test above", md)
            elif method == "bayesian":
                self.assertIn("P(Lift B > Lift A)", md)
                self.assertNotIn("omnibus heterogeneity test above", md)
                self.assertIn("pairwise interaction contrasts", md)
            else:
                self.assertIn("Always-Valid CI", md)
                self.assertNotIn("omnibus heterogeneity test above", md)
                self.assertIn("pairwise interaction contrasts", md)

        # Unstratified report omits Stratified Analysis section.
        unstrat = analyze(
            parse_payload(
                {
                    "method": "fixed",
                    "variants": [
                        {
                            "name": "control",
                            "visitors": 1000,
                            "conversions": 50,
                            "is_control": True,
                        },
                        {"name": "v1", "visitors": 1000, "conversions": 60, "is_control": False},
                    ],
                }
            )
        )
        self.assertIsNone(unstrat.stratified)
        self.assertNotIn("## Stratified Analysis", build_markdown_report(unstrat))


def _zero_variance_stratum_payload(
    metric: str, method: str, *, extra_stratum: bool = False
) -> dict:
    """``web`` is an ordinary stratum; ``bot``'s lift has zero plug-in variance (#244)."""
    rng = np.random.default_rng(244)

    def arm(name: str, kind: str, shift: float = 0.0) -> dict:
        is_control = name == "control"
        if metric == "conversion_rate":
            if kind == "bot":
                return {"name": name, "visitors": 1, "conversions": 1 if is_control else 0}
            return {"name": name, "visitors": 5000, "conversions": 500 if is_control else 550}
        if kind == "bot":
            num = np.full(2, 5.0 if is_control else 0.0)
        else:
            num = rng.exponential(10.0 + shift + (0.0 if is_control else 0.5), size=400)
        if metric == "arpu":
            n, s, ss = _arpu_stats(num)
            return {"name": name, "visitors": n, "revenue_sum": s, "revenue_sum_squares": ss}
        den = np.ones(2) if kind == "bot" else rng.uniform(1.0, 3.0, size=400)
        return {"name": name, **_ratio_stats(num, den)}

    strata = [("web", "web", 0.0), ("bot", "bot", 0.0)]
    if extra_stratum:
        strata.append(("app", "web", 1.0))
    payload: dict = {
        "experiment_name": "zero_variance_stratum",
        "method": method,
        "primary_metric": metric,
        "strata": [
            {
                "name": name,
                "variants": [
                    {**arm("control", kind, shift), "is_control": True},
                    {**arm("treatment", kind, shift), "is_control": False},
                ],
            }
            for name, kind, shift in strata
        ],
    }
    if method == "bayesian":
        payload["samples"] = 4000
        payload["random_seed"] = 7
    return payload


class ZeroVarianceStratumContrastTests(unittest.TestCase):
    """A contrast against a stratum whose effect variance is zero is untested (#244)."""

    # Sequential and Bayesian conversion contrasts use smoothed SEs and Beta posteriors,
    # which never collapse to zero, so those contrasts stay tested.
    UNTESTED = [
        ("conversion_rate", "fixed"),
        ("arpu", "fixed"),
        ("arpu", "sequential"),
        ("arpu", "bayesian"),
        ("ratio", "fixed"),
        ("ratio", "sequential"),
        ("ratio", "bayesian"),
    ]

    def test_contrast_with_zero_variance_stratum_is_null_and_never_flags(self) -> None:
        for metric, method in self.UNTESTED:
            with self.subTest(metric=metric, method=method):
                res = analyze(parse_payload(_zero_variance_stratum_payload(metric, method)))
                assert res.stratified is not None
                inter = res.stratified.interactions[0]
                self.assertIsNone(inter.omnibus_q)
                (contrast,) = inter.contrasts
                self.assertEqual((contrast.stratum_a, contrast.stratum_b), ("web", "bot"))
                self.assertAlmostEqual(contrast.contrast, contrast.lift_b - contrast.lift_a)
                for field in (
                    "se",
                    "p_value",
                    "raw_p_value",
                    "test_statistic",
                    "degrees_of_freedom",
                    "e_value",
                    "e_threshold",
                    "significant",
                    "probability_positive",
                    "ci_low",
                    "ci_high",
                ):
                    self.assertIsNone(getattr(contrast, field), field)
                self.assertIn("'bot'", contrast.null_reason or "")
                self.assertNotIn("subgroup_interaction_detected", res.risk_flags)
                self.assertNotIn("subgroup_interaction_detected", res.stratified.risk_flags)

    def test_smoothed_conversion_contrasts_stay_tested(self) -> None:
        for method in ("sequential", "bayesian"):
            with self.subTest(method=method):
                payload = _zero_variance_stratum_payload("conversion_rate", method)
                res = analyze(parse_payload(payload))
                assert res.stratified is not None
                (contrast,) = res.stratified.interactions[0].contrasts
                self.assertIsNone(contrast.null_reason)
                self.assertIsNotNone(contrast.ci_low)
                self.assertNotIn("subgroup_interaction_detected", res.risk_flags)

    def test_estimable_pairs_are_still_tested_and_corrected_among_themselves(self) -> None:
        for metric, method in self.UNTESTED:
            with self.subTest(metric=metric, method=method):
                payload = _zero_variance_stratum_payload(metric, method, extra_stratum=True)
                if method != "bayesian":
                    payload["correction"] = "bonferroni"
                res = analyze(parse_payload(payload))
                assert res.stratified is not None
                by_pair = {
                    (c.stratum_a, c.stratum_b): c for c in res.stratified.interactions[0].contrasts
                }
                self.assertIsNotNone(by_pair["web", "bot"].null_reason)
                self.assertIsNotNone(by_pair["bot", "app"].null_reason)
                tested = by_pair["web", "app"]
                self.assertIsNone(tested.null_reason)
                self.assertIsNotNone(tested.ci_low)
                if method != "bayesian":
                    # One tested pair: Bonferroni over one contrast leaves its p-value alone.
                    assert tested.p_value is not None and tested.raw_p_value is not None
                    self.assertAlmostEqual(tested.p_value, tested.raw_p_value)

    def test_bayesian_arpu_contrast_with_proper_prior_stays_tested(self) -> None:
        # Constant arms have zero sample variance, but a proper NIG prior keeps the posterior
        # of each mean spread out, so the contrast is a valid posterior summary.
        prior = {"mu0": 0.0, "kappa0": 1.0, "alpha0": 2.0, "beta0": 1.0}

        def arm(name: str, value: float) -> dict:
            return {
                "name": name,
                "visitors": 100,
                "revenue_sum": 100 * value,
                "revenue_sum_squares": 100 * value * value,
                "is_control": name == "control",
            }

        def posterior_var(value: float) -> float:
            n = 100
            kappa_n = prior["kappa0"] + n
            alpha_n = prior["alpha0"] + n / 2
            beta_n = prior["beta0"] + prior["kappa0"] * n * (value - prior["mu0"]) ** 2 / (
                2 * kappa_n
            )
            return beta_n / (kappa_n * (alpha_n - 1))

        values = {"a": (5.0, 6.0), "b": (5.0, 8.0)}
        payload = {
            "experiment_name": "nig_constant_strata",
            "method": "bayesian",
            "primary_metric": "arpu",
            "samples": 200_000,
            "random_seed": 7,
            "priors": {"nig": prior},
            "strata": [
                {"name": name, "variants": [arm("control", c), arm("treatment", t)]}
                for name, (c, t) in values.items()
            ],
        }
        res = analyze(parse_payload(payload))
        assert res.stratified is not None
        (contrast,) = res.stratified.interactions[0].contrasts
        expected_sd = math.sqrt(sum(posterior_var(v) for pair in values.values() for v in pair))
        self.assertAlmostEqual(expected_sd, 0.123258536, places=8)
        self.assertIsNone(contrast.null_reason)
        self.assertAlmostEqual(contrast.contrast, 2.0)
        assert contrast.se is not None
        assert contrast.ci_low is not None and contrast.ci_high is not None
        self.assertAlmostEqual(contrast.se, expected_sd, delta=0.002)
        # The posterior mean shrinks the observed contrast of 2 by n / kappa_n = 100 / 101.
        posterior_mean = 2.0 * 100 / 101
        self.assertAlmostEqual(contrast.ci_low, posterior_mean - 1.96 * expected_sd, delta=0.01)
        self.assertAlmostEqual(contrast.ci_high, posterior_mean + 1.96 * expected_sd, delta=0.01)
        self.assertEqual(contrast.probability_positive, 1.0)
        self.assertIn("subgroup_interaction_detected", res.risk_flags)

    def test_cli_issue_repro_reports_untested_contrast(self) -> None:
        csv_text = (
            "variant,visitors,conversions,segment\n"
            "control,5000,500,web\ntreatment,5000,550,web\n"
            "control,1,1,bot\ntreatment,1,0,bot\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "strata.csv"
            path.write_text(csv_text)
            result = CliRunner().invoke(
                cli, ["analyze", str(path), "--method", "fixed", "--stratum-column", "segment"]
            )
        self.assertEqual(result.exit_code, 0, result.output)
        out = json.loads(result.stdout)
        self.assertNotIn("subgroup_interaction_detected", out["risk_flags"])
        (contrast,) = out["stratified"]["interactions"][0]["contrasts"]
        self.assertIsNone(contrast["p_value"])
        self.assertIsNone(contrast["significant"])
        self.assertIn("'bot'", contrast["null_reason"])


if __name__ == "__main__":
    unittest.main()

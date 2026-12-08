import unittest

import numpy as np
import pytest

from ablift.engine import msprt_statistic, two_proportion_test
from ablift.planning import (
    bayesian_duration_arpu,
    bayesian_duration_conversion,
    fixed_horizon_duration_conversion,
    sequential_duration_conversion,
)


class PlanningTests(unittest.TestCase):
    def test_fixed_horizon_days_follow_per_arm_traffic(self):
        # 154,304 = ceil(statsmodels samplesize_proportions_2indep_onetail); see test_stats_reference.py.
        plan = fixed_horizon_duration_conversion(0.04, 0.05, 50000)
        assert plan.n_per_variant is not None and plan.estimated_days is not None
        self.assertEqual(plan.n_per_variant, 154_304)
        self.assertAlmostEqual(plan.estimated_days, plan.n_per_variant / 25000)

    def test_bonferroni_increases_sample_size(self):
        two = fixed_horizon_duration_conversion(0.04, 0.05, 50000, n_variants=2)
        three = fixed_horizon_duration_conversion(0.04, 0.05, 50000, n_variants=3)
        assert three.n_per_variant is not None and two.n_per_variant is not None
        self.assertGreater(three.n_per_variant, two.n_per_variant)
        self.assertAlmostEqual(three.diagnostics["alpha_per_comparison"], 0.025)

    def test_sequential_plan_achieves_target_power(self):
        baseline, mde, power = 0.05, 0.2, 0.8
        plan = sequential_duration_conversion(baseline, mde, 10000, power=power)
        n = plan.n_per_variant
        assert n is not None
        tau = plan.assumptions["sequential_tau"]
        rng = np.random.default_rng(1)
        sims = 2000
        c = rng.binomial(n, baseline, size=sims)
        t = rng.binomial(n, baseline * (1 + mde), size=sims)
        hits = 0
        for ci, ti in zip(c, t, strict=True):
            _, _, se = two_proportion_test(int(ci), n, int(ti), n)
            hits += msprt_statistic(ti / n - ci / n, se, tau) >= 20
        # Seeded; Monte Carlo SE = sqrt(0.8 * 0.2 / 2000) ~= 0.009, so 0.04 is ~4.5 SE.
        self.assertAlmostEqual(hits / sims, power, delta=0.04)
        self.assertGreater(n, plan.diagnostics["fixed_horizon_n_per_variant"])

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            sequential_duration_conversion(1.5, 0.05, 1000)
        with self.assertRaises(ValueError):
            fixed_horizon_duration_conversion(0.04, 0.0, 1000)
        with self.assertRaises(ValueError):
            fixed_horizon_duration_conversion(0.04, 0.05, 1000, n_variants=1)

    def test_bayesian_duration_returns_selection_or_none(self):
        plan = bayesian_duration_conversion(
            baseline_rate=0.04,
            relative_mde=0.08,
            daily_total_traffic=60000,
            n_variants=2,
            max_days=30,
            sims=120,
            posterior_draws=800,
        )
        # The first day reaching 80% assurance at 30k users/arm/day is day 2 (seeded).
        self.assertEqual(plan.estimated_days, 2.0)
        self.assertEqual(plan.n_per_variant, 60_000)
        self.assertEqual(plan.n_total, 120_000)
        self.assertGreaterEqual(plan.diagnostics["assurance_at_selected_day"], 0.8)
        # Day 1 alone does not reach the target, so day 2 really is the first qualifying day.
        one_day = bayesian_duration_conversion(
            baseline_rate=0.04,
            relative_mde=0.08,
            daily_total_traffic=60000,
            max_days=1,
            sims=120,
            posterior_draws=800,
        )
        self.assertIsNone(one_day.estimated_days)
        self.assertIsNone(one_day.diagnostics["assurance_at_selected_day"])
        self.assertIsNone(one_day.diagnostics["assurance_mc_se"])
        self.assertIsNone(one_day.diagnostics["assurance_sims_at_selected_day"])

    def test_bayesian_duration_reports_monte_carlo_error_of_selected_day(self):
        plan = bayesian_duration_conversion(0.04, 0.08, 60000, max_days=30, sims=120)
        d = plan.diagnostics
        a, n = d["assurance_at_selected_day"], d["assurance_sims_at_selected_day"]
        self.assertGreaterEqual(n, 120)
        self.assertAlmostEqual(d["assurance_mc_se"], (a * (1 - a) / n) ** 0.5)


@pytest.mark.slow
def test_bayesian_duration_does_not_stop_on_a_day_under_target():
    # Issue #286: at 120,000 per arm (day 4) an independent Beta-posterior reference puts the
    # true assurance at 0.7955 (95% MC interval [0.7947, 0.7963]), under the 0.8 target. With
    # 300 sims the search used to stop there and report 0.803.
    plan = bayesian_duration_conversion(0.04, 0.05, 60000)
    d = plan.diagnostics
    assert plan.estimated_days == 5.0
    assert d["assurance_at_selected_day"] - 3 * d["assurance_mc_se"] >= 0.8

    def test_bayesian_simulation_size_over_the_memory_limit_is_refused(self):
        for plan in (
            lambda: bayesian_duration_conversion(0.05, 0.1, 1000, sims=10_001),
            lambda: bayesian_duration_arpu(50.0, 0.05, 1000, baseline_sd=20.0, sims=10_001),
        ):
            with self.assertRaisesRegex(ValueError, r"20,002,000 .* limit of 20,000,000"):
                plan()


if __name__ == "__main__":
    unittest.main()

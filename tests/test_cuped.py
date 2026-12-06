from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.connectors import UsageOptionError, build_payload_from_rows
from ablift.engine import analyze, parse_payload
from ablift.reporting import build_markdown_report
from ablift.schemas import get_schema
from ablift.stats import CupedSums, compute_cuped_adjustment, validate_cuped_aggregates


def bayes_only(method, **settings):
    """Posterior-sampling settings are only accepted (and only used) for bayesian runs."""
    return settings if method == "bayesian" else {}


def _sums(name: str, is_control: bool, y: np.ndarray, x: np.ndarray) -> CupedSums:
    return CupedSums(
        name,
        is_control,
        int(y.size),
        float(y.sum()),
        float((y * y).sum()),
        float(x.sum()),
        float((x * x).sum()),
        float((y * x).sum()),
    )


def _arm_aggregates_arpu(
    name: str,
    is_control: bool,
    y: np.ndarray,
    x: np.ndarray | None = None,
) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "name": name,
        "is_control": is_control,
        "visitors": int(y.size),
        "conversions": int(np.sum(y > 0.0)),
        "revenue_sum": float(np.sum(y)),
        "revenue_sum_squares": float(np.sum(y * y)),
    }
    if x is not None:
        obj["covariate_sum"] = float(np.sum(x))
        obj["covariate_sum_squares"] = float(np.sum(x * x))
        obj["outcome_covariate_sum"] = float(np.sum(y * x))
    return obj


def _arm_aggregates_conversion(
    name: str,
    is_control: bool,
    y: np.ndarray,
    x: np.ndarray | None = None,
) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "name": name,
        "is_control": is_control,
        "visitors": int(y.size),
        "conversions": int(np.sum(y > 0.5)),
    }
    if x is not None:
        obj["covariate_sum"] = float(np.sum(x))
        obj["covariate_sum_squares"] = float(np.sum(x * x))
        obj["outcome_covariate_sum"] = float(np.sum(y * x))
    return obj


class TestCupedMathAndValidation:
    def test_per_arm_theta_matches_exact_formula_and_is_shift_invariant(self) -> None:
        rng = np.random.default_rng(101)
        n = 500
        x_c = rng.normal(10.0, 3.0, size=n)
        x_t = rng.normal(10.1, 3.0, size=n)
        y_c = 2.0 * x_c + rng.normal(0.0, 2.0, size=n)
        y_t = 2.0 * x_t + 1.5 + rng.normal(0.0, 2.0, size=n)

        arms_1, diag_1 = compute_cuped_adjustment(
            [
                _sums("control", True, y_c, x_c),
                _sums("treatment", False, y_t, x_t),
            ]
        )

        # Exact manual within-arm theta of each arm; `theta` reports the control's.
        def slope(x: np.ndarray, y: np.ndarray) -> float:
            return float(np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2))

        assert math.isclose(diag_1["theta_by_arm"]["control"], slope(x_c, y_c), rel_tol=1e-12)
        assert math.isclose(diag_1["theta_by_arm"]["treatment"], slope(x_t, y_t), rel_tol=1e-12)
        assert diag_1["theta"] == diag_1["theta_by_arm"]["control"]
        assert diag_1["r_squared"] > 0.85
        # The realised fall in the variance of the difference, not the within-arm R^2.
        unadjusted = float(np.var(y_c, ddof=1) / n + np.var(y_t, ddof=1) / n)
        adjusted = arms_1["control"].var / n + arms_1["treatment"].var / n
        assert math.isclose(
            diag_1["variance_reduction_pct"], 100.0 * (1.0 - adjusted / unadjusted), rel_tol=1e-9
        )

        # Adding a huge constant shift to treatment Y must NOT alter theta or adjusted variances
        y_t_shifted = y_t + 50.0
        arms_2, diag_2 = compute_cuped_adjustment(
            [
                _sums("control", True, y_c, x_c),
                _sums("treatment", False, y_t_shifted, x_t),
            ]
        )
        assert diag_2["theta_by_arm"] == pytest.approx(diag_1["theta_by_arm"], rel=1e-10)
        assert math.isclose(arms_2["treatment"].mean - arms_1["treatment"].mean, 50.0, abs_tol=1e-9)
        assert math.isclose(arms_2["treatment"].var, arms_1["treatment"].var, rel_tol=1e-9)

    def test_zero_variance_covariate_degrades_gracefully(self) -> None:
        n = 100
        x_c = np.full(n, 5.0)
        x_t = np.full(n, 5.0)
        rng = np.random.default_rng(7)
        y_c = rng.normal(10.0, 2.0, size=n)
        y_t = rng.normal(11.0, 2.0, size=n)

        arms, diag = compute_cuped_adjustment(
            [
                _sums("control", True, y_c, x_c),
                _sums("treatment", False, y_t, x_t),
            ]
        )
        assert diag["theta"] == 0.0
        assert diag["r_squared"] == 0.0
        assert diag["variance_reduction_pct"] == 0.0
        assert diag["covariate_imbalanced"] is False
        assert math.isclose(arms["control"].mean, float(np.mean(y_c)), rel_tol=1e-12)
        assert math.isclose(arms["control"].var, float(np.var(y_c, ddof=1)), rel_tol=1e-12)

    def test_constant_covariate_at_large_n_ignores_summation_noise(self) -> None:
        """Issue #103: sequential summation of a constant covariate at n=1e6 leaves ~6e4*eps*X
        noise in s_xx, which must not produce a bogus non-zero theta."""
        n = 1_000_000
        x_val = 0.3
        x_sum = 0.0
        x_sum_sq = 0.0
        for _ in range(n):
            x_sum += x_val
            x_sum_sq += x_val * x_val
        s_xx_arm = x_sum_sq - (x_sum * x_sum) / n
        # Confirm this genuinely triggers the old fixed 64-ulp threshold.
        assert s_xx_arm > 64 * sys.float_info.epsilon * x_sum_sq

        rng = np.random.default_rng(7)
        y_c = rng.normal(10.0, 2.0, size=n)
        y_t = rng.normal(10.5, 2.0, size=n)
        arms, diag = compute_cuped_adjustment(
            [
                CupedSums(
                    "control",
                    True,
                    n,
                    float(y_c.sum()),
                    float((y_c * y_c).sum()),
                    x_sum,
                    x_sum_sq,
                    float((y_c * x_val).sum()),
                ),
                CupedSums(
                    "treatment",
                    False,
                    n,
                    float(y_t.sum()),
                    float((y_t * y_t).sum()),
                    x_sum,
                    x_sum_sq,
                    float((y_t * x_val).sum()),
                ),
            ]
        )
        assert diag["theta"] == 0.0
        assert diag["r_squared"] == 0.0
        assert diag["variance_reduction_pct"] == 0.0
        assert math.isclose(arms["control"].mean, float(y_c.mean()), rel_tol=1e-12)
        assert math.isclose(arms["treatment"].mean, float(y_t.mean()), rel_tol=1e-12)

    def test_constant_outcome_at_large_n_ignores_summation_noise(self) -> None:
        """Issue #103: sequential summation of a constant outcome at n=1e6 leaves rounding noise
        in s_yy, which must not report non-zero theta, R^2, or variance reduction."""
        n = 1_000_000
        y_val = 0.3
        y_sum = 0.0
        y_sum_sq = 0.0
        for _ in range(n):
            y_sum += y_val
            y_sum_sq += y_val * y_val
        s_yy_arm = y_sum_sq - (y_sum * y_sum) / n
        assert s_yy_arm > 64 * sys.float_info.epsilon * y_sum_sq

        # Variable covariate with small spread and sequential-noise-sized cross-product.
        x_mean = 10.0
        x_var = 1e-4
        x_sum = n * x_mean
        x_sum_sq = (n - 1) * x_var + n * x_mean * x_mean
        # Cross product consistent with constant y_val up to summation rounding.
        xy_sum = y_sum * x_mean + 1e-7
        arms, diag = compute_cuped_adjustment(
            [
                CupedSums("control", True, n, y_sum, y_sum_sq, x_sum, x_sum_sq, xy_sum),
                CupedSums("treatment", False, n, y_sum, y_sum_sq, x_sum, x_sum_sq, xy_sum),
            ]
        )
        assert diag["theta"] == 0.0
        assert diag["r_squared"] == 0.0
        assert diag["variance_reduction_pct"] == 0.0
        assert math.isclose(arms["control"].mean, y_sum / n, rel_tol=1e-12)

    @pytest.mark.parametrize("scale_x", [1e-9, 1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9])
    @pytest.mark.parametrize("scale_y", [1e-6, 1.0, 1e6])
    def test_large_n_zero_variance_threshold_is_unit_invariant(
        self, scale_x: float, scale_y: float
    ) -> None:
        """Issue #103: constant-covariate noise below the n-scaled bound gives theta=0 in any unit."""
        n = 1_000_000
        eps = sys.float_info.epsilon
        # Inject 6e4 * eps relative rounding noise (typical sequential sum at n=1e6) in s_xx.
        x_mean = 0.3 * scale_x
        x_sum = n * x_mean
        x_sum_sq = (x_sum * x_sum) / n * (1.0 + 6e4 * eps)
        y_mean_c, y_mean_t = 10.0 * scale_y, 10.5 * scale_y
        y_var = (2.0 * scale_y) ** 2
        y_sum_c, y_sum_t = n * y_mean_c, n * y_mean_t
        y_ss_c = (n - 1) * y_var + n * y_mean_c**2
        y_ss_t = (n - 1) * y_var + n * y_mean_t**2
        # Cross-product within Cauchy-Schwarz of the noise s_xx and real s_yy.
        s_xx = max(x_sum_sq - (x_sum * x_sum) / n, 0.0)
        xy_noise = 0.5 * math.sqrt(s_xx) * math.sqrt((n - 1) * y_var)
        arms, diag = compute_cuped_adjustment(
            [
                CupedSums(
                    "control",
                    True,
                    n,
                    y_sum_c,
                    y_ss_c,
                    x_sum,
                    x_sum_sq,
                    (y_sum_c * x_sum) / n + xy_noise,
                ),
                CupedSums(
                    "treatment",
                    False,
                    n,
                    y_sum_t,
                    y_ss_t,
                    x_sum,
                    x_sum_sq,
                    (y_sum_t * x_sum) / n + xy_noise,
                ),
            ]
        )
        assert diag["theta"] == 0.0
        assert diag["r_squared"] == 0.0
        assert diag["variance_reduction_pct"] == 0.0
        assert math.isclose(arms["control"].mean, y_mean_c, rel_tol=1e-12)
        assert math.isclose(arms["treatment"].mean, y_mean_t, rel_tol=1e-12)

    def test_real_small_covariate_variance_at_large_n_still_adjusts(self) -> None:
        """A genuinely variable covariate with small spread at n=1e6 must still reduce variance."""
        n = 1_000_000
        x_mean, x_sd = 1.0, 1e-3  # s_xx / x_sum_sq ~ 1e-6 >> tol = 1e-9
        y_mean_c, y_mean_t, y_sd, rho = 2.0, 2.01, 1.0, 0.8
        entries = [
            CupedSums(
                name,
                is_ctrl,
                n,
                n * y_m,
                (n - 1) * y_sd**2 + n * y_m**2,
                n * x_mean,
                (n - 1) * x_sd**2 + n * x_mean**2,
                (n - 1) * rho * y_sd * x_sd + n * y_m * x_mean,
            )
            for name, is_ctrl, y_m in (("control", True, y_mean_c), ("treatment", False, y_mean_t))
        ]
        _, diag = compute_cuped_adjustment(entries)
        assert math.isclose(diag["theta"], rho * y_sd / x_sd, rel_tol=1e-6)
        assert math.isclose(diag["r_squared"], rho**2, rel_tol=1e-6)
        assert math.isclose(diag["variance_reduction_pct"], 100.0 * rho**2, rel_tol=1e-6)

    @pytest.mark.parametrize(
        ("n", "x_mean", "x_sd"),
        [
            (200, 1000.0, 0.01),  # s_xx / sum(x^2) ~ 1e-10 < 1e-9 consistency floor
            (100_000, 1000.0, 0.01),
            (5_000, 1.7e9, 3e4),  # Unix timestamp scale: s_xx / sum(x^2) ~ 3e-10 < 1e-9
        ],
    )
    def test_real_small_spread_below_consistency_floor_still_adjusts(
        self, n: int, x_mean: float, x_sd: float
    ) -> None:
        """Issue #103: zero-variance detection uses the floor-free float64 rounding bound, so
        real covariates with s_xx / sum(x^2) < 1e-9 (e.g. timestamps or large-offset baselines)
        still apply CUPED instead of dropping theta to 0."""
        rng = np.random.default_rng(103)
        x_c = rng.normal(x_mean, x_sd, size=n)
        x_t = rng.normal(x_mean, x_sd, size=n)
        slope = 10.0 / x_sd
        y_c = slope * (x_c - x_mean) + 50.0 + rng.normal(0.0, 1.0, size=n)
        y_t = slope * (x_t - x_mean) + 51.0 + rng.normal(0.0, 1.0, size=n)
        entries = [
            _sums("control", True, y_c, x_c),
            _sums("treatment", False, y_t, x_t),
        ]
        _, diag = compute_cuped_adjustment(entries)
        assert math.isclose(diag["theta"], slope, rel_tol=0.05)
        assert diag["r_squared"] > 0.95
        assert diag["variance_reduction_pct"] > 95.0

    def test_validate_cuped_aggregates_rejects_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="at least 2 visitors"):
            validate_cuped_aggregates(1, 1.0, 1.0, 1.0, 1.0, 1.0)

        with pytest.raises(ValueError, match="finite number"):
            validate_cuped_aggregates(10, 10.0, 20.0, float("nan"), 10.0, 10.0)

        with pytest.raises(ValueError, match="covariate_sum_squares"):
            validate_cuped_aggregates(10, 10.0, 20.0, 10.0, 5.0, 10.0)

        with pytest.raises(ValueError, match="outcome sum of squares"):
            validate_cuped_aggregates(10, 10.0, 5.0, 10.0, 20.0, 10.0)

        with pytest.raises(ValueError, match="Cauchy-Schwarz"):
            # s_yy = 10, s_xx = 10, so |s_xy| <= 10; xy_sum=100 gives s_xy = 90
            validate_cuped_aggregates(10, 10.0, 20.0, 10.0, 20.0, 100.0)


class TestCupedStatisticalProperties:
    def test_lifts_match_ols_ancova_for_every_method(self) -> None:
        """Independent reference: CUPED lifts equal the arm coefficients of the interacted OLS
        ``Y ~ arm * (X - X_bar)`` (Lin 2013), and ``theta`` the control's slope."""
        rng = np.random.default_rng(3)
        xs = [rng.normal(50.0, 15.0, size=n) for n in (800, 900, 700)]
        ys = [
            0.8 * x + rng.normal(0.0, 8.0, size=x.size) + d
            for x, d in zip(xs, (0.0, 1.5, -0.5), strict=True)
        ]
        arm = np.repeat([0, 1, 2], [x.size for x in xs])
        x_c = np.concatenate(xs) - np.concatenate(xs).mean()
        b, c = (arm == 1).astype(float), (arm == 2).astype(float)
        design = np.column_stack([np.ones(arm.size), b, c, x_c, b * x_c, c * x_c])
        ols = np.linalg.lstsq(design, np.concatenate(ys), rcond=None)[0]
        variants = [
            _arm_aggregates_arpu(name, i == 0, y, x)
            for i, (name, y, x) in enumerate(zip(("a", "b", "c"), ys, xs, strict=True))
        ]
        for method in ("fixed", "sequential", "bayesian"):
            res = analyze(
                parse_payload({"method": method, "primary_metric": "arpu", "variants": variants})
            )
            lifts = [c.absolute_lift for c in res.comparisons]
            np.testing.assert_allclose(lifts, ols[1:3], rtol=1e-9, err_msg=method)
            theta = res.analysis_settings.input_interpretation["cuped"]["theta"]
            assert math.isclose(theta, ols[3], rel_tol=1e-9)

    def test_sequential_type_i_error_controlled_under_repeated_looks(self) -> None:
        rng = np.random.default_rng(7)
        trials, looks = 200, np.linspace(200, 2000, 10).astype(int)
        false_positives = 0
        for _ in range(trials):
            x = rng.normal(50.0, 15.0, size=(2, looks[-1]))
            y = 0.8 * x + rng.normal(0.0, 8.0, size=x.shape)
            for k in looks:
                res = analyze(
                    parse_payload(
                        {
                            "method": "sequential",
                            "primary_metric": "arpu",
                            "variants": [
                                _arm_aggregates_arpu("control", True, y[0, :k], x[0, :k]),
                                _arm_aggregates_arpu("treatment", False, y[1, :k], x[1, :k]),
                            ],
                        }
                    )
                )
                if res.comparisons[0].significant:
                    false_positives += 1
                    break
        # alpha = 0.05 and mSPRT is always-valid, so peeking 10 times must not inflate it.
        # Seeded, so deterministic; a naive z-test peeking 10 times would sit near 0.15-0.20.
        assert false_positives / trials <= 0.05

    def test_type_i_error_preserved_under_null_arpu_and_conversion(self) -> None:
        rng = np.random.default_rng(2025)
        n_trials = 300
        n_per_arm = 400
        false_positives_arpu = 0
        false_positives_cr = 0

        for _ in range(n_trials):
            x_c = rng.normal(50.0, 15.0, size=n_per_arm)
            x_t = rng.normal(50.0, 15.0, size=n_per_arm)
            y_c = 0.8 * x_c + rng.normal(0.0, 8.0, size=n_per_arm)
            y_t = 0.8 * x_t + rng.normal(0.0, 8.0, size=n_per_arm)
            res_arpu = analyze(
                parse_payload(
                    {
                        "experiment_name": "null_arpu",
                        "method": "fixed",
                        "primary_metric": "arpu",
                        "alpha": 0.05,
                        "variants": [
                            _arm_aggregates_arpu("control", True, y_c, x_c),
                            _arm_aggregates_arpu("treatment", False, y_t, x_t),
                        ],
                    }
                )
            )
            if res_arpu.comparisons[0].significant:
                false_positives_arpu += 1

            # Correlated binary outcome via latent threshold on X
            xb_c = rng.normal(0.0, 1.0, size=n_per_arm)
            xb_t = rng.normal(0.0, 1.0, size=n_per_arm)
            yb_c = (0.8 * xb_c + rng.normal(0.0, 0.6, size=n_per_arm) > 0.5).astype(float)
            yb_t = (0.8 * xb_t + rng.normal(0.0, 0.6, size=n_per_arm) > 0.5).astype(float)
            res_cr = analyze(
                parse_payload(
                    {
                        "experiment_name": "null_cr",
                        "method": "fixed",
                        "primary_metric": "conversion_rate",
                        "alpha": 0.05,
                        "variants": [
                            _arm_aggregates_conversion("control", True, yb_c, xb_c),
                            _arm_aggregates_conversion("treatment", False, yb_t, xb_t),
                        ],
                    }
                )
            )
            if res_cr.comparisons[0].significant:
                false_positives_cr += 1

        fpr_arpu = false_positives_arpu / n_trials
        fpr_cr = false_positives_cr / n_trials
        assert 0.01 <= fpr_arpu <= 0.09, f"Unexpected ARPU Type I error: {fpr_arpu}"
        assert 0.01 <= fpr_cr <= 0.09, f"Unexpected CR Type I error: {fpr_cr}"

    def test_cuped_narrows_ci_and_boosts_power_under_alternative(self) -> None:
        rng = np.random.default_rng(42)
        n_per_arm = 1000
        x_c = rng.normal(100.0, 30.0, size=n_per_arm)
        x_t = rng.normal(100.0, 30.0, size=n_per_arm)
        # r ~ 0.90 => variance reduction ~ 81%, CI width shrinks by ~55%
        y_c = 1.0 * x_c + rng.normal(0.0, 14.0, size=n_per_arm)
        y_t = 1.0 * x_t + 2.5 + rng.normal(0.0, 14.0, size=n_per_arm)

        raw = analyze(
            parse_payload(
                {
                    "experiment_name": "raw_vs_cuped",
                    "method": "fixed",
                    "primary_metric": "arpu",
                    "variants": [
                        _arm_aggregates_arpu("control", True, y_c),
                        _arm_aggregates_arpu("treatment", False, y_t),
                    ],
                }
            )
        )
        cuped = analyze(
            parse_payload(
                {
                    "experiment_name": "raw_vs_cuped",
                    "method": "fixed",
                    "primary_metric": "arpu",
                    "variants": [
                        _arm_aggregates_arpu("control", True, y_c, x_c),
                        _arm_aggregates_arpu("treatment", False, y_t, x_t),
                    ],
                }
            )
        )

        raw_c = raw.comparisons[0]
        cuped_c = cuped.comparisons[0]
        assert raw_c.ci_low is not None and raw_c.ci_high is not None
        assert cuped_c.ci_low is not None and cuped_c.ci_high is not None
        raw_width = raw_c.ci_high - raw_c.ci_low
        cuped_width = cuped_c.ci_high - cuped_c.ci_low
        assert cuped_width < 0.55 * raw_width
        assert cuped_c.significant is True
        assert cuped_c.p_value is not None and raw_c.p_value is not None
        assert cuped_c.p_value < raw_c.p_value
        cuped_meta = cuped.analysis_settings.input_interpretation["cuped"]
        assert cuped_meta["variance_reduction_pct"] > 70.0
        assert cuped_meta["covariate_imbalanced"] is False

    def test_uncorrelated_covariate_matches_unadjusted_closely(self) -> None:
        rng = np.random.default_rng(19)
        n = 5000
        x_c = rng.normal(0.0, 1.0, size=n)
        x_t = rng.normal(0.0, 1.0, size=n)
        y_c = rng.normal(20.0, 5.0, size=n)
        y_t = rng.normal(20.4, 5.0, size=n)

        raw = analyze(
            parse_payload(
                {
                    "experiment_name": "uncorr",
                    "method": "fixed",
                    "primary_metric": "arpu",
                    "variants": [
                        _arm_aggregates_arpu("control", True, y_c),
                        _arm_aggregates_arpu("treatment", False, y_t),
                    ],
                }
            )
        )
        cuped = analyze(
            parse_payload(
                {
                    "experiment_name": "uncorr",
                    "method": "fixed",
                    "primary_metric": "arpu",
                    "variants": [
                        _arm_aggregates_arpu("control", True, y_c, x_c),
                        _arm_aggregates_arpu("treatment", False, y_t, x_t),
                    ],
                }
            )
        )
        assert abs(cuped.comparisons[0].absolute_lift - raw.comparisons[0].absolute_lift) < 0.02
        assert cuped.analysis_settings.input_interpretation["cuped"]["variance_reduction_pct"] < 1.0


class TestCupedMethodsAndDiagnostics:
    @pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
    @pytest.mark.parametrize("metric", ["arpu", "conversion_rate"])
    def test_all_methods_and_metrics_with_multi_arm_and_schema(
        self, method: str, metric: str
    ) -> None:
        rng = np.random.default_rng(123)
        n = 1500
        x_c = rng.normal(0.0, 1.0, size=n)
        x_a = rng.normal(0.0, 1.0, size=n)
        x_b = rng.normal(0.0, 1.0, size=n)
        if metric == "arpu":
            y_c = 10.0 + 4.0 * x_c + rng.normal(0.0, 2.0, size=n)
            y_a = 10.0 + 4.0 * x_a + 0.5 + rng.normal(0.0, 2.0, size=n)
            y_b = 10.0 + 4.0 * x_b + 0.0 + rng.normal(0.0, 2.0, size=n)
            variants = [
                _arm_aggregates_arpu("control", True, y_c, x_c),
                _arm_aggregates_arpu("v1", False, y_a, x_a),
                _arm_aggregates_arpu("v2", False, y_b, x_b),
            ]
        else:
            y_c = (1.5 * x_c + rng.normal(0.0, 0.7, size=n) > 0.3).astype(float)
            y_a = (1.5 * x_a + 0.25 + rng.normal(0.0, 0.7, size=n) > 0.3).astype(float)
            y_b = (1.5 * x_b + rng.normal(0.0, 0.7, size=n) > 0.3).astype(float)
            variants = [
                _arm_aggregates_conversion("control", True, y_c, x_c),
                _arm_aggregates_conversion("v1", False, y_a, x_a),
                _arm_aggregates_conversion("v2", False, y_b, x_b),
            ]

        payload: dict[str, Any] = {
            "experiment_name": f"cuped_{method}_{metric}",
            "method": method,
            "primary_metric": metric,
            "variants": variants,
            **bayes_only(method, samples=8000, random_seed=7),
        }
        if method == "bayesian":
            payload["decision_policy"] = {
                "enabled": True,
                "bayes_prob_beats_control": 0.95,
                "max_expected_loss": 0.1,
            }
        else:
            payload["decision_policy"] = {"enabled": True}

        validate_json_schema(payload, get_schema("analyze-input"))
        res = analyze(parse_payload(payload))
        validate_json_schema(res.to_dict(), get_schema("analyze-output"))
        assert len(res.comparisons) == 2
        cuped_meta = res.analysis_settings.input_interpretation["cuped"]
        assert cuped_meta["enabled"] is True
        assert cuped_meta["variance_reduction_pct"] > 30.0
        assert res.recommendation is not None
        assert res.recommendation.action == "ship_v1"

        report = build_markdown_report(res)
        assert "CUPED variance reduction:" in report

        if method == "fixed":
            assert res.comparisons[0].degrees_of_freedom is not None
            assert "Welch t-statistic:" in report
        elif method == "sequential":
            e_value, e_threshold = res.comparisons[0].e_value, res.comparisons[0].e_threshold
            assert e_value is not None and e_threshold is not None
            assert e_value > e_threshold
        else:
            assert res.analysis_settings.priors["family"] == "cuped_normal_inverse_gamma"
            assert res.bayesian_arms is not None
            assert math.isclose(
                sum(a.probability_best for a in res.bayesian_arms), 1.0, abs_tol=1e-6
            )

    def test_covariate_imbalance_risk_flag_and_report_warning(self) -> None:
        rng = np.random.default_rng(99)
        n = 1000
        # Severe pre-experiment imbalance between arms
        x_c = rng.normal(10.0, 2.0, size=n)
        x_t = rng.normal(11.5, 2.0, size=n)
        y_c = 1.5 * x_c + rng.normal(0.0, 1.0, size=n)
        y_t = 1.5 * x_t + rng.normal(0.0, 1.0, size=n)

        res = analyze(
            parse_payload(
                {
                    "experiment_name": "imbalanced_cuped",
                    "method": "fixed",
                    "primary_metric": "arpu",
                    "variants": [
                        _arm_aggregates_arpu("control", True, y_c, x_c),
                        _arm_aggregates_arpu("treatment", False, y_t, x_t),
                    ],
                }
            )
        )
        cuped_meta = res.analysis_settings.input_interpretation["cuped"]
        assert cuped_meta["covariate_imbalanced"] is True
        assert cuped_meta["covariate_balance_p_value"] < 0.001
        assert res.recommendation is None
        assert "covariate_imbalance" in res.risk_flags

        report = build_markdown_report(res)
        assert "CUPED covariate balance warning (`covariate_imbalance`)" in report


class TestCupedRowLevelAndCli:
    def test_row_level_csv_matches_aggregated_json_by_name_and_index(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(77)
        n = 300
        x_c = rng.normal(25.0, 8.0, size=n)
        x_t = rng.normal(25.0, 8.0, size=n)
        y_c = 0.7 * x_c + rng.normal(5.0, 3.0, size=n)
        y_t = 0.7 * x_t + 6.5 + rng.normal(5.0, 3.0, size=n)

        csv_path = tmp_path / "row_arpu_cuped.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["variant", "revenue", "pre_spend", "is_control"])
            for yv, xv in zip(y_c, x_c, strict=True):
                writer.writerow(["control", f"{yv:.10f}", f"{xv:.10f}", "true"])
            for yv, xv in zip(y_t, x_t, strict=True):
                writer.writerow(["treatment", f"{yv:.10f}", f"{xv:.10f}", "false"])

        runner = CliRunner()
        res_name = runner.invoke(
            cli,
            [
                "analyze",
                "--input",
                str(csv_path),
                "--method",
                "fixed",
                "--covariate-column",
                "pre_spend",
            ],
        )
        assert res_name.exit_code == 0, res_name.output
        out_name = json.loads(res_name.output)

        res_idx = runner.invoke(
            cli,
            [
                "analyze",
                "--input",
                str(csv_path),
                "--method",
                "fixed",
                "--covariate-column",
                "3",
            ],
        )
        assert res_idx.exit_code == 0, res_idx.output
        out_idx = json.loads(res_idx.output)

        # Direct JSON aggregates must match row-level CSV to floating-point precision
        json_res = analyze(
            parse_payload(
                {
                    "experiment_name": "row_arpu_cuped",
                    "method": "fixed",
                    "primary_metric": "arpu",
                    "variants": [
                        _arm_aggregates_arpu("control", True, y_c, x_c),
                        _arm_aggregates_arpu("treatment", False, y_t, x_t),
                    ],
                }
            )
        ).to_dict()

        assert (
            out_name["analysis_settings"]["input_interpretation"]["column_roles"]["covariate"]
            == "pre_spend"
        )
        assert math.isclose(
            out_name["comparisons"][0]["absolute_lift"],
            out_idx["comparisons"][0]["absolute_lift"],
            rel_tol=1e-12,
        )
        assert math.isclose(
            out_name["comparisons"][0]["absolute_lift"],
            json_res["comparisons"][0]["absolute_lift"],
            abs_tol=1e-8,
        )
        assert math.isclose(
            out_name["comparisons"][0]["p_value"],
            json_res["comparisons"][0]["p_value"],
            abs_tol=1e-8,
        )

    def test_row_level_conversion_with_binary_covariate_without_control_col(
        self, tmp_path: Path
    ) -> None:
        rng = np.random.default_rng(55)
        n = 400
        x_c = rng.binomial(1, 0.3, size=n).astype(float)
        x_t = rng.binomial(1, 0.3, size=n).astype(float)
        y_c = ((0.6 * x_c + rng.uniform(0, 1, size=n)) > 0.75).astype(int)
        y_t = ((0.6 * x_t + 0.1 + rng.uniform(0, 1, size=n)) > 0.75).astype(int)

        csv_path = tmp_path / "row_cr_cuped.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["arm", "converted", "pre_control_period_converted"])
            for yv, xv in zip(y_c, x_c, strict=True):
                writer.writerow(["control", int(yv), int(xv)])
            for yv, xv in zip(y_t, x_t, strict=True):
                writer.writerow(["treatment", int(yv), int(xv)])

        runner = CliRunner()
        res = runner.invoke(
            cli,
            [
                "analyze",
                "--input",
                str(csv_path),
                "--method",
                "fixed",
                "--covariate-column",
                "pre_control_period_converted",
            ],
        )
        assert res.exit_code == 0, res.output
        out = json.loads(res.output)
        assert out["control_variant"] == "control"
        assert out["analysis_settings"]["primary_metric"] == "conversion_rate"
        assert (
            out["analysis_settings"]["input_interpretation"]["cuped"]["variance_reduction_pct"]
            > 10.0
        )

    def test_winsorize_and_cuped_compose_on_row_level_arpu(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(88)
        n = 400
        x_c = rng.normal(20.0, 5.0, size=n)
        x_t = rng.normal(20.0, 5.0, size=n)
        y_c = np.maximum(0.0, 1.2 * x_c + rng.normal(0.0, 3.0, size=n))
        y_t = np.maximum(0.0, 1.2 * x_t + 1.5 + rng.normal(0.0, 3.0, size=n))
        # Inject whale outliers
        y_c[0] = 5000.0
        y_t[0] = 6000.0

        csv_path = tmp_path / "whale_cuped.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["variant", "revenue", "pre_revenue"])
            for yv, xv in zip(y_c, x_c, strict=True):
                writer.writerow(["control", f"{yv:.4f}", f"{xv:.4f}"])
            for yv, xv in zip(y_t, x_t, strict=True):
                writer.writerow(["treatment", f"{yv:.4f}", f"{xv:.4f}"])

        runner = CliRunner()
        res = runner.invoke(
            cli,
            [
                "analyze",
                "--input",
                str(csv_path),
                "--method",
                "fixed",
                "--winsorize",
                "0.99",
                "--covariate-column",
                "pre_revenue",
            ],
        )
        assert res.exit_code == 0, res.output
        out = json.loads(res.output)
        interp = out["analysis_settings"]["input_interpretation"]
        assert "winsorization" in interp
        assert interp["cuped"]["enabled"] is True
        assert interp["cuped"]["variance_reduction_pct"] > 50.0

    def test_usage_and_validation_rejections(self, tmp_path: Path) -> None:
        runner = CliRunner()

        # 1. --covariate-column on JSON input -> exit code 2
        json_path = tmp_path / "agg.json"
        json_path.write_text(
            json.dumps(
                {
                    "experiment_name": "j",
                    "method": "fixed",
                    "primary_metric": "conversion_rate",
                    "variants": [
                        {"name": "c", "visitors": 100, "conversions": 10, "is_control": True},
                        {"name": "t", "visitors": 100, "conversions": 15, "is_control": False},
                    ],
                }
            ),
            encoding="utf-8",
        )
        r_json = runner.invoke(
            cli, ["analyze", "--input", str(json_path), "--covariate-column", "pre_x"]
        )
        assert r_json.exit_code == 2

        # 2. --covariate-column on aggregated CSV -> exit code 2
        agg_csv = tmp_path / "agg.csv"
        agg_csv.write_text("variant,visitors,conversions\nc,100,10\nt,100,15\n", encoding="utf-8")
        r_agg = runner.invoke(
            cli, ["analyze", "--input", str(agg_csv), "--covariate-column", "pre_x"]
        )
        assert r_agg.exit_code == 2

        # 3. --covariate-column with --primary-metric ratio -> exit code 2
        ratio_csv = tmp_path / "ratio.csv"
        ratio_csv.write_text(
            "variant,num,den\nc,1,2\nc,2,3\nt,2,2\nt,3,3\n",
            encoding="utf-8",
        )
        r_ratio = runner.invoke(
            cli,
            [
                "analyze",
                "--input",
                str(ratio_csv),
                "--primary-metric",
                "ratio",
                "--covariate-column",
                "3",
            ],
        )
        assert r_ratio.exit_code == 2

        # 4. Bad covariate column spec (missing name, out of range index, colliding with col 1/2)
        row_csv = tmp_path / "row.csv"
        row_csv.write_text(
            "variant,outcome,pre_x\nc,1,0.5\nc,0,0.1\nt,1,0.6\nt,0,0.2\n",
            encoding="utf-8",
        )
        for bad_spec in ["missing_col", "9", "variant", "outcome", "   "]:
            r_bad = runner.invoke(
                cli, ["analyze", "--input", str(row_csv), "--covariate-column", bad_spec]
            )
            assert r_bad.exit_code == 2, f"Expected exit 2 for {bad_spec!r}, got {r_bad.exit_code}"

        # 5. Missing covariate value in row -> error
        missing_cov_csv = tmp_path / "missing_cov.csv"
        missing_cov_csv.write_text(
            "variant,outcome,pre_x\nc,1,0.5\nc,0,\nt,1,0.6\nt,0,0.2\n",
            encoding="utf-8",
        )
        r_miss = runner.invoke(
            cli, ["analyze", "--input", str(missing_cov_csv), "--covariate-column", "pre_x"]
        )
        assert r_miss.exit_code == 1

        # 6. Incomplete CUPED fields on one variant in JSON -> ValueError
        with pytest.raises(ValueError, match="incomplete for 't'"):
            analyze(
                parse_payload(
                    {
                        "experiment_name": "incomplete",
                        "method": "fixed",
                        "primary_metric": "conversion_rate",
                        "variants": [
                            {
                                "name": "c",
                                "visitors": 100,
                                "conversions": 10,
                                "is_control": True,
                                "covariate_sum": 10.0,
                                "covariate_sum_squares": 10.0,
                                "outcome_covariate_sum": 5.0,
                            },
                            {"name": "t", "visitors": 100, "conversions": 15, "is_control": False},
                        ],
                    }
                )
            )

        # 7. CUPED fields on ratio primary metric in JSON -> ValueError
        with pytest.raises(ValueError, match="not 'ratio'"):
            analyze(
                parse_payload(
                    {
                        "experiment_name": "ratio_cuped",
                        "method": "fixed",
                        "primary_metric": "ratio",
                        "variants": [
                            {
                                "name": "c",
                                "visitors": 10,
                                "is_control": True,
                                "numerator_sum": 10.0,
                                "numerator_sum_squares": 20.0,
                                "denominator_sum": 20.0,
                                "denominator_sum_squares": 50.0,
                                "numerator_denominator_sum": 25.0,
                                "covariate_sum": 5.0,
                                "covariate_sum_squares": 5.0,
                                "outcome_covariate_sum": 2.0,
                            },
                            {
                                "name": "t",
                                "visitors": 10,
                                "is_control": False,
                                "numerator_sum": 12.0,
                                "numerator_sum_squares": 25.0,
                                "denominator_sum": 20.0,
                                "denominator_sum_squares": 50.0,
                                "numerator_denominator_sum": 28.0,
                                "covariate_sum": 5.0,
                                "covariate_sum_squares": 5.0,
                                "outcome_covariate_sum": 2.0,
                            },
                        ],
                    }
                )
            )

        # 8. Direct connector call with 2-column row-level data and covariate_column -> UsageOptionError
        rows = [
            {"variant": "c", "outcome": "1"},
            {"variant": "c", "outcome": "0"},
            {"variant": "t", "outcome": "1"},
            {"variant": "t", "outcome": "0"},
        ]
        with pytest.raises(UsageOptionError, match="at least 3 columns"):
            build_payload_from_rows(rows, defaults={"covariate_column": "pre_x"})

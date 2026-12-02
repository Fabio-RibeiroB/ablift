"""Comprehensive tests for multivariate CUPED, K-fold cross-fitting, and CUPED planning (#53)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner

from ablift.cli import cli
from ablift.engine import analyze, compute_input_hash, validate_analysis_input
from ablift.models import AnalysisInput, VariantInput
from ablift.planning import (
    bayesian_duration_arpu,
    bayesian_duration_conversion,
    fixed_horizon_duration_arpu,
    fixed_horizon_duration_conversion,
    sequential_duration_arpu,
    sequential_duration_conversion,
)
from ablift.power import power_analysis
from ablift.reporting import build_markdown_report
from ablift.stats import (
    CupedSums,
    MultiCupedSums,
    chi2_survival,
    compute_cross_fitted_cuped,
    compute_cuped_adjustment,
    compute_multivariate_cuped_adjustment,
)


def _make_multivariate_dataset(
    *,
    n_control: int = 400,
    n_treat: int = 400,
    lift: float = 0.5,
    betas: tuple[float, ...] = (1.5, -0.8, 0.4),
    noise_sd: float = 1.0,
    seed: int = 42,
    binary: bool = False,
    imbalance: tuple[float, ...] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Generate synthetic row-level `(y_by_arm, X_by_arm)` with correlated covariates."""
    rng = np.random.default_rng(seed)
    p = len(betas)
    beta_vec = np.asarray(betas, dtype=float)

    # Correlated Gaussian covariates via Cholesky factor
    cov = np.full((p, p), 0.35, dtype=float)
    np.fill_diagonal(cov, 1.0)
    chol = np.linalg.cholesky(cov)

    x_c = rng.standard_normal((n_control, p)) @ chol.T + 5.0
    x_t = rng.standard_normal((n_treat, p)) @ chol.T + 5.0
    if imbalance is not None:
        x_t = x_t + np.asarray(imbalance, dtype=float)[None, :]

    if binary:
        logits_c = -1.2 + (x_c - 5.0) @ beta_vec
        logits_t = -1.2 + lift + (x_t - 5.0) @ beta_vec
        p_c = 1.0 / (1.0 + np.exp(-logits_c))
        p_t = 1.0 / (1.0 + np.exp(-logits_t))
        y_c = rng.binomial(1, p_c).astype(float)
        y_t = rng.binomial(1, p_t).astype(float)
    else:
        y_c = 10.0 + (x_c - 5.0) @ beta_vec + rng.normal(0.0, noise_sd, size=n_control)
        y_t = 10.0 + lift + (x_t - 5.0) @ beta_vec + rng.normal(0.0, noise_sd, size=n_treat)

    return {"control": y_c, "treatment": y_t}, {"control": x_c, "treatment": x_t}


def _agg_variant(
    name: str,
    y: np.ndarray,
    x: np.ndarray,
    *,
    is_control: bool,
    binary: bool = False,
) -> VariantInput:
    gram = (x.T @ x).tolist()
    kwargs: dict[str, Any] = {
        "name": name,
        "visitors": int(y.size),
        "is_control": is_control,
        "covariate_sums": np.sum(x, axis=0).tolist(),
        "covariate_gram": gram,
        "outcome_covariate_sums": (x.T @ y).tolist(),
    }
    if binary:
        kwargs["conversions"] = int(np.sum(y))
    else:
        kwargs["revenue_sum"] = float(np.sum(y))
        kwargs["revenue_sum_squares"] = float(np.sum(y * y))
    return VariantInput(**kwargs)


def _write_row_csv(
    path: Path,
    y_by_arm: dict[str, np.ndarray],
    x_by_arm: dict[str, np.ndarray],
    *,
    cov_names: list[str],
    outcome_col: str = "revenue",
    binary: bool = False,
    extra_cols: bool = False,
) -> None:
    headers = ["variant", outcome_col, *cov_names]
    if extra_cols:
        headers = ["user_id", *headers, "region"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        uid = 0
        for arm in y_by_arm:
            ys = y_by_arm[arm]
            xs = x_by_arm[arm]
            for i in range(ys.size):
                uid += 1
                y_val = int(ys[i]) if binary else f"{ys[i]:.12g}"
                row = [arm, y_val, *(f"{v:.12g}" for v in xs[i])]
                if extra_cols:
                    row = [f"u{uid}", *row, "us"]
                writer.writerow(row)


class TestSingleCovariateParity:
    @pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
    @pytest.mark.parametrize("binary", [False, True])
    def test_p1_multivariate_matches_single_covariate_to_machine_precision(
        self, method: str, binary: bool
    ) -> None:
        y_by_arm, x_by_arm = _make_multivariate_dataset(
            n_control=350,
            n_treat=350,
            lift=0.35 if binary else 0.4,
            betas=(0.9,) if binary else (1.4,),
            seed=101,
            binary=binary,
        )
        metric = "conversion_rate" if binary else "arpu"

        single_variants = []
        multi_variants = []
        for arm, is_ctrl in (("control", True), ("treatment", False)):
            y = y_by_arm[arm]
            x1 = x_by_arm[arm][:, 0]
            base: dict[str, Any] = {"name": arm, "visitors": int(y.size), "is_control": is_ctrl}
            if binary:
                base["conversions"] = int(np.sum(y))
            else:
                base["revenue_sum"] = float(np.sum(y))
                base["revenue_sum_squares"] = float(np.sum(y * y))
            single_variants.append(
                VariantInput(
                    **base,
                    covariate_sum=float(np.sum(x1)),
                    covariate_sum_squares=float(np.sum(x1 * x1)),
                    outcome_covariate_sum=float(np.sum(y * x1)),
                )
            )
            multi_variants.append(
                VariantInput(
                    **base,
                    covariate_sums=[float(np.sum(x1))],
                    covariate_gram=[[float(np.sum(x1 * x1))]],
                    outcome_covariate_sums=[float(np.sum(y * x1))],
                )
            )

        res_s = analyze(
            AnalysisInput(
                experiment_name="parity",
                method=method,
                primary_metric=metric,
                variants=single_variants,
                samples=1500,
                random_seed=7,
            )
        )
        res_m = analyze(
            AnalysisInput(
                experiment_name="parity",
                method=method,
                primary_metric=metric,
                variants=multi_variants,
                samples=1500,
                random_seed=7,
            )
        )

        cs = res_s.comparisons[0]
        cm = res_m.comparisons[0]
        assert cm.absolute_lift == pytest.approx(cs.absolute_lift, abs=1e-12)
        assert cm.control_rate == pytest.approx(cs.control_rate, abs=1e-12)
        assert cm.treatment_rate == pytest.approx(cs.treatment_rate, abs=1e-12)
        assert cm.ci_low == pytest.approx(cs.ci_low, abs=1e-12)
        assert cm.ci_high == pytest.approx(cs.ci_high, abs=1e-12)
        if method == "fixed":
            assert cm.p_value == pytest.approx(cs.p_value, abs=1e-12)
            assert cm.test_statistic == pytest.approx(cs.test_statistic, abs=1e-12)
            assert cm.degrees_of_freedom == pytest.approx(cs.degrees_of_freedom, abs=1e-12)
        elif method == "sequential":
            assert cm.e_value == pytest.approx(cs.e_value, rel=1e-12, abs=1e-12)
            assert cm.p_value == pytest.approx(cs.p_value, abs=1e-12)
        else:
            assert cm.probability_beats_control == pytest.approx(
                cs.probability_beats_control, abs=1e-12
            )
            assert cm.expected_loss == pytest.approx(cs.expected_loss, abs=1e-12)

        cuped_s = res_s.analysis_settings.input_interpretation["cuped"]
        cuped_m = res_m.analysis_settings.input_interpretation["cuped"]
        assert cuped_m["theta"][0] == pytest.approx(cuped_s["theta"], abs=1e-12)
        assert cuped_m["r_squared"] == pytest.approx(cuped_s["r_squared"], abs=1e-12)
        assert cuped_m["variance_reduction_pct"] == pytest.approx(
            cuped_s["variance_reduction_pct"], abs=1e-12
        )
        assert cuped_m["covariate_balance_p_value"] == pytest.approx(
            cuped_s["covariate_balance_p_value"], abs=1e-12
        )

    def test_direct_stats_function_parity_at_p1(self) -> None:
        y_by_arm, x_by_arm = _make_multivariate_dataset(betas=(2.0,), seed=5)
        single = [
            CupedSums(
                arm,
                arm == "control",
                int(y.size),
                float(np.sum(y)),
                float(np.sum(y * y)),
                float(np.sum(x[:, 0])),
                float(np.sum(x[:, 0] ** 2)),
                float(np.sum(y * x[:, 0])),
            )
            for arm in ("control", "treatment")
            for y, x in [(y_by_arm[arm], x_by_arm[arm])]
        ]
        multi = [
            MultiCupedSums(
                arm,
                arm == "control",
                int(y.size),
                float(np.sum(y)),
                float(np.sum(y * y)),
                [float(np.sum(x[:, 0]))],
                [[float(np.sum(x[:, 0] ** 2))]],
                [float(np.sum(y * x[:, 0]))],
            )
            for arm in ("control", "treatment")
            for y, x in [(y_by_arm[arm], x_by_arm[arm])]
        ]
        arms_s, diag_s = compute_cuped_adjustment(single)
        arms_m, diag_m = compute_multivariate_cuped_adjustment(multi)
        for arm in ("control", "treatment"):
            assert arms_m[arm].mean == pytest.approx(arms_s[arm].mean, abs=1e-12)
            assert arms_m[arm].var == pytest.approx(arms_s[arm].var, abs=1e-12)
            assert arms_m[arm].ss == pytest.approx(arms_s[arm].ss, abs=1e-12)
            assert arms_m[arm].theta_x_se == pytest.approx(arms_s[arm].theta_x_se, abs=1e-12)
        assert diag_m["theta"] == pytest.approx([diag_s["theta"]], abs=1e-12)
        assert diag_m["r_squared"] == pytest.approx(diag_s["r_squared"], abs=1e-12)


class TestMultivariateOlsReferenceAndRobustness:
    def test_matches_independent_numpy_ancova_reference(self) -> None:
        y_by_arm, x_by_arm = _make_multivariate_dataset(
            n_control=300,
            n_treat=320,
            lift=0.6,
            betas=(1.8, -1.1, 0.7),
            noise_sd=0.8,
            seed=19,
        )
        # Independent within-arm OLS reference
        yc_c = y_by_arm["control"] - np.mean(y_by_arm["control"])
        yc_t = y_by_arm["treatment"] - np.mean(y_by_arm["treatment"])
        xc_c = x_by_arm["control"] - np.mean(x_by_arm["control"], axis=0)
        xc_t = x_by_arm["treatment"] - np.mean(x_by_arm["treatment"], axis=0)

        xc_pool = np.vstack([xc_c, xc_t])
        yc_pool = np.concatenate([yc_c, yc_t])
        theta_ref, *_ = np.linalg.lstsq(xc_pool, yc_pool, rcond=None)
        x_all = np.vstack([x_by_arm["control"], x_by_arm["treatment"]])
        x_pool_ref = np.mean(x_all, axis=0)

        n_total = y_by_arm["control"].size + y_by_arm["treatment"].size
        dof = n_total - 2
        p = 3
        df_scale = dof / (dof - p)

        adj_c = y_by_arm["control"] - (x_by_arm["control"] - x_pool_ref) @ theta_ref
        adj_t = y_by_arm["treatment"] - (x_by_arm["treatment"] - x_pool_ref) @ theta_ref
        s_yy_pool = float(yc_pool @ yc_pool)
        ss_raw_c = float(np.sum((adj_c - np.mean(adj_c)) ** 2))
        ss_raw_t = float(np.sum((adj_t - np.mean(adj_t)) ** 2))
        r2_ref = 1.0 - (ss_raw_c + ss_raw_t) / s_yy_pool
        adj_r2_ref = 1.0 - (ss_raw_c + ss_raw_t) * df_scale / s_yy_pool

        # Wald chi2 balance reference
        d_mean = np.mean(x_by_arm["treatment"], axis=0) - np.mean(x_by_arm["control"], axis=0)
        v_mat = np.cov(x_by_arm["control"], rowvar=False, ddof=1) / y_by_arm["control"].size + (
            np.cov(x_by_arm["treatment"], rowvar=False, ddof=1) / y_by_arm["treatment"].size
        )
        wald_ref = float(d_mean @ np.linalg.solve(v_mat, d_mean))
        bal_p_ref = chi2_survival(wald_ref, p)

        variants = [
            _agg_variant("control", y_by_arm["control"], x_by_arm["control"], is_control=True),
            _agg_variant(
                "treatment", y_by_arm["treatment"], x_by_arm["treatment"], is_control=False
            ),
        ]
        res = analyze(
            AnalysisInput(
                experiment_name="ols_ref",
                method="fixed",
                primary_metric="arpu",
                variants=variants,
                covariate_names=["pre_spend", "pre_sessions", "pre_days"],
            )
        )
        cuped = res.analysis_settings.input_interpretation["cuped"]
        assert cuped["n_covariates"] == 3
        assert cuped["effective_rank"] == 3
        assert cuped["cross_fitted"] is False
        assert cuped["folds"] is None
        assert np.allclose(cuped["theta"], theta_ref, rtol=1e-10, atol=1e-10)
        assert cuped["r_squared"] == pytest.approx(r2_ref, abs=1e-10)
        assert cuped["adjusted_r_squared"] == pytest.approx(adj_r2_ref, abs=1e-10)
        assert cuped["covariate_balance_p_value"] == pytest.approx(bal_p_ref, abs=1e-10)
        assert [c["name"] for c in cuped["covariates"]] == [
            "pre_spend",
            "pre_sessions",
            "pre_days",
        ]

        comp = res.comparisons[0]
        assert comp.control_rate == pytest.approx(float(np.mean(adj_c)), abs=1e-10)
        assert comp.treatment_rate == pytest.approx(float(np.mean(adj_t)), abs=1e-10)
        assert comp.absolute_lift == pytest.approx(
            float(np.mean(adj_t) - np.mean(adj_c)), abs=1e-10
        )

        # Variance reduction must beat unadjusted
        unadj = analyze(
            AnalysisInput(
                experiment_name="ols_ref",
                method="fixed",
                primary_metric="arpu",
                variants=[
                    VariantInput(
                        name="control",
                        visitors=y_by_arm["control"].size,
                        revenue_sum=float(np.sum(y_by_arm["control"])),
                        revenue_sum_squares=float(np.sum(y_by_arm["control"] ** 2)),
                        is_control=True,
                    ),
                    VariantInput(
                        name="treatment",
                        visitors=y_by_arm["treatment"].size,
                        revenue_sum=float(np.sum(y_by_arm["treatment"])),
                        revenue_sum_squares=float(np.sum(y_by_arm["treatment"] ** 2)),
                        is_control=False,
                    ),
                ],
            )
        )
        unadj_comp = unadj.comparisons[0]
        assert comp.ci_high is not None and comp.ci_low is not None
        assert unadj_comp.ci_high is not None and unadj_comp.ci_low is not None
        assert (comp.ci_high - comp.ci_low) < (unadj_comp.ci_high - unadj_comp.ci_low)

    def test_collinear_constant_and_one_hot_covariates(self) -> None:
        rng = np.random.default_rng(77)
        n = 300
        x1_c = rng.normal(0.0, 1.0, size=n)
        x1_t = rng.normal(0.0, 1.0, size=n)
        # One-hot encoding of 3 categories (sums to 1 -> rank 2 centered) + duplicate x1 + constant 5
        cat_c = rng.integers(0, 3, size=n)
        cat_t = rng.integers(0, 3, size=n)
        oh_c = np.eye(3)[cat_c]
        oh_t = np.eye(3)[cat_t]
        x_c = np.column_stack([x1_c, 2.0 * x1_c, np.full(n, 5.0), oh_c])
        x_t = np.column_stack([x1_t, 2.0 * x1_t, np.full(n, 5.0), oh_t])
        y_c = 10.0 + 1.5 * x1_c + 2.0 * oh_c[:, 0] - 1.0 * oh_c[:, 1] + rng.normal(0, 0.5, n)
        y_t = 10.4 + 1.5 * x1_t + 2.0 * oh_t[:, 0] - 1.0 * oh_t[:, 1] + rng.normal(0, 0.5, n)

        # Reduced full-rank basis: [x1, oh[:, 0], oh[:, 1]] (rank 3)
        x_red_c = np.column_stack([x1_c, oh_c[:, 0], oh_c[:, 1]])
        x_red_t = np.column_stack([x1_t, oh_t[:, 0], oh_t[:, 1]])

        res_full = analyze(
            AnalysisInput(
                experiment_name="collinear",
                method="fixed",
                primary_metric="arpu",
                variants=[
                    _agg_variant("control", y_c, x_c, is_control=True),
                    _agg_variant("treatment", y_t, x_t, is_control=False),
                ],
            )
        )
        res_red = analyze(
            AnalysisInput(
                experiment_name="collinear_red",
                method="fixed",
                primary_metric="arpu",
                variants=[
                    _agg_variant("control", y_c, x_red_c, is_control=True),
                    _agg_variant("treatment", y_t, x_red_t, is_control=False),
                ],
            )
        )
        cuped_full = res_full.analysis_settings.input_interpretation["cuped"]
        assert cuped_full["n_covariates"] == 6
        assert cuped_full["effective_rank"] == 3
        assert cuped_full["theta"][2] == 0.0  # constant covariate gets zero weight
        assert res_full.comparisons[0].absolute_lift == pytest.approx(
            res_red.comparisons[0].absolute_lift, abs=1e-9
        )
        assert res_full.comparisons[0].p_value == pytest.approx(
            res_red.comparisons[0].p_value, abs=1e-9
        )

    def test_scale_invariance_across_ten_orders_of_magnitude(self) -> None:
        y_by_arm, x_by_arm = _make_multivariate_dataset(
            n_control=250, n_treat=250, betas=(1.2, -0.7), seed=31
        )
        scales = np.array([1e-4, 1e6])
        res_orig = analyze(
            AnalysisInput(
                experiment_name="scale_orig",
                method="fixed",
                primary_metric="arpu",
                variants=[
                    _agg_variant(
                        "control", y_by_arm["control"], x_by_arm["control"], is_control=True
                    ),
                    _agg_variant(
                        "treatment", y_by_arm["treatment"], x_by_arm["treatment"], is_control=False
                    ),
                ],
            )
        )
        res_scaled = analyze(
            AnalysisInput(
                experiment_name="scale_big",
                method="fixed",
                primary_metric="arpu",
                variants=[
                    _agg_variant(
                        "control",
                        y_by_arm["control"],
                        x_by_arm["control"] * scales,
                        is_control=True,
                    ),
                    _agg_variant(
                        "treatment",
                        y_by_arm["treatment"],
                        x_by_arm["treatment"] * scales,
                        is_control=False,
                    ),
                ],
            )
        )
        assert res_scaled.comparisons[0].absolute_lift == pytest.approx(
            res_orig.comparisons[0].absolute_lift, abs=1e-9
        )
        assert res_scaled.comparisons[0].p_value == pytest.approx(
            res_orig.comparisons[0].p_value, abs=1e-9
        )
        c_orig = res_orig.analysis_settings.input_interpretation["cuped"]
        c_scaled = res_scaled.analysis_settings.input_interpretation["cuped"]
        assert c_scaled["r_squared"] == pytest.approx(c_orig["r_squared"], abs=1e-9)
        assert c_scaled["covariate_balance_p_value"] == pytest.approx(
            c_orig["covariate_balance_p_value"], abs=1e-9
        )

    def test_joint_wald_balance_detects_multivariate_imbalance(self) -> None:
        y_by_arm, x_by_arm = _make_multivariate_dataset(
            n_control=400,
            n_treat=400,
            betas=(1.0, 1.0),
            imbalance=(0.45, -0.45),
            seed=12,
        )
        res = analyze(
            AnalysisInput(
                experiment_name="imbalanced",
                method="fixed",
                primary_metric="arpu",
                variants=[
                    _agg_variant(
                        "control", y_by_arm["control"], x_by_arm["control"], is_control=True
                    ),
                    _agg_variant(
                        "treatment", y_by_arm["treatment"], x_by_arm["treatment"], is_control=False
                    ),
                ],
            )
        )
        cuped = res.analysis_settings.input_interpretation["cuped"]
        assert cuped["covariate_imbalanced"] is True
        assert cuped["covariate_balance_p_value"] < 0.001
        assert "covariate_imbalance" in res.risk_flags

    def test_covariate_names_affects_input_hash(self) -> None:
        y_by_arm, x_by_arm = _make_multivariate_dataset(
            n_control=100, n_treat=100, betas=(1.0, 0.5)
        )
        variants = [
            _agg_variant("control", y_by_arm["control"], x_by_arm["control"], is_control=True),
            _agg_variant(
                "treatment", y_by_arm["treatment"], x_by_arm["treatment"], is_control=False
            ),
        ]
        h1 = compute_input_hash(
            AnalysisInput(
                experiment_name="h",
                method="fixed",
                primary_metric="arpu",
                variants=variants,
                covariate_names=["a", "b"],
            )
        )
        h2 = compute_input_hash(
            AnalysisInput(
                experiment_name="h",
                method="fixed",
                primary_metric="arpu",
                variants=variants,
                covariate_names=["a", "c"],
            )
        )
        assert h1 != h2


class TestRowLevelCsvAndCliIntegration:
    def test_csv_header_names_indices_and_columns_match_aggregated_json(
        self, tmp_path: Path
    ) -> None:
        runner = CliRunner()
        y_by_arm, x_by_arm = _make_multivariate_dataset(
            n_control=200, n_treat=200, lift=0.4, betas=(1.2, -0.6), seed=23
        )
        csv_path = tmp_path / "exp.csv"
        wide_csv_path = tmp_path / "wide.csv"
        _write_row_csv(csv_path, y_by_arm, x_by_arm, cov_names=["pre_spend", "pre_sessions"])
        _write_row_csv(
            wide_csv_path,
            y_by_arm,
            x_by_arm,
            cov_names=["pre_spend", "pre_sessions"],
            extra_cols=True,
        )

        # Aggregated JSON reference
        agg_payload = {
            "experiment_name": "exp",
            "method": "fixed",
            "primary_metric": "arpu",
            "covariate_names": ["pre_spend", "pre_sessions"],
            "variants": [
                {
                    "name": arm,
                    "is_control": arm == "control",
                    "visitors": int(y_by_arm[arm].size),
                    "revenue_sum": float(np.sum(y_by_arm[arm])),
                    "revenue_sum_squares": float(np.sum(y_by_arm[arm] ** 2)),
                    "covariate_sums": np.sum(x_by_arm[arm], axis=0).tolist(),
                    "covariate_gram": (x_by_arm[arm].T @ x_by_arm[arm]).tolist(),
                    "outcome_covariate_sums": (x_by_arm[arm].T @ y_by_arm[arm]).tolist(),
                }
                for arm in ("control", "treatment")
            ],
        }
        res_json = runner.invoke(
            cli, ["analyze", "-", "--no-config"], input=json.dumps(agg_payload)
        )
        assert res_json.exit_code == 0, res_json.output
        out_json = json.loads(res_json.output)

        # Row-level CSV by header names
        res_csv = runner.invoke(
            cli,
            [
                "analyze",
                str(csv_path),
                "--no-config",
                "--method",
                "fixed",
                "--covariate-column",
                "pre_spend,pre_sessions",
            ],
        )
        assert res_csv.exit_code == 0, res_csv.output
        out_csv = json.loads(res_csv.output)

        # Row-level CSV by 1-based column indices
        res_idx = runner.invoke(
            cli,
            [
                "analyze",
                str(csv_path),
                "--no-config",
                "--method",
                "fixed",
                "--covariate-column",
                "3,4",
            ],
        )
        assert res_idx.exit_code == 0, res_idx.output
        out_idx = json.loads(res_idx.output)

        # Wide CSV with --columns + --covariate-column
        res_wide = runner.invoke(
            cli,
            [
                "analyze",
                str(wide_csv_path),
                "--no-config",
                "--method",
                "fixed",
                "--columns",
                "variant=variant,outcome=revenue",
                "--covariate-column",
                "pre_spend,pre_sessions",
            ],
        )
        assert res_wide.exit_code == 0, res_wide.output
        out_wide = json.loads(res_wide.output)

        for label, out in (("csv", out_csv), ("idx", out_idx), ("wide", out_wide)):
            assert out["comparisons"][0]["absolute_lift"] == pytest.approx(
                out_json["comparisons"][0]["absolute_lift"], abs=1e-9
            ), label
            assert out["comparisons"][0]["p_value"] == pytest.approx(
                out_json["comparisons"][0]["p_value"], abs=1e-9
            ), label
            cuped = out["analysis_settings"]["input_interpretation"]["cuped"]
            assert [c["name"] for c in cuped["covariates"]] == ["pre_spend", "pre_sessions"]

    def test_stdin_csv_and_winsorize_compose_with_multivariate_cuped(self, tmp_path: Path) -> None:
        runner = CliRunner()
        y_by_arm, x_by_arm = _make_multivariate_dataset(
            n_control=200, n_treat=200, lift=0.5, betas=(1.2, 0.6), seed=29
        )
        # Inject one whale outlier
        y_by_arm["control"][0] = 5000.0
        csv_path = tmp_path / "whale.csv"
        _write_row_csv(csv_path, y_by_arm, x_by_arm, cov_names=["pre_spend", "pre_orders"])
        csv_text = csv_path.read_text(encoding="utf-8")

        res = runner.invoke(
            cli,
            [
                "analyze",
                "-",
                "--no-config",
                "--method",
                "fixed",
                "--covariate-column",
                "pre_spend,pre_orders",
                "--winsorize",
                "0.99",
            ],
            input=csv_text,
        )
        assert res.exit_code == 0, res.output
        data = json.loads(res.output)
        interp = data["analysis_settings"]["input_interpretation"]
        assert interp["winsorization"]["quantile"] == pytest.approx(0.99)
        assert interp["cuped"]["n_covariates"] == 2
        assert interp["cuped"]["r_squared"] > 0.3

    def test_markdown_report_renders_multivariate_and_cross_fitted_cuped(
        self, tmp_path: Path
    ) -> None:
        runner = CliRunner()
        y_by_arm, x_by_arm = _make_multivariate_dataset(
            n_control=150, n_treat=150, lift=0.5, betas=(1.2, -0.5), seed=41
        )
        csv_path = tmp_path / "report_exp.csv"
        report_path = tmp_path / "report.md"
        _write_row_csv(csv_path, y_by_arm, x_by_arm, cov_names=["pre_spend", "pre_orders"])

        res = runner.invoke(
            cli,
            [
                "analyze",
                str(csv_path),
                "--no-config",
                "--method",
                "fixed",
                "--covariate-column",
                "pre_spend,pre_orders",
                "--cuped-folds",
                "5",
                "--random-seed",
                "11",
                "--report",
                str(report_path),
            ],
        )
        assert res.exit_code == 0, res.output
        md = report_path.read_text(encoding="utf-8")
        assert (
            "CUPED variance reduction (2 covariate(s) (effective rank 2), 5-fold cross-fitted):"
            in md
        )
        assert "out-of-fold R^2=" in md
        assert "| Covariate | Theta | Pooled Mean | Marginal R^2 | Balance p |" in md
        assert "| `pre_spend` |" in md
        assert "| `pre_orders` |" in md

        # Single-covariate non-cross-fitted formatting remains unchanged
        single_res = analyze(
            AnalysisInput(
                experiment_name="single_md",
                method="fixed",
                primary_metric="arpu",
                variants=[
                    VariantInput(
                        name="control",
                        visitors=100,
                        revenue_sum=1000.0,
                        revenue_sum_squares=15000.0,
                        covariate_sum=500.0,
                        covariate_sum_squares=4000.0,
                        outcome_covariate_sum=6000.0,
                        is_control=True,
                    ),
                    VariantInput(
                        name="treatment",
                        visitors=100,
                        revenue_sum=1050.0,
                        revenue_sum_squares=16000.0,
                        covariate_sum=505.0,
                        covariate_sum_squares=4050.0,
                        outcome_covariate_sum=6300.0,
                        is_control=False,
                    ),
                ],
            )
        )
        md_single = build_markdown_report(single_res)
        assert "| Covariate | Theta |" not in md_single
        assert "covariate balance p=" in md_single


class TestCrossFittedCuped:
    @pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
    @pytest.mark.parametrize("binary", [False, True])
    def test_cross_fitting_cli_works_across_methods_and_metrics(
        self, tmp_path: Path, method: str, binary: bool
    ) -> None:
        runner = CliRunner()
        y_by_arm, x_by_arm = _make_multivariate_dataset(
            n_control=200,
            n_treat=200,
            lift=0.4 if binary else 0.5,
            betas=(1.2, -0.8) if binary else (1.2, -0.6),
            seed=55,
            binary=binary,
        )
        csv_path = tmp_path / f"cf_{method}_{binary}.csv"
        _write_row_csv(
            csv_path,
            y_by_arm,
            x_by_arm,
            cov_names=["x1", "x2"],
            outcome_col="converted" if binary else "revenue",
            binary=binary,
        )
        args = [
            "analyze",
            str(csv_path),
            "--no-config",
            "--method",
            method,
            "--covariate-column",
            "x1,x2",
            "--cuped-folds",
            "5",
            "--random-seed",
            "17",
        ]
        if method == "bayesian":
            args.extend(["--samples", "1000"])
        res1 = runner.invoke(cli, args)
        assert res1.exit_code == 0, res1.output
        res2 = runner.invoke(cli, args)
        assert res2.exit_code == 0, res2.output

        d1 = json.loads(res1.output)
        d2 = json.loads(res2.output)
        assert d1["analysis_settings"]["random_seed"] == 17
        assert d1["comparisons"][0]["absolute_lift"] == pytest.approx(
            d2["comparisons"][0]["absolute_lift"], abs=1e-12
        )
        cuped = d1["analysis_settings"]["input_interpretation"]["cuped"]
        assert cuped["cross_fitted"] is True
        assert cuped["folds"] == 5
        assert cuped["n_covariates"] == 2
        assert cuped["r_squared"] > 0.05
        # Internal helper key must never leak into public JSON
        assert "_cuped_cross_fit" not in d1["analysis_settings"]["input_interpretation"]

    def test_cross_fitting_prevents_overfitting_with_pure_noise_covariates(self) -> None:
        """With 25 pure-noise covariates on n=80/arm, in-sample R^2 is inflated (~16%)
        while out-of-fold cross-fitted R^2 stays near 0."""
        rng = np.random.default_rng(123)
        n = 80
        p = 25
        in_sample_r2s: list[float] = []
        oof_r2s: list[float] = []
        for rep in range(30):
            x_c = rng.standard_normal((n, p))
            x_t = rng.standard_normal((n, p))
            y_c = rng.standard_normal(n)
            y_t = rng.standard_normal(n)
            _, diag_in = compute_multivariate_cuped_adjustment(
                [
                    MultiCupedSums(
                        "control",
                        True,
                        n,
                        float(np.sum(y_c)),
                        float(np.sum(y_c * y_c)),
                        np.sum(x_c, axis=0).tolist(),
                        (x_c.T @ x_c).tolist(),
                        (x_c.T @ y_c).tolist(),
                    ),
                    MultiCupedSums(
                        "treatment",
                        False,
                        n,
                        float(np.sum(y_t)),
                        float(np.sum(y_t * y_t)),
                        np.sum(x_t, axis=0).tolist(),
                        (x_t.T @ x_t).tolist(),
                        (x_t.T @ y_t).tolist(),
                    ),
                ]
            )
            _, diag_cf = compute_cross_fitted_cuped(
                [("control", True, y_c, x_c), ("treatment", False, y_t, x_t)],
                n_folds=5,
                seed=rep + 1,
            )
            in_sample_r2s.append(diag_in["r_squared"])
            oof_r2s.append(diag_cf["adjusted_r_squared"])

        # Expected in-sample R^2 = p / (2n - 2) = 25 / 158 ~= 0.158
        assert float(np.mean(in_sample_r2s)) > 0.12
        # Out-of-fold adjusted R^2 is <= 0 on average under pure noise (no phantom gain)
        assert float(np.mean(oof_r2s)) < 0.02

    def test_null_type_i_error_calibration_ols_and_cross_fit(self) -> None:
        """Both df-adjusted multivariate OLS and 5-fold cross-fitting control alpha=0.05."""
        rng = np.random.default_rng(2025)
        n = 120
        p = 15
        reps = 200
        reject_ols = 0
        reject_cf = 0
        beta = np.zeros(p)
        beta[:3] = [1.0, -0.8, 0.5]

        for rep in range(reps):
            x_c = rng.standard_normal((n, p))
            x_t = rng.standard_normal((n, p))
            y_c = x_c @ beta + rng.standard_normal(n)
            y_t = x_t @ beta + rng.standard_normal(n)

            arms_ols, _ = compute_multivariate_cuped_adjustment(
                [
                    MultiCupedSums(
                        "control",
                        True,
                        n,
                        float(np.sum(y_c)),
                        float(np.sum(y_c * y_c)),
                        np.sum(x_c, axis=0).tolist(),
                        (x_c.T @ x_c).tolist(),
                        (x_c.T @ y_c).tolist(),
                    ),
                    MultiCupedSums(
                        "treatment",
                        False,
                        n,
                        float(np.sum(y_t)),
                        float(np.sum(y_t * y_t)),
                        np.sum(x_t, axis=0).tolist(),
                        (x_t.T @ x_t).tolist(),
                        (x_t.T @ y_t).tolist(),
                    ),
                ]
            )
            c_arm, t_arm = arms_ols["control"], arms_ols["treatment"]
            se = math.sqrt(c_arm.var / n + t_arm.var / n)
            if abs(t_arm.mean - c_arm.mean) / se > 1.97:
                reject_ols += 1

            arms_cf, _ = compute_cross_fitted_cuped(
                [("control", True, y_c, x_c), ("treatment", False, y_t, x_t)],
                n_folds=5,
                seed=rep + 1000,
            )
            c_cf, t_cf = arms_cf["control"], arms_cf["treatment"]
            se_cf = math.sqrt(c_cf.var / n + t_cf.var / n)
            if abs(t_cf.mean - c_cf.mean) / se_cf > 1.97:
                reject_cf += 1

        # Binomial 99.9% range for p=0.05, n=200 is roughly [0.005, 0.11]
        assert reject_ols / reps <= 0.11
        assert reject_cf / reps <= 0.11


class TestCupedAdjustedPlanningAndPower:
    def test_zero_cuped_r_squared_is_bit_for_bit_identical(self) -> None:
        base_fc = fixed_horizon_duration_conversion(0.05, 0.1, 10000)
        r0_fc = fixed_horizon_duration_conversion(0.05, 0.1, 10000, cuped_r_squared=0.0)
        assert base_fc == r0_fc
        assert "cuped_r_squared" not in r0_fc.assumptions

        base_sa = sequential_duration_arpu(
            baseline_mean=20.0, relative_mde=0.05, daily_total_traffic=20000, baseline_sd=40.0
        )
        r0_sa = sequential_duration_arpu(
            baseline_mean=20.0,
            relative_mde=0.05,
            daily_total_traffic=20000,
            baseline_sd=40.0,
            cuped_r_squared=0.0,
        )
        assert base_sa == r0_sa
        assert "cuped_r_squared" not in r0_sa.assumptions

        base_pow = power_analysis(
            metric="conversion_rate",
            method="fixed",
            n_per_variant=10000,
            baseline_rate=0.05,
            relative_mde=0.1,
        )
        r0_pow = power_analysis(
            metric="conversion_rate",
            method="fixed",
            n_per_variant=10000,
            baseline_rate=0.05,
            relative_mde=0.1,
            cuped_r_squared=0.0,
        )
        assert base_pow == r0_pow
        assert "cuped_r_squared" not in r0_pow.assumptions

    @pytest.mark.parametrize("r2", [0.25, 0.5])
    def test_exact_variance_scaling_and_duration_power_roundtrip(self, r2: float) -> None:
        # Fixed conversion
        n_base = fixed_horizon_duration_conversion(0.05, 0.1, 20000).n_per_variant
        assert n_base is not None
        plan_fc = fixed_horizon_duration_conversion(0.05, 0.1, 20000, cuped_r_squared=r2)
        assert plan_fc.n_per_variant == pytest.approx(n_base * (1.0 - r2), abs=2)
        assert plan_fc.assumptions["cuped_r_squared"] == r2
        pow_fc = power_analysis(
            metric="conversion_rate",
            method="fixed",
            n_per_variant=plan_fc.n_per_variant,
            baseline_rate=0.05,
            relative_mde=0.1,
            cuped_r_squared=r2,
        )
        assert pow_fc.power == pytest.approx(0.8, abs=0.005)
        mde_fc = power_analysis(
            metric="conversion_rate",
            method="fixed",
            n_per_variant=plan_fc.n_per_variant,
            baseline_rate=0.05,
            power=0.8,
            cuped_r_squared=r2,
        )
        assert mde_fc.relative_mde == pytest.approx(0.1, rel=0.01)

        # Fixed ARPU
        n_base_a = fixed_horizon_duration_arpu(
            baseline_mean=15.0, relative_mde=0.05, daily_total_traffic=20000, baseline_sd=30.0
        ).n_per_variant
        assert n_base_a is not None
        plan_fa = fixed_horizon_duration_arpu(
            baseline_mean=15.0,
            relative_mde=0.05,
            daily_total_traffic=20000,
            baseline_sd=30.0,
            cuped_r_squared=r2,
        )
        assert plan_fa.n_per_variant == pytest.approx(n_base_a * (1.0 - r2), abs=2)
        pow_fa = power_analysis(
            metric="arpu",
            method="fixed",
            n_per_variant=plan_fa.n_per_variant,
            baseline_mean=15.0,
            baseline_sd=30.0,
            relative_mde=0.05,
            cuped_r_squared=r2,
        )
        assert pow_fa.power == pytest.approx(0.8, abs=0.005)

        # Sequential conversion and ARPU
        plan_sc = sequential_duration_conversion(0.05, 0.1, 20000, cuped_r_squared=r2)
        base_sc = sequential_duration_conversion(0.05, 0.1, 20000)
        assert plan_sc.n_per_variant is not None and base_sc.n_per_variant is not None
        assert plan_sc.n_per_variant < base_sc.n_per_variant
        pow_sc = power_analysis(
            metric="conversion_rate",
            method="sequential",
            n_per_variant=plan_sc.n_per_variant,
            baseline_rate=0.05,
            relative_mde=0.1,
            cuped_r_squared=r2,
        )
        assert pow_sc.power == pytest.approx(0.8, abs=0.01)

        plan_sa = sequential_duration_arpu(
            baseline_mean=15.0,
            relative_mde=0.05,
            daily_total_traffic=20000,
            baseline_sd=30.0,
            cuped_r_squared=r2,
        )
        base_sa = sequential_duration_arpu(
            baseline_mean=15.0, relative_mde=0.05, daily_total_traffic=20000, baseline_sd=30.0
        )
        assert plan_sa.n_per_variant is not None and base_sa.n_per_variant is not None
        assert plan_sa.n_per_variant < base_sa.n_per_variant
        pow_sa = power_analysis(
            metric="arpu",
            method="sequential",
            n_per_variant=plan_sa.n_per_variant,
            baseline_mean=15.0,
            baseline_sd=30.0,
            relative_mde=0.05,
            cuped_r_squared=r2,
        )
        assert pow_sa.power == pytest.approx(0.8, abs=0.01)

    def test_bayesian_duration_shrinks_with_cuped_r_squared(self) -> None:
        bc0 = bayesian_duration_conversion(
            0.10, 0.15, 2000, max_days=30, sims=120, posterior_draws=600, seed=7
        )
        bc50 = bayesian_duration_conversion(
            0.10,
            0.15,
            2000,
            max_days=30,
            sims=120,
            posterior_draws=600,
            seed=7,
            cuped_r_squared=0.5,
        )
        assert bc50.n_per_variant is not None and bc0.n_per_variant is not None
        assert bc50.n_per_variant < bc0.n_per_variant
        assert bc50.assumptions["cuped_r_squared"] == 0.5

        ba0 = bayesian_duration_arpu(
            baseline_mean=10.0,
            relative_mde=0.15,
            daily_total_traffic=2000,
            baseline_sd=20.0,
            max_expected_loss=0.2,
            max_days=30,
            sims=120,
            posterior_draws=600,
            seed=7,
        )
        ba50 = bayesian_duration_arpu(
            baseline_mean=10.0,
            relative_mde=0.15,
            daily_total_traffic=2000,
            baseline_sd=20.0,
            max_expected_loss=0.2,
            max_days=30,
            sims=120,
            posterior_draws=600,
            seed=7,
            cuped_r_squared=0.5,
        )
        assert ba50.n_per_variant is not None and ba0.n_per_variant is not None
        assert ba50.n_per_variant < ba0.n_per_variant
        assert ba50.assumptions["cuped_r_squared"] == 0.5

    def test_pyproject_cuped_r_squared_precedence_and_ignored_by_analyze(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / "pyproject.toml").write_text(
            "[tool.ablift]\ncuped_r_squared = 0.3\n",
            encoding="utf-8",
        )
        runner = CliRunner()

        # Duration picks up [tool.ablift] cuped_r_squared
        d_cfg = runner.invoke(
            cli,
            [
                "duration",
                "--method",
                "fixed",
                "--baseline-rate",
                "0.05",
                "--relative-mde",
                "0.1",
                "--daily-traffic",
                "10000",
            ],
        )
        assert d_cfg.exit_code == 0, d_cfg.output
        assert json.loads(d_cfg.output)["assumptions"]["cuped_r_squared"] == pytest.approx(0.3)

        # CLI flag overrides [tool.ablift]
        d_cli = runner.invoke(
            cli,
            [
                "duration",
                "--method",
                "fixed",
                "--baseline-rate",
                "0.05",
                "--relative-mde",
                "0.1",
                "--daily-traffic",
                "10000",
                "--cuped-r-squared",
                "0.5",
            ],
        )
        assert d_cli.exit_code == 0, d_cli.output
        assert json.loads(d_cli.output)["assumptions"]["cuped_r_squared"] == pytest.approx(0.5)

        # Power picks up [tool.ablift] cuped_r_squared
        p_cfg = runner.invoke(
            cli,
            [
                "power",
                "--method",
                "fixed",
                "--baseline-rate",
                "0.05",
                "--relative-mde",
                "0.1",
                "--n-per-variant",
                "10000",
            ],
        )
        assert p_cfg.exit_code == 0, p_cfg.output
        assert json.loads(p_cfg.output)["assumptions"]["cuped_r_squared"] == pytest.approx(0.3)

        # analyze ignores cuped_r_squared cleanly (no unknown-key error)
        payload = {
            "experiment_name": "cfg_ignore",
            "method": "fixed",
            "variants": [
                {"name": "control", "visitors": 1000, "conversions": 50, "is_control": True},
                {"name": "treatment", "visitors": 1000, "conversions": 65, "is_control": False},
            ],
        }
        an = runner.invoke(cli, ["analyze", "-"], input=json.dumps(payload))
        assert an.exit_code == 0, an.output


class TestValidationRejections:
    def test_rejects_mixing_single_and_multi_cuped_fields(self) -> None:
        with pytest.raises(ValueError, match="(?i)cannot mix"):
            analyze(
                AnalysisInput(
                    experiment_name="mix",
                    method="fixed",
                    primary_metric="arpu",
                    variants=[
                        VariantInput(
                            name="control",
                            visitors=10,
                            revenue_sum=100.0,
                            revenue_sum_squares=1200.0,
                            covariate_sum=50.0,
                            covariate_sum_squares=300.0,
                            outcome_covariate_sum=550.0,
                            is_control=True,
                        ),
                        VariantInput(
                            name="treatment",
                            visitors=10,
                            revenue_sum=110.0,
                            revenue_sum_squares=1400.0,
                            covariate_sums=[50.0],
                            covariate_gram=[[300.0]],
                            outcome_covariate_sums=[560.0],
                            is_control=False,
                        ),
                    ],
                )
            )

    def test_rejects_asymmetric_and_non_psd_gram_matrices(self) -> None:
        # Asymmetric Gram
        with pytest.raises(ValueError, match="symmetric"):
            compute_multivariate_cuped_adjustment(
                [
                    MultiCupedSums(
                        "control",
                        True,
                        10,
                        100.0,
                        1200.0,
                        [10.0, 20.0],
                        [[50.0, 10.0], [25.0, 80.0]],
                        [110.0, 210.0],
                    ),
                    MultiCupedSums(
                        "treatment",
                        False,
                        10,
                        100.0,
                        1200.0,
                        [10.0, 20.0],
                        [[50.0, 10.0], [10.0, 80.0]],
                        [110.0, 210.0],
                    ),
                ]
            )

        # Pairwise valid but jointly non-PSD augmented Gram (correlations 0.8, 0.8, -0.8 impossible)
        # Centered unit-variance vars: S_yy=10, S_xx=[[10, -8], [-8, 10]], S_xy=[8, 8] -> non-PSD!
        with pytest.raises(ValueError, match="positive semi-definite"):
            compute_multivariate_cuped_adjustment(
                [
                    MultiCupedSums(
                        "control",
                        True,
                        10,
                        0.0,
                        10.0,
                        [0.0, 0.0],
                        [[10.0, -8.0], [-8.0, 10.0]],
                        [8.0, 8.0],
                    ),
                    MultiCupedSums(
                        "treatment",
                        False,
                        10,
                        0.0,
                        10.0,
                        [0.0, 0.0],
                        [[10.0, 0.0], [0.0, 10.0]],
                        [0.0, 0.0],
                    ),
                ]
            )

    def test_rejects_invalid_covariate_names_and_too_many_covariates(self) -> None:
        y_by_arm, x_by_arm = _make_multivariate_dataset(n_control=20, n_treat=20, betas=(1.0, 0.5))
        variants = [
            _agg_variant("control", y_by_arm["control"], x_by_arm["control"], is_control=True),
            _agg_variant(
                "treatment", y_by_arm["treatment"], x_by_arm["treatment"], is_control=False
            ),
        ]
        # Length mismatch
        with pytest.raises(ValueError, match="covariate_names length"):
            validate_analysis_input(
                AnalysisInput(
                    experiment_name="bad_names",
                    method="fixed",
                    primary_metric="arpu",
                    variants=variants,
                    covariate_names=["only_one"],
                )
            )
        # Duplicate names
        with pytest.raises(ValueError, match="Duplicate"):
            validate_analysis_input(
                AnalysisInput(
                    experiment_name="dup_names",
                    method="fixed",
                    primary_metric="arpu",
                    variants=variants,
                    covariate_names=["x", "x"],
                )
            )
        # Too many covariates for sample size: N=6, K=2 -> N-K=4, p=4 (rank 4 -> N-K <= r)
        y_small, x_small = _make_multivariate_dataset(
            n_control=3, n_treat=3, betas=(1.0, 0.5, -0.3, 0.2), seed=9
        )
        with pytest.raises(ValueError, match="too many covariates"):
            analyze(
                AnalysisInput(
                    experiment_name="too_many",
                    method="fixed",
                    primary_metric="arpu",
                    variants=[
                        _agg_variant(
                            "control", y_small["control"], x_small["control"], is_control=True
                        ),
                        _agg_variant(
                            "treatment",
                            y_small["treatment"],
                            x_small["treatment"],
                            is_control=False,
                        ),
                    ],
                )
            )

    def test_cli_rejects_invalid_cuped_folds_and_cuped_r_squared(self, tmp_path: Path) -> None:
        runner = CliRunner()
        y_by_arm, x_by_arm = _make_multivariate_dataset(n_control=30, n_treat=30, betas=(1.0,))
        csv_path = tmp_path / "small.csv"
        _write_row_csv(csv_path, y_by_arm, x_by_arm, cov_names=["x1"])

        # --cuped-folds < 2
        r1 = runner.invoke(
            cli,
            [
                "analyze",
                str(csv_path),
                "--no-config",
                "--method",
                "fixed",
                "--covariate-column",
                "x1",
                "--cuped-folds",
                "1",
            ],
        )
        assert r1.exit_code == 2

        # --cuped-folds without --covariate-column
        r2 = runner.invoke(
            cli,
            ["analyze", str(csv_path), "--no-config", "--method", "fixed", "--cuped-folds", "5"],
        )
        assert r2.exit_code == 2

        # --cuped-folds on JSON input
        json_payload = {
            "experiment_name": "j",
            "method": "fixed",
            "variants": [
                {"name": "control", "visitors": 100, "conversions": 10, "is_control": True},
                {"name": "treatment", "visitors": 100, "conversions": 12, "is_control": False},
            ],
        }
        r3 = runner.invoke(
            cli,
            ["analyze", "-", "--no-config", "--cuped-folds", "5"],
            input=json.dumps(json_payload),
        )
        assert r3.exit_code == 2

        # --cuped-folds with --stratum-column
        r4 = runner.invoke(
            cli,
            [
                "analyze",
                str(csv_path),
                "--no-config",
                "--method",
                "fixed",
                "--stratum-column",
                "x1",
                "--cuped-folds",
                "5",
            ],
        )
        assert r4.exit_code == 2

        # --cuped-folds on aggregated CSV
        agg_csv = tmp_path / "agg.csv"
        agg_csv.write_text(
            "variant,visitors,conversions,is_control\ncontrol,100,10,true\ntreatment,100,12,false\n",
            encoding="utf-8",
        )
        r5 = runner.invoke(
            cli,
            [
                "analyze",
                str(agg_csv),
                "--no-config",
                "--method",
                "fixed",
                "--covariate-column",
                "conversions",
                "--cuped-folds",
                "5",
            ],
        )
        assert r5.exit_code == 2

        # Invalid --cuped-r-squared on duration and power
        for bad in ("-0.1", "1.0", "1.5"):
            rd = runner.invoke(
                cli,
                [
                    "duration",
                    "--method",
                    "fixed",
                    "--baseline-rate",
                    "0.05",
                    "--relative-mde",
                    "0.1",
                    "--daily-traffic",
                    "10000",
                    "--cuped-r-squared",
                    bad,
                ],
            )
            assert rd.exit_code == 1
            assert "cuped_r_squared" in rd.output
            rp = runner.invoke(
                cli,
                [
                    "power",
                    "--method",
                    "fixed",
                    "--baseline-rate",
                    "0.05",
                    "--relative-mde",
                    "0.1",
                    "--n-per-variant",
                    "10000",
                    "--cuped-r-squared",
                    bad,
                ],
            )
            assert rp.exit_code == 1
            assert "cuped_r_squared" in rp.output

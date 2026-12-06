"""Cluster-randomized tests (#182): ratio-metric analysis on one row per cluster, and planning
with a design effect.

Expected values come from statsmodels, scipy or closed forms computed here, never from the
ablift helper under test.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm
from click.testing import CliRunner
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.planning import (
    ClusterDesign,
    bayesian_duration_conversion,
    fixed_horizon_duration_arpu,
    fixed_horizon_duration_conversion,
    sequential_duration_arpu,
    sequential_duration_conversion,
)
from ablift.power import power_analysis
from ablift.schemas import get_schema
from ablift.stats import ratio_mean_and_var

Z975 = float(stats.norm.ppf(0.975))


def _simulate_accounts(seed: int, n_accounts: int = 60) -> list[tuple[str, int, float, int]]:
    """The issue's design: 5 to 80 users per account and an account-level random effect."""
    rng = np.random.default_rng(seed)
    users = []
    for arm, effect in (("control", 0.0), ("treatment", 0.05)):
        for a in range(n_accounts):
            size = int(rng.integers(5, 81))
            account = rng.normal(0.0, 0.5)
            for y in 1.0 + effect + account + rng.normal(0.0, 1.0, size):
                users.append((arm, n_accounts * (arm == "treatment") + a, float(y), size))
    return users


def test_ratio_metric_on_one_row_per_cluster_is_the_statsmodels_cluster_robust_se(
    tmp_path: Path,
) -> None:
    users = _simulate_accounts(seed=182)
    arm = np.array([u[0] == "treatment" for u in users], dtype=float)
    account = np.array([u[1] for u in users])
    y = np.array([u[2] for u in users])

    path = tmp_path / "accounts.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["account_id", "arm", "revenue", "users"])
        for g in np.unique(account):
            rows = account == g
            arm_name = "treatment" if arm[rows][0] else "control"
            writer.writerow([f"acct_{g}", arm_name, float(y[rows].sum()), int(rows.sum())])
    result = CliRunner().invoke(
        cli,
        [
            "analyze",
            str(path),
            "--method",
            "fixed",
            "--columns",
            "variant=arm,numerator=revenue,denominator=users,unit=account_id",
        ],
    )
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out["risk_flags"] == []
    comparison = out["comparisons"][0]
    se = (comparison["ci_high"] - comparison["ci_low"]) / (2 * Z975)

    # Each arm's mean of member rows, clustered by account, with statsmodels' default
    # G / (G - 1) correction: their variances add up to the ratio metric's.
    arm_variances = []
    for a in (0.0, 1.0):
        rows = arm == a
        fit = sm.OLS(y[rows], np.ones(rows.sum())).fit(
            cov_type="cluster", cov_kwds={"groups": account[rows]}
        )
        arm_variances.append(float(fit.bse[0]) ** 2)
    assert se == pytest.approx(math.sqrt(sum(arm_variances)), rel=1e-9)

    # The member-level regression on a treatment dummy gives the same effect; without
    # statsmodels' small-sample factor its variance is each arm's without G / (G - 1).
    design = sm.add_constant(arm)
    crude = sm.OLS(y, design).fit(
        cov_type="cluster", cov_kwds={"groups": account, "use_correction": False}
    )
    assert comparison["absolute_lift"] == pytest.approx(float(crude.params[1]), rel=1e-9)
    g = len(np.unique(account)) // 2
    assert float(crude.bse[1]) ** 2 == pytest.approx(sum(arm_variances) * (g - 1) / g, rel=1e-9)
    clustered = sm.OLS(y, design).fit(cov_type="cluster", cov_kwds={"groups": account})
    assert float(clustered.bse[1]) == pytest.approx(se, rel=0.02)

    # The member-row analysis the issue warns about understates the SE several times over.
    naive = sm.OLS(y, design).fit()
    assert se > 2 * float(naive.bse[1])


@pytest.mark.parametrize(
    ("icc", "m", "cv", "expected"),
    [(0.0, 25.0, 0.0, 1.0), (0.02, 25.0, 0.0, 1.48), (0.1, 11.0, 0.0, 2.0), (1.0, 4.0, 0.0, 4.0)],
)
def test_equal_size_design_effect_is_kish(icc, m, cv, expected) -> None:
    design = ClusterDesign(icc, m, cv)
    assert design.design_effect == pytest.approx(1 + (m - 1) * icc, rel=1e-15)
    assert design.design_effect == pytest.approx(expected, rel=1e-15)
    assert design.summary([100, 100])["design_effect_formula"] == "1 + (m - 1) * icc"


def test_unequal_size_design_effect_is_eldridge() -> None:
    design = ClusterDesign(0.05, 30.0, 2 / 3)
    assert design.design_effect == pytest.approx(1 + ((1 + 4 / 9) * 30 - 1) * 0.05, rel=1e-15)
    assert design.summary([100, 100])["design_effect_formula"] == "1 + ((1 + cv^2) * m - 1) * icc"


@pytest.mark.parametrize(("icc", "cv"), [(0.05, 0.0), (0.05, 2 / 3), (0.2, 2 / 3)])
def test_design_effect_matches_the_ratio_metric_variance(icc: float, cv: float) -> None:
    """Simulated clusters: ablift's ratio variance is sigma**2 * DE / N members."""
    rng = np.random.default_rng(7)
    k = 20_000
    # Sizes alternate 30 - 30 cv and 30 + 30 cv: mean 30 and population cv exactly ``cv``.
    sizes = np.where(np.arange(k) % 2 == 0, 30 * (1 - cv), 30 * (1 + cv)).round().astype(int)
    assert sizes.mean() == 30 and sizes.std() / sizes.mean() == pytest.approx(cv, abs=1e-12)
    sigma = 2.0
    cluster_effect = rng.normal(0.0, sigma * math.sqrt(icc), k)
    members = np.repeat(cluster_effect, sizes) + rng.normal(
        0.0, sigma * math.sqrt(1 - icc), sizes.sum()
    )
    totals = np.add.reduceat(members, np.concatenate(([0], np.cumsum(sizes)[:-1])))
    x = sizes.astype(float)
    _, var = ratio_mean_and_var(
        k, totals.sum(), (totals**2).sum(), x.sum(), (x * x).sum(), (totals * x).sum()
    )
    de = ClusterDesign(icc, 30.0, cv).design_effect
    assert var == pytest.approx(sigma**2 * de / sizes.sum(), rel=0.05)


def _fixed_conversion_n(p1: float, p2: float, de: float, alpha=0.05, power=0.8) -> int:
    """Sample size per arm for the ratio metric's unpooled z-test, times the design effect."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return math.ceil((za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) * de / (p2 - p1) ** 2)


def _ratio_wald_power(n_c: int, n_t: int, p1: float, p2: float, de: float, alpha=0.05) -> float:
    """Power of the ratio metric's two-sided z-test on clusters, from scipy."""
    se = math.sqrt(de * (p1 * (1 - p1) / n_c + p2 * (1 - p2) / n_t))
    z = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.cdf(abs(p2 - p1) / se - z) + stats.norm.cdf(-abs(p2 - p1) / se - z))


@pytest.mark.parametrize(("icc", "m"), [(0.01, 10.0), (0.02, 25.0), (0.1, 50.0), (0.3, 3.5)])
def test_fixed_plans_multiply_the_sample_size_by_the_design_effect(icc: float, m: float) -> None:
    de = 1 + (m - 1) * icc
    design = ClusterDesign(icc, m)
    plan = fixed_horizon_duration_conversion(0.04, 0.1, 50_000, cluster_design=design)
    assert plan.n_per_variant == _fixed_conversion_n(0.04, 0.044, de)
    assert plan.n_per_variant is not None and plan.clustering is not None
    assert plan.clustering["design_effect"] == pytest.approx(de, rel=1e-15)
    assert plan.clustering["clusters_by_variant"] == [math.ceil(plan.n_per_variant / m)] * 2
    assert plan.clustering["clusters_total"] == 2 * math.ceil(plan.n_per_variant / m)

    za, zb = stats.norm.ppf(0.975), stats.norm.ppf(0.8)
    arpu = fixed_horizon_duration_arpu(10.0, 0.05, 50_000, baseline_sd=20.0, cluster_design=design)
    assert arpu.n_per_variant == math.ceil(2 * (za + zb) ** 2 * 20.0**2 * de / 0.5**2)


@pytest.mark.parametrize(("icc", "m"), [(0.02, 25.0), (0.1, 8.0)])
def test_sequential_plans_scale_with_the_design_effect(icc: float, m: float) -> None:
    de = 1 + (m - 1) * icc
    design = ClusterDesign(icc, m)
    # ICC 0 is the same (unpooled, ratio-tau) test on independently randomized members.
    independent_design = ClusterDesign(0.0, m)
    for plan_for in (
        lambda **kw: sequential_duration_conversion(0.04, 0.1, 50_000, **kw),
        lambda **kw: sequential_duration_arpu(10.0, 0.05, 50_000, baseline_sd=20.0, **kw),
    ):
        independent = plan_for(cluster_design=independent_design).n_per_variant
        clustered = plan_for(cluster_design=design).n_per_variant
        assert independent is not None and clustered is not None
        # n is the smallest integer reaching the boundary variance, so ceil(DE * n_exact).
        assert de * (independent - 1) < clustered <= math.ceil(de * independent)


@pytest.mark.parametrize("split", [None, [0.9, 0.1], [0.1, 0.9]])
def test_clustered_conversion_plans_reach_power_in_the_ratio_test(split) -> None:
    """The pooled two-proportion formula under-powers the ratio test at uneven splits."""
    design = ClusterDesign(0.02, 25.0)
    plan = fixed_horizon_duration_conversion(
        0.01, 0.5, 20_000, expected_split=split, cluster_design=design
    )
    assert plan.n_by_variant is not None
    n_c, n_t = plan.n_by_variant
    achieved = _ratio_wald_power(n_c, n_t, 0.01, 0.015, design.design_effect)
    assert 0.8 <= achieved < 0.801
    res = power_analysis(
        metric="conversion_rate",
        method="fixed",
        n_total=sum(plan.n_by_variant),
        expected_split=split,
        relative_mde=0.5,
        baseline_rate=0.01,
        cluster_design=design,
    )
    assert res.power == pytest.approx(achieved, rel=1e-9)


def test_clustered_conversion_plans_use_the_ratio_default_tau() -> None:
    """The ratio metric's default tau has no 1e-6 floor, unlike conversion_rate's."""
    design = ClusterDesign(0.02, 25.0)
    plan = sequential_duration_conversion(1e-7, 4.0, 10**7, cluster_design=design)
    assert plan.assumptions["sequential_tau"] == pytest.approx(0.05 * (1e-7 + 5e-7), rel=1e-12)
    unclustered = sequential_duration_conversion(1e-7, 4.0, 10**7)
    assert unclustered.assumptions["sequential_tau"] == 1e-6
    res = power_analysis(
        metric="conversion_rate",
        method="sequential",
        n_per_variant=plan.n_per_variant,
        relative_mde=4.0,
        baseline_rate=1e-7,
        cluster_design=design,
    )
    assert res.assumptions["sequential_tau"] == plan.assumptions["sequential_tau"]
    assert 0.8 <= res.power < 0.81


def test_cuped_does_not_combine_with_a_cluster_design() -> None:
    """The ratio metric takes no CUPED covariates, and CUPED changes the ICC anyway."""
    with pytest.raises(ValueError, match="cuped_r_squared does not apply"):
        fixed_horizon_duration_conversion(
            0.04, 0.1, 50_000, cuped_r_squared=0.3, cluster_design=ClusterDesign(0.02, 25.0)
        )
    with pytest.raises(ValueError, match="cuped_r_squared does not apply"):
        power_analysis(
            metric="arpu",
            method="fixed",
            n_per_variant=1000,
            relative_mde=0.1,
            baseline_mean=1.0,
            baseline_sd=1.0,
            cuped_r_squared=0.3,
            cluster_design=ClusterDesign(0.02, 25.0),
        )


def test_power_with_clusters_matches_statsmodels_at_the_effective_size() -> None:
    design = ClusterDesign(0.05, 20.0, 0.5)
    de = design.design_effect
    res = power_analysis(
        metric="arpu",
        method="fixed",
        n_per_variant=4_000,
        relative_mde=0.1,
        baseline_mean=10.0,
        baseline_sd=10.0,
        cluster_design=design,
    )
    expected = NormalIndPower().power(effect_size=0.1 / math.sqrt(de), nobs1=4_000, alpha=0.05)
    assert res.power == pytest.approx(expected, rel=1e-9)
    assert res.clustering is not None
    assert res.clustering["clusters_by_variant"] == [200, 200]


@pytest.mark.parametrize("method", ["fixed", "sequential"])
def test_duration_round_trips_through_power_with_clusters(method: str) -> None:
    design = ClusterDesign(0.03, 15.0, 0.4)
    planner = (
        sequential_duration_conversion
        if method == "sequential"
        else (fixed_horizon_duration_conversion)
    )
    plan = planner(0.05, 0.1, 20_000, cluster_design=design)
    assert plan.n_per_variant is not None
    achieved = power_analysis(
        metric="conversion_rate",
        method=method,
        n_per_variant=plan.n_per_variant,
        relative_mde=0.1,
        baseline_rate=0.05,
        cluster_design=design,
    ).power
    assert 0.8 <= achieved < 0.8005


def test_no_design_effect_leaves_arpu_plans_unchanged() -> None:
    unit = ClusterDesign(0.0, 1.0)
    for planner in (fixed_horizon_duration_arpu, sequential_duration_arpu):
        base = planner(10.0, 0.05, 50_000, baseline_sd=20.0)
        same = planner(10.0, 0.05, 50_000, baseline_sd=20.0, cluster_design=unit)
        assert (same.n_by_variant, same.diagnostics) == (base.n_by_variant, base.diagnostics)
        assert base.clustering is None and same.clustering is not None


@pytest.mark.slow
def test_a_tiny_cuped_r_squared_keeps_the_normal_bayesian_model() -> None:
    """1 - 1e-20 rounds to 1, but a CUPED plan still simulates the CUPED analysis (13 days)."""
    plan = bayesian_duration_conversion(0.04, 0.1, 5_000, cuped_r_squared=1e-20)
    assert plan.estimated_days == 13.0


@pytest.mark.slow
def test_bayesian_plan_with_clusters_needs_more_days() -> None:
    base = bayesian_duration_conversion(0.05, 0.2, 5_000, max_days=120)
    clustered = bayesian_duration_conversion(
        0.05, 0.2, 5_000, max_days=120, cluster_design=ClusterDesign(0.02, 20.0)
    )
    assert base.estimated_days is not None and clustered.estimated_days is not None
    assert clustered.estimated_days > base.estimated_days
    assert clustered.clustering is not None
    assert clustered.clustering["clusters_by_variant"] == [
        math.ceil(n / 20.0) for n in clustered.n_by_variant or []
    ]


def _invoke(*args: str):
    return CliRunner().invoke(cli, list(args))


DURATION = ("duration", "--method", "fixed", "--baseline-rate", "0.04", "--relative-mde", "0.1")
POWER = ("power", "--method", "fixed", "--baseline-rate", "0.04", "--n-per-variant", "3000")


def test_cli_outputs_a_schema_valid_clustering_block() -> None:
    clustered = _invoke(
        *DURATION, "--daily-traffic", "50000", "--icc", "0.02", "--cluster-size", "25"
    )
    assert clustered.exit_code == 0, clustered.output
    out = json.loads(clustered.output)
    validate_json_schema(out, get_schema("duration-output"))
    assert out["n_per_variant"] == _fixed_conversion_n(0.04, 0.044, 1.48)
    assert out["clustering"]["clusters_by_variant"] == [math.ceil(out["n_per_variant"] / 25)] * 2

    power = _invoke(*POWER, "--icc", "0.02", "--cluster-size", "25", "--cluster-size-cv", "0.6")
    assert power.exit_code == 0, power.output
    out = json.loads(power.output)
    validate_json_schema(out, get_schema("power-output"))
    assert out["clustering"]["design_effect"] == pytest.approx(1 + (1.36 * 25 - 1) * 0.02)
    assert out["clustering"]["clusters_total"] == 240

    for plain in (_invoke(*DURATION, "--daily-traffic", "50000"), _invoke(*POWER)):
        assert plain.exit_code == 0, plain.output
        assert json.loads(plain.output)["clustering"] is None


def test_duration_reads_clustering_from_input(tmp_path: Path) -> None:
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            {
                "method": "sequential",
                "baseline_rate": 0.04,
                "relative_mde": 0.1,
                "daily_traffic": 50_000,
                "icc": 0.02,
                "cluster_size": 25,
                "cluster_size_cv": 0.5,
            }
        )
    )
    from_file = _invoke("duration", "--input", str(path))
    assert from_file.exit_code == 0, from_file.output
    out = json.loads(from_file.output)
    validate_json_schema(out, get_schema("duration-output"))
    assert out["clustering"]["cluster_size_cv"] == 0.5
    flags = _invoke("duration", "--input", str(path), "--icc", "0.05", "--cluster-size-cv", "0")
    assert json.loads(flags.output)["clustering"]["design_effect"] == pytest.approx(2.2)


@pytest.mark.parametrize(
    ("extra", "code", "message"),
    [
        (("--icc", "0.02"), 2, "--icc needs --cluster-size"),
        (("--cluster-size", "25"), 2, "--cluster-size needs --icc"),
        (("--cluster-size-cv", "0.5"), 2, "--cluster-size-cv needs --icc and --cluster-size"),
        (("--icc", "1.5", "--cluster-size", "25"), 1, "icc must be in [0, 1]"),
        (("--icc", "0.02", "--cluster-size", "0.5"), 1, "cluster_size"),
        (
            ("--icc", "0.02", "--cluster-size", "25", "--cluster-size-cv", "-1"),
            1,
            "cluster_size_cv",
        ),
        (("--icc", "nan", "--cluster-size", "25"), 1, "icc must be in [0, 1]"),
        (
            ("--icc", "0.02", "--cluster-size", "25", "--cuped-r-squared", "0.3"),
            1,
            "cuped_r_squared does not apply",
        ),
    ],
)
def test_cli_rejects_incomplete_or_out_of_range_clustering(extra, code, message) -> None:
    for base in ((*DURATION, "--daily-traffic", "50000"), POWER):
        result = _invoke(*base, *extra)
        assert result.exit_code == code, result.output
        assert message in result.output


def test_group_sequential_duration_rejects_cluster_settings(tmp_path) -> None:
    # Its ratio analysis counts clusters toward --max-n-total, so a member-count plan would not fit.
    base = ("duration", "--method", "group-sequential", "--baseline-rate", "0.04")
    base = (*base, "--relative-mde", "0.1", "--daily-traffic", "50000")
    flags = _invoke(*base, "--icc", "0.02", "--cluster-size", "25")
    assert flags.exit_code == 2, flags.output
    assert "Not used by --method group-sequential: --icc, --cluster-size" in flags.output
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"icc": 0.02, "cluster_size": 25}))
    from_file = _invoke(*base, "--input", str(path))
    assert from_file.exit_code == 2, from_file.output
    assert "--icc, --cluster-size" in from_file.output

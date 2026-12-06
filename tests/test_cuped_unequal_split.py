"""CUPED with an unequal split and a slope that differs by arm (issue #169).

One pooled within-arm slope is fitted almost entirely on the larger arm. When the smaller arm's
slope differs, subtracting it there adds variance, and the smaller arm carries most of the
variance of the difference, so the interval came out wider than without the covariate while
``variance_reduction_pct`` reported the within-arm R^2 (64%). Each arm now has its own slope
(Lin 2013), which is asymptotically never less precise than the unadjusted difference.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import statsmodels.api as sm
from click.testing import CliRunner
from scipy import stats as scipy_stats

from ablift.cli import cli
from ablift.engine import analyze, parse_payload
from ablift.stats import (
    CupedSums,
    MultiCupedSums,
    compute_cross_fitted_cuped,
    compute_cuped_adjustment,
    compute_multivariate_cuped_adjustment,
)

Arms = list[tuple[str, np.ndarray, np.ndarray]]


def _issue_arms(seed: int = 7) -> Arms:
    """The issue's ``make_lin.py``: 90/10, slope 1.0 in control and 0.3 in treatment, effect 3."""
    rng = np.random.default_rng(seed)
    nc, nt = 45000, 5000
    xc = rng.normal(10, 3, nc)
    xt = rng.normal(10, 3, nt)
    yc = 1.0 * xc + rng.normal(0, 2, nc)
    yt = 3.0 + 0.3 * xt + 7.0 + rng.normal(0, 2, nt)
    return [("control", yc, xc), ("treatment", yt, xt)]


def _three_arms(seed: int = 5) -> Arms:
    """A large control and two small arms whose slopes straddle it (0 and 2 against 1)."""
    rng = np.random.default_rng(seed)
    out = []
    for name, size, slope in (("control", 40000, 1.0), ("b", 2000, 0.0), ("c", 2000, 2.0)):
        x = rng.normal(5, 2, size)
        out.append((name, 4.0 + slope * x + rng.normal(0, 1.5, size), x))
    return out


def _payload(arms: Arms, *, cuped: bool = True) -> dict[str, Any]:
    variants = []
    for i, (name, y, x) in enumerate(arms):
        variant: dict[str, Any] = {
            "name": name,
            "is_control": i == 0,
            "visitors": int(y.size),
            "revenue_sum": float(y.sum()),
            "revenue_sum_squares": float((y * y).sum()),
        }
        if cuped:
            variant["covariate_sum"] = float(x.sum())
            variant["covariate_sum_squares"] = float((x * x).sum())
            variant["outcome_covariate_sum"] = float((y * x).sum())
        variants.append(variant)
    return {"method": "fixed", "primary_metric": "arpu", "correction": "none", "variants": variants}


def _run(arms: Arms, *, cuped: bool = True) -> dict[str, Any]:
    return analyze(parse_payload(_payload(arms, cuped=cuped))).to_dict()


def _se(comparison: dict[str, Any]) -> float:
    """Standard error behind a fixed-horizon interval at alpha 0.05."""
    t_crit = scipy_stats.t.ppf(0.975, comparison["degrees_of_freedom"])
    return (comparison["ci_high"] - comparison["ci_low"]) / (2.0 * t_crit)


def _width(comparison: dict[str, Any]) -> float:
    return comparison["ci_high"] - comparison["ci_low"]


def _lin(arms: Arms) -> tuple[Any, np.ndarray, np.ndarray]:
    """Statsmodels fit of ``y ~ arm * (x - x_bar)`` with HC2 errors, plus ``x`` and arm codes."""
    y = np.concatenate([a[1] for a in arms])
    x = np.concatenate([a[2] for a in arms])
    arm = np.repeat(np.arange(len(arms)), [a[1].size for a in arms])
    x_c = x - x.mean()
    dummies = (arm[:, None] == np.arange(1, len(arms))[None, :]).astype(float)
    design = np.column_stack([np.ones_like(y), dummies, x_c, dummies * x_c[:, None]])
    return sm.OLS(y, design).fit(cov_type="HC2"), x, arm


def test_issue_command_no_longer_widens_the_interval(tmp_path: Path) -> None:
    """The issue's two commands, on its rows: CUPED now narrows the interval."""
    path = tmp_path / "lin.csv"
    lines = ["arm,revenue,pre_revenue"]
    for name, y, x in _issue_arms():
        lines += [f"{name},{yi:.6f},{xi:.6f}" for yi, xi in zip(y, x, strict=True)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    base = [
        "analyze",
        str(path),
        "--no-config",
        "--method",
        "fixed",
        "--primary-metric",
        "arpu",
        "--expected-split",
        "90,10",
        "--columns",
        "variant=arm,outcome=revenue",
    ]
    runs = []
    for extra in ([], ["--covariate-column", "pre_revenue"]):
        res = CliRunner().invoke(cli, base + extra)
        assert res.exit_code == 0, res.output
        runs.append(json.loads(res.output))
    plain, adjusted = (run["comparisons"][0] for run in runs)
    cuped = runs[1]["analysis_settings"]["input_interpretation"]["cuped"]

    # Before: [2.859, 3.016] against [2.948, 3.086] unadjusted, with variance_reduction_pct 63.8.
    assert _width(adjusted) < 0.9 * _width(plain)
    assert adjusted["ci_low"] < 3.0 < adjusted["ci_high"]
    # The realised fall in the variance of the difference, not the within-arm R^2.
    realised = 100.0 * (1.0 - _se(adjusted) ** 2 / _se(plain) ** 2)
    assert cuped["variance_reduction_pct"] == pytest.approx(realised, rel=1e-6)
    assert 15.0 < cuped["variance_reduction_pct"] < 30.0
    assert cuped["theta_by_arm"] == pytest.approx({"control": 1.0, "treatment": 0.3}, abs=0.03)
    assert cuped["theta"] == cuped["theta_by_arm"]["control"]


@pytest.mark.parametrize("arms", [_issue_arms(), _three_arms()], ids=["90-10", "three-arms"])
def test_matches_statsmodels_interacted_ancova(arms: Arms) -> None:
    """Lifts and slopes are those of ``y ~ arm * (x - x_bar)``; each comparison's standard error
    is that fit's HC2 one plus ``(theta_j - theta_c)^2 Var(x) / N``.

    HC2 holds the pooled covariate mean fixed (the effect in this sample). The effect in the
    population also carries the chance shift of that mean, which moves each arm's adjusted mean
    by its own slope times the shift.
    """
    fit, x, arm = _lin(arms)
    k = len(arms)
    result = _run(arms)
    cuped = result["analysis_settings"]["input_interpretation"]["cuped"]
    control_slope = fit.params[k]
    assert cuped["theta"] == pytest.approx(control_slope, rel=1e-9)
    for j, comparison in enumerate(result["comparisons"], start=1):
        interaction = fit.params[k + j]
        assert cuped["theta_by_arm"][arms[j][0]] == pytest.approx(
            control_slope + interaction, rel=1e-9, abs=1e-12
        )
        assert comparison["absolute_lift"] == pytest.approx(fit.params[j], rel=1e-9)
        within_x_var = sum(np.var(x[arm == a]) * np.sum(arm == a) for a in range(k)) / (x.size - k)
        lin_se = np.sqrt(fit.bse[j] ** 2 + interaction**2 * within_x_var / x.size)
        assert _se(comparison) == pytest.approx(lin_se, rel=2e-3)


def test_no_comparison_is_less_precise_than_unadjusted() -> None:
    """No single slope suits arm b (slope 0) and arm c (slope 2) against the control (1)."""
    arms = _three_arms()
    plain = _run(arms, cuped=False)["comparisons"]
    adjusted = _run(arms)["comparisons"]
    pooled_slope = sum(np.sum((x - x.mean()) * (y - y.mean())) for _, y, x in arms) / sum(
        np.sum((x - x.mean()) ** 2) for _, _, x in arms
    )

    def pooled_var(arm: tuple[str, np.ndarray, np.ndarray]) -> float:
        _, y, x = arm
        return float(np.var(y - pooled_slope * x, ddof=1) / y.size)

    for treatment, a, p in zip(arms[1:], adjusted, plain, strict=True):
        assert _se(a) < _se(p)
        assert _se(a) ** 2 < pooled_var(arms[0]) + pooled_var(treatment)
    # The pooled slope (about 1) more than doubled the variance of b against the control.
    assert pooled_var(arms[0]) + pooled_var(arms[1]) > 2.0 * _se(plain[0]) ** 2


def test_cross_fitting_keeps_the_gain() -> None:
    arms = _issue_arms()
    in_sample = _run(arms)["analysis_settings"]["input_interpretation"]["cuped"]
    _, cross_fit = compute_cross_fitted_cuped(
        [(name, i == 0, y, x) for i, (name, y, x) in enumerate(arms)], n_folds=5, seed=7
    )
    assert cross_fit["variance_reduction_pct"] == pytest.approx(
        in_sample["variance_reduction_pct"], abs=0.5
    )
    assert cross_fit["theta_by_arm"] == pytest.approx(in_sample["theta_by_arm"], abs=0.01)


def test_slope_difference_term_does_not_depend_on_covariate_units() -> None:
    """Covariates in units 1e10 apart: the ``d' S_x d / N`` term must not lose the small ones."""
    rng = np.random.default_rng(193)
    cov = np.full((3, 3), 0.35) + 0.65 * np.eye(3)
    xs = [rng.multivariate_normal(np.zeros(3), cov, n) for n in (900, 100)]
    ys = [
        10.0 + x @ np.full(3, b) + rng.normal(0.0, 0.1, len(x))
        for x, b in zip(xs, (1.0, -1.0), strict=True)
    ]

    def treatment_var(scale: np.ndarray) -> float:
        arms, _ = compute_multivariate_cuped_adjustment(
            [
                MultiCupedSums(
                    name,
                    name == "control",
                    y.size,
                    float(y.sum()),
                    float(y @ y),
                    (x * scale).sum(axis=0).tolist(),
                    ((x * scale).T @ (x * scale)).tolist(),
                    ((x * scale).T @ y).tolist(),
                )
                for name, y, x in zip(("control", "treatment"), ys, xs, strict=True)
            ]
        )
        return arms["treatment"].var

    unit = treatment_var(np.ones(3))
    assert treatment_var(np.array([1e-4, 1e-4, 1e6])) == pytest.approx(unit, rel=1e-6)


def test_equal_split_and_equal_slopes_change_little() -> None:
    """With one true slope the per-arm and pooled adjustments agree up to sampling noise."""
    rng = np.random.default_rng(3)
    arms = []
    for name in ("control", "treatment"):
        x = rng.normal(10, 3, 20000)
        arms.append((name, 0.8 * x + rng.normal(0, 2, x.size), x))
    pooled = sm.OLS(
        np.concatenate([y for _, y, _ in arms]),
        np.column_stack(
            [
                np.ones(40000),
                np.repeat([0.0, 1.0], 20000),
                np.concatenate([x for _, _, x in arms]),
            ]
        ),
    ).fit()
    comparison = _run(arms)["comparisons"][0]
    assert comparison["absolute_lift"] == pytest.approx(pooled.params[1], abs=0.05 * pooled.bse[1])
    assert _se(comparison) == pytest.approx(pooled.bse[1], rel=2e-3)


def _sums(name: str, is_control: bool, y: np.ndarray, x: np.ndarray) -> CupedSums:
    return CupedSums(
        name,
        is_control,
        y.size,
        float(y.sum()),
        float(y @ y),
        float(x.sum()),
        float(x @ x),
        float(x @ y),
    )


@pytest.mark.slow
def test_interval_covers_the_effect_under_an_unequal_split() -> None:
    """The extra ``(theta_t - theta_c)^2 Var(x) / N`` term is needed for nominal coverage."""
    rng = np.random.default_rng(29)
    nc, nt, reps = 1800, 200, 4000
    lifts, variances = np.empty(reps), np.empty(reps)
    for r in range(reps):
        xc, xt = rng.normal(10, 3, nc), rng.normal(10, 3, nt)
        yc = 1.0 * xc + rng.normal(0, 2, nc)
        yt = 3.0 + 0.3 * xt + 7.0 + rng.normal(0, 2, nt)
        arms, _ = compute_cuped_adjustment(
            [_sums("control", True, yc, xc), _sums("treatment", False, yt, xt)]
        )
        lifts[r] = arms["treatment"].mean - arms["control"].mean
        variances[r] = arms["treatment"].var / nt + arms["control"].var / nc
    # The true effect is 3 + 7 + (0.3 - 1.0) * 10 = 3.
    covered = np.abs(lifts - 3.0) <= 1.96 * np.sqrt(variances)
    assert 0.94 <= covered.mean() <= 0.96, covered.mean()
    assert np.mean(variances) == pytest.approx(np.var(lifts), rel=0.06)


def _bayesian(arms: Arms, samples: int, seed: int) -> dict[str, Any]:
    payload = _payload(arms) | {"method": "bayesian", "samples": samples, "random_seed": seed}
    return analyze(parse_payload(payload)).to_dict()


def test_probability_best_shares_the_pooled_mean_shift() -> None:
    """Slopes +10 and -10 about a flat control: whichever way the pooled covariate mean moves,
    one treatment rises above the control, so the control is almost never best."""
    rng = np.random.default_rng(13)
    arms: Arms = []
    for name, size, slope in (("control", 9000, 0.0), ("b", 500, 10.0), ("c", 500, -10.0)):
        x = rng.normal(0.0, 1.0, size)
        arms.append((name, 5.0 + slope * x + rng.normal(0.0, 0.01, size), x))
    # Tie the adjusted means, so only the covariance between the lifts decides.
    for _ in range(2):
        rates = [c["treatment_rate"] - c["control_rate"] for c in _run(arms)["comparisons"]]
        arms = [arms[0]] + [(n, y - r, x) for (n, y, x), r in zip(arms[1:], rates, strict=True)]
    best = {a["variant"]: a["probability_best"] for a in _bayesian(arms, 20000, 7)["bayesian_arms"]}
    # The joint normal reference is about 0.001, 0.5, 0.5; independent shifts gave 0.25.
    assert best["control"] < 0.02
    assert best["b"] == pytest.approx(0.5, abs=0.03)
    assert best["c"] == pytest.approx(0.5, abs=0.03)


@pytest.mark.slow
def test_bayesian_relative_interval_covers_with_unequal_slopes() -> None:
    """The relative lift divides by the unadjusted control mean, which moves with the pooled
    covariate mean through the control's slope: the draws must share that shift."""
    rng = np.random.default_rng(31)
    reps, covered = 600, 0
    for r in range(reps):
        xc, xt = rng.normal(0.0, 3.0, 900), rng.normal(0.0, 3.0, 100)
        yc = 10.0 + 1.0 * xc + rng.normal(0.0, 0.1, xc.size)
        yt = 20.0 - 1.0 * xt + rng.normal(0.0, 0.1, xt.size)
        comparison = _bayesian([("control", yc, xc), ("treatment", yt, xt)], 2000, r)[
            "comparisons"
        ][0]
        covered += comparison["relative_ci_low"] <= 1.0 <= comparison["relative_ci_high"]
    # 84.6% when the denominator's shift was drawn independently of the lift's.
    assert covered / reps >= 0.925, covered / reps

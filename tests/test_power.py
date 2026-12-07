"""`ablift power`: achieved power and minimum detectable effect for a fixed sample size."""

from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportions_ztest

from ablift.cli import cli
from ablift.planning import (
    fixed_horizon_duration_conversion,
    sequential_duration_arpu,
)
from ablift.power import power_analysis


def run(*args: str):
    if "--method" not in args:
        args = ("--method", "fixed", *args)
    return CliRunner().invoke(cli, ["power", *args])


@pytest.mark.parametrize(("n", "d"), [(500, 0.3), (50_000, 0.02)])
def test_means_power_matches_statsmodels(n, d):
    # Cohen's d = delta / sd with baseline 100, sd 100: relative_mde == d.
    res = power_analysis(
        metric="arpu",
        method="fixed",
        n_per_variant=n,
        relative_mde=d,
        baseline_mean=100.0,
        baseline_sd=100.0,
    )
    expected = NormalIndPower().power(effect_size=d, nobs1=n, alpha=0.05, ratio=1.0)
    assert res.power == pytest.approx(expected, abs=1e-9)


def test_conversion_power_matches_simulated_z_test():
    n, p1, mde = 4_000, 0.08, 0.2
    res = power_analysis(
        metric="conversion_rate",
        method="fixed",
        n_per_variant=n,
        relative_mde=mde,
        baseline_rate=p1,
    )
    rng = np.random.default_rng(11)
    sims = 4_000
    x1 = rng.binomial(n, p1, size=sims)
    x2 = rng.binomial(n, p1 * (1 + mde), size=sims)
    rejections = sum(
        proportions_ztest([b, a], [n, n])[1] <= 0.05 for a, b in zip(x1, x2, strict=True)
    )
    # Seeded; 4000 sims give a Monte Carlo SE <= 0.5 / sqrt(4000) ~= 0.008, so 0.025 ~ 3 SE.
    assert res.power == pytest.approx(rejections / sims, abs=0.025)


@pytest.mark.parametrize(
    ("plan", "kwargs", "method", "metric"),
    [
        (fixed_horizon_duration_conversion, {"baseline_rate": 0.08}, "fixed", "conversion_rate"),
        (
            sequential_duration_arpu,
            {"baseline_mean": 12.5, "baseline_sd": 25.0},
            "sequential",
            "arpu",
        ),
    ],
)
def test_round_trips_with_duration(plan, kwargs, method, metric):
    """duration's n gives back ~80% power, and power's MDE at that n is the planned MDE."""
    n = plan(relative_mde=0.1, daily_total_traffic=10_000, **kwargs).n_per_variant
    achieved = power_analysis(
        metric=metric, method=method, n_per_variant=n, relative_mde=0.1, **kwargs
    )
    assert achieved.power == pytest.approx(0.8, abs=0.003)
    mde = power_analysis(metric=metric, method=method, n_per_variant=n, power=0.8, **kwargs)
    assert mde.relative_mde == pytest.approx(0.1, rel=0.01)
    assert mde.power == pytest.approx(0.8, abs=1e-6)


def test_bonferroni_lowers_power_for_more_variants():
    two, four = (
        power_analysis(
            metric="conversion_rate",
            method="fixed",
            n_per_variant=10_000,
            relative_mde=0.1,
            baseline_rate=0.08,
            n_variants=k,
        ).power
        for k in (2, 4)
    )
    assert four < two


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            [
                "--baseline-rate",
                "0.08",
                "--n-per-variant",
                "100",
                "--relative-mde",
                "0.1",
                "--power",
                "0.9",
            ],
            "not both",
        ),
        (
            ["--baseline-rate", "0.08", "--n-per-variant", "100", "--sequential-tau", "0.01"],
            "only applies to --method sequential",
        ),
        (
            ["--metric", "arpu", "--baseline-mean", "10", "--n-per-variant", "100"],
            "one of --baseline-sd or --baseline-cv",
        ),
    ],
)
def test_cli_usage_errors(args, message):
    res = run(*args)
    assert res.exit_code == 2
    assert message in res.output


def test_unreachable_power_is_a_clean_error():
    res = run("--baseline-rate", "0.5", "--n-per-variant", "3")
    assert res.exit_code == 1
    assert "increase the sample size" in res.output


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"n_variants": 1}, "n_variants must be at least 2"),
        ({"alpha": 1.0}, "alpha must be in"),
        ({"n_per_variant": 1}, "n_per_variant must be at least 2"),
        ({"n_total": 20_000}, "exactly one of n_per_variant or n_total"),
        ({"baseline_rate": None}, "baseline_rate is required"),
        ({"method": "sequential", "sequential_tau": -1.0}, "sequential_tau must be positive"),
    ],
)
def test_power_analysis_rejects_invalid_arguments(overrides: dict[str, Any], message: str) -> None:
    kwargs: dict[str, Any] = {
        "metric": "conversion_rate",
        "method": "fixed",
        "n_per_variant": 10_000,
        "relative_mde": 0.1,
        "baseline_rate": 0.05,
        **overrides,
    }
    with pytest.raises(ValueError, match=message):
        power_analysis(**kwargs)

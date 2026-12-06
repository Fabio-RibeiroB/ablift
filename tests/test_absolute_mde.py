"""`--absolute-mde` for `ablift duration` and `ablift power` (#181)."""

import json
import math
from pathlib import Path

import pytest
from click.testing import CliRunner
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import samplesize_proportions_2indep_onetail
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.planning import (
    bayesian_duration_arpu,
    fixed_horizon_duration_arpu,
    fixed_horizon_duration_conversion,
    sequential_duration_arpu,
    sequential_duration_conversion,
)
from ablift.power import power_analysis
from ablift.schemas import get_schema

ZERO_ARPU = ["--metric", "arpu", "--baseline-mean", "0", "--baseline-sd", "5"]


def invoke(*args: str):
    return CliRunner().invoke(cli, list(args))


def ok(*args: str) -> dict:
    result = invoke(*args)
    assert result.exit_code == 0, result.output
    out = json.loads(result.stdout)
    assert not validate_json_schema(out, get_schema(f"{args[0]}-output"))
    return out


def test_issue_example_plans_a_zero_baseline_from_the_absolute_difference():
    out = ok(
        "duration", "--method", "fixed", *ZERO_ARPU, "--absolute-mde", "0.25",
        "--daily-traffic", "1000",
    )  # fmt: skip
    expected = NormalIndPower().solve_power(effect_size=0.25 / 5, alpha=0.05, power=0.8)
    assert out["n_per_variant"] == math.ceil(expected)
    assert out["assumptions"]["absolute_mde"] == 0.25
    assert out["assumptions"]["relative_mde"] is None
    assert out["diagnostics"]["absolute_delta"] == 0.25


def test_relative_mde_at_a_zero_baseline_points_to_absolute_mde():
    result = invoke(
        "duration", "--method", "fixed", *ZERO_ARPU, "--relative-mde", "0.05",
        "--daily-traffic", "1000",
    )  # fmt: skip
    assert result.exit_code == 1
    assert "--absolute-mde" in result.output


@pytest.mark.parametrize("command", ["duration", "power"])
def test_relative_and_absolute_mde_are_mutually_exclusive(command: str):
    size = ["--daily-traffic", "1000"] if command == "duration" else ["--n-per-variant", "1000"]
    result = invoke(
        command, "--method", "fixed", "--baseline-rate", "0.04", "--relative-mde", "0.05",
        "--absolute-mde", "0.002", *size,
    )  # fmt: skip
    assert result.exit_code == 2
    assert "Specify either --relative-mde or --absolute-mde, not both." in result.output


def test_duration_needs_one_of_relative_or_absolute_mde():
    result = invoke(
        "duration", "--method", "fixed", "--baseline-rate", "0.04", "--daily-traffic", "1000"
    )
    assert result.exit_code == 2
    assert "--relative-mde (or --absolute-mde)" in result.output


@pytest.mark.parametrize(
    ("baseline", "absolute", "n_variants"),
    [(0.04, 0.002, 2), (0.04, 0.002, 3), (0.10, -0.01, 2), (0.5, 0.02, 2)],
)
def test_fixed_conversion_absolute_mde_matches_statsmodels(
    baseline: float, absolute: float, n_variants: int
):
    plan = fixed_horizon_duration_conversion(
        baseline, None, 50_000, n_variants=n_variants, absolute_mde=absolute
    )
    expected = samplesize_proportions_2indep_onetail(
        diff=absolute,
        prop2=baseline,
        power=0.8,
        ratio=1,
        alpha=0.05 / (n_variants - 1),
        alternative="two-sided",
    )
    assert plan.n_per_variant == math.ceil(expected)
    assert plan.diagnostics["p_treatment"] == baseline + absolute
    assert plan.assumptions["relative_mde"] == pytest.approx(absolute / baseline)


@pytest.mark.parametrize("mean", [0.0, -3.0, 12.5, 1e6])
@pytest.mark.parametrize(("sd", "absolute"), [(5.0, 0.25), (25.0, -1.0)])
@pytest.mark.parametrize("split", [None, (0.9, 0.1)])
def test_fixed_arpu_absolute_mde_matches_statsmodels(mean, sd, absolute, split):
    plan = fixed_horizon_duration_arpu(
        mean, None, 50_000, baseline_sd=sd, absolute_mde=absolute, expected_split=split
    )
    assert plan.n_by_variant is not None
    if split is None:
        expected = NormalIndPower().solve_power(
            effect_size=abs(absolute) / sd, alpha=0.05, power=0.8
        )
        assert plan.n_per_variant == pytest.approx(math.ceil(expected), abs=1)
    else:
        # statsmodels sizes arm 1 with nobs2 = ratio * nobs1: the control arm and the treatment.
        n_c, n_t = plan.n_by_variant
        achieved = NormalIndPower().power(
            effect_size=abs(absolute) / sd, nobs1=n_c, alpha=0.05, ratio=n_t / n_c
        )
        assert achieved >= 0.8 - 1e-9
        smaller = NormalIndPower().power(
            effect_size=abs(absolute) / sd, nobs1=n_c * 0.995, alpha=0.05, ratio=n_t / n_c
        )
        assert smaller < 0.8
    assert plan.diagnostics["mean_treatment"] == mean + absolute


def test_absolute_and_relative_give_the_same_plan_when_both_are_defined():
    for planner in (fixed_horizon_duration_conversion, sequential_duration_conversion):
        rel = planner(0.04, 0.05, 50_000)
        absolute = planner(0.04, None, 50_000, absolute_mde=0.002)
        assert absolute.n_per_variant == pytest.approx(rel.n_per_variant, abs=1)
    for planner in (fixed_horizon_duration_arpu, sequential_duration_arpu):
        rel = planner(12.5, 0.05, 50_000, baseline_sd=25.0)
        absolute = planner(12.5, None, 50_000, baseline_sd=25.0, absolute_mde=0.625)
        assert absolute.n_per_variant == rel.n_per_variant


def test_conversion_absolute_mde_must_keep_the_rate_inside_zero_one():
    with pytest.raises(ValueError, match=r"absolute_mde \+0.97.*outside \(0, 1\)"):
        fixed_horizon_duration_conversion(0.04, None, 50_000, absolute_mde=0.97)
    with pytest.raises(ValueError, match="absolute_mde must be non-zero"):
        fixed_horizon_duration_conversion(0.04, None, 50_000, absolute_mde=0.0)


def test_exactly_one_effect_size_in_the_library():
    with pytest.raises(ValueError, match="exactly one of relative_mde or absolute_mde"):
        fixed_horizon_duration_conversion(0.04, 0.05, 50_000, absolute_mde=0.002)
    with pytest.raises(ValueError, match="exactly one of relative_mde or absolute_mde"):
        fixed_horizon_duration_arpu(1.0, None, 50_000, baseline_sd=1.0)


def test_zero_baseline_needs_baseline_sd_not_cv():
    result = invoke(
        "duration", "--method", "fixed", "--metric", "arpu", "--baseline-mean", "0",
        "--baseline-cv", "2", "--absolute-mde", "0.25", "--daily-traffic", "1000",
    )  # fmt: skip
    assert result.exit_code == 1
    assert "--baseline-sd" in result.output


def test_sequential_zero_baseline_needs_an_explicit_tau():
    base = ["duration", "--method", "sequential", *ZERO_ARPU, "--absolute-mde", "0.25"]
    result = invoke(*base, "--daily-traffic", "1000")
    assert result.exit_code == 1
    assert "--sequential-tau" in result.output
    out = ok(*base, "--daily-traffic", "1000", "--sequential-tau", "0.5")
    assert out["assumptions"]["sequential_tau"] == 0.5
    # The same plan as any baseline with the same sd, difference and tau.
    shifted = sequential_duration_arpu(
        40.0, None, 1000, baseline_sd=5.0, absolute_mde=0.25, sequential_tau=0.5
    )
    assert out["n_per_variant"] == shifted.n_per_variant


def test_bayesian_zero_baseline_plans_with_an_absolute_loss_only():
    plan = bayesian_duration_arpu(
        0.0, None, 20_000, baseline_sd=5.0, absolute_mde=0.25, max_expected_loss=0.05, sims=200
    )
    assert plan.estimated_days is not None
    assert plan.diagnostics["mean_treatment"] == 0.25
    with pytest.raises(ValueError, match="max_relative_expected_loss needs a non-zero baseline"):
        bayesian_duration_arpu(
            0.0, None, 20_000, baseline_sd=5.0, absolute_mde=0.25, max_relative_expected_loss=0.01
        )


def test_absolute_mde_from_an_input_file_and_flag_override(tmp_path: Path):
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            {
                "method": "fixed",
                "metric": "arpu",
                "baseline_mean": 0,
                "baseline_sd": 5,
                "absolute_mde": 0.25,
                "daily_traffic": 1000,
            }
        )
    )
    from_file = ok("duration", "--input", str(path))
    assert from_file["assumptions"]["absolute_mde"] == 0.25
    # A flag replaces the file's effect size, of either kind.
    path.write_text(
        json.dumps(
            {
                "method": "fixed",
                "baseline_rate": 0.04,
                "relative_mde": 0.05,
                "daily_traffic": 1000,
            }
        )
    )
    overridden = ok("duration", "--input", str(path), "--absolute-mde", "0.004")
    assert overridden["assumptions"]["absolute_mde"] == 0.004
    assert overridden["assumptions"]["relative_mde"] == pytest.approx(0.1)
    path.write_text(json.dumps({"method": "fixed", "baseline_rate": 0.04, "relative_mde": 0.05,
                                "absolute_mde": 0.002, "daily_traffic": 1000}))  # fmt: skip
    both = invoke("duration", "--input", str(path))
    assert both.exit_code == 2
    assert "not both" in both.output


@pytest.mark.parametrize("n", [500, 5_000, 50_000])
@pytest.mark.parametrize("mean", [0.0, 100.0])
def test_power_from_absolute_mde_matches_statsmodels(n: int, mean: float):
    res = power_analysis(
        metric="arpu",
        method="fixed",
        n_per_variant=n,
        absolute_mde=3.0,
        baseline_mean=mean,
        baseline_sd=50.0,
    )
    expected = NormalIndPower().power(effect_size=3.0 / 50.0, nobs1=n, alpha=0.05, ratio=1.0)
    assert res.power == pytest.approx(expected, abs=1e-9)
    assert res.solved_for == "power"
    assert res.absolute_mde == 3.0
    assert res.relative_mde == (None if mean == 0 else pytest.approx(0.03))


def test_power_mde_at_a_zero_baseline_is_absolute():
    out = ok("power", "--method", "fixed", *ZERO_ARPU, "--n-per-variant", "20000")
    assert out["solved_for"] == "absolute_mde"
    assert out["relative_mde"] is None
    assert out["power"] == pytest.approx(0.8, abs=1e-9)
    # statsmodels' solve_power stops at about 1e-5 relative, so check its power at our MDE.
    achieved = NormalIndPower().power(
        effect_size=out["absolute_mde"] / 5, nobs1=20_000, alpha=0.05, ratio=1.0
    )
    assert achieved == pytest.approx(0.8, abs=1e-9)
    expected = NormalIndPower().solve_power(nobs1=20_000, alpha=0.05, power=0.8, ratio=1.0)
    assert out["absolute_mde"] == pytest.approx(expected * 5, rel=1e-4)


def test_power_conversion_absolute_matches_relative():
    rel = ok("power", "--method", "fixed", "--baseline-rate", "0.08", "--n-per-variant", "10000",
             "--relative-mde", "0.1")  # fmt: skip
    absolute = ok("power", "--method", "fixed", "--baseline-rate", "0.08", "--n-per-variant",
                  "10000", "--absolute-mde", "0.008")  # fmt: skip
    assert absolute["power"] == pytest.approx(rel["power"], rel=1e-9)
    assert absolute["relative_mde"] == pytest.approx(0.1)
    assert absolute["absolute_mde"] == pytest.approx(0.008)


def test_power_rejects_absolute_mde_with_power():
    result = invoke(
        "power", "--method", "fixed", "--baseline-rate", "0.04", "--n-per-variant", "1000",
        "--absolute-mde", "0.002", "--power", "0.9",
    )  # fmt: skip
    assert result.exit_code == 2
    assert "Give --absolute-mde to get the power, or --power" in result.output


def test_sequential_power_at_zero_baseline_needs_an_explicit_tau():
    base = ["power", "--method", "sequential", *ZERO_ARPU, "--n-per-variant", "20000"]
    result = invoke(*base)
    assert result.exit_code == 1
    assert "--sequential-tau" in result.output
    out = ok(*base, "--sequential-tau", "0.5", "--absolute-mde", "0.3")
    assert out["assumptions"]["sequential_tau"] == 0.5


def test_duration_and_power_round_trip_on_absolute_mde():
    plan = ok("duration", "--method", "fixed", *ZERO_ARPU, "--absolute-mde", "0.25",
              "--daily-traffic", "1000")  # fmt: skip
    back = ok("power", "--method", "fixed", *ZERO_ARPU, "--n-per-variant",
              str(plan["n_per_variant"]), "--absolute-mde", "0.25")  # fmt: skip
    assert back["power"] >= 0.8


def test_a_metric_override_drops_the_files_absolute_mde(tmp_path: Path):
    # A rate difference from a conversion file is not a difference in ARPU means.
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"method": "fixed", "metric": "conversion_rate",
                                "baseline_rate": 0.04, "absolute_mde": 0.002,
                                "daily_traffic": 1000}))  # fmt: skip
    result = invoke(
        "duration", "--input", str(path), "--metric", "arpu", "--baseline-mean", "10",
        "--baseline-sd", "5",
    )  # fmt: skip
    assert result.exit_code == 2
    assert "--relative-mde (or --absolute-mde)" in result.output


@pytest.mark.parametrize("baseline", [1e15, 1e16])
def test_sequential_arpu_plan_does_not_depend_on_a_huge_baseline(baseline: float):
    # mu2 - mu1 cancelled a 0.2 difference on a 1e15 baseline: 13,179 users and power 0.51.
    at_zero = sequential_duration_arpu(
        0.0, None, 1000, baseline_sd=5.0, absolute_mde=0.2, sequential_tau=0.5
    )
    far = sequential_duration_arpu(
        baseline, None, 1000, baseline_sd=5.0, absolute_mde=0.2, sequential_tau=0.5
    )
    assert far.n_per_variant == at_zero.n_per_variant
    back = power_analysis(
        metric="arpu",
        method="sequential",
        n_per_variant=far.n_per_variant,
        absolute_mde=0.2,
        baseline_mean=baseline,
        baseline_sd=5.0,
        sequential_tau=0.5,
    )
    assert back.power >= 0.8


@pytest.mark.parametrize(
    "args",
    [
        ("--baseline-rate", "0.2", "--absolute-mde", "-0.03"),
        ("--metric", "arpu", "--baseline-mean", "-10", "--baseline-sd", "5",
         "--absolute-mde", "0.25"),
    ],
)  # fmt: skip
def test_power_schema_accepts_a_negative_implied_relative_mde(args: tuple[str, ...]):
    out = ok("power", "--method", "fixed", "--n-per-variant", "5000", *args)
    assert out["relative_mde"] < 0


def test_a_subnormal_baseline_reports_no_infinite_relative_mde():
    args = ["--metric", "arpu", "--baseline-mean", "1e-320", "--baseline-sd", "5",
            "--absolute-mde", "0.25"]  # fmt: skip
    plan = invoke("duration", "--method", "fixed", *args, "--daily-traffic", "1000")
    assert plan.exit_code == 0 and "Infinity" not in plan.output
    assert json.loads(plan.stdout)["assumptions"]["relative_mde"] is None
    back = invoke("power", "--method", "fixed", *args, "--n-per-variant", "6280")
    assert back.exit_code == 0 and "Infinity" not in back.output

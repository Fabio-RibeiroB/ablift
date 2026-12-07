"""Regression tests for out-of-range planning inputs in ``ablift power`` and ``ablift duration``.

Each input once crashed or produced a silently wrong answer (for example clamping the planned
treatment rate or replacing ``--power 0`` with the default 0.8) and must now fail cleanly
through Click.
"""

import json

import pytest
from click.testing import CliRunner

from ablift.cli import cli

POWER = ["power", "--method", "fixed", "--n-per-variant", "1000"]
DURATION = ["duration", "--relative-mde", "0.05", "--daily-traffic", "1000"]


def _run(args: list[str], stdin: str | None = None):
    return CliRunner().invoke(cli, args, input=stdin)


def _assert_clean_failure(result, match: str) -> None:
    assert result.exit_code != 0, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert match in result.output, result.output


def test_power_zero_is_rejected_not_replaced_by_default():
    result = _run([*POWER, "--baseline-rate", "0.04", "--power", "0"])
    _assert_clean_failure(result, "power must be in (0, 1)")


@pytest.mark.parametrize("rate", ["0", "1", "nan"])
def test_power_rejects_baseline_rate_outside_unit_interval(rate):
    result = _run([*POWER, "--baseline-rate", rate])
    _assert_clean_failure(result, "baseline_rate must be in (0, 1)")


@pytest.mark.parametrize("mde", ["1.5", "-1", "-2"])
def test_power_rejects_lift_pushing_rate_outside_unit_interval(mde):
    # 0.5 * (1 + 1.5) = 1.25: used to be clamped to 0.999999 and reported as power 1.0.
    result = _run([*POWER, "--baseline-rate", "0.5", "--relative-mde", mde])
    _assert_clean_failure(result, "treatment rate")


def test_duration_rejects_lift_pushing_rate_above_one():
    result = _run(
        ["duration", "--method", "fixed", "--baseline-rate", "0.9",
         "--relative-mde", "0.5", "--daily-traffic", "1000"]
    )  # fmt: skip
    _assert_clean_failure(result, "treatment rate")


def test_power_rejects_nan_relative_mde():
    result = _run([*POWER, "--baseline-rate", "0.04", "--relative-mde", "nan"])
    _assert_clean_failure(result, "relative_mde must be")


@pytest.mark.parametrize("command", ["power", "duration"])
@pytest.mark.parametrize("tau", ["nan", "inf", "0", "-1"])
def test_planning_rejects_a_non_finite_or_non_positive_tau(command, tau):
    size = ["--n-per-variant", "1000"] if command == "power" else DURATION[1:]
    result = _run([command, "--method", "sequential", *size, "--baseline-rate", "0.04",
                   "--sequential-tau", tau])  # fmt: skip
    _assert_clean_failure(result, "sequential_tau")


def _duration_n(*extra: str) -> int:
    result = _run([*DURATION, "--method", "sequential", "--baseline-rate", "0.04", *extra])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)["n_per_variant"]


def test_extreme_tau_plans_instead_of_crashing():
    # #160: 1e300 used to return 2 users per arm (#159 then rejected it); a huge tau is a
    # valid, wasteful choice, so it gets a real, much larger plan than the default tau.
    assert _duration_n("--sequential-tau", "1e300") > 50 * _duration_n()


def test_vanishing_tau_reports_an_undetectable_effect():
    # A tau of 1e-300 bets on effects of about 1e-300, so no realistic sample has power.
    result = _run([*DURATION, "--method", "sequential", "--baseline-rate", "0.04",
                   "--sequential-tau", "1e-300"])  # fmt: skip
    _assert_clean_failure(result, "too small to detect")


def test_extreme_baseline_mean_plans_like_any_other_unit():
    # #160: the default tau at a mean of 1e160 cannot be squared; planning in units of the
    # sd makes the plan identical to a mean of 1.
    def plan(mean: str) -> int:
        result = _run(["duration", "--method", "sequential", "--metric", "arpu",
                       "--baseline-mean", mean, "--baseline-cv", "1",
                       "--relative-mde", "0.05", "--daily-traffic", "1000"])  # fmt: skip
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout)["n_per_variant"]

    assert plan("1e160") == plan("1e-160") == plan("1")


@pytest.mark.parametrize("rate", ["0.999999", "0.9999995"])
def test_power_mde_solve_explains_a_baseline_with_no_room_to_rise(rate):
    result = _run([*POWER, "--baseline-rate", rate])
    _assert_clean_failure(result, "no room for a positive lift")


def test_power_negative_lift_still_works_near_a_rate_of_one():
    result = _run([*POWER, "--baseline-rate", "0.9999995", "--relative-mde", "-0.5"])
    assert result.exit_code == 0, result.output


BAYES = [*DURATION, "--method", "bayesian", "--baseline-rate", "0.04"]


@pytest.mark.parametrize(
    ("flag", "value", "message"),
    [
        ("--prob-threshold", "-0.5", "prob_threshold must be in (0, 1)"),
        ("--prob-threshold", "1.5", "prob_threshold must be in (0, 1)"),
        ("--prob-threshold", "1", "prob_threshold must be in (0, 1)"),
        ("--assurance-target", "-1", "assurance_target must be in (0, 1)"),
        ("--assurance-target", "1.5", "assurance_target must be in (0, 1)"),
        ("--max-days", "0", "max_days must be at least 1"),
        ("--max-days", "-5", "max_days must be at least 1"),
    ],
)
@pytest.mark.parametrize("metric", ["conversion", "arpu"])
def test_bayesian_duration_rejects_out_of_range_knobs(flag, value, message, metric):
    args = (
        BAYES
        if metric == "conversion"
        else [
            *DURATION,
            *("--method", "bayesian", "--metric", "arpu"),
            *("--baseline-mean", "10", "--baseline-sd", "5"),
        ]
    )
    result = _run([*args, flag, value])
    _assert_clean_failure(result, message)
    assert result.exit_code == 1  # the code analyze gives for --prob-threshold 1.5


def test_bayesian_duration_rejects_out_of_range_knobs_from_input_file(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            {
                "method": "bayesian",
                "baseline_rate": 0.04,
                "relative_mde": 0.05,
                "daily_traffic": 1000,
                "prob_threshold": 1.5,
            }
        )
    )
    result = _run(["duration", "--input", str(path)])
    _assert_clean_failure(result, "prob_threshold must be in (0, 1)")


@pytest.mark.parametrize("method", ["fixed", "sequential"])
def test_duration_with_near_perfect_cuped_never_plans_below_power_minimum(method):
    result = _run(
        [
            *("duration", "--method", method, "--baseline-rate", "0.04"),
            *("--relative-mde", "0.05", "--daily-traffic", "50000"),
            *("--cuped-r-squared", "0.999999"),
        ]
    )
    assert result.exit_code == 0, result.output
    n = json.loads(result.stdout)["n_per_variant"]
    assert n >= 2
    power = _run(
        [
            "power",
            "--method",
            method,
            "--baseline-rate",
            "0.04",
            "--n-per-variant",
            str(n),
            "--relative-mde",
            "0.05",
        ]
    )
    assert power.exit_code == 0, power.output


@pytest.mark.parametrize("max_days", ["36501", "1000000000000000000000000000000"])
@pytest.mark.parametrize("metric", ["conversion", "arpu"])
def test_bayesian_duration_rejects_a_huge_max_days_cleanly(max_days, metric):
    # 1e30 used to leak OverflowError while listing candidate days (reef R8).
    args = (
        BAYES
        if metric == "conversion"
        else [
            *DURATION,
            *("--method", "bayesian", "--metric", "arpu"),
            *("--baseline-mean", "10", "--baseline-sd", "5"),
        ]
    )
    result = _run([*args, "--max-days", max_days])
    _assert_clean_failure(result, "max_days must be at most 36,500")
    assert result.exit_code == 1


def test_bayesian_duration_accepts_the_max_days_ceiling():
    result = _run([*BAYES, "--relative-mde", "0.5", "--max-days", "36500"])
    assert result.exit_code == 0, result.output


def test_bayesian_conversion_plan_never_picks_a_day_with_one_per_arm():
    # Review repro: 1 visitor a day for 1 day used to plan n=1 with assurance 0.83, since only
    # control=0 / treatment=1 can ship. A plan of 1 per arm is below what power accepts.
    base = [
        *("duration", "--method", "bayesian", "--baseline-rate", ".1"),
        *("--relative-mde", "8", "--daily-traffic", "1", "--prob-threshold", ".8"),
        *("--assurance-target", ".82", "--max-expected-loss", "1"),
    ]
    result = _run([*base, "--max-days", "1"])
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert plan["n_per_variant"] is None and plan["estimated_days"] is None

    # With room to reach 2 per arm (day 3 rounds 1.5 to 2), the plan starts there.
    result = _run([*base, "--max-days", "60"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["n_per_variant"] >= 2


@pytest.mark.parametrize("field", ["max_days", "prob_threshold", "assurance_target"])
@pytest.mark.parametrize("metric", ["conversion", "arpu"])
def test_duration_rejects_a_json_integer_past_the_largest_double(field, metric):
    # A JSON 10**400 used to leak "OverflowError: int too large to convert to float" (reef R8).
    payload = {"method": "bayesian", "relative_mde": 0.05, "daily_traffic": 50000}
    if metric == "conversion":
        payload["baseline_rate"] = 0.04
    else:
        payload.update(metric="arpu", baseline_mean=10, baseline_sd=5)
    payload[field] = 10**400
    result = _run(["duration", "--input", "-"], stdin=json.dumps(payload))
    _assert_clean_failure(result, f"'{field}' is too large to be a number")
    assert result.exit_code == 1


@pytest.mark.parametrize("coerce", ["_to_int", "_to_float_or_none", "to_finite_float"])
def test_numeric_coercion_turns_overflow_into_an_input_error(coerce):
    from ablift import connectors, table

    func = getattr(connectors, coerce, None) or getattr(table, coerce)
    with pytest.raises(ValueError, match="'n' is too large to be a number"):
        func(10**400, "n")


_BETA = {"alpha_prior": 1, "beta_prior": 1}
_NIG = {"mu0": 0, "kappa0": 1, "alpha0": 2, "beta0": 1}


@pytest.mark.parametrize(
    "metric, extra",
    [
        *[("conversion", {"priors": {"beta": {**_BETA, key: 10**400}}}) for key in _BETA],
        *[("arpu", {"priors": {"nig": {**_NIG, key: -(2**1024)}}}) for key in _NIG],
        ("conversion", {"rope": [-(10**400), 0.01]}),
        ("conversion", {"rope": [-0.01, 10**400]}),
    ],
)
def test_analyze_rejects_a_json_prior_or_rope_past_the_largest_double(metric, extra):
    # math.isfinite on a huge JSON int used to raise OverflowError past the input check (reef R8).
    if metric == "conversion":
        variants = [
            {"name": "control", "visitors": 1000, "conversions": 50},
            {"name": "treatment", "visitors": 1000, "conversions": 60},
        ]
    else:
        variants = [
            {
                "name": "control",
                "visitors": 1000,
                "revenue_sum": 10000,
                "revenue_sum_squares": 200000,
            },
            {
                "name": "treatment",
                "visitors": 1000,
                "revenue_sum": 10500,
                "revenue_sum_squares": 210000,
            },
        ]
    payload = {"method": "bayesian", "variants": variants, **extra}
    if metric == "arpu":
        payload["primary_metric"] = "arpu"
    result = _run(["analyze", "-", "--no-config"], stdin=json.dumps(payload))
    _assert_clean_failure(result, "finite number")
    assert result.exit_code == 1

"""Regression tests for out-of-range planning inputs in ``ablift power`` and ``ablift duration``.

Each input once crashed or produced a silently wrong answer (for example clamping the planned
treatment rate or replacing ``--power 0`` with the default 0.8) and must now fail cleanly
through Click.
"""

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


@pytest.mark.parametrize("tau", ["1e-300", "1e300", "nan", "inf"])
def test_power_rejects_unusable_sequential_tau(tau):
    result = _run(["power", "--method", "sequential", "--n-per-variant", "1000",
                   "--baseline-rate", "0.04", "--sequential-tau", tau])  # fmt: skip
    _assert_clean_failure(result, "sequential_tau")


@pytest.mark.parametrize("tau", ["1e-300", "1e300", "nan", "inf"])
def test_duration_rejects_unusable_sequential_tau(tau):
    # 1e300 used to return a plan of 2 users per arm; 1e-300 raised ZeroDivisionError.
    result = _run([*DURATION, "--method", "sequential", "--baseline-rate", "0.04",
                   "--sequential-tau", tau])  # fmt: skip
    _assert_clean_failure(result, "sequential_tau")


def test_duration_blames_the_baseline_not_an_unpassed_tau():
    # No --sequential-tau given: the default tau (10% of the mean) is what cannot be squared.
    result = _run(["duration", "--method", "sequential", "--metric", "arpu",
                   "--baseline-mean", "1e160", "--baseline-cv", "1",
                   "--relative-mde", "0.05", "--daily-traffic", "1000"])  # fmt: skip
    _assert_clean_failure(result, "baseline_mean")
    assert "sequential_tau must be" not in result.output


@pytest.mark.parametrize("rate", ["0.999999", "0.9999995"])
def test_power_mde_solve_explains_a_baseline_with_no_room_to_rise(rate):
    result = _run([*POWER, "--baseline-rate", rate])
    _assert_clean_failure(result, "no room for a positive lift")


def test_power_negative_lift_still_works_near_a_rate_of_one():
    result = _run([*POWER, "--baseline-rate", "0.9999995", "--relative-mde", "-0.5"])
    assert result.exit_code == 0, result.output

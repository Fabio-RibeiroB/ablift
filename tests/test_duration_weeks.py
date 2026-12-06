"""`ablift duration` also reports the plan in whole weeks (#180)."""

import json

import pytest
from click.testing import CliRunner

from ablift.cli import cli
from ablift.planning import DurationPlan


def duration(*args: str) -> dict:
    result = CliRunner().invoke(cli, ["duration", *args])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_issue_example_rounds_up_to_whole_weeks():
    out = duration(
        "--method", "fixed", "--baseline-rate", "0.04", "--relative-mde", "0.05",
        "--daily-traffic", "10000",
    )  # fmt: skip
    # estimated_days is unchanged; the weeks sit beside it.
    assert out["estimated_days"] == pytest.approx(30.8608)
    assert out["n_per_variant"] == 154_304
    assert out["recommended_weeks"] == 5
    assert out["recommended_days"] == 35
    assert "weekly_cycle_note" not in out["diagnostics"]


def test_plan_shorter_than_a_week_still_runs_one_week_and_says_why():
    out = duration(
        "--method", "fixed", "--baseline-rate", "0.04", "--relative-mde", "0.05",
        "--daily-traffic", "220000",
    )  # fmt: skip
    assert out["estimated_days"] < 7
    assert out["recommended_weeks"] == 1
    assert out["recommended_days"] == 7
    note = out["diagnostics"]["weekly_cycle_note"]
    assert "full weekly cycle" in note


def test_bayesian_reports_whole_weeks():
    out = duration(
        "--method", "bayesian", "--baseline-rate", "0.04", "--relative-mde", "0.1",
        "--daily-traffic", "60000",
    )  # fmt: skip
    weeks = out["recommended_weeks"]
    assert out["recommended_days"] == 7 * weeks
    assert 7 * (weeks - 1) < out["estimated_days"] <= 7 * weeks


@pytest.mark.parametrize(("days", "weeks"), [(6.99, 1), (7.0001, 2)])
def test_whole_weeks_round_up(days: float, weeks: int):
    plan = DurationPlan("fixed_horizon", days, 10, [10, 10], 20, {}, {})
    assert plan.recommended_weeks == weeks
    assert plan.recommended_days == 7 * weeks
    assert ("weekly_cycle_note" in plan.diagnostics) == (days < 7)

"""`duration` and `power` need an explicit method so planning never silently switches framework."""

import json
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from ablift.cli import cli

DURATION_ARGS = ["--baseline-rate", "0.04", "--relative-mde", "0.08", "--daily-traffic", "60000"]


def test_duration_without_method_is_a_usage_error():
    result = CliRunner().invoke(cli, ["duration", *DURATION_ARGS])
    assert result.exit_code == 2
    assert "Missing --method" in result.output


def test_duration_method_from_json_input_counts_as_explicit(tmp_path: Path):
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            {
                "method": "fixed",
                "baseline_rate": 0.04,
                "relative_mde": 0.08,
                "daily_traffic": 60000,
            }
        )
    )
    result = CliRunner().invoke(cli, ["duration", "--input", str(path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["method"] == "fixed"


def test_duration_method_from_stdin_csv_counts_as_explicit():
    csv = "method,baseline_rate,relative_mde,daily_traffic\nfixed,0.04,0.08,60000\n"
    result = CliRunner().invoke(cli, ["duration", "--input", "-"], input=csv)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["method"] == "fixed"


def test_duration_input_without_method_exits_1():
    payload = '{"baseline_rate": 0.04, "relative_mde": 0.08, "daily_traffic": 60000}'
    result = CliRunner().invoke(cli, ["duration", "--input", "-"], input=payload)
    assert result.exit_code == 1
    assert "Missing --method" in result.output


def test_duration_without_method_explains_every_choice():
    result = CliRunner().invoke(cli, ["duration", *DURATION_ARGS])
    method = next(p for p in cli.commands["duration"].params if p.name == "method")
    assert isinstance(method.type, click.Choice)
    for choice in method.type.choices:
        # Once in the list of choices, once in the sentence saying when to use it.
        assert result.output.count(f"'{choice}'") == 2, choice


@pytest.mark.parametrize(
    ("args", "canonical"),
    [
        (["analyze", "--metric", "arpu"], "--primary-metric"),
        (["analyze", "--metric=arpu"], "--primary-metric"),
        (["duration", "--primary-metric=arpu"], "--metric"),
        (["power", "--primary-metric", "arpu"], "--metric"),
    ],
)
def test_other_commands_metric_flag_points_at_the_right_one(args: list[str], canonical: str):
    result = CliRunner().invoke(cli, args)
    flag = "--metric" if canonical == "--primary-metric" else "--primary-metric"
    assert result.exit_code == 2
    assert f"No such option: {flag}" in result.output
    assert f"sets its metric with {canonical}" in result.output


def test_unrelated_unknown_option_keeps_the_stock_error():
    result = CliRunner().invoke(cli, ["duration", "--no-such-flag"])
    assert result.exit_code == 2
    assert "No such option: --no-such-flag" in result.output
    assert "metric" not in result.output.split("Error:")[1]


def test_power_help_points_bayesian_and_group_sequential_plans_at_duration():
    result = CliRunner().invoke(cli, ["power", "--help"])
    assert result.exit_code == 0
    assert "ablift duration" in " ".join(result.output.split())


def test_power_fixed_reports_the_cli_method_name():
    args = ["power", "--method", "fixed", "--baseline-rate", "0.04", "--relative-mde", "0.08"]
    result = CliRunner().invoke(cli, [*args, "--n-per-variant", "20000"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["method"] == "fixed"


@pytest.mark.parametrize("name", ["duration-output", "power-output"])
def test_planning_output_schemas_name_the_fixed_method_as_the_cli_does(name: str):
    result = CliRunner().invoke(cli, ["schema", name])
    assert result.exit_code == 0, result.output
    enum = json.loads(result.stdout)["properties"]["method"]["enum"]
    assert "fixed" in enum
    assert "fixed_horizon" not in enum


def test_duration_output_method_is_accepted_back_as_duration_input():
    planned = CliRunner().invoke(cli, ["duration", "--method", "fixed", *DURATION_ARGS])
    assert planned.exit_code == 0, planned.output
    payload = {
        "method": json.loads(planned.stdout)["method"],
        "baseline_rate": 0.04,
        "relative_mde": 0.08,
        "daily_traffic": 60000,
    }
    result = CliRunner().invoke(cli, ["duration", "-"], input=json.dumps(payload))
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["method"] == "fixed"

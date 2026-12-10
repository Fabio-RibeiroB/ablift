"""Without an is_control column, an arm named 'control' is the control, wherever its row is."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from ablift.cli import cli

AGGREGATED = "variant,visitors,conversions\ntreatment,1000,60\ncontrol,1000,50\n"
ROW_LEVEL = "variant,outcome\n" + "".join(
    f"{arm},{value}\n" for value in range(20) for arm in ("treatment", "Control")
)


def _analyze(text: str, *args: str) -> dict:
    res = CliRunner().invoke(
        cli, ["analyze", "-", "--no-config", "--method", "fixed", *args], input=text
    )
    assert res.exit_code == 0, res.output
    return json.loads(res.stdout)


@pytest.mark.parametrize("text", [AGGREGATED, ROW_LEVEL], ids=["aggregated", "row_level"])
def test_arm_named_control_is_the_control_even_when_listed_second(text):
    result = _analyze(text)
    assert result["comparisons"][0]["control"].lower() == "control"
    assert result["comparisons"][0]["treatment"] == "treatment"
    interpretation = result["analysis_settings"]["input_interpretation"]
    assert interpretation["control_source"] == "variant_name"


def test_first_variant_is_still_the_control_when_none_is_named_control():
    result = _analyze("variant,visitors,conversions\ngate_30,1000,60\ngate_40,1000,50\n")
    assert result["comparisons"][0]["control"] == "gate_30"
    assert result["analysis_settings"]["input_interpretation"]["control_source"] == "first_variant"


def test_an_is_control_column_still_wins_over_the_name():
    text = "variant,visitors,conversions,is_control\ncontrol,1000,60,false\nnew,1000,50,true\n"
    result = _analyze(text)
    assert result["comparisons"][0]["control"] == "new"
    assert (
        result["analysis_settings"]["input_interpretation"]["control_source"] == "is_control_column"
    )


def test_two_arms_named_control_is_an_error():
    text = "variant,visitors,conversions\nControl,1000,60\ncontrol,1000,50\n"
    res = CliRunner().invoke(
        cli, ["analyze", "--method", "bayesian", "-", "--no-config"], input=text
    )
    assert res.exit_code == 1
    assert "is_control" in res.output

"""Row-level outcomes: a requested --primary-metric is honoured; the data decides only without one.

A count metric (orders, sessions or tickets per user) often holds only 0 and 1 on early looks.
`--primary-metric arpu` must analyse it as a numeric mean rather than demand conversion_rate,
which a `--state` file that pins `arpu` would then reject (issue #168).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from ablift.cli import cli

ORDERS = "arm,orders\n" + "".join(
    f"{arm},{value}\n"
    for arm, value in [
        ("control", 0),
        ("control", 1),
        ("control", 0),
        ("control", 0),
        ("treatment", 1),
        ("treatment", 0),
        ("treatment", 1),
        ("treatment", 0),
    ]
)
COLUMNS = ["--columns", "variant=arm,outcome=orders"]


def run(path: Path, *extra: str) -> Result:
    args = ["analyze", str(path), "--no-config", "--method", "sequential", *extra]
    return CliRunner().invoke(cli, args)


def ok(result: Result) -> dict:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def comparison(out: dict) -> dict:
    [row] = out["comparisons"]
    return row


@pytest.mark.parametrize("mapping", [COLUMNS, []], ids=["columns", "positional"])
@pytest.mark.parametrize(
    "text", [ORDERS, ORDERS.replace(",0\n", ",0.0\n").replace(",1\n", ",1.0\n")]
)
def test_requested_arpu_is_honoured_on_a_count_column_of_zeros_and_ones(tmp_path, mapping, text):
    path = tmp_path / "orders.csv"
    path.write_text(text, encoding="utf-8")
    out = ok(run(path, "--primary-metric", "arpu", *mapping))
    assert out["analysis_settings"]["primary_metric"] == "arpu"
    row = comparison(out)
    assert row["metric"] == "arpu"
    assert row["control_rate"] == 0.25
    assert row["treatment_rate"] == 0.5


def test_without_a_requested_metric_zeros_and_ones_are_a_conversion_rate(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text(ORDERS, encoding="utf-8")
    out = ok(run(path, *COLUMNS))
    assert out["analysis_settings"]["primary_metric"] == "conversion_rate"
    assert comparison(out)["metric"] == "conversion_rate"


def test_arpu_state_survives_an_early_look_of_zeros_and_ones(tmp_path):
    state = ["--state", str(tmp_path / "orders.state.json"), "--primary-metric", "arpu"]
    path = tmp_path / "orders.csv"
    path.write_text(ORDERS, encoding="utf-8")
    ok(run(path, *COLUMNS, *state))
    path.write_text(ORDERS + "control,2\ntreatment,3\n", encoding="utf-8")
    out = ok(run(path, *COLUMNS, *state))
    assert out["analysis_settings"]["sequential_state"]["look_number"] == 2
    assert "state_mismatch" not in out["risk_flags"]


def test_requested_conversion_rate_on_counts_is_a_usage_error_not_a_read_failure(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text(ORDERS + "treatment,2\n", encoding="utf-8")
    result = run(path, "--primary-metric", "conversion_rate", *COLUMNS)
    assert result.exit_code == 2, result.output
    assert "Could not read" not in result.output
    assert "conversion_rate needs 0/1 outcomes" in result.output

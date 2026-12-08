"""A positional read that trips over a named header leads with the --columns fix (issue #316).

Without --columns, columns are read by position, so a warehouse export such as
``user_id,variant,converted`` reads ``variant`` as a count. The error should say so and
suggest a mapping that works, not blame the ``variant`` column for holding names.
"""

from __future__ import annotations

import shlex

import pytest
from click.testing import CliRunner

from ablift.cli import cli

LEAD = "Columns without --columns are read by position"


def analyze(path: str, *extra: str, input: str | None = None):
    return CliRunner().invoke(cli, ["analyze", path, "--method", "fixed", *extra], input=input)


def suggested_columns(output: str) -> str:
    line = next(line for line in output.splitlines() if line.strip().startswith("--columns "))
    return shlex.split(line)[1]


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (
            "user_id,variant,converted\nu1,control,0\nu2,treatment,1\nu3,control,1\nu4,treatment,0\n",
            "unit=user_id,variant=variant,outcome=converted",
        ),
        (
            "user_id,variant,revenue\nu1,control,1.5\nu2,treatment,2\nu3,control,0\nu4,treatment,3\n",
            "unit=user_id,variant=variant,outcome=revenue",
        ),
        (
            "User ID,Variant,Converted\nu1,control,0\nu2,treatment,1\nu3,control,1\nu4,treatment,0\n",
            "unit=User ID,variant=Variant,outcome=Converted",
        ),
        (
            "customer_id,group,purchased\nc1,a,0\nc2,b,1\nc3,a,1\nc4,b,0\n",
            "unit=customer_id,variant=group,outcome=purchased",
        ),
    ],
    ids=["conversion", "revenue", "spaced-headers", "synonyms"],
)
def test_named_header_suggests_a_mapping_that_runs(tmp_path, text, want):
    path = tmp_path / "export.csv"
    path.write_text(text)
    for source, stdin in ((str(path), None), ("-", text)):
        failed = analyze(source, input=stdin)
        assert failed.exit_code == 1, failed.output
        message = failed.output.split("Error: ", 1)[1]
        assert message.split(": ", 1)[1].startswith(LEAD), failed.output
        assert "must be numeric" not in failed.output
        assert suggested_columns(failed.output) == want

        fixed = analyze(source, "--columns", want, input=stdin)
        assert fixed.exit_code == 0, fixed.output


def test_named_header_without_a_whole_layout_gives_the_general_hint(tmp_path):
    path = tmp_path / "export.csv"
    path.write_text("user_id,variant,country\nu1,control,uk\nu2,treatment,fr\n")
    result = analyze(str(path))
    assert result.exit_code == 1, result.output
    assert LEAD in result.output
    assert "--columns role=header,..." in result.output


def test_bad_number_under_a_count_header_keeps_the_numeric_error(tmp_path):
    path = tmp_path / "counts.csv"
    path.write_text("variant,visitors,conversions\ncontrol,lots,50\ntreatment,1000,60\n")
    result = analyze(str(path))
    assert result.exit_code == 1, result.output
    assert "Column 'visitors' must be numeric in row 2, got 'lots'" in result.output
    assert "map them by header with --columns role=header" in result.output


def test_mapped_read_does_not_blame_position(tmp_path):
    path = tmp_path / "counts.csv"
    path.write_text("arm,n,conv\ncontrol,lots,50\ntreatment,1000,60\n")
    result = analyze(str(path), "--columns", "variant=arm,visitors=n,conversions=conv")
    assert result.exit_code == 1, result.output
    assert "Column 'n' must be numeric in row 2, got 'lots'" in result.output
    assert "by position" not in result.output


def test_duration_input_error_does_not_suggest_columns():
    csv = "method,baseline_rate,relative_mde,daily_traffic\nfixed,0.04,0.08,lots\n"
    result = CliRunner().invoke(cli, ["duration", "--input", "-"], input=csv)
    assert result.exit_code == 1, result.output
    assert "Column 'daily_traffic' must be numeric, got 'lots'" in result.output
    assert "--columns" not in result.output


def test_stray_text_column_suggests_a_mapping_without_it(tmp_path):
    path = tmp_path / "export.csv"
    path.write_text(
        "variant,converted,country\ncontrol,0,uk\ncontrol,1,fr\ntreatment,1,uk\ntreatment,0,fr\n"
    )
    failed = analyze(str(path))
    assert failed.exit_code == 1, failed.output
    assert "which is neither an outcome nor is_control" in failed.output
    columns = suggested_columns(failed.output)
    assert columns == "variant=variant,outcome=converted"
    assert analyze(str(path), "--columns", columns).exit_code == 0

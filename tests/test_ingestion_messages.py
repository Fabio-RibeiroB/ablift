"""CSV and JSON ingestion errors name the real cause and the fix (#261)."""

import pytest
from click.testing import CliRunner

from ablift.cli import cli

AGG = "variant,visitors,conversions\ncontrol,100,10\ntreatment,100,20\n"


def run(tmp_path, content, *args, name="in.csv", stdin=None):
    """Run ``ablift analyze`` on ``content`` (text or bytes) and return (exit code, stderr)."""
    path = tmp_path / name
    if isinstance(content, str):
        content = content.encode()
    path.write_bytes(content)
    target = "-" if stdin is not None else str(path)
    result = CliRunner().invoke(cli, ["analyze", target, "--method", "fixed", *args], input=stdin)
    return result.exit_code, result.stderr


@pytest.mark.parametrize(
    ("csv", "phrase"),
    [
        (
            "variant,visitors,conversions\ncontrol,100,150\ntreatment,100,20\n",
            "Row 2: column 'conversions' holds 150 conversions but column 'visitors' only 100 "
            "visitors, and conversions cannot exceed visitors",
        ),
        (
            "variant,visitors,conversions\ncontrol,100,1.5\ntreatment,100,20\n",
            "Row 2: column 'conversions' holds '1.5', but conversions are whole counts",
        ),
        (
            "variant,visitors,conversions\ncontrol,-5,1\ntreatment,100,20\n",
            "visitors must be positive for control",
        ),
    ],
)
def test_three_column_counts_name_the_row_and_the_cause(tmp_path, csv, phrase):
    code, err = run(tmp_path, csv)
    assert code == 1
    assert phrase in err


@pytest.mark.parametrize(
    ("csv", "phrase"),
    [
        (AGG.replace(",", ";"), "separated by semicolons, not commas"),
        (AGG.replace(",", "\t"), "separated by tabs, not commas"),
    ],
)
def test_other_delimiters_are_named(tmp_path, csv, phrase):
    code, err = run(tmp_path, csv)
    assert code == 1
    assert phrase in err
    assert "'CSV UTF-8 (Comma delimited)'" in err
    # --columns cannot rescue the file, so the mapped read says the same.
    code, err = run(
        tmp_path, csv, "--columns", "variant=variant,visitors=visitors,conversions=conversions"
    )
    assert phrase in err


def test_comment_lines_are_named(tmp_path):
    code, err = run(tmp_path, "# exported 2026-01-01\n# source: warehouse\n" + AGG)
    assert code == 1
    assert "line 3 has 3 cells but the header has 1" in err
    assert "Lines starting with '#' look like comments" in err


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le"])
@pytest.mark.parametrize("via_stdin", [False, True])
def test_utf16_input_is_named(tmp_path, via_stdin, encoding):
    data = AGG.encode(encoding)
    code, err = run(tmp_path, data, stdin=data if via_stdin else None)
    assert code == 1
    assert "Input is UTF-16 text (Excel's 'Unicode Text'), not UTF-8" in err
    assert "codec" not in err


@pytest.mark.parametrize("args", [(), ("--input-format", "csv")])
def test_cp1252_input_names_the_byte_and_line(tmp_path, args):
    code, err = run(tmp_path, AGG.replace("control", "contrôle").encode("cp1252"), *args)
    assert code == 1
    assert "Input is not UTF-8: byte 0xf4 on line 2" in err
    assert "iconv -f CP1252 -t UTF-8" in err


def test_blank_arpu_cell_names_the_row(tmp_path):
    code, err = run(tmp_path, "arm,n,x,y\ncontrol,100,10,5\ntreatment,100,20,\n")
    assert code == 1
    assert "Row 3 has a blank 'y' cell (revenue_sum_squares)" in err


def test_empty_fourth_column_suggests_deleting_it(tmp_path):
    code, err = run(tmp_path, "a,b,c,d\ncontrol,100,10,\ntreatment,100,20,\n")
    assert code == 1
    assert "Column 'd' (revenue_sum_squares) is blank in every row" in err
    assert "delete the empty column so it is read as name, visitors, conversions" in err


def test_blank_conversions_cell_names_the_row(tmp_path):
    code, err = run(tmp_path, "variant,visitors,conversions\ncontrol,100,\ntreatment,100,20\n")
    assert code == 1
    assert "Row 2 has a blank 'conversions' cell" in err


@pytest.mark.parametrize(
    ("header", "where"),
    [("variant,outcome,note", "column 3 ('note')"), ("variant,outcome,", "column 3 (no header)")],
)
def test_row_level_text_column_is_named(tmp_path, header, where):
    rows = "control,1,a\ncontrol,0,b\ntreatment,1,c\ntreatment,0,d\n"
    code, err = run(tmp_path, f"{header}\n{rows}")
    assert code == 1
    assert f"{where} holds text such as 'a', which is neither an outcome nor is_control" in err


@pytest.mark.parametrize(
    ("csv", "phrase"),
    [
        (
            "variant,visitors,conversions\ncontrol,100,10\ntreatment,100\n",
            "line 3 has 2 cells but the header has 3. Fill in the missing cells, or delete the row.",
        ),
        (
            "variant,outcome\ncontrol,1\ncontrol,0\ntreatment,1\ntreatment\n",
            "line 5 has 1 cell but the header has 2.",
        ),
        (
            "variant,visitors,conversions\ncontrol,100,10,\ntreatment,100,20,\n",
            "line 2 has 4 cells but the header has 3. The extra cells are blank: delete the "
            "trailing comma(s)",
        ),
    ],
)
def test_ragged_rows_name_the_line_and_the_fix(tmp_path, csv, phrase):
    code, err = run(tmp_path, csv)
    assert code == 1
    assert phrase in err


JSON = '{"variants": [{"name": "control", "visitors": 100, "conversions": 10}]}'


@pytest.mark.parametrize(
    ("args", "stdin"),
    [((), None), (("--input-format", "csv"), None), (("--input-format", "csv"), JSON)],
)
def test_json_read_as_csv_is_named(tmp_path, args, stdin):
    code, err = run(tmp_path, JSON, *args, stdin=stdin)
    assert code == 1
    assert "Input is JSON, not CSV" in err


@pytest.mark.parametrize(("args", "stdin"), [((), None), (("--input-format", "json"), AGG)])
def test_csv_read_as_json_is_named(tmp_path, args, stdin):
    code, err = run(tmp_path, AGG, *args, name="in.json", stdin=stdin)
    assert code == 1
    assert (
        "Input is not JSON: it starts with 'variant,visitors,conversions', which looks like CSV"
        in err
    )


def test_invalid_json_that_is_not_csv_keeps_the_parser_error(tmp_path):
    code, err = run(tmp_path, '{"variants": [', name="in.json")
    assert code == 1
    assert "Expecting value" in err
    assert "looks like CSV" not in err

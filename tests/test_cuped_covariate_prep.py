"""Blank row-level CUPED covariates: ``--cuped-missing indicator`` (#179).

The option only rewrites the covariate columns before the usual CUPED sums are taken, so it
is checked against the same analysis run on columns the user prepared upstream.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner

from ablift.cli import cli

COLUMNS = "variant=arm,outcome=revenue"
ESTIMATE_KEYS = ("absolute_lift", "ci_low", "ci_high", "p_value")


def _run(path: Path, *args: str, metric: str = "arpu") -> tuple[int, Any]:
    result = CliRunner().invoke(
        cli,
        [
            "analyze",
            str(path),
            "--no-config",
            "--method",
            "fixed",
            "--primary-metric",
            metric,
            "--columns",
            COLUMNS,
            *args,
        ],
    )
    if result.exit_code != 0:
        return result.exit_code, result.output
    return 0, json.loads(result.stdout)


def _ok(path: Path, *args: str, metric: str = "arpu") -> dict[str, Any]:
    code, out = _run(path, *args, metric=metric)
    assert code == 0, out
    return out


def _estimates(out: dict[str, Any]) -> dict[str, float]:
    return {k: out["comparisons"][0][k] for k in ESTIMATE_KEYS}


def _interpretation(out: dict[str, Any]) -> dict[str, Any]:
    return out["analysis_settings"]["input_interpretation"]


def _assert_same_estimates(a: dict[str, Any], b: dict[str, Any]) -> None:
    ea, eb = _estimates(a), _estimates(b)
    for key in ESTIMATE_KEYS:
        assert ea[key] == pytest.approx(eb[key], rel=1e-9, abs=1e-12), key


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> Path:
    lines = [",".join(header)]
    lines += [",".join("" if v is None else str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


ISSUE_179_ROWS: list[list[Any]] = [
    ["control", 1.5, 2],
    ["control", 2.5, None],
    ["control", 3.5, 1],
    ["control", 2.0, 3],
    ["control", 1.0, None],
    ["control", 4.0, 5],
    ["treatment", 2.5, 2],
    ["treatment", 3.0, 3],
    ["treatment", 4.5, None],
    ["treatment", 2.0, 1],
    ["treatment", 5.0, 4],
    ["treatment", 1.5, None],
]


def _filled(rows: list[list[Any]], fill: float) -> list[list[Any]]:
    return [[a, y, fill if x is None else x, int(x is None)] for a, y, x in rows]


def test_blank_covariate_error_names_the_option(tmp_path: Path) -> None:
    # The exact command from #179.
    path = _write_csv(
        tmp_path / "miss.csv",
        ["arm", "revenue", "pre"],
        [
            ["control", 1.5, 2],
            ["control", 2.5, None],
            ["control", 3.5, 1],
            ["treatment", 2.5, 2],
            ["treatment", 3.0, 3],
            ["treatment", 4.5, None],
        ],
    )
    code, out = _run(path, "--covariate-column", "pre")
    assert code == 1
    assert "Missing required numeric field 'pre'" in out
    assert "--cuped-missing indicator" in out


@pytest.mark.parametrize("fill", [0.0, 7.0])
def test_cuped_missing_indicator_matches_the_manual_workaround(tmp_path: Path, fill: float) -> None:
    blank = _write_csv(tmp_path / "blank.csv", ["arm", "revenue", "pre"], ISSUE_179_ROWS)
    manual = _write_csv(
        tmp_path / "manual.csv",
        ["arm", "revenue", "pre", "pre_missing"],
        _filled(ISSUE_179_ROWS, fill),
    )
    auto = _ok(blank, "--covariate-column", "pre", "--cuped-missing", "indicator")
    by_hand = _ok(manual, "--covariate-column", "pre,pre_missing")

    # With the indicator in the model, the fill value cannot change the estimate.
    _assert_same_estimates(auto, by_hand)
    cuped = _interpretation(auto)["cuped"]
    assert [c["name"] for c in cuped["covariates"]] == ["pre", "pre_missing"]
    missing = _interpretation(auto)["cuped_missing"]
    assert missing["policy"] == "indicator"
    assert missing["fill_value"] == 0.0
    assert missing["covariates"]["pre"] == {
        "missing_count": 4,
        "missing_rate": pytest.approx(4 / 12),
        "per_variant_missing": {"control": 2, "treatment": 2},
        "indicator": "pre_missing",
    }


def test_cuped_missing_indicator_on_conversion_rate(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    rows: list[list[Any]] = []
    for arm in ("control", "treatment"):
        for _ in range(400):
            x = float(rng.normal())
            y = int(x + rng.normal() > 0.3)
            rows.append([arm, y, None if rng.random() < 0.2 else round(x, 6)])
    blank = _write_csv(tmp_path / "blank.csv", ["arm", "revenue", "pre"], rows)
    manual = _write_csv(
        tmp_path / "manual.csv", ["arm", "revenue", "pre", "pre_missing"], _filled(rows, 0.0)
    )
    auto = _ok(
        blank, "--covariate-column", "pre", "--cuped-missing", "indicator", metric="conversion_rate"
    )
    by_hand = _ok(manual, "--covariate-column", "pre,pre_missing", metric="conversion_rate")
    _assert_same_estimates(auto, by_hand)


def test_each_covariate_with_blanks_gets_its_own_indicator(tmp_path: Path) -> None:
    # A LEFT JOIN to a pre-period table blanks all of its columns for the same users; the
    # identical indicators are collinear, and CUPED's pseudoinverse counts them once.
    rows = [[a, y, x, None if x is None else 2 * x + 1] for a, y, x in ISSUE_179_ROWS]
    blank = _write_csv(tmp_path / "blank.csv", ["arm", "revenue", "pre", "pre2"], rows)
    manual = _write_csv(
        tmp_path / "manual.csv",
        ["arm", "revenue", "pre", "pre2", "pre_missing"],
        [[a, y, x or 0, x2 or 0, int(x is None)] for a, y, x, x2 in rows],
    )
    auto = _ok(blank, "--covariate-column", "pre,pre2", "--cuped-missing", "indicator")
    by_hand = _ok(manual, "--covariate-column", "pre,pre2,pre_missing")
    assert auto["comparisons"][0]["absolute_lift"] == pytest.approx(
        by_hand["comparisons"][0]["absolute_lift"], rel=1e-9
    )
    cuped = _interpretation(auto)["cuped"]
    assert [c["name"] for c in cuped["covariates"]] == [
        "pre",
        "pre2",
        "pre_missing",
        "pre2_missing",
    ]
    assert cuped["effective_rank"] == _interpretation(by_hand)["cuped"]["effective_rank"]


def test_a_covariate_without_blanks_gets_no_indicator(tmp_path: Path) -> None:
    rows = [[a, y, x, round(0.5 * y + 0.1 * i, 6)] for i, (a, y, x) in enumerate(ISSUE_179_ROWS)]
    blank = _write_csv(tmp_path / "blank.csv", ["arm", "revenue", "pre", "sessions"], rows)
    manual = _write_csv(
        tmp_path / "manual.csv",
        ["arm", "revenue", "pre", "sessions", "pre_missing"],
        [[a, y, 0 if x is None else x, s, int(x is None)] for a, y, x, s in rows],
    )
    auto = _ok(blank, "--covariate-column", "pre,sessions", "--cuped-missing", "indicator")
    by_hand = _ok(manual, "--covariate-column", "pre,sessions,pre_missing")
    _assert_same_estimates(auto, by_hand)
    cuped = _interpretation(auto)["cuped"]
    assert [c["name"] for c in cuped["covariates"]] == ["pre", "sessions", "pre_missing"]
    assert _interpretation(auto)["cuped_missing"]["covariates"]["sessions"] == {
        "missing_count": 0,
        "missing_rate": 0.0,
        "per_variant_missing": {"control": 0, "treatment": 0},
        "indicator": None,
    }


def test_cuped_missing_indicator_without_blanks_changes_nothing(tmp_path: Path) -> None:
    rows = [[a, y, 1 if x is None else x] for a, y, x in ISSUE_179_ROWS]
    path = _write_csv(tmp_path / "full.csv", ["arm", "revenue", "pre"], rows)
    plain = _ok(path, "--covariate-column", "pre")
    auto = _ok(path, "--covariate-column", "pre", "--cuped-missing", "indicator")
    assert _estimates(auto) == _estimates(plain)
    assert _interpretation(auto)["cuped"] == _interpretation(plain)["cuped"]
    assert _interpretation(auto)["cuped_missing"]["covariates"]["pre"]["indicator"] is None


def _sequential_look(path: Path, state: Path, *args: str) -> Any:
    return CliRunner().invoke(
        cli,
        [
            "analyze",
            str(path),
            "--no-config",
            "--method",
            "sequential",
            "--primary-metric",
            "arpu",
            "--columns",
            COLUMNS,
            "--experiment-name",
            "test",
            "--state",
            str(state),
            *args,
        ],
    )


def test_first_blank_keeps_a_sequential_look_valid(tmp_path: Path) -> None:
    # Look 1 has no blank, so no indicator; look 2's first blank adds pre_missing. At look 1
    # that indicator would have been a constant 0, which CUPED gives no weight, so the
    # adjustment is the same one and the state file accepts it.
    full = [[a, y, 1 if x is None else x] for a, y, x in ISSUE_179_ROWS]
    look1 = _write_csv(tmp_path / "look1.csv", ["arm", "revenue", "pre"], full)
    look2 = _write_csv(
        tmp_path / "look2.csv",
        ["arm", "revenue", "pre"],
        [*full, ["control", 9, None], ["treatment", 10, 8]],
    )
    state = tmp_path / "state.json"
    names = []
    for path in (look1, look2, look2):
        result = _sequential_look(
            path, state, "--covariate-column", "pre", "--cuped-missing", "indicator"
        )
        assert result.exit_code == 0, result.output
        cuped = json.loads(result.stdout)["analysis_settings"]["input_interpretation"]["cuped"]
        names.append([c["name"] for c in cuped["covariates"]] if "covariates" in cuped else None)
    # One covariate reports no per-covariate list; two do.
    assert names == [None, ["pre", "pre_missing"], ["pre", "pre_missing"]]
    looks = json.loads(state.read_text(encoding="utf-8"))["looks"]
    assert [look["mismatches"] for look in looks] == [[], [], []]


def test_dropping_an_indicator_after_it_was_added_is_a_mismatch(tmp_path: Path) -> None:
    # Once a look adds pre_missing, the state file expects it: a later look whose blank was
    # filled upstream, without the indicator, changes the adjustment.
    full = [[a, y, 1 if x is None else x] for a, y, x in ISSUE_179_ROWS]
    look1 = _write_csv(tmp_path / "look1.csv", ["arm", "revenue", "pre"], full)
    look2 = _write_csv(
        tmp_path / "look2.csv",
        ["arm", "revenue", "pre"],
        [*full, ["control", 9, None], ["treatment", 10, 8]],
    )
    look3 = _write_csv(
        tmp_path / "look3.csv",
        ["arm", "revenue", "pre"],
        [*full, ["control", 9, 4], ["treatment", 10, 8]],
    )
    state = tmp_path / "state.json"
    for path in (look1, look2):
        result = _sequential_look(
            path, state, "--covariate-column", "pre", "--cuped-missing", "indicator"
        )
        assert result.exit_code == 0, result.output
    third = _sequential_look(look3, state, "--covariate-column", "pre")
    assert third.exit_code == 1
    assert "cuped_settings" in third.output


def test_a_covariate_the_user_adds_between_looks_is_still_a_mismatch(tmp_path: Path) -> None:
    # Only an indicator ablift adds is exempt; a user's own column of the same name is not.
    rows = _filled(ISSUE_179_ROWS, 0.0)
    path = _write_csv(tmp_path / "look.csv", ["arm", "revenue", "pre", "pre_missing"], rows)
    state = tmp_path / "state.json"
    first = _sequential_look(path, state, "--covariate-column", "pre")
    assert first.exit_code == 0, first.output
    second = _sequential_look(path, state, "--covariate-column", "pre,pre_missing")
    assert second.exit_code == 1
    assert "cuped_settings" in second.output


def test_cuped_missing_still_rejects_non_numeric_covariates(tmp_path: Path) -> None:
    rows = [list(r) for r in ISSUE_179_ROWS]
    rows[3][2] = "n/a"
    path = _write_csv(tmp_path / "bad.csv", ["arm", "revenue", "pre"], rows)
    code, out = _run(path, "--covariate-column", "pre", "--cuped-missing", "indicator")
    assert code == 1
    assert "Column 'pre' must be numeric" in out


def test_cuped_missing_rejects_an_all_blank_covariate(tmp_path: Path) -> None:
    rows = [[a, y, None] for a, y, _ in ISSUE_179_ROWS]
    path = _write_csv(tmp_path / "empty.csv", ["arm", "revenue", "pre"], rows)
    code, out = _run(path, "--covariate-column", "pre", "--cuped-missing", "indicator")
    assert code == 1
    assert "'pre' is blank in every row" in out


def test_cuped_missing_indicator_needs_a_covariate(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "x.csv", ["arm", "revenue", "pre"], ISSUE_179_ROWS)
    code, out = _run(path, "--cuped-missing", "indicator")
    assert code == 2
    assert "--cuped-missing" in out and "--covariate-column" in out


def test_row_only_options_are_rejected_on_json(tmp_path: Path) -> None:
    path = tmp_path / "in.json"
    path.write_text(
        json.dumps(
            {
                "primary_metric": "conversion_rate",
                "variants": [
                    {"name": "control", "is_control": True, "visitors": 100, "conversions": 10},
                    {"name": "treatment", "is_control": False, "visitors": 100, "conversions": 12},
                ],
            }
        ),
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        cli, ["analyze", str(path), "--no-config", "--cuped-missing", "indicator"]
    )
    assert result.exit_code == 2, result.output
    assert "--cuped-missing" in result.output


@pytest.mark.parametrize("suffix", [".csv", ".json"])
def test_invalid_config_value_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.ablift]\ncuped_missing = "indcator"\n', encoding="utf-8"
    )
    path = tmp_path / f"in{suffix}"
    if suffix == ".csv":
        path.write_text("arm,visitors,conversions\ncontrol,100,10\ntreatment,100,12\n")
    else:
        variants = [
            {"name": "control", "is_control": True, "visitors": 100, "conversions": 10},
            {"name": "treatment", "is_control": False, "visitors": 100, "conversions": 12},
        ]
        path.write_text(json.dumps({"variants": variants}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(cli, ["analyze", str(path)])
    assert result.exit_code == 2, result.output

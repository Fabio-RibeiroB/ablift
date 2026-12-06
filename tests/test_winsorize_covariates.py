"""Capping row-level CUPED covariates with ``--winsorize-covariates`` (#170).

The option only rewrites the covariate columns before the usual CUPED sums are taken, so it
is checked against the same analysis run on a column the user capped upstream.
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


@pytest.fixture(scope="module")
def heavy_tailed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The generator from #170, smaller: shared spend propensity, no true effect."""
    rng = np.random.default_rng(42)
    n = 4000
    s = np.exp(rng.normal(2, 1.5, 2 * n))
    x = np.round(s * np.exp(rng.normal(0, 0.5, 2 * n)), 6)
    y = np.round(s * np.exp(rng.normal(0, 0.5, 2 * n)), 6)
    arm = np.repeat(["control", "treatment"], n)
    cap = np.quantile(x, 0.99)
    flag = (x > np.quantile(x, 0.995)).astype(int)  # a rare 0/1 covariate
    rows = [
        [a, repr(float(yy)), repr(float(xx)), repr(float(min(xx, cap))), int(f)]
        for a, yy, xx, f in zip(arm, y, x, flag, strict=True)
    ]
    return _write_csv(
        tmp_path_factory.mktemp("wins") / "wins.csv",
        ["arm", "revenue", "pre_revenue", "pre_revenue_capped", "whale_flag"],
        rows,
    )


def test_winsorize_covariates_matches_covariate_capped_upstream(heavy_tailed: Path) -> None:
    capped_upstream = _ok(
        heavy_tailed, "--winsorize", "0.99", "--covariate-column", "pre_revenue_capped"
    )
    capped_here = _ok(
        heavy_tailed,
        "--winsorize",
        "0.99",
        "--winsorize-covariates",
        "--covariate-column",
        "pre_revenue",
    )
    raw = _ok(heavy_tailed, "--winsorize", "0.99", "--covariate-column", "pre_revenue")

    _assert_same_estimates(capped_here, capped_upstream)
    cuped_here = _interpretation(capped_here)["cuped"]
    cuped_upstream = _interpretation(capped_upstream)["cuped"]
    assert cuped_here["theta"] == pytest.approx(cuped_upstream["theta"], rel=1e-9)
    # The point of #170: the capped covariate removes much more variance than the raw one.
    assert (
        cuped_here["variance_reduction_pct"]
        > _interpretation(raw)["cuped"]["variance_reduction_pct"] + 10
    )
    width = capped_here["comparisons"][0]["ci_high"] - capped_here["comparisons"][0]["ci_low"]
    raw_width = raw["comparisons"][0]["ci_high"] - raw["comparisons"][0]["ci_low"]
    assert width < raw_width

    winsor = _interpretation(capped_here)["winsorization"]
    cov = winsor["covariates"]["pre_revenue"]
    upstream_cap = float(np.max(np.loadtxt(heavy_tailed, delimiter=",", skiprows=1, usecols=3)))
    assert cov["cap_value"] == pytest.approx(upstream_cap, rel=1e-6)
    assert cov["capped_count"] == 80  # 1% of 8,000 rows
    assert set(cov["per_variant_capped"]) == {"control", "treatment"}


def test_winsorize_without_the_flag_leaves_covariates_raw(heavy_tailed: Path) -> None:
    out = _ok(heavy_tailed, "--winsorize", "0.99", "--covariate-column", "pre_revenue")
    assert "covariates" not in _interpretation(out)["winsorization"]


def test_winsorize_covariates_leaves_0_1_columns_alone(heavy_tailed: Path) -> None:
    # Capping a rare 0/1 flag at its 0.99 quantile would turn it into a constant 0.
    with_flag = _ok(
        heavy_tailed,
        "--winsorize",
        "0.99",
        "--winsorize-covariates",
        "--covariate-column",
        "pre_revenue,whale_flag",
    )
    upstream = _ok(
        heavy_tailed,
        "--winsorize",
        "0.99",
        "--covariate-column",
        "pre_revenue_capped,whale_flag",
    )
    _assert_same_estimates(with_flag, upstream)
    assert _interpretation(with_flag)["cuped"]["effective_rank"] == 2
    covs = _interpretation(with_flag)["winsorization"]["covariates"]
    assert set(covs) == {"pre_revenue"}


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--winsorize-covariates", "--covariate-column", "pre_revenue"], "--winsorize"),
        (["--winsorize", "0.99", "--winsorize-covariates"], "--covariate-column"),
    ],
)
def test_winsorize_covariates_needs_winsorize_and_a_covariate(
    heavy_tailed: Path, args: list[str], message: str
) -> None:
    code, out = _run(heavy_tailed, *args)
    assert code == 2
    assert "--winsorize-covariates" in out and message in out


def test_a_cap_that_would_make_a_covariate_constant_is_refused(tmp_path: Path) -> None:
    # The maintainer's case on #201: pre-period revenue is 0 for over 99% of users, so its
    # 0.99 quantile is 0 and capping would turn it into a constant 0. Raw, it still removes
    # variance; capped, CUPED would silently drop to 0% variance reduction.
    rng = np.random.default_rng(11)
    n = 5000
    spenders = rng.random(2 * n) < 0.006
    pre = np.where(spenders, np.round(np.exp(rng.normal(4, 1, 2 * n)), 2), 0.0)
    revenue = np.round(0.5 * pre + np.exp(rng.normal(0, 1, 2 * n)), 4)
    arm = np.repeat(["control", "treatment"], n)
    path = _write_csv(
        tmp_path / "sparse.csv",
        ["arm", "revenue", "pre_revenue"],
        [[a, y, x] for a, y, x in zip(arm, revenue, pre, strict=True)],
    )
    assert np.quantile(pre, 0.99) == 0.0

    raw = _ok(path, "--winsorize", "0.99", "--covariate-column", "pre_revenue")
    assert _interpretation(raw)["cuped"]["variance_reduction_pct"] > 5

    code, out = _run(
        path, "--winsorize", "0.99", "--winsorize-covariates", "--covariate-column", "pre_revenue"
    )
    assert code == 1
    assert "'pre_revenue'" in out and "constant" in out
    assert "--winsorize-covariates" in out


def test_a_covariate_that_was_already_constant_is_not_refused(heavy_tailed: Path) -> None:
    # Capping cannot make a constant column constant; CUPED handles it as it does uncapped.
    rows = np.loadtxt(heavy_tailed, delimiter=",", skiprows=1, usecols=(1, 2), dtype=str)
    arm = np.repeat(["control", "treatment"], rows.shape[0] // 2)
    path = _write_csv(
        heavy_tailed.parent / "const.csv",
        ["arm", "revenue", "pre_revenue", "region"],
        [[a, y, x, 3] for a, (y, x) in zip(arm, rows, strict=True)],
    )
    out = _ok(
        path,
        "--winsorize",
        "0.99",
        "--winsorize-covariates",
        "--covariate-column",
        "pre_revenue,region",
    )
    assert set(_interpretation(out)["winsorization"]["covariates"]) == {"pre_revenue", "region"}


def test_winsorize_covariates_is_rejected_on_json(tmp_path: Path) -> None:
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
        cli, ["analyze", str(path), "--no-config", "--winsorize-covariates"]
    )
    assert result.exit_code == 2, result.output
    assert "--winsorize-covariates" in result.output


@pytest.mark.parametrize("suffix", [".csv", ".json"])
def test_invalid_config_value_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.ablift]\nwinsorize_covariates = 0\n", encoding="utf-8"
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
    assert result.exit_code == 1, result.output
    assert "winsorize_covariates" in result.output


def test_winsorize_covariates_works_with_cuped_missing_indicator() -> None:
    """Blanks are filled before covariate winsorization; the 0/1 missing indicator is left uncapped."""
    rows = ["variant,revenue,pre_spend"]
    for i in range(60):
        arm = "control" if i % 2 == 0 else "treatment"
        pre = "" if i < 10 else ("5000.0" if i == 59 else str(10.0 + i))
        rev = str(20.0 + i if i < 59 else 9000.0)
        rows.append(f"{arm},{rev},{pre}")
    res = CliRunner().invoke(
        cli,
        [
            "analyze",
            "-",
            "--method",
            "fixed",
            "--no-config",
            "--covariate-column",
            "pre_spend",
            "--cuped-missing",
            "indicator",
            "--winsorize",
            "0.95",
            "--winsorize-covariates",
        ],
        input="\n".join(rows) + "\n",
    )
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    interp = data["analysis_settings"]["input_interpretation"]
    assert interp["cuped_missing"]["covariates"]["pre_spend"]["missing_count"] == 10
    assert list(interp["winsorization"]["covariates"].keys()) == ["pre_spend"]
    assert interp["winsorization"]["covariates"]["pre_spend"]["capped_count"] >= 1

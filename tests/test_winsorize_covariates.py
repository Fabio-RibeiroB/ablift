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


def test_winsorize_covariates_needs_winsorize(heavy_tailed: Path) -> None:
    code, out = _run(heavy_tailed, "--winsorize-covariates", "--covariate-column", "pre_revenue")
    assert code == 2
    assert "--winsorize-covariates" in out and "--winsorize" in out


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


def test_winsorize_covariates_works_with_cuped_missing_indicator() -> None:
    """Blanks are filled after covariate winsorization; the 0/1 missing indicator is left uncapped."""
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


def _with_blanks(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pre-period spend that is blank for 40% of users and negative for some (refunds)."""
    rng = np.random.default_rng(406)
    n = 400
    s = np.exp(rng.normal(1, 1.2, 2 * n))
    x = np.round(s * np.exp(rng.normal(0, 0.4, 2 * n)) - 3.0, 4)
    y = np.round(s * np.exp(rng.normal(0, 0.4, 2 * n)), 4)
    arm = np.repeat(["control", "treatment"], n)
    blank = rng.random(2 * n) < 0.4
    cap = np.quantile(x[~blank], 0.95)  # the cap on observed cells, as the user would set it
    rows = [
        [a, yy, None if b else xx, None if b else min(xx, cap)]
        for a, yy, xx, b in zip(arm, y, x, blank, strict=True)
    ]
    path = _write_csv(
        tmp_path / "blanks.csv", ["arm", "revenue", "pre_spend", "pre_spend_capped"], rows
    )
    return path, arm, y, np.where(blank, np.nan, x), blank


def test_winsorize_covariates_caps_observed_cells_before_blanks_are_filled(tmp_path: Path) -> None:
    """Issue #406: the cap comes from the observed covariate values, not the synthetic 0s."""
    path, arm, y, x, blank = _with_blanks(tmp_path)
    observed = x[~blank]
    cap = float(np.quantile(observed, 0.95))
    indicator = ("--cuped-missing", "indicator", "--winsorize", "0.95")

    capped_here = _ok(path, *indicator, "--winsorize-covariates", "--covariate-column", "pre_spend")
    upstream = _ok(path, *indicator, "--covariate-column", "pre_spend_capped")
    _assert_same_estimates(capped_here, upstream)

    cov = _interpretation(capped_here)["winsorization"]["covariates"]["pre_spend"]
    assert cov["cap_value"] == pytest.approx(cap, rel=1e-12)
    assert cov["capped_count"] == int(np.sum(observed > cap))
    assert cov["capped_rate"] == pytest.approx(np.mean(observed > cap))
    missing = _interpretation(capped_here)["cuped_missing"]["covariates"]["pre_spend"]
    assert missing["missing_count"] == int(blank.sum())

    # The lift is the arm coefficient of y ~ arm * (X - X_bar) (statsmodels), with X the capped,
    # 0-filled covariate and its missing indicator, and y the outcome capped at its own quantile.
    sm = pytest.importorskip("statsmodels.api")
    y_capped = np.minimum(y, np.quantile(y, 0.95))
    covs = np.column_stack([np.where(blank, 0.0, np.minimum(x, cap)), blank.astype(float)])
    centred = covs - covs.mean(axis=0)
    t = (arm == "treatment").astype(float)
    design = sm.add_constant(np.column_stack([t, centred, t[:, None] * centred]))
    fit = sm.OLS(y_capped, design).fit()
    lift = capped_here["comparisons"][0]["absolute_lift"]
    assert lift == pytest.approx(fit.params[1], rel=1e-9)


def test_a_covariate_mostly_blank_is_capped_on_its_observed_values(tmp_path: Path) -> None:
    """The issue's repro: 96 of 100 cells blank used to put the cap at the synthetic 0."""
    rows = []
    observed = {0: 10, 1: 11, 50: 60, 51: 61}
    for i in range(100):
        rows.append(["control" if i < 50 else "treatment", 20 + (i * 37) % 50, observed.get(i)])
    path = _write_csv(tmp_path / "cuped_win.csv", ["arm", "revenue", "pre_rev"], rows)
    out = _ok(
        path,
        "--cuped-missing",
        "indicator",
        "--winsorize",
        "0.95",
        "--winsorize-covariates",
        "--covariate-column",
        "pre_rev",
    )
    cov = _interpretation(out)["winsorization"]["covariates"]["pre_rev"]
    assert cov["cap_value"] == pytest.approx(np.quantile([10, 11, 60, 61], 0.95))
    assert cov["capped_count"] == 1


def test_a_negative_covariate_with_blanks_is_still_capped(tmp_path: Path) -> None:
    """Filled 0s sat above every negative value, so the cap used to land on 0 and cap nothing."""
    rng = np.random.default_rng(7)
    x = -np.round(np.exp(rng.normal(1, 1, 200)), 4)
    rows = [
        [
            "control" if i < 100 else "treatment",
            round(5 - xx + rng.normal(), 4),
            None if i % 4 == 0 else xx,
        ]
        for i, xx in enumerate(x)
    ]
    path = _write_csv(tmp_path / "neg.csv", ["arm", "revenue", "pre_refunds"], rows)
    observed = np.array([r[2] for r in rows if r[2] is not None])
    out = _ok(
        path,
        "--cuped-missing",
        "indicator",
        "--winsorize",
        "0.9",
        "--winsorize-covariates",
        "--covariate-column",
        "pre_refunds",
    )
    cov = _interpretation(out)["winsorization"]["covariates"]["pre_refunds"]
    assert cov["cap_value"] == pytest.approx(np.quantile(observed, 0.9))
    assert cov["capped_count"] == int(np.sum(observed > np.quantile(observed, 0.9))) > 0

"""`ablift did`: difference-in-differences on geo and switchback panels."""

from __future__ import annotations

import csv
import json
import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from scipy import stats as sps
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.weightstats import CompareMeans
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.did import PANEL_ROLES, Panel, analyze_panel, build_panel, validate_panel
from ablift.reporting import render_did_report
from ablift.schemas import get_schema

HEADERS = {role: role for role in PANEL_ROLES}
GEO_CSV = str(Path(__file__).resolve().parents[1] / "examples" / "geo_panel.csv")
GEO_ARGS = ["did", GEO_CSV, "--columns", "unit=region,period=week,outcome=sales,treated=live"]


def _panel(outcome: np.ndarray, treated: np.ndarray) -> Panel:
    n_units, n_periods = outcome.shape
    return Panel(
        [f"u{i}" for i in range(n_units)],
        [str(t + 1) for t in range(n_periods)],
        np.asarray(outcome, dtype=float),
        np.asarray(treated, dtype=bool),
    )


def _geo(rng, n_treated=6, n_control=8, pre=6, post=4, effect=3.0, noise=1.0, trend=0.0):
    n, t = n_treated + n_control, pre + post
    z = np.arange(n) < n_treated
    d = np.outer(z, np.arange(t) >= pre)
    y = rng.normal(100, 20, (n, 1)) + rng.normal(0, 5, (1, t)) + effect * d
    y = y + noise * rng.standard_normal((n, t)) + trend * np.outer(z, np.arange(t))
    return _panel(y, d)


def _switchback(rng, n=8, t=12, effect=2.0):
    d = rng.integers(0, 2, (n, t)).astype(bool)
    y = rng.normal(50, 10, (n, 1)) + rng.normal(0, 3, (1, t)) + effect * d
    return _panel(y + rng.standard_normal((n, t)) * np.linspace(0.5, 2.0, n)[:, None], d)


def _dense_cr2(panel: Panel) -> tuple[float, float, float]:
    """Dummy-variable OLS with CR2 and Bell-McCaffrey df, built from the full hat matrix."""
    n, t = panel.outcome.shape
    x = np.column_stack(
        [
            panel.treated.ravel().astype(float),
            np.repeat(np.eye(n), t, axis=0),
            np.tile(np.eye(t), (n, 1))[:, 1:],
        ]
    )
    y = panel.outcome.ravel()
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    maker = np.eye(n * t) - x @ bread @ x.T
    residual = maker @ y
    vectors = []
    for i in range(n):
        rows = slice(i * t, (i + 1) * t)
        values, eigen = np.linalg.eigh(maker[rows, rows])
        inverse_root = np.where(values > 1e-10, 1 / np.sqrt(np.clip(values, 1e-10, None)), 0.0)
        adjust = eigen @ np.diag(inverse_root) @ eigen.T
        weight = adjust @ (x[rows] @ bread[:, 0])
        vectors.append(maker[:, rows] @ weight)
    scores = np.array([v @ y for v in vectors])
    assert np.allclose(maker @ residual, residual)
    p = np.array([[a @ b for b in vectors] for a in vectors])
    return beta[0], math.sqrt(np.sum(scores**2)), np.trace(p) ** 2 / np.sum(p * p)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("make", [_geo, _switchback], ids=["geo", "switchback"])
def test_matches_dense_dummy_regression(seed, make):
    panel = make(np.random.default_rng(seed))
    effect = analyze_panel(panel)["effect"]
    beta, se, df = _dense_cr2(panel)
    assert effect["estimate"] == pytest.approx(beta, rel=1e-10)
    assert effect["standard_error"] == pytest.approx(se, rel=1e-8)
    assert effect["df"] == pytest.approx(df, rel=1e-8)
    assert effect["p_value"] == pytest.approx(2 * sps.t.sf(abs(beta / se), df), rel=1e-6)
    half = sps.t.ppf(0.975, df) * se
    assert effect["ci_low"] == pytest.approx(beta - half, rel=1e-8)
    assert effect["ci_high"] == pytest.approx(beta + half, rel=1e-8)


def test_common_timing_is_the_unpooled_two_sample_of_unit_changes():
    panel = _geo(np.random.default_rng(1), n_treated=3, n_control=11)
    change = panel.outcome[:, 6:].mean(axis=1) - panel.outcome[:, :6].mean(axis=1)
    a, b = change[:3], change[3:]
    effect = analyze_panel(panel)["effect"]
    assert effect["estimate"] == pytest.approx(a.mean() - b.mean())
    assert effect["standard_error"] == pytest.approx(
        math.sqrt(a.var(ddof=1) / 3 + b.var(ddof=1) / 11)
    )
    df = (1 / 3 + 1 / 11) ** 2 / (1 / (9 * 2) + 1 / (121 * 10))
    assert effect["df"] == pytest.approx(df)


@pytest.mark.parametrize("make", [_geo, _switchback], ids=["geo", "switchback"])
def test_recovers_the_true_effect_with_large_unit_offsets(make):
    panel = make(np.random.default_rng(5), effect=3.0)
    shifted = _panel(panel.outcome + 1e9 * np.arange(len(panel.units))[:, None], panel.treated)
    near, far = analyze_panel(panel)["effect"], analyze_panel(shifted)["effect"]
    assert near["ci_low"] < 3.0 < near["ci_high"]
    assert far["estimate"] == pytest.approx(near["estimate"], rel=1e-5)
    assert far["standard_error"] == pytest.approx(near["standard_error"], rel=1e-5)


def test_cluster_robust_errors_differ_from_naive_ones_under_serial_correlation():
    rng = np.random.default_rng(3)
    panel = _geo(rng, pre=20, post=20, noise=0.0)
    walk = np.cumsum(rng.standard_normal(panel.outcome.shape), axis=1)
    panel = _panel(panel.outcome + walk, panel.treated)
    effect = analyze_panel(panel)["effect"]
    n, t = panel.outcome.shape
    d = panel.treated - panel.treated.mean(axis=1, keepdims=True)
    d = d - d.mean(axis=0)
    y = panel.outcome - panel.outcome.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=0)
    residual = y - effect["estimate"] * d
    naive = math.sqrt(np.sum(residual**2) / (n * t - n - t) / np.sum(d**2))
    assert effect["standard_error"] > 2 * naive


def test_pre_trend_flags_a_diverging_panel():
    result = analyze_panel(_geo(np.random.default_rng(2), trend=1.0))
    assert result["pre_trend"]["status"] == "failed"
    assert result["pre_trend"]["slope_difference"] == pytest.approx(1.0, abs=0.3)
    assert "pre_trend_violation" in result["risk_flags"]


def test_pre_trend_joint_test_catches_a_one_period_jump():
    panel = _geo(np.random.default_rng(4), n_treated=15, n_control=15, noise=0.5)
    y = panel.outcome.copy()
    y[:15, 2:4] += np.array([4.0, -4.0])  # no linear slope to speak of
    report = analyze_panel(_panel(y, panel.treated))["pre_trend"]
    assert report["joint_p_value"] < 1e-6 and report["status"] == "failed"


@pytest.mark.parametrize(("units", "runs"), [(9, False), (10, True)])
def test_pre_trend_joint_test_needs_enough_units(units, runs):
    report = analyze_panel(_geo(np.random.default_rng(2), units, units, pre=6))["pre_trend"]
    assert (report["joint_p_value"] is not None) is runs
    assert (report["reason"] is None) is runs


def test_pre_trend_needs_two_periods():
    result = analyze_panel(_geo(np.random.default_rng(2), pre=1))
    assert result["pre_trend"]["status"] == "not_testable"
    assert "pre_trend_untested" in result["risk_flags"]


def test_noise_free_panel_reports_zero_variance_but_still_judges_the_trend():
    flat = analyze_panel(_geo(np.random.default_rng(0), noise=0.0))
    assert flat["effect"]["estimate"] == pytest.approx(3.0)
    assert flat["effect"]["p_value"] is None and "zero_variance" in flat["risk_flags"]
    assert flat["pre_trend"]["status"] == "passed"
    assert (
        analyze_panel(_geo(np.random.default_rng(0), noise=0.0, trend=1.0))["pre_trend"]["status"]
        == "failed"
    )


def test_switchback_is_detected_and_has_no_pre_trend_check():
    result = analyze_panel(_switchback(np.random.default_rng(7)))
    assert result["design"] == "switchback"
    assert result["pre_trend"]["status"] == "not_applicable"
    assert result["panel"]["treatment_start"] is None


@pytest.mark.slow
@pytest.mark.parametrize(
    ("treated", "control", "pre"), [(2, 12, 4), (6, 6, 6), (4, 20, 8), (12, 12, 5)]
)
def test_false_positive_rates_hold_with_few_and_unbalanced_units(treated, control, pre):
    rng = np.random.default_rng(treated * 100 + control)
    effect = trend = 0
    runs = 2000
    for _ in range(runs):
        panel = _geo(rng, treated, control, pre=pre, effect=0.0)
        walk = np.cumsum(rng.standard_normal(panel.outcome.shape), axis=1)
        result = analyze_panel(_panel(panel.outcome + 0.5 * walk, panel.treated))
        effect += result["effect"]["significant"]
        trend += result["pre_trend"]["status"] == "failed"
    assert effect / runs < 0.065
    assert trend / runs < 0.07


@pytest.mark.slow
def test_switchback_false_positive_rate_holds():
    rng = np.random.default_rng(11)
    hits = sum(
        analyze_panel(_switchback(rng, effect=0.0))["effect"]["significant"] for _ in range(2000)
    )
    assert hits / 2000 < 0.07


def _without(panel: Panel, unit: str) -> Panel:
    keep = [i for i, name in enumerate(panel.units) if name != unit]
    names = [panel.units[i] for i in keep]
    return Panel(names, panel.periods, panel.outcome[keep], panel.treated[keep])


def _statsmodels_twfe(panel: Panel) -> float:
    """The treatment coefficient of an OLS on unit and period dummies, fitted by statsmodels."""
    n, t = panel.outcome.shape
    x = np.column_stack(
        [
            panel.treated.ravel().astype(float),
            np.repeat(np.eye(n), t, axis=0),
            np.tile(np.eye(t), (n, 1))[:, 1:],
        ]
    )
    return float(OLS(panel.outcome.ravel(), x).fit().params[0])


def _geo_example() -> Panel:
    with open(GEO_CSV, newline="") as handle:
        rows = list(csv.DictReader(handle))
    columns = {"unit": "region", "period": "week", "outcome": "sales", "treated": "live"}
    return build_panel(rows, columns)


def _repeated_schedules(panel: Panel) -> Panel:
    """Each switchback schedule twice, the copies in other positions, with fresh outcomes."""
    order = [0, 1, 2, 3, 2, 0, 3, 1]
    noise = np.random.default_rng(11).standard_normal((len(order), len(panel.periods)))
    return _panel(panel.outcome[order] + noise, panel.treated[order])


@pytest.mark.parametrize(
    "panel",
    [
        _geo_example(),
        _geo(np.random.default_rng(3), n_treated=3, n_control=5),
        _switchback(np.random.default_rng(7)),
        _repeated_schedules(_switchback(np.random.default_rng(5), n=4)),
    ],
    ids=["geo-example", "geo", "switchback", "switchback-repeated-schedules"],
)
def test_each_refit_matches_statsmodels_on_the_reduced_panel(panel):
    alpha = 0.1
    loo = analyze_panel(panel, alpha=alpha)["leave_one_out"]
    assert loo["n_refits"] + len(loo["skipped_units"]) == len(panel.units)
    assert [refit["unit"] for refit in loo["refits"]] == [
        unit for unit in panel.units if unit not in loo["skipped_units"]
    ]
    for refit in loo["refits"]:
        reduced = _without(panel, refit["unit"])
        assert refit["estimate"] == pytest.approx(_statsmodels_twfe(reduced), rel=1e-9)
        beta, se, df = _dense_cr2(reduced)
        assert refit["standard_error"] == pytest.approx(se, rel=1e-8)
        assert refit["df"] == pytest.approx(df, rel=1e-8)
        assert refit["p_value"] == pytest.approx(2 * sps.t.sf(abs(beta / se), df), rel=1e-6)
        half = sps.t.ppf(1 - alpha / 2, df) * se
        assert refit["ci_low"] == pytest.approx(beta - half, rel=1e-8)
        assert refit["ci_high"] == pytest.approx(beta + half, rel=1e-8)
        assert refit["significant"] == (refit["p_value"] < alpha)
        if panel.treated[:, 0].any():
            continue
        # One treatment window: CR2 is the unpooled two-sample standard error of unit changes.
        ever = reduced.treated.any(axis=1)
        start = int(np.argmax(reduced.treated[ever][0]))
        change = reduced.outcome[:, start:].mean(axis=1) - reduced.outcome[:, :start].mean(axis=1)
        compare = CompareMeans.from_data(change[ever], change[~ever])
        assert refit["standard_error"] == pytest.approx(compare.std_meandiff_separatevar)


def test_leave_one_out_visits_every_unit_when_unique_returns_a_column_inverse(monkeypatch):
    # NumPy 2.0.0 gives np.unique(axis=0, return_inverse=True) an (n, 1) inverse. Sorting that
    # as it is visits unit 0 every time and reports every other unit as skipped (PR #280).
    panel = _geo_example()
    expected = analyze_panel(panel)["leave_one_out"]
    unique = np.unique

    def numpy_200_unique(*args, **kwargs):
        result = unique(*args, **kwargs)
        if kwargs.get("return_inverse") and kwargs.get("axis") is not None:
            return result[0], result[1].reshape(-1, 1)
        return result

    monkeypatch.setattr(np, "unique", numpy_200_unique)
    assert analyze_panel(panel)["leave_one_out"] == expected


def test_leave_one_out_memory_does_not_grow_with_the_number_of_schedules():
    # A random switchback gives nearly every unit its own schedule. Holding the weights of every
    # schedule kept one (N-1) x T matrix per unit, about 140 panels' worth here (PR #280 review).
    panel = _switchback(np.random.default_rng(91), n=120, t=20)
    assert len(np.unique(panel.treated, axis=0)) == len(panel.units)
    tracemalloc.start()
    try:
        analyze_panel(panel)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 30 * panel.outcome.nbytes


def test_leave_one_out_on_the_example_panel():
    result = analyze_panel(_geo_example())
    loo = result["leave_one_out"]
    assert validate_json_schema(result, get_schema("did-output")) == []
    assert loo["n_refits"] == 12 and loo["skipped_units"] == []
    estimates = [refit["estimate"] for refit in loo["refits"]]
    assert (loo["estimate_min"], loo["estimate_max"]) == (min(estimates), max(estimates))
    assert loo["estimate_min"] == pytest.approx(7.4598, abs=1e-4)
    assert loo["estimate_max"] == pytest.approx(8.1596, abs=1e-4)
    shifts = {
        refit["unit"]: abs(refit["estimate"] - result["effect"]["estimate"])
        for refit in loo["refits"]
    }
    assert loo["most_influential_unit"] == max(shifts, key=shifts.__getitem__) == "dover"
    assert loo["estimate_without_most_influential"] == loo["estimate_max"]
    assert not loo["sign_changes"] and not loo["significance_changes"]
    assert loo["overturning_units"] == [] and result["risk_flags"] == []


def _one_unit_driven(shock: float) -> Panel:
    """Five treated and eight untreated units, where treated unit ``big`` has a local event."""
    change = np.array([shock, 0.2, 0.1, 0.15, 0.15, -0.2, 0.1, -0.1, 0.2, 0.0, -0.05, 0.05, 0.1])
    n = change.size
    after = np.arange(6) >= 4
    period = np.array([0.0, 0.5, -0.2, 0.3, 1.0, 0.7])
    wobble = np.outer(np.cos(np.arange(n)), [0.1, -0.1, 0.05, -0.05, 0.0, 0.0])
    y = 100 + 10 * np.arange(n)[:, None] + period + np.outer(change, after) + wobble
    d = np.outer(np.arange(n) < 5, after)
    units = ["big", *(f"u{i}" for i in range(1, n))]
    return Panel(units, [str(t + 1) for t in range(6)], y, d)


def test_leave_one_out_finds_the_unit_that_drives_the_estimate():
    result = analyze_panel(_one_unit_driven(shock=2.0))
    effect, loo = result["effect"], result["leave_one_out"]
    # The other treated units change by 0.15 on average and the untreated by 0.0125, so the
    # effect without "big" is 0.1375; its change of 2 pulls the estimate up to 0.5075.
    assert effect["estimate"] == pytest.approx(0.5075)
    assert loo["most_influential_unit"] == "big"
    assert loo["estimate_without_most_influential"] == pytest.approx(0.1375)
    assert loo["estimate_min"] == pytest.approx(0.1375)
    # The shock widens the interval as much as it moves the estimate, so the full panel is
    # inconclusive while the panel without "big" is significant.
    without_big = loo["refits"][0]
    assert not effect["significant"] and without_big["significant"]
    assert loo["significance_changes"] and not loo["sign_changes"]
    assert loo["overturning_units"] == [] and "influential_unit" not in result["risk_flags"]


def test_a_significant_result_that_rests_on_one_unit_is_flagged():
    base = _geo(np.random.default_rng(40), effect=1.0)
    outcome = base.outcome.copy()
    outcome[0, 6:] += 4.0  # a local event in one treated region after launch
    result = analyze_panel(_panel(outcome, base.treated))
    effect, loo = result["effect"], result["leave_one_out"]
    assert validate_json_schema(result, get_schema("did-output")) == []
    assert effect["significant"] and "influential_unit" in result["risk_flags"]
    assert loo["most_influential_unit"] == "u0" and loo["overturning_units"] == ["u6"]
    margin = effect["ci_high"] - effect["estimate"]
    for refit in loo["refits"]:
        overturned = not refit["significant"] and abs(refit["estimate"]) < margin
        assert overturned == (refit["unit"] == "u6")
    # Without u0 the estimate falls but so does its standard error: the result still stands.
    assert loo["refits"][0]["significant"]
    assert "`u6`" in render_did_report(result)


def test_losing_a_cluster_alone_does_not_flag_the_result():
    # Three treated units: dropping any one leaves two and a much wider interval, but the
    # estimates without each unit stay well away from zero.
    result = analyze_panel(_geo(np.random.default_rng(1), n_treated=3, effect=3.0, noise=1.0))
    loo = result["leave_one_out"]
    assert result["effect"]["significant"]
    margin = result["effect"]["ci_high"] - result["effect"]["estimate"]
    assert all(abs(refit["estimate"]) > margin for refit in loo["refits"])
    assert loo["overturning_units"] == [] and "influential_unit" not in result["risk_flags"]


@pytest.mark.parametrize("seed", range(20))
def test_one_unit_moves_a_common_timing_estimate_by_at_most_one_standard_error(seed):
    rng = np.random.default_rng(seed)
    panel = _geo(rng, n_treated=int(rng.integers(3, 7)), n_control=int(rng.integers(3, 7)))
    outcome = panel.outcome.copy()
    outcome[rng.integers(len(panel.units)), 6:] += rng.normal(0, 20)  # any one unit's shock
    result = analyze_panel(_panel(outcome, panel.treated), alpha=0.3)
    effect, refits = result["effect"], result["leave_one_out"]["refits"]
    for refit in refits:
        assert abs(refit["estimate"] - effect["estimate"]) <= effect["standard_error"] * (1 + 1e-9)
        assert effect["ci_low"] <= refit["estimate"] <= effect["ci_high"]
    assert not (effect["significant"] and result["leave_one_out"]["sign_changes"])


def test_each_refit_is_rescaled_without_the_dropped_unit():
    # A huge constant unit sets the full panel's scale; the rest are tiny. Refitting on the full
    # panel's scale would underflow the tiny refit's squared scores to a zero standard error.
    change = np.array([10.0, 11.0, 12.0, 0.0, 1.0, -1.0]) * 1e-30
    outcome = np.vstack([np.column_stack([np.zeros(6), change]), [1e150, 1e150]])
    treated = np.zeros((7, 2), dtype=bool)
    treated[:3, 1] = True
    panel = _panel(outcome, treated)
    refit = analyze_panel(panel)["leave_one_out"]["refits"][-1]
    alone = analyze_panel(_without(panel, "u6"))["effect"]
    assert refit["unit"] == "u6" and refit["significant"] and alone["significant"]
    for name in ("estimate", "standard_error", "p_value", "ci_low", "ci_high"):
        assert refit[name] == pytest.approx(alone[name], rel=1e-9)


def test_a_move_to_or_from_zero_is_not_a_sign_change():
    change = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
    treated = np.zeros((6, 2), dtype=bool)
    treated[:3, 1] = True
    noise = np.array([0.0, 0.0, 0.0, 0.1, -0.1, 0.0])
    result = analyze_panel(_panel(np.column_stack([np.zeros(6), change + noise]), treated))
    assert result["effect"]["estimate"] == pytest.approx(0.0, abs=1e-12)
    assert not result["leave_one_out"]["sign_changes"]


def test_units_that_cannot_be_dropped_are_skipped():
    panel = _geo(np.random.default_rng(4), n_treated=2, n_control=4)
    loo = analyze_panel(panel)["leave_one_out"]
    assert loo["skipped_units"] == ["u0", "u1"]
    assert [refit["unit"] for refit in loo["refits"]] == ["u2", "u3", "u4", "u5"]

    result = analyze_panel(_geo(np.random.default_rng(4), n_treated=2, n_control=2))
    assert validate_json_schema(result, get_schema("did-output")) == []
    loo = result["leave_one_out"]
    assert loo["n_refits"] == 0 and loo["skipped_units"] == ["u0", "u1", "u2", "u3"]
    assert loo["estimate_min"] is None and loo["most_influential_unit"] is None
    assert not loo["sign_changes"] and not loo["significance_changes"]
    assert "influential_unit" not in result["risk_flags"]
    assert "- Refits: 0 (skipped: `u0`, `u1`, `u2`, `u3`)" in render_did_report(result)


def test_zero_variance_refits_have_no_test():
    result = analyze_panel(_geo(np.random.default_rng(0), noise=0.0))
    assert validate_json_schema(result, get_schema("did-output")) == []
    for refit in result["leave_one_out"]["refits"]:
        assert refit["estimate"] == pytest.approx(3.0)
        assert refit["standard_error"] == 0.0 and refit["p_value"] is None
        assert refit["ci_low"] is None and not refit["significant"]


def _rows(panel: Panel, dates: bool = False) -> list[dict[str, object]]:
    return [
        {
            "unit": unit,
            "period": f"2026-01-{int(period):02d}" if dates else period,
            "outcome": repr(float(panel.outcome[i, j])),
            "treated": int(panel.treated[i, j]),
        }
        for j, period in reversed(list(enumerate(panel.periods)))
        for i, unit in enumerate(panel.units)
    ]


@pytest.mark.parametrize("dates", [False, True])
def test_rows_in_any_order_build_the_same_panel(dates):
    panel = _geo(np.random.default_rng(6), pre=8, post=4)
    built = build_panel(_rows(panel, dates), HEADERS)
    assert analyze_panel(built)["effect"] == analyze_panel(panel)["effect"]
    assert built.periods == sorted(built.periods, key=lambda p: p if dates else float(p))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r[:-1], "unbalanced"),
        (lambda r: [*r, r[0]], "more than one row"),
        (lambda r: [{**r[0], "treated": "maybe"}, *r[1:]], "'treated' must be 0 or 1"),
        (lambda r: [{**r[0], "outcome": ""}, *r[1:]], "outcome"),
        (lambda r: [{**r[0], "outcome": "1e200"}, *r[1:]], "magnitude"),
        (lambda r: [{**r[0], "period": "week one"}, *r[1:]], "ISO 8601"),
        (lambda r: [{**r[0], "unit": " "}, *r[1:]], "must not be blank"),
        (lambda r: [], "no data rows"),
        (lambda r: [{"unit": "a"}], "missing column"),
    ],
)
def test_bad_rows_are_rejected(change, message):
    rows = _rows(_geo(np.random.default_rng(6)))
    with pytest.raises(ValueError, match=message):
        build_panel(change(rows), HEADERS)


def _design_error(treated: list[list[int]], message: str) -> None:
    d = np.array(treated, dtype=bool)
    y = np.random.default_rng(0).standard_normal(d.shape)
    with pytest.raises(ValueError, match=message):
        analyze_panel(_panel(y, d))


def test_unsupported_designs_are_rejected():
    off = [0, 0, 0, 0]
    _design_error([[0, 1, 1, 1], [0, 0, 1, 1], off, off], "Staggered")
    _design_error([off] * 4, "No row is treated")
    _design_error([[1] * 4, [1] * 4, off, off], "never changes")
    _design_error([[0, 0, 1, 1]] * 4, "same 'treated' schedule")
    _design_error([[0, 0, 1, 1], off, off, off], "alone determines")
    _design_error([[0, 0, 1, 1]] * 3 + [off], "alone determines")
    _design_error([[0, 0, 1, 1], [0, 0, 1, 1], off], "at least 4 units")
    _design_error([[1] * 4, [0, 0, 1, 1], off, off], "Staggered")


def _write_csv(path, rows, headers=("unit", "period", "outcome", "treated")):
    lines = [",".join(headers)] + [",".join(str(r[k]) for k in PANEL_ROLES) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_cli_reads_mapped_csv_stdin_and_xlsx(tmp_path):
    from openpyxl import Workbook

    rows = _rows(_geo(np.random.default_rng(8)))
    names = ("region", "week", "sales", "live")
    path = tmp_path / "panel.csv"
    _write_csv(path, rows, names)
    mapping = "unit=region,period=week,outcome=sales,treated=live"
    runner = CliRunner()
    from_file = runner.invoke(cli, ["did", str(path), "--columns", mapping])
    assert from_file.exit_code == 0, from_file.output
    result = json.loads(from_file.stdout)
    assert validate_json_schema(result, get_schema("did-output")) == []
    from_stdin = runner.invoke(cli, ["did", "-", "--columns", mapping], input=path.read_text())
    assert json.loads(from_stdin.stdout) == result

    book = Workbook()
    sheet = book.active
    sheet.title = "Panel"
    sheet.append(list(PANEL_ROLES))
    for row in rows:
        sheet.append(
            [row["unit"], int(str(row["period"])), float(str(row["outcome"])), row["treated"]]
        )
    book.save(tmp_path / "panel.xlsx")
    from_xlsx = runner.invoke(cli, ["did", str(tmp_path / "panel.xlsx"), "--sheet", "Panel"])
    # openpyxl stores 16 significant digits.
    estimate = json.loads(from_xlsx.stdout)["effect"]["estimate"]
    assert estimate == pytest.approx(result["effect"]["estimate"], rel=1e-12)


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [
        (["--alpha", "2"], 2, "--alpha"),
        (["--columns", "visitors=n"], 2, "Unknown role"),
        (["--columns", "unit=outcome"], 2, "same header"),
        (["--columns", "unit=nope"], 2, "nope"),
    ],
)
def test_cli_errors(tmp_path, args, code, message):
    path = tmp_path / "panel.csv"
    _write_csv(path, _rows(_geo(np.random.default_rng(8))))
    res = CliRunner().invoke(cli, ["did", str(path), *args])
    assert res.exit_code == code and message in res.output


def test_staggered_rollback_is_rejected_but_a_crossover_is_not():
    off, on = [0, 0, 0, 0], [1, 1, 1, 1]
    _design_error([[1, 0, 0, 0], [1, 1, 0, 0], off, off], "Staggered")
    _design_error([[1, 1, 0, 0], [1, 1, 1, 0], on, off], "Staggered")
    crossover = np.array([[0, 1], [0, 1], [1, 0], [1, 0]], dtype=bool)
    y = np.random.default_rng(0).standard_normal(crossover.shape)
    result = analyze_panel(_panel(y, crossover))
    assert result["design"] == "switchback"
    assert result["panel"]["negative_weight_share"] == 0.0


def test_near_staggered_adoption_flags_negative_weights():
    starts = [1, 1, 3, 3, 5, 5, 8, 8]
    d = np.array([[t >= s for t in range(8)] for s in starts])
    d[0, 6] = False  # one reversed cell makes it look like a switchback
    y = np.random.default_rng(0).standard_normal(d.shape)
    result = analyze_panel(_panel(y, d))
    assert result["panel"]["negative_weight_share"] > 0.05
    assert "negative_weights" in result["risk_flags"]


def test_many_periods_do_not_build_a_period_by_period_matrix():
    import tracemalloc

    panel = _switchback(np.random.default_rng(0), n=4, t=20_000)
    tracemalloc.start()
    analyze_panel(panel)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 100e6


@pytest.mark.parametrize("scale", [1e-300, 1e-170, 1e140])
def test_results_do_not_depend_on_the_unit(scale):
    panel = _geo(np.random.default_rng(9))
    base = analyze_panel(panel)
    other = analyze_panel(_panel(panel.outcome * scale, panel.treated))
    assert other["risk_flags"] == base["risk_flags"]
    assert other["effect"]["p_value"] == pytest.approx(base["effect"]["p_value"], rel=1e-9)
    expected = base["effect"]["estimate"] * scale
    assert other["effect"]["estimate"] == pytest.approx(expected, rel=1e-9, abs=0)
    assert other["pre_trend"]["p_value"] == pytest.approx(base["pre_trend"]["p_value"], rel=1e-9)
    for mine, theirs in zip(
        other["leave_one_out"]["refits"], base["leave_one_out"]["refits"], strict=True
    ):
        assert mine["estimate"] == pytest.approx(theirs["estimate"] * scale, rel=1e-9, abs=0)
        assert mine["p_value"] == pytest.approx(theirs["p_value"], rel=1e-9)


def test_real_noise_on_a_huge_common_offset_is_not_zero_variance():
    panel = _geo(np.random.default_rng(10), noise=1.0)
    shifted = analyze_panel(_panel(panel.outcome + 1e14, panel.treated))
    assert "zero_variance" not in shifted["risk_flags"]
    flat = _geo(np.random.default_rng(10), noise=0.0)
    assert "zero_variance" in analyze_panel(_panel(flat.outcome + 1e9, flat.treated))["risk_flags"]


SHARED_KEYS = ("schema_version", "method", "design", "alpha", "panel", "pre_trend")


@pytest.mark.parametrize(
    "panel",
    [
        _geo(np.random.default_rng(2)),
        _geo(np.random.default_rng(2), trend=1.0),
        _geo(np.random.default_rng(2), pre=1),
        _geo(np.random.default_rng(2), n_treated=2),
        _switchback(np.random.default_rng(7)),
    ],
    ids=["geo", "pre-trend-failed", "pre-trend-untested", "few-units", "switchback"],
)
def test_validate_agrees_with_the_analysis_without_estimating(panel):
    checked, full = validate_panel(panel, alpha=0.1), analyze_panel(panel, alpha=0.1)
    assert validate_json_schema(checked, get_schema("did-validate-output")) == []
    assert checked["valid"] is True and "effect" not in checked
    assert {k: checked[k] for k in SHARED_KEYS} == {k: full[k] for k in SHARED_KEYS}
    assert checked["risk_flags"] == full["risk_flags"]


def test_validate_never_fits_the_effect(monkeypatch):
    def no_fit(panel):
        raise AssertionError("validate_panel must not fit the effect")

    monkeypatch.setattr("ablift.did._fit", no_fit)
    assert validate_panel(_geo(np.random.default_rng(2)))["valid"] is True


@pytest.mark.parametrize(
    "outcome",
    [
        lambda i, t: np.zeros((i.size, t.size)),
        lambda i, t: np.full((i.size, t.size), 7.3),
        lambda i, t: 1e9 + 0.1 * i[:, None] + 0.7 * t[None, :],
    ],
    ids=["zero", "constant", "additive-on-a-huge-offset"],
)
def test_validate_flags_an_outcome_with_nothing_left_to_explain(outcome):
    treated = _geo(np.random.default_rng(0)).treated
    panel = _panel(outcome(np.arange(14.0), np.arange(10.0)), treated)
    assert "zero_variance" in validate_panel(panel)["risk_flags"]
    assert "zero_variance" in analyze_panel(panel)["risk_flags"]


@pytest.mark.parametrize("offset", [0.0, 1e14])
def test_validate_does_not_call_real_noise_zero_variance(offset):
    panel = _geo(np.random.default_rng(10))
    assert (
        "zero_variance"
        not in validate_panel(_panel(panel.outcome + offset, panel.treated))["risk_flags"]
    )


@pytest.mark.parametrize("scale", [1e-300, 1e140])
def test_validate_does_not_depend_on_the_unit(scale):
    panel = _geo(np.random.default_rng(9), trend=1.0)
    base = validate_panel(panel)
    other = validate_panel(_panel(panel.outcome * scale, panel.treated))
    assert other["risk_flags"] == base["risk_flags"]
    expected = base["pre_trend"]["slope_difference"] * scale
    assert other["pre_trend"]["slope_difference"] == pytest.approx(expected, rel=1e-9, abs=0)


@pytest.mark.parametrize("run", [validate_panel, analyze_panel])
@pytest.mark.parametrize("bad", [math.nan, math.inf, 1e200])
def test_unusable_outcomes_are_rejected(run, bad):
    panel = _geo(np.random.default_rng(0))
    panel.outcome[0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        run(panel)


@pytest.mark.parametrize("alpha", [0.0, 1.0, math.nan])
def test_validate_rejects_a_bad_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        validate_panel(_geo(np.random.default_rng(0)), alpha=alpha)


@pytest.mark.parametrize(
    ("treated", "message"),
    [
        ([[0, 1, 1, 1], [0, 0, 1, 1], [0] * 4, [0] * 4], "Staggered"),
        ([[0, 0, 1, 1], [0] * 4, [0] * 4, [0] * 4], "alone determines"),
    ],
)
def test_validate_rejects_unsupported_designs(treated, message):
    d = np.array(treated, dtype=bool)
    with pytest.raises(ValueError, match=message):
        validate_panel(_panel(np.random.default_rng(0).standard_normal(d.shape), d))


def test_cli_validate_only_on_the_example_panel(tmp_path):
    out = tmp_path / "check.json"
    res = CliRunner().invoke(cli, [*GEO_ARGS, "--validate-only", "--output", str(out)])
    assert res.exit_code == 0, res.output
    result = json.loads(out.read_text())
    assert validate_json_schema(result, get_schema("did-validate-output")) == []
    assert result["valid"] is True and result["design"] == "common_timing"
    assert "effect" not in result


@pytest.mark.parametrize(
    ("panel", "flag"),
    [
        (_switchback(np.random.default_rng(7)), None),
        (_geo(np.random.default_rng(2), trend=1.0), "pre_trend_violation"),
    ],
    ids=["switchback", "pre-trend-failed"],
)
def test_cli_validate_only_exits_zero_on_a_valid_panel(tmp_path, panel, flag):
    path = tmp_path / "panel.csv"
    _write_csv(path, _rows(panel))
    res = CliRunner().invoke(cli, ["did", str(path), "--validate-only"])
    assert res.exit_code == 0, res.output
    result = json.loads(res.stdout)
    assert validate_json_schema(result, get_schema("did-validate-output")) == []
    assert "effect" not in result
    assert flag is None or flag in result["risk_flags"]


def test_cli_validate_only_exits_one_on_a_bad_panel(tmp_path):
    path = tmp_path / "panel.csv"
    _write_csv(path, _rows(_geo(np.random.default_rng(8)))[:-1])
    out = tmp_path / "check.json"
    res = CliRunner().invoke(cli, ["did", str(path), "--validate-only", "--output", str(out)])
    assert res.exit_code == 1 and "unbalanced" in res.output
    assert isinstance(res.exception, SystemExit) and not out.exists()


SECTIONS = (
    "Executive Summary",
    "Panel Summary",
    "Treatment Effect",
    "Pre-Trend Check",
    "Leave-One-Unit-Out",
)


def _status(report: str) -> str:
    return next(line for line in report.splitlines() if line.startswith("- **Status**"))


def _assert_report_shape(report: str) -> None:
    assert report.startswith("# Difference-in-Differences Report\n\n## Executive Summary\n")
    headings = [line[3:] for line in report.splitlines() if line.startswith("## ")]
    assert headings == [*SECTIONS, "Risk Flags"]
    assert report.endswith("\n") and "None%" not in report and "nan" not in report.split()


def test_report_on_a_common_timing_panel():
    report = render_did_report(analyze_panel(_geo(np.random.default_rng(1)), alpha=0.1))
    _assert_report_shape(report)
    assert _status(report) == "- **Status**: Statistically significant positive effect."
    assert "90% confidence interval" in report and "relative" in report
    assert "- **Evidence**: t = " in report and "df = " in report
    assert "- Design: `common_timing`" in report and "- Treatment start: `7`" in report
    assert "- TWFE negative weight share: 0.000%" in report
    assert "- Status: `passed`" in report and "- Pre-periods: 6" in report
    assert report.endswith("## Risk Flags\nNone\n")


def test_report_on_a_switchback_panel():
    report = render_did_report(analyze_panel(_switchback(np.random.default_rng(7))))
    _assert_report_shape(report)
    assert "- Design: `switchback`" in report and "- Treatment start: `n/a`" in report
    assert "- Status: `not_applicable`" in report and "- Pre-periods: n/a" in report
    assert "not applicable to a switchback" in report


def test_report_on_an_inconclusive_panel():
    result = analyze_panel(_geo(np.random.default_rng(1), effect=0.0))
    assert not result["effect"]["significant"]
    assert "Inconclusive" in _status(render_did_report(result))


def test_report_leads_with_a_pre_trend_violation():
    report = render_did_report(analyze_panel(_geo(np.random.default_rng(2), trend=1.0)))
    _assert_report_shape(report)
    status = _status(report)
    assert status.startswith("- **Status**: Warning") and "`pre_trend_violation`" in status
    assert "significant" not in status  # no verdict on an estimate that cannot be trusted
    assert "- Status: `failed`" in report and "- `pre_trend_violation`: " in report


def test_report_on_a_zero_variance_panel():
    report = render_did_report(analyze_panel(_geo(np.random.default_rng(0), noise=0.0)))
    _assert_report_shape(report)
    assert _status(report).startswith("- **Status**: Warning")
    assert "`zero_variance`" in _status(report)
    assert "no confidence interval" in report and "No t statistic or p-value" in report
    assert "| p-value | n/a |" in report and "| 95% confidence interval | n/a |" in report


def test_report_warns_about_few_clusters_and_negative_weights():
    few = render_did_report(analyze_panel(_geo(np.random.default_rng(2), n_treated=2)))
    assert "with a warning" in _status(few) and "`few_clusters`" in _status(few)
    starts = [1, 1, 3, 3, 5, 5, 8, 8]
    d = np.array([[t >= s for t in range(8)] for s in starts])
    d[0, 6] = False
    result = analyze_panel(_panel(np.random.default_rng(0).standard_normal(d.shape), d))
    assert "`negative_weights`" in _status(render_did_report(result))


def test_report_on_a_null_relative_lift():
    panel = _geo(np.random.default_rng(1))
    result = analyze_panel(_panel(panel.outcome - 1000.0, panel.treated))
    assert result["effect"]["relative_lift"] is None
    report = render_did_report(result)
    assert "relative lift unavailable" in report and "| Relative lift | n/a |" in report


def test_report_keeps_tiny_outcomes_readable():
    panel = _geo(np.random.default_rng(1))
    report = render_did_report(analyze_panel(_panel(panel.outcome * 1e-12, panel.treated)))
    estimate = next(line for line in report.splitlines() if line.startswith("| Estimate"))
    assert "e-12" in estimate


def test_cli_report_beside_json_on_disk_and_stdout(tmp_path):
    runner = CliRunner()
    out, report = tmp_path / "did.json", tmp_path / "did.md"
    both = runner.invoke(cli, [*GEO_ARGS, "--output", str(out), "--report", str(report)])
    assert both.exit_code == 0 and both.output == "", both.output
    result = json.loads(out.read_text())
    assert validate_json_schema(result, get_schema("did-output")) == []
    assert report.read_text() == render_did_report(result)

    to_stdout = runner.invoke(cli, [*GEO_ARGS, "--output", str(out), "--report", "-"])
    assert to_stdout.exit_code == 0 and to_stdout.output == report.read_text()

    report.unlink()
    json_to_stdout = runner.invoke(cli, [*GEO_ARGS, "--report", str(report)])
    assert json.loads(json_to_stdout.stdout) == result and report.exists()


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--report", "-"], "would collide with JSON output"),
        (["--report", "-", "--output", "-"], "would collide with JSON output"),
        (["--validate-only", "--report", "r.md"], "--validate-only cannot be combined"),
        (["--validate-only", "--report", "-"], "--validate-only cannot be combined"),
    ],
)
def test_cli_report_conflicts_exit_two(tmp_path, monkeypatch, extra, message):
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(cli, [*GEO_ARGS, *extra])
    assert res.exit_code == 2 and message in res.output, res.output
    assert not list(tmp_path.iterdir())

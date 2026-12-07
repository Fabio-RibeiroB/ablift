"""ARPU must not lose its variance when revenue sits far from zero with a small spread (#240).

``sum(y^2)`` of ``y = 1e7 + {0, 1}`` is about 1e17, whose float64 spacing (16) dwarfs the
centred sum of squares (about 250). Row-level input holds the raw values and centres them;
aggregate sums cannot, so they are rejected instead of reporting p = 0 with a zero-width interval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner
from scipy import stats as scipy_stats

from ablift.cli import cli
from ablift.connectors import build_payload_from_rows
from ablift.engine import analyze, parse_payload

OFFSETS = (0.0, 1e7, 1e9)
METHODS = ("fixed", "sequential", "bayesian")


def _arm(paying: int, n: int = 1000) -> np.ndarray:
    return np.array([1.0] * paying + [0.0] * (n - paying))


ARMS = {"control": _arm(500), "treatment": _arm(600)}


def _rows(offset: float, *, strata: bool = False) -> list[dict[str, Any]]:
    rows = []
    for arm, values in ARMS.items():
        for i, v in enumerate(values):
            row = {"arm": arm, "revenue": repr(float(v + offset))}
            if strata:
                row["region"] = "eu" if i % 2 else "us"
            rows.append(row)
    return rows


def _run(rows: list[dict[str, Any]], method: str, **defaults: Any) -> dict[str, Any]:
    if method != "sequential":
        defaults.pop("sequential_tau", None)
    payload = build_payload_from_rows(
        rows, defaults={"method": method, "primary_metric": "arpu", **defaults}
    )
    return analyze(parse_payload(payload)).to_dict()


def _welch(offset: float, alpha: float = 0.05) -> tuple[float, float, float]:
    """scipy's Welch test on the same float64 values ablift reads."""
    c, t = ARMS["control"] + offset, ARMS["treatment"] + offset
    res = scipy_stats.ttest_ind(t, c, equal_var=False)
    ci = res.confidence_interval(1.0 - alpha)
    return float(res.pvalue), float(ci.low), float(ci.high)


@pytest.mark.parametrize("offset", OFFSETS)
def test_row_level_fixed_matches_scipy_welch_at_any_offset(offset: float) -> None:
    comp = _run(_rows(offset), "fixed")["comparisons"][0]
    p, low, high = _welch(offset)
    assert comp["p_value"] == pytest.approx(p, rel=1e-9)
    assert comp["ci_low"] == pytest.approx(low, rel=1e-9)
    assert comp["ci_high"] == pytest.approx(high, rel=1e-9)
    assert comp["significant"] is True


# The default sequential_tau is 10% of the mean, so it moves with the offset by design.
TAU = {"sequential_tau": 0.05}
# float64 spaces values near 1e9 by 1.2e-7, so the means carry ~1e-6 of a 0.1 difference.
SHIFT_REL = 1e-5


def _assert_same(moved: dict[str, Any], base: dict[str, Any]) -> None:
    for key in ("p_value", "ci_low", "ci_high", "absolute_lift", "probability_beats_control"):
        if base.get(key) is not None:
            assert moved[key] == pytest.approx(base[key], rel=SHIFT_REL), key


@pytest.mark.parametrize("method", ("fixed", "sequential"))
@pytest.mark.parametrize("offset", OFFSETS[1:])
def test_row_level_results_do_not_depend_on_the_offset(method: str, offset: float) -> None:
    base = _run(_rows(0.0), method, **TAU)
    moved = _run(_rows(offset), method, **TAU)
    _assert_same(moved["comparisons"][0], base["comparisons"][0])


def _nig(mu0: float) -> dict[str, Any]:
    return {"nig": {"mu0": mu0, "kappa0": 1e-6, "alpha0": 1e-6, "beta0": 1e-7}}


@pytest.mark.parametrize("offset", OFFSETS[1:])
def test_row_level_bayesian_with_a_shifted_prior_does_not_depend_on_the_offset(
    offset: float,
) -> None:
    # The default prior centres on 0, so it is not shift-invariant (#281). A prior that moves
    # with the data shows the posterior itself keeps the exact variance.
    base = _run(_rows(0.0), "bayesian", priors=_nig(0.0))
    moved = _run(_rows(offset), "bayesian", priors=_nig(offset))
    _assert_same(moved["comparisons"][0], base["comparisons"][0])
    assert base["comparisons"][0]["probability_beats_control"] > 0.9999


@pytest.mark.parametrize("offset", OFFSETS)
def test_row_level_sequential_interval_is_wider_than_fixed(offset: float) -> None:
    fixed = _run(_rows(offset), "fixed")["comparisons"][0]
    seq = _run(_rows(offset), "sequential", **TAU)["comparisons"][0]
    assert seq["ci_high"] - seq["ci_low"] > fixed["ci_high"] - fixed["ci_low"] > 0.05


@pytest.mark.parametrize("method", ("fixed", "sequential"))
def test_row_level_stratified_does_not_depend_on_the_offset(method: str) -> None:
    base = _run(_rows(0.0, strata=True), method, stratum_column="region", **TAU)
    moved = _run(_rows(1e9, strata=True), method, stratum_column="region", **TAU)
    _assert_same(moved["stratified"]["overall"][0], base["stratified"]["overall"][0])


OFFSET_JSON: dict[str, Any] = {
    "experiment_name": "off",
    "primary_metric": "arpu",
    "variants": [
        {
            "name": "control",
            "visitors": 1000,
            "revenue_sum": 10000000500,
            "revenue_sum_squares": 100000010000000500,
            "is_control": True,
        },
        {
            "name": "treatment",
            "visitors": 1000,
            "revenue_sum": 10000000600,
            "revenue_sum_squares": 100000012000000600,
            "is_control": False,
        },
    ],
}


@pytest.mark.parametrize("method", METHODS)
def test_aggregate_sums_that_lost_the_variance_are_rejected(tmp_path: Path, method: str) -> None:
    path = tmp_path / "off.json"
    path.write_text(json.dumps(OFFSET_JSON))
    result = CliRunner().invoke(cli, ["analyze", str(path), "--method", method])
    assert result.exit_code == 1
    assert "revenue_sum_squares" in result.output
    assert "rounding" in result.output
    assert "row-level" in result.output


def test_lost_variance_is_rejected_in_a_secondary_arpu_metric() -> None:
    payload = {
        "experiment_name": "off",
        "method": "fixed",
        "primary_metric": "conversion_rate",
        "variants": [
            {"name": "control", "visitors": 1000, "conversions": 500, "is_control": True},
            {"name": "treatment", "visitors": 1000, "conversions": 600},
        ],
        "secondary_metrics": [
            {
                "name": "revenue",
                "metric": "arpu",
                "variants": [
                    {k: v for k, v in arm.items() if k != "is_control"}
                    for arm in OFFSET_JSON["variants"]
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="rounding"):
        analyze(parse_payload(payload))


def test_json_cannot_supply_centred_moments() -> None:
    payload = json.loads(json.dumps(OFFSET_JSON))
    payload["input_interpretation"] = {"_arpu_row_moments": {"control": 250.0}}
    with pytest.raises(ValueError, match="reserved"):
        parse_payload(payload)
    payload = json.loads(json.dumps(OFFSET_JSON))
    payload["variants"][0]["revenue_centred_ss"] = 250.0
    with pytest.raises(ValueError):
        parse_payload(payload)


EQUAL_OFFSET_JSON: dict[str, Any] = json.loads(json.dumps(OFFSET_JSON))
EQUAL_OFFSET_JSON["variants"][1].update(
    {k: OFFSET_JSON["variants"][0][k] for k in ("revenue_sum", "revenue_sum_squares")}
)


@pytest.mark.parametrize("method", METHODS)
def test_equal_means_do_not_hide_lost_variance(tmp_path: Path, method: str) -> None:
    # Both arms hold 500 ones and 500 zeros at 1e7: equal means, but the spread is still lost.
    path = tmp_path / "equal.json"
    path.write_text(json.dumps(EQUAL_OFFSET_JSON))
    result = CliRunner().invoke(cli, ["analyze", str(path), "--method", method])
    assert result.exit_code == 1
    assert "revenue_sum_squares" in result.output


def _moments(n: int, mean: float, sd: float) -> dict[str, Any]:
    return {
        "visitors": n,
        "revenue_sum": n * mean,
        "revenue_sum_squares": (n - 1) * sd * sd + n * mean * mean,
    }


def _two_arm(control: dict[str, Any], treatment: dict[str, Any], method: str) -> dict[str, Any]:
    return {
        "experiment_name": "precision",
        "method": method,
        "primary_metric": "arpu",
        "variants": [
            {"name": "control", "is_control": True, **control},
            {"name": "treatment", **treatment},
        ],
    }


@pytest.mark.parametrize("method", METHODS)
def test_constant_nonzero_price_in_both_arms_is_rejected_with_its_cause(
    tmp_path: Path, method: str
) -> None:
    # 1000 x 0.70 in both arms: the sums cannot tell it from a spread lost to rounding, so
    # the error must name the constant-price case, not only values far from zero.
    path = tmp_path / "const.json"
    path.write_text(
        json.dumps(_two_arm(_moments(1000, 0.7, 0.0), _moments(1000, 0.7, 0.0), method))
    )
    result = CliRunner().invoke(cli, ["analyze", str(path)])
    assert result.exit_code == 1
    assert "revenue_sum_squares" in result.output
    assert "same nonzero amount" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("method", METHODS)
def test_negligible_hidden_variance_is_accepted(method: str) -> None:
    # The constant control could hide a variance that grows the SE by ~1.8e-11, far below
    # 0.1% of the 2e-6 difference.
    payload = _two_arm(_moments(10**6, 50.0, 0.0), _moments(10**6, 50.000002, 0.001), method)
    comp = analyze(parse_payload(payload)).to_dict()["comparisons"][0]
    assert comp["absolute_lift"] == pytest.approx(2e-6, rel=1e-3)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("n", "mean", "sd"),
    [(10**6, 50.0, 10.0), (10**7, 50.0, 10.0), (10**8, 50.0, 10.0), (10**7, 200.0, 20.0)],
)
def test_realistic_aggregates_are_accepted(method: str, n: int, mean: float, sd: float) -> None:
    payload = _two_arm(_moments(n, mean, sd), _moments(n, mean * 1.001, sd), method)
    comp = analyze(parse_payload(payload)).to_dict()["comparisons"][0]
    assert comp["absolute_lift"] == pytest.approx(mean * 0.001, rel=1e-6)

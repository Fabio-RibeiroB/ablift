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


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("offset", OFFSETS[1:])
def test_row_level_results_do_not_depend_on_the_offset(method: str, offset: float) -> None:
    base = _run(_rows(0.0), method, **TAU)
    moved = _run(_rows(offset), method, **TAU)
    _assert_same(moved["comparisons"][0], base["comparisons"][0])


@pytest.mark.parametrize("offset", OFFSETS)
def test_row_level_bayesian_sees_the_difference(offset: float) -> None:
    comp = _run(_rows(offset), "bayesian")["comparisons"][0]
    assert comp["probability_beats_control"] > 0.9999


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
    assert result.exit_code != 0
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


def _aggregate(offset: float) -> dict[str, Any]:
    variants = [
        {
            "name": arm,
            "visitors": int(values.size),
            "revenue_sum": float(np.sum(values + offset)),
            "revenue_sum_squares": float(np.sum((values + offset) ** 2)),
            "is_control": arm == "control",
        }
        for arm, values in ARMS.items()
    ]
    return {
        "experiment_name": "off",
        "method": "bayesian",
        "primary_metric": "arpu",
        "variants": variants,
    }


def test_default_bayesian_prior_does_not_depend_on_the_offset() -> None:
    # At 1e5 the sums still resolve the variance; the default prior used to centre on 0.
    base = analyze(parse_payload(_aggregate(0.0))).to_dict()
    moved = analyze(parse_payload(_aggregate(1e5))).to_dict()
    p_base = base["comparisons"][0]["probability_beats_control"]
    assert p_base > 0.9999
    assert moved["comparisons"][0]["probability_beats_control"] == pytest.approx(p_base, rel=1e-6)
    assert moved["analysis_settings"]["priors"]["mu0"] == pytest.approx(1e5 + 0.55)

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

from ablift.bayesian import _snap_zero_variance_ties
from ablift.cli import cli
from ablift.connectors import build_payload_from_rows
from ablift.engine import analyze, parse_payload
from ablift.models import VariantInput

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


@pytest.mark.parametrize("offset", (1e3, 1e5, 1e6, 1e7, 1e9))
def test_row_level_bayesian_default_prior_does_not_depend_on_the_offset(offset: float) -> None:
    """Issue #281: default Bayesian ARPU reference prior is strictly shift-invariant."""
    base = _run(_rows(0.0), "bayesian")
    moved = _run(_rows(offset), "bayesian")
    _assert_same(moved["comparisons"][0], base["comparisons"][0])
    assert moved["comparisons"][0]["probability_beats_control"] > 0.9999
    assert moved["analysis_settings"]["priors"] == {
        "family": "normal_inverse_gamma",
        "mu0": None,
        "kappa0": 0.0,
        "alpha0": -0.5,
        "beta0": 0.0,
        "beta0_scale": "reference",
    }


def test_bayesian_arpu_small_n_tight_spread_far_from_zero_issue_281() -> None:
    """Exact #281 reproducer: 50.0 vs 50.0003 with sd=0.001, n=100 -> P(T > C) ~ 0.982."""
    n = 100
    base = np.linspace(-1.0, 1.0, n)
    base = (base - base.mean()) / base.std(ddof=1) * 0.001
    c_vals = 50.0 + base
    t_vals = 50.0003 + base
    rows = [{"arm": "control", "revenue": repr(float(v))} for v in c_vals] + [
        {"arm": "treatment", "revenue": repr(float(v))} for v in t_vals
    ]
    res = _run(rows, "bayesian", samples=100_000, random_seed=7)
    comp = res["comparisons"][0]
    # P(mu_t > mu_c) under the two exact Student-t_99(x_bar, 0.001 / 10) marginals is 0.9820
    # (scipy quadrature); 100k draws give a Monte Carlo SE of about 0.0004.
    assert comp["probability_beats_control"] == pytest.approx(0.9820, abs=0.003)
    assert comp["ci_low"] > 0.0


def test_bayesian_arpu_default_prior_is_independent_of_third_arm() -> None:
    """Adding an unrelated high-mean/high-variance third arm must not alter A vs B."""
    rng = np.random.default_rng(281)
    c_vals = 50.0 + rng.normal(0.0, 0.001, 100)
    t_vals = 50.001 + rng.normal(0.0, 0.001, 100)
    wild_vals = 500.0 + rng.normal(0.0, 200.0, 100)
    two_arm_rows = [{"arm": "control", "revenue": repr(float(v))} for v in c_vals] + [
        {"arm": "treatment", "revenue": repr(float(v))} for v in t_vals
    ]
    three_arm_rows = two_arm_rows + [{"arm": "wild", "revenue": repr(float(v))} for v in wild_vals]
    two = _run(two_arm_rows, "bayesian", samples=20_000, random_seed=7)["comparisons"][0]
    three = next(
        c
        for c in _run(three_arm_rows, "bayesian", samples=20_000, random_seed=7)["comparisons"]
        if c["treatment"] == "treatment"
    )
    assert three["probability_beats_control"] == two["probability_beats_control"]
    assert three["ci_low"] == two["ci_low"]
    assert three["ci_high"] == two["ci_high"]
    assert three["expected_loss"] == two["expected_loss"]


def test_bayesian_cuped_default_prior_is_shift_invariant() -> None:
    """Default Bayesian CUPED uses the same reference prior and is shift-invariant."""
    rng = np.random.default_rng(19)
    n = 200
    x_c = rng.normal(10.0, 2.0, n)
    x_t = rng.normal(10.0, 2.0, n)
    y_c = 1.5 * x_c + rng.normal(0.0, 0.5, n)
    y_t = 1.5 * x_t + 0.25 + rng.normal(0.0, 0.5, n)

    def cuped_res(offset: float) -> dict[str, Any]:
        rows = [
            {"arm": "control", "revenue": repr(float(y + offset)), "pre": repr(float(x))}
            for x, y in zip(x_c, y_c, strict=True)
        ] + [
            {"arm": "treatment", "revenue": repr(float(y + offset)), "pre": repr(float(x))}
            for x, y in zip(x_t, y_t, strict=True)
        ]
        payload = build_payload_from_rows(
            rows,
            defaults={
                "method": "bayesian",
                "primary_metric": "arpu",
                "samples": 20_000,
                "covariate_column": "pre",
            },
        )
        return analyze(parse_payload(payload)).to_dict()

    base = cuped_res(0.0)
    moved = cuped_res(1e5)
    assert moved["analysis_settings"]["priors"]["family"] == "cuped_normal_inverse_gamma"
    assert moved["analysis_settings"]["priors"]["beta0_scale"] == "reference"
    _assert_same(moved["comparisons"][0], base["comparisons"][0])


def test_bayesian_arpu_zero_variance_rounding_tie_does_not_ship() -> None:
    """1000 x 0.70 vs 999 x 0.70 differ by 1 ulp from float summation and must stay a tie."""
    rows = [{"arm": "control", "revenue": "0.70"} for _ in range(1000)] + [
        {"arm": "treatment", "revenue": "0.70"} for _ in range(999)
    ]
    res = _run(rows, "bayesian", samples=5_000, random_seed=7, decision_policy={"enabled": True})
    comp = res["comparisons"][0]
    assert comp["probability_beats_control"] == 0.0
    assert comp["expected_loss"] == 0.0
    assert comp["ci_low"] == 0.0
    assert comp["ci_high"] == 0.0
    assert res["recommendation"]["action"] == "continue_collecting_data"


def test_bayesian_arpu_zero_variance_rounding_tie_has_zero_lift() -> None:
    """A snapped tie reports a lift of exactly 0, inside its own [0, 0] interval (#399)."""
    rows = [{"arm": "control", "revenue": "0.1"} for _ in range(10)] + [
        {"arm": "treatment", "revenue": "0.1"} for _ in range(7)
    ]
    res = _run(rows, "bayesian", samples=1_000, random_seed=42)
    comp = res["comparisons"][0]
    assert (comp["absolute_lift"], comp["ci_low"], comp["ci_high"]) == (0.0, 0.0, 0.0)
    assert comp["relative_lift"] == 0.0
    assert comp["control_rate"] == comp["treatment_rate"]


def test_snap_keeps_rates_that_differ_beyond_rounding() -> None:
    """Tied constant draws align the rates only when the rates also tie within rounding.

    A safeguard: under the reference prior a constant arm's draws equal its rate, and the CLI's
    prior limits keep custom priors from collapsing different means onto one constant. If draws
    ever tied while the rates did not, the point estimates must not be overwritten.
    """
    arms = [
        VariantInput(name="c", visitors=10, is_control=True),
        VariantInput(name="t", visitors=7),
    ]
    draws = [np.full(4, 0.15), np.full(4, 0.15)]
    rates, snapped = _snap_zero_variance_ties(arms, [0.1, 0.2], draws)
    assert rates == [0.1, 0.2]
    assert snapped[1] is snapped[0]
    tied_rates, _ = _snap_zero_variance_ties(arms, [0.1, 0.1 + 1e-17], draws)
    assert tied_rates == [0.1, 0.1]


def test_bayesian_arpu_zero_variance_real_lift_is_preserved() -> None:
    """Two constant arms with a real difference (0.70 vs 0.80) are not snapped to a tie."""
    rows = [{"arm": "control", "revenue": "0.70"} for _ in range(100)] + [
        {"arm": "treatment", "revenue": "0.80"} for _ in range(100)
    ]
    res = _run(rows, "bayesian", samples=5_000, random_seed=7)
    comp = res["comparisons"][0]
    assert comp["probability_beats_control"] == 1.0
    assert comp["ci_low"] == pytest.approx(0.10)
    assert comp["ci_high"] == pytest.approx(0.10)


def test_bayesian_arpu_zero_variance_rescaling_tie_stays_invariant() -> None:
    """Scaling tied zero-variance arms by 10 must not flip probability_beats_control via 1 ulp."""
    payload: dict[str, Any] = {
        "method": "bayesian",
        "primary_metric": "arpu",
        "alpha": 0.05,
        "samples": 4_000,
        "random_seed": 1,
        "variants": [
            {
                "name": "arm0",
                "is_control": True,
                "visitors": 65538,
                "revenue_sum": 3.055377766605228e-251,
                "revenue_sum_squares": 0.0,
            },
            {
                "name": "arm1",
                "is_control": False,
                "visitors": 2,
                "revenue_sum": 9.323988423831145e-256,
                "revenue_sum_squares": 0.0,
            },
        ],
    }
    scaled = dict(
        payload,
        variants=[
            dict(v, revenue_sum=float(v["revenue_sum"]) * 10.0, revenue_sum_squares=0.0)
            for v in payload["variants"]
        ],
    )
    orig = analyze(parse_payload(payload)).comparisons[0]
    moved = analyze(parse_payload(scaled)).comparisons[0]
    assert orig.probability_beats_control == 0.0
    assert moved.probability_beats_control == 0.0
    assert orig.expected_loss == 0.0
    assert moved.expected_loss == 0.0


def _nig(mu0: float) -> dict[str, Any]:
    return {"nig": {"mu0": mu0, "kappa0": 1e-6, "alpha0": 1e-6, "beta0": 1e-7}}


@pytest.mark.parametrize("offset", OFFSETS[1:])
def test_row_level_bayesian_with_a_shifted_prior_does_not_depend_on_the_offset(
    offset: float,
) -> None:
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

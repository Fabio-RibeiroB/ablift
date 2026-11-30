"""The verdict must not depend on the unit of a continuous metric (issue #81).

Multiplying every revenue value by ``c`` multiplies each sum by ``c`` and each sum of squares or
cross product by the product of the two scales. Means, differences and standard errors scale
with it, so the test statistics, p-values and verdicts do not change. The ARPU property tests
live in ``test_properties.py``; these cover ratio metrics, CUPED and the zero-variance rules.
"""

from __future__ import annotations

import math

import pytest

from ablift.engine import analyze, parse_payload

SCALES = (1e-6, 1e-3, 1.0, 1e3, 1e6)
METHODS = ("fixed", "sequential")


def _arms(n: int, means: tuple[float, float], y_sd: float, x_sd: float, rho: float) -> list:
    """Two arms' moments for an outcome ``y`` (mean per arm) and a covariate ``x`` (mean 1.5)."""
    x_mean = 1.5
    return [
        {
            "n": n,
            "y": n * y_mean,
            "yy": (n - 1) * y_sd**2 + n * y_mean**2,
            "x": n * x_mean,
            "xx": (n - 1) * x_sd**2 + n * x_mean**2,
            "xy": (n - 1) * rho * y_sd * x_sd + n * y_mean * x_mean,
        }
        for y_mean in means
    ]


def _variants(arms: list, fields: tuple[str, ...], cy: float, cx: float) -> list:
    y, yy, x, xx, xy = fields
    return [
        {
            "name": "control" if i == 0 else "treatment",
            "is_control": i == 0,
            "visitors": a["n"],
            y: a["y"] * cy,
            yy: a["yy"] * cy * cy,
            x: a["x"] * cx,
            xx: a["xx"] * cx * cx,
            xy: a["xy"] * cy * cx,
        }
        for i, a in enumerate(arms)
    ]


def _ratio(method: str, arms: list, cy: float, cx: float) -> dict:
    fields = (
        "numerator_sum",
        "numerator_sum_squares",
        "denominator_sum",
        "denominator_sum_squares",
        "numerator_denominator_sum",
    )
    return {
        "method": method,
        "primary_metric": "ratio",
        "variants": _variants(arms, fields, cy, cx),
    }


def _cuped(method: str, arms: list, cy: float, cx: float) -> dict:
    fields = (
        "revenue_sum",
        "revenue_sum_squares",
        "covariate_sum",
        "covariate_sum_squares",
        "outcome_covariate_sum",
    )
    return {"method": method, "primary_metric": "arpu", "variants": _variants(arms, fields, cy, cx)}


def _assert_same_verdict(original: dict, scaled: dict) -> None:
    a = analyze(parse_payload(original)).comparisons[0]
    b = analyze(parse_payload(scaled)).comparisons[0]
    assert a.p_value is not None and b.p_value is not None
    assert math.isclose(a.p_value, b.p_value, rel_tol=1e-6), (a, b)
    assert a.significant == b.significant, (a, b)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("cy", SCALES)
@pytest.mark.parametrize("cx", SCALES)
def test_ratio_verdict_does_not_depend_on_units(method: str, cy: float, cx: float) -> None:
    # A tiny numerator spread: the old absolute 1e-18 variance floor in the sequential ratio
    # test swamped it in micro-units (p = 1 instead of 4e-300).
    arms = _arms(1_000, (2.0, 2.0004), y_sd=1e-4, x_sd=0.0, rho=0.0)
    _assert_same_verdict(_ratio(method, arms, 1.0, 1.0), _ratio(method, arms, cy, cx))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("cy", SCALES)
@pytest.mark.parametrize("cx", SCALES)
def test_cuped_verdict_does_not_depend_on_units(method: str, cy: float, cx: float) -> None:
    # A covariate with a small spread: its pooled sum of squares fell below the old absolute
    # 1e-15 threshold in micro-units, which silently switched the adjustment off (theta = 0).
    arms = _arms(20, (2.0, 2.6), y_sd=1.0, x_sd=0.001, rho=0.9)
    original, scaled = _cuped(method, arms, 1.0, 1.0), _cuped(method, arms, cy, cx)
    _assert_same_verdict(original, scaled)
    reduction = analyze(parse_payload(scaled)).analysis_settings.input_interpretation["cuped"]
    assert reduction["variance_reduction_pct"] == pytest.approx(81.0, rel=1e-6)


def _constant_arms(c_price: float, t_price: float, n: int = 1_000) -> dict:
    return {
        "method": "sequential",
        "primary_metric": "arpu",
        "variants": [
            {
                "name": name,
                "is_control": name == "control",
                "visitors": n,
                "revenue_sum": price * n,
                "revenue_sum_squares": price * price * n,
            }
            for name, price in (("control", c_price), ("treatment", t_price))
        ],
    }


@pytest.mark.parametrize("scale", SCALES)
def test_sequential_constant_arms_at_different_prices_are_decisive_in_any_unit(
    scale: float,
) -> None:
    c = analyze(parse_payload(_constant_arms(2.0 * scale, 3.0 * scale))).comparisons[0]
    assert c.significant
    assert c.p_value is not None and c.p_value < 1e-200


@pytest.mark.parametrize("price", (0.0, 1e-6, 2.0, 1e6))
def test_sequential_constant_arms_at_the_same_price_are_no_evidence(price: float) -> None:
    # Both arms constant at the same value (including all-zero revenue, where se = 0): no
    # evidence, and an interval that contains the zero difference.
    c = analyze(parse_payload(_constant_arms(price, price))).comparisons[0]
    assert not c.significant
    assert c.p_value == 1.0
    assert c.ci_low is not None and c.ci_high is not None
    assert c.ci_low <= 0.0 <= c.ci_high


# At large n the rounding bound on the difference in means, (n1 + n2) * eps * max|mean|, can
# exceed the true standard error. It must stand in for the SE only when there is no variance,
# or a real effect becomes no evidence at all.


def _fixed_and_sequential(payload: dict) -> tuple:
    fixed = analyze(parse_payload(dict(payload, method="fixed"))).comparisons[0]
    sequential = analyze(parse_payload(dict(payload, method="sequential"))).comparisons[0]
    return fixed, sequential


def test_sequential_ratio_finds_a_real_effect_at_a_billion_users_per_arm() -> None:
    # sd 0.002 around a ratio of 1.33 and a lift of 1e-6: z is about 22, while the rounding
    # bound is about 14 times the SE. main gave p = 6e-103; using the bound gave p = 1.
    arms = _arms(10**9, (2.0, 2.0 * (1 + 1e-6)), y_sd=0.002, x_sd=0.0, rho=0.0)
    fixed, sequential = _fixed_and_sequential(_ratio("sequential", arms, 1.0, 1.0))
    assert fixed.significant
    assert sequential.significant
    assert sequential.p_value is not None and sequential.p_value < 1e-50


def test_sequential_cuped_finds_a_real_effect_at_a_billion_users_per_arm() -> None:
    arms = _arms(10**9, (2.0, 2.0 * (1 + 1e-6)), y_sd=0.002, x_sd=0.5, rho=0.5)
    fixed, sequential = _fixed_and_sequential(_cuped("sequential", arms, 1.0, 1.0))
    assert fixed.significant
    assert sequential.significant
    assert sequential.p_value is not None and sequential.p_value < 1e-50


def test_sequential_arpu_finds_a_real_effect_at_a_billion_users_per_arm() -> None:
    # A billion users paying 9.99 in each arm, and 1000 vs 2000 paying 10.00: fixed gives
    # p = 1.8e-74, while main's rounding floor made the sequential test p = 1.
    def arm(name: str, at_ten: int) -> dict:
        n = 10**9
        return {
            "name": name,
            "is_control": name == "control",
            "visitors": n + at_ten,
            "revenue_sum": n * 9.99 + at_ten * 10.0,
            "revenue_sum_squares": n * 9.99**2 + at_ten * 100.0,
        }

    payload = {"primary_metric": "arpu", "variants": [arm("control", 1000), arm("t", 2000)]}
    fixed, sequential = _fixed_and_sequential(payload)
    assert fixed.p_value is not None and fixed.p_value < 1e-60
    assert sequential.significant
    assert sequential.p_value is not None and sequential.p_value < 1e-50

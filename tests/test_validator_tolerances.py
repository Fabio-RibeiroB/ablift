"""The ratio and CUPED consistency checks must not depend on the unit (issue #94).

``validate_ratio_aggregates`` and ``validate_cuped_aggregates`` check that each centred sum of
squares is non-negative and that the centred cross product obeys Cauchy-Schwarz, up to rounding.
A tolerance with an absolute part (``1e-9 * max(1.0, ...)``) is loose in small units: the same
impossible input was rejected in dollars and accepted in thousands of a dollar.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st

from ablift.engine import analyze, parse_payload
from ablift.stats import validate_cuped_aggregates, validate_ratio_aggregates

RATIO_FIELDS = (
    "numerator_sum",
    "numerator_sum_squares",
    "denominator_sum",
    "denominator_sum_squares",
    "numerator_denominator_sum",
)
CUPED_FIELDS = (
    "revenue_sum",
    "revenue_sum_squares",
    "covariate_sum",
    "covariate_sum_squares",
    "outcome_covariate_sum",
)


def _payload(metric: str, fields: tuple[str, ...], values: tuple[float, ...]) -> dict:
    return {
        "method": "fixed",
        "primary_metric": metric,
        "variants": [
            {
                "name": name,
                "is_control": name == "control",
                "visitors": 1000,
                **dict(zip(fields, values, strict=True)),
            }
            for name in ("control", "treatment")
        ],
    }


# The issue's repro: 1000 users per arm, s_yy = s_xx = 1000 and s_xy = 1010, a correlation of
# 1.01. The second set is the same data with both metrics x 1e-3.
ISSUE_94_DOLLARS = (2000.0, 5000.0, 1500.0, 3250.0, 4010.0)
ISSUE_94_MILLI = (2.0, 0.005, 1.5, 0.0032500000000000003, 0.00401)


@pytest.mark.parametrize("values", [ISSUE_94_DOLLARS, ISSUE_94_MILLI], ids=["dollars", "milli"])
def test_issue_94_ratio_correlation_above_one_is_rejected_in_any_unit(values: tuple) -> None:
    payload = _payload("ratio", RATIO_FIELDS, values)
    with pytest.raises(ValueError, match="numerator_denominator_sum .* Cauchy-Schwarz"):
        analyze(parse_payload(payload))


@pytest.mark.parametrize("values", [ISSUE_94_DOLLARS, ISSUE_94_MILLI], ids=["dollars", "milli"])
def test_issue_94_cuped_correlation_above_one_is_rejected_in_any_unit(values: tuple) -> None:
    payload = _payload("arpu", CUPED_FIELDS, values)
    with pytest.raises(ValueError, match="outcome_covariate_sum .* Cauchy-Schwarz"):
        analyze(parse_payload(payload))


SCALES = (1e-9, 1e-6, 1e-3, 1.0, 1e3, 1e6, 1e9)
# A sum of squares 1% below (sum ** 2) / n, a negative variance, scaled to each unit.
NEGATIVE_VARIANCE = (2000.0, 3960.0)


@pytest.mark.parametrize("scale", SCALES)
def test_ratio_negative_variance_is_rejected_in_any_unit(scale: float) -> None:
    s, ss = NEGATIVE_VARIANCE[0] * scale, NEGATIVE_VARIANCE[1] * scale * scale
    with pytest.raises(ValueError, match="numerator_sum_squares"):
        validate_ratio_aggregates(1000, s, ss, 1.0, 1.0, s / 1000)
    with pytest.raises(ValueError, match="denominator_sum_squares"):
        validate_ratio_aggregates(1000, 1.0, 1.0, s, ss, s / 1000)


@pytest.mark.parametrize("scale", SCALES)
def test_cuped_negative_variance_is_rejected_in_any_unit(scale: float) -> None:
    s, ss = NEGATIVE_VARIANCE[0] * scale, NEGATIVE_VARIANCE[1] * scale * scale
    with pytest.raises(ValueError, match="outcome sum of squares"):
        validate_cuped_aggregates(1000, s, ss, 1.0, 1.0, s / 1000)
    with pytest.raises(ValueError, match="covariate_sum_squares"):
        validate_cuped_aggregates(1000, 1.0, 1.0, s, ss, s / 1000)


def test_all_zero_sums_are_valid() -> None:
    # Every tolerance is zero here; exact-zero data must still pass.
    assert validate_cuped_aggregates(1000, 0.0, 0.0, 0.0, 0.0, 0.0) == (0.0, 0.0, 0.0)
    assert validate_ratio_aggregates(1000, 0.0, 0.0, 5.0, 0.025, 0.0) == (0.0, 0.0, 0.0)


def test_a_cross_product_with_no_variance_is_rejected() -> None:
    # Constant metrics: any centred cross product other than rounding error is impossible.
    with pytest.raises(ValueError, match="Cauchy-Schwarz"):
        validate_cuped_aggregates(1000, 0.0, 0.0, 0.0, 0.0, 1e-30)
    with pytest.raises(ValueError, match="Cauchy-Schwarz"):
        # 1000 users at 2e-9 / 1e-9: s_yy = s_xx = 0, but s_xy = 1e-15.
        validate_ratio_aggregates(1000, 2e-6, 4e-15, 1e-6, 1e-15, 3e-15)


def _rounded(sums: tuple[float, ...], digits: int) -> tuple[float, ...]:
    return tuple(float(f"{v:.{digits}g}") for v in sums)


@pytest.mark.parametrize("digits", [10, 12, 15])
def test_collinear_sums_exported_with_limited_digits_are_accepted(digits: int) -> None:
    # Average order value at one price: revenue = 9.987654321 * orders, so |corr| = 1 exactly. Sums
    # exported to 10-15 significant digits (Excel, R write.csv, a rounded SQL export) carry
    # more error than float64 summation; a relative floor keeps them valid in any unit.
    rng = np.random.default_rng(7)
    orders = rng.integers(0, 5, 1000).astype(float)
    revenue = 9.987654321 * orders
    for k in (1e-6, 1.0, 1e6):
        y, x = revenue * k, orders
        sums = (y.sum(), (y * y).sum(), x.sum(), (x * x).sum(), (y * x).sum())
        validate_ratio_aggregates(1000, *_rounded(sums, digits))
        validate_cuped_aggregates(1000, *_rounded(sums, digits))


def test_two_row_arm_exported_with_15_digits_is_accepted() -> None:
    # An arm of n = 2 always has |corr| = 1; 15-digit rounding alone must not reject it.
    validate_cuped_aggregates(
        2, 200.032099053715, 20006.4204290455, 44.0078447764792, 968.903723785042, 4401.48319331255
    )


def test_negative_raw_sum_of_squares_is_rejected_at_any_n() -> None:
    # Past n = 2**51 the summation bound covers the whole sum; a negative sum of squares is
    # still impossible.
    with pytest.raises(ValueError, match="outcome sum of squares"):
        validate_cuped_aggregates(2**51, 0.0, -5.0, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="denominator_sum_squares"):
        validate_ratio_aggregates(2**51, 1.0, 1.0, 5.0, -1.0, 0.0)


# Row-level data summed the way the connectors and warehouses do: pairwise (np.sum) or one value
# at a time in order (connectors._sequential_sum, a SQL SUM).
def _sequential(values: np.ndarray) -> float:
    total = 0.0
    for v in values.tolist():
        total += v
    return total


SUMMATIONS: dict[str, Callable[[np.ndarray], float]] = {
    "pairwise": lambda values: float(np.sum(values)),
    "sequential": _sequential,
}

# Values of either sign from 1e-3 to 1e3 (or exactly zero), so scaling by up to 1e9 either way
# never underflows a square and changes the data.
VALUES = st.one_of(
    st.just(0.0),
    st.floats(min_value=1e-3, max_value=1e3),
    st.floats(min_value=-1e3, max_value=-1e-3),
)
POSITIVE = st.floats(min_value=1e-2, max_value=1e3)


@st.composite
def rows(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """An outcome ``y`` and a positive covariate or denominator ``x`` for one arm."""
    n = draw(st.integers(min_value=2, max_value=60))
    if draw(st.booleans()):
        x = np.array(draw(st.lists(POSITIVE, min_size=n, max_size=n)))
    else:
        x = np.full(n, draw(POSITIVE))
    shape = draw(st.sampled_from(["independent", "linear", "constant"]))
    if shape == "independent":
        y = np.array(draw(st.lists(VALUES, min_size=n, max_size=n)))
    elif shape == "linear":  # Perfectly correlated, up to rounding: |corr| = 1.
        y = draw(VALUES) * x + draw(VALUES)
    else:
        y = np.full(n, draw(VALUES))
    return y, x


Sums = tuple[int, float, float, float, float, float]


def _sums(y: np.ndarray, x: np.ndarray, summation: str) -> Sums:
    total = SUMMATIONS[summation]
    return len(y), total(y), total(y * y), total(x), total(x * x), total(y * x)


def _tamper(sums: Sums, how: str) -> Sums:
    """Make the sums impossible by a margin of 1e-3 of the raw sums of squares, or leave them."""
    n, y, yy, x, xx, xy = sums
    if how == "negative_variance":
        return n, y, (y * y) / n - 1e-3 * yy, x, xx, xy
    if how == "correlation_above_one":
        s_yy = max(yy - (y * y) / n, 0.0)
        s_xx = max(xx - (x * x) / n, 0.0)
        s_xy = 1.01 * math.sqrt(s_yy * s_xx) + 1e-3 * math.sqrt(yy * xx)
        return n, y, yy, x, xx, s_xy + (y * x) / n
    return sums


def _accepted(validator: Callable[..., object], sums: Sums) -> bool:
    try:
        validator(*sums)
    except ValueError:
        return False
    return True


@example(  # An impossible correlation in thousandths of the unit, as in issue #94.
    data=(np.array([1.0, 3.0, 2.0]), np.array([1.0, 2.0, 1.5])),
    k=1e-3,
    summation="sequential",
    tamper="correlation_above_one",
)
@example(  # A constant metric, where the centred sums are pure rounding error.
    data=(np.full(7, 0.7), np.full(7, 9.99)), k=1e-9, summation="sequential", tamper="none"
)
@example(data=(np.zeros(5), np.full(5, 1.0)), k=1e9, summation="pairwise", tamper="none")
@given(
    data=rows(),
    k=st.floats(min_value=-9.0, max_value=9.0).map(lambda e: 10.0**e),
    summation=st.sampled_from(sorted(SUMMATIONS)),
    tamper=st.sampled_from(["none", "negative_variance", "correlation_above_one"]),
)
def test_scaling_the_rows_never_flips_accept_or_reject(
    data: tuple[np.ndarray, np.ndarray], k: float, summation: str, tamper: str
) -> None:
    y, x = data
    if tamper != "none":
        assume(float(np.sum(y * y)) > 0.0)
    original = _tamper(_sums(y, x, summation), tamper)
    scaled = _tamper(_sums(y * k, x * k, summation), tamper)
    for validator in (validate_ratio_aggregates, validate_cuped_aggregates):
        expected = tamper == "none"
        assert _accepted(validator, original) is expected, (validator.__name__, original)
        assert _accepted(validator, scaled) is expected, (validator.__name__, scaled)

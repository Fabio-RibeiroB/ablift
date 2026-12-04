"""``stats.sum_of_squares_is_feasible``: the ARPU check that ``sum_sq >= sum**2 / n``.

Reference values are computed with numpy from the per-user values the aggregates describe.
"""

import numpy as np
import pytest

from ablift.stats import sum_of_squares_is_feasible


def _aggregates(values: np.ndarray) -> tuple[int, float, float]:
    return len(values), float(values.sum()), float((values * values).sum())


@pytest.mark.parametrize("scale", [1e-100, 1e-6, 1.0, 1e6, 1e60])
def test_boundary_is_unit_free(scale):
    # floor = 100**2 / 100 = 100; 1e-6 relative slack either side of the boundary.
    n, total = 100, 100.0 * scale
    floor = total * total / n
    assert sum_of_squares_is_feasible(n, total, floor * (1 - 1e-7))
    assert sum_of_squares_is_feasible(n, total, floor)
    assert not sum_of_squares_is_feasible(n, total, floor * (1 - 1e-5))


@pytest.mark.parametrize("digits", [15, 10, 9, 8])
def test_constant_spend_arm_rounded_on_export_is_accepted(digits):
    # 1e7 users all paying 9.99: zero true variance, so only rounding separates sum_sq from
    # sum**2 / n.
    n = 10_000_000
    total = float(f"{9.99 * n:.{digits}g}")
    total_sq = float(f"{9.99 * 9.99 * n:.{digits}g}")
    assert sum_of_squares_is_feasible(n, total, total_sq)


def test_real_data_aggregates_are_feasible():
    rng = np.random.default_rng(0)
    values = np.where(rng.random(100_000) < 0.03, rng.lognormal(3, 1, 100_000), 0.0)
    assert sum_of_squares_is_feasible(*_aggregates(values))


def test_variance_passed_as_sum_of_squares_is_rejected():
    rng = np.random.default_rng(1)
    values = rng.normal(50.0, 5.0, 10_000)
    n, total, _ = _aggregates(values)
    assert not sum_of_squares_is_feasible(n, total, float(values.var(ddof=1)))


def test_single_user_needs_sum_sq_equal_to_square():
    assert sum_of_squares_is_feasible(1, 3.0, 9.0)
    assert not sum_of_squares_is_feasible(1, 3.0, 8.0)


def test_negative_sum_of_squares_is_rejected():
    assert not sum_of_squares_is_feasible(10, 0.0, -1e-12)
    assert sum_of_squares_is_feasible(10, 0.0, 0.0)

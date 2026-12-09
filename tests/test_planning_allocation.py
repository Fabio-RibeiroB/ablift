"""allocate_split and apportion_n on skewed splits and totals above 2**53 (issue #404)."""

import math
import random
import time

import pytest

from ablift.planning import allocate_split, apportion_n, fixed_horizon_duration_conversion


def _linear_allocate(n_total_required: float, proportions: list[float]) -> list[int]:
    """The original search: step the total by one until every arm gets its share."""
    n_total = max(math.ceil(n_total_required), 2 * len(proportions))
    while True:
        arms = apportion_n(n_total, proportions)
        if all(n >= max(2.0, n_total_required * p) for n, p in zip(arms, proportions, strict=True)):
            return arms
        n_total += 1


def _proportions(weights: list[float]) -> list[float]:
    total = sum(weights)
    return [w / total for w in weights]


@pytest.mark.parametrize(
    ("n_total", "proportions"),
    [
        (10**18 + 100, [0.7, 0.3]),
        (2**53 + 1, [0.5, 0.5]),
        (2**60 + 7, _proportions([2, 3, 5])),
        (10**20 + 3, _proportions([1, 1, 1])),
    ],
)
def test_apportion_keeps_every_visitor_above_2_pow_53(n_total, proportions):
    arms = apportion_n(n_total, proportions)
    assert sum(arms) == n_total
    for arm, p in zip(arms, proportions, strict=True):
        assert abs(arm - n_total * p) <= n_total * 1e-15 + 1


def test_allocate_split_matches_the_linear_search():
    rng = random.Random(404)
    for _ in range(500):
        k = rng.randint(2, 5)
        weights = [
            rng.choice([rng.random(), rng.random() * 0.05, 1, 2, 3]) + 0.01 for _ in range(k)
        ]
        proportions = _proportions(weights)
        required = rng.choice([rng.random() * 50, rng.random() * 1e4, float(rng.randint(1, 500))])
        assert allocate_split(required, proportions) == _linear_allocate(required, proportions)


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([1e9, 1], [1_500_000_000, 2]),
        ([1e15, 1], [1_500_000_000_000_000, 2]),
        ([1, 1e12], [2, 1_500_000_000_000]),
    ],
)
def test_allocate_split_is_closed_form_on_skewed_two_arm_splits(weights, expected):
    start = time.perf_counter()
    assert allocate_split(50.0, _proportions(weights)) == expected
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize("weights", [[1e9, 1, 1], [5, 3, 1e-7, 2], [1e6, 1, 1]])
def test_allocate_split_stays_fast_and_valid_on_skewed_multi_arm_splits(weights):
    proportions = _proportions(weights)
    start = time.perf_counter()
    arms = allocate_split(50.0, proportions)
    assert time.perf_counter() - start < 5.0
    assert all(n >= max(2.0, 50.0 * p) for n, p in zip(arms, proportions, strict=True))
    # The planned total reproduces the same arms when split again, as `ablift power` does.
    assert apportion_n(sum(arms), proportions) == arms


def test_fixed_duration_on_a_billion_to_one_split_returns():
    plan = fixed_horizon_duration_conversion(
        0.1, 0.2, 10_000, n_variants=2, expected_split=[1_000_000_000, 1]
    )
    assert plan.n_by_variant is not None and plan.n_total is not None
    assert plan.n_by_variant[1] >= 2
    assert plan.n_total == sum(plan.n_by_variant)

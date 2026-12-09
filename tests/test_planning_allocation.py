"""allocate_split and apportion_n on skewed splits and totals above 2**53 (issue #404)."""

import math
import random
import time
from fractions import Fraction

import pytest

from ablift.planning import allocate_split, apportion_n, fixed_horizon_duration_conversion


def _old_apportion(n_total: int, proportions: list[float]) -> list[int]:
    """apportion_n before #404, kept to pin results for ordinary totals."""
    exact = [n_total * p for p in proportions]
    floors = [math.floor(x) for x in exact]
    remainder = n_total - sum(floors)
    order = sorted(range(len(proportions)), key=lambda i: (exact[i] - floors[i], -i), reverse=True)
    for i in order[:remainder]:
        floors[i] += 1
    return floors


def _old_allocate(n_total_required: float, proportions: list[float]) -> list[int]:
    """allocate_split before #404: step the total by one until every arm gets its share."""
    n_total = max(math.ceil(n_total_required), 2 * len(proportions))
    while True:
        arms = _old_apportion(n_total, proportions)
        if all(n >= max(2.0, n_total_required * p) for n, p in zip(arms, proportions, strict=True)):
            return arms
        n_total += 1


def _proportions(weights: list[float]) -> list[float]:
    total = sum(weights)
    return [w / total for w in weights]


ORDINARY_SPLITS = [[0.9, 0.1], [0.7, 0.3], [0.6, 0.3, 0.1], [1, 1], [1, 1, 1], [2, 1, 1]]


@pytest.mark.parametrize("weights", ORDINARY_SPLITS)
def test_apportion_is_unchanged_for_ordinary_totals(weights):
    proportions = _proportions(weights)
    for n_total in range(4, 3000):
        assert apportion_n(n_total, proportions) == _old_apportion(n_total, proportions)


def test_apportion_ties_still_go_to_the_lower_index():
    # 5 * 0.9 = 4.5 and 5 * 0.1 = 0.5 tie on remainder.
    assert apportion_n(5, [0.9, 0.1]) == [5, 0]


@pytest.mark.parametrize(
    ("n_total", "weights"),
    [
        (10**18 + 100, [0.7, 0.3]),
        (2**60 + 7, [2, 3, 5]),
        (10**20 + 3, [1, 1, 1]),
        (10**400 + 3, [1, 1, 1]),
    ],
)
def test_apportion_keeps_every_visitor_above_2_pow_53(n_total, weights):
    proportions = _proportions(weights)
    arms = apportion_n(n_total, proportions)
    assert sum(arms) == n_total
    exact = [Fraction(p) for p in proportions]
    for arm, share in zip(arms, exact, strict=True):
        assert abs(arm - n_total * share / sum(exact)) < 1


@pytest.mark.parametrize("weights", ORDINARY_SPLITS)
def test_allocate_split_is_unchanged_for_ordinary_splits(weights):
    proportions = _proportions(weights)
    required = 1.0
    while required < 3000:
        assert allocate_split(required, proportions) == _old_allocate(required, proportions)
        required += 0.7


def test_allocate_split_matches_the_old_search_on_random_splits():
    rng = random.Random(404)
    for _ in range(300):
        k = rng.randint(2, 4)
        weights = [rng.choice([1, rng.random(), 1e-2, 1e-3]) * rng.uniform(1, 2) for _ in range(k)]
        proportions = _proportions(weights)
        required = rng.choice([1.0, rng.random() * 100, rng.random() * 1e4])
        assert allocate_split(required, proportions) == _old_allocate(required, proportions)


def test_allocate_split_matches_the_old_search_on_small_shares_and_large_totals():
    # Small shares and totals up to 2**32, where float quotas are least precise. The old
    # search starts near its answer (required * smallest share is above 2), so it is quick.
    rng = random.Random(4040)
    for _ in range(200):
        k = rng.randint(2, 4)
        small = 10 ** rng.uniform(-4, -2)
        proportions = _proportions([small] + [rng.uniform(0.5, 2.0) for _ in range(k - 1)])
        required = rng.uniform(1e6, 4.2e9)
        expected = _old_allocate(required, proportions)
        assert sum(expected) < 2**32
        assert allocate_split(required, proportions) == expected


@pytest.mark.parametrize("weights", [[9, 1], [1, 1], [0.6, 0.3, 0.1], [1e4, 1]])
def test_allocate_split_is_valid_across_the_exact_quota_boundary(weights):
    proportions = _proportions(weights)
    for required in (2**32 - 3.5, 2**32 - 0.25, 2**32 + 0.5, 2**32 + 47.3):
        arms = allocate_split(required, proportions)
        assert all(n >= max(2.0, required * p) for n, p in zip(arms, proportions, strict=True))
        assert apportion_n(sum(arms), proportions) == arms
        # Within one visitor per arm of the smallest total the shares allow.
        assert sum(arms) <= max(math.ceil(required * p) for p in proportions) / min(
            proportions
        ) + len(proportions)


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([1e9, 1], [1_500_000_000, 2]),
        ([1e12, 1], [1_500_000_000_000, 2]),
        ([1e15, 1], [1_500_000_000_000_000, 2]),
        ([1, 1e12], [2, 1_500_000_000_000]),
    ],
)
def test_allocate_split_is_immediate_on_skewed_two_arm_splits(weights, expected):
    start = time.perf_counter()
    assert allocate_split(50.0, _proportions(weights)) == expected
    assert time.perf_counter() - start < 2.0


@pytest.mark.parametrize("weights", [[1e9, 1, 1], [5, 3, 1e-7, 2], [1e6, 1, 1]])
def test_allocate_split_stays_fast_and_valid_on_skewed_multi_arm_splits(weights):
    proportions = _proportions(weights)
    start = time.perf_counter()
    arms = allocate_split(50.0, proportions)
    assert time.perf_counter() - start < 10.0
    assert all(n >= max(2.0, 50.0 * p) for n, p in zip(arms, proportions, strict=True))
    # Splitting the planned total again, as `ablift power` does, gives the same arms.
    assert apportion_n(sum(arms), proportions) == arms


def test_fixed_duration_on_a_billion_to_one_split_returns():
    plan = fixed_horizon_duration_conversion(
        0.1, 0.2, 10_000, n_variants=2, expected_split=[1_000_000_000, 1]
    )
    assert plan.n_by_variant is not None and plan.n_total is not None
    assert plan.n_by_variant[1] >= 2
    assert plan.n_total == sum(plan.n_by_variant)

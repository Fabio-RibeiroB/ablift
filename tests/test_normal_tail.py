"""Two-sided normal p-values keep their precision far into the tail (#234).

``2 * (1 - cdf(|z|))`` cancels to 0.0 once ``cdf`` rounds to 1 (|z| above about 8.3), so a
p-value of 1e-19 at z = 9 was reported as exactly 0.0.
"""

from __future__ import annotations

import pytest
from scipy.stats import norm

from ablift.engine import two_proportion_test
from ablift.stats import delta_ratio_z_test


@pytest.mark.parametrize("x2", [506_364, 524_749])  # z close to 9 and to 35
def test_two_proportion_p_value_matches_scipy_far_tail(x2: int) -> None:
    p_value, z, _ = two_proportion_test(500_000, 1_000_000, x2, 1_000_000)
    expected = 2.0 * norm.sf(abs(z))
    assert expected > 0.0
    assert p_value == pytest.approx(expected, rel=1e-12, abs=0.0)


@pytest.mark.parametrize("target_z", [9.0, 35.0])
def test_delta_ratio_p_value_matches_scipy_far_tail(target_z: float) -> None:
    raw_p, z, _ = delta_ratio_z_test(0.0, 0.5, target_z, 0.5)
    assert z == pytest.approx(target_z)
    assert raw_p == pytest.approx(2.0 * norm.sf(target_z), rel=1e-12, abs=0.0)

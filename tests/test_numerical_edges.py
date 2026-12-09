"""Numerical edge cases that returned a wrong conclusion or hung (#407).

Every expected value comes from scipy, mpmath, or an exact closed form computed here, never
from an ablift helper.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import mpmath
import pytest
from scipy import stats

from ablift.frequentist import (
    _is_sparse_table,
    evaluate_srm,
    msprt_statistic,
    student_t_ppf,
    student_t_two_sided_p,
    two_proportion_test,
)
from ablift.models import VariantInput
from ablift.state import _is_sparse
from ablift.stats import chi2_survival, f_survival


@pytest.mark.parametrize("df", [1, 2, 3, 10])
def test_chi2_survival_at_infinity_is_zero(df: int) -> None:
    assert chi2_survival(math.inf, df) == stats.chi2.sf(math.inf, df) == 0.0


def test_chi2_survival_propagates_nan() -> None:
    assert math.isnan(chi2_survival(math.nan, 3))


def test_srm_with_an_overflowing_chi_square_is_detected() -> None:
    variants = [
        VariantInput(name=n, visitors=v, conversions=0)
        for n, v in zip("abc", [10**100, 10**100, 1], strict=True)
    ]
    result = evaluate_srm(variants, [1e-300, 1.0, 1e-300])
    assert not result.passed
    assert result.p_value == 0.0


def _msprt_log_closed_form(delta_hat: float, se: float, tau: float) -> float:
    """log of sqrt(v / (v + t2)) * exp(d^2 t2 / (2 v (v + t2))), to 60 digits."""
    with localcontext() as ctx:
        ctx.prec = 60
        d, v, t2 = Decimal(delta_hat), Decimal(se) ** 2, Decimal(tau) ** 2
        return float((v / (v + t2)).ln() / 2 + d * d * t2 / (2 * v * (v + t2)))


@pytest.mark.parametrize(
    ("delta_hat", "se", "tau"),
    [
        (1.0, 1e-150, 1e155),
        (1e-300, 1e-300, 1e10),
        (40.0 * 1e-200, 1e-200, 1e100),
        # The exponent a^2 / 2 just below and just above the cap of 700, with shrink 1 / sqrt(2).
        (37.41 * math.sqrt(2.0), 1.0, 1.0),
        (37.43 * math.sqrt(2.0), 1.0, 1.0),
        # shrink = se / tau just above and just below the smallest normal double.
        (30.0 * 1e-300, 1e-300, 4e7),
        (30.0 * 1e-300, 1e-300, 5e7),
    ],
)
def test_msprt_statistic_matches_closed_form_where_shrink_and_effect_are_extreme(
    delta_hat: float, se: float, tau: float
) -> None:
    log_e = _msprt_log_closed_form(delta_hat, se, tau)
    expected = math.exp(min(log_e, 700.0))
    assert msprt_statistic(delta_hat, se, tau) == pytest.approx(expected, rel=1e-9)


def test_msprt_statistic_of_a_huge_effect_rejects() -> None:
    assert msprt_statistic(1.0, 1e-150, 1e155) > 1.0 / 0.05


def test_msprt_statistic_propagates_nan() -> None:
    assert math.isnan(msprt_statistic(math.nan, 1.0, 1.0))


def _two_proportion_exact(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float]:
    """Pooled z and unpooled SE from exact rational arithmetic."""
    p1, p2 = Fraction(x1, n1), Fraction(x2, n2)
    pooled = Fraction(x1 + x2, n1 + n2)
    var = pooled * (1 - pooled) * (Fraction(1, n1) + Fraction(1, n2))
    z = float(p2 - p1) / math.sqrt(var)
    unpooled_var = p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2
    return z, math.sqrt(unpooled_var)


@pytest.mark.parametrize(
    ("x1", "n1", "x2", "n2"),
    [
        (10**17 - 5, 10**17, 10**17 - 11, 10**17),
        (5, 10**17, 11, 10**17),
        (10**15 - 3, 10**15, 10**15 - 9, 2 * 10**15),
        (480, 1000, 530, 1000),
    ],
)
def test_two_proportion_test_matches_exact_arithmetic(x1: int, n1: int, x2: int, n2: int) -> None:
    exact_z, exact_unpooled_se = _two_proportion_exact(x1, n1, x2, n2)
    p_value, z, unpooled_se = two_proportion_test(x1, n1, x2, n2)
    assert z == pytest.approx(exact_z, rel=1e-12)
    assert p_value == pytest.approx(2.0 * stats.norm.sf(abs(exact_z)), rel=1e-12)
    assert unpooled_se == pytest.approx(exact_unpooled_se, rel=1e-12)


def test_two_proportion_test_near_full_conversion_is_not_significant() -> None:
    p_value, _, _ = two_proportion_test(10**17 - 5, 10**17, 10**17 - 11, 10**17)
    assert p_value == pytest.approx(0.1336, abs=1e-4)


def test_sparse_table_counts_rare_failures_exactly() -> None:
    # 10 failures out of 2e17: 5 expected failures per arm, so not sparse. In floats,
    # 1 - pooled = 5e-17 rounds to 0.
    control = VariantInput(name="control", visitors=10**17, conversions=10**17 - 5)
    treatment = VariantInput(name="treatment", visitors=10**17, conversions=10**17 - 5)
    assert not _is_sparse_table(control, treatment)
    sparse = VariantInput(name="treatment", visitors=10**17, conversions=10**17)
    assert _is_sparse_table(control, sparse)


@pytest.mark.parametrize("treatment_failures", [5, 0])
def test_state_sparse_check_matches_the_engine(treatment_failures: int) -> None:
    n = 10**17
    control = VariantInput(name="control", visitors=n, conversions=n - 5)
    treatment = VariantInput(name="t", visitors=n, conversions=n - treatment_failures)
    look = {
        "arms": {
            "control": {"visitors": n, "conversions": n - 5},
            "t": {"visitors": n, "conversions": n - treatment_failures},
        },
        "comparisons": {"t": {}},
    }
    assert _is_sparse(look, "t") == _is_sparse_table(control, treatment)


def _f_survival_exact(f: float, df1: int, df2: float) -> float:
    """``P(F >= f)`` as the 60-digit regularized lower incomplete beta ``I_x(df2/2, df1/2)``.

    ``x = df2 / (df2 + df1 f)``. Integrating up to ``x`` avoids the cancellation in
    ``1 - I_{1-x}(df1/2, df2/2)``; on this grid it agrees with 150 digits to 1e-43.
    """
    with mpmath.workdps(60):
        a, b, z = mpmath.mpf(df2) / 2, mpmath.mpf(df1) / 2, df1 * mpmath.mpf(f)
        x = mpmath.mpf(df2) / (mpmath.mpf(df2) + z)
        return float(mpmath.betainc(a, b, 0, x, regularized=True))


# The reference is mpmath, not scipy: scipy 1.16, the lowest version the test group allows,
# is wrong by up to 8e-7 at df2 = 1e10 and 5% at 1e15, and returns 1.0 or a value off by
# orders of magnitude at 1e18 (fixed in scipy 1.17). abs=0 keeps the tiny upper tails
# (down to 1e-114) under the relative check. 3.9e6 and 4e6 straddle the switch from the
# incomplete beta to the shifted chi-square limit.
@pytest.mark.parametrize("df1", [1, 2, 5, 20])
@pytest.mark.parametrize("df2", [1e6, 3.9e6, 4e6, 1e8, 1e10, 1e12, 1e15, 1e18])
@pytest.mark.parametrize("f", [0.5, 2.0, 5.0, 30.0])
def test_f_survival_matches_mpmath_at_huge_denominator_df(df1: int, df2: float, f: float) -> None:
    assert f_survival(f, df1, df2) == pytest.approx(_f_survival_exact(f, df1, df2), rel=2e-8, abs=0)


def test_f_survival_tends_to_the_chi_square_limit() -> None:
    assert f_survival(5.0, 5, 1e18) == pytest.approx(stats.chi2.sf(25.0, 5), rel=1e-10)


@pytest.mark.parametrize("df", [0.0, -1.0, math.nan])
def test_student_t_ppf_rejects_non_positive_df(df: float) -> None:
    with pytest.raises(ValueError, match="df"):
        student_t_ppf(0.975, df)


@pytest.mark.parametrize(("t", "df"), [(math.nan, 10.0), (1.0, math.nan)])
def test_student_t_two_sided_p_propagates_nan(t: float, df: float) -> None:
    assert math.isnan(student_t_two_sided_p(t, df))

"""Relative-lift intervals for ``fixed`` and ``sequential`` (issue #177).

Both methods report a Fieller (1954) interval for ``absolute_lift / |unadjusted control mean|``:
the ratios ``r`` whose test of ``E[D - r C] = 0`` does not reject, with ``z``, or Welch ``t`` at
the smallest degrees of freedom ``D - r C`` takes over ``r``, for ``fixed`` and the
confidence-sequence radius in standard errors for ``sequential``. The references are the defining inequality, solved
independently with ``scipy.optimize.brentq`` and ``scipy.stats.t``, variances computed from the
rows with numpy, a hand-worked closed form, and coverage simulations.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from decimal import Decimal, getcontext
from typing import Any

import numpy as np
import pytest
from scipy import optimize
from scipy import stats as sps
from statsmodels.stats import proportion as sm_proportion

from ablift.engine import analyze, parse_payload
from ablift.frequentist import _frequentist_comparisons, student_t_ppf
from ablift.reporting import build_markdown_report
from ablift.stats import CupedArm, fieller_interval, welch_fieller_df


def _fieller_by_root_finding(
    a: float, b: float, v11: float, v12: float, v22: float, q: float | Callable[[float], float]
) -> tuple[float, float]:
    """Invert the test ``(a - r b)^2 = q^2 Var(a - r b)`` numerically around ``a / b``.

    ``q`` is a critical value, or a function of ``r`` giving one.
    """

    def excess(r: float) -> float:
        crit = q if isinstance(q, (int, float)) else q(r)
        return (a - r * b) ** 2 - crit * crit * (v11 - 2.0 * r * v12 + r * r * v22)

    r0 = a / b
    step = 1.0 + abs(r0)
    lo = r0 - step
    while excess(lo) <= 0.0:
        lo -= step
        step *= 2.0
    step = 1.0 + abs(r0)
    hi = r0 + step
    while excess(hi) <= 0.0:
        hi += step
        step *= 2.0
    return (
        optimize.brentq(excess, lo, r0, xtol=1e-14, rtol=1e-14),
        optimize.brentq(excess, r0, hi, xtol=1e-14, rtol=1e-14),
    )


def _score_ratio_interval_by_root_finding(
    x_c: int, n_c: int, x_t: int, n_t: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Ratios ``p_t / p_c`` that statsmodels' uncorrected score test does not reject."""

    def excess(log_k: float) -> float:
        with np.errstate(divide="ignore"):
            test = sm_proportion.test_proportions_2indep(
                x_t,
                n_t,
                x_c,
                n_c,
                value=math.exp(log_k),
                method="score",
                compare="ratio",
                correction=False,
            )
        return float(test.pvalue) - alpha

    centre = math.log(max(x_t / n_t, 1e-12) / (x_c / n_c))
    low = 0.0
    if x_t > 0:
        low = math.exp(optimize.brentq(excess, centre - 40.0, centre, xtol=1e-13))
    high = math.exp(optimize.brentq(excess, centre, centre + 40.0, xtol=1e-13))
    return low, high


def _welch_df(
    t_var: float, t_df: float, c_var: float, c_df: float, cov: float, den_var: float, r: float
) -> float:
    """Welch-Satterthwaite df of ``D - r C``, whose control part has variance
    ``c_var - 2 r cov + r^2 den_var``."""
    v_c = c_var - 2.0 * r * cov + r * r * den_var
    return (t_var + v_c) ** 2 / (t_var**2 / t_df + v_c**2 / c_df)


def _min_welch_df_by_grid(
    t_var: float, t_df: float, c_var: float, c_df: float, cov: float, den_var: float
) -> float:
    """Smallest Welch df over a dense grid of ratios and the ``r -> inf`` limit ``c_df``."""
    grid = np.concatenate([-np.logspace(-6, 8, 20_001), [0.0], np.logspace(-6, 8, 20_001)])
    centre = cov / den_var  # where the control part's variance is smallest
    grid = np.concatenate([grid, centre + np.linspace(-1.0, 1.0, 20_001) * (1.0 + abs(centre))])
    v_c = c_var - 2.0 * grid * cov + grid * grid * den_var
    with np.errstate(divide="ignore", invalid="ignore"):
        dfs = (t_var + v_c) ** 2 / (t_var**2 / t_df + v_c**2 / c_df)
    return float(min(np.nanmin(dfs), c_df))


def _welch_fieller_by_root_finding(
    num: float,
    den: float,
    t_var: float,
    t_df: float,
    c_var: float,
    c_df: float,
    den_var: float,
    cov: float,
) -> tuple[float, float]:
    """Fieller at scipy's ``t`` for the grid-minimum Welch df of ``D - r C``."""
    df = _min_welch_df_by_grid(t_var, t_df, c_var, c_df, cov, den_var)
    q = float(sps.t.ppf(0.975, df))
    return _fieller_by_root_finding(num, den, t_var + c_var, cov, den_var, q)


def _lin_cuped_reference(
    rows: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float, float, float, float]:
    """Per-arm slopes centred on the pooled covariate mean (Lin 2013), straight from the rows.

    ``rows`` is ``[(y_control, x_control), (y_treatment, x_treatment)]``. Returns the adjusted
    difference ``D``, the variances of its treatment-row and control-row parts, ``Var(Y_bar_c)``
    and ``Cov(D, Y_bar_c)``. Each arm's residuals are about its own slope, at ``n - 1 - p`` df.
    ``D`` holds ``d' X_bar_pool`` with ``d = theta_t - theta_c``, whose variance
    ``d' S_x d / N`` (pooled within-arm ``S_x``) the absolute interval carries; of it, the
    control's rows give ``d' (n_c / N) X_bar_c``, with the control's own covariate covariance.
    """
    arms = [(y, x.reshape(len(y), -1)) for y, x in rows]
    n_total = sum(len(y) for y, _ in arms)
    x_pool = np.vstack([x for _, x in arms]).mean(axis=0)
    p = arms[0][1].shape[1]
    s_x = sum((x - x.mean(axis=0)).T @ (x - x.mean(axis=0)) for _, x in arms) / (n_total - 2)
    fits = []
    for y, x in arms:
        xc = x - x.mean(axis=0)
        theta = np.linalg.lstsq(xc, y - y.mean(), rcond=None)[0]
        resid = y - x @ theta
        adj = float(y.mean() - theta @ (x.mean(axis=0) - x_pool))
        fits.append((theta, resid, adj, len(y)))
    (th_c, r_c, adj_c, n_c), (th_t, r_t, adj_t, n_t) = fits
    d = th_t - th_c
    y_c, x_c = arms[0]
    # The control's rows in d' X_bar_pool: d' (n_c / N) X_bar_c.
    c_share = float(np.var(x_c @ d, ddof=1)) * n_c / n_total**2
    c_var = float(r_c @ (r_c - r_c.mean())) / (n_c - 1 - p) / n_c + c_share
    t_var = float(r_t @ (r_t - r_t.mean())) / (n_t - 1 - p) / n_t + float(d @ s_x @ d) / n_total
    den_var = float(np.var(y_c, ddof=1)) / n_c
    # Y_bar_c is the control's residual part plus theta_c' X_bar_c.
    cov = (
        -float(np.cov(r_c, y_c)[0, 1]) / n_c
        + float(np.cov(x_c @ d, y_c)[0, 1]) * n_c / n_total / n_c
    )
    return adj_t - adj_c, t_var - c_share, c_var, den_var, cov


class TestFiellerInterval:
    def test_hand_worked_example(self) -> None:
        # a = 2, b = 4, Var(a) = Var(b) = 0.25, independent, q = 1.96. The Fieller set
        # (2 - 4r)^2 <= 1.96^2 * 0.25 * (1 + r^2) is 15.0396 r^2 - 16 r + 3.0396 <= 0.
        disc = 16.0**2 - 4.0 * 15.0396 * 3.0396
        expected = ((16.0 - math.sqrt(disc)) / 30.0792, (16.0 + math.sqrt(disc)) / 30.0792)
        bounds = fieller_interval(2.0, 4.0, 0.5, 0.5, 0.0, 1.96)
        assert bounds == pytest.approx(expected, rel=1e-13)
        assert bounds == pytest.approx((0.247602, 0.816256), abs=1e-6)

    @pytest.mark.parametrize(
        ("a", "b", "v11", "v12", "v22", "q"),
        [
            (0.3, 2.0, 0.04, -0.01, 0.01, 1.96),
            (-0.3, 2.0, 0.04, -0.01, 0.01, 1.96),
            (0.3, -2.0, 0.04, 0.01, 0.01, 2.5),
            (5.0, 1.0, 1.0, 0.2, 0.2, 1.645),  # g = 0.54, a wide but bounded interval
            (1e-6, 3e-5, 1e-14, -2e-16, 9e-14, 2.2),
            (4e8, 1.1e9, 1e14, -3e13, 3e14, 3.1),
        ],
    )
    def test_matches_root_finding_on_the_defining_inequality(
        self, a: float, b: float, v11: float, v12: float, v22: float, q: float
    ) -> None:
        bounds = fieller_interval(a, b, math.sqrt(v11), math.sqrt(v22), v12, q)
        assert bounds is not None
        assert bounds == pytest.approx(_fieller_by_root_finding(a, b, v11, v12, v22, q), rel=1e-9)
        assert bounds[0] <= a / b <= bounds[1]

    def test_unbounded_when_the_denominator_interval_contains_zero(self) -> None:
        # Bounded exactly when |b| / se_b > q: here |b| / se_b = 2.
        assert fieller_interval(1.0, 2.0, 0.1, 1.0, 0.0, 1.96) is not None
        assert fieller_interval(1.0, 2.0, 0.1, 1.0, 0.0, 2.0) is None
        assert fieller_interval(1.0, 2.0, 0.1, 1.03, 0.0, 1.96) is None  # 2 / 1.03 < 1.96

    def test_near_g_one_keeps_the_bounded_endpoint_accurate(self) -> None:
        # g = q^2 se_b^2 / b^2 is one ulp below 1: the far root is huge, and the near one must
        # not be lost to cancellation. Reference: the quadratic solved to 60 digits.
        q = math.nextafter(2.0, 0.0)
        bounds = fieller_interval(1.0, 1.0, 1.0, 0.5, -0.25, q)
        assert bounds is not None
        getcontext().prec = 60
        q2 = Decimal(q) ** 2
        a2 = 1 - q2 * Decimal("0.25")
        m = 1 + q2 * Decimal("0.25")
        c = 1 - q2
        near = c / (m + (m * m - a2 * c).sqrt())
        assert bounds[0] == pytest.approx(float(near), rel=1e-12)
        assert bounds[1] > 1e15

    def test_extreme_ratio_does_not_overflow(self) -> None:
        base = fieller_interval(1.0, 1.0, 0.01, 0.01, 0.0, 1.96)
        assert base is not None
        bounds = fieller_interval(1e70, 1e-100, 1e68, 1e-102, 0.0, 1.96)
        assert bounds == pytest.approx((base[0] * 1e170, base[1] * 1e170), rel=1e-12)
        assert fieller_interval(1e300, 1e-300, 1e298, 1e-302, 0.0, 1.96) is None  # bounds overflow

    @pytest.mark.parametrize(
        ("t_var", "t_df", "c_var", "c_df", "den_var", "cov"),
        [
            (0.04, 699.0, 0.03, 799.0, 0.03, -0.03),  # no CUPED: c_var = den_var
            (0.04, 9.0, 0.5, 4.0, 0.5, -0.5),  # few degrees of freedom
            (1.0, 9999.0, 0.005, 1.0, 0.005, -0.005),  # tiny control (#177 review)
            (1.0, 1.0, 1.0, 99.0, 1.0, -1.0),  # tiny treatment (#177 review)
            (0.0, 999.0, 0.0, 999.0, 0.025, 0.0),  # D known exactly, C is not
            (0.01, 99.0, 0.01, 99.0, 0.1, -0.02),  # CUPED: Var(C) > Var(C in D)
        ],
    )
    def test_welch_df_is_the_smallest_over_all_ratios(
        self, t_var: float, t_df: float, c_var: float, c_df: float, den_var: float, cov: float
    ) -> None:
        expected = _min_welch_df_by_grid(t_var, t_df, c_var, c_df, cov, den_var)
        df = welch_fieller_df(t_var, t_df, c_var, c_df, den_var, cov)
        assert df == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize("den", [3.0, 30.0])
    def test_welch_interval_holds_every_ratio_a_welch_test_accepts(self, den: float) -> None:
        # Control [2] x 99 + [102], treatment [8, 10] (den = 3): the ratios a Welch test at each
        # ratio's own df accepts are two intervals, about [-1.265, -0.614] and [0.621, 7.967]
        # (#177 review). The interval must hold every one, or be null (unbounded).
        num, t_var, t_df, c_var, c_df, den_var, cov = 6.0, 1.0, 1.0, 1.0, 99.0, 1.0, -1.0
        df = welch_fieller_df(t_var, t_df, c_var, c_df, den_var, cov)
        q = student_t_ppf(0.975, df)
        bounds = fieller_interval(num, den, math.sqrt(t_var + c_var), math.sqrt(den_var), cov, q)
        grid = np.linspace(-50.0, 50.0, 200_001)
        v = t_var + c_var - 2.0 * grid * cov + grid * grid * den_var
        dfs = [_welch_df(t_var, t_df, c_var, c_df, cov, den_var, r) for r in grid]
        accepted = grid[(num - grid * den) ** 2 <= sps.t.ppf(0.975, dfs) ** 2 * v]
        if den == 3.0:
            assert accepted.min() < -1.0 and accepted.max() > 7.0
            assert bounds is None  # t(df ~ 1) = 12.7 > |den| / SE(den) = 3
        else:
            assert bounds is not None
            assert bounds[0] <= accepted.min() and accepted.max() <= bounds[1]

    @pytest.mark.parametrize("scale", [1e-100, 1e100])
    def test_welch_df_does_not_depend_on_the_unit(self, scale: float) -> None:
        args = (1.0, 1.0, 1.0, 99.0, 1.0, -1.0)
        scaled = tuple(v * scale * scale if i in (0, 2, 4, 5) else v for i, v in enumerate(args))
        assert welch_fieller_df(*scaled) == pytest.approx(welch_fieller_df(*args), rel=1e-12)

    def test_welch_unbounded_at_the_control_degrees_of_freedom(self) -> None:
        # Far from 0 the contrast is all control, so boundedness is decided by t(c_df) = 12.71.
        def welch(den_var: float) -> tuple[float, float] | None:
            df = welch_fieller_df(0.01, 1e4, den_var, 1.0, den_var, -den_var)
            q = student_t_ppf(0.975, df)
            return fieller_interval(
                1.0, 1.0, math.sqrt(0.01 + den_var), math.sqrt(den_var), -den_var, q
            )

        assert welch((1.0 / 12.8) ** 2) is not None
        assert welch((1.0 / 12.6) ** 2) is None  # though z and t(1e4) would call it bounded

    def test_known_denominator_is_the_scaled_wald_interval(self) -> None:
        assert fieller_interval(1.0, -4.0, 0.5, 0.0, 0.0, 2.0) == pytest.approx((-0.5, 0.0))

    def test_scale_invariant(self) -> None:
        base = fieller_interval(0.3, 2.0, 0.2, 0.1, -0.01, 1.96)
        assert base is not None
        for k in (1e-120, 1e-6, 1e6, 1e120):
            assert fieller_interval(0.3 * k, 2.0 * k, 0.2 * k, 0.1 * k, -0.01 * k * k, 1.96) == (
                pytest.approx(base, rel=1e-12)
            )


def _arpu_arm(name: str, y: np.ndarray, *, control: bool = False) -> dict[str, Any]:
    return {
        "name": name,
        "is_control": control,
        "visitors": int(y.size),
        "conversions": int(np.count_nonzero(y > 0)),
        "revenue_sum": float(np.sum(y)),
        "revenue_sum_squares": float(np.sum(y * y)),
    }


def _arpu_payload(method: str, y_c: np.ndarray, *treatments: np.ndarray, **extra: Any) -> dict:
    return {
        "experiment_name": "rel_ci",
        "method": method,
        "primary_metric": "arpu",
        "variants": [
            _arpu_arm("control", y_c, control=True),
            *(_arpu_arm(f"t{i}", y) for i, y in enumerate(treatments, start=1)),
        ],
        **extra,
    }


def _conversion_payload(method: str, arms: list[tuple[int, int]], **extra: Any) -> dict:
    return {
        "experiment_name": "rel_ci_cr",
        "method": method,
        "primary_metric": "conversion_rate",
        "variants": [
            {"name": "control" if i == 0 else f"t{i}", "visitors": n, "conversions": x}
            | ({"is_control": True} if i == 0 else {})
            for i, (n, x) in enumerate(arms)
        ],
        **extra,
    }


def _cuped_payload(y_c: np.ndarray, x_c: np.ndarray, y_t: np.ndarray, x_t: np.ndarray) -> dict:
    arms = []
    for name, y, x in (("control", y_c, x_c), ("t1", y_t, x_t)):
        arm = _arpu_arm(name, y, control=name == "control")
        arm |= {
            "covariate_sum": float(np.sum(x)),
            "covariate_sum_squares": float(np.sum(x * x)),
            "outcome_covariate_sum": float(np.sum(x * y)),
        }
        arms.append(arm)
    return {
        "experiment_name": "cuped",
        "method": "fixed",
        "primary_metric": "arpu",
        "variants": arms,
    }


def _rel_ci(payload: dict) -> list[tuple[float | None, float | None]]:
    result = analyze(parse_payload(payload))
    return [(c.relative_ci_low, c.relative_ci_high) for c in result.comparisons]


class TestFixed:
    def test_arpu_matches_fieller_with_scipy_welch_t(self) -> None:
        rng = np.random.default_rng(177)
        y_c = rng.gamma(2.0, 5.0, size=800)
        y_t = rng.gamma(2.0, 5.5, size=700)
        comp = analyze(parse_payload(_arpu_payload("fixed", y_c, y_t))).comparisons[0]

        welch = sps.ttest_ind(y_t, y_c, equal_var=False)
        assert comp.ci_low == pytest.approx(welch.confidence_interval().low, rel=1e-9)
        v_c = float(np.var(y_c, ddof=1)) / y_c.size
        v_t = float(np.var(y_t, ddof=1)) / y_t.size
        df0 = _welch_df(v_t, y_t.size - 1, v_c, y_c.size - 1, -v_c, v_c, 0.0)
        assert df0 == pytest.approx(welch.df, rel=1e-12)
        expected = _welch_fieller_by_root_finding(
            float(y_t.mean() - y_c.mean()),
            float(y_c.mean()),
            v_t,
            y_t.size - 1,
            v_c,
            y_c.size - 1,
            v_c,
            -v_c,
        )
        assert (comp.relative_ci_low, comp.relative_ci_high) == pytest.approx(expected, rel=1e-8)
        # Fieller at r = 0 is the Welch test, so the interval excludes 0 exactly when the
        # absolute interval does.
        assert comp.relative_ci_low is not None and comp.ci_low is not None
        assert (comp.relative_ci_low > 0) == (comp.ci_low > 0)

    def test_negative_control_mean_divides_by_its_magnitude(self) -> None:
        rng = np.random.default_rng(5)
        y_c = rng.normal(-10.0, 4.0, size=500)
        y_t = rng.normal(-9.0, 4.0, size=500)
        comp = analyze(parse_payload(_arpu_payload("fixed", y_c, y_t))).comparisons[0]
        assert comp.relative_lift is not None and comp.relative_lift > 0
        assert comp.relative_ci_low is not None and comp.relative_ci_high is not None
        assert comp.relative_ci_low < comp.relative_lift < comp.relative_ci_high
        assert comp.ci_low is not None and comp.ci_high is not None
        assert (comp.relative_ci_low > 0) == (comp.ci_low > 0)

    def test_conversion_is_the_koopman_score_interval_for_the_ratio(self) -> None:
        comp = analyze(
            parse_payload(_conversion_payload("fixed", [(10_000, 500), (10_000, 560)]))
        ).comparisons[0]
        low, high = sm_proportion.confint_proportions_2indep(
            560, 10_000, 500, 10_000, method="score", compare="ratio", correction=False
        )
        assert comp.relative_ci_low == pytest.approx(float(low) - 1.0, abs=1e-9)
        assert comp.relative_ci_high == pytest.approx(float(high) - 1.0, abs=1e-9)

    @pytest.mark.parametrize(
        ("control", "treatment"),
        [((1, 1), (1, 0)), ((300, 5), (300, 0)), ((300, 15), (300, 0)), ((40, 3), (40, 9))],
    )
    def test_conversion_matches_the_inverted_score_test_on_small_tables(
        self, control: tuple[int, int], treatment: tuple[int, int]
    ) -> None:
        # statsmodels' closed-form confint misbehaves at 0% and 100%, so the reference
        # inverts its score test of the ratio directly.
        comp = analyze(
            parse_payload(_conversion_payload("fixed", [control, treatment]))
        ).comparisons[0]
        (n_c, x_c), (n_t, x_t) = control, treatment
        expected = _score_ratio_interval_by_root_finding(x_c, n_c, x_t, n_t)
        assert comp.relative_ci_low == pytest.approx(expected[0] - 1.0, abs=1e-7)
        assert comp.relative_ci_high == pytest.approx(expected[1] - 1.0, abs=1e-7)

    @pytest.mark.parametrize("method", ["fixed", "sequential"])
    def test_conversion_relative_interval_never_falls_below_minus_one(self, method: str) -> None:
        for control, treatment in [
            ((1, 1), (1, 0)),
            ((300, 15), (300, 0)),
            ((3000, 300), (3000, 0)),
        ]:
            comp = analyze(
                parse_payload(_conversion_payload(method, [control, treatment]))
            ).comparisons[0]
            assert comp.relative_ci_low is None or comp.relative_ci_low >= -1.0, (
                control,
                treatment,
            )

    def test_conversion_relative_interval_agrees_with_the_z_test(self) -> None:
        # At a ratio of 1 the score test is the pooled two-proportion z-test the fixed method
        # reports, so the relative interval excludes 0 exactly when that test rejects.
        for x_t in range(20, 80):
            comp = analyze(
                parse_payload(_conversion_payload("fixed", [(1000, 50), (1000, x_t)]))
            ).comparisons[0]
            assert comp.relative_ci_low is not None and comp.relative_ci_high is not None
            excludes = comp.relative_ci_low > 0 or comp.relative_ci_high < 0
            assert excludes == comp.significant, x_t

    def test_cuped_matches_a_reference_from_the_rows(self) -> None:
        # Different slopes per arm, so the pooled covariate mean's chance shift moves D, and
        # Cov(D, Y_bar_c) gains (theta_t - theta_c)' S_x theta_c / N.
        rng = np.random.default_rng(42)
        x_c, x_t = rng.normal(0.0, 1.0, size=600), rng.normal(0.0, 1.0, size=500)
        y_c = 10.0 + 10.0 * x_c + rng.normal(0.0, 1.0, size=600)
        y_t = 15.0 + rng.normal(0.0, 1.0, size=500)
        comp = analyze(parse_payload(_cuped_payload(y_c, x_c, y_t, x_t))).comparisons[0]

        diff, t_var, c_var, den_var, cov = _lin_cuped_reference([(y_c, x_c), (y_t, x_t)])
        expected = _welch_fieller_by_root_finding(
            diff, float(y_c.mean()), t_var, y_t.size - 1, c_var, y_c.size - 1, den_var, cov
        )
        assert comp.absolute_lift == pytest.approx(diff, rel=1e-9)
        assert (comp.relative_ci_low, comp.relative_ci_high) == pytest.approx(expected, rel=1e-7)

    def test_cuped_covariance_uses_the_controls_own_covariate_moments(self) -> None:
        # The treatment's covariate is 4x as spread as the control's, so the pooled S_x is far
        # from the control's own. Cov(D, Y_bar_c) must come from the control's rows: the pooled
        # one implied a correlation beyond -1 and excluded the truth (#208 review).
        rng = np.random.default_rng(3)
        x_c, x_t = rng.normal(0.0, 0.5, size=20), rng.normal(0.0, 2.0, size=20)
        y_c = 10.0 + 5.0 * x_c + rng.normal(0.0, 0.1, size=20)
        y_t = 5.0 + rng.normal(0.0, 0.1, size=20)
        comp = analyze(parse_payload(_cuped_payload(y_c, x_c, y_t, x_t))).comparisons[0]
        diff, t_var, c_var, den_var, cov = _lin_cuped_reference([(y_c, x_c), (y_t, x_t)])
        assert abs(cov) < math.sqrt((t_var + c_var) * den_var)
        expected = _welch_fieller_by_root_finding(
            diff, float(y_c.mean()), t_var, 19, c_var, 19, den_var, cov
        )
        assert (comp.relative_ci_low, comp.relative_ci_high) == pytest.approx(expected, rel=1e-7)

    def test_cuped_exact_difference_keeps_the_control_uncertainty(self) -> None:
        # Y = mean + 5 X exactly, so the adjusted difference is exactly 5, but the unadjusted
        # control mean 10 is still noisy: the relative interval is not the point 0.5.
        x = np.tile([-1.0, 1.0], 500)
        comp = analyze(
            parse_payload(_cuped_payload(10.0 + 5.0 * x, x, 15.0 + 5.0 * x, x))
        ).comparisons[0]
        assert (comp.ci_low, comp.ci_high) == pytest.approx((5.0, 5.0))
        den_var = float(np.var(10.0 + 5.0 * x, ddof=1)) / x.size
        expected = _fieller_by_root_finding(5.0, 10.0, 0.0, 0.0, den_var, sps.t.ppf(0.975, 999))
        assert (comp.relative_ci_low, comp.relative_ci_high) == pytest.approx(expected, rel=1e-9)
        assert expected == pytest.approx((0.484946, 0.516019), abs=1e-6)

    def test_extreme_ratio_does_not_fail_the_analysis(self) -> None:
        y_c = np.tile([0.9e-100, 1.1e-100], 500)
        y_t = np.tile([0.9e70, 1.1e70], 500)
        for method in ("fixed", "sequential"):
            comp = analyze(parse_payload(_arpu_payload(method, y_c, y_t))).comparisons[0]
            assert comp.relative_ci_low is not None and comp.relative_ci_high is not None
            assert comp.relative_ci_low < 1e170 < comp.relative_ci_high

    @pytest.mark.parametrize("control_slope", [1.0, 0.1])
    def test_multivariate_cuped_covariance_ignores_the_df_correction(
        self, control_slope: float
    ) -> None:
        # Two covariates, four users per arm: each arm's own slope leaves 4 - 1 - 2 = 1 df, so
        # the df correction is 3. It widens Var(adjusted mean) but must not enter
        # Cov(D, Y_bar_c) (#177 review). The x0 * x1 term is the residual no slope can fit.
        x = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
        y_c = 10.0 + control_slope * x[:, 0] + 0.5 * x[:, 0] * x[:, 1]
        y_t = -20.0 + 2.0 * x[:, 0] + 2.0 * x[:, 1] - 0.3 * x[:, 0] * x[:, 1]

        def arm(name: str, y: np.ndarray) -> dict[str, Any]:
            return _arpu_arm(name, y, control=name == "control") | {
                "covariate_sums": np.sum(x, axis=0).tolist(),
                "covariate_gram": (x.T @ x).tolist(),
                "outcome_covariate_sums": (x.T @ y).tolist(),
            }

        payload = {"experiment_name": "mv", "method": "fixed", "primary_metric": "arpu"}
        result = analyze(
            parse_payload(payload | {"variants": [arm("control", y_c), arm("t1", y_t)]})
        )
        comp = result.comparisons[0]

        diff, t_var, c_var, den_var, cov = _lin_cuped_reference([(y_c, x), (y_t, x)])
        assert comp.absolute_lift == pytest.approx(diff, rel=1e-9)
        expected = _welch_fieller_by_root_finding(diff, 10.0, t_var, 3, c_var, 3, den_var, cov)
        assert (comp.relative_ci_low, comp.relative_ci_high) == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize("scale", [1.0, 1e-100, 1e50])
    def test_tiny_treatment_arm_is_null_in_any_unit(self, scale: float) -> None:
        # Control [2] x 99 + [102], treatment [8, 10]: a 2-user arm sets the df to about 1, and
        # t(1) = 12.7 exceeds |C| / SE(C) = 3, so no bounded interval holds every accepted ratio.
        y_c = np.array([2.0] * 99 + [102.0]) * scale
        y_t = np.array([8.0, 10.0]) * scale
        comp = analyze(parse_payload(_arpu_payload("fixed", y_c, y_t))).comparisons[0]
        assert comp.ci_low is not None
        assert comp.relative_ci_low is None and comp.relative_ci_high is None

    @pytest.mark.parametrize("scale", [1.0, 1e-100, 1e50])
    def test_inconsistent_cuped_moments_give_null(self, scale: float) -> None:
        # theta_x_se far beyond what the raw and adjusted variances allow: |Cov| > SD * SD.
        payload = _arpu_payload(
            "fixed", np.tile([9.0, 11.0], 50) * scale, np.tile([10.0, 12.0], 50) * scale
        )
        inp = parse_payload(payload)
        control, treatment = inp.variants
        s2 = scale * scale

        def arms(theta_x_se: float) -> dict[str, CupedArm]:
            return {
                "control": CupedArm(10.0 * scale, 0.5 * s2, 49.5 * s2, 100, theta_x_se * scale),
                "t1": CupedArm(11.0 * scale, 0.5 * s2, 49.5 * s2, 100),
            }

        (comp,) = _frequentist_comparisons(inp, control, [treatment], arms(5.0))
        assert comp.ci_low is not None
        assert comp.relative_ci_low is None and comp.relative_ci_high is None
        (comp,) = _frequentist_comparisons(inp, control, [treatment], arms(0.05))
        assert comp.relative_ci_low is not None

    def test_huge_control_variance_gives_null_not_an_error(self) -> None:
        variants = [
            {"name": "control", "is_control": True, "visitors": 2, "conversions": 0,
             "revenue_sum": 1e-250, "revenue_sum_squares": 1e140},
            {"name": "t1", "visitors": 2, "conversions": 2, "revenue_sum": 2.0,
             "revenue_sum_squares": 2.0},
        ]  # fmt: skip
        for method in ("fixed", "sequential"):
            payload = {"experiment_name": "e", "method": method, "primary_metric": "arpu"}
            comp = analyze(parse_payload(payload | {"variants": variants})).comparisons[0]
            assert comp.relative_ci_low is None and comp.relative_ci_high is None

    def test_null_when_control_is_not_clearly_away_from_zero(self) -> None:
        # The control's own interval contains 0, so the Fieller set is unbounded.
        y_c = np.array([-3.0, 1.0, 4.0, -2.0, 0.5])
        y_t = np.array([2.0, 3.0, 1.0, 4.0, 2.5])
        comp = analyze(parse_payload(_arpu_payload("fixed", y_c, y_t))).comparisons[0]
        assert comp.relative_lift is not None
        assert comp.relative_ci_low is None and comp.relative_ci_high is None

    def test_conversion_with_few_control_conversions_is_still_bounded(self) -> None:
        # 2 conversions in 1,000: Fieller would be unbounded, the score interval is not.
        comp = analyze(
            parse_payload(_conversion_payload("fixed", [(1000, 2), (1000, 9)]))
        ).comparisons[0]
        low, high = _score_ratio_interval_by_root_finding(2, 1000, 9, 1000)
        assert comp.relative_ci_low == pytest.approx(low - 1.0, abs=1e-7)
        assert comp.relative_ci_high == pytest.approx(high - 1.0, abs=1e-7)

    def test_bonferroni_uses_the_per_comparison_alpha(self) -> None:
        arms = [(20_000, 1000), (20_000, 1100), (20_000, 1050), (20_000, 990)]
        (low_b, high_b), *_ = _rel_ci(_conversion_payload("fixed", arms, correction="bonferroni"))
        (low_n, high_n), *_ = _rel_ci(_conversion_payload("fixed", arms, correction="none"))
        assert low_b is not None and high_b is not None and low_n is not None and high_n is not None
        assert low_b < low_n and high_b > high_n
        low, high = sm_proportion.confint_proportions_2indep(
            1100,
            20_000,
            1000,
            20_000,
            method="score",
            compare="ratio",
            correction=False,
            alpha=0.05 / 3,
        )
        assert (low_b, high_b) == pytest.approx((float(low) - 1.0, float(high) - 1.0), abs=1e-9)

    def test_report_shows_the_relative_range(self) -> None:
        payload = _conversion_payload("fixed", [(10_000, 500), (10_000, 560)])
        report = build_markdown_report(analyze(parse_payload(payload)))
        assert "relative" in report.split("95% confidence interval:", 1)[1].split("\n", 1)[0]
        assert "  - 95% confidence interval (relative lift): [" in report

    def test_report_states_the_bonferroni_level(self) -> None:
        arms = [(20_000, 1000), (20_000, 1100), (20_000, 1050), (20_000, 990)]
        payload = _conversion_payload("fixed", arms, alpha=0.06, correction="bonferroni")
        report = build_markdown_report(analyze(parse_payload(payload)))
        # 1 - 0.06 / 3 for each of three treatments, in the summary and on every relative line.
        assert "98% confidence interval:" in report
        assert report.count("  - 98% confidence interval (relative lift): [") == 3


class TestSequential:
    def test_fieller_with_the_confidence_sequence_radius(self) -> None:
        rng = np.random.default_rng(11)
        y_c = rng.normal(20.0, 6.0, size=3000)
        y_t = rng.normal(21.0, 6.0, size=3000)
        comp = analyze(
            parse_payload(_arpu_payload("sequential", y_c, y_t, sequential_tau=1.0))
        ).comparisons[0]
        assert comp.ci_low is not None and comp.ci_high is not None
        v_c = float(np.var(y_c, ddof=1)) / y_c.size
        v_t = float(np.var(y_t, ddof=1)) / y_t.size
        se = math.sqrt(v_c + v_t)
        # Johari et al. (2017): radius = se * sqrt((se^2 + tau^2) / tau^2 * 2 log(...)).
        h2 = se * se + 1.0
        radius = se * math.sqrt(h2 * 2.0 * math.log(math.sqrt(h2) / se / 0.05))
        assert comp.ci_high - comp.ci_low == pytest.approx(2 * radius, rel=1e-9)
        expected = _fieller_by_root_finding(
            float(y_t.mean() - y_c.mean()), float(y_c.mean()), v_c + v_t, -v_c, v_c, radius / se
        )
        assert (comp.relative_ci_low, comp.relative_ci_high) == pytest.approx(expected, rel=1e-8)

    @pytest.mark.parametrize("lift", [0.0, 0.005, 0.01, 0.02])
    def test_excludes_zero_exactly_when_the_absolute_interval_does(self, lift: float) -> None:
        n = 40_000
        arms = [(n, int(n * 0.05)), (n, int(n * (0.05 + lift)))]
        comp = analyze(parse_payload(_conversion_payload("sequential", arms))).comparisons[0]
        assert comp.ci_low is not None and comp.relative_ci_low is not None
        assert comp.relative_ci_high is not None and comp.ci_high is not None
        assert (comp.relative_ci_low > 0) == (comp.ci_low > 0)
        assert (comp.relative_ci_high < 0) == (comp.ci_high < 0)
        assert comp.relative_lift is not None
        assert comp.relative_ci_low <= comp.relative_lift <= comp.relative_ci_high

    def test_wider_than_the_fixed_interval(self) -> None:
        arms = [(40_000, 2000), (40_000, 2200)]
        ((f_lo, f_hi),) = _rel_ci(_conversion_payload("fixed", arms))
        ((s_lo, s_hi),) = _rel_ci(_conversion_payload("sequential", arms))
        assert f_lo is not None and f_hi is not None and s_lo is not None and s_hi is not None
        assert s_lo < f_lo and s_hi > f_hi

    def test_report_shows_the_relative_range(self) -> None:
        payload = _conversion_payload("sequential", [(40_000, 2000), (40_000, 2200)])
        report = build_markdown_report(analyze(parse_payload(payload)))
        assert "relative" in report.split("95% always-valid interval:", 1)[1].split("\n", 1)[0]
        assert "  - 95% always-valid confidence interval (relative lift): [" in report


def _covers(low: float | None, high: float | None, truth: float) -> bool:
    return low is not None and high is not None and low <= truth <= high


@pytest.mark.slow
@pytest.mark.parametrize("metric", ["arpu", "conversion_rate"])
def test_fixed_relative_interval_coverage(metric: str) -> None:
    """95% Fieller intervals cover the true relative lift about 95% of the time."""
    rng = np.random.default_rng(2026)
    trials, n = 2000, 4000
    true_rel = 0.10
    covered = 0
    for _ in range(trials):
        if metric == "arpu":
            payload = _arpu_payload(
                "fixed", rng.gamma(0.5, 20.0, size=n), rng.gamma(0.5, 22.0, size=n)
            )
        else:
            payload = _conversion_payload(
                "fixed", [(n, int(rng.binomial(n, 0.05))), (n, int(rng.binomial(n, 0.055)))]
            )
        ((low, high),) = _rel_ci(payload)
        covered += _covers(low, high, true_rel)
    # Binomial(2000, 0.95) has sd 0.49 percentage points; allow about 3 sd either way.
    assert 0.935 <= covered / trials <= 0.965


@pytest.mark.slow
@pytest.mark.parametrize(
    ("treatment_slope", "n_c", "n_t"),
    [(5.0, 1000, 1000), (0.0, 1000, 1000), (-5.0, 1000, 1000), (0.0, 200, 1800)],
)
def test_fixed_cuped_relative_interval_coverage(treatment_slope: float, n_c: int, n_t: int) -> None:
    """Under CUPED the interval divides by the unadjusted control mean and stays nominal.

    Each arm has its own slope, so when they differ the pooled covariate mean's chance shift
    moves the difference and covaries with the control mean. Leaving that covariance out covered
    87.2% (slope 0), 89.4% (slope -5) and 92.4% (slope 0, 10/90 split).
    """
    rng = np.random.default_rng(7)
    trials, mu_c, true_rel = 1000, 10.0, 0.5
    covered = 0
    for _ in range(trials):
        x_c, x_t = rng.normal(2.0, 2.0, size=n_c), rng.normal(2.0, 2.0, size=n_t)
        # mean(Y_c) = 5 * 2 = 10 = mu_c; R^2 about 0.99 in the control.
        y_c = 5.0 * x_c + rng.normal(0.0, 1.0, size=n_c)
        y_t = treatment_slope * (x_t - 2.0) + mu_c * (1 + true_rel) + rng.normal(0.0, 1.0, size=n_t)
        ((low, high),) = _rel_ci(_cuped_payload(y_c, x_c, y_t, x_t))
        covered += _covers(low, high, true_rel)
    assert 0.93 <= covered / trials <= 0.97


@pytest.mark.slow
def test_fixed_cuped_relative_interval_with_heavy_tailed_covariates() -> None:
    """A Student-t(3) covariate in a 20-user treatment arm, 180 in the control (#208 review).

    The pooled covariate covariance in Cov(D, Y_bar_c) covered 90.9% here: in small arms a
    heavy-tailed covariate's sample variance differs between arms. The control's own covers.
    """
    rng = np.random.default_rng(209)
    trials, true_rel = 2000, -0.9
    covered = 0
    for _ in range(trials):
        x_c = rng.standard_t(3, size=180) / math.sqrt(3.0)
        x_t = rng.standard_t(3, size=20) / math.sqrt(3.0)
        y_c = 10.0 + 5.0 * x_c + rng.normal(0.0, 0.1, size=180)
        y_t = 10.0 * (1 + true_rel) + rng.normal(0.0, 0.1, size=20)
        ((low, high),) = _rel_ci(_cuped_payload(y_c, x_c, y_t, x_t))
        covered += _covers(low, high, true_rel)
    assert 0.93 <= covered / trials <= 0.975


@pytest.mark.slow
def test_fixed_relative_interval_with_a_tiny_control_arm() -> None:
    """At the true ratio the contrast is dominated by a 2-user control, whose degrees of freedom
    the Welch test of the difference (about 10,000) would badly overstate.

    Reusing the difference's t quantile covered about 72%. The smallest df over all ratios is
    about 1 here, which is conservative: about 99%.
    """
    rng = np.random.default_rng(2)
    trials = 1500
    covered = sum(
        _covers(*_rel_ci(_arpu_payload(
            "fixed", rng.normal(10.0, 0.1, size=2), rng.normal(1010.0, 100.0, size=10_000)
        ))[0], 100.0)
        for _ in range(trials)
    )  # fmt: skip
    assert covered / trials >= 0.95


@pytest.mark.slow
@pytest.mark.parametrize("true_rel", [0.0, 0.10])
def test_sequential_relative_interval_is_anytime_valid(true_rel: float) -> None:
    """The chance that any of 25 looks misses the true relative lift stays below alpha.

    At each look the true ratio r* satisfies E[D - r* C] = 0, and the Fieller set at r* is the
    Johari et al. (2017) confidence sequence for that contrast, so its misses are the
    mSPRT's type I errors: at most alpha over every look at once.
    """
    rng = np.random.default_rng(31)
    trials, looks, per_look = 800, 25, 200
    mu_c, sd = 10.0, 8.0
    missed = 0
    for _ in range(trials):
        y_c = rng.normal(mu_c, sd, size=looks * per_look)
        y_t = rng.normal(mu_c * (1 + true_rel), sd, size=looks * per_look)
        for k in range(1, looks + 1):
            m = k * per_look
            payload = _arpu_payload("sequential", y_c[:m], y_t[:m], sequential_tau=1.0)
            ((low, high),) = _rel_ci(payload)
            # null is an unbounded interval, which covers everything.
            if low is not None and high is not None and not low <= true_rel <= high:
                missed += 1
                break
    # Binomial(800, 0.05) has sd 0.77 percentage points.
    assert missed / trials <= 0.05 + 0.02


def test_sparse_report_says_the_verdict_follows_fishers_test() -> None:
    # 5/300 against 0/300: Fisher's p is 0.06, but both score intervals exclude 0.
    result = analyze(parse_payload(_conversion_payload("fixed", [(300, 5), (300, 0)])))
    comp = result.comparisons[0]
    assert comp.significant is False
    assert comp.ci_high is not None and comp.ci_high < 0
    assert "sparse_conversions" in result.risk_flags
    report = build_markdown_report(result)
    assert (
        "  - Test: Fisher's exact (sparse counts); the verdict follows this p-value, and the "
        "score intervals above can disagree with it" in report
    )


def test_sparse_fisher_can_reject_while_the_interval_contains_0() -> None:
    # 42/200 against 0/15: Fisher's p is 0.0465 (scipy agrees), but Newcombe's interval reaches
    # just above 0, so the disagreement on a sparse table runs both ways.
    result = analyze(parse_payload(_conversion_payload("fixed", [(200, 42), (15, 0)])))
    comp = result.comparisons[0]
    assert "sparse_conversions" in result.risk_flags
    fisher = sps.fisher_exact([[42, 158], [0, 15]]).pvalue
    assert comp.p_value == pytest.approx(fisher, rel=1e-9)
    assert fisher < 0.05
    assert comp.significant is True
    assert comp.ci_low is not None and comp.ci_high is not None
    assert comp.ci_low < 0 < comp.ci_high


def _score_ratio_bounds_decimal(x_c: int, n_c: int, x_t: int, n_t: int, z: float) -> list[float]:
    """Koopman score-interval bounds for ``p_t / p_c`` in 60-digit arithmetic, by bisection on
    ``log k`` around the observed ratio; an independent reference free of float cancellation."""
    getcontext().prec = 60
    xc, nc, xt, nt, zz = (Decimal(v) for v in (x_c, n_c, x_t, n_t, repr(z)))
    pc_hat, pt_hat = xc / nc, xt / nt

    def score(k: Decimal) -> Decimal:
        a, b, c = (nc + nt) * k, -(nt * k + xt + nc + xc * k), xt + xc
        q_c = 2 * c / (-b + (b * b - 4 * a * c).sqrt())
        q_t = min(q_c * k, Decimal(1))
        var = q_t * (1 - q_t) / nt + k * k * q_c * (1 - q_c) / nc
        return (pt_hat - k * pc_hat) / var.sqrt()

    observed = (pt_hat / pc_hat).ln()
    bounds = []
    for target, step in ((zz, Decimal(-1)), (-zz, Decimal(1))):
        lo, hi = observed, observed + step
        while (score(hi.exp()) - target) * step > 0:
            hi += step
        for _ in range(200):
            mid = (lo + hi) / 2
            if (score(mid.exp()) - target) * step > 0:
                lo = mid
            else:
                hi = mid
        bounds.append(float(((lo + hi) / 2).exp() - 1))
    return bounds


def test_fixed_relative_interval_does_not_cancel_when_both_arms_are_near_full() -> None:
    """``b^2 - 4ac`` subtracted two numbers near 9e36 here, which shifted the lower bound to
    -6.1e-10; the expanded discriminant keeps it at the score test's -1.92e-9."""
    arms = [(10**9, 10**9), (2 * 10**9, 2 * 10**9)]
    ((low, high),) = _rel_ci(_conversion_payload("fixed", arms))
    ref_low, ref_high = _score_ratio_bounds_decimal(
        10**9, 10**9, 2 * 10**9, 2 * 10**9, 1.959963984540054
    )
    assert low == pytest.approx(ref_low, rel=1e-6)
    assert high == pytest.approx(ref_high, rel=1e-6)

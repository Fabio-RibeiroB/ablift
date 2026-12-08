"""Statistical primitives checked against independent references (scipy, statsmodels, quadrature).

Every expected value here comes from a library or a closed form computed in the test, never
from an ablift helper, so a wrong formula in the code under test cannot also fix the expectation.
"""

from __future__ import annotations

import itertools
import math
import sys
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
from scipy import integrate, optimize, stats
from statsmodels.stats.proportion import samplesize_proportions_2indep_onetail

from ablift.engine import (
    always_valid_ci_margin,
    analyze,
    chi2_survival,
    fisher_exact_p_value,
    mean_and_var_from_aggregates,
    msprt_statistic,
    parse_payload,
    student_t_ppf,
    student_t_two_sided_p,
    welch_t_test_from_moments,
)
from ablift.frequentist import fisher_one_sided_p_value
from ablift.planning import fixed_horizon_duration_conversion


@pytest.mark.parametrize(("df", "x"), [(1, 1e-6), (3, 3.84), (10, 40.0), (15, 200.0)])
def test_chi2_survival_matches_scipy(df: int, x: float) -> None:
    assert chi2_survival(x, df) == pytest.approx(stats.chi2.sf(x, df), rel=1e-9, abs=1e-300)


def test_chi2_survival_at_zero_is_one() -> None:
    assert chi2_survival(0.0, 3) == 1.0


# Sweep for monotonicity: df < 1 (Cauchy-like), a moderate df, and the switch to Hill's
# large-df expansion at 1e5.
T_DFS = [0.05, 3.0, 1e5]
T_VALUES = [1e-6, 0.05, 0.3, 1.0, 1.3, 1.96, 2.1, 4.5, 12.0, 37.0, 1e3, 1e6, 1e9]


# Small and large df, central and tail t. scipy underflows below 1e-300 and rounds p-values
# within 1e-9 of 1; the closed-form test below covers those points.
@pytest.mark.parametrize(
    ("df", "t"), [(0.3, 1.3), (1.0, 37.0), (7.3, 4.5), (201.0, 1.96), (1e5, 12.0)]
)
def test_student_t_two_sided_p_matches_scipy(df: float, t: float) -> None:
    expected = 2.0 * stats.t.sf(t, df)
    assert student_t_two_sided_p(t, df) == pytest.approx(expected, rel=1e-10)
    assert student_t_two_sided_p(-t, df) == student_t_two_sided_p(t, df)


# Closed forms where scipy itself under- or overflows: Cauchy, df = 2, and the normal limit.
@pytest.mark.parametrize("t", [1e-300, 0.5, 1e150])
def test_student_t_two_sided_p_matches_closed_forms_at_extreme_t(t: float) -> None:
    cauchy = 2.0 / math.pi * math.atan(1.0 / t)
    assert student_t_two_sided_p(t, 1.0) == pytest.approx(cauchy, rel=1e-12)
    # df = 2: p = 1 - t / sqrt(2 + t^2) = 2 / (s * (s + t)) with s = sqrt(2 + t^2).
    s = t * math.sqrt(1.0 + 2.0 / (t * t)) if t > 1.0 else math.sqrt(2.0 + t * t)
    df2 = 2.0 / (s * (s + t)) if t < 1e154 else 0.0  # true value < 1e-308
    assert student_t_two_sided_p(t, 2.0) == pytest.approx(df2, rel=1e-12, abs=1e-300)
    assert student_t_two_sided_p(t, math.inf) == pytest.approx(
        math.erfc(t / math.sqrt(2.0)), rel=1e-15
    )


@pytest.mark.parametrize("df", T_DFS)
def test_student_t_two_sided_p_is_monotone_from_one_to_zero(df: float) -> None:
    ts = [0.0, 1e-300, 1e-160, 1e-20, *T_VALUES, 1e100, 1e200, 1e300, math.inf]
    ps = [student_t_two_sided_p(t, df) for t in ts]
    assert all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in ps)
    assert ps[0] == ps[1] == 1.0
    assert ps[-1] == 0.0
    assert all(later <= earlier for earlier, later in itertools.pairwise(ps))


# Below a scale of about 1e-77 the squared per-arm variances in the Welch-Satterthwaite df
# underflow to 0.0, which used to divide by zero.
@pytest.mark.parametrize("scale", [1.0, 1e-150])
def test_welch_t_test_is_invariant_to_the_scale_of_the_data(scale: float) -> None:
    n1, m1, sd1, n2, m2, sd2 = 12, 3.0, 1.5, 9, 4.2, 0.4
    ref = stats.ttest_ind_from_stats(m1, sd1, n1, m2, sd2, n2, equal_var=False)
    v1, v2 = sd1**2 / n1, sd2**2 / n2
    ref_df = (v1 + v2) ** 2 / (v1**2 / (n1 - 1) + v2**2 / (n2 - 1))
    p, t, df, se = welch_t_test_from_moments(
        n1, m1 * scale, (sd1 * scale) ** 2, n2, m2 * scale, (sd2 * scale) ** 2
    )
    assert df == pytest.approx(ref_df, rel=1e-12)
    assert t == pytest.approx(-ref.statistic, rel=1e-12)
    assert p == pytest.approx(ref.pvalue, rel=1e-10)
    assert se == pytest.approx(math.sqrt(v1 + v2) * scale, rel=1e-12)


def test_student_t_two_sided_p_degenerate_inputs() -> None:
    assert student_t_two_sided_p(1.0, 0.0) == 1.0
    assert student_t_two_sided_p(math.inf, 5.0) == 0.0
    assert student_t_two_sided_p(0.0, 5.0) == 1.0


@pytest.mark.parametrize(
    ("df", "q"), [(0.8, 1e-4), (1.0, 0.975), (5.0, 0.025), (29.7, 0.9995), (2e7, 0.9)]
)
def test_student_t_ppf_matches_scipy(df: float, q: float) -> None:
    expected = stats.norm.ppf(q) if df > 1e7 else stats.t.ppf(q, df)
    assert student_t_ppf(q, df) == pytest.approx(expected, rel=1e-7, abs=1e-12)


@pytest.mark.parametrize("q", [0.0, 1.5])
def test_student_t_ppf_rejects_probabilities_outside_unit_interval(q: float) -> None:
    with pytest.raises(ValueError, match="must be in"):
        student_t_ppf(q, 10.0)


@pytest.mark.parametrize(
    ("x1", "n1", "x2", "n2"),
    [(0, 50, 4, 50), (3, 10, 9, 12), (1, 200, 7, 180), (10, 10, 0, 10)],
)
def test_fisher_exact_p_value_matches_scipy(x1: int, n1: int, x2: int, n2: int) -> None:
    table = [[x2, n2 - x2], [x1, n1 - x1]]
    expected = stats.fisher_exact(table, alternative="two-sided").pvalue
    assert fisher_exact_p_value(x1, n1, x2, n2) == pytest.approx(expected, rel=1e-9)


def _exact_fisher(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float, float]:
    """Two-sided, greater and less Fisher p-values in exact integer arithmetic."""
    s = x1 + x2
    weights = {
        k: math.comb(n2, k) * math.comb(n1, s - k) for k in range(max(0, s - n1), min(s, n2) + 1)
    }
    total, cutoff = math.comb(n1 + n2, s), weights[x2] * (1 + Fraction(1, 10**7))
    two = Fraction(sum(w for w in weights.values() if w <= cutoff), total)
    up = Fraction(sum(w for k, w in weights.items() if k >= x2), total)
    down = Fraction(sum(w for k, w in weights.items() if k <= x2), total)
    return float(min(two, 1)), float(up), float(down)


@pytest.mark.parametrize(
    ("x1", "n1", "x2", "n2"),
    [
        (3, 10**6, 29, 5000),
        (29, 10**9, 29, 5000),
        (2, 10**9, 9, 10**5),
        (10, 10**15, 31, 10**6),
        (5, 10**15, 3, 10**8),
        (40, 10**12, 0, 10**4),
        (10**15 - 1, 10**15, 10**15, 10**15),
        (10**15 - 2, 10**15, 10**15 - 9, 10**15),
        (0, 0, 0, 0),
    ],
)
def test_fisher_p_values_match_exact_arithmetic_on_huge_tables(
    x1: int, n1: int, x2: int, n2: int
) -> None:
    # lgamma differences lose eps * n log n here (several nats at 1e15); scipy is off by 2e-7.
    two, up, down = _exact_fisher(x1, n1, x2, n2)
    assert fisher_exact_p_value(x1, n1, x2, n2) == pytest.approx(two, rel=1e-12)
    assert fisher_one_sided_p_value(x1, n1, x2, n2, higher=True) == pytest.approx(up, rel=1e-12)
    assert fisher_one_sided_p_value(x1, n1, x2, n2, higher=False) == pytest.approx(down, rel=1e-12)


def test_fisher_p_value_on_a_table_with_huge_support_is_prompt() -> None:
    # 4e7 possible tables (#302); arm 2's count is close to Poisson(4).
    n1, n2, x2, successes = 10**15, 10**8, 6, 40_000_000
    lam = successes * n2 / (n1 + n2)
    pmf = [math.exp(-lam) * lam**k / math.factorial(k) for k in range(60)]
    two_sided = sum(p for p in pmf if p <= pmf[x2] * (1 + 1e-7))
    p = fisher_exact_p_value(successes - x2, n1, x2, n2)
    assert p == pytest.approx(two_sided, rel=1e-5)
    higher = fisher_one_sided_p_value(successes - x2, n1, x2, n2, higher=True)
    assert higher == pytest.approx(sum(pmf[x2:]), rel=1e-5)


def test_mean_and_var_from_aggregates_matches_numpy() -> None:
    values = np.random.default_rng(3).lognormal(1.0, 1.2, size=501)
    mean, var = mean_and_var_from_aggregates(
        len(values), float(values.sum()), float((values**2).sum())
    )
    assert mean == pytest.approx(values.mean(), rel=1e-12)
    assert var == pytest.approx(values.var(ddof=1), rel=1e-9)


def _mixture_likelihood_ratio(delta_hat: float, se: float, tau: float) -> float:
    """Johari et al. (2017) mSPRT statistic as the defining integral, not the closed form.

    Lambda = integral of N(delta_hat; theta, se^2) / N(delta_hat; 0, se^2) * N(theta; 0, tau^2).
    """

    def log_integrand(theta: float) -> float:
        log_ratio = (delta_hat * theta - 0.5 * theta * theta) / (se * se)
        log_prior = -0.5 * math.log(2.0 * math.pi * tau * tau) - theta * theta / (2.0 * tau * tau)
        return log_ratio + log_prior

    # Integrate exp(log_integrand - peak) around the posterior mode of theta so nothing overflows.
    centre = delta_hat * tau * tau / (tau * tau + se * se)
    peak = log_integrand(centre)
    width = 12.0 * min(tau, se)
    value, _ = integrate.quad(
        lambda theta: math.exp(log_integrand(theta) - peak),
        centre - width,
        centre + width,
        epsabs=0,
        epsrel=1e-11,
    )
    return math.exp(peak) * value


@pytest.mark.parametrize(
    ("delta_hat", "se", "tau"),
    [(0.0, 0.01, 0.01), (-0.03, 0.01, 0.005), (1.5, 0.8, 1.0)],
)
def test_msprt_statistic_matches_mixture_integral(delta_hat: float, se: float, tau: float) -> None:
    expected = _mixture_likelihood_ratio(delta_hat, se, tau)
    assert msprt_statistic(delta_hat, se, tau) == pytest.approx(expected, rel=1e-8)


def _msprt_closed_form(delta_hat: float, se: float, tau: float) -> tuple[Decimal, Decimal]:
    """sqrt(v / (v + t2)) * exp(d^2 t2 / (2 v (v + t2))) and its exponent, to 60 digits."""
    with localcontext() as ctx:
        ctx.prec = 60
        d, v, t2 = Decimal(delta_hat), Decimal(se) ** 2, Decimal(tau) ** 2
        exponent = d * d * t2 / (2 * v * (v + t2))
        return (v / (v + t2)).sqrt() * exponent.exp(), exponent


def test_msprt_statistic_is_accurate_to_the_conditioning_of_exp() -> None:
    """exp(E) turns a relative error r in E into E * r, so a few ulps of E is the best possible.

    Scales from 1e-200 to 1e200 check that no square of se or tau over- or underflows; the
    exponent runs up to about 690, just below the cap at 700.
    """
    rng = np.random.default_rng(81)
    eps = sys.float_info.epsilon
    for _ in range(3000):
        se = 10.0 ** rng.uniform(-200.0, 200.0)
        tau = se * 10.0 ** rng.uniform(-2.0, 3.0)
        a = rng.uniform(0.0, 37.0)
        delta_hat = float(a * se * math.hypot(se, tau) / tau)
        expected, exponent = _msprt_closed_form(delta_hat, se, tau)
        got = Decimal(msprt_statistic(delta_hat, se, tau))
        bound = Decimal(8 * eps) * (2 + exponent)
        assert abs(got - expected) <= bound * expected, (delta_hat, se, tau)


@pytest.mark.parametrize(("se", "tau", "alpha"), [(0.002, 0.004, 0.05)])
def test_always_valid_margin_is_where_mixture_reaches_one_over_alpha(
    se: float, tau: float, alpha: float
) -> None:
    """The always-valid CI is {theta: Lambda(delta_hat - theta) < 1/alpha}; its edge sits at 1/alpha."""
    boundary = optimize.brentq(
        lambda d: math.log(_mixture_likelihood_ratio(d, se, tau) * alpha), 0.0, 10.0 * (se + tau)
    )
    assert always_valid_ci_margin(se, tau, alpha) == pytest.approx(boundary, rel=1e-7)


@pytest.mark.parametrize(
    ("baseline", "mde", "n_variants"),
    [(0.04, 0.05, 3), (0.10, 0.20, 2), (0.05, -0.10, 2)],
)
def test_fixed_conversion_sample_size_matches_statsmodels(
    baseline: float, mde: float, n_variants: int
) -> None:
    """Pooled-null / unpooled-alternative two-proportion z sample size (Fleiss, no correction)."""
    plan = fixed_horizon_duration_conversion(baseline, mde, 50_000, n_variants=n_variants)
    expected = samplesize_proportions_2indep_onetail(
        diff=baseline * mde,
        prop2=baseline,
        power=0.8,
        ratio=1,
        alpha=0.05 / (n_variants - 1),
        alternative="two-sided",
    )
    assert plan.n_per_variant == math.ceil(expected)


def _bayesian_conversion(c: tuple[int, int], t: tuple[int, int], samples: int = 200_000):
    payload = {
        "method": "bayesian",
        "samples": samples,
        "random_seed": 5,
        "variants": [
            {"name": "control", "conversions": c[0], "visitors": c[1], "is_control": True},
            {"name": "v1", "conversions": t[0], "visitors": t[1]},
        ],
    }
    return analyze(parse_payload(payload)).comparisons[0]


def _beta_posteriors(c: tuple[int, int], t: tuple[int, int]):
    # Uniform Beta(1, 1) prior, as documented in docs/methods.md.
    return stats.beta(1 + c[0], 1 + c[1] - c[0]), stats.beta(1 + t[0], 1 + t[1] - t[0])


@pytest.mark.parametrize(("c", "t"), [((500, 10_000), (560, 10_000)), ((3, 60), (8, 55))])
def test_beta_binomial_posterior_summaries_match_quadrature(
    c: tuple[int, int], t: tuple[int, int]
) -> None:
    """P(win), expected loss and the 95% credible interval against numerical integration.

    Monte Carlo tolerances: with 200k draws the SE of a probability is <= 0.5/sqrt(2e5) ~= 0.0011,
    so abs=0.006 is > 5 SE. The 2.5% / 97.5% quantile SE is ~0.012 posterior SDs, so 0.06 SD is
    5 SE. Expected loss uses rel=0.03 (its relative MC SE here is below 0.5%).
    """
    comp = _bayesian_conversion(c, t)
    post_c, post_t = _beta_posteriors(c, t)
    # Simpson's rule on a fine grid covering all but 1e-12 of the control posterior.
    x = np.linspace(post_c.ppf(1e-12), post_c.ppf(1 - 1e-12), 4_001)
    f_c = post_c.pdf(x)

    p_win = integrate.simpson(f_c * post_t.sf(x), x=x)

    # E[max(C - T, 0)] = int f_C(x) * (x * F_T(x) - E[T; T < x]) dx and
    # E[T; T < x] = mean_T * I_x(a_T + 1, b_T).
    a_t, b_t = post_t.args
    partial_mean = a_t / (a_t + b_t) * stats.beta.cdf(x, a_t + 1, b_t)
    loss = integrate.simpson(f_c * (x * post_t.cdf(x) - partial_mean), x=x)

    def diff_cdf(d: float) -> float:  # P(T - C <= d)
        return float(integrate.simpson(f_c * post_t.cdf(x + d), x=x))

    sd = math.sqrt(post_c.var() + post_t.var())
    q_lo = optimize.brentq(lambda d: diff_cdf(d) - 0.025, -1.0, 1.0, xtol=1e-9)
    q_hi = optimize.brentq(lambda d: diff_cdf(d) - 0.975, -1.0, 1.0, xtol=1e-9)

    assert comp.probability_beats_control == pytest.approx(p_win, abs=0.006)
    assert comp.expected_loss == pytest.approx(loss, rel=0.03, abs=1e-6)
    assert comp.ci_low == pytest.approx(q_lo, abs=0.06 * sd)
    assert comp.ci_high == pytest.approx(q_hi, abs=0.06 * sd)


@pytest.mark.parametrize("scale", [1e-6])
def test_arpu_posterior_probability_matches_student_t_marginals(scale: float) -> None:
    """ARPU P(win) against the closed-form Jeffreys / reference Student-t marginal.

    With the location- and scale-invariant reference prior p(mu, sigma^2) proportional to
    1 / sigma^2 (NIG limit kappa0 = 0, alpha0 = -0.5, beta0 = 0), each arm's marginal
    posterior of the mean is exact Student-t_{n - 1}(x_bar, s / sqrt(n)).
    """
    rng = np.random.default_rng(17)
    arms = {"control": rng.gamma(0.8, 12.0, 700) * scale, "v1": rng.gamma(0.8, 12.9, 650) * scale}
    payload = {
        "method": "bayesian",
        "primary_metric": "arpu",
        "samples": 200_000,
        "random_seed": 3,
        "variants": [
            {
                "name": name,
                "visitors": len(x),
                "conversions": len(x),
                "revenue_sum": float(x.sum()),
                "revenue_sum_squares": float((x**2).sum()),
                "is_control": name == "control",
            }
            for name, x in arms.items()
        ],
    }
    res = analyze(parse_payload(payload))
    comp = res.comparisons[0]

    assert res.analysis_settings.priors == {
        "family": "normal_inverse_gamma",
        "mu0": None,
        "kappa0": 0.0,
        "alpha0": -0.5,
        "beta0": 0.0,
        "beta0_scale": "reference",
    }

    def marginal(x: np.ndarray):
        n = len(x)
        ss = float(((x - x.mean()) ** 2).sum())
        return stats.t(df=n - 1, loc=float(x.mean()), scale=math.sqrt(ss / (n * (n - 1))))

    post_c, post_t = marginal(arms["control"]), marginal(arms["v1"])
    lo, hi = post_c.ppf(1e-12), post_c.ppf(1 - 1e-12)
    p_win, _ = integrate.quad(lambda m: post_c.pdf(m) * post_t.sf(m), lo, hi, limit=200)
    # 200k draws: MC SE <= 0.0011, so abs=0.006 is > 5 SE.
    assert comp.probability_beats_control == pytest.approx(p_win, abs=0.006)


@pytest.mark.parametrize(("n", "scale"), [(5, 1e-6), (10, 1.0)])
def test_arpu_small_n_posterior_is_data_dominated_and_matches_student_t(
    n: int, scale: float
) -> None:
    """At small n (5, 10), the reference NIG posterior equals the exact noninformative
    Jeffreys Student-t(n-1, mean, s/sqrt(n)) marginal in any unit and at any offset.
    """
    rng = np.random.default_rng(100 + n)
    x_c = rng.normal(10.0, 4.0, n) * scale
    x_t = rng.normal(14.0, 4.0, n) * scale
    payload = {
        "method": "bayesian",
        "primary_metric": "arpu",
        "samples": 200_000,
        "random_seed": 7,
        "variants": [
            {
                "name": "control",
                "visitors": n,
                "revenue_sum": float(x_c.sum()),
                "revenue_sum_squares": float((x_c**2).sum()),
                "is_control": True,
            },
            {
                "name": "v1",
                "visitors": n,
                "revenue_sum": float(x_t.sum()),
                "revenue_sum_squares": float((x_t**2).sum()),
                "is_control": False,
            },
        ],
    }
    comp = analyze(parse_payload(payload)).comparisons[0]

    ss_c = float(((x_c - x_c.mean()) ** 2).sum())
    ss_t = float(((x_t - x_t.mean()) ** 2).sum())

    # 1. Exact closed-form Jeffreys Student-t(n-1, mean, s/sqrt(n)) marginal match.
    ref_c = stats.t(df=n - 1, loc=float(x_c.mean()), scale=math.sqrt(ss_c / (n * (n - 1))))
    ref_t = stats.t(df=n - 1, loc=float(x_t.mean()), scale=math.sqrt(ss_t / (n * (n - 1))))
    rlo, rhi = ref_c.ppf(1e-7), ref_c.ppf(1 - 1e-7)
    p_win_jeffreys, _ = integrate.quad(lambda m: ref_c.pdf(m) * ref_t.sf(m), rlo, rhi, limit=200)
    assert comp.probability_beats_control == pytest.approx(p_win_jeffreys, abs=0.006)

    # 2. Posterior mean (interval midpoint) matches the observed difference in means (no shrinkage).
    assert comp.ci_low is not None and comp.ci_high is not None
    ci_mid = 0.5 * (comp.ci_low + comp.ci_high)
    se_diff = math.sqrt((ss_c + ss_t) / (n * (n - 1)))
    assert ci_mid == pytest.approx(comp.absolute_lift, abs=0.05 * se_diff)

    # 3. Direct arm-level draws match Student-t(n-1, mean, s/sqrt(n)) quantiles.
    from ablift.bayesian import sample_mean_posterior_from_moments

    draws_c = sample_mean_posterior_from_moments(
        n, float(x_c.mean()), ss_c, 200_000, np.random.default_rng(42)
    )
    for q in (0.025, 0.25, 0.5, 0.75, 0.975):
        assert float(np.quantile(draws_c, q)) == pytest.approx(
            float(ref_c.ppf(q)), abs=0.04 * math.sqrt(ss_c / (n * (n - 1)))
        )


@pytest.mark.parametrize(("t", "df"), [(-3e9, 5.0)])
def test_student_t_two_sided_p_handles_huge_t(t: float, df: float) -> None:
    expected = 2.0 * stats.t.sf(abs(t), df)
    assert student_t_two_sided_p(t, df) == pytest.approx(expected, rel=1e-10)


def test_student_t_two_sided_p_handles_vanishing_t() -> None:
    # t**2 = 1e-320 is a nonzero subnormal, but dividing by df = 1e5 underflows to 0.0.
    assert student_t_two_sided_p(1e-160, 1e5) == 1.0

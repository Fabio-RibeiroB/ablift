"""Statistical primitives checked against independent references (scipy, statsmodels, quadrature).

Every expected value here comes from a library or a closed form computed in the test, never
from an ablift helper, so a wrong formula in the code under test cannot also fix the expectation.
"""

from __future__ import annotations

import math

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
)
from ablift.planning import fixed_horizon_duration_conversion


@pytest.mark.parametrize("df", [1, 2, 3, 4, 7, 10, 15])
@pytest.mark.parametrize("x", [1e-6, 0.3, 1.0, 3.84, 10.0, 40.0, 200.0])
def test_chi2_survival_matches_scipy(df: int, x: float) -> None:
    assert chi2_survival(x, df) == pytest.approx(stats.chi2.sf(x, df), rel=1e-9, abs=1e-300)


def test_chi2_survival_at_zero_is_one() -> None:
    assert chi2_survival(0.0, 3) == 1.0


# df spans the Cauchy (1) and closed-form (2) special cases, fractional Welch df, and the
# normal limit above 1e7.
@pytest.mark.parametrize("df", [0.7, 1.0, 1.5, 2.0, 3.0, 7.3, 30.0, 1e3, 1e6, 2e7])
@pytest.mark.parametrize("t", [-12.0, -2.1, -0.3, 0.05, 1.0, 1.96, 4.5, 40.0])
def test_student_t_two_sided_p_matches_scipy(df: float, t: float) -> None:
    # Above 1e7 df the code uses the normal tail on purpose (t and normal differ by O(1/df)).
    expected = 2.0 * (stats.norm.sf(abs(t)) if df > 1e7 else stats.t.sf(abs(t), df))
    assert student_t_two_sided_p(t, df) == pytest.approx(expected, rel=1e-8, abs=1e-14)


def test_student_t_two_sided_p_degenerate_inputs() -> None:
    assert student_t_two_sided_p(1.0, 0.0) == 1.0
    assert student_t_two_sided_p(math.inf, 5.0) == 0.0
    assert student_t_two_sided_p(0.0, 5.0) == 1.0


@pytest.mark.parametrize("df", [0.8, 1.0, 2.0, 2.5, 5.0, 29.7, 1e4, 2e7])
@pytest.mark.parametrize("q", [1e-4, 0.025, 0.3, 0.5, 0.9, 0.975, 0.9995])
def test_student_t_ppf_matches_scipy(df: float, q: float) -> None:
    expected = stats.norm.ppf(q) if df > 1e7 else stats.t.ppf(q, df)
    assert student_t_ppf(q, df) == pytest.approx(expected, rel=1e-7, abs=1e-12)


@pytest.mark.parametrize("q", [0.0, 1.0, -0.1, 1.5])
def test_student_t_ppf_rejects_probabilities_outside_unit_interval(q: float) -> None:
    with pytest.raises(ValueError, match="must be in"):
        student_t_ppf(q, 10.0)


@pytest.mark.parametrize(
    ("x1", "n1", "x2", "n2"),
    [(0, 50, 4, 50), (3, 10, 9, 12), (0, 5, 0, 5), (10, 10, 0, 10), (1, 200, 7, 180), (5, 9, 5, 9)],
)
def test_fisher_exact_p_value_matches_scipy(x1: int, n1: int, x2: int, n2: int) -> None:
    table = [[x2, n2 - x2], [x1, n1 - x1]]
    expected = stats.fisher_exact(table, alternative="two-sided").pvalue
    assert fisher_exact_p_value(x1, n1, x2, n2) == pytest.approx(expected, rel=1e-9)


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
    [(0.0, 0.01, 0.01), (0.004, 0.002, 0.004), (-0.03, 0.01, 0.005), (1.5, 0.8, 1.0)],
)
def test_msprt_statistic_matches_mixture_integral(delta_hat: float, se: float, tau: float) -> None:
    expected = _mixture_likelihood_ratio(delta_hat, se, tau)
    assert msprt_statistic(delta_hat, se, tau) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize(("se", "tau", "alpha"), [(0.002, 0.004, 0.05), (0.5, 1.0, 0.01)])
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
    [(0.04, 0.05, 2), (0.04, 0.05, 3), (0.10, 0.20, 2), (0.5, 0.04, 2), (0.05, -0.10, 2)],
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


@pytest.mark.parametrize(
    ("c", "t"), [((500, 10_000), (560, 10_000)), ((40, 900), (31, 1100)), ((3, 60), (8, 55))]
)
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


def test_arpu_posterior_probability_matches_student_t_marginals() -> None:
    """ARPU P(win) against the closed-form Normal-Inverse-Gamma marginal of the mean.

    With prior (mu0, kappa0, alpha0, beta0) = (0, 1e-6, 1, 1) the marginal posterior of the mean
    is Student t with 2*alpha_n df, location mu_n and scale sqrt(beta_n / (alpha_n * kappa_n))
    (Murphy 2007, "Conjugate Bayesian analysis of the Gaussian distribution", eq. 110).
    """
    rng = np.random.default_rng(17)
    arms = {"control": rng.gamma(0.8, 12.0, 700), "v1": rng.gamma(0.8, 12.9, 650)}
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
    comp = analyze(parse_payload(payload)).comparisons[0]

    def marginal(x: np.ndarray):
        n, kappa0 = len(x), 1e-6
        kappa_n = kappa0 + n
        mu_n = n * x.mean() / kappa_n
        alpha_n = 1.0 + n / 2.0
        ss = float(((x - x.mean()) ** 2).sum())
        beta_n = 1.0 + 0.5 * ss + kappa0 * n * x.mean() ** 2 / (2.0 * kappa_n)
        return stats.t(df=2.0 * alpha_n, loc=mu_n, scale=math.sqrt(beta_n / (alpha_n * kappa_n)))

    post_c, post_t = marginal(arms["control"]), marginal(arms["v1"])
    lo, hi = post_c.ppf(1e-12), post_c.ppf(1 - 1e-12)
    p_win, _ = integrate.quad(lambda m: post_c.pdf(m) * post_t.sf(m), lo, hi, limit=200)
    # 200k draws: MC SE <= 0.0011, so abs=0.006 is > 5 SE.
    assert comp.probability_beats_control == pytest.approx(p_win, abs=0.006)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="bug: student_t_two_sided_p computes log1p(-1) once t**2 / (df + t**2) rounds to 1",
)
@pytest.mark.parametrize(("t", "df"), [(1e9, 1.0), (1e9, 30.0), (-3e9, 5.0)])
def test_student_t_two_sided_p_handles_huge_t(t: float, df: float) -> None:
    expected = 2.0 * stats.t.sf(abs(t), df)
    assert student_t_two_sided_p(t, df) == pytest.approx(expected, rel=1e-6, abs=1e-300)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="bug: student_t_two_sided_p computes log(0) once t**2 / (df + t**2) underflows to 0",
)
def test_student_t_two_sided_p_handles_vanishing_t() -> None:
    # t**2 = 1e-320 is a nonzero subnormal, but dividing by df = 1e5 underflows to 0.0.
    assert student_t_two_sided_p(1e-160, 1e5) == 1.0

"""Bayesian conjugate and Monte Carlo posteriors and posterior-draw summaries."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .comparison import (
    _EPS,
    _comparison,
    _control_mean_is_zero,
    _ratio_mean_and_var,
    _relative,
    _unadjusted_control_mean,
)
from .models import AnalysisInput, BayesianArmSummary, ComparisonResult, NigPrior, VariantInput
from .stats import CupedArm, arpu_mean_and_var

# Location- and scale-invariant Jeffreys / reference prior on Normal(mu, sigma^2) for
# Bayesian ARPU and CUPED: p(mu, sigma^2) proportional to 1 / sigma^2, the Normal-Inverse-Gamma
# limit kappa0 = 0, alpha0 = -0.5, beta0 = 0 (proper posterior for n >= 2 with marginal
# mu | y ~ t_{n-1}(y_bar, s / sqrt(n))).
_NIG_REF_KAPPA0 = 0.0
_NIG_REF_ALPHA0 = -0.5
_NIG_REF_BETA0 = 0.0
# Unit-information variance weight (1 pseudo-observation) for single-visitor ARPU arms
# (n < 2) that have no within-arm degrees of freedom to estimate variance.
_NIG_SINGLE_VISITOR_ALPHA0 = 0.5


def _finite_or_none(values: np.ndarray) -> list[float | None]:
    return [float(v) if math.isfinite(v) else None for v in values]


def _within_rounding(a: float, b: float, n_a: int, n_b: int) -> bool:
    """Whether means of ``n_a`` and ``n_b`` values differ by float summation rounding only."""
    return abs(a - b) <= (n_a + n_b) * _EPS * max(abs(a), abs(b))


def _snap_zero_variance_ties(
    ordered_variants: list[VariantInput],
    rates: list[float],
    draws: list[np.ndarray],
) -> tuple[list[float], list[np.ndarray]]:
    """Align zero-variance arm draws, and rates, whose means agree within float summation rounding.

    Under the exact reference prior (or zero-variance ratio draws), an arm where every user
    has the same value produces a constant posterior draw array. Two arms with the same
    constant value and different sizes (e.g. 1000 x 0.70 vs 999 x 0.70, or equal means
    rescaled by a non-power-of-two currency factor) can differ by a few ulps, turning a tie
    into ``probability_beats_control = 1.0``. Matches ``frequentist._mean_rounding_error``.

    A tied arm's rate is aligned too when it is also within rounding, so the reported lift is
    exactly 0 inside its ``[0, 0]`` interval rather than a residue A/A checks read as a
    difference (#399).
    """
    const_vals: list[float | None] = [
        float(d[0])
        if d.size > 0 and (d.size == 1 or d[0] == d[1]) and bool(np.all(d == d[0]))
        else None
        for d in draws
    ]
    const_indices = [i for i, v in enumerate(const_vals) if v is not None]
    if len(const_indices) < 2:
        return rates, draws
    snapped_rates = list(rates)
    snapped = list(draws)
    for pos, idx in enumerate(const_indices[1:], start=1):
        val = const_vals[idx]
        assert val is not None
        n_j = ordered_variants[idx].visitors
        for earlier in const_indices[:pos]:
            ref = const_vals[earlier]
            assert ref is not None
            n_i = ordered_variants[earlier].visitors
            if _within_rounding(ref, val, n_i, n_j):
                snapped[idx] = snapped[earlier]
                if _within_rounding(snapped_rates[earlier], rates[idx], n_i, n_j):
                    snapped_rates[idx] = snapped_rates[earlier]
                break
    return snapped_rates, snapped


def _subset_multi_arm_expected_loss(
    arm_draws: dict[str, np.ndarray],
    control_name: str,
    competitor_names: list[str],
) -> dict[str, float]:
    """Expected loss E[max_{k in S} theta_k - theta_i] over ``S = {control} | competitors``.

    Uses two reused sample-length buffers (no arms x samples stack), matching
    ``_summarize_bayesian_draws``.
    """
    names = [control_name, *competitor_names]
    best = arm_draws[names[0]].copy()
    for name in names[1:]:
        np.maximum(best, arm_draws[name], out=best)
    buf = np.empty_like(best)
    return {
        name: float(np.mean(np.subtract(best, arm_draws[name], out=buf)))
        for name in competitor_names
    }


def _summarize_bayesian_draws(
    variants: list[VariantInput],
    control: VariantInput,
    treatments: list[VariantInput],
    metric: str,
    rates: list[float],
    draws: list[np.ndarray],
    *,
    alpha: float,
    control_denom_draws: np.ndarray | None = None,
    rope: tuple[float, float] | None = None,
    relative_rope: tuple[float, float] | None = None,
    use_rates_for_relative: bool = False,
    control_is_zero: bool | None = None,
    snapped_draws_out: dict[str, np.ndarray] | None = None,
) -> tuple[list[ComparisonResult], list[BayesianArmSummary]]:
    """Pairwise and joint multi-arm Bayesian summaries from posterior draws.

    ``rates`` and ``draws`` hold the control first, then ``treatments``. The arms are never
    stacked into a (arms x samples) matrix: everything runs arm by arm in three reused
    sample-length buffers, which the quantiles may then partition in place. Credible
    intervals are equal-tailed at level ``1 - alpha``.
    """
    ordered_variants = [control, *treatments]
    rates, draws = _snap_zero_variance_ties(ordered_variants, rates, draws)
    if snapped_draws_out is not None:
        for v, d in zip(ordered_variants, draws, strict=True):
            snapped_draws_out[v.name] = d
    n = draws[0].size
    # Running maximum over arms. Strict ">" keeps the first maximum on ties, as argmax does (for NaN-free draws).
    best = draws[0].copy()
    best_arm = np.zeros(n, dtype=np.min_scalar_type(len(draws) - 1))
    mask = np.empty(n, dtype=bool)
    for i, arm in enumerate(draws[1:], start=1):
        np.greater(arm, best, out=mask)
        np.copyto(best_arm, i, where=mask)
        np.maximum(best, arm, out=best)
    prob_best = np.bincount(best_arm, minlength=len(draws)) / float(n)
    buf = np.empty(n)
    losses = [float(np.mean(np.subtract(best, arm, out=buf))) for arm in draws]
    del best_arm

    arm_index = {id(v): i for i, v in enumerate([control, *treatments])}
    bayesian_arms = [
        BayesianArmSummary(
            variant=v.name,
            is_control=v.is_control,
            probability_best=float(prob_best[arm_index[id(v)]]),
            multi_arm_expected_loss=losses[arm_index[id(v)]],
        )
        for v in variants
    ]

    control_rate, c = rates[0], draws[0]
    diff, rel_buf = best, buf  # free to reuse as scratch now
    # Relative lift uses the unadjusted control mean (Deng et al. 2013). Under CUPED,
    # ``control_denom_draws`` holds draws of the unadjusted control mean ``adj_c + shift +
    # theta * eps_x``, restoring both the baseline level and Var(Y_bar_c) for the Fieller check
    # and relative interval. Without CUPED, ``control_denom_draws`` is None so ``c`` is used.
    if use_rates_for_relative:
        raw_control = control_rate
        ctrl_zero = control_is_zero if control_is_zero is not None else (raw_control == 0.0)
    else:
        raw_control = _unadjusted_control_mean(control, metric)
        ctrl_zero = _control_mean_is_zero(control, metric)
    denom_draws = c if control_denom_draws is None else control_denom_draws
    tail = alpha / 2.0
    if ctrl_zero:
        relative_defined = False
    else:
        # Fieller-style: diff / |control| has a meaningful 1 - alpha interval only when the
        # control's own 1 - alpha interval excludes 0, i.e. under alpha/2 of its draws are on
        # the wrong side of 0.
        # Requiring every draw to clear 0 nulled the interval whenever a single draw out of
        # thousands crossed it, which made the result depend on the seed.
        relative_defined = (
            np.count_nonzero(
                np.less_equal(denom_draws, 0.0, out=mask)
                if raw_control > 0
                else np.greater_equal(denom_draws, 0.0, out=mask)
            )
            < tail * n
        )
    comparisons: list[ComparisonResult] = []
    for i, (treatment, t_rate, t) in enumerate(
        zip(treatments, rates[1:], draws[1:], strict=True), start=1
    ):
        p_win = float(np.count_nonzero(np.greater(t, c, out=mask)) / n)
        expected_loss = float(np.mean(np.maximum(np.subtract(c, t, out=diff), 0.0, out=diff)))
        np.subtract(t, c, out=diff)
        p_in_rope: float | None = None
        p_above_rope: float | None = None
        p_below_rope: float | None = None
        if rope is not None:
            rope_low, rope_high = rope
            n_below = int(np.count_nonzero(np.less(diff, rope_low, out=mask)))
            n_above = int(np.count_nonzero(np.greater(diff, rope_high, out=mask)))
            n_in = n - n_below - n_above
            p_below_rope = n_below / n
            p_above_rope = n_above / n
            p_in_rope = n_in / n
        rel_ci_low = rel_ci_high = None
        if relative_defined:
            np.divide(diff, np.abs(denom_draws, out=rel_buf), out=rel_buf)
            if relative_rope is not None:
                rope_low, rope_high = relative_rope
                n_below = int(np.count_nonzero(np.less(rel_buf, rope_low, out=mask)))
                n_above = int(np.count_nonzero(np.greater(rel_buf, rope_high, out=mask)))
                n_in = n - n_below - n_above
                p_below_rope = n_below / n
                p_above_rope = n_above / n
                p_in_rope = n_in / n
            rel_ci_low, rel_ci_high = _finite_or_none(
                np.quantile(rel_buf, [tail, 1.0 - tail], overwrite_input=True)
            )
            if relative_rope is not None and (rel_ci_low is None or rel_ci_high is None):
                p_below_rope = p_in_rope = p_above_rope = None
        ci_low, ci_high = np.quantile(diff, [tail, 1.0 - tail], overwrite_input=True)
        extra_rel: dict[str, Any] = {}
        if use_rates_for_relative:
            extra_rel["relative_lift"] = (
                None if ctrl_zero else _relative(t_rate - control_rate, control_rate)
            )
        comparisons.append(
            _comparison(
                control,
                treatment,
                metric,
                control_rate,
                t_rate,
                **extra_rel,
                probability_beats_control=p_win,
                expected_loss=expected_loss,
                probability_best=float(prob_best[i]),
                multi_arm_expected_loss=losses[i],
                probability_in_rope=p_in_rope,
                probability_above_rope=p_above_rope,
                probability_below_rope=p_below_rope,
                ci_low=float(ci_low),
                ci_high=float(ci_high),
                relative_ci_low=rel_ci_low,
                relative_ci_high=rel_ci_high,
            )
        )
    return comparisons, bayesian_arms


def _arpu_mean_and_ss(variant: VariantInput) -> tuple[float, float]:
    """Mean and centered sum of squares for an ARPU arm, using the zero-variance rule."""
    n = variant.visitors
    mean, var = arpu_mean_and_var(variant)
    return mean, var * (n - 1) if n > 1 else 0.0


def _reference_nig_prior_dict(family: str) -> dict[str, Any]:
    return {
        "family": family,
        "mu0": None,
        "kappa0": _NIG_REF_KAPPA0,
        "alpha0": _NIG_REF_ALPHA0,
        "beta0": _NIG_REF_BETA0,
        "beta0_scale": "reference",
    }


def _custom_nig_prior_dict(family: str, nig: NigPrior) -> dict[str, Any]:
    return {
        "family": family,
        "mu0": nig.mu0,
        "kappa0": nig.kappa0,
        "alpha0": nig.alpha0,
        "beta0": nig.beta0,
        "beta0_scale": "fixed",
    }


def _loading_gap(arm: CupedArm, control: CupedArm) -> np.ndarray:
    """``a_k - a_c``: the arm's loading on the pooled covariate mean's shift, net of the control's."""
    if not arm.pool_loading or not control.pool_loading:
        return np.zeros(0)
    return np.asarray(arm.pool_loading, dtype=float) - np.asarray(control.pool_loading, dtype=float)


def _draw_bayesian_samples(
    inp: AnalysisInput,
    arms: list[VariantInput],
    *,
    cuped_arms: dict[str, CupedArm] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[list[float], list[np.ndarray], np.ndarray | None]:
    """Point estimate and ``inp.samples`` posterior draws of the metric for each arm, in order.

    Under CUPED, also returns posterior draws for the unadjusted control mean denominator
    (drawn after all arm draws so the seed contract for arm draws is preserved), and the
    chance shift of the pooled covariate mean is drawn once, after that, and shared by every
    arm and the denominator, so lifts covary as they do in the data.

    The draws for a given ``random_seed`` are part of the output contract: keep the order and
    kind of every RNG call.
    """
    if rng is None:
        rng = np.random.default_rng(inp.random_seed)
    size = inp.samples
    rates: list[float] = []
    draws: list[np.ndarray] = []
    custom_beta = inp.priors.beta if inp.priors is not None else None
    custom_nig = inp.priors.nig if inp.priors is not None else None
    arpu_moments: list[tuple[float, float]] | None = None
    single_visitor_beta0 = 0.0
    if cuped_arms is None and inp.primary_metric == "arpu":
        arpu_moments = [_arpu_mean_and_ss(v) for v in arms]
        if custom_nig is None and any(v.visitors < 2 for v in arms):
            total_ss = sum(ss for _, ss in arpu_moments)
            total_dof = sum(max(v.visitors - 1, 0) for v in arms)
            s2_pool = max(total_ss, 0.0) / total_dof if total_dof > 0 else 0.0
            if s2_pool > 0.0:
                s2_single = s2_pool
            else:
                arm_means = [m for m, _ in arpu_moments]
                mean_of_means = sum(arm_means) / len(arm_means)
                devs = [m - mean_of_means for m in arm_means]
                max_dev = max((abs(d) for d in devs), default=0.0)
                if max_dev > 0.0 and len(arm_means) > 1:
                    s2_single = (
                        (max_dev * max_dev)
                        * sum((d / max_dev) ** 2 for d in devs)
                        / (len(arm_means) - 1)
                    )
                else:
                    s2_single = 0.0
            single_visitor_beta0 = _NIG_SINGLE_VISITOR_ALPHA0 * s2_single

    for idx, v in enumerate(arms):
        if cuped_arms is not None:
            arm = cuped_arms[v.name]
            rate = arm.mean
            # A treatment's share of the pooled covariate mean's shift is drawn jointly below.
            gap = _loading_gap(arm, cuped_arms[arms[0].name])
            ss = max(arm.ss - float(gap @ gap) * arm.n * (arm.n - 1), 0.0)
            if custom_nig is not None:
                draw = sample_mean_posterior_from_moments(
                    arm.n,
                    arm.mean,
                    ss,
                    size,
                    rng,
                    mu0=custom_nig.mu0,
                    kappa0=custom_nig.kappa0,
                    alpha0=custom_nig.alpha0,
                    beta0=custom_nig.beta0,
                )
            else:
                draw = sample_mean_posterior_from_moments(arm.n, arm.mean, ss, size, rng)
        elif inp.primary_metric == "conversion_rate":
            rate = v.conversions / v.visitors
            alpha_prior = custom_beta.alpha_prior if custom_beta is not None else 1.0
            beta_prior = custom_beta.beta_prior if custom_beta is not None else 1.0
            draw = rng.beta(
                alpha_prior + v.conversions,
                beta_prior + (v.visitors - v.conversions),
                size=size,
            )
        elif inp.primary_metric == "ratio":
            rate, var = _ratio_mean_and_var(v)
            draw = (
                rng.normal(rate, math.sqrt(var), size=size)
                if var > 0.0
                else np.full(size, rate, dtype=float)
            )
        else:
            assert arpu_moments is not None
            rate, ss = arpu_moments[idx]
            if custom_nig is not None:
                draw = sample_mean_posterior_from_moments(
                    v.visitors,
                    rate,
                    ss,
                    size,
                    rng,
                    mu0=custom_nig.mu0,
                    kappa0=custom_nig.kappa0,
                    alpha0=custom_nig.alpha0,
                    beta0=custom_nig.beta0,
                )
            elif v.visitors < 2:
                draw = sample_mean_posterior_from_moments(
                    v.visitors,
                    rate,
                    ss,
                    size,
                    rng,
                    beta0=single_visitor_beta0,
                    alpha0=_NIG_SINGLE_VISITOR_ALPHA0,
                    kappa0=_NIG_REF_KAPPA0,
                )
            else:
                draw = sample_mean_posterior_from_moments(v.visitors, rate, ss, size, rng)
        rates.append(rate)
        draws.append(draw)

    control_denom_draws: np.ndarray | None = None
    if cuped_arms is not None:
        control = arms[0]
        control_arm = cuped_arms[control.name]
        loading = np.asarray(control_arm.pool_loading, dtype=float)
        raw_control = _unadjusted_control_mean(control, inp.primary_metric)
        control_shift = raw_control - rates[0]
        theta_x_se = control_arm.theta_x_se
        with_theta = theta_x_se > 0.0 and not _control_mean_is_zero(control, inp.primary_metric)
        if with_theta:
            # Y_bar_c = adj_c + theta_c * (X_bar_c - X_pool): the residual in adj_c is orthogonal
            # to X_bar_c under the control's own slope. theta_c * (X_bar_pool - mu_X) is the
            # shared shift a_c . z drawn below; the rest of theta_c * (X_bar_c - mu_X) is an
            # independent Normal, so Var(Y_bar_c) and Cov(D_j, Y_bar_c) both hold.
            rest = math.sqrt(max(theta_x_se * theta_x_se - float(loading @ loading), 0.0))
            control_denom_draws = draws[0] + control_shift + rng.normal(0.0, rest, size=size)
        elif control_shift != 0.0:
            control_denom_draws = draws[0] + control_shift
        # Treatment j moves by (a_j - a_c) . z against the control, and the unadjusted control
        # mean by a_c . z, for one shift z of the pooled covariate mean shared by every arm.
        gaps = [_loading_gap(cuped_arms[v.name], control_arm) for v in arms[1:]]
        if any(np.any(gap) for gap in gaps) or (with_theta and np.any(loading)):
            z = rng.standard_normal((size, loading.size))
            for draw, gap in zip(draws[1:], gaps, strict=True):
                if np.any(gap):
                    draw += z @ gap
            if with_theta and control_denom_draws is not None:
                control_denom_draws += z @ loading

    return rates, draws, control_denom_draws


def sample_mean_posterior_from_moments(
    n: int,
    mean: float | np.ndarray,
    ss: float | np.ndarray,
    num_samples: int | tuple[int, ...],
    rng: np.random.Generator,
    *,
    beta0: float | np.ndarray | None = None,
    alpha0: float | None = None,
    mu0: float | None = None,
    kappa0: float | None = None,
) -> np.ndarray:
    """Normal-Inverse-Gamma posterior mean draws from sample size, mean, and centered SS.

    Defaults to the location- and scale-invariant Jeffreys / reference prior
    ``p(mu, sigma^2) proportional to 1 / sigma^2`` (``kappa0 = 0``, ``alpha0 = -0.5``,
    ``beta0 = 0``), which yields the exact Student-t_{n - 1}(mean, s / sqrt(n)) marginal
    posterior for ``n >= 2`` without shrinking toward any prior origin.

    ``mean``, ``ss``, and ``beta0`` may be arrays that broadcast against ``num_samples`` (e.g.
    shape ``(sims, 1)`` with ``num_samples=(sims, draws)``) to draw many posteriors at once.
    """
    resolved_kappa0 = _NIG_REF_KAPPA0 if kappa0 is None else kappa0
    if resolved_kappa0 < 0.0:
        raise ValueError("kappa0 must be >= 0")
    resolved_alpha0 = _NIG_REF_ALPHA0 if alpha0 is None else alpha0
    resolved_beta0: float | np.ndarray = _NIG_REF_BETA0 if beta0 is None else np.maximum(beta0, 0.0)
    kappa_n = resolved_kappa0 + n
    if kappa_n <= 0.0:
        raise ValueError("Normal-Inverse-Gamma posterior requires kappa0 + n > 0")
    alpha_n = resolved_alpha0 + 0.5 * n
    if alpha_n <= 0.0:
        raise ValueError(
            "Normal-Inverse-Gamma posterior requires alpha0 + n / 2 > 0 "
            "(n >= 2 under the reference prior)"
        )
    if resolved_kappa0 == 0.0:
        # Reference-prior limit (kappa0 = 0): mu_n = mean and no (mean - mu0)^2 term, so
        # extreme magnitudes cannot trigger 0.0 * inf = NaN and inference is strictly
        # location-invariant.
        mu_n: float | np.ndarray = mean
        beta_n = resolved_beta0 + 0.5 * np.maximum(ss, 0.0)
    else:
        resolved_mu0 = 0.0 if mu0 is None else mu0
        mu_n = (resolved_kappa0 * resolved_mu0 + n * mean) / kappa_n
        beta_n = (
            resolved_beta0
            + 0.5 * np.maximum(ss, 0.0)
            + ((resolved_kappa0 * n) / (2.0 * kappa_n)) * ((mean - resolved_mu0) ** 2)
        )

    # sd of the mean = sqrt(beta_n / kappa_n) / sqrt(max(gamma, 1e-18)), in one buffer.
    # Splitting the square root avoids overflow at extreme magnitudes and keeps zero-variance
    # arms unit-invariant (no absolute floor in data units).
    scale_base = np.sqrt(np.maximum(beta_n / kappa_n, 0.0))
    sd = rng.gamma(shape=alpha_n, scale=1.0, size=num_samples)
    shape = np.broadcast_shapes(np.shape(sd), np.shape(scale_base), np.shape(mu_n))
    if np.shape(sd) != shape:  # moments wider than num_samples: own a full-size buffer
        sd = np.broadcast_to(sd, shape).astype(float)
    np.clip(sd, 1e-18, None, out=sd)
    np.sqrt(sd, out=sd)
    np.divide(scale_base, sd, out=sd)
    return rng.normal(mu_n, sd)

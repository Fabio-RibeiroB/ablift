"""Frequentist and sequential (mSPRT) comparisons, corrections, and test primitives."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from statistics import NormalDist
from typing import TYPE_CHECKING

from .comparison import (
    _EPS,
    _comparison,
    _ratio_mean_and_var,
    _relative_interval,
    _unadjusted_control_mean,
)
from .models import AnalysisInput, ComparisonResult, SrmResult, VariantInput
from .parsing import effective_correction, resolve_expected_proportions
from .stats import (
    CupedArm,
    adjust_p_values,
    arpu_mean_and_var,
    check_count_magnitude,
    chi2_survival,
    default_sequential_tau,
    default_sequential_tau_is_degenerate,
    delta_ratio_z_test,
    e_bh_adjusted_p_values,
    e_value_threshold,
    fieller_interval,
    mean_and_var_from_aggregates,
    normal_two_sided_p,
    quantile_and_variance,
    welch_fieller_df,
)

if TYPE_CHECKING:
    from .state import TauPins


# An SRM check fails below this p-value.
SRM_THRESHOLD = 0.001


def stratum_srm_threshold(n_strata: int) -> float:
    """The SRM p-value cutoff for each of ``n_strata`` strata: ``SRM_THRESHOLD / n_strata``.

    Any failing stratum gates the recommendation and ``--aa``, so the gate is one test of
    "no stratum is mismatched" across the whole family. Bonferroni keeps the chance that a
    correctly split experiment trips it near ``SRM_THRESHOLD`` for any number of strata (at or
    below it where the chi-square p-values are exact; small strata on an unequal split run
    above it), where an uncorrected cutoff gives ``1 - (1 - SRM_THRESHOLD) ** n_strata``.
    """
    return SRM_THRESHOLD / max(n_strata, 1)


def _format_p_and_cutoff(p_value: float, threshold: float) -> tuple[str, str]:
    """Both to 3 significant digits, or as many more as it takes to tell them apart."""
    p_text, cutoff_text = f"{p_value:.3g}", f"{threshold:.3g}"
    digits = 3
    while p_text == cutoff_text and p_value != threshold and digits < 17:
        digits += 1
        p_text, cutoff_text = f"{p_value:.{digits}g}", f"{threshold:.{digits}g}"
    return p_text, cutoff_text


def evaluate_srm(
    variants: list[VariantInput],
    expected_split: list[float] | dict[str, float] | None = None,
    *,
    n_strata: int = 1,
) -> SrmResult:
    """Chi-square SRM check of ``variants`` against the expected split.

    ``n_strata`` is the number of strata this check is one of (1 for the pooled check); it
    sets the cutoff to ``stratum_srm_threshold(n_strata)``.
    """
    for variant in variants:
        check_count_magnitude(variant.visitors, f"visitors for {variant.name}")
    proportions = resolve_expected_proportions(variants, expected_split)
    observed = [v.visitors for v in variants]
    total = float(sum(observed))
    expected = [total * p for p in proportions]
    chi2 = 0.0
    for obs, exp in zip(observed, expected, strict=True):
        if exp > 0:
            chi2 += ((obs - exp) ** 2) / exp
    p_value = chi2_survival(chi2, max(len(observed) - 1, 1))  # already in [0, 1]
    threshold = stratum_srm_threshold(n_strata)
    passed = p_value >= threshold
    p_text, cutoff_text = _format_p_and_cutoff(p_value, threshold)
    cutoff = (
        f"{cutoff_text}, the SRM threshold"
        if n_strata <= 1
        else f"{cutoff_text}, the SRM threshold for each of {n_strata} strata "
        f"({SRM_THRESHOLD:.3g} / {n_strata})"
    )
    return SrmResult(
        passed=passed,
        p_value=p_value,
        observed=observed,
        expected=expected,
        expected_proportions=proportions,
        reason=(
            f"No strong SRM evidence: p = {p_text} >= {cutoff}."
            if passed
            else f"Potential sample ratio mismatch: p = {p_text} < {cutoff}."
        ),
    )


# (metric, control mean, treatment mean, se) -> the mSPRT tau used when none is given.
DefaultTau = Callable[[str, float, float, float], float]


def msprt_statistic(delta_hat: float, se: float, tau: float) -> float:
    """mSPRT likelihood ratio statistic (Johari et al. 2017).

    Reject H0 when this exceeds 1/alpha.
    tau is the prior standard deviation on the effect size (mixing parameter).
    """
    if math.isnan(delta_hat):
        return math.nan
    if se <= 0 or tau <= 0:
        return 1.0
    # sqrt(v / (v + t2)) * exp(d^2 t2 / (2 v (v + t2))) with v = se^2 and t2 = tau^2 is
    # (se / h) * exp(a^2 / 2) with h = sqrt(v + t2) and a = (|d| / se) (tau / h). Ratios rather
    # than squares, so nothing overflows or underflows at extreme scales, and no logs, whose
    # rounding exp would amplify.
    h = math.hypot(se, tau)
    a = (abs(delta_hat) / se) * (tau / h)
    if not math.isfinite(a):
        # |d| / se overflowed: in logs, a is either beyond the cap or a product of extremes.
        log_a = math.log(abs(delta_hat)) + math.log(tau) - math.log(se) - math.log(h)
        a = math.exp(min(log_a, _MAX_EXPONENT))
    exponent = 0.5 * a * a
    shrink = se / h
    if exponent < _MAX_EXPONENT and shrink >= sys.float_info.min:
        return shrink * math.exp(exponent)
    # The exponent is past the cap or shrink has underflowed: cap the whole log, since a tiny
    # shrink can pull a huge exponent back below the cap.
    return math.exp(min(math.log(se) - math.log(h) + exponent, _MAX_EXPONENT))


# exp(700) is close to the largest double; the log of the mSPRT statistic is capped there.
_MAX_EXPONENT = 700.0


def always_valid_ci_margin(se: float, tau: float, alpha: float) -> float:
    """Half-width of always-valid confidence interval (Johari et al. 2017)."""
    if se <= 0 or tau <= 0:
        return float("inf")
    # se * sqrt((1 + rho2) / rho2 * 2 log(sqrt(1 + rho2) / alpha)) with rho2 = tau^2 / se^2,
    # written with h = sqrt(se^2 + tau^2) so that no square overflows or underflows.
    h = math.hypot(se, tau)
    inner = h / se / alpha
    log_inner = (
        math.log(inner) if math.isfinite(inner) else math.log(h) - math.log(se) - math.log(alpha)
    )
    if log_inner <= 0.0:
        return float("inf")
    return se * (h / tau) * math.sqrt(2.0 * log_inner)


def per_comparison_alpha(alpha: float, n_comparisons: int) -> float:
    """Bonferroni-adjusted alpha so the family-wise error rate stays at ``alpha``."""
    return alpha / max(n_comparisons, 1)


def interval_alpha(alpha: float, n_comparisons: int, correction: str) -> float:
    """Per-comparison alpha of the confidence intervals.

    Holm and the FDR procedures have no matching per-comparison interval, so they keep the
    simultaneous Bonferroni intervals: still valid, though a comparison those procedures call
    significant can have an interval that touches zero. ``none`` gives unadjusted intervals.
    """
    return alpha if correction == "none" else per_comparison_alpha(alpha, n_comparisons)


def _frequentist_comparisons(
    inp: AnalysisInput,
    control: VariantInput,
    treatments: list[VariantInput],
    cuped_arms: dict[str, CupedArm] | None = None,
    *,
    sequential_taus: TauPins | None = None,
    default_tau: DefaultTau = default_sequential_tau,
    critical_values: dict[str, float] | None = None,
) -> list[ComparisonResult]:
    """Multiplicity-adjusted comparisons of each treatment with the control.

    ``sequential_taus`` holds each treatment's mSPRT tau pinned at earlier looks (used unless
    ``sequential_tau`` is set) and records the tau this look used, and whether to pin it.

    ``group-sequential`` computes each look's z-statistic with the sequential standard error
    and the repeated confidence interval ``diff +/- c * se``, with ``c`` the treatment's
    boundary in ``critical_values`` (Jennison & Turnbull
    2000, chapter 9); its p-values and verdicts come from ``GroupSequentialHistory.decide``.

    ``sequential`` runs the always-valid mSPRT (Johari et al. 2017). ``fixed`` runs a
    two-proportion z-test (Fisher's exact test for sparse tables) with Newcombe intervals
    for conversion rates, a Delta-method z-test for ratios, a z-test on order-statistic
    standard errors for quantiles (``fixed`` only), and Welch's t-test for ARPU and every
    CUPED-adjusted metric.
    """
    metric = inp.primary_metric
    correction = effective_correction(inp)
    alpha_adj = interval_alpha(inp.alpha, len(treatments), correction)
    z_crit = NormalDist().inv_cdf(1.0 - alpha_adj / 2.0)

    def moments(v: VariantInput) -> tuple[float, float, int]:
        """Mean, per-unit sample variance (for a ratio or quantile, the estimator's variance)
        and n."""
        if cuped_arms is not None:
            arm = cuped_arms[v.name]
            return arm.mean, arm.var, arm.n
        if metric == "ratio":
            return *_ratio_mean_and_var(v), v.visitors
        if metric == "quantile":
            assert inp.quantile is not None
            label = f"Variant {v.name!r}"
            return *quantile_and_variance(v.values, inp.quantile, label=label), v.visitors
        if metric == "arpu":
            return *arpu_mean_and_var(v), v.visitors
        return v.conversions / v.visitors, 0.0, v.visitors

    c_mean, c_var, c_n = moments(control)
    # For the relative interval: the variance of the control mean inside the difference, that
    # of the unadjusted control mean it is divided by, and their covariance, so that
    # Cov(diff, control) = -c_cov. They coincide without CUPED. With it, each arm's adjusted mean
    # is (Y_bar_k - theta_k' X_bar_k) + theta_k' X_bar_pool. The control's first part has
    # variance resid_var, and Y_bar_c = that part + theta_c' X_bar_c with Var(theta_c' X_bar_c)
    # = theta_x_se^2, so c_cov = (resid_var + denom_var - theta_x_se^2) / 2 with no assumption
    # about how the residual relates to the covariate within the control. The pooled mean adds
    # (theta_t - theta_c)' Cov(X_bar_pool, Y_bar_c), the treatment's control_cov. Of the
    # slope-spread variance the treatment's var carries, its control_spread comes from the
    # control's rows: split by arm, the control part of D - r * Y_bar_c is then a variance,
    # which Welch's degrees of freedom need.
    if cuped_arms is None:
        if metric == "conversion_rate":
            c_mean_var = _agresti_caffo_var(control.conversions, c_n)
        else:
            # A ratio's or a quantile's variance is already that of its estimate.
            c_mean_var = c_var if metric in {"ratio", "quantile"} else c_var / c_n
        denom_var = c_cov = c_mean_var
    else:
        c_mean_var = c_var / c_n
        if metric == "conversion_rate":
            y_sum = float(control.conversions)
            y_var = mean_and_var_from_aggregates(c_n, y_sum, y_sum)[1]
        else:
            y_var = arpu_mean_and_var(control)[1]
        denom_var = y_var / c_n
        arm = cuped_arms[control.name]
        # The identity needs the residual variance before the degrees-of-freedom correction.
        resid_var = c_mean_var / arm.var_scale
        c_cov = (resid_var + denom_var - arm.theta_x_se**2) / 2.0
    # A quantile is the control's estimate itself, with no unadjusted mean behind it.
    c_den = c_mean if metric == "quantile" else _unadjusted_control_mean(control, metric)
    c_den_se = math.sqrt(denom_var)
    # Compared as standard deviations: squares of these variances can underflow.
    if cuped_arms is not None and abs(c_cov) > (
        math.sqrt(resid_var) * math.sqrt(denom_var) * (1.0 + 1e-6) + 1e-9 * denom_var
    ):
        # Sample moments always give |c_cov| <= sqrt(resid_var * denom_var), up to rounding;
        # these do not, so there is no consistent interval: treat the control as unbounded.
        c_den_se = math.inf
    out: list[ComparisonResult] = []
    untested: dict[str, str] = {}
    for treatment in treatments:
        t_mean, t_var, t_n = moments(treatment)
        diff = t_mean - c_mean
        # Below 2 units an ARPU arm has no variance estimate, so no test (issue #243).
        no_variance = cuped_arms is None and metric == "arpu" and (c_n < 2 or t_n < 2)
        if no_variance:
            untested[treatment.name] = _no_variance_reason(control, treatment)
        cov, c_spread = -c_cov, 0.0
        if cuped_arms is not None:
            cov += cuped_arms[treatment.name].control_cov
            c_spread = cuped_arms[treatment.name].control_spread

        if inp.method in {"sequential", "group-sequential"}:
            exact = False
            if cuped_arms is None and metric == "conversion_rate":
                se = sequential_conversion_se(control.conversions, c_n, treatment.conversions, t_n)
            elif no_variance:
                # No p-value; se=0 gives e = 1, "no evidence", for the correction family and
                # the --state ledger.
                se = 0.0
            else:
                # The variance of the difference (a ratio's variance is already per estimator).
                var = (
                    c_var + t_var
                    if cuped_arms is None and metric == "ratio"
                    else (c_var / c_n + t_var / t_n)
                )
                # No absolute floor, so the verdict does not depend on the unit (issue #81).
                # Variance that survived the zero-variance rules is real, and at large n it can
                # be far below the rounding bound on the means, so it is used as it is. With
                # zero variance in both arms the rounding term makes any difference beyond
                # rounding error decisive, and a rounding-sized difference no evidence at all.
                # se is 0 only when both means are 0 too (or below the smallest double): no
                # evidence, and an interval collapsed onto the difference and 0.
                se = math.sqrt(var) if var > 0.0 else _mean_rounding_error(c_n, c_mean, t_n, t_mean)
                exact = se == 0.0
            if inp.method == "group-sequential":
                if critical_values is None:
                    raise ValueError("A group-sequential comparison needs its look's boundary.")
                out.append(
                    _group_sequential_comparison(
                        control,
                        treatment,
                        metric,
                        c_mean,
                        t_mean,
                        se,
                        exact,
                        critical_values[treatment.name],
                        no_variance,
                    )
                )
                continue
            pinned = sequential_taus.pinned(treatment.name) if sequential_taus is not None else None
            own_default = default_tau(metric, c_mean, t_mean, se)
            if inp.sequential_tau is not None:
                tau = inp.sequential_tau
            elif pinned is not None:
                tau = pinned
            else:
                tau = own_default
            if sequential_taus is not None:
                # A default from data with no signal yet is recomputed at the next look.
                pinnable = _default_tau_is_pinnable(metric, control, treatment, c_mean, t_mean)
                sequential_taus.use(
                    treatment.name,
                    tau,
                    pin=inp.sequential_tau is not None or pinned is not None or pinnable,
                    explicit=inp.sequential_tau is not None,
                    default=own_default if pinnable else None,
                )
            e_val = msprt_statistic(diff, se, tau)
            margin = always_valid_ci_margin(se, tau, alpha_adj)
            diff_lo = diff_hi = diff
            if exact:
                margin, diff_lo, diff_hi = 0.0, min(diff, 0.0), max(diff, 0.0)
            # An infinite margin means the variance could not be estimated; report no interval
            # rather than +/-inf, which is not valid JSON.
            finite = math.isfinite(margin)
            ci_low = float(diff_lo - margin) if finite else None
            ci_high = float(diff_hi + margin) if finite else None
            # Fieller with the confidence-sequence radius is anytime-valid (docs/methods.md). An
            # exact difference (se = 0) has no radius to scale, so only a known control is used.
            q_seq = margin / se if se > 0.0 else math.inf
            rel_low, rel_high = _relative_interval(
                control,
                metric,
                (ci_low, ci_high),
                c_den,
                denom_var,
                fieller_interval(diff, c_den, se, c_den_se, cov, q_seq),
            )
            out.append(
                _comparison(
                    control,
                    treatment,
                    metric,
                    c_mean,
                    t_mean,
                    # Always-valid p-value; _apply_correction adjusts it and sets the verdict.
                    raw_p_value=None
                    if no_variance
                    else (min(1.0, 1.0 / e_val) if e_val > 0 else 1.0),
                    e_value=float(e_val),
                    ci_low=ci_low,
                    ci_high=ci_high,
                    relative_ci_low=rel_low,
                    relative_ci_high=rel_high,
                    sequential_tau=float(tau),
                )
            )
            continue

        df: float | None = None
        ci: tuple[float, float] | None
        if cuped_arms is None and metric == "conversion_rate":
            counts = (control.conversions, c_n, treatment.conversions, t_n)
            stat: float | None
            if _is_sparse_table(control, treatment):
                raw_p, stat = fisher_exact_p_value(*counts), None
            else:
                raw_p, stat, _ = two_proportion_test(*counts)
            ci = newcombe_diff_ci(*counts, z_crit)
            t_part = _agresti_caffo_var(treatment.conversions, t_n)
        elif cuped_arms is None and metric in {"ratio", "quantile"}:
            # Both are asymptotically normal estimators with a variance per estimate.
            raw_p, stat, se = delta_ratio_z_test(c_mean, c_var, t_mean, t_var)
            ci = (diff, diff) if se <= 0.0 else (diff - z_crit * se, diff + z_crit * se)
            t_part = t_var
        else:
            raw_p, stat, df, se = welch_t_test_from_moments(c_n, c_mean, c_var, t_n, t_mean, t_var)
            t_part = t_var / t_n
            if df is None:
                ci = None
            elif se <= 0.0:
                # Zero variance in both arms. When the means agree to within rounding (p = 1)
                # the interval spans 0 and the rounding difference, so it agrees with "not
                # significant".
                ci = (min(diff, 0.0), max(diff, 0.0)) if raw_p == 1.0 else (diff, diff)
            else:
                t_crit = student_t_ppf(1.0 - alpha_adj / 2.0, df)
                ci = (diff - t_crit * se, diff + t_crit * se)
        rel_q = z_crit
        if df is not None:
            # Welch's df changes with the candidate ratio. Its smallest value over all ratios
            # gives an interval holding every ratio a Welch test at its own df would accept.
            # The pooled S_x behind t_part and the control's own behind c_spread can differ.
            rel_df = welch_fieller_df(
                max(t_part - c_spread, 0.0), t_n - 1, c_mean_var + c_spread, c_n - 1, denom_var, cov
            )
            rel_q = student_t_ppf(1.0 - alpha_adj / 2.0, rel_df)
        if cuped_arms is None and metric == "conversion_rate" and control.conversions > 0:
            # The score test of the ratio stays within [0, inf), and at a ratio of 1 it is the
            # pooled z-test above, so the interval excludes 0 exactly when that test rejects.
            ratio = risk_ratio_score_interval(control, treatment, z_crit)
            rel: tuple[float, float] | None = (ratio[0] - 1.0, ratio[1] - 1.0)
        else:
            rel = fieller_interval(
                diff, c_den, math.sqrt(t_part + c_mean_var), c_den_se, cov, rel_q
            )
        rel_low, rel_high = _relative_interval(
            control, metric, ci or (None, None), c_den, denom_var, rel
        )
        out.append(
            _comparison(
                control,
                treatment,
                metric,
                c_mean,
                t_mean,
                raw_p_value=float(raw_p) if raw_p is not None else None,
                test_statistic=float(stat) if stat is not None else None,
                degrees_of_freedom=float(df) if df is not None else None,
                ci_low=float(ci[0]) if ci is not None else None,
                ci_high=float(ci[1]) if ci is not None else None,
                relative_ci_low=rel_low,
                relative_ci_high=rel_high,
                quantile=inp.quantile if metric == "quantile" else None,
            )
        )
    for comp in out:
        comp.null_reason = untested.get(comp.treatment)
    if inp.method != "group-sequential":
        _apply_correction(out, correction, inp.alpha, sequential=inp.method == "sequential")
    return out


def _no_variance_reason(control: VariantInput, treatment: VariantInput) -> str:
    """``null_reason`` for an ARPU comparison with an arm under 2 visitors (issue #243)."""
    names = [repr(v.name) for v in (control, treatment) if v.visitors < 2]
    subject = f"arm {names[0]} has" if len(names) == 1 else f"arms {' and '.join(names)} have"
    return (
        f"{subject} fewer than 2 visitors, so ARPU variance cannot be estimated and the "
        "comparison is not tested (insufficient_arpu_variance)"
    )


def _group_sequential_comparison(
    control: VariantInput,
    treatment: VariantInput,
    metric: str,
    c_mean: float,
    t_mean: float,
    se: float,
    exact: bool,
    critical: float,
    no_variance: bool,
) -> ComparisonResult:
    """This look's z-statistic and repeated confidence interval; no verdict yet.

    With no variance (``se`` 0) there is no evidence (z = 0), and an interval only when the
    difference is known exactly, as in the mSPRT. With no variance estimate at all
    (``no_variance``) there is no z-statistic, so no p-value follows.
    """
    diff = t_mean - c_mean
    z = diff / se if se > 0.0 else 0.0
    if exact:
        ci: tuple[float, float] | None = (min(diff, 0.0), max(diff, 0.0))
    elif se > 0.0 and math.isfinite(critical):
        ci = (diff - critical * se, diff + critical * se)
    else:
        ci = None
    return _comparison(
        control,
        treatment,
        metric,
        c_mean,
        t_mean,
        test_statistic=None if no_variance else float(z),
        ci_low=float(ci[0]) if ci is not None else None,
        ci_high=float(ci[1]) if ci is not None else None,
    )


def _apply_correction(
    comparisons: list[ComparisonResult], correction: str, alpha: float, *, sequential: bool
) -> None:
    """Set each comparison's adjusted ``p_value`` and its ``significant`` verdict.

    A comparison with no ``raw_p_value`` (no variance estimate) keeps a null ``p_value`` and
    verdict; it stays in the family as p = 1 (e = 1), so the others' adjustment is unchanged.
    Fixed-horizon comparisons are significant when ``p_value <= alpha``. Sequential ones are
    decided on the e-values: ``e_threshold`` is the cut-off the procedure applied and
    ``significant`` is exactly ``e_value >= e_threshold`` (see ``e_value_threshold``), so an
    exact tie such as ``e = m/alpha`` is never lost to rounding in ``1/e``. Their ``p_value``
    agrees with ``p_value <= alpha`` except, at such a tie, in the last floating-point digit.
    """
    m = len(comparisons)
    if sequential:
        e_values = [c.e_value if c.e_value is not None else 1.0 for c in comparisons]
        threshold = e_value_threshold(e_values, alpha, correction)
        if correction in {"none", "bonferroni"}:
            # The arithmetic of the Bonferroni-only releases, so default output is unchanged
            # to the last bit.
            alpha_adj = alpha if correction == "none" else per_comparison_alpha(alpha, m)
            adjusted = [min(1.0, (alpha / alpha_adj) / e) if e > 0 else 1.0 for e in e_values]
        elif correction == "holm":
            adjusted = adjust_p_values(raw_p_values(comparisons), "holm")
        else:  # bh and ebh coincide on the always-valid p-values min(1, 1/e)
            adjusted = e_bh_adjusted_p_values(e_values)
        for comp, e, p in zip(comparisons, e_values, adjusted, strict=True):
            comp.e_threshold = float(threshold)
            if comp.raw_p_value is not None:
                comp.p_value = float(p)
                comp.significant = bool(e >= threshold)
        return
    for comp, p in zip(
        comparisons, adjust_p_values(raw_p_values(comparisons), correction), strict=True
    ):
        if comp.raw_p_value is not None:
            comp.p_value = float(p)
            comp.significant = bool(p <= alpha)


def _decide_on_e_values(
    comparisons: list[ComparisonResult],
    e_values: dict[str, float],
    correction: str,
    alpha: float,
) -> None:
    """Re-decide sequential comparisons on ``e_values`` (e.g. running maxima), by treatment.

    ``raw_p_value``, ``p_value``, ``e_threshold`` and ``significant`` follow ``e_values``; the
    always-valid p-value of Johari et al. (2017) is itself the running minimum of ``1/e``.
    ``e_value`` stays this look's statistic.
    """
    current = [c.e_value for c in comparisons]
    for comp in comparisons:
        if comp.raw_p_value is None:
            continue  # no variance estimate, so no p-value at any look (issue #243)
        e = e_values[comp.treatment]
        comp.e_value = e
        comp.raw_p_value = min(1.0, 1.0 / e) if e > 0 else 1.0
    _apply_correction(comparisons, correction, alpha, sequential=True)
    for comp, e in zip(comparisons, current, strict=True):
        comp.e_value = e


def raw_p_values(comparisons: list[ComparisonResult]) -> list[float]:
    return [c.raw_p_value if c.raw_p_value is not None else 1.0 for c in comparisons]


def _agresti_caffo_var(x: int, n: int) -> float:
    """Variance of one arm's conversion rate with a success and a failure added."""
    p = (x + 1) / (n + 2)
    return p * (1 - p) / (n + 2)


def adjusted_difference_se(x1: int, n1: int, x2: int, n2: int) -> float:
    """Agresti-Caffo standard error for a difference in proportions.

    Adds one success and one failure to each arm before estimating the variance, so arms
    with 0% or 100% conversion (common at tiny sample sizes) never yield a zero standard
    error. For realistic sample sizes it is indistinguishable from the unpooled SE.
    """
    return math.sqrt(_agresti_caffo_var(x1, n1) + _agresti_caffo_var(x2, n2))


def sequential_conversion_se(x1: int, n1: int, x2: int, n2: int) -> float:
    """Standard error for a sequential (mSPRT) difference in proportions.

    Takes the larger of the Laplace-smoothed pooled null SE and the unpooled Agresti-Caffo SE:

    - Under H0 with an uneven traffic split and rare events, early looks often have 0 or 1
      events in the smaller arm, collapsing its unpooled variance estimate and inflating
      Type I error (issue #119). The pooled null SE prevents that collapse.
    - When the smaller arm spikes high (right-skewness under H0 at extreme splits, or a real
      lift under H1 where the smaller arm has the higher rate), the pooled SE is dominated by
      the larger arm and understates the true variance, breaking always-valid CI coverage
      under H1 and inflating Type I error at extreme splits. Taking the max with the unpooled
      SE prevents that underestimation too.
    """
    total = n1 + n2 + 2
    p_pool = (x1 + x2 + 1) / total
    q_pool = (n1 - x1 + n2 - x2 + 1) / total
    pooled_se = math.sqrt(p_pool * q_pool * (1.0 / n1 + 1.0 / n2))
    return max(pooled_se, adjusted_difference_se(x1, n1, x2, n2))


def two_proportion_test(x1: int, n1: int, x2: int, n2: int) -> tuple[float, float, float]:
    # Rates and their complements come from integer counts: 1 - x / n in floats cancels near
    # 100% conversion, and p2 - p1 cancels when both rates are close.
    n = n1 + n2
    var = ((x1 + x2) / n) * ((n - x1 - x2) / n) * (1 / n1 + 1 / n2)
    if var == 0.0:
        # Both arms at 0% or both at 100%: identical rates, no evidence of a difference.
        return 1.0, 0.0, 0.0
    se = math.sqrt(var)

    z = ((x2 * n1 - x1 * n2) / (n1 * n2)) / se
    p_value = normal_two_sided_p(z)

    unpooled_se = math.sqrt((x1 / n1) * ((n1 - x1) / n1) / n1 + (x2 / n2) * ((n2 - x2) / n2) / n2)

    return p_value, z, unpooled_se


def _mean_rounding_error(n1: int, mean1: float, n2: int, mean2: float) -> float:
    """Bound on the rounding error of ``mean2 - mean1`` when each mean is ``sum / n``.

    Two arms where every user spent the same amount can have means a few ulps apart
    (999 x 0.70 vs 1000 x 0.70); a difference this small is not a real difference.
    """
    return (n1 + n2) * _EPS * max(abs(mean1), abs(mean2))


def _betacf(x: float, a: float, b: float) -> float:
    """Continued fraction for the regularized incomplete beta function (Lentz's method)."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _softplus(r: float) -> float:
    """``log(1 + exp(r))`` without overflow for large ``r`` or underflow for very negative ``r``."""
    if r > 0.0:
        return r + math.log1p(math.exp(-r))
    return math.log1p(math.exp(r))


def _log_gamma_ratio_half(a: float) -> float:
    """``log(Gamma(a + 1/2) / Gamma(a))``, accurate to about 1e-15 for every ``a > 0``.

    Subtracting two ``lgamma`` values loses ``eps * lgamma(a)`` absolute accuracy, about 1e-8
    at ``a = 5e6``, so large ``a`` uses the difference of the two Stirling series instead.
    """
    if a < 100.0:
        return math.lgamma(a + 0.5) - math.lgamma(a)

    def stirling_tail(z: float) -> float:
        z2 = z * z
        return (1.0 / 12.0 - (1.0 / 360.0 - 1.0 / (1260.0 * z2)) / z2) / z

    return (
        a * math.log1p(0.5 / a)
        - 0.5
        + 0.5 * math.log(a)
        + stirling_tail(a + 0.5)
        - stirling_tail(a)
    )


# Above this many degrees of freedom the continued fraction loses accuracy (about 3e-11 relative
# at df = 1e6 and worse beyond), while Hill's expansion is accurate to about 1e-13.
_STUDENT_T_LARGE_DF = 1e5


def student_t_two_sided_p(t_stat: float, df: float) -> float:
    """Two-sided p-value ``P(|T| >= |t_stat|)`` for Student's t with ``df`` degrees of freedom.

    Finite with a relative accuracy of a few 1e-12 for any ``df > 0`` (including ``df < 1`` and
    ``df = inf``) and any ``t_stat``: it tends to 1 as ``t_stat -> 0`` and to 0 (underflowing
    to 0.0 below the smallest double) as ``|t_stat| -> inf``.
    """
    if math.isnan(t_stat) or math.isnan(df):
        return math.nan
    if df <= 0:
        return 1.0
    if math.isinf(t_stat):
        return 0.0
    t = abs(t_stat)
    if t == 0.0:
        return 1.0
    if math.isinf(df):
        return math.erfc(t / math.sqrt(2.0))
    # Squaring t overflows above 1e154 and underflows below 1e-154, so work with
    # r = log(t^2 / df) instead.
    r = 2.0 * math.log(t) - math.log(df)
    if df >= _STUDENT_T_LARGE_DF:
        # Hill (1970), CACM Algorithm 395: a normal deviate z with P(|T| >= t) = P(|Z| >= z).
        a = df - 0.5
        b = 48.0 * a * a
        y = a * _softplus(r)  # a * log(1 + t^2 / df)
        if y > 1e4:
            # z > 100, far past where erfc underflows to 0.0 (z > 38.5).
            return 0.0
        z = (
            ((((-0.4 * y - 3.3) * y - 24.0) * y - 85.5) / (0.8 * y * y + 100.0 + b) + y + 3.0) / b
            + 1.0
        ) * math.sqrt(y)
        return math.erfc(z / math.sqrt(2.0))

    # p = I_x(df/2, 1/2) with x = df / (df + t^2) and y = 1 - x. Forming x and y directly
    # rounds y to 1 for huge t and x to 1 for tiny t, so take their logs from r.
    log_x = -_softplus(r)
    log_y = -_softplus(-r)
    x = math.exp(log_x)
    y = math.exp(log_y)
    a = df / 2.0
    b = 0.5
    log_beta = 0.5 * math.log(math.pi) - _log_gamma_ratio_half(a)
    front = math.exp(a * log_x + b * log_y - log_beta)
    if x < (a + 1.0) / (a + b + 2.0):
        p = front * _betacf(x, a, b) / a
    else:
        p = 1.0 - front * _betacf(y, b, a) / b
    return min(1.0, max(0.0, p))


def student_t_ppf(q: float, df: float) -> float:
    """Quantile (inverse CDF) of Student's t distribution at probability ``q``."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"Probability q must be in (0, 1), got {q!r}.")
    if not df > 0.0:
        raise ValueError(f"Degrees of freedom df must be positive, got {df!r}.")
    if q == 0.5:
        return 0.0
    if q < 0.5:
        return -student_t_ppf(1.0 - q, df)
    if df > 1e7:
        return NormalDist().inv_cdf(q)
    if df == 1.0:
        return math.tan(math.pi * (q - 0.5))
    if df == 2.0:
        u = 2.0 * q - 1.0
        return math.sqrt(2.0 * u * u / (1.0 - u * u))

    target = 2.0 * (1.0 - q)
    z = NormalDist().inv_cdf(q)
    lo = max(0.0, z * 0.9)
    while student_t_two_sided_p(lo, df) < target:
        lo *= 0.5
    hi = max(z * 1.1, 1.0)
    while student_t_two_sided_p(hi, df) > target:
        hi *= 2.0

    log_norm = math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0) - 0.5 * math.log(df * math.pi)
    t_val = min(max(z, lo), hi)
    for _ in range(60):
        p = student_t_two_sided_p(t_val, df)
        err = p - target
        if err > 0.0:
            lo = t_val
        else:
            hi = t_val
        if abs(err) <= 1e-15 * max(target, 1e-15) or (hi - lo) <= 1e-14 * max(1.0, t_val):
            break
        log_pdf = log_norm - ((df + 1.0) / 2.0) * math.log1p((t_val * t_val) / df)
        deriv = -2.0 * math.exp(log_pdf)
        cand = t_val - err / deriv if deriv != 0.0 else 0.5 * (lo + hi)
        t_val = cand if lo < cand < hi else 0.5 * (lo + hi)
    return t_val


def welch_t_test_from_moments(
    n1: int,
    mean1: float,
    var1: float,
    n2: int,
    mean2: float,
    var2: float,
) -> tuple[float | None, float | None, float | None, float]:
    """Welch's two-sample t-test from sample sizes, means, and sample variances.

    Returns ``(raw_p_value, t_statistic, welch_satterthwaite_df, standard_error)``. With fewer
    than 2 units in an arm there is no variance estimate and so no test: the p-value is None.
    """
    diff = mean2 - mean1

    if n1 < 2 or n2 < 2:
        return None, None, None, 0.0

    v1 = var1 / n1
    v2 = var2 / n2
    v = v1 + v2
    if v <= 0.0:
        # Zero variance in both arms: every user in an arm has the same value, so the
        # difference in means is known exactly. It is certain (p = 0, interval collapsed to
        # the difference) unless the means agree to within rounding (p = 1).
        df = float(n1 + n2 - 2)
        if abs(diff) <= _mean_rounding_error(n1, mean1, n2, mean2):
            return 1.0, 0.0, df, 0.0
        return 0.0, None, df, 0.0

    se = math.sqrt(v)
    t_stat = diff / se
    # Welch-Satterthwaite df, (v1 + v2)^2 / (v1^2 / (n1 - 1) + v2^2 / (n2 - 1)), written in
    # shares of v so that squaring tiny variances cannot underflow to 0 / 0. The shares sum to
    # 1, so the denominator is at least 1 / (4 * (max(n1, n2) - 1)).
    w1 = v1 / v
    w2 = v2 / v
    df = 1.0 / ((w1 * w1) / (n1 - 1) + (w2 * w2) / (n2 - 1))
    raw_p = student_t_two_sided_p(t_stat, df)
    return raw_p, t_stat, df, se


def _wilson_interval(x: int, n: int, z: float) -> tuple[float, float]:
    p = x / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return center - half, center + half


def newcombe_diff_ci(x1: int, n1: int, x2: int, n2: int, z: float) -> tuple[float, float]:
    """Newcombe (1998) method 10 hybrid score interval for ``p2 - p1``.

    Unlike the Wald interval it stays non-degenerate at 0% or 100% and keeps near-nominal
    coverage for rare events; at large counts the two agree.
    """
    p1, p2 = x1 / n1, x2 / n2
    l1, u1 = _wilson_interval(x1, n1, z)
    l2, u2 = _wilson_interval(x2, n2, z)
    diff = p2 - p1
    return (
        diff - math.sqrt((p2 - l2) ** 2 + (u1 - p1) ** 2),
        diff + math.sqrt((u2 - p2) ** 2 + (p1 - l1) ** 2),
    )


def _risk_ratio_null(
    control: VariantInput, treatment: VariantInput, k: float
) -> tuple[float, float]:
    """The control and treatment rates on the boundary ``p_t = k * p_c`` that fit the data
    best: the constrained maximum likelihood estimate of Miettinen & Nurminen (1985)."""
    x_c, n_c, x_t, n_t = (
        control.conversions,
        control.visitors,
        treatment.conversions,
        treatment.visitors,
    )
    # p_c is the smaller root of a * p^2 + b * p + c with a = (n_c + n_t) * k, written as
    # 2c / (-b + sqrt(disc)) so it does not cancel when k is tiny. disc = b^2 - 4ac, expanded
    # into non-negative terms: subtracting cancels when both arms are near 100% at large n.
    b = -(n_t * k + x_t + n_c + x_c * k)
    c = x_t + x_c
    disc = ((n_t + x_c) * k - (n_c + x_t)) ** 2 + 4.0 * k * (n_c - x_c) * (n_t - x_t)
    p_c = 2.0 * c / (-b + math.sqrt(disc))
    return p_c, min(p_c * k, 1.0)


def risk_ratio_score_interval(
    control: VariantInput, treatment: VariantInput, z: float
) -> tuple[float, float]:
    """Koopman (1984) score interval for ``p_t / p_c``: the ratios ``k`` whose score test
    ``|p_t - k p_c| <= z * SE`` does not reject, with ``SE`` at the constrained rates of
    ``_risk_ratio_null``. It is statsmodels' ``confint_proportions_2indep(compare="ratio",
    method="score", correction=False)``. At ``k = 1`` those rates pool, so the test is the
    pooled two-proportion z-test. The lower bound is 0 when the treatment has no conversions.
    The control must have some.
    """
    p_c, p_t = control.conversions / control.visitors, treatment.conversions / treatment.visitors

    def score(log_k: float) -> float:  # decreasing in k
        k = math.exp(log_k)
        q_c, q_t = _risk_ratio_null(control, treatment, k)
        num = p_t - k * p_c
        var = q_t * (1.0 - q_t) / treatment.visitors + k * k * q_c * (1.0 - q_c) / control.visitors
        if var <= 0.0:
            return math.copysign(math.inf, num) if num else 0.0
        return num / math.sqrt(var)

    def solve(target: float) -> float:  # the k where score(log k) = target
        lo = hi = math.log(p_t / p_c) if p_t > 0.0 else 0.0
        step = 1.0
        while score(lo) < target:
            lo -= step
            step *= 2.0
        step = 1.0
        while score(hi) > target:
            hi += step
            step *= 2.0
        for _ in range(200):
            mid = (lo + hi) / 2.0
            if mid in (lo, hi):
                break
            lo, hi = (mid, hi) if score(mid) > target else (lo, mid)
        return math.exp((lo + hi) / 2.0)

    low = solve(z) if treatment.conversions > 0 else 0.0
    return low, solve(-z)


def fisher_exact_p_value(x1: int, n1: int, x2: int, n2: int) -> float:
    """Two-sided Fisher exact p-value for a 2x2 table, summing tables no likelier than observed."""
    successes = x1 + x2
    k_min, k_max = max(0, successes - n1), min(successes, n2)
    if k_min == k_max:
        return 1.0

    def log_prob(k: int) -> float:  # P(arm 2 has k successes | margins)
        return _log_hypergeom_pmf(k, n2, n1, successes)

    threshold = log_prob(x2) + 1e-7
    mode = _hypergeom_mode(n2, n1, successes)
    # The pmf rises to its mode and falls after it, so the tables no likelier than observed
    # are one tail on each side. Bisect for where each tail starts, then sum it outward: a
    # huge, imbalanced table can span 10^7 values of k.
    p = 0.0
    for start, stop, step in ((mode, k_min, -1), (mode + 1, k_max, 1)):
        if step * (stop - start) < 0 or log_prob(stop) > threshold:
            continue
        lo, hi = 0, step * (stop - start)  # steps from start to the first k in the tail
        while lo < hi:
            mid = (lo + hi) // 2
            if log_prob(start + step * mid) <= threshold:
                hi = mid
            else:
                lo = mid + 1
        p += _falling_tail_sum(log_prob, start + step * lo, stop, step)
    return min(1.0, p)


def fisher_one_sided_p_value(x1: int, n1: int, x2: int, n2: int, *, higher: bool) -> float:
    """One-sided Fisher exact p-value: P(arm 2 has at least (``higher``) or at most x2 successes).

    A tail that starts past the mode is summed outward; one that holds the mode is one minus
    the opposite tail, so neither walks the whole support.
    """
    successes = x1 + x2
    k_min, k_max = max(0, successes - n1), min(successes, n2)
    if k_min == k_max:
        return 1.0

    def log_prob(k: int) -> float:
        return _log_hypergeom_pmf(k, n2, n1, successes)

    mode = _hypergeom_mode(n2, n1, successes)
    step, end, other_end = (1, k_max, k_min) if higher else (-1, k_min, k_max)
    if step * (x2 - mode) >= 0:
        return min(1.0, _falling_tail_sum(log_prob, x2, end, step))
    if x2 == other_end:
        return 1.0
    other = _falling_tail_sum(log_prob, x2 - step, other_end, -step)
    return min(1.0, max(0.0, 1.0 - other))


# Past this many nats below a tail's first term, the rest of the tail is too small to change
# its sum: the pmf falls at least geometrically there, and e^-60 is about 1e-26.
_NEGLIGIBLE_LOG_TERM = 60.0


def _falling_tail_sum(log_prob: Callable[[int], float], start: int, stop: int, step: int) -> float:
    """Sum ``exp(log_prob(k))`` from ``start`` to ``stop`` where the pmf only falls, until the
    terms are negligible."""
    first = log_prob(start)
    total = 0.0
    for k in range(start, stop + step, step):
        lp = log_prob(k)
        total += math.exp(lp)
        if lp < first - _NEGLIGIBLE_LOG_TERM:
            break
    return total


def _hypergeom_mode(white: int, black: int, drawn: int) -> int:
    return (drawn + 1) * (white + 1) // (white + black + 2)


_LN_2PI = math.log(2.0 * math.pi)


def _log_hypergeom_pmf(k: int, white: int, black: int, drawn: int) -> float:
    """``log P(k white)`` drawing ``drawn`` balls from ``white`` white and ``black`` black.

    Loader's (2000) saddle-point form, as in R's ``dhyper``: it stays accurate to about 1e-14
    relative at 10^15 balls, where a difference of ``lgamma`` values loses ``eps * n log n``
    (several nats).
    """
    total = white + black
    p = drawn / total
    q = (total - drawn) / total
    return (
        _log_binom_pmf(k, white, p, q)
        + _log_binom_pmf(drawn - k, black, p, q)
        - _log_binom_pmf(drawn, total, p, q)
    )


def _log_binom_pmf(x: int, n: int, p: float, q: float) -> float:
    """``log P(X = x)`` for ``X ~ Binomial(n, p)`` and ``q = 1 - p`` (R's ``dbinom_raw``)."""
    if x == 0:
        if n == 0:
            return 0.0
        return -_bd0(n, n * q) - n * p if p < 0.1 else n * math.log(q)
    if x == n:
        return -_bd0(n, n * p) - n * q if q < 0.1 else n * math.log(p)
    lc = _stirlerr(n) - _stirlerr(x) - _stirlerr(n - x) - _bd0(x, n * p) - _bd0(n - x, n * q)
    return lc - 0.5 * (_LN_2PI + math.log(x) + math.log(n - x) - math.log(n))


def _stirlerr(n: int) -> float:
    """``log(n!) - log(sqrt(2 pi n) (n / e)^n)``, Stirling's formula's error, for ``n >= 1``."""
    if n <= 15:
        return math.lgamma(n + 1.0) - (n + 0.5) * math.log(n) + n - 0.5 * _LN_2PI
    nn = float(n) * n
    s0, s1, s2, s3, s4 = 1 / 12, 1 / 360, 1 / 1260, 1 / 1680, 1 / 1188
    if n > 500:
        return (s0 - s1 / nn) / n
    if n > 80:
        return (s0 - (s1 - s2 / nn) / nn) / n
    if n > 35:
        return (s0 - (s1 - (s2 - s3 / nn) / nn) / nn) / n
    return (s0 - (s1 - (s2 - (s3 - s4 / nn) / nn) / nn) / nn) / n


def _bd0(x: float, m: float) -> float:
    """``x log(x / m) + m - x``, by a series when ``x`` is near ``m`` to avoid cancellation."""
    if abs(x - m) < 0.1 * (x + m):
        v = (x - m) / (x + m)
        s = (x - m) * v
        ej = 2.0 * x * v
        j = 1
        while True:
            ej *= v * v
            s1 = s + ej / (2 * j + 1)
            if s1 == s:
                return s1
            s = s1
            j += 1
    return x * math.log(x / m) + m - x


def _default_tau_is_pinnable(
    metric: str, control: VariantInput, treatment: VariantInput, c_mean: float, t_mean: float
) -> bool:
    """Whether this look's default tau may be fixed for the later looks of a ``--state`` test.

    Not from data with no signal: both means 0, or a conversion tau at its floor
    (``default_sequential_tau_is_degenerate``). Nor from sparse conversions, where an expected
    2x2 cell is below 5 (``_is_sparse_table``, the rule that sends a fixed-horizon test to
    Fisher's exact test): one conversion in 2,000 visitors would otherwise pin a tau of 5e-5,
    blind to any realistic lift. Such a default is recomputed at each look until it can be
    pinned.
    """
    if default_sequential_tau_is_degenerate(metric, c_mean, t_mean):
        return False
    return metric != "conversion_rate" or not _is_sparse_table(control, treatment)


def _is_sparse_table(control: VariantInput, treatment: VariantInput) -> bool:
    """True when any expected 2x2 cell under the pooled null is below 5."""
    n1, n2 = control.visitors, treatment.visitors
    successes = control.conversions + treatment.conversions
    return min(n1, n2) * min(successes, n1 + n2 - successes) / (n1 + n2) < 5.0

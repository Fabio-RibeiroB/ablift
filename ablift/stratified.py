"""Stratified (subgroup) analysis and treatment-by-stratum interaction tests."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from .bayesian import _draw_bayesian_samples, _summarize_bayesian_draws
from .comparison import (
    _CONTROL_ZERO_ULPS,
    _EPS,
    _comparison,
    _control_mean_is_zero,
    _ratio_mean_and_var,
    _relative,
)
from .frequentist import (
    _apply_correction,
    _frequentist_comparisons,
    _mean_rounding_error,
    always_valid_ci_margin,
    evaluate_srm,
    interval_alpha,
    mean_and_var_from_aggregates,
    msprt_statistic,
    sequential_conversion_se,
    student_t_ppf,
    student_t_two_sided_p,
)
from .models import (
    AnalysisInput,
    BayesianArmSummary,
    ComparisonResult,
    DecisionPolicy,
    InteractionContrast,
    InteractionResult,
    StratifiedResult,
    StratumResult,
    VariantInput,
)
from .parsing import _ordered_stratum_variants, _split_arms, effective_correction
from .stats import (
    adjust_p_values,
    chi2_survival,
    default_sequential_tau,
    e_bh_adjusted_p_values,
    e_value_threshold,
    validate_ratio_aggregates,
)


def _stratum_arm_mean_var_n(variant: VariantInput, metric: str) -> tuple[float, float, int]:
    """Return ``(mean, var_of_mean, n)`` for a single arm within a stratum."""
    n = variant.visitors
    if metric == "conversion_rate":
        p = variant.conversions / n
        return p, p * (1.0 - p) / n, n
    if metric == "ratio":
        mean, var = _ratio_mean_and_var(variant)
        return mean, var, n
    mean, s2 = mean_and_var_from_aggregates(
        n, float(variant.revenue_sum or 0.0), float(variant.revenue_sum_squares or 0.0)
    )
    return mean, (s2 / n if n >= 2 else 0.0), n


def _combined_stratified_ratio_mean_and_var(
    weights: list[float],
    arm_by_stratum: list[VariantInput],
) -> tuple[float, float]:
    """Combined stratified ratio estimator and its bivariate Delta-method variance.

    With stratum weights ``w_s = N_s / N``:
        X_bar_strat = sum_s w_s * (numerator_sum_s / n_s)
        D_bar_strat = sum_s w_s * (denominator_sum_s / n_s)
        R_strat = X_bar_strat / D_bar_strat
        Var(R_strat) = (1 / D_bar_strat^2) * sum_s (w_s^2 / n_s) *
                       max(s^2_{X,s} - 2 R_strat s_{XD,s} + R_strat^2 s^2_{D,s}, 0)
    """
    x_bar_strat = 0.0
    d_bar_strat = 0.0
    stratum_covs: list[tuple[float, int, float, float, float]] = []
    for w_s, v in zip(weights, arm_by_stratum, strict=True):
        n = v.visitors
        num_sum = float(v.numerator_sum or 0.0)
        den_sum = float(v.denominator_sum or 0.0)
        x_bar_strat += w_s * (num_sum / n)
        d_bar_strat += w_s * (den_sum / n)
        if n <= 1:
            stratum_covs.append((w_s, n, 0.0, 0.0, 0.0))
        else:
            s_yy, s_xx, s_xy = validate_ratio_aggregates(
                n,
                num_sum,
                float(v.numerator_sum_squares or 0.0),
                den_sum,
                float(v.denominator_sum_squares or 0.0),
                float(v.numerator_denominator_sum or 0.0),
                label=f"Variant '{v.name}'",
            )
            dof = n - 1
            stratum_covs.append((w_s, n, s_yy / dof, s_xx / dof, s_xy / dof))
    r_strat = x_bar_strat / d_bar_strat
    var_strat = 0.0
    for w_s, n, s2_x, s2_d, s_xd in stratum_covs:
        spread = max(s2_x - 2.0 * r_strat * s_xd + (r_strat * r_strat) * s2_d, 0.0)
        var_strat += ((spread / d_bar_strat) / d_bar_strat) * ((w_s * w_s) / n)
    return float(r_strat), float(max(var_strat, 0.0))


def _stratified_control_is_zero(
    weights: list[float],
    stratum_controls: list[VariantInput],
    control_rate: float,
    metric: str,
) -> bool:
    if all(_control_mean_is_zero(c, metric) for c in stratum_controls):
        return True
    if control_rate == 0.0:
        return True
    if metric == "conversion_rate":
        return False
    weighted_bound = 0.0
    for w, c in zip(weights, stratum_controls, strict=True):
        n = c.visitors
        sum_sq = float(
            (c.numerator_sum_squares if metric == "ratio" else c.revenue_sum_squares) or 0.0
        )
        if sum_sq > 0.0:
            rms = math.sqrt(sum_sq) / math.sqrt(n)
            weighted_bound += w * min((n + _CONTROL_ZERO_ULPS) * _EPS, 0.5) * rms
    if metric == "ratio":
        x_bar_strat = sum(
            w * (float(c.numerator_sum or 0.0) / c.visitors)
            for w, c in zip(weights, stratum_controls, strict=True)
        )
        return abs(x_bar_strat) <= weighted_bound
    return abs(control_rate) <= weighted_bound


def _stratum_ratio_rounding_error(c: VariantInput, t: VariantInput) -> float:
    c_mean = float(c.numerator_sum or 0.0) / float(c.denominator_sum or 1.0)
    t_mean = float(t.numerator_sum or 0.0) / float(t.denominator_sum or 1.0)
    return _mean_rounding_error(c.visitors, c_mean, t.visitors, t_mean)


def _cochran_q_test(
    lifts: list[float],
    variances: list[float],
    alpha: float,
) -> tuple[float | None, int | None, float | None, bool | None]:
    """Fixed-horizon Cochran's Q heterogeneity test across S >= 2 strata."""
    if len(lifts) < 2 or any(v <= 0.0 or not math.isfinite(v) for v in variances):
        return None, None, None, None
    v_min = min(variances)
    rel_weights = [v_min / v for v in variances]
    weight_sum = sum(rel_weights)
    if weight_sum <= 0.0 or not math.isfinite(weight_sum):
        return None, None, None, None
    delta_iv = sum(u * d for u, d in zip(rel_weights, lifts, strict=True)) / weight_sum
    q_stat = sum(
        ((d - delta_iv) / math.sqrt(v)) ** 2 for d, v in zip(lifts, variances, strict=True)
    )
    df = len(lifts) - 1
    p_val = chi2_survival(q_stat, df)
    return float(q_stat), df, float(p_val), bool(p_val <= alpha)


def evaluate_stratified(inp: AnalysisInput) -> StratifiedResult:
    """Evaluate per-stratum inference, stratum-weighted overall effects, and interaction tests."""
    control, treatments = _split_arms(inp.variants)
    metric = inp.primary_metric
    correction = effective_correction(inp)
    primary_by_name = {v.name: v for v in inp.variants}
    n_strata = len(inp.strata)
    n_treatments = len(treatments)
    alpha_comp = interval_alpha(inp.alpha, n_treatments, correction)

    ordered_strata_variants: list[list[VariantInput]] = [
        _ordered_stratum_variants(inp.variants, stratum, primary_by_name) for stratum in inp.strata
    ]
    stratum_visitors = [sum(v.visitors for v in s_vars) for s_vars in ordered_strata_variants]
    total_visitors = sum(stratum_visitors)
    weights = [n_s / total_visitors for n_s in stratum_visitors]

    stratum_results: list[StratumResult] = []
    stratum_controls: list[VariantInput] = []
    stratum_treatments_list: list[list[VariantInput]] = []
    # Per-stratum arm moments: list over strata of (c_mean, c_var, c_n) and per-treatment list
    c_moments: list[tuple[float, float, int]] = []
    t_moments: list[list[tuple[float, float, int]]] = []
    # For Bayesian mode: weighted overall draws (non-ratio) and per-stratum lift draws
    overall_rates_bayes: list[float] = [0.0] * (1 + n_treatments)
    overall_draws_bayes: list[np.ndarray] | None = None
    stratum_lift_draws: list[list[np.ndarray]] = []

    bayesian_rngs: list[np.random.Generator] = []
    overall_ratio_rng: np.random.Generator | None = None
    if inp.method == "bayesian":
        n_seeds = n_strata + (1 if metric == "ratio" else 0)
        child_seeds = np.random.SeedSequence(inp.random_seed).spawn(n_seeds)
        bayesian_rngs = [np.random.default_rng(seed) for seed in child_seeds[:n_strata]]
        if metric == "ratio":
            overall_ratio_rng = np.random.default_rng(child_seeds[n_strata])

    risk_flags: list[str] = []
    any_stratum_srm_failed = False

    if (
        inp.method == "bayesian"
        and metric == "arpu"
        and any(v.visitors < 2 for s_vars in ordered_strata_variants for v in s_vars)
    ):
        risk_flags.append("insufficient_arpu_variance")

    for s_idx, (stratum, s_vars, n_s, w_s) in enumerate(
        zip(inp.strata, ordered_strata_variants, stratum_visitors, weights, strict=True)
    ):
        s_control, s_treatments = _split_arms(s_vars)
        stratum_controls.append(s_control)
        stratum_treatments_list.append(s_treatments)
        s_srm = evaluate_srm(s_vars, expected_split=inp.expected_split, n_strata=n_strata)
        if not s_srm.passed:
            any_stratum_srm_failed = True

        s_inp = AnalysisInput(
            experiment_name=f"{inp.experiment_name}:{stratum.name}",
            method=inp.method,
            variants=s_vars,
            primary_metric=metric,
            alpha=inp.alpha,
            sequential_tau=inp.sequential_tau,
            correction=inp.correction,
            decision_policy=DecisionPolicy(enabled=False, thresholds=None, source="none"),
            random_seed=inp.random_seed,
            samples=inp.samples,
            expected_split=inp.expected_split,
            priors=inp.priors,
            rope=inp.rope,
        )

        if inp.method == "bayesian":
            s_rates, s_draws, _ = _draw_bayesian_samples(
                s_inp, [s_control, *s_treatments], rng=bayesian_rngs[s_idx]
            )
            s_comparisons, s_bayes_arms = _summarize_bayesian_draws(
                s_vars,
                s_control,
                s_treatments,
                metric,
                s_rates,
                s_draws,
                alpha=inp.alpha,
                rope=inp.rope,
            )
            if metric != "ratio":
                if overall_draws_bayes is None:
                    overall_draws_bayes = [w_s * arr for arr in s_draws]
                else:
                    for arm_i, arr in enumerate(s_draws):
                        overall_draws_bayes[arm_i] += w_s * arr
                for arm_i, rate_val in enumerate(s_rates):
                    overall_rates_bayes[arm_i] += w_s * rate_val
            stratum_lift_draws.append([t_arr - s_draws[0] for t_arr in s_draws[1:]])
        else:
            s_comparisons = _frequentist_comparisons(s_inp, s_control, s_treatments)
            s_bayes_arms = None

        c_moments.append(_stratum_arm_mean_var_n(s_control, metric))
        t_moments.append([_stratum_arm_mean_var_n(t_arm, metric) for t_arm in s_treatments])

        stratum_results.append(
            StratumResult(
                name=stratum.name,
                weight=float(w_s),
                visitors=n_s,
                srm=s_srm,
                comparisons=s_comparisons,
                bayesian_arms=s_bayes_arms,
            )
        )

    if any_stratum_srm_failed:
        risk_flags.append("stratum_srm_detected")

    # 2. Stratum-weighted overall comparisons
    combined_ratio_ctrl: tuple[float, float] | None = None
    combined_ratio_trts: list[tuple[float, float]] = []
    if metric == "ratio":
        combined_ratio_ctrl = _combined_stratified_ratio_mean_and_var(weights, stratum_controls)
        combined_ratio_trts = [
            _combined_stratified_ratio_mean_and_var(
                weights, [st[t_idx] for st in stratum_treatments_list]
            )
            for t_idx in range(n_treatments)
        ]
        overall_control_rate = combined_ratio_ctrl[0]
    else:
        overall_control_rate = sum(w * cm[0] for w, cm in zip(weights, c_moments, strict=True))

    strat_ctrl_zero = _stratified_control_is_zero(
        weights, stratum_controls, overall_control_rate, metric
    )
    overall_bayesian_arms: list[BayesianArmSummary] | None = None
    overall_comparisons: list[ComparisonResult] = []

    if inp.method == "bayesian":
        if metric == "ratio":
            assert combined_ratio_ctrl is not None and overall_ratio_rng is not None
            arm_combined = [combined_ratio_ctrl, *combined_ratio_trts]
            overall_rates_for_bayes = [r for r, _ in arm_combined]
            overall_draws_for_bayes = [
                overall_ratio_rng.normal(r, math.sqrt(v), size=inp.samples)
                if v > 0.0
                else np.full(inp.samples, r, dtype=float)
                for r, v in arm_combined
            ]
        else:
            assert overall_draws_bayes is not None
            overall_rates_for_bayes = overall_rates_bayes
            overall_draws_for_bayes = overall_draws_bayes
        overall_comparisons, overall_bayesian_arms = _summarize_bayesian_draws(
            inp.variants,
            control,
            treatments,
            metric,
            overall_rates_for_bayes,
            overall_draws_for_bayes,
            alpha=inp.alpha,
            rope=inp.rope,
            use_rates_for_relative=True,
            control_is_zero=strat_ctrl_zero,
        )
    elif inp.method == "fixed":
        z_crit = NormalDist().inv_cdf(1.0 - alpha_comp / 2.0)
        for t_idx, treatment in enumerate(treatments):
            if metric == "ratio":
                assert combined_ratio_ctrl is not None
                t_rate, t_var = combined_ratio_trts[t_idx]
                v_strat = combined_ratio_ctrl[1] + t_var
            else:
                t_rate = sum(w * tm[t_idx][0] for w, tm in zip(weights, t_moments, strict=True))
                v_strat = sum(
                    (w * w) * (c_moments[s][1] + t_moments[s][t_idx][1])
                    for s, w in enumerate(weights)
                )
            diff = t_rate - overall_control_rate
            rel_lift = None if strat_ctrl_zero else _relative(diff, overall_control_rate)
            se_strat = math.sqrt(v_strat) if v_strat > 0.0 else 0.0
            df: float | None = None
            stat: float | None
            ci: tuple[float, float] | None
            if metric in {"conversion_rate", "ratio"}:
                if v_strat <= 0.0:
                    rounding_bound = (
                        0.0
                        if metric == "conversion_rate"
                        else _mean_rounding_error(
                            control.visitors, overall_control_rate, treatment.visitors, t_rate
                        )
                    )
                    if abs(diff) <= rounding_bound:
                        raw_p, stat, ci = 1.0, 0.0, (min(diff, 0.0), max(diff, 0.0))
                    else:
                        raw_p, stat, ci = 0.0, None, (diff, diff)
                else:
                    z_stat = diff / se_strat
                    raw_p = math.erfc(abs(z_stat) / math.sqrt(2.0))
                    stat = z_stat
                    ci = (diff - z_crit * se_strat, diff + z_crit * se_strat)
            else:
                has_insufficient_n = any(
                    c_moments[s][2] < 2 or t_moments[s][t_idx][2] < 2 for s in range(n_strata)
                )
                if has_insufficient_n:
                    raw_p, stat, df, ci = 1.0, None, None, None
                elif v_strat <= 0.0:
                    df = float(
                        sum(
                            (c_moments[s][2] - 1) + (t_moments[s][t_idx][2] - 1)
                            for s in range(n_strata)
                        )
                    )
                    rounding_bound = sum(
                        w
                        * _mean_rounding_error(
                            c_moments[s][2],
                            c_moments[s][0],
                            t_moments[s][t_idx][2],
                            t_moments[s][t_idx][0],
                        )
                        for s, w in enumerate(weights)
                    )
                    if abs(diff) <= rounding_bound:
                        raw_p, stat, ci = 1.0, 0.0, (min(diff, 0.0), max(diff, 0.0))
                    else:
                        raw_p, stat, ci = 0.0, None, (diff, diff)
                else:
                    t_stat = diff / se_strat
                    denom = 0.0
                    for s, w in enumerate(weights):
                        q_c = (w * w * c_moments[s][1]) / v_strat
                        q_t = (w * w * t_moments[s][t_idx][1]) / v_strat
                        denom += (q_c * q_c) / (c_moments[s][2] - 1) + (q_t * q_t) / (
                            t_moments[s][t_idx][2] - 1
                        )
                    df = 1.0 / denom
                    raw_p = student_t_two_sided_p(t_stat, df)
                    t_crit = student_t_ppf(1.0 - alpha_comp / 2.0, df)
                    stat = t_stat
                    ci = (diff - t_crit * se_strat, diff + t_crit * se_strat)
            overall_comparisons.append(
                _comparison(
                    control,
                    treatment,
                    metric,
                    overall_control_rate,
                    t_rate,
                    relative_lift=rel_lift,
                    # Pooled per-unit means would not match the stratum-weighted rates.
                    ratio_components=None,
                    raw_p_value=float(raw_p),
                    test_statistic=float(stat) if stat is not None else None,
                    degrees_of_freedom=float(df) if df is not None else None,
                    ci_low=float(ci[0]) if ci is not None else None,
                    ci_high=float(ci[1]) if ci is not None else None,
                )
            )
        _apply_correction(overall_comparisons, correction, inp.alpha, sequential=False)
    else:
        # Sequential stratum-weighted overall effect
        for t_idx, treatment in enumerate(treatments):
            if metric == "ratio":
                assert combined_ratio_ctrl is not None
                t_rate, t_var = combined_ratio_trts[t_idx]
            else:
                t_rate = sum(w * tm[t_idx][0] for w, tm in zip(weights, t_moments, strict=True))
                t_var = 0.0
            diff = t_rate - overall_control_rate
            rel_lift = None if strat_ctrl_zero else _relative(diff, overall_control_rate)
            exact = False
            if metric == "conversion_rate":
                se_sq = 0.0
                for s, w in enumerate(weights):
                    s_c = stratum_controls[s]
                    s_t = stratum_treatments_list[s][t_idx]
                    se_s = sequential_conversion_se(
                        s_c.conversions, s_c.visitors, s_t.conversions, s_t.visitors
                    )
                    se_sq += (w * se_s) ** 2
                se_strat = math.sqrt(se_sq)
            elif metric == "ratio":
                assert combined_ratio_ctrl is not None
                v_strat = combined_ratio_ctrl[1] + t_var
                if v_strat > 0.0:
                    se_strat = math.sqrt(v_strat)
                else:
                    se_strat = _mean_rounding_error(
                        control.visitors, overall_control_rate, treatment.visitors, t_rate
                    )
                    exact = se_strat == 0.0
            elif any(c_moments[s][2] < 2 or t_moments[s][t_idx][2] < 2 for s in range(n_strata)):
                se_strat = 0.0
            else:
                v_strat = sum(
                    (w * w) * (c_moments[s][1] + t_moments[s][t_idx][1])
                    for s, w in enumerate(weights)
                )
                if v_strat > 0.0:
                    se_strat = math.sqrt(v_strat)
                else:
                    se_strat = sum(
                        w
                        * _mean_rounding_error(
                            c_moments[s][2],
                            c_moments[s][0],
                            t_moments[s][t_idx][2],
                            t_moments[s][t_idx][0],
                        )
                        for s, w in enumerate(weights)
                    )
                    exact = se_strat == 0.0
            tau = (
                inp.sequential_tau
                if inp.sequential_tau is not None
                else default_sequential_tau(metric, overall_control_rate, t_rate, se_strat)
            )
            e_val = msprt_statistic(diff, se_strat, tau)
            margin = always_valid_ci_margin(se_strat, tau, alpha_comp)
            diff_lo = diff_hi = diff
            if exact:
                margin, diff_lo, diff_hi = 0.0, min(diff, 0.0), max(diff, 0.0)
            finite = math.isfinite(margin)
            overall_comparisons.append(
                _comparison(
                    control,
                    treatment,
                    metric,
                    overall_control_rate,
                    t_rate,
                    relative_lift=rel_lift,
                    # Pooled per-unit means would not match the stratum-weighted rates.
                    ratio_components=None,
                    raw_p_value=min(1.0, 1.0 / e_val) if e_val > 0 else 1.0,
                    e_value=float(e_val),
                    ci_low=float(diff_lo - margin) if finite else None,
                    ci_high=float(diff_hi + margin) if finite else None,
                    sequential_tau=float(tau),
                )
            )
        _apply_correction(overall_comparisons, correction, inp.alpha, sequential=True)

    # 3. Interaction tests & pairwise contrasts
    n_pairs = n_strata * (n_strata - 1) // 2
    alpha_pair = interval_alpha(alpha_comp, n_pairs, correction)
    interactions: list[InteractionResult] = []
    interaction_detected = False

    for t_idx, treatment in enumerate(treatments):
        lifts = [t_moments[s][t_idx][0] - c_moments[s][0] for s in range(n_strata)]
        contrasts: list[InteractionContrast] = []
        omnibus_q: float | None = None
        omnibus_df: int | None = None
        omnibus_p: float | None = None
        omnibus_sig: bool | None = None

        if inp.method == "fixed":
            variances = [c_moments[s][1] + t_moments[s][t_idx][1] for s in range(n_strata)]
            if metric != "arpu" or all(
                c_moments[s][2] >= 2 and t_moments[s][t_idx][2] >= 2 for s in range(n_strata)
            ):
                omnibus_q, omnibus_df, omnibus_p, omnibus_sig = _cochran_q_test(
                    lifts, variances, alpha_comp
                )
            z_pair = NormalDist().inv_cdf(1.0 - alpha_pair / 2.0)
            raw_ps: list[float] = []
            for a in range(n_strata):
                for b in range(a + 1, n_strata):
                    lift_a, lift_b = lifts[a], lifts[b]
                    contrast_val = lift_b - lift_a
                    v_int = variances[a] + variances[b]
                    se_int = math.sqrt(v_int) if v_int > 0.0 else 0.0
                    c_df: float | None = None
                    c_stat: float | None
                    c_ci: tuple[float, float] | None
                    c_se: float | None = float(se_int)
                    if metric in {"conversion_rate", "ratio"}:
                        if v_int <= 0.0:
                            rounding_bound = (
                                0.0
                                if metric == "conversion_rate"
                                else (
                                    _stratum_ratio_rounding_error(
                                        stratum_controls[a], stratum_treatments_list[a][t_idx]
                                    )
                                    + _stratum_ratio_rounding_error(
                                        stratum_controls[b], stratum_treatments_list[b][t_idx]
                                    )
                                )
                            )
                            if abs(contrast_val) <= rounding_bound:
                                raw_p, c_stat, c_ci = (
                                    1.0,
                                    0.0,
                                    (min(contrast_val, 0.0), max(contrast_val, 0.0)),
                                )
                            else:
                                raw_p, c_stat, c_ci = 0.0, None, (contrast_val, contrast_val)
                        else:
                            z_val = contrast_val / se_int
                            raw_p = math.erfc(abs(z_val) / math.sqrt(2.0))
                            c_stat = z_val
                            c_ci = (
                                contrast_val - z_pair * se_int,
                                contrast_val + z_pair * se_int,
                            )
                    else:
                        n_ac, n_at = c_moments[a][2], t_moments[a][t_idx][2]
                        n_bc, n_bt = c_moments[b][2], t_moments[b][t_idx][2]
                        if min(n_ac, n_at, n_bc, n_bt) < 2:
                            raw_p, c_stat, c_df, c_ci, c_se = 1.0, None, None, None, None
                        elif v_int <= 0.0:
                            c_df = float((n_ac - 1) + (n_at - 1) + (n_bc - 1) + (n_bt - 1))
                            rounding_bound = _mean_rounding_error(
                                n_ac, c_moments[a][0], n_at, t_moments[a][t_idx][0]
                            ) + _mean_rounding_error(
                                n_bc, c_moments[b][0], n_bt, t_moments[b][t_idx][0]
                            )
                            if abs(contrast_val) <= rounding_bound:
                                raw_p, c_stat, c_ci = (
                                    1.0,
                                    0.0,
                                    (min(contrast_val, 0.0), max(contrast_val, 0.0)),
                                )
                            else:
                                raw_p, c_stat, c_ci = 0.0, None, (contrast_val, contrast_val)
                        else:
                            t_val = contrast_val / se_int
                            terms = (
                                (c_moments[a][1], n_ac - 1),
                                (t_moments[a][t_idx][1], n_at - 1),
                                (c_moments[b][1], n_bc - 1),
                                (t_moments[b][t_idx][1], n_bt - 1),
                            )
                            c_df = 1.0 / sum(((v_i / v_int) ** 2) / dof_i for v_i, dof_i in terms)
                            raw_p = student_t_two_sided_p(t_val, c_df)
                            t_pair = student_t_ppf(1.0 - alpha_pair / 2.0, c_df)
                            c_stat = t_val
                            c_ci = (
                                contrast_val - t_pair * se_int,
                                contrast_val + t_pair * se_int,
                            )
                    raw_ps.append(float(raw_p))
                    contrasts.append(
                        InteractionContrast(
                            stratum_a=inp.strata[a].name,
                            stratum_b=inp.strata[b].name,
                            lift_a=float(lift_a),
                            lift_b=float(lift_b),
                            contrast=float(contrast_val),
                            se=c_se,
                            raw_p_value=float(raw_p),
                            test_statistic=float(c_stat) if c_stat is not None else None,
                            degrees_of_freedom=float(c_df) if c_df is not None else None,
                            ci_low=float(c_ci[0]) if c_ci is not None else None,
                            ci_high=float(c_ci[1]) if c_ci is not None else None,
                        )
                    )
            adj_ps = adjust_p_values(raw_ps, correction)
            for item, p_adj in zip(contrasts, adj_ps, strict=True):
                item.p_value = float(p_adj)
                item.significant = bool(p_adj <= alpha_comp)
            if omnibus_sig is True or any(c.significant is True for c in contrasts):
                interaction_detected = True

        elif inp.method == "sequential":
            e_values: list[float] = []
            raw_ps = []
            for a in range(n_strata):
                for b in range(a + 1, n_strata):
                    lift_a, lift_b = lifts[a], lifts[b]
                    contrast_val = lift_b - lift_a
                    exact = False
                    c_se = None
                    if metric == "conversion_rate":
                        se_a = sequential_conversion_se(
                            stratum_controls[a].conversions,
                            stratum_controls[a].visitors,
                            stratum_treatments_list[a][t_idx].conversions,
                            stratum_treatments_list[a][t_idx].visitors,
                        )
                        se_b = sequential_conversion_se(
                            stratum_controls[b].conversions,
                            stratum_controls[b].visitors,
                            stratum_treatments_list[b][t_idx].conversions,
                            stratum_treatments_list[b][t_idx].visitors,
                        )
                        se_int = math.hypot(se_a, se_b)
                        c_se = float(se_int)
                    elif (
                        metric == "arpu"
                        and min(
                            c_moments[a][2],
                            t_moments[a][t_idx][2],
                            c_moments[b][2],
                            t_moments[b][t_idx][2],
                        )
                        < 2
                    ):
                        se_int = 0.0
                        c_se = None
                    else:
                        v_int = (
                            c_moments[a][1]
                            + t_moments[a][t_idx][1]
                            + c_moments[b][1]
                            + t_moments[b][t_idx][1]
                        )
                        if v_int > 0.0:
                            se_int = math.sqrt(v_int)
                        else:
                            se_int = _mean_rounding_error(
                                c_moments[a][2],
                                c_moments[a][0],
                                t_moments[a][t_idx][2],
                                t_moments[a][t_idx][0],
                            ) + _mean_rounding_error(
                                c_moments[b][2],
                                c_moments[b][0],
                                t_moments[b][t_idx][2],
                                t_moments[b][t_idx][0],
                            )
                            exact = se_int == 0.0
                        c_se = float(se_int)
                    c_mean_ab = 0.5 * (c_moments[a][0] + c_moments[b][0])
                    t_mean_ab = 0.5 * (t_moments[a][t_idx][0] + t_moments[b][t_idx][0])
                    tau_int = (
                        inp.sequential_tau
                        if inp.sequential_tau is not None
                        else default_sequential_tau(metric, c_mean_ab, t_mean_ab, se_int)
                    )
                    e_val = msprt_statistic(contrast_val, se_int, tau_int)
                    margin = always_valid_ci_margin(se_int, tau_int, alpha_pair)
                    diff_lo = diff_hi = contrast_val
                    if exact:
                        margin, diff_lo, diff_hi = (
                            0.0,
                            min(contrast_val, 0.0),
                            max(contrast_val, 0.0),
                        )
                    finite = math.isfinite(margin)
                    raw_p = min(1.0, 1.0 / e_val) if e_val > 0 else 1.0
                    e_values.append(float(e_val))
                    raw_ps.append(float(raw_p))
                    contrasts.append(
                        InteractionContrast(
                            stratum_a=inp.strata[a].name,
                            stratum_b=inp.strata[b].name,
                            lift_a=float(lift_a),
                            lift_b=float(lift_b),
                            contrast=float(contrast_val),
                            se=c_se,
                            raw_p_value=float(raw_p),
                            e_value=float(e_val),
                            ci_low=float(diff_lo - margin) if finite else None,
                            ci_high=float(diff_hi + margin) if finite else None,
                            sequential_tau=float(tau_int),
                        )
                    )
            threshold = e_value_threshold(e_values, alpha_comp, correction)
            if correction in {"none", "bonferroni"}:
                adj_ps = [
                    min(1.0, (alpha_comp / alpha_pair) / e) if e > 0 else 1.0 for e in e_values
                ]
            elif correction == "holm":
                adj_ps = adjust_p_values(raw_ps, "holm")
            else:
                adj_ps = e_bh_adjusted_p_values(e_values)
            for item, e_val, p_adj in zip(contrasts, e_values, adj_ps, strict=True):
                item.p_value = float(p_adj)
                item.e_threshold = float(threshold)
                item.significant = bool(e_val >= threshold)
            if any(c.significant is True for c in contrasts):
                interaction_detected = True

        else:
            # Bayesian pairwise interaction contrasts
            for a in range(n_strata):
                for b in range(a + 1, n_strata):
                    lift_a, lift_b = lifts[a], lifts[b]
                    contrast_val = lift_b - lift_a
                    delta_draws = stratum_lift_draws[b][t_idx] - stratum_lift_draws[a][t_idx]
                    se_val = float(np.std(delta_draws, ddof=1)) if delta_draws.size > 1 else 0.0
                    prob_pos = float(np.mean(delta_draws > 0.0))
                    ci_low, ci_high = np.quantile(
                        delta_draws, [inp.alpha / 2.0, 1.0 - inp.alpha / 2.0]
                    )
                    contrasts.append(
                        InteractionContrast(
                            stratum_a=inp.strata[a].name,
                            stratum_b=inp.strata[b].name,
                            lift_a=float(lift_a),
                            lift_b=float(lift_b),
                            contrast=float(contrast_val),
                            se=se_val,
                            probability_positive=prob_pos,
                            ci_low=float(ci_low),
                            ci_high=float(ci_high),
                        )
                    )
            if any(
                c.ci_low is not None
                and c.ci_high is not None
                and (c.ci_low > 0.0 or c.ci_high < 0.0)
                for c in contrasts
            ):
                interaction_detected = True

        interactions.append(
            InteractionResult(
                treatment=treatment.name,
                control=control.name,
                metric=metric,
                omnibus_q=omnibus_q,
                omnibus_df=omnibus_df,
                omnibus_p_value=omnibus_p,
                omnibus_significant=omnibus_sig,
                contrasts=contrasts,
            )
        )

    if interaction_detected:
        risk_flags.append("subgroup_interaction_detected")

    return StratifiedResult(
        strata=stratum_results,
        overall=overall_comparisons,
        interactions=interactions,
        bayesian_arms=overall_bayesian_arms,
        risk_flags=risk_flags,
    )

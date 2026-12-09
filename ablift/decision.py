"""Metric comparisons, guardrails, secondary metrics, A/A checks, and recommendations."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import TYPE_CHECKING, Any

import numpy as np

from .bayesian import (
    _draw_bayesian_samples,
    _subset_multi_arm_expected_loss,
    _summarize_bayesian_draws,
)
from .comparison import (
    _control_mean_is_zero,
    _ratio_mean_and_var,
    _relative,
    _unadjusted_control_mean,
)
from .frequentist import (
    DefaultTau,
    _apply_correction,
    _frequentist_comparisons,
    _is_sparse_table,
    _risk_ratio_null,
    always_valid_ci_margin,
    fisher_one_sided_p_value,
    interval_alpha,
    student_t_ppf,
)
from .models import (
    DEFAULT_MAX_EXPECTED_LOSS,
    DEFAULT_MAX_RELATIVE_EXPECTED_LOSS,
    GUARDRAIL_HOLD_NOTE,
    AnalysisInput,
    AnalysisResult,
    BayesianArmSummary,
    ComparisonResult,
    DecisionEvidence,
    GuardrailInput,
    GuardrailResult,
    Recommendation,
    SecondaryMetricResult,
    SrmResult,
    StratifiedResult,
    VariantInput,
)
from .parsing import (
    _blank_outcome_imbalance,
    _has_cuped,
    _resolve_submetric_variants,
    _split_arms,
    _unit_risk_flags,
    effective_correction,
)
from .stats import (
    CupedArm,
    arpu_mean_and_var,
    default_guardrail_sequential_tau,
    default_sequential_tau,
    interval_level,
    quantile_and_variance,
)

if TYPE_CHECKING:
    from .state import TauPins


def _is_bayesian_aa_flagged(comp: ComparisonResult, alpha: float) -> bool:
    if comp.probability_beats_control is None:
        return False
    # Exact zero-difference zero-width intervals (e.g. identical zero-variance arms where
    # P(treatment > control) == 0.0) represent exact null equality, not an A/A failure.
    if comp.absolute_lift == 0.0 and comp.ci_low == 0.0 and comp.ci_high == 0.0:
        return False
    half_alpha = alpha / 2.0
    return (
        comp.probability_beats_control >= 1.0 - half_alpha
        or comp.probability_beats_control <= half_alpha
    )


def _srm_failed_strata(stratified: StratifiedResult | None) -> list[str]:
    if stratified is None:
        return []
    return [s.name for s in stratified.strata if not s.srm.passed]


def _describe_failed_strata(stratified: StratifiedResult | None) -> str:
    """``strata 'mobile' (p=1e-09), 'desktop' (p=2e-09)`` for the strata failing SRM."""
    failed = [s for s in stratified.strata if not s.srm.passed] if stratified else []
    noun = "stratum" if len(failed) == 1 else "strata"
    return f"{noun} " + ", ".join(f"'{s.name}' (p={s.srm.p_value:.6g})" for s in failed)


def evaluate_aa_check(result: AnalysisResult, inp: AnalysisInput) -> dict[str, Any]:
    """Evaluate A/A pre-period validation checks on a completed analysis result."""
    srm_passed = bool(result.srm.passed)
    cuped = result.analysis_settings.input_interpretation.get("cuped")
    covariate_balanced: bool | None = (
        not bool(cuped.get("covariate_imbalanced")) if isinstance(cuped, dict) else None
    )
    if inp.method in {"fixed", "sequential", "group-sequential"}:
        flagged_variants = [c.treatment for c in result.comparisons if c.significant]
    elif inp.method == "bayesian":
        flagged_variants = [
            c.treatment for c in result.comparisons if _is_bayesian_aa_flagged(c, inp.alpha)
        ]
    else:
        raise ValueError(f"No A/A check is defined for method {inp.method!r}.")
    unit_checks = inp.input_interpretation.get("unit_checks")
    unit_flags = _unit_risk_flags(inp.input_interpretation)
    unit_checks_passed: bool | None = (not unit_flags) if isinstance(unit_checks, dict) else None
    blank_imbalance = _blank_outcome_imbalance(inp.input_interpretation)
    null_preserved = len(flagged_variants) == 0
    srm_failed_strata = _srm_failed_strata(result.stratified)
    covariate_leakage = isinstance(cuped, dict) and bool(cuped.get("covariate_leakage_suspected"))
    passed = (
        srm_passed
        and not srm_failed_strata
        and null_preserved
        and (covariate_balanced is not False)
        and not covariate_leakage
        and (unit_checks_passed is not False)
        and blank_imbalance is None
    )
    if passed:
        if covariate_balanced is True:
            reason = (
                "A/A validation passed: no SRM, pre-experiment covariate is balanced, and no "
                "variant showed a false-positive difference from control."
            )
        else:
            reason = (
                "A/A validation passed: no SRM and no variant showed a false-positive difference "
                "from control."
            )
    else:
        failures: list[str] = []
        if not srm_passed:
            failures.append(f"SRM detected (p={result.srm.p_value:.6g})")
        if srm_failed_strata:
            failures.append(f"SRM detected within {_describe_failed_strata(result.stratified)}")
        if covariate_balanced is False:
            failures.append("CUPED pre-experiment covariate imbalance detected")
        if covariate_leakage:
            failures.append(
                "CUPED covariate copies or nearly determines the outcome "
                "(covariate_leakage_suspected)"
            )
        if unit_checks_passed is False:
            unit_issues = [
                label
                for flag, label in (
                    ("duplicate_units", "duplicate units within an arm"),
                    ("cross_arm_units", "cross-arm units"),
                )
                if flag in unit_flags
            ]
            failures.append(f"{' and '.join(unit_issues)} detected")
        if blank_imbalance is not None:
            p = blank_imbalance.get("p_value")
            p_note = f" (p={p:.6g})" if isinstance(p, (int, float)) else ""
            failures.append(f"differential blank outcomes across arms detected{p_note}")
        if not null_preserved:
            failures.append(
                f"false-positive difference detected for variant(s): {', '.join(flagged_variants)}"
            )
        reason = f"A/A validation failed: {'; '.join(failures)}."
    return {
        "srm_passed": srm_passed,
        "srm_failed_strata": srm_failed_strata,
        "covariate_balanced": covariate_balanced,
        "unit_checks_passed": unit_checks_passed,
        "flagged_variants": flagged_variants,
        "null_preserved": null_preserved,
        "passed": passed,
        "reason": reason,
    }


def _run_metric_comparisons(
    inp: AnalysisInput,
    control: VariantInput,
    treatments: list[VariantInput],
    *,
    cuped_arms: dict[str, CupedArm] | None = None,
    sequential_taus: TauPins | None = None,
    default_tau: DefaultTau = default_sequential_tau,
    critical_values: dict[str, float] | None = None,
    bayesian_draws_out: dict[str, np.ndarray] | None = None,
) -> tuple[list[ComparisonResult], list[BayesianArmSummary] | None]:
    if inp.method == "bayesian":
        rates, draws, control_denom_draws = _draw_bayesian_samples(
            inp, [control, *treatments], cuped_arms=cuped_arms
        )
        return _summarize_bayesian_draws(
            inp.variants,
            control,
            treatments,
            inp.primary_metric,
            rates,
            draws,
            alpha=inp.alpha,
            control_denom_draws=control_denom_draws,
            rope=inp.rope,
            relative_rope=inp.relative_rope,
            snapped_draws_out=bayesian_draws_out,
        )
    return (
        _frequentist_comparisons(
            inp,
            control,
            treatments,
            cuped_arms=cuped_arms,
            sequential_taus=sequential_taus,
            default_tau=default_tau,
            critical_values=critical_values,
        ),
        None,
    )


def _submetric_analysis_input(
    inp: AnalysisInput,
    *,
    name: str,
    metric: str,
    variants: list[VariantInput],
    sequential_tau: float | None,
    correction: str | None = None,
    alpha: float | None = None,
    quantile: float | None = None,
) -> AnalysisInput:
    return AnalysisInput(
        experiment_name=f"{inp.experiment_name}:{name}",
        method=inp.method,
        variants=variants,
        primary_metric=metric,
        alpha=inp.alpha if alpha is None else alpha,
        # A sub-metric has its own scale and unit: its own tau or its own default, never the
        # primary metric's. Likewise primary priors and ROPE never leak into sub-metrics.
        sequential_tau=sequential_tau,
        quantile=quantile,
        correction=correction if correction is not None else inp.correction,
        decision_policy=inp.decision_policy,
        random_seed=inp.random_seed,
        samples=inp.samples,
        priors=None,
        rope=None,
        relative_rope=None,
    )


def effective_expected_loss_threshold(inp: AnalysisInput) -> tuple[str, float, bool]:
    """Effective Bayesian expected-loss setting: ``(kind, value, is_implicit_default)``.

    When neither ``max_expected_loss`` nor ``max_relative_expected_loss`` was supplied,
    ``arpu`` and ``ratio`` default to ``max_relative_expected_loss = 0.01`` (1% of
    ``|control value|``) so decisions stay unit-invariant, while ``conversion_rate`` keeps
    the absolute default ``max_expected_loss = 0.001``.
    """
    thresholds = inp.decision_policy.thresholds
    assert thresholds is not None
    if thresholds.max_relative_expected_loss is not None:
        return ("relative", float(thresholds.max_relative_expected_loss), False)
    if thresholds.max_expected_loss is not None:
        return ("absolute", float(thresholds.max_expected_loss), False)
    if inp.primary_metric in {"arpu", "ratio"}:
        return ("relative", DEFAULT_MAX_RELATIVE_EXPECTED_LOSS, True)
    return ("absolute", DEFAULT_MAX_EXPECTED_LOSS, True)


def expected_loss_cutoff(inp: AnalysisInput, control: VariantInput) -> float | None:
    """Absolute expected-loss cutoff for the Bayesian ship rule.

    ``max_relative_expected_loss`` scales with ``|unadjusted control value|`` (the same
    baseline ``relative_lift`` uses), so the cutoff is in metric units and the decision does
    not depend on them. Returns ``None`` when that baseline is 0 up to rounding: a loss
    relative to 0 is undefined, so no treatment can meet it.
    """
    kind, value, _ = effective_expected_loss_threshold(inp)
    if kind == "absolute":
        return value
    if _control_mean_is_zero(control, inp.primary_metric):
        return None
    baseline = abs(_unadjusted_control_mean(control, inp.primary_metric))
    return value * baseline


def expected_loss_scale_mismatch(inp: AnalysisInput, control: VariantInput) -> bool:
    """True when the implicit conversion-rate default (0.001) exceeds 50% of control_rate."""
    if (
        inp.method != "bayesian"
        or not inp.decision_policy.enabled
        or inp.decision_policy.thresholds is None
        or inp.primary_metric != "conversion_rate"
    ):
        return False
    kind, value, is_implicit = effective_expected_loss_threshold(inp)
    if not is_implicit or kind != "absolute":
        return False
    control_rate = _unadjusted_control_mean(control, inp.primary_metric)
    return value > 0.5 * control_rate


def _relative_change(control: float, treatment: float) -> float | None:
    return _relative(treatment - control, control)


def _regression_margin(max_relative_change: float, control: float) -> float:
    """Absolute regression margin for a relative limit. A relative limit on a control of 0
    allows no change at all, so the margin is 0 then (any regression counts)."""
    return max_relative_change * abs(control)


def _zero_control_note(control: float, max_relative_change: float) -> str:
    """Note for a guardrail reason when a control of 0 turns a non-zero relative limit into
    a margin of 0. A limit of 0 already allows no regression, so it gets no note."""
    if control == 0 and max_relative_change != 0:
        return "control is 0, so a relative limit allows no regression"
    return ""


def guardrail_test_level(alpha: float) -> float:
    """One-sided level of every statistical guardrail's tests (issue #173).

    Each arm's guardrail is tested on its own at ``alpha`` in each direction, with no
    correction across arms, whatever the method. It is capped at 0.5, where a fixed-horizon
    one-sided bound reaches the point estimate, so a larger ``alpha`` cannot both show a
    regression and rule it out.
    """
    return min(alpha, 0.5)


def _guardrail_reason(
    test: str, limit: str, regressed: bool, safe: bool, harm_detail: str, safe_detail: str
) -> str:
    if regressed:
        return f"Statistically significant regression beyond {limit} ({harm_detail})"
    if test == "harm":
        return f"No statistically significant regression beyond {limit} ({harm_detail})"
    if safe:
        return f"Non-inferior within {limit} ({safe_detail})"
    return (
        f"Inconclusive: no statistically significant regression beyond {limit}, but "
        f"non-inferiority is not shown ({safe_detail})"
    )


def _agresti_caffo(v: VariantInput) -> tuple[float, float]:
    """A conversion rate and its variance with one success and one failure added (Agresti &
    Caffo 2000; Price & Bonett 2004 for linear contrasts), so a zero or full arm keeps a
    positive variance."""
    rate = (v.conversions + 1) / (v.visitors + 2)
    return rate, rate * (1.0 - rate) / (v.visitors + 2)


def _arm_mean_and_variance(
    v: VariantInput, metric: str, quantile: float | None = None
) -> tuple[float, float] | None:
    """An arm's mean (for a quantile metric, its sample ``quantile``) and the variance of that
    estimate, for a relative-margin contrast; ``None`` when the variance cannot be estimated."""
    if metric == "ratio":
        return _ratio_mean_and_var(v)
    if metric == "quantile":
        assert quantile is not None
        return quantile_and_variance(v.values, quantile, label=f"Variant {v.name!r}")
    if metric == "arpu":
        if v.visitors < 2:
            return None
        mean, var = arpu_mean_and_var(v)
        return mean, var / v.visitors
    return _agresti_caffo(v)


def _risk_ratio_score_se(control: VariantInput, treatment: VariantInput, k: float) -> float:
    """Standard error of ``p_t - k * p_c`` at the boundary ``p_t = k * p_c``: the
    Miettinen-Nurminen (1985) score test of the risk ratio against ``k``, as statsmodels'
    ``test_proportions_2indep(compare="ratio", method="score")``."""
    p_c, p_t = _risk_ratio_null(control, treatment, k)
    n_c, n_t = control.visitors, treatment.visitors
    n = n_c + n_t
    var = (p_t * (1.0 - p_t) / n_t + k * k * p_c * (1.0 - p_c) / n_c) * n / (n - 1)
    return math.sqrt(max(var, 0.0))


def _sparse_at_ratio(control: VariantInput, treatment: VariantInput, k: float) -> bool:
    """True when an expected cell of the 2x2 table is below 5 on the boundary
    ``p_t = k * p_c``, where a non-inferiority test of the ratio is decided. Equal rates
    (``_is_sparse_table``) can miss it: 0.02 against 0.2 with 30 users leaves 0.6 events."""
    if k <= 0.0:
        return True
    p_c, p_t = _risk_ratio_null(control, treatment, k)
    cells = (
        control.visitors * p_c,
        control.visitors * (1.0 - p_c),
        treatment.visitors * p_t,
        treatment.visitors * (1.0 - p_t),
    )
    return min(cells) < 5.0


def _control_sign_is_established(
    control: VariantInput, metric: str, level: float, quantile: float | None = None
) -> bool:
    """Whether the control's mean is shown to be non-zero, one-sided at ``level`` in its own
    direction. A conversion rate cannot be negative, so its sign is always known."""
    if metric == "conversion_rate":
        return True
    moments = _arm_mean_and_variance(control, metric, quantile)
    if moments is None:
        return False
    mean, var = moments
    return abs(mean) > NormalDist().inv_cdf(1.0 - level) * math.sqrt(var)


def _relative_contrast_interval(
    inp: AnalysisInput,
    metric: str,
    control: VariantInput,
    treatment: VariantInput,
    k: float,
    level: float,
    tau: float | None,
    quantile: float | None = None,
) -> tuple[float, float] | None:
    """Interval for ``treatment - k * control`` whose bounds are one-sided at ``level``.

    A relative margin ``r * |control|`` is a margin on this contrast at 0, with ``k = 1 + r``
    or ``1 - r``. Testing the contrast counts the control's noise ``k`` times over; comparing
    the interval for ``treatment - control`` with ``r`` times the observed control would count
    it once, and passes non-inferiority too often as ``r`` grows (issue #172).

    A fixed conversion guardrail tests the risk ratio with the score test, whose standard error
    is taken at the boundary, so ``estimate +/- z * se`` is beyond 0 exactly when the test
    rejects; the Agresti-Caffo Wald interval passed non-inferiority up to 0.09 of the time at
    alpha 0.05 near rates of 0 or 1. A sequential one keeps the Agresti-Caffo contrast: the
    mSPRT's width grows with the square of the standard error at a small tau, and the score
    test's, taken at the boundary, missed the 3 -> 40 in 10,000 rise of issue #106.
    """
    if metric == "conversion_rate":
        if k <= 0.0:
            # treatment - k * control >= 0 always: the margin allows a fall to 0.
            return None
        if inp.method == "sequential":
            (c_rate, c_var), (t_rate, t_var) = _agresti_caffo(control), _agresti_caffo(treatment)
            estimate, se = t_rate - k * c_rate, math.sqrt(t_var + k * k * c_var)
        else:
            estimate = (
                treatment.conversions / treatment.visitors
                - k * control.conversions / control.visitors
            )
            se = _risk_ratio_score_se(control, treatment, k)
        df = None
    else:
        c = _arm_mean_and_variance(control, metric, quantile)
        t = _arm_mean_and_variance(treatment, metric, quantile)
        if c is None or t is None:
            return None
        (c_mean, c_var), (t_mean, t_var) = c, t
        estimate = t_mean - k * c_mean
        scaled_c_var = k * k * c_var
        se = math.sqrt(t_var + scaled_c_var)
        df = None
        if metric == "arpu" and se > 0.0:
            # Welch-Satterthwaite degrees of freedom for the scaled contrast, from each arm's
            # share of the variance so that tiny units do not underflow.
            t_share, c_share = t_var / se**2, scaled_c_var / se**2
            df = 1.0 / (t_share**2 / (treatment.visitors - 1) + c_share**2 / (control.visitors - 1))
    if inp.method == "sequential":
        assert tau is not None
        half = always_valid_ci_margin(se, tau, 2.0 * level)
        if not math.isfinite(half):
            return None
    elif df is not None:
        half = student_t_ppf(1.0 - level, df) * se
    else:
        half = NormalDist().inv_cdf(1.0 - level) * se
    return estimate - half, estimate + half


def _fisher_one_sided_p(control: VariantInput, treatment: VariantInput, higher: bool) -> float:
    """One-sided Fisher exact p-value that the treatment's rate is higher (or lower).

    Half the two-sided p-value is not a one-sided test for an unbalanced table: the two-sided
    test sums tables by probability, not by direction.
    """
    return fisher_one_sided_p_value(
        control.conversions,
        control.visitors,
        treatment.conversions,
        treatment.visitors,
        higher=higher,
    )


def _evaluate_statistical_guardrail(
    inp: AnalysisInput, item: GuardrailInput, direction: str
) -> list[GuardrailResult]:
    assert item.variants is not None and item.metric is not None
    ordered, control, treatments = _resolve_submetric_variants(
        inp.variants, item.variants, item.metric, f"Guardrail {item.name!r}"
    )
    test = item.test or "harm"
    level = guardrail_test_level(inp.alpha)
    # Every method tests each arm at one-sided ``level``, uncorrected across arms (issue #173).
    # Fixed and sequential runs get there through the two-sided interval at 2 * level: its
    # bounds are the one-sided bounds, the harm test reads one and the non-inferiority test
    # the other.
    sub_inp = _submetric_analysis_input(
        inp,
        name=item.name,
        metric=item.metric,
        variants=ordered,
        sequential_tau=item.sequential_tau,
        correction="none",
        alpha=2.0 * level,
        quantile=item.quantile,
    )
    limit = f"{item.max_relative_change * 100:.2f}%"
    control_is_zero = _control_mean_is_zero(control, item.metric)

    verdicts: list[tuple[ComparisonResult, bool, bool, str]] = []
    if inp.method == "bayesian":
        rates, draws, _ = _draw_bayesian_samples(sub_inp, [control, *treatments])
        comparisons, _ = _summarize_bayesian_draws(
            ordered, control, treatments, item.metric, rates, draws, alpha=inp.alpha
        )
        effective_control = 0.0 if control_is_zero else rates[0]
        # The margin moves with each control draw, so the posterior carries the control's own
        # uncertainty about the margin (issue #172).
        margin = 0.0 if control_is_zero else item.max_relative_change * np.abs(draws[0])
        note = _zero_control_note(effective_control, item.max_relative_change)
        note = f"; {note}" if note else ""
        for comp, treatment, t_draws in zip(comparisons, treatments, draws[1:], strict=True):
            diff = t_draws - draws[0]
            beyond = diff > margin if direction == "decrease" else diff < -margin
            prob = float(np.mean(beyond))
            regressed = prob >= 1.0 - level
            # Ruling a regression out needs the boundary itself excluded, which matters when the
            # posterior has an atom there (identical all-zero arms).
            at_or_beyond = diff >= margin if direction == "decrease" else diff <= -margin
            prob_at_or_beyond = float(np.mean(at_or_beyond))
            safe = not regressed and prob_at_or_beyond <= level
            # A treatment with no successes (no failures, for "decrease") is all evidence for
            # the unsafe side; a Beta posterior can still put it on the safe side, through the
            # prior alone, when the boundary is at the edge of [0, 1].
            unsupported = item.metric == "conversion_rate" and (
                treatment.conversions == 0
                if direction == "increase"
                else treatment.conversions == treatment.visitors
            )
            shown = f"P(regressed > {limit})={prob:.3f}"
            harm_detail = f"{shown} {'>=' if regressed else '<'} {1.0 - level:.3f}{note}"
            safe_detail = (
                f"P(regressed >= {limit})={prob_at_or_beyond:.3f} "
                f"{'<=' if safe else '>'} {level:.3f}{note}"
            )
            if safe and unsupported:
                safe = False
                missing = "successes" if direction == "increase" else "failures"
                safe_detail += (
                    f", but the treatment has no {missing}, so only the prior rules it out"
                )
            if test == "harm":
                # The wording of the reasons from before the non-inferiority test.
                reason = (
                    f"Statistically significant regression detected ({harm_detail})"
                    if regressed
                    else f"No statistically significant regression ({harm_detail})"
                )
            else:
                reason = _guardrail_reason(test, limit, regressed, safe, harm_detail, safe_detail)
            verdicts.append((comp, regressed, safe, reason))
    else:
        comparisons, _ = _run_metric_comparisons(
            sub_inp, control, treatments, default_tau=default_guardrail_sequential_tau
        )
        for comp, treatment in zip(comparisons, treatments, strict=True):
            effective_control = 0.0 if control_is_zero else comp.control_rate
            margin = _regression_margin(item.max_relative_change, effective_control)
            sparse = (
                inp.method == "fixed"
                and item.metric == "conversion_rate"
                and _is_sparse_table(control, treatment)
            )
            if sparse:
                # Fisher's exact test is not symmetric, so the one-sided p-value, not half the
                # two-sided one, tests a regression at a margin of 0.
                p_one = _fisher_one_sided_p(control, treatment, direction == "decrease")
                fisher = f"one-sided Fisher p={p_one:.6g}"
            # Branch on the effective margin, not the configured limit: a control of 0 makes
            # every relative limit a margin of 0, and the significance test and the interval
            # bound can disagree at 0 (Fisher's exact p vs the Newcombe interval).
            if margin == 0.0:
                # (bound, name, op): the bound rules a regression out when it lies beyond 0 in
                # the direction of op.
                ks = [1.0]
                low, high, of = comp.ci_low, comp.ci_high, None
                if inp.method == "fixed" and item.metric == "conversion_rate":
                    # The score test, as for any other margin, so the verdict does not jump as
                    # the margin leaves 0.
                    interval = _relative_contrast_interval(
                        inp, item.metric, control, treatment, 1.0, level, None
                    )
                    low, high = interval if interval is not None else (None, None)
                    of = "treatment - control"
                safe_side = (high, "upper", "<") if direction == "decrease" else (low, "lower", ">")
                safe, safe_detail = _interval_beyond(*safe_side, 0.0, of)
                lift = comp.absolute_lift
                harmful = lift > 0 if direction == "decrease" else lift < 0
                if sparse:
                    regressed, harm_detail = p_one <= level, fisher
                else:
                    # The z, t and mSPRT tests are symmetric, so the two-sided test at
                    # 2 * level in the harm direction is the one-sided test at level.
                    regressed = bool(comp.significant) and harmful
                    p_display = f"{comp.p_value:.6g}" if comp.p_value is not None else "n/a"
                    harm_detail = f"p={p_display}, two-sided at {2.0 * level:g}"
            else:
                # A relative margin is a margin of 0 on treatment - k * control. The p-value
                # tests a zero difference, not the margin, so show the bound that decided.
                sign = 1.0 if direction == "decrease" else -1.0
                k = 1.0 + sign * item.max_relative_change * math.copysign(1.0, effective_control)
                ks = [k]
                if not _control_sign_is_established(control, item.metric, level, item.quantile):
                    # |control| is control or -control, and the data do not say which: decide
                    # under both readings (k and 2 - k), so that a control near 0 cannot pick
                    # the reading that passes.
                    ks.append(2.0 - k)
                intervals = [
                    _relative_contrast_interval(
                        inp,
                        item.metric,
                        control,
                        treatment,
                        kk,
                        level,
                        comp.sequential_tau,
                        item.quantile,
                    )
                    for kk in ks
                ]
                low = high = None
                if all(i is not None for i in intervals):
                    low = min(i[0] for i in intervals if i is not None)
                    high = max(i[1] for i in intervals if i is not None)
                if direction == "decrease":
                    harm_side, safe_side = (low, "lower", ">"), (high, "upper", "<")
                else:
                    harm_side, safe_side = (high, "upper", "<"), (low, "lower", ">")
                contrast = f"treatment - {' or '.join(f'{kk:.6g}' for kk in ks)} x control"
                regressed, harm_detail = _interval_beyond(*harm_side, 0.0, contrast)
                safe, safe_detail = _interval_beyond(*safe_side, 0.0, contrast)
                if sparse and regressed and p_one > level:
                    # A regression beyond a positive margin is one beyond 0 too, so the exact
                    # test at 0 keeps the verdict from appearing as the margin grows from 0.
                    regressed = False
                    harm_detail += f", but {fisher} at a margin of 0"
            if (
                safe
                and item.metric == "conversion_rate"
                and any(_sparse_at_ratio(control, treatment, kk) for kk in ks)
            ):
                # The score test and the sequential contrast can pass non-inferiority well
                # above alpha this sparse (an expected count below 5 at the boundary).
                safe = False
                safe_detail += ", but the table is too sparse to rule a regression out"
            safe = safe and not regressed
            if note := _zero_control_note(effective_control, item.max_relative_change):
                harm_detail += f"; {note}"
                safe_detail += f"; {note}"
            reason = _guardrail_reason(test, limit, regressed, safe, harm_detail, safe_detail)
            verdicts.append((comp, regressed, safe, reason))

    return [
        GuardrailResult(
            name=item.name,
            direction=direction,
            control=comp.control_rate,
            treatment=comp.treatment_rate,
            relative_change=comp.relative_lift,
            max_relative_change=item.max_relative_change,
            passed=not regressed if test == "harm" else safe,
            reason=reason,
            variant=comp.treatment,
            mode="statistical",
            comparison=comp,
            test=test,
            outcome="regressed" if regressed else "non_inferior" if safe else "inconclusive",
        )
        for comp, regressed, safe, reason in verdicts
    ]


def _interval_beyond(
    bound: float | None, name: str, op: str, cut: float, of: str | None = None
) -> tuple[bool, str]:
    """Whether an interval bound lies strictly beyond ``cut`` in the direction of ``op``,
    and the detail a guardrail reason quotes for it (``of`` names the interval's quantity)."""
    if bound is None:
        return False, "no interval"
    beyond = bound > cut if op == ">" else bound < cut
    shown = op if beyond else {">": "<=", "<": ">="}[op]
    detail = f"interval {name} bound {bound:.6g} {shown} {cut:.6g}"
    return beyond, f"{detail} for {of}" if of is not None else detail


def evaluate_guardrails(inp: AnalysisInput) -> list[GuardrailResult]:
    results: list[GuardrailResult] = []
    for item in inp.guardrails:
        direction = item.direction.lower().strip()
        if direction not in {"increase", "decrease"}:
            raise ValueError(
                f"guardrail direction must be 'increase' or 'decrease' for {item.name}."
            )
        if item.variants is not None:
            results.extend(_evaluate_statistical_guardrail(inp, item, direction))
            continue

        assert item.control is not None and item.treatment is not None
        relative_change = _relative_change(item.control, item.treatment)
        if relative_change is None:
            # Control is 0: any move in the bad direction is unbounded in relative terms.
            change = item.treatment - item.control
            passed = change <= 0 if direction == "decrease" else change >= 0
        elif direction == "decrease":
            passed = relative_change <= item.max_relative_change
        else:
            passed = relative_change >= -item.max_relative_change
        if direction == "decrease":
            reason = (
                "Within allowed increase" if passed else "Guardrail worsened above allowed increase"
            )
        else:
            reason = (
                "Within allowed decrease" if passed else "Guardrail dropped below allowed decrease"
            )
        if note := _zero_control_note(item.control, item.max_relative_change):
            reason += f" ({note})"
        results.append(
            GuardrailResult(
                name=item.name,
                direction=direction,
                control=item.control,
                treatment=item.treatment,
                relative_change=relative_change,
                max_relative_change=item.max_relative_change,
                passed=passed,
                reason=reason,
            )
        )
    return results


def evaluate_secondary_metrics(inp: AnalysisInput) -> list[SecondaryMetricResult]:
    results: list[SecondaryMetricResult] = []
    for sec in inp.secondary_metrics:
        ordered, control, treatments = _resolve_submetric_variants(
            inp.variants, sec.variants, sec.metric, f"Secondary metric {sec.name!r}"
        )
        sub_inp = _submetric_analysis_input(
            inp,
            name=sec.name,
            metric=sec.metric,
            variants=ordered,
            sequential_tau=sec.sequential_tau,
            quantile=sec.quantile,
        )
        comparisons, bayesian_arms = _run_metric_comparisons(sub_inp, control, treatments)
        results.append(SecondaryMetricResult(sec.name, sec.metric, comparisons, bayesian_arms))
    if inp.secondary_correction == "bh":
        # One family across every (secondary metric, treatment) pair: Benjamini-Hochberg on
        # the raw p-values, or e-BH on the mSPRT e-values for sequential (the same procedure
        # on min(1, 1/e)). Intervals keep each metric's own correction.
        family = [comp for sec_result in results for comp in sec_result.comparisons]
        _apply_correction(family, "bh", inp.alpha, sequential=inp.method == "sequential")
    return results


def _assignment_imbalance(
    stratified: StratifiedResult | None,
    cuped: dict[str, Any] | None,
    interpretation: dict[str, Any] | None = None,
) -> Recommendation | None:
    """``investigate_data_quality`` when the arms hold different populations: a stratum fails
    SRM, the CUPED pre-experiment covariate is imbalanced, or blank outcome rates differ across
    arms. ``risk_flags`` holds the gating flags only; the caller adds the guardrail flags."""
    flags: list[str] = []
    reasons: list[str] = []
    audits: list[str] = []
    p_values: list[float] = []
    failed = [s for s in stratified.strata if not s.srm.passed] if stratified else []
    if failed:
        flags.append("stratum_srm_detected")
        reasons.append(f"SRM check failed within {_describe_failed_strata(stratified)}")
        audits.append("audit randomization within each stratum")
        p_values += [s.srm.p_value for s in failed]
    if cuped is not None and cuped.get("covariate_imbalanced"):
        p = cuped.get("covariate_balance_p_value")
        flags.append("covariate_imbalance")
        reasons.append(
            "Pre-experiment covariate is imbalanced across arms"
            + (f" (p={p:.6g})" if isinstance(p, (int, float)) else "")
        )
        audits.append("audit randomization and confirm the covariate predates assignment")
        if isinstance(p, (int, float)):
            p_values.append(float(p))
    blank_imbalance = _blank_outcome_imbalance(interpretation or {})
    if blank_imbalance is not None:
        p = blank_imbalance.get("p_value")
        flags.append("blank_outcome_imbalance")
        reasons.append(
            "Blank outcome rate differs across arms"
            + (f" (p={p:.6g})" if isinstance(p, (int, float)) else "")
        )
        audits.append("audit outcome logging and differential missingness across arms")
        if isinstance(p, (int, float)):
            p_values.append(float(p))
    if not flags:
        return None
    return Recommendation(
        action="investigate_data_quality",
        rationale=(
            f"{'; '.join(reasons)}, so the arms differ in who they hold and the lift can "
            "reflect that difference rather than the treatment."
        ),
        evidence=DecisionEvidence("rule", None),
        next_best_action=f"Before shipping, {'; '.join(audits)}.",
        risk_flags=flags,
    )


def _covariate_leakage(
    cuped: dict[str, Any] | None, gate: Recommendation | None
) -> Recommendation | None:
    """``gate`` with the CUPED leakage gate added (or alone) when a covariate copies the outcome
    or the covariates explain nearly all of its variance, as a value measured after assignment
    would. Returns ``gate`` unchanged otherwise."""
    if cuped is None or not cuped.get("covariate_leakage_suspected"):
        return gate
    copies = cuped.get("covariates_equal_to_outcome")
    r_squared = cuped.get("r_squared")
    if copies:
        names = ", ".join(f"'{c}'" for c in copies)
        cause = f"CUPED covariate {names} holds the outcome's own value on every row"
    else:
        share = f" (R^2={r_squared:.4g})" if isinstance(r_squared, (int, float)) else ""
        cause = (
            f"The CUPED covariates explain nearly all of the outcome's variance{share}, as the "
            "outcome itself or a value measured after assignment would"
        )
    rationale = (
        f"{cause}, so the adjustment can remove the treatment effect and the interval is far "
        "too narrow."
    )
    audit = "confirm every CUPED covariate was measured before assignment (or drop it)"
    if gate is None:
        return Recommendation(
            action="investigate_data_quality",
            rationale=rationale,
            evidence=DecisionEvidence("rule", None),
            next_best_action=f"Before shipping, {audit}.",
            risk_flags=["covariate_leakage_suspected"],
        )
    gate.rationale = f"{gate.rationale} {rationale}"
    gate.next_best_action = f"{gate.next_best_action.removesuffix('.')}; {audit}."
    gate.risk_flags.append("covariate_leakage_suspected")
    return gate


# What each frequentist method's adjusted p-value is. A method missing here must fail rather
# than borrow another's label. A group-sequential p-value is neither fixed-horizon nor always
# valid: it is the repeated p-value from the alpha-spending boundary, valid at the planned looks.
_FREQUENTIST_EVIDENCE_KIND = {
    "fixed": "p_value",
    "sequential": "always_valid_p_value",
    "group-sequential": "repeated_p_value",
}


def _frequentist_evidence_kind(method: str) -> str:
    try:
        return _FREQUENTIST_EVIDENCE_KIND[method]
    except KeyError:
        raise ValueError(
            f"No recommendation evidence kind is defined for method {method!r}; add it to "
            "_FREQUENTIST_EVIDENCE_KIND (and the DecisionEvidence schema) before recommending."
        ) from None


def guardrail_is_inconclusive(g: GuardrailResult) -> bool:
    """A non-inferiority guardrail that neither showed a regression nor ruled one out: it
    holds its variant's ship decision rather than blocking the variant (issue #172)."""
    return g.variant is not None and not g.passed and g.outcome == "inconclusive"


def _hold_inconclusive_winner(
    inp: AnalysisInput,
    rec: Recommendation | None,
    guardrails: list[GuardrailResult] | None,
    *,
    clean_runners_up: list[str] | None = None,
) -> Recommendation | None:
    """Turn ``ship_<v>`` into a hold when a non-inferiority guardrail on ``v`` is inconclusive.

    More data can still settle the guardrail, so sequential and Bayesian runs keep collecting
    (and mention any guardrail-clean qualifying runner-up in ``rationale``). A fixed-horizon
    run has had its one look, so it keeps the control when no clean runner-up qualifies.
    """
    if rec is None or guardrails is None or not rec.action.startswith("ship_"):
        return rec
    winner = rec.action.removeprefix("ship_")
    pending = [g.name for g in guardrails if g.variant == winner and guardrail_is_inconclusive(g)]
    if not pending:
        return rec
    fixed = inp.method == "fixed"
    names = ", ".join(pending)
    runner_up_note = ""
    if not fixed and clean_runners_up:
        if len(clean_runners_up) == 1:
            runner_up_note = f" Guardrail-clean qualifying runner-up: {clean_runners_up[0]}."
        else:
            runner_up_note = (
                f" Guardrail-clean qualifying runners-up: {', '.join(clean_runners_up)}."
            )
    return Recommendation(
        action="do_not_ship" if fixed else "continue_collecting_data",
        rationale=(
            f"{rec.rationale} {GUARDRAIL_HOLD_NOTE} {names} on {winner} are inconclusive."
            f"{runner_up_note}"
        ),
        evidence=rec.evidence,
        next_best_action=(
            "Keep the control, and plan a new fixed-horizon run powered for the guardrail "
            "margin before shipping."
            if fixed
            else "Collect more data until the non-inferiority guardrail(s) pass or fail."
        ),
        risk_flags=[*rec.risk_flags, "guardrail_inconclusive"],
    )


def _recommend_non_inferior(
    inp: AnalysisInput,
    eligible: list[ComparisonResult],
    guardrails: list[GuardrailResult] | None,
    inconclusive_variants: set[str],
    *,
    excluded_note: str,
    excluded: bool,
    undecided_flags: list[str],
) -> Recommendation:
    """Fixed-horizon recommendation under a non-inferiority margin (issue #372).

    Ships the non-inferior treatment with the largest relative lift, otherwise keeps the
    control. The evidence is the deciding bound: the lower bound of the relative interval.
    """
    margin = inp.non_inferiority_margin
    assert margin is not None
    n_comparisons = sum(1 for v in inp.variants if not v.is_control)
    level = interval_level(interval_alpha(inp.alpha, n_comparisons, effective_correction(inp)))
    level_text = f"{100 * level:.6g}%"
    against = f"the margin of {-margin:+.2%}"
    once = " Valid only when evaluated once at the planned experiment end."
    decided = [
        (c, c.non_inferiority.deciding_bound)
        for c in eligible
        if c.non_inferiority is not None and c.non_inferiority.deciding_bound is not None
    ]
    passed = [c for c, bound in decided if bound > -margin]
    losers = [c for c in eligible if c.significant and c.absolute_lift < 0]

    if passed:
        clean = [c for c in passed if c.treatment not in inconclusive_variants]
        winner = max(clean or passed, key=lambda c: c.relative_lift or 0.0)
        held = [
            c.treatment
            for c in passed
            if clean
            and c.treatment in inconclusive_variants
            and (c.relative_lift or 0.0) > (winner.relative_lift or 0.0)
        ]
        assert winner.non_inferiority is not None
        bound = winner.non_inferiority.deciding_bound
        assert bound is not None
        # Superiority is the two-sided test's verdict, not the interval's: on a sparse table
        # Fisher's exact test decides `significant` and no reported interval inverts it.
        superior = (
            " Its test against 0 is also significant, so it beats the control too."
            if winner.significant and winner.absolute_lift > 0
            else ""
        )
        held_note = (
            f" Excluded from shipping because their non-inferiority guardrail(s) are "
            f"inconclusive: {', '.join(held)}."
            if held
            else ""
        )
        rec = Recommendation(
            action=f"ship_{winner.treatment}",
            rationale=(
                f"{winner.treatment} is non-inferior: the lower bound of its "
                f"{level_text} relative interval, {bound:+.2%}, is above {against}.{superior}"
                f"{once}{held_note}{excluded_note}"
            ),
            evidence=DecisionEvidence("relative_ci_low", float(bound)),
            next_best_action=(
                "Roll out gradually and continue guardrail monitoring. "
                "Do not reuse fixed-horizon testing for repeated peeking."
            ),
            risk_flags=(
                ["other_variant_significantly_worse"]
                if any(c is not winner for c in losers)
                else []
            )
            + (["other_variant_guardrail_failure"] if excluded else [])
            + (["guardrail_inconclusive"] if held else []),
        )
        held_rec = _hold_inconclusive_winner(inp, rec, guardrails)
        assert held_rec is not None
        return held_rec

    flags = (
        (["some_variants_significantly_worse"] if losers else [])
        + (["some_variants_guardrail_failure"] if excluded else [])
        + undecided_flags
    )
    if not decided:
        return Recommendation(
            action="do_not_ship",
            rationale=(
                "No treatment has a finite relative interval to test against "
                f"{against} (for example a control mean of 0).{excluded_note}"
            ),
            evidence=DecisionEvidence("rule", None),
            next_best_action="Keep the control; non-inferiority cannot be shown on this data.",
            risk_flags=flags,
        )
    closest, bound = max(decided, key=lambda item: item[1])
    return Recommendation(
        action="do_not_ship",
        rationale=(
            f"No treatment is non-inferior: the highest lower bound of the {level_text} "
            f"relative intervals, {bound:+.2%} ({closest.treatment}), is not above {against}."
            f"{once}{excluded_note}"
        ),
        evidence=DecisionEvidence("relative_ci_low", float(bound)),
        next_best_action=(
            "Keep the control, or plan a larger fixed-horizon run: ablift power --method fixed "
            f"--relative-mde {-margin:g} sizes it conservatively."
        ),
        risk_flags=flags,
    )


def recommend(
    inp: AnalysisInput,
    comparisons: list[ComparisonResult],
    guardrails_passed: bool,
    srm: SrmResult,
    *,
    guardrails: list[GuardrailResult] | None = None,
    decision_e_values: dict[str, float] | None = None,
    stratified: StratifiedResult | None = None,
    cuped: dict[str, Any] | None = None,
    state_compromised: bool = False,
    bayesian_draws: dict[str, np.ndarray] | None = None,
) -> Recommendation | None:
    """``decision_e_values``: the e-values the sequential verdicts were decided on, when they
    are not each comparison's own (the running maxima of a ``--state`` history).
    ``stratified`` and ``cuped`` gate the decision on within-stratum SRM and CUPED covariate
    imbalance, which mean the arms differ in who they hold, and on a CUPED covariate that
    copies or nearly determines the outcome. ``state_compromised`` gates when a ``--state``
    history has been compromised by a ``--force`` look."""
    rec = _recommend(
        inp,
        comparisons,
        guardrails_passed,
        srm,
        guardrails=guardrails,
        decision_e_values=decision_e_values,
        stratified=stratified,
        cuped=cuped,
        state_compromised=state_compromised,
        bayesian_draws=bayesian_draws,
    )
    if rec is not None and inp.variants:
        control_arm, _ = _split_arms(inp.variants)
        if (
            expected_loss_scale_mismatch(inp, control_arm)
            and "expected_loss_scale_mismatch" not in rec.risk_flags
        ):
            rec.risk_flags.append("expected_loss_scale_mismatch")
    return rec


def _recommend(
    inp: AnalysisInput,
    comparisons: list[ComparisonResult],
    guardrails_passed: bool,
    srm: SrmResult,
    *,
    guardrails: list[GuardrailResult] | None = None,
    decision_e_values: dict[str, float] | None = None,
    stratified: StratifiedResult | None = None,
    cuped: dict[str, Any] | None = None,
    state_compromised: bool = False,
    bayesian_draws: dict[str, np.ndarray] | None = None,
) -> Recommendation | None:
    if not inp.decision_policy.enabled:
        return None
    if inp.method == "bayesian" and inp.decision_policy.thresholds is None:
        return None

    # A guardrail that is only inconclusive has not failed (issue #172).
    only_inconclusive = guardrails is not None and all(
        g.passed or guardrail_is_inconclusive(g) for g in guardrails
    )
    guardrail_flags = (
        []
        if guardrails_passed
        else ["guardrail_inconclusive"]
        if only_inconclusive
        else ["guardrail_failure"]
    )
    if not srm.passed:
        return Recommendation(
            action="investigate_data_quality",
            rationale="SRM check failed; assignment or tracking may be biased.",
            evidence=DecisionEvidence("srm_p_value", float(srm.p_value)),
            next_best_action="Audit randomization, traffic filters, and event logging before shipping.",
            risk_flags=["srm_detected", *guardrail_flags],
        )
    unit_flags = _unit_risk_flags(inp.input_interpretation)
    if unit_flags:
        return Recommendation(
            action="investigate_data_quality",
            rationale=(
                "Units repeat within an arm or appear in more than one arm, so rows are not "
                "independent units assigned to one arm."
            ),
            evidence=DecisionEvidence("rule", None),
            next_best_action=(
                "Deduplicate exposures and drop or audit units seen in both arms before shipping."
            ),
            risk_flags=unit_flags + guardrail_flags,
        )
    imbalance = _covariate_leakage(
        cuped, _assignment_imbalance(stratified, cuped, inp.input_interpretation)
    )
    if imbalance is not None:
        imbalance.risk_flags.extend(guardrail_flags)
        return imbalance
    if state_compromised:
        bayesian = inp.method == "bayesian"
        return Recommendation(
            action="investigate_data_quality",
            rationale=(
                "This look was forced past a visitor decrease in the --state ledger "
                "(state_mismatch): its counts do not continue the earlier looks."
                if bayesian
                else "The --state look history was compromised by a look forced past a mismatch "
                "(state_mismatch), so the sequential error bound no longer holds."
            ),
            evidence=DecisionEvidence("rule", None),
            next_best_action=(
                "Confirm a restatement (deduplication, bot filtering) explains the lower counts "
                "before shipping; the next look is compared with this look's counts."
                if bayesian
                else "Audit the forced look in the state file and start a new state file with "
                "consistent cumulative data and settings before shipping."
            ),
            risk_flags=["state_mismatch", *guardrail_flags],
        )

    if guardrails is None:
        global_guardrail_failed = not guardrails_passed
        blocked_variants: set[str] = set()
        inconclusive_variants: set[str] = set()
    else:
        global_guardrail_failed = any(g.variant is None and not g.passed for g in guardrails)
        blocked_variants = {
            g.variant
            for g in guardrails
            if g.variant is not None and not g.passed and not guardrail_is_inconclusive(g)
        }
        inconclusive_variants = {
            g.variant
            for g in guardrails
            if g.variant is not None
            and guardrail_is_inconclusive(g)
            and g.variant not in blocked_variants
        }
        if (
            not guardrails_passed
            and not global_guardrail_failed
            and not blocked_variants
            and not only_inconclusive
        ):
            global_guardrail_failed = True

    if global_guardrail_failed:
        return Recommendation(
            action="do_not_ship",
            rationale="One or more guardrails failed. Keep test running or roll back.",
            # Legacy threshold guardrails are deterministic rules, not statistical tests.
            evidence=DecisionEvidence("rule", None),
            next_best_action="Fix guardrail regressions or reduce impact before re-testing.",
            risk_flags=["guardrail_failure"],
        )

    eligible = [c for c in comparisons if c.treatment not in blocked_variants]
    excluded = [c.treatment for c in comparisons if c.treatment in blocked_variants]

    if not eligible:
        return Recommendation(
            action="do_not_ship",
            rationale=(
                f"All treatments failed guardrails ({', '.join(excluded)}). "
                "Keep test running or roll back."
            ),
            evidence=DecisionEvidence("rule", None),
            next_best_action="Fix guardrail regressions or reduce impact before re-testing.",
            risk_flags=["guardrail_failure"],
        )

    excluded_note = (
        f" Excluded due to guardrail failure: {', '.join(excluded)}." if excluded else ""
    )

    # An ARPU arm with fewer than 2 visitors (or facing such a control) has no variance
    # estimate, so it neither decides nor blocks a decision in any method (issue #243).
    control_arm, treatment_arms = _split_arms(inp.variants)
    undecidable = (
        {t.name for t in treatment_arms if control_arm.visitors < 2 or t.visitors < 2}
        if inp.primary_metric == "arpu" and not _has_cuped(inp.variants)
        else set()
    )
    undecided = [c.treatment for c in eligible if c.treatment in undecidable]
    eligible = [c for c in eligible if c.treatment not in undecidable]
    if undecided:
        excluded_note += f" Not decided (fewer than 2 visitors per arm): {', '.join(undecided)}."
    undecided_flags = ["insufficient_arpu_variance"] if undecided else []
    if not eligible:
        return Recommendation(
            action="continue_collecting_data",
            rationale=f"ARPU variance cannot be estimated for any treatment.{excluded_note}",
            evidence=DecisionEvidence("rule", None),
            next_best_action="Collect at least 2 visitors per arm before making a decision.",
            risk_flags=(["some_variants_guardrail_failure"] if excluded else []) + undecided_flags,
        )

    if inp.non_inferiority_margin is not None:
        return _recommend_non_inferior(
            inp,
            eligible,
            guardrails,
            inconclusive_variants,
            excluded_note=excluded_note,
            excluded=bool(excluded),
            undecided_flags=undecided_flags,
        )

    rope_ctx: tuple[str, float, float] | None = None
    if inp.rope is not None:
        rope_ctx = ("absolute", float(inp.rope[0]), float(inp.rope[1]))
    elif inp.relative_rope is not None:
        rope_ctx = ("relative", float(inp.relative_rope[0]), float(inp.relative_rope[1]))

    def _rope_label() -> str:
        assert rope_ctx is not None
        scale, low, high = rope_ctx
        if scale == "relative":
            return f"relative ROPE [{low:+.2%}, {high:+.2%}]"
        return f"ROPE [{low:g}, {high:g}]"

    def _rope_futility_rationale(
        non_losing: list[ComparisonResult],
        *,
        had_losers: bool,
        stat_winners: list[ComparisonResult],
    ) -> str:
        label = _rope_label()
        if not had_losers and all(c.rope_status == "equivalent" for c in non_losing):
            if stat_winners:
                names = ", ".join(c.treatment for c in stat_winners)
                return (
                    f"{names} beat control, but the entire interval "
                    f"lies inside {label} (practically equivalent to control).{excluded_note}"
                )
            return (
                f"Every treatment's interval lies inside {label} "
                f"(practically equivalent to control).{excluded_note}"
            )
        if stat_winners:
            names = ", ".join(c.treatment for c in stat_winners)
            return (
                f"{names} beat control, but no treatment's interval "
                f"extends above the upper bound of {label} (futile).{excluded_note}"
            )
        return (
            f"No remaining treatment's interval extends above the upper bound of {label} "
            f"(futile).{excluded_note}"
        )

    if inp.method == "bayesian":
        assert inp.decision_policy.thresholds is not None
        prob_threshold = inp.decision_policy.thresholds.bayes_prob_beats_control
        loss_threshold = expected_loss_cutoff(inp, control_arm)

        pairwise_winners = [
            c
            for c in eligible
            if c.probability_beats_control is not None
            and c.expected_loss is not None
            and c.probability_beats_control > 0.5
            and c.probability_beats_control >= prob_threshold
            and loss_threshold is not None
            and c.expected_loss <= loss_threshold
        ]
        # Measure multi-arm regret only against arms that themselves pass the pairwise bar
        # (plus control), so a tiny noisy arm cannot block a clear winner (#305). For a single
        # pairwise winner (including all 2-arm A/B tests), regret against {control, candidate}
        # is identically its pairwise expected_loss.
        candidate_losses: dict[str, float | None] = {}
        if len(pairwise_winners) == 1:
            only = pairwise_winners[0]
            candidate_losses[only.treatment] = only.expected_loss
        elif len(pairwise_winners) == len(comparisons):
            for c in pairwise_winners:
                candidate_losses[c.treatment] = c.multi_arm_expected_loss
        elif len(pairwise_winners) >= 2:
            if (
                bayesian_draws is not None
                and control_arm.name in bayesian_draws
                and all(c.treatment in bayesian_draws for c in pairwise_winners)
            ):
                candidate_losses.update(
                    _subset_multi_arm_expected_loss(
                        bayesian_draws,
                        control_arm.name,
                        [c.treatment for c in pairwise_winners],
                    )
                )
            else:
                for c in pairwise_winners:
                    candidate_losses[c.treatment] = c.multi_arm_expected_loss

        stat_winners = [
            c
            for c in pairwise_winners
            if (loss := candidate_losses.get(c.treatment)) is None
            or (loss_threshold is not None and loss <= loss_threshold)
        ]
        if rope_ctx is None:
            qualifying_winners = stat_winners
        else:
            qualifying_winners = [
                c
                for c in stat_winners
                if c.rope_status not in {"equivalent", "futile", "below_rope", "undefined"}
                and c.probability_above_rope is not None
                and c.probability_above_rope >= 0.5
            ]
        if qualifying_winners:
            ordered_winners = sorted(
                qualifying_winners,
                key=lambda x: (
                    candidate_losses[x.treatment]
                    if candidate_losses.get(x.treatment) is not None
                    else (
                        x.multi_arm_expected_loss
                        if x.multi_arm_expected_loss is not None
                        else (x.expected_loss if x.expected_loss is not None else float("inf"))
                    ),
                    -(x.probability_beats_control or 0.0),
                    -x.absolute_lift,
                ),
            )
            winner = ordered_winners[0]
            clean_runners_up = [
                c.treatment for c in ordered_winners[1:] if c.treatment not in inconclusive_variants
            ]
            multi_arm_detail = (
                f", P(best)={winner.probability_best:.3f}, "
                f"multi_arm_expected_loss={winner.multi_arm_expected_loss:.6f}"
                if len(comparisons) > 1
                and winner.probability_best is not None
                and winner.multi_arm_expected_loss is not None
                else ""
            )
            # Arms that fail the pairwise bar inflate multi_arm_expected_loss without gating
            # the ship, so name the regret the gate used too.
            gated_regret = candidate_losses.get(winner.treatment)
            if (
                multi_arm_detail
                and gated_regret is not None
                and len(pairwise_winners) < len(comparisons)
            ):
                multi_arm_detail += f", regret vs control and qualifying arms={gated_regret:.6f}"
            rope_detail = (
                f", P(above ROPE)={winner.probability_above_rope:.3f}"
                if rope_ctx is not None and winner.probability_above_rope is not None
                else ""
            )
            rope_inconclusive_note = (
                f" The posterior median cleared the upper bound of {_rope_label()} "
                "(P(above ROPE) >= 0.5), but the credible interval still overlaps the ROPE "
                "(rope_status is inconclusive)."
                if rope_ctx is not None and winner.rope_status == "inconclusive"
                else ""
            )
            rec = Recommendation(
                action=f"ship_{winner.treatment}",
                rationale=(
                    f"{winner.treatment} passes Bayesian thresholds "
                    f"(P(win)={winner.probability_beats_control:.3f}, "
                    f"expected_loss={winner.expected_loss:.6f}{multi_arm_detail}{rope_detail})."
                    f"{rope_inconclusive_note}{excluded_note}"
                ),
                evidence=DecisionEvidence(
                    "probability_beats_control", float(winner.probability_beats_control or 0.0)
                ),
                next_best_action="Roll out gradually and monitor guardrails.",
                risk_flags=["other_variant_guardrail_failure"] if excluded else [],
            )
            return _hold_inconclusive_winner(
                inp, rec, guardrails, clean_runners_up=clean_runners_up
            )

        qualifying_losers = [
            c
            for c in eligible
            if c.probability_beats_control is not None
            and c.expected_loss is not None
            and c.probability_beats_control < 0.5
            and c.probability_beats_control <= (1.0 - prob_threshold)
            and c.expected_loss > 0
        ]
        if qualifying_losers and len(qualifying_losers) == len(eligible):
            if len(qualifying_losers) == 1:
                loser = qualifying_losers[0]
                rationale = (
                    f"{loser.treatment} is unlikely to beat control "
                    f"(P(win)={loser.probability_beats_control:.3f}, "
                    f"expected_loss={loser.expected_loss:.6f}).{excluded_note}"
                )
            else:
                worst = min(
                    qualifying_losers,
                    key=lambda x: (
                        x.probability_beats_control
                        if x.probability_beats_control is not None
                        else 1.0,
                        -(x.expected_loss or 0.0),
                    ),
                )
                rationale = (
                    f"Every treatment is unlikely to beat control "
                    f"(worst: {worst.treatment}, "
                    f"P(win)={worst.probability_beats_control:.3f}, "
                    f"expected_loss={worst.expected_loss:.6f}).{excluded_note}"
                )
            max_p_win = max(c.probability_beats_control or 0.0 for c in qualifying_losers)
            return Recommendation(
                action="do_not_ship",
                rationale=rationale,
                evidence=DecisionEvidence("probability_beats_control", float(max_p_win)),
                next_best_action="Keep the control, or redefine the metric and test design before rerunning.",
                risk_flags=["guardrail_failure"] if excluded else [],
            )

        leading_prob = max(
            (
                c.probability_beats_control
                for c in eligible
                if c.probability_beats_control is not None
            ),
            default=0.5,
        )
        risk_flags = (["some_variants_guardrail_failure"] if excluded else []) + undecided_flags
        if rope_ctx is not None:
            loser_names = {c.treatment for c in qualifying_losers}
            non_losing = [c for c in eligible if c.treatment not in loser_names]
            if non_losing and all(
                c.rope_status in {"equivalent", "futile", "below_rope"} for c in non_losing
            ):
                return Recommendation(
                    action="do_not_ship",
                    rationale=_rope_futility_rationale(
                        non_losing,
                        had_losers=bool(qualifying_losers),
                        stat_winners=stat_winners,
                    ),
                    evidence=DecisionEvidence("probability_beats_control", float(leading_prob)),
                    next_best_action=(
                        "Keep the control; the credible interval rules out any practically "
                        "meaningful lift above the ROPE."
                    ),
                    risk_flags=risk_flags,
                )
            if (
                rope_ctx[0] == "relative"
                and non_losing
                and all(c.rope_status == "undefined" for c in non_losing)
            ):
                return Recommendation(
                    action="continue_collecting_data",
                    rationale=(
                        f"{_rope_label()} is undefined because the control value is 0 (or its "
                        f"relative interval is unbounded), so no treatment can be evaluated "
                        f"against it.{excluded_note}"
                    ),
                    evidence=DecisionEvidence("probability_beats_control", float(leading_prob)),
                    next_best_action=(
                        "Collect more data until the control value is stably non-zero, or set "
                        "an absolute --rope in metric units."
                    ),
                    risk_flags=[*risk_flags, "relative_rope_undefined"],
                )
            if stat_winners:
                return Recommendation(
                    action="continue_collecting_data",
                    rationale=(
                        f"Bayesian thresholds against 0 were met, but no treatment cleared the "
                        f"upper bound of {_rope_label()} (P(above ROPE) < 0.5) while the "
                        f"credible interval still extends above it.{excluded_note}"
                    ),
                    evidence=DecisionEvidence("probability_beats_control", float(leading_prob)),
                    next_best_action=(
                        "Decide once at a sample size planned in advance (ablift duration "
                        "--method bayesian); for repeated looks use --method sequential --state."
                    ),
                    risk_flags=risk_flags,
                )
        if loss_threshold is None:
            return Recommendation(
                action="continue_collecting_data",
                rationale=(
                    "max_relative_expected_loss is undefined because the control value is 0, "
                    f"so no treatment can meet the expected-loss threshold.{excluded_note}"
                ),
                evidence=DecisionEvidence("probability_beats_control", float(leading_prob)),
                next_best_action=(
                    "Collect data until the control value is non-zero, or set an absolute "
                    "max_expected_loss in metric units."
                ),
                risk_flags=[*risk_flags, "relative_expected_loss_undefined"],
            )
        if pairwise_winners and not stat_winners:
            hold_rationale = (
                "Pairwise Bayesian thresholds against control were met, but no treatment "
                "met the multi-arm expected-loss threshold (regret against competing "
                f"variants remains above the cutoff).{excluded_note}"
            )
        else:
            hold_rationale = (
                f"Bayesian confidence or expected loss thresholds were not met.{excluded_note}"
            )
        return Recommendation(
            action="continue_collecting_data",
            rationale=hold_rationale,
            evidence=DecisionEvidence("probability_beats_control", float(leading_prob)),
            # Stopping at the first look that meets the thresholds ships null changes far more
            # often than deciding once (#176), so the advice names a single planned look.
            next_best_action=(
                "Decide once at a sample size planned in advance (ablift duration --method "
                "bayesian); for repeated looks use --method sequential --state."
            ),
            risk_flags=risk_flags,
        )

    # Fixed-horizon and sequential share the decision logic; only the evidence and the advice
    # differ, because a fixed-horizon test is valid for one planned look only.
    fixed = inp.method == "fixed"
    p_kind = _frequentist_evidence_kind(inp.method)

    def e_evidence(c: ComparisonResult) -> str:
        decided = decision_e_values.get(c.treatment) if decision_e_values else None
        if decided is not None and decided != c.e_value:
            return (
                f"running max e-value={decided:.3f} >= threshold={c.e_threshold:.1f}; "
                f"this look's e-value={c.e_value:.3f}"
            )
        return f"e-value={c.e_value:.3f} >= threshold={c.e_threshold:.1f}"

    stat_winners = [c for c in eligible if c.significant and c.absolute_lift > 0]
    losers = [c for c in eligible if c.significant and c.absolute_lift < 0]

    if rope_ctx is None:
        winners = stat_winners
    else:
        scale, _, rope_high = rope_ctx

        def _rope_est(c: ComparisonResult) -> float | None:
            return c.relative_lift if scale == "relative" else c.absolute_lift

        winners = [
            c
            for c in stat_winners
            if c.rope_status not in {"equivalent", "futile", "below_rope", "undefined"}
            and (est := _rope_est(c)) is not None
            and est >= rope_high
        ]

    if winners:
        held_note = ""
        held_flags: list[str] = []
        clean_runners_up: list[str] | None = None
        if fixed:
            clean_winners = [c for c in winners if c.treatment not in inconclusive_variants]
            if clean_winners:
                winner = max(clean_winners, key=lambda x: x.absolute_lift)
                held_leaders = sorted(
                    [
                        c
                        for c in winners
                        if c.treatment in inconclusive_variants
                        and c.absolute_lift >= winner.absolute_lift
                    ],
                    key=lambda x: -x.absolute_lift,
                )
                if held_leaders and guardrails is not None:
                    if len(held_leaders) == 1:
                        h = held_leaders[0]
                        pending = [
                            g.name
                            for g in guardrails
                            if g.variant == h.treatment and guardrail_is_inconclusive(g)
                        ]
                        gr_names = ", ".join(pending)
                        held_note = (
                            f" Leader {h.treatment} was excluded from shipping "
                            f"because non-inferiority guardrail(s) {gr_names} are inconclusive."
                        )
                    else:
                        parts = []
                        for h in held_leaders:
                            pending = [
                                g.name
                                for g in guardrails
                                if g.variant == h.treatment and guardrail_is_inconclusive(g)
                            ]
                            gr_names = ", ".join(pending)
                            parts.append(f"{h.treatment} ({gr_names})" if gr_names else h.treatment)
                        held_note = (
                            " Leaders excluded from shipping due to inconclusive "
                            f"non-inferiority guardrail(s): {', '.join(parts)}."
                        )
                    held_flags = ["guardrail_inconclusive"]
            else:
                winner = max(winners, key=lambda x: x.absolute_lift)
        else:
            ordered_winners = sorted(winners, key=lambda x: -x.absolute_lift)
            winner = ordered_winners[0]
            clean_runners_up = [
                c.treatment for c in ordered_winners[1:] if c.treatment not in inconclusive_variants
            ]
        if rope_ctx is None:
            rope_cleared = ""
        elif winner.rope_status == "inconclusive":
            rope_cleared = (
                f" The point estimate cleared the upper bound of {_rope_label()}, "
                "but the confidence interval still overlaps the ROPE "
                "(rope_status is inconclusive)."
            )
        else:
            rope_cleared = f" Lift also cleared the upper bound of {_rope_label()}."
        evidence = (
            f"Fixed-horizon significance reached for {winner.treatment} "
            f"(adjusted p={winner.p_value:.6g} <= alpha={inp.alpha:g}).{rope_cleared} "
            "Valid only when evaluated once at the planned experiment end."
            if fixed
            else f"mSPRT significance reached for {winner.treatment} ({e_evidence(winner)})."
            f"{rope_cleared}"
        )
        rec = Recommendation(
            action=f"ship_{winner.treatment}",
            rationale=evidence + held_note + excluded_note,
            evidence=DecisionEvidence(p_kind, float(winner.p_value or 0.0)),
            next_best_action=(
                "Roll out gradually and continue guardrail monitoring. "
                "Do not reuse fixed-horizon testing for repeated peeking."
                if fixed
                else "Roll out gradually and continue guardrail monitoring."
            ),
            risk_flags=(["other_variant_significantly_worse"] if losers else [])
            + (["other_variant_guardrail_failure"] if excluded else [])
            + held_flags,
        )
        return _hold_inconclusive_winner(inp, rec, guardrails, clean_runners_up=clean_runners_up)

    if losers and len(losers) == len(eligible):
        worst = min(losers, key=lambda x: x.absolute_lift)
        evidence = (
            f"Fixed-horizon significant negative lift detected for every treatment "
            f"(worst: {worst.treatment}, adjusted p={worst.p_value:.6g} "
            f"<= alpha={inp.alpha:g}). "
            "Valid only when evaluated once at the planned experiment end."
            if fixed
            else f"Significant negative lift detected for every treatment "
            f"(worst: {worst.treatment}, {e_evidence(worst)})."
        )
        return Recommendation(
            action="do_not_ship" if fixed else "stop_and_rollback",
            rationale=evidence + excluded_note,
            evidence=DecisionEvidence(p_kind, float(max(c.p_value or 0.0 for c in losers))),
            next_best_action=(
                "Keep the control and investigate adverse drivers before re-testing."
                if fixed
                else "Roll back treatments and investigate adverse drivers."
            ),
            risk_flags=["guardrail_failure"] if excluded else [],
        )

    # The leading comparison among treatments that are not significantly worse: there are no
    # winners here, so its p-value stays above alpha unless a ROPE gate held a statistically
    # significant arm. A significant loser's p-value would sit below alpha on an action that
    # did not act on it.
    not_losing = [c for c in eligible if not (c.significant and c.absolute_lift < 0)]
    best_p = min((c.p_value for c in not_losing if c.p_value is not None), default=1.0)
    base_flags = (
        (["some_variants_significantly_worse"] if losers else [])
        + (["some_variants_guardrail_failure"] if excluded else [])
        + undecided_flags
    )

    if rope_ctx is not None:
        if not_losing and all(
            c.rope_status in {"equivalent", "futile", "below_rope"} for c in not_losing
        ):
            return Recommendation(
                action="do_not_ship",
                rationale=_rope_futility_rationale(
                    not_losing, had_losers=bool(losers), stat_winners=stat_winners
                ),
                evidence=DecisionEvidence(p_kind, float(best_p)),
                next_best_action=(
                    "Keep the control; the confidence interval rules out any practically "
                    "meaningful lift above the ROPE."
                ),
                risk_flags=base_flags,
            )
        if (
            rope_ctx[0] == "relative"
            and not_losing
            and all(c.rope_status == "undefined" for c in not_losing)
        ):
            return Recommendation(
                action="do_not_ship" if fixed else "continue_collecting_data",
                rationale=(
                    f"{_rope_label()} is undefined because the control value is 0 (or its "
                    f"relative confidence interval is unbounded), so no treatment can be "
                    f"evaluated against it.{excluded_note}"
                ),
                evidence=DecisionEvidence(p_kind, float(best_p)),
                next_best_action=(
                    "Keep the control, or re-evaluate with an absolute --rope in metric units."
                    if fixed
                    else "Collect more data until the control value is stably non-zero, or set "
                    "an absolute --rope in metric units."
                ),
                risk_flags=[*base_flags, "relative_rope_undefined"],
            )
        if stat_winners:
            names = ", ".join(c.treatment for c in stat_winners)
            return Recommendation(
                action="do_not_ship" if fixed else "continue_collecting_data",
                rationale=(
                    f"{names} reached statistical significance against 0 (min adjusted "
                    f"p={best_p:.6g} <= alpha={inp.alpha:g}), but the estimated lift did not "
                    f"clear the upper bound of {_rope_label()} while the confidence interval "
                    f"still extends above it.{excluded_note}"
                ),
                evidence=DecisionEvidence(p_kind, float(best_p)),
                next_best_action=(
                    "Keep the control rather than shipping a lift below the minimum meaningful "
                    "threshold; plan a new run if a larger effect is expected."
                    if fixed
                    else "Collect more data to see whether lift clears the ROPE upper bound or "
                    "falls inside it."
                ),
                risk_flags=base_flags,
            )

    return Recommendation(
        action="do_not_ship" if fixed else "continue_collecting_data",
        rationale=(
            f"No treatment reached fixed-horizon significance at the planned look "
            f"(min adjusted p={best_p:.6g} > alpha={inp.alpha:g}). "
            "Fixed-horizon results are only valid for a single planned evaluation."
            if fixed
            else "mSPRT significance threshold not reached yet; it is safe to keep looking."
        )
        + excluded_note,
        evidence=DecisionEvidence(p_kind, float(best_p)),
        next_best_action=(
            "Keep the control rather than peeking repeatedly; use --method sequential "
            "for continuous monitoring or plan a new fixed-horizon run."
            if fixed
            else "Collect more data and re-run; the always-valid test controls the error rate "
            "no matter how often you look."
        ),
        risk_flags=base_flags,
    )

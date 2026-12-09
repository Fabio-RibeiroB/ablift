"""Analysis orchestration: ``analyze`` runs the parsing, CUPED, comparison, and decision steps.

The statistics live in focused modules (``parsing``, ``comparison``, ``frequentist``,
``bayesian``, ``stratified``, ``decision``). Imports written ``name as name`` are re-exports,
so callers can keep importing those names from ``ablift.engine``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .bayesian import _custom_nig_prior_dict, _reference_nig_prior_dict
from .bayesian import sample_mean_posterior_from_moments as sample_mean_posterior_from_moments
from .bayesian_looks import BayesianLookHistory
from .comparison import attach_non_inferiority, attach_rope_status
from .decision import (
    _run_metric_comparisons,
    effective_expected_loss_threshold,
    evaluate_aa_check,
    evaluate_guardrails,
    evaluate_secondary_metrics,
    expected_loss_cutoff,
    guardrail_is_inconclusive,
    recommend,
)
from .frequentist import _apply_correction as _apply_correction
from .frequentist import _decide_on_e_values, _is_sparse_table, evaluate_srm, interval_alpha
from .frequentist import adjusted_difference_se as adjusted_difference_se
from .frequentist import always_valid_ci_margin as always_valid_ci_margin
from .frequentist import fisher_exact_p_value as fisher_exact_p_value
from .frequentist import mean_and_var_from_aggregates as mean_and_var_from_aggregates
from .frequentist import msprt_statistic as msprt_statistic
from .frequentist import newcombe_diff_ci as newcombe_diff_ci
from .frequentist import per_comparison_alpha as per_comparison_alpha
from .frequentist import raw_p_values as raw_p_values
from .frequentist import sequential_conversion_se as sequential_conversion_se
from .frequentist import student_t_ppf as student_t_ppf
from .frequentist import student_t_two_sided_p as student_t_two_sided_p
from .frequentist import two_proportion_test as two_proportion_test
from .frequentist import welch_t_test_from_moments as welch_t_test_from_moments
from .group_sequential import GroupSequentialHistory
from .models import (
    SCHEMA_VERSION,
    AnalysisInput,
    AnalysisResult,
    AnalysisSettings,
    CrossFitCupedPayload,
    DecisionPolicy,
)
from .parsing import DEFAULT_RANDOM_SEED as DEFAULT_RANDOM_SEED
from .parsing import DEFAULT_SAMPLES as DEFAULT_SAMPLES
from .parsing import MAX_POSTERIOR_DRAWS as MAX_POSTERIOR_DRAWS
from .parsing import SUPPORTED_METRICS as SUPPORTED_METRICS
from .parsing import (
    _has_cuped,
    _has_multi_cuped,
    _has_single_cuped,
    _input_risk_flags,
    _ordered_stratum_variants,
    _public_interpretation,
    _require_finite_float,
    _split_arms,
    _uses_random_seed,
    _validate_look_id,
    compute_input_hash,
    effective_correction,
    validate_input,
)
from .parsing import _parse_payload as _parse_payload
from .parsing import parse_payload as parse_payload
from .parsing import resolve_expected_proportions as resolve_expected_proportions
from .stats import (
    CORRECTION_ERROR_RATES,
    CupedArm,
    CupedSums,
    MultiCupedSums,
    aggregated_arpu_tail_diagnostics,
    compute_cuped_adjustment,
    compute_multivariate_cuped_adjustment,
    compute_row_level_cuped,
    interval_level,
    validate_covariate_names,
)
from .stats import chi2_survival as chi2_survival
from .stratified import evaluate_stratified

if TYPE_CHECKING:
    from .state import LookHistory


def _load_cross_fit_cuped(
    inp: AnalysisInput,
) -> tuple[dict[str, CupedArm], dict[str, Any]] | None:
    raw = inp.cross_fit_cuped
    if raw is None:
        return None
    if not isinstance(raw, CrossFitCupedPayload):
        raise ValueError("Invalid cross-fitted CUPED payload.")
    raw_arms = raw.arms
    raw_diag = raw.diagnostics
    if not isinstance(raw_arms, dict) or not isinstance(raw_diag, dict):
        raise ValueError("Invalid cross-fitted CUPED payload.")
    arms: dict[str, CupedArm] = {}
    for variant in inp.variants:
        entry = raw_arms.get(variant.name)
        if not isinstance(entry, dict):
            raise ValueError(
                f"Cross-fitted CUPED is missing precomputed moments for variant {variant.name!r}."
            )
        mean = _require_finite_float(entry.get("mean"), f"cuped[{variant.name}].mean")
        var = _require_finite_float(entry.get("var"), f"cuped[{variant.name}].var")
        ss = _require_finite_float(entry.get("ss"), f"cuped[{variant.name}].ss")
        theta_x_se = _require_finite_float(
            entry.get("theta_x_se", 0.0), f"cuped[{variant.name}].theta_x_se"
        )
        n_val = entry.get("n")
        if isinstance(n_val, bool) or not isinstance(n_val, int) or n_val != variant.visitors:
            raise ValueError(
                f"Cross-fitted CUPED count for variant {variant.name!r} does not match visitors."
            )
        if var < 0.0 or ss < 0.0 or theta_x_se < 0.0:
            raise ValueError(
                f"Cross-fitted CUPED variance/SS must be non-negative for variant {variant.name!r}."
            )
        loading = tuple(
            _require_finite_float(a, f"cuped[{variant.name}].pool_loading")
            for a in entry.get("pool_loading", ())
        )
        control_cov = _require_finite_float(
            entry.get("control_cov", 0.0), f"cuped[{variant.name}].control_cov"
        )
        control_spread = _require_finite_float(
            entry.get("control_spread", 0.0), f"cuped[{variant.name}].control_spread"
        )
        if control_spread < 0.0:
            raise ValueError(
                f"Cross-fitted CUPED control_spread must be non-negative for variant "
                f"{variant.name!r}."
            )
        arms[variant.name] = CupedArm(
            mean,
            var,
            ss,
            n_val,
            theta_x_se,
            loading,
            control_cov=control_cov,
            control_spread=control_spread,
        )
    return arms, dict(raw_diag)


def _compute_cuped_for_input(
    inp: AnalysisInput,
) -> tuple[dict[str, CupedArm], dict[str, Any]]:
    if inp.primary_metric not in {"conversion_rate", "arpu"}:
        raise ValueError(
            "CUPED variance reduction is supported for 'conversion_rate' and 'arpu' "
            f"primary metrics, not {inp.primary_metric!r}."
        )
    names = [v.name for v in inp.variants]
    if len(set(names)) != len(names):
        raise ValueError("CUPED requires unique variant names.")

    has_single = _has_single_cuped(inp.variants)
    has_multi = _has_multi_cuped(inp.variants)
    if has_single and has_multi:
        raise ValueError(
            "Cannot mix single-covariate CUPED fields (covariate_sum, covariate_sum_squares, "
            "outcome_covariate_sum) with multi-covariate CUPED fields (covariate_sums, "
            "covariate_gram, outcome_covariate_sums)."
        )

    if has_multi:
        multi_entries: list[MultiCupedSums] = []
        for variant in inp.variants:
            if (
                variant.covariate_sums is None
                or variant.covariate_gram is None
                or variant.outcome_covariate_sums is None
            ):
                raise ValueError(
                    "Multivariate CUPED requires covariate_sums, covariate_gram, and "
                    f"outcome_covariate_sums for every variant (incomplete for {variant.name!r})."
                )
            if inp.primary_metric == "conversion_rate":
                y_sum = y_sum_sq = float(variant.conversions)
            else:
                y_sum = float(variant.revenue_sum or 0.0)
                y_sum_sq = float(variant.revenue_sum_squares or 0.0)
            multi_entries.append(
                MultiCupedSums(
                    name=variant.name,
                    is_control=variant.is_control,
                    n=variant.visitors,
                    y_sum=y_sum,
                    y_sum_sq=y_sum_sq,
                    x_sums=variant.covariate_sums,
                    x_gram=variant.covariate_gram,
                    xy_sums=variant.outcome_covariate_sums,
                )
            )
        return _adjust_cuped(inp, multi_entries)

    if inp.covariate_names is not None:
        validate_covariate_names(inp.covariate_names, 1)

    entries: list[CupedSums] = []
    for variant in inp.variants:
        if (
            variant.covariate_sum is None
            or variant.covariate_sum_squares is None
            or variant.outcome_covariate_sum is None
        ):
            raise ValueError(
                f"CUPED requires covariate_sum, covariate_sum_squares, and "
                f"outcome_covariate_sum for every variant (incomplete for {variant.name!r})."
            )
        if inp.primary_metric == "conversion_rate":
            y_sum = y_sum_sq = float(variant.conversions)
        else:
            y_sum = float(variant.revenue_sum or 0.0)
            y_sum_sq = float(variant.revenue_sum_squares or 0.0)
        entries.append(
            CupedSums(
                name=variant.name,
                is_control=variant.is_control,
                n=variant.visitors,
                y_sum=y_sum,
                y_sum_sq=y_sum_sq,
                x_sum=variant.covariate_sum,
                x_sum_sq=variant.covariate_sum_squares,
                xy_sum=variant.outcome_covariate_sum,
            )
        )
    return _adjust_cuped(inp, entries)


def _adjust_cuped(
    inp: AnalysisInput, entries: list[CupedSums] | list[MultiCupedSums]
) -> tuple[dict[str, CupedArm], dict[str, Any]]:
    """Adjust from the raw rows' centred moments when present, else from the aggregates.

    Cross-fitted results replace the in-sample ones, which are computed first either way so
    that inconsistent or oversized inputs are rejected by name.
    """
    rows = inp.cuped_row_moments
    if rows is not None:
        in_sample = compute_row_level_cuped(
            entries, rows.covariate_origin, rows.arms, covariate_names=inp.covariate_names
        )
    elif _has_multi_cuped(inp.variants):
        in_sample = compute_multivariate_cuped_adjustment(
            cast("list[MultiCupedSums]", entries), covariate_names=inp.covariate_names
        )
    else:
        in_sample = compute_cuped_adjustment(cast("list[CupedSums]", entries))
    cross_fit = _load_cross_fit_cuped(inp)
    arms, diagnostics = in_sample if cross_fit is None else cross_fit
    copies = inp.input_interpretation.get("covariates_equal_to_outcome")
    if isinstance(copies, list) and copies:
        # Raw covariate cells equal to the outcome (row-level input): a copy that capping the
        # outcome or filling blanks keeps below the explained-variance threshold.
        diagnostics = {
            **diagnostics,
            "covariate_leakage_suspected": True,
            "covariates_equal_to_outcome": [str(c) for c in copies],
        }
    return arms, diagnostics


def _resolve_arpu_tail_diagnostics(
    inp: AnalysisInput,
    input_interpretation: dict[str, Any],
) -> dict[str, Any] | None:
    if inp.primary_metric != "arpu":
        return None
    tail_diag = input_interpretation.get("arpu_tail_diagnostics")
    if isinstance(tail_diag, dict):
        return tail_diag
    return aggregated_arpu_tail_diagnostics(
        [
            (
                v.name,
                v.visitors,
                float(v.revenue_sum or 0.0),
                float(v.revenue_sum_squares or 0.0),
            )
            for v in inp.variants
        ]
    )


def validate_analysis_input(
    inp: AnalysisInput, *, history: LookHistory | None = None
) -> dict[str, Any]:
    """Run input validation and data-quality checks without statistical inference."""
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            out = _validate_analysis_input(inp, history=history)
    except OverflowError as exc:
        raise ValueError(
            "The input values are too large to validate without numerical overflow. Rescale "
            "them (for example to thousands of the unit)."
        ) from exc
    _reject_non_finite(out, path="validation")
    return out


def _validate_analysis_input(
    inp: AnalysisInput, *, history: LookHistory | None = None
) -> dict[str, Any]:
    validate_input(inp)
    _check_history(inp, history)
    control, treatments = _split_arms(inp.variants)

    cuped_arms: dict[str, CupedArm] | None = None
    cuped_diag: dict[str, Any] | None = None
    if _has_cuped(inp.variants):
        cuped_arms, cuped_diag = _compute_cuped_for_input(inp)

    srm_result = evaluate_srm(inp.variants, expected_split=inp.expected_split)
    tail_diag = _resolve_arpu_tail_diagnostics(inp, inp.input_interpretation)

    risk_flags: list[str] = []
    if not srm_result.passed:
        risk_flags.append("srm_detected")
    risk_flags += _input_risk_flags(inp.input_interpretation)
    if inp.strata:
        primary_by_name = {v.name: v for v in inp.variants}
        for stratum in inp.strata:
            ordered = _ordered_stratum_variants(inp.variants, stratum, primary_by_name)
            stratum_srm = evaluate_srm(
                ordered, expected_split=inp.expected_split, n_strata=len(inp.strata)
            )
            if not stratum_srm.passed:
                risk_flags.append("stratum_srm_detected")
                break
    if cuped_diag is not None and cuped_diag.get("covariate_imbalanced"):
        risk_flags.append("covariate_imbalance")
    if cuped_diag is not None and cuped_diag.get("covariate_leakage_suspected"):
        risk_flags.append("covariate_leakage_suspected")
    if tail_diag is not None and tail_diag.get("heavy_tailed"):
        risk_flags.append("heavy_tailed_revenue")
    if (
        inp.method == "fixed"
        and inp.primary_metric == "conversion_rate"
        and cuped_arms is None
        and any(_is_sparse_table(control, t) for t in treatments)
    ):
        risk_flags.append("sparse_conversions")
    if (
        inp.primary_metric == "arpu"
        and cuped_arms is None
        and any(v.visitors < 2 for v in (control, *treatments))
    ):
        risk_flags.append("insufficient_arpu_variance")
    if inp.method == "fixed" and inp.look_id is not None:
        risk_flags.append("fixed_horizon_peeking")
    if _is_repeated_bayesian_look(inp, history):
        risk_flags.append("bayesian_repeated_looks")
    if history is not None and history.compromised:
        risk_flags.append("state_mismatch")

    return {
        "schema_version": SCHEMA_VERSION,
        "valid": True,
        "experiment_name": inp.experiment_name,
        "method": inp.method,
        "primary_metric": inp.primary_metric,
        "control_variant": control.name,
        "variants": [
            {"name": v.name, "visitors": v.visitors, "is_control": v.is_control}
            for v in inp.variants
        ],
        "input_hash": compute_input_hash(inp),
        "look_id": _validate_look_id(inp.look_id),
        "run_at": None,
        "config_source": None,
        "srm": asdict(srm_result),
        "cuped": cuped_diag,
        "arpu_tail_diagnostics": tail_diag,
        "risk_flags": risk_flags,
    }


def _check_history(inp: AnalysisInput, history: LookHistory | None) -> None:
    """Reject a state file the method does not use, or one of the other method's."""
    if isinstance(history, GroupSequentialHistory):
        if inp.method != "group-sequential":
            raise ValueError(
                "A group-sequential state file only applies when method is 'group-sequential'."
            )
    elif isinstance(history, BayesianLookHistory):
        if inp.method != "bayesian":
            raise ValueError("A Bayesian state file only applies when method is 'bayesian'.")
    elif history is not None and inp.method != "sequential":
        raise ValueError("A sequential state file only applies when method is 'sequential'.")
    if history is not None and inp.strata:
        raise ValueError("Stratified analysis cannot be combined with a state file.")


def _is_repeated_bayesian_look(inp: AnalysisInput, history: LookHistory | None) -> bool:
    """Whether a Bayesian state file records an earlier look at another payload than this one.

    A look's identity is its ``input_hash``, so re-running a recorded payload is not a new
    look. Without a state file nothing is known about earlier looks, and nothing is flagged.
    """
    return isinstance(history, BayesianLookHistory) and history.repeated(compute_input_hash(inp))


def analyze(
    inp: AnalysisInput,
    *,
    history: LookHistory | None = None,
    aa_mode: bool = False,
) -> AnalysisResult:
    """Analyze an experiment; inputs too extreme to compute with raise ``ValueError``.

    ``history`` holds the earlier looks of the same experiment, from a ``--state`` file. For
    sequential, tau stays as it was at the first look, and the verdict is decided on the
    running maximum e-value when the correction allows it (see ``ablift.state``). For bayesian
    it only decides the ``bayesian_repeated_looks`` flag (see ``ablift.bayesian_looks``).

    When ``aa_mode`` is True, recommendations are disabled and ``result.aa_check`` reports
    SRM, CUPED covariate balance, and null-preservation checks across arms.

    numpy's overflow and invalid-value warnings are silenced: any NaN or infinity they would
    warn about that reaches the result is rejected below with a clear message instead.
    """
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            result = _analyze(inp, history, aa_mode=aa_mode)
    except OverflowError as exc:
        raise ValueError(
            "The input values are too large to analyze without numerical overflow. Rescale "
            "them (for example to thousands of the unit)."
        ) from exc
    _reject_non_finite(result.to_dict())
    return result


def _reject_non_finite(value: Any, path: str = "result") -> None:
    """Raise when the result holds NaN or infinity, which JSON (and the schema) cannot express."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(
            f"{path} came out as {value}: the input values are too extreme to analyze. Rescale "
            "them (for example to thousands of the unit)."
        )
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_non_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _reject_non_finite(item, f"{path}[{i}]")


def _analyze(
    inp: AnalysisInput,
    history: LookHistory | None = None,
    *,
    aa_mode: bool = False,
) -> AnalysisResult:
    if aa_mode and history is not None:
        raise ValueError("A/A mode cannot be combined with a state file.")
    if aa_mode and inp.decision_policy.enabled:
        inp = replace(
            inp, decision_policy=DecisionPolicy(enabled=False, thresholds=None, source="none")
        )
    validate_input(inp)
    _check_history(inp, history)
    group_sequential = history if isinstance(history, GroupSequentialHistory) else None
    if inp.method == "group-sequential" and group_sequential is None:
        raise ValueError(
            "Method 'group-sequential' needs a state file (--state PATH): each look's boundary "
            "depends on the looks before it."
        )
    control, treatments = _split_arms(inp.variants)

    cuped_arms: dict[str, CupedArm] | None = None
    cuped_diag: dict[str, Any] | None = None
    if _has_cuped(inp.variants):
        cuped_arms, cuped_diag = _compute_cuped_for_input(inp)

    guardrail_results = evaluate_guardrails(inp)
    guardrails_passed = all(g.passed for g in guardrail_results)
    srm_result = evaluate_srm(inp.variants, expected_split=inp.expected_split)
    # _check_history has matched the history to the method; only the mSPRT pins a tau.
    sequential_taus = (
        history.sequential_taus() if history is not None and inp.method == "sequential" else None
    )
    bayesian_draws: dict[str, np.ndarray] | None = (
        {}
        if inp.method == "bayesian"
        and inp.decision_policy.enabled
        and not aa_mode
        and len(treatments) > 1
        else None
    )
    comparisons, bayesian_arms = _run_metric_comparisons(
        inp,
        control,
        treatments,
        cuped_arms=cuped_arms,
        sequential_taus=sequential_taus,
        critical_values=group_sequential.critical_values if group_sequential else None,
        bayesian_draws_out=bayesian_draws,
    )
    group_sequential_state: dict[str, Any] | None = None
    if group_sequential is not None:
        group_sequential.decide(comparisons, effective_correction(inp))
        group_sequential_state = group_sequential.look_settings(comparisons)
    decision_e_values: dict[str, float] | None = None
    sequential_state: dict[str, Any] | None = None
    if history is not None and sequential_taus is not None:
        correction = effective_correction(inp)
        decision_e_values = history.decision_e_values(comparisons, correction)
        if decision_e_values is not None:
            _decide_on_e_values(comparisons, decision_e_values, correction, inp.alpha)
        sequential_state = history.settings(
            comparisons, correction=correction, decision_e_values=decision_e_values
        )
    # After the state history: a sequential or group-sequential look may replace the intervals.
    attach_rope_status(comparisons, rope=inp.rope, relative_rope=inp.relative_rope)
    attach_non_inferiority(comparisons, inp.non_inferiority_margin)
    secondary_results = evaluate_secondary_metrics(inp)
    stratified_result = evaluate_stratified(inp) if inp.strata else None

    recommendation = (
        None
        if aa_mode
        else recommend(
            inp,
            comparisons,
            guardrails_passed,
            srm_result,
            guardrails=guardrail_results,
            decision_e_values=decision_e_values,
            stratified=stratified_result,
            cuped=cuped_diag,
            state_compromised=history is not None and history.compromised,
            bayesian_draws=bayesian_draws,
        )
    )

    input_interpretation = _public_interpretation(inp.input_interpretation)
    data_risk_flags: list[str] = []
    data_risk_flags += _input_risk_flags(input_interpretation)
    if not srm_result.passed:
        data_risk_flags.append("srm_detected")
    if not guardrails_passed:
        global_failed = any(g.variant is None and not g.passed for g in guardrail_results)
        inconclusive = any(guardrail_is_inconclusive(g) for g in guardrail_results)
        blocked = {
            g.variant
            for g in guardrail_results
            if g.variant is not None and not g.passed and not guardrail_is_inconclusive(g)
        }
        all_blocked = len(blocked) >= len(comparisons)
        if global_failed or all_blocked or not (blocked or inconclusive):
            data_risk_flags.append("guardrail_failure")
        elif blocked:
            data_risk_flags.append("some_variants_guardrail_failure")
        if inconclusive:
            data_risk_flags.append("guardrail_inconclusive")

    if cuped_diag is not None:
        input_interpretation["cuped"] = cuped_diag
        if cuped_diag.get("covariate_imbalanced"):
            data_risk_flags.append("covariate_imbalance")
        if cuped_diag.get("covariate_leakage_suspected"):
            data_risk_flags.append("covariate_leakage_suspected")

    tail_diag = _resolve_arpu_tail_diagnostics(inp, input_interpretation)
    if tail_diag is not None:
        input_interpretation["arpu_tail_diagnostics"] = tail_diag
        if tail_diag.get("heavy_tailed"):
            data_risk_flags.append("heavy_tailed_revenue")

    if (
        inp.method == "fixed"
        and inp.primary_metric == "conversion_rate"
        and cuped_arms is None
        and any(_is_sparse_table(control, t) for t in treatments)
    ):
        data_risk_flags.append("sparse_conversions")

    if (
        inp.primary_metric == "arpu"
        and cuped_arms is None
        and any(v.visitors < 2 for v in (control, *treatments))
    ):
        data_risk_flags.append("insufficient_arpu_variance")

    if inp.method == "fixed" and inp.look_id is not None:
        data_risk_flags.append("fixed_horizon_peeking")
    if _is_repeated_bayesian_look(inp, history):
        data_risk_flags.append("bayesian_repeated_looks")

    if history is not None and history.compromised:
        data_risk_flags.append("state_mismatch")
    if sequential_state is not None and sequential_state["stale_sequential_tau"]:
        data_risk_flags.append("stale_sequential_tau")
    if stratified_result is not None:
        for flag in stratified_result.risk_flags:
            if flag not in data_risk_flags:
                data_risk_flags.append(flag)

    if recommendation is not None:
        for flag in data_risk_flags:
            if flag == "some_variants_guardrail_failure" and (
                "other_variant_guardrail_failure" in recommendation.risk_flags
                or "guardrail_failure" in recommendation.risk_flags
            ):
                continue
            if flag not in recommendation.risk_flags:
                recommendation.risk_flags.append(flag)
        top_risk_flags = list(recommendation.risk_flags)
    else:
        top_risk_flags = data_risk_flags

    analysis_settings = build_analysis_settings(
        inp, input_interpretation=input_interpretation, cuped_arms=cuped_arms
    )
    analysis_settings.sequential_state = sequential_state
    analysis_settings.group_sequential = group_sequential_state
    result = AnalysisResult(
        experiment_name=inp.experiment_name,
        method=inp.method,
        analysis_settings=analysis_settings,
        control_variant=control.name,
        comparisons=comparisons,
        guardrails_passed=guardrails_passed,
        guardrails=guardrail_results,
        srm=srm_result,
        recommendation=recommendation,
        bayesian_arms=bayesian_arms,
        secondary_metrics=secondary_results,
        risk_flags=top_risk_flags,
        stratified=stratified_result,
    )
    if aa_mode:
        aa_check = evaluate_aa_check(result, inp)
        result.aa_check = aa_check
        if not aa_check["passed"] and "aa_validation_failed" not in result.risk_flags:
            result.risk_flags.append("aa_validation_failed")
    return result


def build_analysis_settings(
    inp: AnalysisInput,
    *,
    input_interpretation: dict[str, Any] | None = None,
    cuped_arms: dict[str, CupedArm] | None = None,
) -> AnalysisSettings:
    priors: dict[str, Any]
    custom_beta = inp.priors.beta if inp.priors is not None else None
    custom_nig = inp.priors.nig if inp.priors is not None else None
    if inp.method != "bayesian":
        priors = {"family": "not_applicable"}
    elif _has_cuped(inp.variants):
        if custom_nig is not None:
            priors = _custom_nig_prior_dict("cuped_normal_inverse_gamma", custom_nig)
        else:
            priors = _reference_nig_prior_dict("cuped_normal_inverse_gamma")
    elif inp.primary_metric == "conversion_rate":
        priors = {
            "family": "beta_binomial",
            "alpha_prior": custom_beta.alpha_prior if custom_beta is not None else 1.0,
            "beta_prior": custom_beta.beta_prior if custom_beta is not None else 1.0,
        }
    elif inp.primary_metric == "arpu":
        if custom_nig is not None:
            priors = _custom_nig_prior_dict("normal_inverse_gamma", custom_nig)
        else:
            priors = _reference_nig_prior_dict("normal_inverse_gamma")
    elif inp.primary_metric == "ratio":
        priors = {"family": "delta_normal_asymptotic"}
    else:
        priors = {"family": "not_applicable"}

    thresholds = inp.decision_policy.thresholds
    thresholds_out: dict[str, Any] | None = None
    if thresholds is not None:
        control, _ = _split_arms(inp.variants)
        kind, value, _ = effective_expected_loss_threshold(inp)
        thresholds_out = {
            "bayes_prob_beats_control": thresholds.bayes_prob_beats_control,
            "expected_loss_threshold": kind,
            "max_expected_loss": expected_loss_cutoff(inp, control),
            "max_relative_expected_loss": value if kind == "relative" else None,
        }
    policy = {
        "enabled": inp.decision_policy.enabled,
        "source": inp.decision_policy.source,
        "thresholds": thresholds_out,
    }

    n_comparisons = sum(1 for v in inp.variants if not v.is_control)
    correction = effective_correction(inp)
    multiple_comparisons: dict[str, Any] = (
        {
            "correction": correction,
            "error_rate": CORRECTION_ERROR_RATES[correction],
            "n_comparisons": n_comparisons,
            "alpha_per_comparison": interval_alpha(inp.alpha, n_comparisons, correction),
        }
        if inp.method in {"sequential", "fixed", "group-sequential"}
        else {
            "correction": "none",
            "n_comparisons": n_comparisons,
            "credible_level": interval_level(inp.alpha),
        }
    )
    if inp.secondary_correction == "bh":
        multiple_comparisons["secondary_metrics"] = {
            "correction": "bh",
            "error_rate": "fdr",
            "n_comparisons": sum(len(sec.variants) - 1 for sec in inp.secondary_metrics),
        }

    raw_interpretation = (
        input_interpretation if input_interpretation is not None else inp.input_interpretation
    )
    uses_seed = _uses_random_seed(
        inp.method, raw_interpretation or {}, cross_fit_cuped=inp.cross_fit_cuped
    )
    interpretation = (
        _public_interpretation(raw_interpretation)
        if isinstance(raw_interpretation, dict)
        else raw_interpretation
    )
    return AnalysisSettings(
        primary_metric=inp.primary_metric,
        alpha=inp.alpha,
        multiple_comparisons=multiple_comparisons,
        sequential_tau=inp.sequential_tau,
        samples=inp.samples if inp.method == "bayesian" else None,
        random_seed=inp.random_seed if uses_seed else None,
        priors=priors,
        decision_policy=policy,
        input_interpretation=interpretation,
        input_hash=compute_input_hash(inp),
        look_id=_validate_look_id(inp.look_id),
        run_at=None,
        rope=list(inp.rope) if inp.rope is not None else None,
        relative_rope=list(inp.relative_rope) if inp.relative_rope is not None else None,
        non_inferiority=None
        if inp.non_inferiority_margin is None
        else {
            "margin": inp.non_inferiority_margin,
            "scale": "relative",
            # The two-sided interval's lower bound decides, so the test is one-sided at half
            # its alpha.
            "one_sided_alpha": multiple_comparisons["alpha_per_comparison"] / 2.0,
        },
    )

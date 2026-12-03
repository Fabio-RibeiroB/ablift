from __future__ import annotations

import hashlib
import json
import math
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, TypeGuard, cast, overload

import numpy as np

from .models import (
    SCHEMA_VERSION,
    AnalysisInput,
    AnalysisResult,
    AnalysisSettings,
    BayesianArmSummary,
    BayesianPriors,
    BetaPrior,
    ComparisonResult,
    CrossFitCupedPayload,
    DecisionPolicy,
    DecisionThresholds,
    GuardrailInput,
    GuardrailResult,
    InteractionContrast,
    InteractionResult,
    NigPrior,
    Recommendation,
    RowCupedMomentsPayload,
    SecondaryMetricInput,
    SecondaryMetricResult,
    SrmResult,
    StratifiedResult,
    StratumInput,
    StratumResult,
    VariantInput,
)

if TYPE_CHECKING:
    from .state import LookHistory, TauPins

from .stats import (
    CORRECTION_ERROR_RATES,
    CORRECTIONS,
    CupedArm,
    CupedSums,
    MultiCupedSums,
    adjust_p_values,
    aggregated_arpu_tail_diagnostics,
    check_aggregate_magnitude,
    check_count_magnitude,
    chi2_survival,
    compute_cuped_adjustment,
    compute_multivariate_cuped_adjustment,
    compute_row_level_cuped,
    default_guardrail_sequential_tau,
    default_sequential_tau,
    default_sequential_tau_is_degenerate,
    delta_ratio_z_test,
    e_bh_adjusted_p_values,
    e_value_threshold,
    ratio_mean_and_var,
    validate_covariate_names,
    validate_ratio_aggregates,
)

SUPPORTED_METRICS = {"conversion_rate", "arpu", "ratio"}

_EPS = sys.float_info.epsilon

# Posterior draws held in memory at once (samples x arms). 20M float64 draws is about 160 MB
# per array; the default of 50,000 samples is far below this.
MAX_POSTERIOR_DRAWS = 20_000_000

# Weakly informative, scale-invariant Normal-Inverse-Gamma prior on posterior means (ARPU
# and CUPED): mu0 = 0, kappa0 = 1e-6, alpha0 = 1e-6, and beta0 = alpha0 * s2_pool, where
# s2_pool is the pooled within-arm unbiased sample variance across arms (carrying the data's
# squared unit, or 0 when no arm has >1 visitor or all arms have zero variance).
_NIG_MU0 = 0.0
_NIG_KAPPA0 = 1e-6
_NIG_ALPHA0 = 1e-6
# Unit-information variance weight (1 pseudo-observation) for single-visitor ARPU arms
# that have no within-arm degrees of freedom to estimate variance.
_NIG_SINGLE_VISITOR_ALPHA0 = 0.5


@overload
def nig_prior_beta0(total_ss: float, total_dof: int) -> float: ...


@overload
def nig_prior_beta0(total_ss: np.ndarray, total_dof: int) -> np.ndarray: ...


def nig_prior_beta0(total_ss: float | np.ndarray, total_dof: int) -> float | np.ndarray:
    """Scale-invariant NIG prior ``beta0 = alpha0 * s2_pool`` from pooled SS and dof."""
    if isinstance(total_ss, np.ndarray):
        if total_dof <= 0:
            return np.zeros_like(total_ss, dtype=float)
        return _NIG_ALPHA0 * (np.maximum(total_ss, 0.0) / total_dof)
    if total_dof <= 0:
        return 0.0
    return float(_NIG_ALPHA0 * (max(float(total_ss), 0.0) / total_dof))


_RATIO_FIELDS = (
    "numerator_sum",
    "numerator_sum_squares",
    "denominator_sum",
    "denominator_sum_squares",
    "numerator_denominator_sum",
)


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _check_revenue_sums(variant: VariantInput, label: str) -> None:
    """ARPU sums must be finite numbers small enough to square without overflow."""
    for field_name in ("revenue_sum", "revenue_sum_squares"):
        value = getattr(variant, field_name)
        if not _is_finite_number(value):
            raise ValueError(f"{label}{field_name} must be a finite number for {variant.name}.")
        check_aggregate_magnitude(value, f"{label}{field_name} for {variant.name}")


def _check_counts(variant: VariantInput, label: str) -> None:
    """Visitors and conversions must be small enough to square without overflow."""
    for field_name in ("visitors", "conversions"):
        check_count_magnitude(
            getattr(variant, field_name), f"{label}{field_name} for {variant.name}"
        )


def _split_arms(variants: list[VariantInput]) -> tuple[VariantInput, list[VariantInput]]:
    """The control and the treatments, in input order."""
    return next(v for v in variants if v.is_control), [v for v in variants if not v.is_control]


def _has_single_cuped(variants: list[VariantInput]) -> bool:
    return any(
        v.covariate_sum is not None
        or v.covariate_sum_squares is not None
        or v.outcome_covariate_sum is not None
        for v in variants
    )


def _has_multi_cuped(variants: list[VariantInput]) -> bool:
    return any(
        v.covariate_sums is not None
        or v.covariate_gram is not None
        or v.outcome_covariate_sums is not None
        for v in variants
    )


def _has_cuped(variants: list[VariantInput]) -> bool:
    return _has_single_cuped(variants) or _has_multi_cuped(variants)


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
        arms[variant.name] = CupedArm(mean, var, ss, n_val, theta_x_se)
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
    return in_sample if cross_fit is None else cross_fit


def _ratio_mean_and_var(variant: VariantInput) -> tuple[float, float]:
    """Ratio estimate and its Delta-method variance; the fields are validated beforehand."""
    return ratio_mean_and_var(
        variant.visitors,
        *(float(getattr(variant, f)) for f in _RATIO_FIELDS),
        label=f"Variant {variant.name!r}",
    )


def parse_payload(payload: dict) -> AnalysisInput:
    try:
        return _parse_payload(payload)
    except KeyError as exc:
        raise ValueError(f"Input is missing required field {exc}.") from exc
    except TypeError as exc:
        raise ValueError(f"Invalid input structure: {exc}") from exc


def _parse_submetric_variants(
    raw_variants: Any,
    *,
    metric: str | None,
    primary_by_name: dict[str, VariantInput],
    label: str,
) -> list[VariantInput]:
    if not isinstance(raw_variants, list) or not raw_variants:
        raise ValueError(f"{label} must provide a non-empty 'variants' list.")

    parsed: list[VariantInput] = []
    for row in raw_variants:
        if not isinstance(row, dict):
            raise ValueError(f"{label} variants entries must be JSON objects.")
        row_copy: dict[str, Any] = dict(row)
        name = row_copy.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label} variant entry requires a non-empty string 'name'.")
        primary = primary_by_name.get(name)
        if primary is None:
            raise ValueError(
                f"{label} contains unknown variant(s): {name}. "
                f"Expected: {', '.join(primary_by_name)}."
            )
        if row_copy.get("visitors") is None:
            row_copy["visitors"] = primary.visitors
        if "is_control" not in row_copy or row_copy["is_control"] is None:
            row_copy["is_control"] = primary.is_control
        elif bool(row_copy["is_control"]) != primary.is_control:
            raise ValueError(
                f"{label} variant {name!r} has is_control={bool(row_copy['is_control'])}, "
                f"which contradicts primary variant is_control={primary.is_control}."
            )
        if metric == "conversion_rate" and row_copy.get("conversions") is None:
            raise ValueError(
                f"{label}: conversion_rate requires 'conversions' for variant {name!r}."
            )
        parsed.append(VariantInput(**row_copy))
    return parsed


_ALLOWED_PAYLOAD_KEYS = frozenset(
    {
        "experiment_name",
        "method",
        "primary_metric",
        "alpha",
        "correction",
        "sequential_tau",
        "variants",
        "strata",
        "expected_split",
        "guardrails",
        "secondary_metrics",
        "decision_policy",
        "decision_thresholds",
        "samples",
        "random_seed",
        "priors",
        "rope",
        "input_interpretation",
        "look_id",
        "covariate_names",
    }
)


def _validate_look_id(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("look_id must be a non-empty string.")
    return value.strip()


_BETA_PRIOR_KEYS = frozenset({"alpha_prior", "beta_prior"})
_NIG_PRIOR_KEYS = frozenset({"mu0", "kappa0", "alpha0", "beta0"})


def _require_finite_float(value: object, label: str, *, positive: bool = False) -> float:
    if not _is_finite_number(value):
        qual = "positive finite" if positive else "finite"
        raise ValueError(f"{label} must be a {qual} number, got {value!r}.")
    out = float(value)
    if positive and out <= 0.0:
        raise ValueError(f"{label} must be a positive finite number, got {value!r}.")
    return out


def _parse_priors(raw: Any) -> BayesianPriors | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("'priors' must be a JSON object.")
    if not raw:
        raise ValueError("'priors' cannot be empty; specify 'beta' or 'nig'.")
    unknown = sorted(str(k) for k in set(raw) - {"beta", "nig"})
    if unknown:
        raise ValueError(
            f"'priors' contains unknown key(s): {', '.join(unknown)}. Expected 'beta' or 'nig'."
        )

    beta: BetaPrior | None = None
    if "beta" in raw:
        raw_beta = raw["beta"]
        if not isinstance(raw_beta, dict):
            raise ValueError("'priors.beta' must be a JSON object.")
        beta_keys = set(raw_beta)
        if beta_keys != _BETA_PRIOR_KEYS:
            missing = sorted(_BETA_PRIOR_KEYS - beta_keys)
            extra = sorted(str(k) for k in beta_keys - _BETA_PRIOR_KEYS)
            parts: list[str] = []
            if missing:
                parts.append(f"missing {', '.join(missing)}")
            if extra:
                parts.append(f"unexpected {', '.join(extra)}")
            raise ValueError(
                f"'priors.beta' must have exact keys alpha_prior and beta_prior ({'; '.join(parts)})."
            )
        beta = BetaPrior(
            alpha_prior=_require_finite_float(
                raw_beta["alpha_prior"], "priors.beta.alpha_prior", positive=True
            ),
            beta_prior=_require_finite_float(
                raw_beta["beta_prior"], "priors.beta.beta_prior", positive=True
            ),
        )

    nig: NigPrior | None = None
    if "nig" in raw:
        raw_nig = raw["nig"]
        if not isinstance(raw_nig, dict):
            raise ValueError("'priors.nig' must be a JSON object.")
        nig_keys = set(raw_nig)
        if nig_keys != _NIG_PRIOR_KEYS:
            missing = sorted(_NIG_PRIOR_KEYS - nig_keys)
            extra = sorted(str(k) for k in nig_keys - _NIG_PRIOR_KEYS)
            parts = []
            if missing:
                parts.append(f"missing {', '.join(missing)}")
            if extra:
                parts.append(f"unexpected {', '.join(extra)}")
            raise ValueError(
                "'priors.nig' must have exact keys mu0, kappa0, alpha0, and beta0 "
                f"({'; '.join(parts)})."
            )
        nig = NigPrior(
            mu0=_require_finite_float(raw_nig["mu0"], "priors.nig.mu0"),
            kappa0=_require_finite_float(raw_nig["kappa0"], "priors.nig.kappa0", positive=True),
            alpha0=_require_finite_float(raw_nig["alpha0"], "priors.nig.alpha0", positive=True),
            beta0=_require_finite_float(raw_nig["beta0"], "priors.nig.beta0", positive=True),
        )

    return BayesianPriors(beta=beta, nig=nig)


def _parse_rope(raw: object) -> tuple[float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError("'rope' must be a 2-element list [low, high] with low < high.")
    low = _require_finite_float(raw[0], "rope[0]")
    high = _require_finite_float(raw[1], "rope[1]")
    if low >= high:
        raise ValueError(f"'rope' requires low < high, got [{low}, {high}].")
    return (low, high)


DEFAULT_SAMPLES = 50000
DEFAULT_RANDOM_SEED = 7


def _uses_random_seed(
    method: str,
    input_interpretation: dict[str, Any],
    *,
    cross_fit_cuped: CrossFitCupedPayload | None = None,
) -> bool:
    """Posterior sampling (bayesian), bootstrap CI, or cross-fitted CUPED consumes the seed."""
    return (
        method == "bayesian"
        or bool(input_interpretation.get("bootstrap_ci"))
        or cross_fit_cuped is not None
    )


def _reject_unused_sampling_settings(
    payload: dict,
    method: str,
    input_interpretation: dict[str, Any],
    *,
    cross_fit_cuped: CrossFitCupedPayload | None = None,
) -> None:
    """Mirror the CLI: explicit settings the chosen method would ignore are errors."""
    if method == "bayesian":
        return
    if payload.get("samples") is not None:
        raise ValueError(
            f"samples only applies when method is 'bayesian' (posterior sampling); "
            f"remove it for method '{method}'."
        )
    if payload.get("random_seed") is not None and not _uses_random_seed(
        method, input_interpretation, cross_fit_cuped=cross_fit_cuped
    ):
        raise ValueError(
            f"random_seed only applies when method is 'bayesian', a bootstrap CI is "
            f"requested, or cross-fitted CUPED is used; remove it for method '{method}'."
        )


_STRATUM_ADDITIVE_FLOAT_FIELDS = (
    "revenue_sum",
    "revenue_sum_squares",
    *_RATIO_FIELDS,
    "covariate_sum",
    "covariate_sum_squares",
    "outcome_covariate_sum",
)


def _parse_strata(
    raw_strata: Any,
    *,
    primary_metric: str,
    primary_by_name: dict[str, VariantInput] | None,
) -> list[StratumInput]:
    if raw_strata is None:
        return []
    if not isinstance(raw_strata, list):
        raise ValueError("'strata' must be a list.")
    parsed: list[StratumInput] = []
    for idx, entry in enumerate(raw_strata):
        if not isinstance(entry, dict):
            raise ValueError(f"Stratum entry at index {idx} must be a JSON object.")
        entry_dict = cast(dict[str, Any], entry)
        unknown_keys = sorted(str(k) for k in set(entry_dict) - {"name", "variants"})
        if unknown_keys:
            raise ValueError(
                f"Stratum entry has unknown field(s): {', '.join(unknown_keys)}. "
                "Expected 'name' and 'variants'."
            )
        name = entry_dict.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Stratum entry at index {idx} requires a non-empty string 'name'.")
        s_name = name.strip()
        raw_variants = entry_dict.get("variants")
        if not isinstance(raw_variants, list) or not raw_variants:
            raise ValueError(f"Stratum {s_name!r} must provide a non-empty 'variants' list.")
        s_variants: list[VariantInput] = []
        for row in raw_variants:
            if not isinstance(row, dict):
                raise ValueError(f"Stratum {s_name!r} variants entries must be JSON objects.")
            row_copy: dict[str, Any] = dict(row)
            v_name = row_copy.get("name")
            if not isinstance(v_name, str) or not v_name.strip():
                raise ValueError(
                    f"Stratum {s_name!r} variant entry requires a non-empty string 'name'."
                )
            if primary_by_name is not None and v_name in primary_by_name:
                primary = primary_by_name[v_name]
                if "is_control" not in row_copy or row_copy["is_control"] is None:
                    row_copy["is_control"] = primary.is_control
                elif bool(row_copy["is_control"]) != primary.is_control:
                    raise ValueError(
                        f"Stratum {s_name!r} variant {v_name!r} has "
                        f"is_control={bool(row_copy['is_control'])}, which contradicts top-level "
                        f"variant is_control={primary.is_control}."
                    )
            if primary_metric == "conversion_rate" and row_copy.get("conversions") is None:
                raise ValueError(
                    f"Stratum {s_name!r}: conversion_rate requires 'conversions' for variant "
                    f"{v_name!r}."
                )
            s_variants.append(VariantInput(**row_copy))
        parsed.append(StratumInput(name=s_name, variants=s_variants))
    return parsed


def _aggregate_variants_from_strata(strata: list[StratumInput]) -> list[VariantInput]:
    first = strata[0]
    first_names = [v.name for v in first.variants]
    if len(set(first_names)) != len(first_names):
        raise ValueError(f"Stratum {first.name!r} contains duplicate variant names.")
    expected_set = set(first_names)
    first_by_name = {v.name: v for v in first.variants}

    per_stratum_maps: list[dict[str, VariantInput]] = [first_by_name]
    for stratum in strata[1:]:
        s_names = [v.name for v in stratum.variants]
        if len(set(s_names)) != len(s_names):
            raise ValueError(f"Stratum {stratum.name!r} contains duplicate variant names.")
        s_set = set(s_names)
        unknown = sorted(s_set - expected_set)
        if unknown:
            raise ValueError(
                f"Stratum {stratum.name!r} contains unknown variant(s): {', '.join(unknown)}. "
                f"Expected: {', '.join(first_names)}."
            )
        missing = [n for n in first_names if n not in s_set]
        if missing:
            raise ValueError(
                f"Stratum {stratum.name!r} is missing variant(s): {', '.join(missing)}."
            )
        s_map = {v.name: v for v in stratum.variants}
        for v_name in first_names:
            if s_map[v_name].is_control != first_by_name[v_name].is_control:
                raise ValueError(
                    f"Stratum {stratum.name!r} variant {v_name!r} has "
                    f"is_control={s_map[v_name].is_control}, which disagrees with stratum "
                    f"{first.name!r} (is_control={first_by_name[v_name].is_control})."
                )
            if s_map[v_name].expected_share != first_by_name[v_name].expected_share:
                raise ValueError(
                    f"Stratum {stratum.name!r} variant {v_name!r} has "
                    f"expected_share={s_map[v_name].expected_share}, which disagrees with "
                    f"stratum {first.name!r} (expected_share={first_by_name[v_name].expected_share})."
                )
        per_stratum_maps.append(s_map)

    if any(_has_cuped(stratum.variants) for stratum in strata):
        raise ValueError("Stratified analysis cannot be combined with CUPED covariates.")

    aggregated: list[VariantInput] = []
    for v_name in first_names:
        matching = [m[v_name] for m in per_stratum_maps]
        kwargs: dict[str, Any] = {
            "name": v_name,
            "visitors": sum(v.visitors for v in matching),
            "conversions": sum(v.conversions for v in matching),
            "is_control": first_by_name[v_name].is_control,
            "expected_share": first_by_name[v_name].expected_share,
        }
        for field_name in _STRATUM_ADDITIVE_FLOAT_FIELDS:
            vals = [getattr(v, field_name) for v in matching]
            if all(val is None for val in vals):
                kwargs[field_name] = None
            elif any(val is None for val in vals):
                raise ValueError(
                    f"Variant {v_name!r}: field '{field_name}' must be provided in all strata "
                    "or omitted in all strata."
                )
            else:
                if any(not _is_finite_number(val) for val in vals):
                    raise ValueError(
                        f"Variant {v_name!r}: field '{field_name}' must be a finite number in "
                        "every stratum."
                    )
                kwargs[field_name] = float(sum(vals))
        aggregated.append(VariantInput(**kwargs))
    return aggregated


# ``input_interpretation`` keys that carry row-level results from connectors to the engine.
# Only the Python carrier type is accepted, so JSON input can never supply them.
_INTERNAL_CARRIERS: dict[str, tuple[type, str]] = {
    "_cuped_cross_fit": (CrossFitCupedPayload, "cross-fitting"),
    "_cuped_row_moments": (RowCupedMomentsPayload, "CUPED moments"),
}


def _reserved_key_error(key: str) -> ValueError:
    return ValueError(
        f"'{key}' is reserved for internal row-level {_INTERNAL_CARRIERS[key][1]} and "
        "cannot be supplied in JSON."
    )


def _unit_risk_flags(interpretation: dict[str, Any]) -> list[str]:
    """``duplicate_units`` and ``cross_arm_units`` from a ``--columns unit=`` check."""
    checks = interpretation.get("unit_checks")
    if not isinstance(checks, dict):
        return []
    flags = []
    if checks.get("duplicate_rows"):
        flags.append("duplicate_units")
    if checks.get("cross_arm_units"):
        flags.append("cross_arm_units")
    return flags


def _input_risk_flags(interpretation: dict[str, Any]) -> list[str]:
    """Risk flags about how the input was read: unit checks and a guessed control."""
    flags = _unit_risk_flags(interpretation)
    if interpretation.get("control_source") == "first_variant":
        flags.append("control_inferred")
    return flags


def _public_interpretation(interpretation: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in interpretation.items() if k not in _INTERNAL_CARRIERS}


def _parse_payload(payload: dict) -> AnalysisInput:
    if not isinstance(payload, dict):
        raise ValueError("Input must be a JSON object.")
    for key in _INTERNAL_CARRIERS:
        if key in payload:
            raise _reserved_key_error(key)
    unknown_top = sorted(set(payload) - _ALLOWED_PAYLOAD_KEYS)
    if unknown_top:
        raise ValueError(
            f"Unknown top-level field(s): {', '.join(str(k) for k in unknown_top)}. "
            f"Expected any of: {', '.join(sorted(_ALLOWED_PAYLOAD_KEYS))}."
        )
    primary_metric = payload.get("primary_metric") or "conversion_rate"
    raw_variants = payload.get("variants")
    raw_strata = payload.get("strata")

    if raw_variants is not None and raw_variants != []:
        if not isinstance(raw_variants, list):
            raise ValueError("'variants' must be a list.")
        variants = [VariantInput(**row) for row in raw_variants]
        if primary_metric == "conversion_rate":
            for row in raw_variants:
                if isinstance(row, dict) and row.get("conversions") is None:
                    raise ValueError(
                        f"conversion_rate requires 'conversions' for variant {row.get('name')!r}."
                    )
        primary_by_name = {v.name: v for v in variants}
        strata = _parse_strata(
            raw_strata, primary_metric=primary_metric, primary_by_name=primary_by_name
        )
    elif raw_strata is not None and raw_strata != []:
        strata = _parse_strata(raw_strata, primary_metric=primary_metric, primary_by_name=None)
        variants = _aggregate_variants_from_strata(strata)
        primary_by_name = {v.name: v for v in variants}
    else:
        variants = [VariantInput(**row) for row in payload["variants"]]
        primary_by_name = {v.name: v for v in variants}
        strata = _parse_strata(
            raw_strata, primary_metric=primary_metric, primary_by_name=primary_by_name
        )

    raw_guardrails = payload.get("guardrails")
    if raw_guardrails is not None and not isinstance(raw_guardrails, list):
        raise ValueError("'guardrails' must be a list.")

    guardrails: list[GuardrailInput] = []
    for row in raw_guardrails or []:
        if not isinstance(row, dict):
            raise ValueError("Each guardrail entry must be a JSON object.")
        row = dict(row)
        if row.get("variants") is not None:
            row["variants"] = _parse_submetric_variants(
                row["variants"],
                metric=row.get("metric"),
                primary_by_name=primary_by_name,
                label=f"Guardrail {row.get('name') or '<unnamed>'!r}",
            )
        guardrails.append(GuardrailInput(**row))

    raw_secondary = payload.get("secondary_metrics")
    if raw_secondary is not None and not isinstance(raw_secondary, list):
        raise ValueError("'secondary_metrics' must be a list.")

    secondary_metrics: list[SecondaryMetricInput] = []
    for row in raw_secondary or []:
        if not isinstance(row, dict):
            raise ValueError("Each secondary_metrics entry must be a JSON object.")
        unknown_keys = sorted(set(row) - {"name", "metric", "variants", "sequential_tau"})
        if unknown_keys:
            raise ValueError(
                f"Secondary metric entry has unknown field(s): {', '.join(unknown_keys)}."
            )
        s_name, s_metric = row["name"], row["metric"]
        s_variants = _parse_submetric_variants(
            row["variants"],
            metric=s_metric,
            primary_by_name=primary_by_name,
            label=f"Secondary metric {s_name!r}",
        )
        secondary_metrics.append(
            SecondaryMetricInput(s_name, s_metric, s_variants, row.get("sequential_tau"))
        )

    decision_policy_payload = payload.get("decision_policy")
    threshold_payload = payload.get("decision_thresholds")
    method = payload.get("method") or "bayesian"
    raw_interpretation = payload.get("input_interpretation") or {}
    carriers: dict[str, Any] = {}
    if isinstance(raw_interpretation, dict):
        for key, (carrier_type, _) in _INTERNAL_CARRIERS.items():
            if key in raw_interpretation:
                if not isinstance(raw_interpretation[key], carrier_type):
                    raise _reserved_key_error(key)
                carriers[key] = raw_interpretation[key]
        input_interpretation = _public_interpretation(raw_interpretation)
    else:
        input_interpretation = raw_interpretation
    cross_fit_cuped: CrossFitCupedPayload | None = carriers.get("_cuped_cross_fit")
    _reject_unused_sampling_settings(
        payload, method, input_interpretation, cross_fit_cuped=cross_fit_cuped
    )

    if decision_policy_payload is not None:
        if not isinstance(decision_policy_payload, dict):
            raise ValueError("'decision_policy' must be a JSON object.")
        enabled = bool(decision_policy_payload.get("enabled", True))
        if method == "bayesian" and enabled:
            prob_raw = decision_policy_payload.get("bayes_prob_beats_control")
            thresholds = DecisionThresholds(
                bayes_prob_beats_control=0.95 if prob_raw is None else prob_raw,
                max_expected_loss=decision_policy_payload.get("max_expected_loss"),
                max_relative_expected_loss=decision_policy_payload.get(
                    "max_relative_expected_loss"
                ),
            )
        else:
            thresholds = None
        decision_policy = DecisionPolicy(
            enabled=enabled,
            thresholds=thresholds,
            source="decision_policy",
        )
    elif threshold_payload is not None and method == "bayesian":
        decision_policy = DecisionPolicy(
            enabled=True,
            thresholds=DecisionThresholds(**threshold_payload),
            source="decision_thresholds",
        )
    else:
        decision_policy = DecisionPolicy(enabled=False, thresholds=None, source="none")

    samples = payload.get("samples")
    random_seed = payload.get("random_seed")
    look_id = _validate_look_id(payload.get("look_id"))
    priors = _parse_priors(payload.get("priors"))
    rope = _parse_rope(payload.get("rope"))
    return AnalysisInput(
        experiment_name=payload.get("experiment_name") or "experiment",
        method=method,
        variants=variants,
        primary_metric=payload.get("primary_metric", "conversion_rate"),
        alpha=payload.get("alpha", 0.05),
        sequential_tau=payload.get("sequential_tau"),
        correction=payload.get("correction"),
        guardrails=guardrails,
        secondary_metrics=secondary_metrics,
        decision_policy=decision_policy,
        random_seed=DEFAULT_RANDOM_SEED if random_seed is None else random_seed,
        samples=DEFAULT_SAMPLES if samples is None else samples,
        input_interpretation=input_interpretation,
        expected_split=payload.get("expected_split"),
        look_id=look_id,
        priors=priors,
        rope=rope,
        strata=strata,
        covariate_names=payload.get("covariate_names"),
        cross_fit_cuped=cross_fit_cuped,
        cuped_row_moments=carriers.get("_cuped_row_moments"),
    )


def _validate_variant_metrics(variants: list[VariantInput], metric: str, label: str) -> None:
    if metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"{label} metric must be 'conversion_rate', 'arpu', or 'ratio', got {metric!r}."
        )
    for variant in variants:
        if isinstance(variant.visitors, bool) or variant.visitors <= 0:
            raise ValueError(f"{label}: visitors must be positive for {variant.name}.")
        _check_counts(variant, f"{label}: ")
        if metric == "conversion_rate":
            if isinstance(variant.conversions, bool) or variant.conversions < 0:
                raise ValueError(f"{label}: conversions must be non-negative for {variant.name}.")
            if variant.conversions > variant.visitors:
                raise ValueError(
                    f"{label}: conversions cannot exceed visitors for {variant.name}. "
                    "This usually means the success metric is not binary per denominator unit."
                )
        elif metric == "arpu":
            if variant.revenue_sum is None or variant.revenue_sum_squares is None:
                raise ValueError(
                    f"{label}: ARPU requires revenue_sum and revenue_sum_squares for {variant.name}."
                )
            _check_revenue_sums(variant, f"{label}: ")
        else:
            values = [getattr(variant, f) for f in _RATIO_FIELDS]
            missing = [f for f, val in zip(_RATIO_FIELDS, values, strict=True) if val is None]
            if missing:
                raise ValueError(
                    f"{label}: ratio metric requires {', '.join(missing)} for {variant.name}."
                )
            validate_ratio_aggregates(variant.visitors, *values, label=f"{label} ({variant.name})")


def _resolve_submetric_variants(
    primary_variants: list[VariantInput],
    sub_variants: list[VariantInput],
    metric: str,
    label: str,
) -> tuple[list[VariantInput], VariantInput, list[VariantInput]]:
    primary_names = [v.name for v in primary_variants]
    if len(set(primary_names)) != len(primary_names):
        raise ValueError(f"{label} cannot be matched when primary variant names are not unique.")

    sub_names = [v.name for v in sub_variants]
    if len(set(sub_names)) != len(sub_names):
        raise ValueError(f"{label} contains duplicate variant names.")

    primary_set = set(primary_names)
    sub_set = set(sub_names)
    unknown = sorted(sub_set - primary_set)
    if unknown:
        raise ValueError(
            f"{label} contains unknown variant(s): {', '.join(unknown)}. "
            f"Expected: {', '.join(primary_names)}."
        )
    missing = [name for name in primary_names if name not in sub_set]
    if missing:
        raise ValueError(f"{label} is missing variant(s): {', '.join(missing)}.")

    sub_by_name = {v.name: v for v in sub_variants}
    ordered = [replace(sub_by_name[p.name], is_control=p.is_control) for p in primary_variants]
    _validate_variant_metrics(ordered, metric, label)
    return ordered, *_split_arms(ordered)


def _validate_sequential_tau(value: object, method: str, label: str = "") -> None:
    """An explicit tau must be a positive finite number, and only sequential mode uses it."""
    if value is None:
        return
    prefix = f"{label}: " if label else ""
    if not _is_finite_number(value) or value <= 0:
        raise ValueError(f"{prefix}sequential_tau must be positive and finite, got {value!r}.")
    if method != "sequential":
        raise ValueError(f"{prefix}sequential_tau only applies when method is 'sequential'.")


def _validate_guardrail_item(inp: AnalysisInput, item: GuardrailInput) -> None:
    if not isinstance(item.name, str) or not item.name.strip():
        raise ValueError("Guardrail 'name' must be a non-empty string.")
    label = f"Guardrail {item.name!r}"
    direction = item.direction.lower().strip()
    if direction not in {"increase", "decrease"}:
        raise ValueError(f"guardrail direction must be 'increase' or 'decrease' for {item.name}.")
    if not _is_finite_number(item.max_relative_change) or item.max_relative_change < 0:
        raise ValueError(f"{label}: max_relative_change must be a finite non-negative number.")

    if item.variants is not None:
        if item.control is not None or item.treatment is not None:
            raise ValueError(
                f"{label}: statistical guardrail cannot specify both 'variants' and scalar "
                "'control'/'treatment'."
            )
        if item.metric is None:
            raise ValueError(
                f"{label}: statistical guardrail with 'variants' requires 'metric' "
                "('conversion_rate', 'arpu', or 'ratio')."
            )
        _validate_sequential_tau(item.sequential_tau, inp.method, label)
        _resolve_submetric_variants(inp.variants, item.variants, item.metric, label)
    else:
        if item.metric is not None:
            raise ValueError(f"{label}: 'metric' requires 'variants' for a statistical guardrail.")
        if item.sequential_tau is not None:
            raise ValueError(
                f"{label}: 'sequential_tau' requires 'variants' for a statistical guardrail."
            )
        if item.control is None or item.treatment is None:
            raise ValueError(
                f"{label}: threshold guardrail requires numeric 'control' and 'treatment'."
            )
        for field_name in ("control", "treatment"):
            if not _is_finite_number(getattr(item, field_name)):
                raise ValueError(f"{label}: {field_name} must be a finite number.")


def _validate_priors(inp: AnalysisInput) -> None:
    if inp.priors is None:
        return
    if inp.method != "bayesian":
        raise ValueError(
            f"priors only apply when method is 'bayesian'; remove them for method '{inp.method}'."
        )
    if not isinstance(inp.priors, BayesianPriors):
        raise ValueError("'priors' must be a BayesianPriors instance.")
    if inp.priors.beta is None and inp.priors.nig is None:
        raise ValueError("'priors' cannot be empty; specify 'beta' or 'nig'.")

    if inp.priors.beta is not None:
        if not isinstance(inp.priors.beta, BetaPrior):
            raise ValueError("'priors.beta' must be a BetaPrior instance.")
        _require_finite_float(inp.priors.beta.alpha_prior, "priors.beta.alpha_prior", positive=True)
        _require_finite_float(inp.priors.beta.beta_prior, "priors.beta.beta_prior", positive=True)

    if inp.priors.nig is not None:
        if not isinstance(inp.priors.nig, NigPrior):
            raise ValueError("'priors.nig' must be a NigPrior instance.")
        _require_finite_float(inp.priors.nig.mu0, "priors.nig.mu0")
        _require_finite_float(inp.priors.nig.kappa0, "priors.nig.kappa0", positive=True)
        _require_finite_float(inp.priors.nig.alpha0, "priors.nig.alpha0", positive=True)
        _require_finite_float(inp.priors.nig.beta0, "priors.nig.beta0", positive=True)

    if _has_cuped(inp.variants):
        if inp.priors.beta is not None:
            raise ValueError(
                "CUPED-adjusted Bayesian analysis uses a Normal-Inverse-Gamma model "
                "('priors.nig'), not a Beta prior ('priors.beta')."
            )
    elif inp.primary_metric == "conversion_rate":
        if inp.priors.nig is not None:
            raise ValueError(
                "Bayesian conversion_rate analysis uses a Beta prior ('priors.beta'), "
                "not a Normal-Inverse-Gamma prior ('priors.nig')."
            )
    elif inp.primary_metric == "arpu":
        if inp.priors.beta is not None:
            raise ValueError(
                "Bayesian ARPU analysis uses a Normal-Inverse-Gamma prior ('priors.nig'), "
                "not a Beta prior ('priors.beta')."
            )
    else:
        raise ValueError(
            "Custom Bayesian priors are not supported for 'ratio' metrics because Bayesian "
            "ratio mode uses an asymptotic Delta-method normal approximation."
        )


def _validate_rope(inp: AnalysisInput) -> None:
    if inp.rope is None:
        return
    if inp.method != "bayesian":
        raise ValueError(
            f"rope only applies when method is 'bayesian'; remove it for method '{inp.method}'."
        )
    if not isinstance(inp.rope, (tuple, list)) or len(inp.rope) != 2:
        raise ValueError("'rope' must be a 2-element (low, high) pair with low < high.")
    low = _require_finite_float(inp.rope[0], "rope[0]")
    high = _require_finite_float(inp.rope[1], "rope[1]")
    if low >= high:
        raise ValueError(f"'rope' requires low < high, got [{low}, {high}].")


def _ordered_stratum_variants(
    primary_variants: list[VariantInput],
    stratum: StratumInput,
    primary_by_name: dict[str, VariantInput] | None = None,
) -> list[VariantInput]:
    """Align a stratum's variants to primary_variants order, inheriting expected_share if omitted."""
    p_map = (
        primary_by_name if primary_by_name is not None else {v.name: v for v in primary_variants}
    )
    s_map = {v.name: v for v in stratum.variants}
    ordered: list[VariantInput] = []
    for p in primary_variants:
        sv = s_map[p.name]
        share = sv.expected_share if sv.expected_share is not None else p_map[p.name].expected_share
        ordered.append(replace(sv, is_control=p.is_control, expected_share=share))
    return ordered


def _validate_strata(inp: AnalysisInput) -> None:
    if not inp.strata:
        return
    if len(inp.strata) < 2:
        raise ValueError("Stratified analysis requires at least 2 strata.")
    if _has_cuped(inp.variants) or any(_has_cuped(s.variants) for s in inp.strata):
        raise ValueError("Stratified analysis cannot be combined with CUPED covariates.")

    primary_names = [v.name for v in inp.variants]
    if len(set(primary_names)) != len(primary_names):
        raise ValueError("Stratified analysis requires unique primary variant names.")
    primary_set = set(primary_names)
    primary_by_name = {v.name: v for v in inp.variants}

    seen_strata: set[str] = set()
    per_stratum_maps: list[dict[str, VariantInput]] = []
    for stratum in inp.strata:
        if not isinstance(stratum.name, str) or not stratum.name.strip():
            raise ValueError("Each stratum 'name' must be a non-empty string.")
        if stratum.name in seen_strata:
            raise ValueError(f"Duplicate stratum name: {stratum.name!r}.")
        seen_strata.add(stratum.name)

        s_names = [v.name for v in stratum.variants]
        if len(set(s_names)) != len(s_names):
            raise ValueError(f"Stratum {stratum.name!r} contains duplicate variant names.")
        s_set = set(s_names)
        unknown = sorted(s_set - primary_set)
        if unknown:
            raise ValueError(
                f"Stratum {stratum.name!r} contains unknown variant(s): {', '.join(unknown)}. "
                f"Expected: {', '.join(primary_names)}."
            )
        missing = [name for name in primary_names if name not in s_set]
        if missing:
            raise ValueError(
                f"Stratum {stratum.name!r} is missing variant(s): {', '.join(missing)}."
            )

        s_map = {v.name: v for v in stratum.variants}
        for p in inp.variants:
            sv = s_map[p.name]
            if sv.is_control != p.is_control:
                raise ValueError(
                    f"Stratum {stratum.name!r} variant {p.name!r} has "
                    f"is_control={sv.is_control}, which disagrees with primary variant "
                    f"is_control={p.is_control}."
                )
            if (
                sv.expected_share is not None
                and p.expected_share is not None
                and sv.expected_share != p.expected_share
            ):
                raise ValueError(
                    f"Stratum {stratum.name!r} variant {p.name!r} has "
                    f"expected_share={sv.expected_share}, which disagrees with primary variant "
                    f"expected_share={p.expected_share}."
                )

        ordered = _ordered_stratum_variants(inp.variants, stratum, primary_by_name)
        _validate_variant_metrics(ordered, inp.primary_metric, f"Stratum {stratum.name!r}")
        resolve_expected_proportions(ordered, inp.expected_split)
        per_stratum_maps.append(s_map)

    for p in inp.variants:
        matching = [m[p.name] for m in per_stratum_maps]
        vis_sum = sum(v.visitors for v in matching)
        if vis_sum != p.visitors:
            raise ValueError(
                f"Top-level variant {p.name!r} visitors ({p.visitors}) does not match "
                f"sum across strata ({vis_sum})."
            )
        conv_sum = sum(v.conversions for v in matching)
        if (
            inp.primary_metric == "conversion_rate" or p.conversions != 0 or conv_sum != 0
        ) and conv_sum != p.conversions:
            raise ValueError(
                f"Top-level variant {p.name!r} conversions ({p.conversions}) does not match "
                f"sum across strata ({conv_sum})."
            )
        for field_name in _STRATUM_ADDITIVE_FLOAT_FIELDS:
            top_val = getattr(p, field_name)
            s_vals = [getattr(v, field_name) for v in matching]
            if top_val is None and all(val is None for val in s_vals):
                continue
            if top_val is None or any(val is None for val in s_vals):
                raise ValueError(
                    f"Variant {p.name!r}: field '{field_name}' must be present on both top-level "
                    "variant and all strata, or omitted from all."
                )
            if not _is_finite_number(top_val) or any(not _is_finite_number(val) for val in s_vals):
                raise ValueError(
                    f"Variant {p.name!r}: field '{field_name}' must be finite across top-level "
                    "variant and all strata."
                )
            summed = float(sum(s_vals))
            top_f = float(top_val)
            scale = max(abs(top_f), abs(summed), sum(abs(float(val)) for val in s_vals))
            mismatch = top_f != 0.0 if scale == 0.0 else abs(top_f - summed) > 1e-6 * scale
            if mismatch:
                raise ValueError(
                    f"Top-level variant {p.name!r} {field_name} ({top_f}) does not match "
                    f"sum across strata ({summed})."
                )


def validate_input(inp: AnalysisInput) -> None:
    if not inp.variants or len(inp.variants) < 2:
        raise ValueError("At least 2 variants are required.")

    controls = [v for v in inp.variants if v.is_control]
    if len(controls) != 1:
        raise ValueError("Exactly one variant must have is_control=true.")

    for variant in inp.variants:
        if variant.visitors <= 0:
            raise ValueError(f"visitors must be positive for {variant.name}.")
        _check_counts(variant, "")
        if variant.conversions < 0:
            raise ValueError(f"conversions must be non-negative for {variant.name}.")
        if variant.conversions > variant.visitors:
            raise ValueError(
                f"conversions cannot exceed visitors for {variant.name}. "
                "This usually means the success metric is not binary per denominator unit "
                "(for example total clicks per visit instead of visits with at least one click)."
            )

    resolve_expected_proportions(inp.variants, inp.expected_split)

    if inp.alpha <= 0 or inp.alpha >= 1:
        raise ValueError("alpha must be in (0, 1).")

    if inp.samples <= 0:
        raise ValueError("samples must be positive.")
    if inp.method == "bayesian" and inp.samples * len(inp.variants) > MAX_POSTERIOR_DRAWS:
        limit = MAX_POSTERIOR_DRAWS // len(inp.variants)
        raise ValueError(
            f"samples={inp.samples:,} across {len(inp.variants)} variants exceeds the "
            f"{MAX_POSTERIOR_DRAWS:,} posterior-draw memory limit; use at most {limit:,}. "
            "The default of 50,000 already keeps Monte Carlo error well below 1 percentage point."
        )
    if (
        inp.method == "bayesian"
        and inp.strata
        and inp.samples * len(inp.variants) * len(inp.strata) > MAX_POSTERIOR_DRAWS
    ):
        limit = MAX_POSTERIOR_DRAWS // (len(inp.variants) * len(inp.strata))
        raise ValueError(
            f"samples={inp.samples:,} across {len(inp.variants)} variants and "
            f"{len(inp.strata)} strata exceeds the {MAX_POSTERIOR_DRAWS:,} posterior-draw "
            f"memory limit; use at most {limit:,}."
        )

    if inp.method not in {"bayesian", "sequential", "fixed"}:
        raise ValueError("method must be 'bayesian', 'sequential', or 'fixed'.")
    _validate_sequential_tau(inp.sequential_tau, inp.method)
    _validate_correction(inp.method, inp.correction)
    if inp.primary_metric not in SUPPORTED_METRICS:
        raise ValueError("primary_metric must be 'conversion_rate', 'arpu', or 'ratio'.")
    _validate_priors(inp)
    _validate_rope(inp)

    if inp.method == "bayesian" and inp.decision_policy.enabled:
        if inp.decision_policy.thresholds is None:
            raise ValueError(
                "Bayesian decision policy is enabled but thresholds were not provided."
            )
        thresholds = inp.decision_policy.thresholds
        if not (0 < thresholds.bayes_prob_beats_control < 1):
            raise ValueError("bayes_prob_beats_control must be in (0, 1).")
        if (
            thresholds.max_expected_loss is not None
            and thresholds.max_relative_expected_loss is not None
        ):
            raise ValueError(
                "Specify either max_expected_loss or max_relative_expected_loss, not both."
            )
        for name in ("max_expected_loss", "max_relative_expected_loss"):
            value = getattr(thresholds, name)
            if value is not None and (not _is_finite_number(value) or value < 0):
                raise ValueError(f"{name} must be non-negative and finite, got {value!r}.")

    if inp.primary_metric == "arpu":
        for variant in inp.variants:
            if variant.revenue_sum is None or variant.revenue_sum_squares is None:
                raise ValueError(
                    f"ARPU requires revenue_sum and revenue_sum_squares for {variant.name}."
                )
            _check_revenue_sums(variant, "")
    elif inp.primary_metric == "ratio":
        _validate_variant_metrics(inp.variants, "ratio", "Primary metric")

    _validate_strata(inp)

    if inp.covariate_names is not None and not _has_cuped(inp.variants):
        raise ValueError("covariate_names requires CUPED covariate fields on variants.")
    if inp.cross_fit_cuped is not None:
        if not isinstance(inp.cross_fit_cuped, CrossFitCupedPayload):
            raise ValueError("Invalid cross-fitted CUPED payload.")
        if not _has_cuped(inp.variants):
            raise ValueError("Cross-fitted CUPED requires CUPED covariate fields on variants.")

    if inp.cuped_row_moments is not None:
        if not isinstance(inp.cuped_row_moments, RowCupedMomentsPayload):
            raise ValueError("Invalid row-level CUPED moments.")
        if not _has_cuped(inp.variants):
            raise ValueError("Row-level CUPED moments require CUPED covariate fields on variants.")

    for item in inp.guardrails:
        _validate_guardrail_item(inp, item)

    for sec in inp.secondary_metrics:
        if not isinstance(sec.name, str) or not sec.name.strip():
            raise ValueError("Secondary metric 'name' must be a non-empty string.")
        label = f"Secondary metric {sec.name!r}"
        _validate_sequential_tau(sec.sequential_tau, inp.method, label)
        _resolve_submetric_variants(inp.variants, sec.variants, sec.metric, label)

    _validate_look_id(inp.look_id)


def compute_input_hash(inp: AnalysisInput) -> str:
    """Deterministic SHA-256 hash of the canonicalized statistical input payload.

    Excludes ``look_id`` and ``input_interpretation`` so identical data with different
    look identifiers or source paths produces the same hash.
    """
    priors_canonical: dict[str, Any] | None = None
    if inp.priors is not None:
        priors_canonical = {
            "beta": (
                {
                    "alpha_prior": float(inp.priors.beta.alpha_prior),
                    "beta_prior": float(inp.priors.beta.beta_prior),
                }
                if inp.priors.beta is not None
                else None
            ),
            "nig": (
                {
                    "mu0": float(inp.priors.nig.mu0),
                    "kappa0": float(inp.priors.nig.kappa0),
                    "alpha0": float(inp.priors.nig.alpha0),
                    "beta0": float(inp.priors.nig.beta0),
                }
                if inp.priors.nig is not None
                else None
            ),
        }
    rope_canonical = [float(inp.rope[0]), float(inp.rope[1])] if inp.rope is not None else None
    canonical_payload: dict[str, Any] = {
        "experiment_name": inp.experiment_name,
        "method": inp.method,
        "primary_metric": inp.primary_metric,
        "alpha": inp.alpha,
        "sequential_tau": inp.sequential_tau,
        "correction": inp.correction,
        "variants": [asdict(v) for v in inp.variants],
        "guardrails": [asdict(g) for g in inp.guardrails],
        "secondary_metrics": [asdict(s) for s in inp.secondary_metrics],
        "expected_split": inp.expected_split,
        "decision_policy": asdict(inp.decision_policy),
        "samples": inp.samples,
        "random_seed": inp.random_seed,
        "priors": priors_canonical,
        "rope": rope_canonical,
    }
    if inp.strata:
        canonical_payload["strata"] = [asdict(s) for s in inp.strata]
    if inp.covariate_names is not None:
        canonical_payload["covariate_names"] = list(inp.covariate_names)
    if inp.cross_fit_cuped is not None:
        canonical_payload["cuped_cross_fit"] = {
            "folds": inp.cross_fit_cuped.folds,
            "seed": inp.cross_fit_cuped.seed,
            "arms": inp.cross_fit_cuped.arms,
        }
    if inp.cuped_row_moments is not None:
        # The uncentred sums on the variants cannot tell apart large-offset covariates.
        canonical_payload["cuped_row_moments"] = asdict(inp.cuped_row_moments)
    canonical_json = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return "sha256:" + hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def _validate_correction(method: str, correction: str | None) -> None:
    if correction is None:
        return
    if correction not in CORRECTIONS:
        raise ValueError(f"correction must be one of: {', '.join(CORRECTIONS)}.")
    if method == "bayesian" and correction != "none":
        raise ValueError(
            "correction only applies when method is 'sequential' or 'fixed'; Bayesian mode "
            "reports joint multi-arm probabilities (probability_best) instead. Remove it."
        )
    if correction == "ebh" and method != "sequential":
        raise ValueError(
            "correction 'ebh' needs e-values, which only method 'sequential' produces; use "
            "'bh' for false discovery rate control with method 'fixed'."
        )


def effective_correction(inp: AnalysisInput) -> str:
    """The correction that runs: the input's, else bonferroni (none for bayesian)."""
    if inp.correction is not None:
        return inp.correction
    return "none" if inp.method == "bayesian" else "bonferroni"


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


def evaluate_aa_check(result: AnalysisResult, inp: AnalysisInput) -> dict[str, Any]:
    """Evaluate A/A pre-period validation checks on a completed analysis result."""
    srm_passed = bool(result.srm.passed)
    cuped = result.analysis_settings.input_interpretation.get("cuped")
    covariate_balanced: bool | None = (
        not bool(cuped.get("covariate_imbalanced")) if isinstance(cuped, dict) else None
    )
    if inp.method in {"fixed", "sequential"}:
        flagged_variants = [c.treatment for c in result.comparisons if c.significant]
    else:
        flagged_variants = [
            c.treatment for c in result.comparisons if _is_bayesian_aa_flagged(c, inp.alpha)
        ]
    null_preserved = len(flagged_variants) == 0
    passed = srm_passed and null_preserved and (covariate_balanced is not False)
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
        if covariate_balanced is False:
            failures.append("CUPED pre-experiment covariate imbalance detected")
        if not null_preserved:
            failures.append(
                f"false-positive difference detected for variant(s): {', '.join(flagged_variants)}"
            )
        reason = f"A/A validation failed: {'; '.join(failures)}."
    return {
        "srm_passed": srm_passed,
        "covariate_balanced": covariate_balanced,
        "flagged_variants": flagged_variants,
        "null_preserved": null_preserved,
        "passed": passed,
        "reason": reason,
    }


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
    if history is not None and inp.method != "sequential":
        raise ValueError("A sequential state file only applies when method is 'sequential'.")
    if history is not None and inp.strata:
        raise ValueError("Stratified analysis cannot be combined with a sequential state file.")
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
            if not evaluate_srm(ordered, expected_split=inp.expected_split).passed:
                risk_flags.append("stratum_srm_detected")
                break
    if cuped_diag is not None and cuped_diag.get("covariate_imbalanced"):
        risk_flags.append("covariate_imbalance")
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
        inp.method == "bayesian"
        and inp.primary_metric == "arpu"
        and cuped_arms is None
        and any(v.visitors < 2 for v in (control, *treatments))
    ):
        risk_flags.append("insufficient_arpu_variance")
    if inp.method == "fixed" and inp.look_id is not None:
        risk_flags.append("fixed_horizon_peeking")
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


def analyze(
    inp: AnalysisInput,
    *,
    history: LookHistory | None = None,
    aa_mode: bool = False,
) -> AnalysisResult:
    """Analyze an experiment; inputs too extreme to compute with raise ``ValueError``.

    ``history`` (sequential only) holds the earlier looks of the same experiment, from a
    ``--state`` file: tau stays as it was at the first look, and the verdict is decided on the
    running maximum e-value when the correction allows it (see ``ablift.state``).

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
        raise ValueError("A/A mode cannot be combined with a sequential state file.")
    if aa_mode and inp.decision_policy.enabled:
        inp = replace(
            inp, decision_policy=DecisionPolicy(enabled=False, thresholds=None, source="none")
        )
    validate_input(inp)
    if history is not None and inp.method != "sequential":
        raise ValueError("A sequential state file only applies when method is 'sequential'.")
    if history is not None and inp.strata:
        raise ValueError("Stratified analysis cannot be combined with a sequential state file.")
    control, treatments = _split_arms(inp.variants)

    cuped_arms: dict[str, CupedArm] | None = None
    cuped_diag: dict[str, Any] | None = None
    if _has_cuped(inp.variants):
        cuped_arms, cuped_diag = _compute_cuped_for_input(inp)

    guardrail_results = evaluate_guardrails(inp)
    guardrails_passed = all(g.passed for g in guardrail_results)
    srm_result = evaluate_srm(inp.variants, expected_split=inp.expected_split)
    sequential_taus = history.sequential_taus() if history is not None else None
    comparisons, bayesian_arms = _run_metric_comparisons(
        inp, control, treatments, cuped_arms=cuped_arms, sequential_taus=sequential_taus
    )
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
        )
    )

    input_interpretation = _public_interpretation(inp.input_interpretation)
    data_risk_flags: list[str] = []
    data_risk_flags += _input_risk_flags(input_interpretation)
    if not srm_result.passed:
        data_risk_flags.append("srm_detected")
    if not guardrails_passed:
        global_failed = any(g.variant is None and not g.passed for g in guardrail_results)
        blocked = {g.variant for g in guardrail_results if g.variant is not None and not g.passed}
        all_blocked = len(blocked) >= len(comparisons)
        if global_failed or all_blocked or not blocked:
            data_risk_flags.append("guardrail_failure")
        else:
            data_risk_flags.append("some_variants_guardrail_failure")

    if cuped_diag is not None:
        input_interpretation["cuped"] = cuped_diag
        if cuped_diag.get("covariate_imbalanced"):
            data_risk_flags.append("covariate_imbalance")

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
        inp.method == "bayesian"
        and inp.primary_metric == "arpu"
        and cuped_arms is None
        and any(v.visitors < 2 for v in (control, *treatments))
    ):
        data_risk_flags.append("insufficient_arpu_variance")

    if inp.method == "fixed" and inp.look_id is not None:
        data_risk_flags.append("fixed_horizon_peeking")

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


def _validate_weight(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a positive number, got {value!r}.")
    weight = float(value)
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError(f"{label} must be a finite positive number, got {value!r}.")
    return weight


def resolve_expected_proportions(
    variants: list[VariantInput],
    expected_split: list[float] | dict[str, float] | None = None,
) -> list[float]:
    """Resolve and normalize expected traffic allocation proportions across variants."""
    if not variants:
        raise ValueError("At least 2 variants are required.")

    has_share = [v.expected_share is not None for v in variants]
    if expected_split is not None and any(has_share):
        raise ValueError(
            "Cannot specify both top-level 'expected_split' and per-variant 'expected_share'. "
            "Use only one."
        )

    weights: list[float]
    if any(has_share):
        if not all(has_share):
            missing = [v.name for v in variants if v.expected_share is None]
            raise ValueError(
                "expected_share must be set on all variants or none; "
                f"missing for: {', '.join(missing)}."
            )
        weights = [
            _validate_weight(v.expected_share, f"expected_share for variant '{v.name}'")
            for v in variants
        ]
    elif expected_split is not None:
        if isinstance(expected_split, list):
            if len(expected_split) != len(variants):
                raise ValueError(
                    f"expected_split length ({len(expected_split)}) must match "
                    f"number of variants ({len(variants)})."
                )
            weights = [
                _validate_weight(w, f"expected_split[{i}]") for i, w in enumerate(expected_split)
            ]
        elif isinstance(expected_split, dict):
            variant_names = [v.name for v in variants]
            if len(set(variant_names)) != len(variant_names):
                raise ValueError(
                    "expected_split mapping cannot be used when variant names are not unique."
                )
            variant_set = set(variant_names)
            expected_keys = set(expected_split.keys())
            unknown = sorted(str(k) for k in expected_keys - variant_set)
            if unknown:
                raise ValueError(
                    f"expected_split contains unknown variant name(s): {', '.join(unknown)}. "
                    f"Expected: {', '.join(variant_names)}."
                )
            missing = [name for name in variant_names if name not in expected_split]
            if missing:
                raise ValueError(f"expected_split is missing variant(s): {', '.join(missing)}.")
            weights = [
                _validate_weight(expected_split[v.name], f"expected_split[{v.name!r}]")
                for v in variants
            ]
        else:
            raise ValueError(
                "expected_split must be a list of positive weights or a mapping of "
                "variant names to positive weights."
            )
    else:
        return [1.0 / len(variants)] * len(variants)

    total_weight = sum(weights)
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("expected_split weights sum must be finite and positive.")

    proportions = [w / total_weight for w in weights]
    if any(not math.isfinite(p) or p <= 0 for p in proportions):
        raise ValueError("Normalized expected proportions must all be finite and positive.")
    return proportions


def evaluate_srm(
    variants: list[VariantInput],
    expected_split: list[float] | dict[str, float] | None = None,
) -> SrmResult:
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
    passed = p_value >= 0.001
    return SrmResult(
        passed=passed,
        p_value=p_value,
        observed=observed,
        expected=expected,
        expected_proportions=proportions,
        reason=(
            f"No strong SRM evidence: p = {p_value:.3g} >= 0.001, the SRM threshold."
            if passed
            else f"Potential sample ratio mismatch: p = {p_value:.3g} < 0.001, the SRM threshold."
        ),
    )


# (metric, control mean, treatment mean, se) -> the mSPRT tau used when none is given.
DefaultTau = Callable[[str, float, float, float], float]


def _run_metric_comparisons(
    inp: AnalysisInput,
    control: VariantInput,
    treatments: list[VariantInput],
    *,
    cuped_arms: dict[str, CupedArm] | None = None,
    sequential_taus: TauPins | None = None,
    default_tau: DefaultTau = default_sequential_tau,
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
            control_denom_draws=control_denom_draws,
            rope=inp.rope,
        )
    return (
        _frequentist_comparisons(
            inp,
            control,
            treatments,
            cuped_arms=cuped_arms,
            sequential_taus=sequential_taus,
            default_tau=default_tau,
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
) -> AnalysisInput:
    return AnalysisInput(
        experiment_name=f"{inp.experiment_name}:{name}",
        method=inp.method,
        variants=variants,
        primary_metric=metric,
        alpha=inp.alpha,
        # A sub-metric has its own scale and unit: its own tau or its own default, never the
        # primary metric's. Likewise primary priors and ROPE never leak into sub-metrics.
        sequential_tau=sequential_tau,
        correction=correction if correction is not None else inp.correction,
        decision_policy=inp.decision_policy,
        random_seed=inp.random_seed,
        samples=inp.samples,
        priors=None,
        rope=None,
    )


# Slack on top of the n-ulp summation bound when deciding whether an arm's mean is 0 up to
# floating-point cancellation (e.g. refunds netting to 0.1 + 0.2 - 0.3 = 5.55e-17).
_CONTROL_ZERO_ULPS = 16


def _unadjusted_control_mean(control: VariantInput, metric: str) -> float:
    """Control arm's unadjusted rate, ARPU mean, or ratio (before any CUPED shift)."""
    if metric == "conversion_rate":
        return control.conversions / control.visitors
    if metric == "ratio":
        return float(control.numerator_sum or 0.0) / float(control.denominator_sum or 1.0)
    return float(control.revenue_sum or 0.0) / control.visitors


def _control_mean_is_zero(control: VariantInput, metric: str) -> bool:
    """True when the unadjusted control mean is 0 or within summation rounding of 0.

    For ARPU and ratio metrics, summing ``n`` signed values (such as purchases and refunds) in
    float64 can leave cancellation residue up to about ``(n / 2) * eps * sum(|y_i|)``, bounded
    via Cauchy-Schwarz by ``n * eps * n * RMS`` (``n * eps * RMS`` on the mean). Scaling by
    ``RMS = sqrt(sum_sq) / sqrt(n)`` keeps the check unit-invariant: genuinely tiny positive
    values (e.g. ``1e-9``) have an equally tiny ``RMS`` and stay non-zero, while cancelled
    sums (``0.1 + 0.2 - 0.3``) have a large ``RMS`` and are treated as 0.
    """
    if metric == "conversion_rate":
        return control.conversions == 0
    n = control.visitors
    if metric == "ratio":
        total = float(control.numerator_sum or 0.0)
        sum_sq = float(control.numerator_sum_squares or 0.0)
    else:
        total = float(control.revenue_sum or 0.0)
        sum_sq = float(control.revenue_sum_squares or 0.0)
    if total == 0.0:
        return True
    if sum_sq <= 0.0:
        return False
    rms = math.sqrt(sum_sq) / math.sqrt(n)
    tol = min((n + _CONTROL_ZERO_ULPS) * _EPS, 0.5) * rms
    return abs(total / n) <= tol


def _relative(diff: float, control: float) -> float | None:
    """``diff`` relative to ``|control|``, or ``None`` when that is undefined (control is 0)."""
    if control == 0:
        return None
    rel = diff / abs(control)
    return rel if math.isfinite(rel) else None


def _relative_for_control(diff: float, control: VariantInput, metric: str) -> float | None:
    """``diff`` relative to ``|unadjusted control mean|``, or ``None`` when that is 0 up to rounding."""
    if _control_mean_is_zero(control, metric):
        return None
    return _relative(diff, _unadjusted_control_mean(control, metric))


def expected_loss_cutoff(inp: AnalysisInput, control: VariantInput) -> float | None:
    """Absolute expected-loss cutoff for the Bayesian ship rule.

    ``max_relative_expected_loss`` scales with ``|unadjusted control value|`` (the same
    baseline ``relative_lift`` uses), so the cutoff is in metric units and the decision does
    not depend on them. Returns ``None`` when that baseline is 0 up to rounding: a loss
    relative to 0 is undefined, so no treatment can meet it.
    """
    thresholds = inp.decision_policy.thresholds
    assert thresholds is not None
    if thresholds.max_relative_expected_loss is None:
        assert thresholds.max_expected_loss is not None
        return float(thresholds.max_expected_loss)
    if _control_mean_is_zero(control, inp.primary_metric):
        return None
    baseline = abs(_unadjusted_control_mean(control, inp.primary_metric))
    return float(thresholds.max_relative_expected_loss) * baseline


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


def _evaluate_statistical_guardrail(
    inp: AnalysisInput, item: GuardrailInput, direction: str
) -> list[GuardrailResult]:
    assert item.variants is not None and item.metric is not None
    ordered, control, treatments = _resolve_submetric_variants(
        inp.variants, item.variants, item.metric, f"Guardrail {item.name!r}"
    )
    # A guardrail with a margin decides on the confidence interval, and only Bonferroni has
    # simultaneous intervals that match its tests. So every statistical guardrail uses
    # Bonferroni (or no correction under 'none'), whatever corrects the primary metric: the
    # verdict at margin 0 then agrees with the verdict as the margin shrinks towards 0.
    guardrail_correction = "none" if effective_correction(inp) == "none" else "bonferroni"
    sub_inp = _submetric_analysis_input(
        inp,
        name=item.name,
        metric=item.metric,
        variants=ordered,
        sequential_tau=item.sequential_tau,
        correction=guardrail_correction,
    )
    limit = f"{item.max_relative_change * 100:.2f}%"
    control_is_zero = _control_mean_is_zero(control, item.metric)

    verdicts: list[tuple[ComparisonResult, bool, str]] = []
    if inp.method == "bayesian":
        rates, draws, _ = _draw_bayesian_samples(sub_inp, [control, *treatments])
        comparisons, _ = _summarize_bayesian_draws(
            ordered, control, treatments, item.metric, rates, draws
        )
        policy = inp.decision_policy
        prob_threshold = (
            policy.thresholds.bayes_prob_beats_control
            if policy.enabled and policy.thresholds is not None
            else 1.0 - inp.alpha
        )
        effective_control = 0.0 if control_is_zero else rates[0]
        margin = _regression_margin(item.max_relative_change, effective_control)
        for comp, t_draws in zip(comparisons, draws[1:], strict=True):
            diff = t_draws - draws[0]
            prob = float(np.mean(diff > margin if direction == "decrease" else diff < -margin))
            passed = prob < prob_threshold
            note = _zero_control_note(effective_control, item.max_relative_change)
            note = f"; {note}" if note else ""
            detail = (
                f"(P(regressed > {limit})={prob:.3f} "
                f"{'<' if passed else '>='} {prob_threshold:.3f}{note})"
            )
            reason = (
                f"No statistically significant regression {detail}"
                if passed
                else f"Statistically significant regression detected {detail}"
            )
            verdicts.append((comp, passed, reason))
    else:
        comparisons, _ = _run_metric_comparisons(
            sub_inp, control, treatments, default_tau=default_guardrail_sequential_tau
        )
        for comp in comparisons:
            effective_control = 0.0 if control_is_zero else comp.control_rate
            margin = _regression_margin(item.max_relative_change, effective_control)
            # Branch on the effective margin, not the configured limit: a control of 0 makes
            # every relative limit a margin of 0, and the significance test and the interval
            # bound can disagree at 0 (Fisher's exact p vs the Newcombe interval).
            if margin == 0.0:
                lift = comp.absolute_lift
                regressed = bool(comp.significant) and (
                    lift > 0 if direction == "decrease" else lift < 0
                )
                p_display = f"{comp.p_value:.6g}" if comp.p_value is not None else "n/a"
                detail = f"p={p_display}"
            else:
                # The p-value tests a zero difference, not the margin, so show the interval
                # bound that decided instead.
                if direction == "decrease":
                    bound, name, cut, beyond = comp.ci_low, "lower", margin, ">"
                    regressed = bound is not None and bound > margin
                else:
                    bound, name, cut, beyond = comp.ci_high, "upper", -margin, "<"
                    regressed = bound is not None and bound < -margin
                if bound is None:
                    detail = "no interval"
                else:
                    op = beyond if regressed else {">": "<=", "<": ">="}[beyond]
                    detail = f"interval {name} bound {bound:.6g} {op} {cut:.6g}"
            if note := _zero_control_note(effective_control, item.max_relative_change):
                detail += f"; {note}"
            verdict = "Statistically" if regressed else "No statistically"
            reason = f"{verdict} significant regression beyond {limit} ({detail})"
            verdicts.append((comp, not regressed, reason))

    return [
        GuardrailResult(
            name=item.name,
            direction=direction,
            control=comp.control_rate,
            treatment=comp.treatment_rate,
            relative_change=comp.relative_lift,
            max_relative_change=item.max_relative_change,
            passed=passed,
            reason=reason,
            variant=comp.treatment,
            mode="statistical",
            comparison=comp,
        )
        for comp, passed, reason in verdicts
    ]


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
        )
        comparisons, bayesian_arms = _run_metric_comparisons(sub_inp, control, treatments)
        results.append(SecondaryMetricResult(sec.name, sec.metric, comparisons, bayesian_arms))
    return results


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
        s_srm = evaluate_srm(s_vars, expected_split=inp.expected_split)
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
                s_vars, s_control, s_treatments, metric, s_rates, s_draws, rope=inp.rope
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
                    ci_low, ci_high = np.quantile(delta_draws, [0.025, 0.975])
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


def _comparison(
    control: VariantInput,
    treatment: VariantInput,
    metric: str,
    control_rate: float,
    treatment_rate: float,
    **stats: Any,
) -> ComparisonResult:
    diff = treatment_rate - control_rate
    stats.setdefault("relative_lift", _relative_for_control(diff, control, metric))
    return ComparisonResult(
        treatment=treatment.name,
        control=control.name,
        metric=metric,
        control_rate=control_rate,
        treatment_rate=treatment_rate,
        absolute_lift=diff,
        **stats,
    )


# Share of the control's posterior allowed on the wrong side of 0 before the relative
# interval is reported as null: the control's 95% interval must exclude 0.
_RELATIVE_CI_TAIL = 0.025


def _finite_or_none(values: np.ndarray) -> list[float | None]:
    return [float(v) if math.isfinite(v) else None for v in values]


def _summarize_bayesian_draws(
    variants: list[VariantInput],
    control: VariantInput,
    treatments: list[VariantInput],
    metric: str,
    rates: list[float],
    draws: list[np.ndarray],
    *,
    control_denom_draws: np.ndarray | None = None,
    rope: tuple[float, float] | None = None,
    use_rates_for_relative: bool = False,
    control_is_zero: bool | None = None,
) -> tuple[list[ComparisonResult], list[BayesianArmSummary]]:
    """Pairwise and joint multi-arm Bayesian summaries from posterior draws.

    ``rates`` and ``draws`` hold the control first, then ``treatments``. The arms are never
    stacked into a (arms x samples) matrix: everything runs arm by arm in three reused
    sample-length buffers, which the quantiles may then partition in place.
    """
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
    if ctrl_zero:
        relative_defined = False
    else:
        # Fieller-style: diff / |control| has a meaningful 95% interval only when the control's
        # own 95% interval excludes 0, i.e. under 2.5% of its draws are on the wrong side of 0.
        # Requiring every draw to clear 0 nulled the interval whenever a single draw out of
        # thousands crossed it, which made the result depend on the seed.
        relative_defined = (
            np.count_nonzero(
                np.less_equal(denom_draws, 0.0, out=mask)
                if raw_control > 0
                else np.greater_equal(denom_draws, 0.0, out=mask)
            )
            < _RELATIVE_CI_TAIL * n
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
            rel_ci_low, rel_ci_high = _finite_or_none(
                np.quantile(rel_buf, [0.025, 0.975], overwrite_input=True)
            )
        ci_low, ci_high = np.quantile(diff, [0.025, 0.975], overwrite_input=True)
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
    mean, var = mean_and_var_from_aggregates(
        n, float(variant.revenue_sum or 0.0), float(variant.revenue_sum_squares or 0.0)
    )
    return mean, var * (n - 1) if n > 1 else 0.0


def _pooled_nig_beta0(
    arms: Sequence[VariantInput],
    *,
    cuped_arms: dict[str, CupedArm] | None = None,
) -> float:
    """Scale-invariant ``beta0 = alpha0 * s2_pool`` from the pooled within-arm sample variance."""
    if cuped_arms is not None:
        total_ss = sum(max(cuped_arms[v.name].ss, 0.0) for v in arms)
        total_dof = sum(max(cuped_arms[v.name].n - 1, 0) for v in arms)
    else:
        total_ss = sum(_arpu_mean_and_ss(v)[1] for v in arms)
        total_dof = sum(max(v.visitors - 1, 0) for v in arms)
    return nig_prior_beta0(total_ss, total_dof)


def _nig_prior_dict(family: str, beta0: float) -> dict[str, Any]:
    return {
        "family": family,
        "mu0": _NIG_MU0,
        "kappa0": _NIG_KAPPA0,
        "alpha0": _NIG_ALPHA0,
        "beta0": beta0,
        "beta0_scale": "pooled_sample_variance",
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


def _draw_bayesian_samples(
    inp: AnalysisInput,
    arms: list[VariantInput],
    *,
    cuped_arms: dict[str, CupedArm] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[list[float], list[np.ndarray], np.ndarray | None]:
    """Point estimate and ``inp.samples`` posterior draws of the metric for each arm, in order.

    Under CUPED, also returns posterior draws for the unadjusted control mean denominator
    (drawn after all arm draws so the seed contract for arm draws is preserved).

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
    nig_beta0: float | None = None
    arpu_moments: list[tuple[float, float]] | None = None
    single_visitor_beta0 = 0.0
    single_visitor_mu0 = _NIG_MU0
    if cuped_arms is not None:
        if custom_nig is None:
            nig_beta0 = _pooled_nig_beta0(arms, cuped_arms=cuped_arms)
    elif inp.primary_metric == "arpu":
        arpu_moments = [_arpu_mean_and_ss(v) for v in arms]
        if custom_nig is None:
            total_ss = sum(ss for _, ss in arpu_moments)
            total_dof = sum(max(v.visitors - 1, 0) for v in arms)
            nig_beta0 = nig_prior_beta0(total_ss, total_dof)
            if any(v.visitors < 2 for v in arms):
                s2_pool = max(total_ss, 0.0) / total_dof if total_dof > 0 else 0.0
                arm_means = [m for m, _ in arpu_moments]
                single_visitor_mu0 = sum(arm_means) / len(arm_means)
                if s2_pool > 0.0:
                    s2_single = s2_pool
                else:
                    devs = [m - single_visitor_mu0 for m in arm_means]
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
            if custom_nig is not None:
                draw = sample_mean_posterior_from_moments(
                    arm.n,
                    arm.mean,
                    arm.ss,
                    size,
                    rng,
                    mu0=custom_nig.mu0,
                    kappa0=custom_nig.kappa0,
                    alpha0=custom_nig.alpha0,
                    beta0=custom_nig.beta0,
                )
            else:
                draw = sample_mean_posterior_from_moments(
                    arm.n, arm.mean, arm.ss, size, rng, beta0=nig_beta0
                )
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
                    mu0=single_visitor_mu0,
                )
            else:
                draw = sample_mean_posterior_from_moments(
                    v.visitors, rate, ss, size, rng, beta0=nig_beta0
                )
        rates.append(rate)
        draws.append(draw)

    control_denom_draws: np.ndarray | None = None
    if cuped_arms is not None:
        control = arms[0]
        raw_control = _unadjusted_control_mean(control, inp.primary_metric)
        control_shift = raw_control - rates[0]
        theta_x_se = cuped_arms[control.name].theta_x_se
        if theta_x_se > 0.0 and not _control_mean_is_zero(control, inp.primary_metric):
            # Y_bar_c = adj_c + theta * (X_bar_c - X_pool): the OLS residual adj_c is
            # orthogonal to X_bar_c, so adding an independent Normal(0, |theta| * SE(X_bar_c))
            # draw restores the full Var(Y_bar_c) and exact Cov(D, Y_bar_c) = -Var(adj_c).
            control_denom_draws = draws[0] + control_shift + rng.normal(0.0, theta_x_se, size=size)
        elif control_shift != 0.0:
            control_denom_draws = draws[0] + control_shift

    return rates, draws, control_denom_draws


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
            resolved_cuped = cuped_arms
            if resolved_cuped is None:
                resolved_cuped, _ = _compute_cuped_for_input(inp)
            control, treatments = _split_arms(inp.variants)
            priors = _nig_prior_dict(
                "cuped_normal_inverse_gamma",
                _pooled_nig_beta0([control, *treatments], cuped_arms=resolved_cuped),
            )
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
            control, treatments = _split_arms(inp.variants)
            priors = _nig_prior_dict(
                "normal_inverse_gamma", _pooled_nig_beta0([control, *treatments])
            )
    elif inp.primary_metric == "ratio":
        priors = {"family": "delta_normal_asymptotic"}
    else:
        priors = {"family": "not_applicable"}

    thresholds = inp.decision_policy.thresholds
    thresholds_out: dict[str, Any] | None = None
    if thresholds is not None:
        control, _ = _split_arms(inp.variants)
        relative = thresholds.max_relative_expected_loss
        thresholds_out = {
            "bayes_prob_beats_control": thresholds.bayes_prob_beats_control,
            "expected_loss_threshold": "absolute" if relative is None else "relative",
            "max_expected_loss": expected_loss_cutoff(inp, control),
            "max_relative_expected_loss": relative,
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
        if inp.method in {"sequential", "fixed"}
        else {"correction": "none", "n_comparisons": n_comparisons}
    )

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
        rope=list(inp.rope) if (inp.method == "bayesian" and inp.rope is not None) else None,
    )


def msprt_statistic(delta_hat: float, se: float, tau: float) -> float:
    """mSPRT likelihood ratio statistic (Johari et al. 2017).

    Reject H0 when this exceeds 1/alpha.
    tau is the prior standard deviation on the effect size (mixing parameter).
    """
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
        a = math.inf if log_a > _LOG_SQRT_1400 else math.exp(log_a)
    exponent = 0.5 * a * a if a < _SQRT_1400 else _MAX_EXPONENT
    shrink = se / h
    if shrink >= sys.float_info.min:
        return shrink * math.exp(exponent)
    # se is negligible next to tau: shrink has underflowed, but exp(exponent) may restore it.
    return math.exp(math.log(se) - math.log(h) + exponent)


# exp(700) is close to the largest double; the mSPRT exponent is capped there.
_MAX_EXPONENT = 700.0
_SQRT_1400 = math.sqrt(2.0 * _MAX_EXPONENT)
_LOG_SQRT_1400 = math.log(_SQRT_1400)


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
) -> list[ComparisonResult]:
    """Multiplicity-adjusted comparisons of each treatment with the control.

    ``sequential_taus`` holds each treatment's mSPRT tau pinned at earlier looks (used unless
    ``sequential_tau`` is set) and records the tau this look used, and whether to pin it.

    ``sequential`` runs the always-valid mSPRT (Johari et al. 2017). ``fixed`` runs a
    two-proportion z-test (Fisher's exact test for sparse tables) with Newcombe intervals
    for conversion rates, a Delta-method z-test for ratios, and Welch's t-test for ARPU and
    every CUPED-adjusted metric.
    """
    metric = inp.primary_metric
    correction = effective_correction(inp)
    alpha_adj = interval_alpha(inp.alpha, len(treatments), correction)
    z_crit = NormalDist().inv_cdf(1.0 - alpha_adj / 2.0)

    def moments(v: VariantInput) -> tuple[float, float, int]:
        """Mean, per-unit sample variance (for a ratio, the estimator's variance) and n."""
        if cuped_arms is not None:
            arm = cuped_arms[v.name]
            return arm.mean, arm.var, arm.n
        if metric == "ratio":
            return *_ratio_mean_and_var(v), v.visitors
        if metric == "arpu":
            return (
                *mean_and_var_from_aggregates(
                    v.visitors, float(v.revenue_sum or 0.0), float(v.revenue_sum_squares or 0.0)
                ),
                v.visitors,
            )
        return v.conversions / v.visitors, 0.0, v.visitors

    c_mean, c_var, c_n = moments(control)
    out: list[ComparisonResult] = []
    for treatment in treatments:
        t_mean, t_var, t_n = moments(treatment)
        diff = t_mean - c_mean

        if inp.method == "sequential":
            exact = False
            if cuped_arms is None and metric == "conversion_rate":
                se = sequential_conversion_se(control.conversions, c_n, treatment.conversions, t_n)
            elif cuped_arms is None and metric == "arpu" and (c_n < 2 or t_n < 2):
                # The variance cannot be estimated; se=0 makes the mSPRT report "no evidence"
                # rather than certainty.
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
            out.append(
                _comparison(
                    control,
                    treatment,
                    metric,
                    c_mean,
                    t_mean,
                    # Always-valid p-value; _apply_correction adjusts it and sets the verdict.
                    raw_p_value=min(1.0, 1.0 / e_val) if e_val > 0 else 1.0,
                    e_value=float(e_val),
                    ci_low=float(diff_lo - margin) if finite else None,
                    ci_high=float(diff_hi + margin) if finite else None,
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
        elif cuped_arms is None and metric == "ratio":
            raw_p, stat, se = delta_ratio_z_test(c_mean, c_var, t_mean, t_var)
            ci = (diff, diff) if se <= 0.0 else (diff - z_crit * se, diff + z_crit * se)
        else:
            raw_p, stat, df, se = welch_t_test_from_moments(c_n, c_mean, c_var, t_n, t_mean, t_var)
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
        out.append(
            _comparison(
                control,
                treatment,
                metric,
                c_mean,
                t_mean,
                raw_p_value=float(raw_p),
                test_statistic=float(stat) if stat is not None else None,
                degrees_of_freedom=float(df) if df is not None else None,
                ci_low=float(ci[0]) if ci is not None else None,
                ci_high=float(ci[1]) if ci is not None else None,
            )
        )
    _apply_correction(out, correction, inp.alpha, sequential=inp.method == "sequential")
    return out


def _apply_correction(
    comparisons: list[ComparisonResult], correction: str, alpha: float, *, sequential: bool
) -> None:
    """Set each comparison's adjusted ``p_value`` and its ``significant`` verdict.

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
            comp.p_value = float(p)
            comp.e_threshold = float(threshold)
            comp.significant = bool(e >= threshold)
        return
    for comp, p in zip(
        comparisons, adjust_p_values(raw_p_values(comparisons), correction), strict=True
    ):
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
        e = e_values[comp.treatment]
        comp.e_value = e
        comp.raw_p_value = min(1.0, 1.0 / e) if e > 0 else 1.0
    _apply_correction(comparisons, correction, alpha, sequential=True)
    for comp, e in zip(comparisons, current, strict=True):
        comp.e_value = e


def raw_p_values(comparisons: list[ComparisonResult]) -> list[float]:
    return [c.raw_p_value if c.raw_p_value is not None else 1.0 for c in comparisons]


def adjusted_difference_se(x1: int, n1: int, x2: int, n2: int) -> float:
    """Agresti-Caffo standard error for a difference in proportions.

    Adds one success and one failure to each arm before estimating the variance, so arms
    with 0% or 100% conversion (common at tiny sample sizes) never yield a zero standard
    error. For realistic sample sizes it is indistinguishable from the unpooled SE.
    """
    p1 = (x1 + 1) / (n1 + 2)
    p2 = (x2 + 1) / (n2 + 2)
    return math.sqrt(p1 * (1 - p1) / (n1 + 2) + p2 * (1 - p2) / (n2 + 2))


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
    p1 = x1 / n1
    p2 = x2 / n2

    pooled = (x1 + x2) / (n1 + n2)
    se = math.sqrt(max(pooled * (1 - pooled) * (1 / n1 + 1 / n2), 1e-18))

    z = (p2 - p1) / se
    p_value = 2 * (1 - NormalDist().cdf(abs(z)))

    unpooled_se = math.sqrt(max((p1 * (1 - p1) / n1) + (p2 * (1 - p2) / n2), 1e-18))

    return p_value, z, unpooled_se


_ZERO_VARIANCE_ULPS = 64


def mean_and_var_from_aggregates(
    n: int, value_sum: float, value_sum_squares: float
) -> tuple[float, float]:
    """Mean and sample variance from ``n``, the sum and the sum of squares.

    For an arm where every user spent the same amount, the centred sum of squares is pure
    rounding error: a few ulps of ``value_sum_squares`` when the aggregates come from pairwise
    summation (``np.sum``, warehouses). Below ``_ZERO_VARIANCE_ULPS * eps * value_sum_squares``
    it is reported as zero variance, so 1000 x 0.70 is exact rather than a round-off variance of
    about 1e-13 and a Welch t of about 1e9. The bound must stay this tight: one scaled by ``n``
    would erase real variance at A/B scale (1e6 users paying 9.99, ~100 paying 10.00).
    Rounding that slips past it still gives a huge t, and so p of about 0 or 1, not a crash.
    """
    mean = value_sum / max(n, 1)
    if n <= 1:
        return mean, 0.0
    centered = value_sum_squares - (value_sum * value_sum) / n
    if centered <= _ZERO_VARIANCE_ULPS * _EPS * abs(value_sum_squares):
        return mean, 0.0
    return mean, centered / (n - 1)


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
    if df <= 0:
        return 1.0
    if not math.isfinite(t_stat):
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
) -> tuple[float, float | None, float | None, float]:
    """Welch's two-sample t-test from sample sizes, means, and sample variances.

    Returns ``(raw_p_value, t_statistic, welch_satterthwaite_df, standard_error)``.
    """
    diff = mean2 - mean1

    if n1 < 2 or n2 < 2:
        return 1.0, None, None, 0.0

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


def fisher_exact_p_value(x1: int, n1: int, x2: int, n2: int) -> float:
    """Two-sided Fisher exact p-value for a 2x2 table, summing tables no likelier than observed."""
    successes = x1 + x2
    total = n1 + n2

    def log_prob(k: int) -> float:  # P(arm 2 has k successes | margins)
        return _log_comb(n2, k) + _log_comb(n1, successes - k) - _log_comb(total, successes)

    k_min, k_max = max(0, successes - n1), min(successes, n2)
    observed = log_prob(x2)
    p = sum(math.exp(lp) for k in range(k_min, k_max + 1) if (lp := log_prob(k)) <= observed + 1e-7)
    return min(1.0, p)


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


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
    pooled = (control.conversions + treatment.conversions) / (n1 + n2)
    return min(n1, n2) * min(pooled, 1.0 - pooled) < 5.0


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

    ``mean``, ``ss``, and ``beta0`` may be arrays that broadcast against ``num_samples`` (e.g.
    shape ``(sims, 1)`` with ``num_samples=(sims, draws)``) to draw many posteriors at once.
    When ``beta0`` is omitted, defaults to ``alpha0 * ss / (n - 1)`` (or ``0.0`` for ``n <= 1``).
    """
    resolved_mu0 = _NIG_MU0 if mu0 is None else mu0
    resolved_kappa0 = _NIG_KAPPA0 if kappa0 is None else kappa0
    resolved_alpha0 = _NIG_ALPHA0 if alpha0 is None else alpha0
    resolved_beta0 = nig_prior_beta0(ss, n - 1) if beta0 is None else np.maximum(beta0, 0.0)
    kappa_n = resolved_kappa0 + n
    mu_n = (resolved_kappa0 * resolved_mu0 + n * mean) / kappa_n
    alpha_n = resolved_alpha0 + 0.5 * n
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


def recommend(
    inp: AnalysisInput,
    comparisons: list[ComparisonResult],
    guardrails_passed: bool,
    srm: SrmResult,
    *,
    guardrails: list[GuardrailResult] | None = None,
    decision_e_values: dict[str, float] | None = None,
) -> Recommendation | None:
    """``decision_e_values``: the e-values the sequential verdicts were decided on, when they
    are not each comparison's own (the running maxima of a ``--state`` history)."""
    if not inp.decision_policy.enabled:
        return None
    if inp.method == "bayesian" and inp.decision_policy.thresholds is None:
        return None

    if not srm.passed:
        return Recommendation(
            action="investigate_data_quality",
            rationale="SRM check failed; assignment or tracking may be biased.",
            decision_confidence=float(1.0 - srm.p_value),
            next_best_action="Audit randomization, traffic filters, and event logging before shipping.",
            risk_flags=["srm_detected"] + ([] if guardrails_passed else ["guardrail_failure"]),
        )
    unit_flags = _unit_risk_flags(inp.input_interpretation)
    if unit_flags:
        return Recommendation(
            action="investigate_data_quality",
            rationale=(
                "Units repeat within an arm or appear in more than one arm, so rows are not "
                "independent units assigned to one arm."
            ),
            decision_confidence=1.0,
            next_best_action=(
                "Deduplicate exposures and drop or audit units seen in both arms before shipping."
            ),
            risk_flags=unit_flags + ([] if guardrails_passed else ["guardrail_failure"]),
        )

    if guardrails is None:
        global_guardrail_failed = not guardrails_passed
        blocked_variants: set[str] = set()
    else:
        global_guardrail_failed = any(g.variant is None and not g.passed for g in guardrails)
        blocked_variants = {g.variant for g in guardrails if g.variant is not None and not g.passed}
        if not guardrails_passed and not global_guardrail_failed and not blocked_variants:
            global_guardrail_failed = True

    if global_guardrail_failed:
        return Recommendation(
            action="do_not_ship",
            rationale="One or more guardrails failed. Keep test running or roll back.",
            # Legacy threshold guardrails are deterministic rules, not statistical tests.
            decision_confidence=1.0,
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
            decision_confidence=1.0,
            next_best_action="Fix guardrail regressions or reduce impact before re-testing.",
            risk_flags=["guardrail_failure"],
        )

    excluded_note = (
        f" Excluded due to guardrail failure: {', '.join(excluded)}." if excluded else ""
    )

    if inp.method == "bayesian":
        assert inp.decision_policy.thresholds is not None
        prob_threshold = inp.decision_policy.thresholds.bayes_prob_beats_control
        control_arm, treatment_arms = _split_arms(inp.variants)
        loss_threshold = expected_loss_cutoff(inp, control_arm)
        arpu_no_cuped = inp.primary_metric == "arpu" and not _has_cuped(inp.variants)
        single_visitor_treatments = {
            t.name for t in treatment_arms if arpu_no_cuped and t.visitors < 2
        }
        if arpu_no_cuped and control_arm.visitors < 2:
            leading_prob = max(
                (
                    c.probability_beats_control
                    for c in eligible
                    if c.probability_beats_control is not None
                ),
                default=0.5,
            )
            risk_flags = ["some_variants_guardrail_failure"] if excluded else []
            return Recommendation(
                action="continue_collecting_data",
                rationale=(
                    "Control arm has fewer than 2 visitors, so ARPU variance cannot be "
                    f"estimated for a ship decision.{excluded_note}"
                ),
                decision_confidence=float(leading_prob),
                next_best_action="Collect at least 2 visitors per arm before making a decision.",
                risk_flags=[*risk_flags, "insufficient_arpu_variance"],
            )

        qualifying_winners = [
            c
            for c in eligible
            if c.treatment not in single_visitor_treatments
            and c.probability_beats_control is not None
            and c.expected_loss is not None
            and c.probability_beats_control > 0.5
            and c.probability_beats_control >= prob_threshold
            and loss_threshold is not None
            and c.expected_loss <= loss_threshold
        ]
        if qualifying_winners:
            winner = min(
                qualifying_winners,
                key=lambda x: (
                    x.multi_arm_expected_loss
                    if x.multi_arm_expected_loss is not None
                    else (x.expected_loss if x.expected_loss is not None else float("inf")),
                    -(x.probability_beats_control or 0.0),
                    -x.absolute_lift,
                ),
            )
            multi_arm_detail = (
                f", P(best)={winner.probability_best:.3f}, "
                f"multi_arm_expected_loss={winner.multi_arm_expected_loss:.6f}"
                if len(comparisons) > 1
                and winner.probability_best is not None
                and winner.multi_arm_expected_loss is not None
                else ""
            )
            return Recommendation(
                action=f"ship_{winner.treatment}",
                rationale=(
                    f"{winner.treatment} passes Bayesian thresholds "
                    f"(P(win)={winner.probability_beats_control:.3f}, "
                    f"expected_loss={winner.expected_loss:.6f}{multi_arm_detail}).{excluded_note}"
                ),
                decision_confidence=float(winner.probability_beats_control or 0.0),
                next_best_action="Roll out gradually and monitor guardrails.",
                risk_flags=["other_variant_guardrail_failure"] if excluded else [],
            )

        qualifying_losers = [
            c
            for c in eligible
            if c.treatment not in single_visitor_treatments
            and c.probability_beats_control is not None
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
                decision_confidence=float(1.0 - max_p_win),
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
        risk_flags = ["some_variants_guardrail_failure"] if excluded else []
        if single_visitor_treatments:
            risk_flags.append("insufficient_arpu_variance")
        if loss_threshold is None:
            return Recommendation(
                action="continue_collecting_data",
                rationale=(
                    "max_relative_expected_loss is undefined because the control value is 0, "
                    f"so no treatment can meet the expected-loss threshold.{excluded_note}"
                ),
                decision_confidence=float(leading_prob),
                next_best_action=(
                    "Collect data until the control value is non-zero, or set an absolute "
                    "max_expected_loss in metric units."
                ),
                risk_flags=[*risk_flags, "relative_expected_loss_undefined"],
            )
        return Recommendation(
            action="continue_collecting_data",
            rationale=(
                f"Bayesian confidence or expected loss thresholds were not met.{excluded_note}"
            ),
            decision_confidence=float(leading_prob),
            next_best_action="Collect more samples until decision thresholds are reached.",
            risk_flags=risk_flags,
        )

    # Fixed-horizon and sequential share the decision logic; only the evidence and the advice
    # differ, because a fixed-horizon test is valid for one planned look only.
    fixed = inp.method == "fixed"

    def e_evidence(c: ComparisonResult) -> str:
        decided = decision_e_values.get(c.treatment) if decision_e_values else None
        if decided is not None and decided != c.e_value:
            return (
                f"running max e-value={decided:.3f} >= threshold={c.e_threshold:.1f}; "
                f"this look's e-value={c.e_value:.3f}"
            )
        return f"e-value={c.e_value:.3f} >= threshold={c.e_threshold:.1f}"

    winners = [c for c in eligible if c.significant and c.absolute_lift > 0]
    losers = [c for c in eligible if c.significant and c.absolute_lift < 0]

    if winners:
        winner = max(winners, key=lambda x: x.absolute_lift)
        evidence = (
            f"Fixed-horizon significance reached for {winner.treatment} "
            f"(adjusted p={winner.p_value:.6g} <= alpha={inp.alpha:g}). "
            "Valid only when evaluated once at the planned experiment end."
            if fixed
            else f"mSPRT significance reached for {winner.treatment} ({e_evidence(winner)})."
        )
        return Recommendation(
            action=f"ship_{winner.treatment}",
            rationale=evidence + excluded_note,
            decision_confidence=float(1.0 - (winner.p_value or 0.0)),
            next_best_action=(
                "Roll out gradually and continue guardrail monitoring. "
                "Do not reuse fixed-horizon testing for repeated peeking."
                if fixed
                else "Roll out gradually and continue guardrail monitoring."
            ),
            risk_flags=(["other_variant_significantly_worse"] if losers else [])
            + (["other_variant_guardrail_failure"] if excluded else []),
        )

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
            decision_confidence=float(1.0 - max(c.p_value or 0.0 for c in losers)),
            next_best_action=(
                "Keep the control and investigate adverse drivers before re-testing."
                if fixed
                else "Roll back treatments and investigate adverse drivers."
            ),
            risk_flags=["guardrail_failure"] if excluded else [],
        )

    best_p = min((c.p_value for c in eligible if c.p_value is not None), default=1.0)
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
        # Strength of evidence for the leading comparison (1 - p-value), on the same scale as
        # the ship/rollback confidences. For sequential it stays below 1 - alpha here.
        decision_confidence=float(1.0 - best_p),
        next_best_action=(
            "Keep the control rather than peeking repeatedly; use --method sequential "
            "for continuous monitoring or plan a new fixed-horizon run."
            if fixed
            else "Collect more data and re-run; the always-valid test controls the error rate "
            "no matter how often you look."
        ),
        risk_flags=(["some_variants_significantly_worse"] if losers else [])
        + (["some_variants_guardrail_failure"] if excluded else []),
    )

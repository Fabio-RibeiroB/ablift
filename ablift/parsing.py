"""Payload parsing and input validation for ``ablift analyze``.

Turns a raw JSON payload into an :class:`AnalysisInput` and rejects malformed or
inconsistent input before any statistics run.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
from dataclasses import asdict, replace
from typing import Any, TypeGuard, cast

import numpy as np

from .models import (
    DEFAULT_MAX_EXPECTED_LOSS,
    DEFAULT_MAX_RELATIVE_EXPECTED_LOSS,
    GUARDRAIL_TESTS,
    AnalysisInput,
    BayesianPriors,
    BetaPrior,
    CrossFitCupedPayload,
    DecisionPolicy,
    DecisionThresholds,
    GuardrailInput,
    NigPrior,
    RowArpuMomentsPayload,
    RowCupedMomentsPayload,
    RowRatioMomentsPayload,
    SecondaryMetricInput,
    StratumInput,
    VariantInput,
)
from .stats import (
    CORRECTIONS,
    check_aggregate_magnitude,
    check_alpha_floor,
    check_arpu_precision,
    check_count_magnitude,
    check_ratio_precision,
    quantile_and_variance,
    sum_of_squares_is_feasible,
    validate_ratio_aggregates,
)
from .table import (
    check_arm_name,
    check_distinct_arms,
    parse_number,
    strip_name_keys,
    variant_name,
)

SUPPORTED_METRICS = {"conversion_rate", "arpu", "ratio", "quantile"}
_METRICS_TEXT = "'conversion_rate', 'arpu', 'ratio', or 'quantile'"
_METHODS = {"bayesian", "sequential", "fixed", "group-sequential"}


# Posterior draws held in memory at once (samples x arms). 20M float64 draws is about 160 MB
# per array; the default of 50,000 samples is far below this.
MAX_POSTERIOR_DRAWS = 20_000_000
# Stratified analysis reports every stratum pair per treatment, so output and run time grow with
# strata squared. 316 strata and one treatment stay under this, and with the posterior-draw cap
# above the slowest Bayesian run it allows takes under a minute.
MAX_INTERACTION_CONTRASTS = 50_000
# Largest prior pseudo-count (Beta alpha/beta, NIG kappa0/alpha0). A stronger prior swamps any
# realistic experiment; a symmetric Beta(1e29, 1e29) already ties 4% of its posterior draws.
MAX_PRIOR_PSEUDO_COUNT = 1e15
# A floor against degenerate estimates (1 or 2 draws can only give 0, 0.5 or 1), not a
# guarantee of stable decisions: a probability or loss near its cutoff can still flip between
# seeds at 1,000 draws, so results near a threshold need more draws (docs/methods.md).
MIN_POSTERIOR_SAMPLES = 1_000


_RATIO_FIELDS = (
    "numerator_sum",
    "numerator_sum_squares",
    "denominator_sum",
    "denominator_sum_squares",
    "numerator_denominator_sum",
)


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    # JSON fields must already be numbers: parse_number would also read numeric text.
    return isinstance(value, (int, float)) and parse_number(value) is not None


def _check_revenue_sums(variant: VariantInput, label: str) -> None:
    """ARPU sums must be finite, small enough to square, and possible for ``visitors`` users."""
    for field_name in ("revenue_sum", "revenue_sum_squares"):
        value = getattr(variant, field_name)
        if not _is_finite_number(value):
            raise ValueError(f"{label}{field_name} must be a finite number for {variant.name}.")
        check_aggregate_magnitude(value, f"{label}{field_name} for {variant.name}")
    total = float(cast(float, variant.revenue_sum))
    total_sq = float(cast(float, variant.revenue_sum_squares))
    if not sum_of_squares_is_feasible(variant.visitors, total, total_sq):
        # Used to be clamped to zero variance, which gave a confidently wrong interval.
        floor = total * total / variant.visitors
        cause = (
            "If every user spent about the same, export the sums with more significant digits."
            if floor - total_sq <= 1e-3 * floor
            else "It must be the sum of each user's squared revenue, not a variance or a "
            "centred sum of squares."
        )
        raise ValueError(
            f"{label}revenue_sum_squares for {variant.name} ({total_sq:g}) is below "
            f"revenue_sum**2 / visitors ({floor:g}), which no {int(variant.visitors)} users "
            f"can produce. {cause}"
        )


def _check_arpu_comparisons(variants: list[VariantInput], label: str) -> None:
    """Each treatment against the control must have a variance its revenue sums can resolve."""
    control = next(v for v in variants if v.is_control)
    for treatment in variants:
        if treatment is not control:
            check_arpu_precision(control, treatment, label)


def _check_ratio_comparisons(variants: list[VariantInput], label: str) -> None:
    """Each treatment against the control must have a variance its ratio sums can resolve."""
    control = next(v for v in variants if v.is_control)
    for treatment in variants:
        if treatment is not control:
            check_ratio_precision(control, treatment, label)


def _is_bool(value: object) -> bool:
    """A Python or numpy boolean (``numpy.bool_`` is not a ``bool`` subclass)."""
    return isinstance(value, bool) or (
        type(value).__module__ == "numpy" and type(value).__name__ in {"bool", "bool_"}
    )


def _is_integer(value: object) -> bool:
    """A true integer (Python or numpy), not a bool."""
    return isinstance(value, numbers.Integral) and not _is_bool(value)


def _is_count(value: object) -> bool:
    """An integer count, or an integral float (JSON Schema "integer" admits 10.0)."""
    return _is_integer(value) or (
        isinstance(value, float) and not _is_bool(value) and value.is_integer()
    )


def check_threshold_fields(thresholds: dict[str, Any]) -> None:
    """Reject fields the legacy ``decision_thresholds`` block does not take, ``enabled`` included."""
    unknown = sorted(set(thresholds) - (_DECISION_POLICY_KEYS - {"enabled"}))
    if unknown:
        raise ValueError(
            f"Unknown decision_thresholds field(s): {', '.join(map(str, unknown))}. "
            f"Expected any of: {', '.join(sorted(_DECISION_POLICY_KEYS - {'enabled'}))}."
        )


def _parse_thresholds(raw: dict[str, Any]) -> DecisionThresholds:
    """Bayesian thresholds from ``decision_policy`` or its legacy alias; null means default."""
    prob_raw = raw.get("bayes_prob_beats_control")
    return DecisionThresholds(
        bayes_prob_beats_control=0.95 if prob_raw is None else prob_raw,
        max_expected_loss=raw.get("max_expected_loss"),
        max_relative_expected_loss=raw.get("max_relative_expected_loss"),
    )


def _check_optional_flag(value: object, where: str) -> None:
    """``is_control`` on a stratum or sub-metric row: a boolean, or null to inherit it.

    Read for truthiness, ``"false"`` meant True and ``0`` matched False in later strata.
    """
    if value is not None and not _is_bool(value):
        raise ValueError(f"{where}: is_control must be true, false or null, got {value!r}.")


def _as_int_if_integral(value: Any) -> Any:
    """``7.0`` -> ``7`` for settings numpy needs as a real int; anything else unchanged."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _with_variant_name(row: Any) -> Any:
    """A JSON variant row with its name stripped, the ``variant_name`` rule CSV and XLSX use."""
    if isinstance(row, dict) and isinstance(row.get("name"), str):
        return {**row, "name": variant_name(row["name"])}
    return row


def _check_variant_fields(variant: VariantInput, label: str, *, conversions: bool) -> None:
    """The field types the schema promises, checked before any arithmetic on them."""
    if not isinstance(variant.name, str) or not variant.name.strip():
        raise ValueError(f"{label}variant name must be a non-empty string, got {variant.name!r}.")
    check_arm_name(variant.name, label)
    if not _is_count(variant.visitors):
        raise ValueError(
            f"{label}visitors must be a positive integer for {variant.name}, "
            f"got {variant.visitors!r}."
        )
    if conversions and not _is_count(variant.conversions):
        raise ValueError(
            f"{label}conversions must be a non-negative integer for {variant.name}, "
            f"got {variant.conversions!r}."
        )
    if not _is_bool(variant.is_control):
        raise ValueError(
            f"{label}is_control must be true or false for {variant.name}, "
            f"got {variant.is_control!r}."
        )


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


def parse_payload(payload: dict) -> AnalysisInput:
    try:
        return _parse_payload(payload)
    except KeyError as exc:
        raise ValueError(f"Input is missing required field {exc}.") from exc
    except TypeError as exc:
        raise ValueError(f"Invalid input structure: {exc}") from exc


# Variant fields only row-level connectors set: raw sums cannot resolve them far from zero.
_ROW_ONLY_FIELDS = ("revenue_centred_ss", "ratio_centred_sums")


def _variant(row: dict[str, Any]) -> VariantInput:
    """A variant from JSON, which may not carry the moments only raw rows can give."""
    for key in _ROW_ONLY_FIELDS:
        if key in row:
            raise ValueError(
                f"'{key}' is internal: it is computed from row-level data and cannot be "
                "supplied in JSON."
            )
    return VariantInput(**row)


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
        row_copy: dict[str, Any] = _with_variant_name(row)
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
            count = _quantile_count(row_copy) if metric == "quantile" else None
            row_copy["visitors"] = primary.visitors if count is None else count
        _check_optional_flag(row_copy.get("is_control"), f"{label} variant {name!r}")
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
        parsed.append(_variant(row_copy))
    return parsed


_DECISION_POLICY_KEYS = frozenset(
    {"enabled", "bayes_prob_beats_control", "max_expected_loss", "max_relative_expected_loss"}
)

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
        "secondary_correction",
        "decision_policy",
        "decision_thresholds",
        "samples",
        "random_seed",
        "priors",
        "rope",
        "relative_rope",
        "non_inferiority_margin",
        "input_interpretation",
        "look_id",
        "covariate_names",
        "quantile",
    }
)


def _quantile_count(row: Any) -> int | None:
    """A quantile arm's count is its number of values (``None`` without a non-empty list)."""
    values = row.get("values") if isinstance(row, dict) else None
    return len(values) if isinstance(values, list) and values else None


def _with_quantile_visitors(rows: list[Any]) -> list[Any]:
    """Quantile arms may leave ``visitors`` out: it defaults to the number of values."""
    return [
        {**row, "visitors": _quantile_count(row)}
        if isinstance(row, dict) and row.get("visitors") is None and _quantile_count(row)
        else row
        for row in rows
    ]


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


def _require_pseudo_count(value: object, label: str) -> None:
    if _require_finite_float(value, label, positive=True) > MAX_PRIOR_PSEUDO_COUNT:
        raise ValueError(
            f"{label} {value!r} exceeds the supported pseudo-count limit of 1e15: a prior that "
            "strong swamps realistic data and can collapse the posterior draws in floating "
            "point. Use a pseudo-count of at most 1e15 (--prior-beta, --prior-nig)."
        )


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


def _parse_rope(raw: object, *, field_name: str = "rope") -> tuple[float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(
            f"'{field_name}' must be a 2-element list [low, high] with low <= 0 < high."
        )
    low = _require_finite_float(raw[0], f"{field_name}[0]")
    high = _require_finite_float(raw[1], f"{field_name}[1]")
    if not (low <= 0.0 < high):
        raise ValueError(
            f"'{field_name}' requires low <= 0 < high (practical equivalence around 0 with a "
            f"positive minimum meaningful lift), got [{low}, {high}]."
        )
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
            row_copy: dict[str, Any] = _with_variant_name(row)
            v_name = row_copy.get("name")
            if not isinstance(v_name, str) or not v_name.strip():
                raise ValueError(
                    f"Stratum {s_name!r} variant entry requires a non-empty string 'name'."
                )
            _check_optional_flag(
                row_copy.get("is_control"), f"Stratum {s_name!r} variant {v_name!r}"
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
            s_variants.append(_variant(row_copy))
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
    "_arpu_row_moments": (RowArpuMomentsPayload, "ARPU moments"),
    "_ratio_row_moments": (RowRatioMomentsPayload, "ratio moments"),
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


def _blank_outcome_imbalance(interpretation: dict[str, Any]) -> dict[str, Any] | None:
    """The blank-outcome balance check dict when it failed (``passed is False``), else None."""
    check = interpretation.get("blank_outcome_check")
    if isinstance(check, dict) and check.get("passed") is False:
        return check
    return None


def _input_risk_flags(interpretation: dict[str, Any]) -> list[str]:
    """Risk flags about how the input was read: unit checks, skipped rows, a guessed control.

    ``blank_unit_ids`` warns that some rows could not be unit-checked, and ``blank_outcomes``
    that rows with a blank outcome were skipped; neither gates a recommendation on its own,
    whereas ``blank_outcome_imbalance`` (blank rate differs across arms at p < 0.001) gates
    like ``_unit_risk_flags``.
    """
    flags = _unit_risk_flags(interpretation)
    checks = interpretation.get("unit_checks")
    if isinstance(checks, dict) and checks.get("blank_units"):
        flags.append("blank_unit_ids")
    if interpretation.get("blank_outcomes"):
        flags.append("blank_outcomes")
    if _blank_outcome_imbalance(interpretation) is not None:
        flags.append("blank_outcome_imbalance")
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
    for key, allowed in (("method", _METHODS), ("primary_metric", SUPPORTED_METRICS)):
        value = payload.get(key)
        # null means the default; anything else must be one of the schema's strings. Falsy
        # junk such as "" or 0 used to fall back to the default silently.
        if value is not None and (not isinstance(value, str) or value not in allowed):
            raise ValueError(f"{key} must be one of: {', '.join(sorted(allowed))}; got {value!r}.")
    primary_metric = payload.get("primary_metric") or "conversion_rate"
    raw_variants = payload.get("variants")
    raw_strata = payload.get("strata")
    if raw_variants == [] and raw_strata:
        raise ValueError(
            "'variants' is empty: omit it (or set it to null) to aggregate the arms from "
            "'strata', or list at least 2 arms."
        )
    for key in ("input_interpretation", "decision_thresholds"):
        # Checked even where the field would be ignored, so a malformed one is never silent.
        if payload.get(key) is not None and not isinstance(payload[key], dict):
            raise ValueError(f"'{key}' must be a JSON object or null.")

    if raw_variants is not None and raw_variants != []:
        if not isinstance(raw_variants, list):
            raise ValueError("'variants' must be a list.")
        if primary_metric == "quantile":
            raw_variants = _with_quantile_visitors(raw_variants)
        raw_variants = [_with_variant_name(row) for row in raw_variants]
        variants = [_variant(row) for row in raw_variants]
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
        variants = [_variant(row) for row in payload["variants"]]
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
        unknown_keys = sorted(
            set(row) - {"name", "metric", "variants", "sequential_tau", "quantile"}
        )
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
            SecondaryMetricInput(
                s_name, s_metric, s_variants, row.get("sequential_tau"), row.get("quantile")
            )
        )

    expected_split = payload.get("expected_split")
    if isinstance(expected_split, dict):
        expected_split = strip_name_keys(expected_split)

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
    arpu_moments: RowArpuMomentsPayload | None = carriers.get("_arpu_row_moments")
    if arpu_moments is not None:
        for variant in variants:
            variant.revenue_centred_ss = arpu_moments.arms.get(variant.name)
        for stratum in strata:
            for variant in stratum.variants:
                variant.revenue_centred_ss = arpu_moments.strata.get(stratum.name, {}).get(
                    variant.name
                )
    ratio_moments: RowRatioMomentsPayload | None = carriers.get("_ratio_row_moments")
    if ratio_moments is not None:
        for variant in variants:
            variant.ratio_centred_sums = ratio_moments.arms.get(variant.name)
        for stratum in strata:
            for variant in stratum.variants:
                variant.ratio_centred_sums = ratio_moments.strata.get(stratum.name, {}).get(
                    variant.name
                )
    _reject_unused_sampling_settings(
        payload, method, input_interpretation, cross_fit_cuped=cross_fit_cuped
    )

    if decision_policy_payload is not None:
        if not isinstance(decision_policy_payload, dict):
            raise ValueError("'decision_policy' must be a JSON object.")
        unknown_policy = sorted(set(decision_policy_payload) - _DECISION_POLICY_KEYS)
        if unknown_policy:
            # A typo here used to enable recommendations at the default thresholds, silently.
            hint = (
                " Put threshold fields directly in decision_policy, not under 'thresholds' "
                "(that nesting is the output shape, analysis_settings.decision_policy)."
                if "thresholds" in unknown_policy
                else ""
            )
            raise ValueError(
                f"Unknown decision_policy field(s): {', '.join(map(str, unknown_policy))}. "
                f"Expected any of: {', '.join(sorted(_DECISION_POLICY_KEYS))}.{hint}"
            )
        enabled = decision_policy_payload.get("enabled", True)
        if not isinstance(enabled, bool):
            # bool("false") is True: a quoted flag used to switch recommendations on.
            raise ValueError(f"decision_policy.enabled must be true or false, got {enabled!r}.")
        if method == "bayesian" and enabled:
            thresholds = _parse_thresholds(decision_policy_payload)
        else:
            thresholds = None
        decision_policy = DecisionPolicy(
            enabled=enabled,
            thresholds=thresholds,
            source="decision_policy",
        )
    elif threshold_payload is not None and method == "bayesian":
        check_threshold_fields(threshold_payload)
        decision_policy = DecisionPolicy(
            enabled=True,
            thresholds=_parse_thresholds(threshold_payload),
            source="decision_thresholds",
        )
    else:
        decision_policy = DecisionPolicy(enabled=False, thresholds=None, source="none")

    samples = _as_int_if_integral(payload.get("samples"))
    random_seed = _as_int_if_integral(payload.get("random_seed"))
    experiment_name = payload.get("experiment_name")
    if experiment_name is not None and not isinstance(experiment_name, str):
        raise ValueError(f"experiment_name must be a string, got {type(experiment_name).__name__}.")
    look_id = _validate_look_id(payload.get("look_id"))
    priors = _parse_priors(payload.get("priors"))
    rope = _parse_rope(payload.get("rope"), field_name="rope")
    relative_rope = _parse_rope(payload.get("relative_rope"), field_name="relative_rope")
    return AnalysisInput(
        experiment_name=experiment_name or "experiment",
        method=method,
        variants=variants,
        primary_metric=primary_metric,
        alpha=0.05 if payload.get("alpha") is None else payload["alpha"],
        sequential_tau=payload.get("sequential_tau"),
        quantile=payload.get("quantile"),
        correction=payload.get("correction"),
        guardrails=guardrails,
        secondary_metrics=secondary_metrics,
        secondary_correction=payload.get("secondary_correction"),
        decision_policy=decision_policy,
        random_seed=DEFAULT_RANDOM_SEED if random_seed is None else random_seed,
        samples=DEFAULT_SAMPLES if samples is None else samples,
        input_interpretation=input_interpretation,
        expected_split=expected_split,
        look_id=look_id,
        priors=priors,
        rope=rope,
        relative_rope=relative_rope,
        non_inferiority_margin=payload.get("non_inferiority_margin"),
        strata=strata,
        covariate_names=payload.get("covariate_names"),
        cross_fit_cuped=cross_fit_cuped,
        cuped_row_moments=carriers.get("_cuped_row_moments"),
    )


def _check_quantile_values(variant: VariantInput, label: str) -> None:
    """A quantile arm's ``values``: a non-empty list of finite numbers, one per visitor."""
    values = variant.values
    what = f"{label}values for {variant.name}"
    if not isinstance(values, list) or not values:
        raise ValueError(
            f"{label}quantile metric requires a non-empty 'values' list for {variant.name}."
        )
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        raise ValueError(f"{what} must all be numbers.")
    try:
        arr = np.asarray(values, dtype=float)
    except OverflowError:
        raise ValueError(f"{what} include an integer too large for a float.") from None
    if not bool(np.isfinite(arr).all()):
        raise ValueError(f"{what} must all be finite.")
    check_aggregate_magnitude(float(np.max(np.abs(arr))), f"The largest of the {what}")
    if variant.visitors != len(values):
        raise ValueError(
            f"{label}visitors is {variant.visitors} but there are {len(values)} values for "
            f"{variant.name}; omit visitors, which defaults to the number of values."
        )


def _validate_quantile_level(
    metric: str,
    quantile: object,
    method: str,
    variants: list[VariantInput],
    label: str = "",
) -> None:
    """The level a quantile metric needs, the method it supports, and enough values per arm."""
    prefix = f"{label}: " if label else ""
    if metric != "quantile":
        if quantile is not None:
            raise ValueError(f"{prefix}'quantile' only applies to metric 'quantile'.")
        return
    if quantile is None:
        where = "" if label else " (--quantile on the command line)"
        raise ValueError(
            f"{prefix}metric 'quantile' requires 'quantile'{where}, the level in (0, 1) "
            "(0.95 for a p95, 0.5 for the median)."
        )
    if not _is_finite_number(quantile) or not 0 < quantile < 1:
        raise ValueError(f"{prefix}quantile must be a number in (0, 1), got {quantile!r}.")
    if method != "fixed":
        raise ValueError(
            f"{prefix}quantile metrics support method 'fixed' only, got {method!r}. Pass "
            "--method fixed (or method: 'fixed'), and analyze the data once, at the planned end."
        )
    for variant in variants:
        # Too few values, or ties around the quantile, are input errors: report them here,
        # naming the metric, so --validate-only catches them too.
        quantile_and_variance(
            variant.values, float(quantile), label=f"{label or 'Primary metric'} ({variant.name})"
        )


def _validate_variant_metrics(variants: list[VariantInput], metric: str, label: str) -> None:
    if not isinstance(metric, str) or metric not in SUPPORTED_METRICS:
        raise ValueError(f"{label} metric must be {_METRICS_TEXT}, got {metric!r}.")
    for variant in variants:
        if metric != "quantile" and variant.values is not None:
            raise ValueError(
                f"{label}: 'values' only applies to metric 'quantile' ({variant.name})."
            )
        _check_variant_fields(variant, f"{label}: ", conversions=metric == "conversion_rate")
        if variant.visitors <= 0:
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
        elif metric == "quantile":
            _check_quantile_values(variant, f"{label}: ")
        else:
            values = [getattr(variant, f) for f in _RATIO_FIELDS]
            missing = [f for f, val in zip(_RATIO_FIELDS, values, strict=True) if val is None]
            if missing:
                raise ValueError(
                    f"{label}: ratio metric requires {', '.join(missing)} for {variant.name}."
                )
            validate_ratio_aggregates(variant.visitors, *values, label=f"{label} ({variant.name})")
    if metric == "arpu":
        _check_arpu_comparisons(variants, f"{label}: ")
    elif metric == "ratio":
        _check_ratio_comparisons(variants, f"{label}: ")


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
    if not isinstance(item.direction, str):
        raise ValueError(
            f"guardrail direction must be 'increase' or 'decrease' for {item.name}, "
            f"got {item.direction!r}."
        )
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
                f"({_METRICS_TEXT})."
            )
        _validate_sequential_tau(item.sequential_tau, inp.method, label)
        if item.test is not None and item.test not in GUARDRAIL_TESTS:
            raise ValueError(
                f"{label}: 'test' must be 'harm' or 'non_inferiority', got {item.test!r}."
            )
        if (
            item.test == "non_inferiority"
            and item.metric == "conversion_rate"
            and direction == "increase"
            and item.max_relative_change >= 1
        ):
            raise ValueError(
                f"{label}: a non-inferiority conversion guardrail with direction 'increase' "
                "needs max_relative_change below 1; a fall of 100% or more leaves nothing to "
                "rule out."
            )
        ordered, _, _ = _resolve_submetric_variants(inp.variants, item.variants, item.metric, label)
        _validate_quantile_level(item.metric, item.quantile, inp.method, ordered, label)
    else:
        if item.metric is not None:
            raise ValueError(f"{label}: 'metric' requires 'variants' for a statistical guardrail.")
        if item.quantile is not None:
            raise ValueError(
                f"{label}: 'quantile' requires 'variants' for a statistical guardrail."
            )
        if item.sequential_tau is not None:
            raise ValueError(
                f"{label}: 'sequential_tau' requires 'variants' for a statistical guardrail."
            )
        if item.test is not None:
            raise ValueError(f"{label}: 'test' requires 'variants' for a statistical guardrail.")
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
        _require_pseudo_count(inp.priors.beta.alpha_prior, "priors.beta.alpha_prior")
        _require_pseudo_count(inp.priors.beta.beta_prior, "priors.beta.beta_prior")

    if inp.priors.nig is not None:
        if not isinstance(inp.priors.nig, NigPrior):
            raise ValueError("'priors.nig' must be a NigPrior instance.")
        _require_finite_float(inp.priors.nig.mu0, "priors.nig.mu0")
        _require_pseudo_count(inp.priors.nig.kappa0, "priors.nig.kappa0")
        _require_pseudo_count(inp.priors.nig.alpha0, "priors.nig.alpha0")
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
    if inp.rope is not None and inp.relative_rope is not None:
        raise ValueError("Specify either 'rope' or 'relative_rope', not both.")
    for field_name, bounds in (("rope", inp.rope), ("relative_rope", inp.relative_rope)):
        if bounds is None:
            continue
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError(
                f"'{field_name}' must be a 2-element (low, high) pair with low <= 0 < high."
            )
        low = _require_finite_float(bounds[0], f"{field_name}[0]")
        high = _require_finite_float(bounds[1], f"{field_name}[1]")
        if not (low <= 0.0 < high):
            raise ValueError(
                f"'{field_name}' requires low <= 0 < high (practical equivalence around 0 with a "
                f"positive minimum meaningful lift), got [{low}, {high}]."
            )
    if inp.relative_rope is not None and inp.method == "group-sequential":
        raise ValueError(
            "relative_rope requires relative confidence intervals, which 'group-sequential' "
            "analysis does not compute yet; use absolute 'rope'."
        )
    if inp.relative_rope is not None and inp.strata and inp.method != "bayesian":
        raise ValueError(
            "relative_rope requires relative confidence intervals, which stratified "
            f"'{inp.method}' analysis does not compute yet; use absolute 'rope' or method 'bayesian'."
        )


def non_inferiority_conflict(
    *, method: str, correction: str, strata: bool, rope: bool, cli: bool
) -> str | None:
    """Why a non-inferiority margin cannot run with these settings, or None when it can.

    The CLI reports the reason as a usage error naming its flags (``cli=True``); the engine
    as a ``ValueError`` naming the JSON fields. Only ``fixed`` has the test (issue #372).
    """
    name = "--non-inferiority-margin" if cli else "non_inferiority_margin"
    if method != "fixed":
        fixed, other = (
            ("--method fixed", f"--method {method}")
            if cli
            else ("method 'fixed'", f"method '{method}'")
        )
        return (
            f"{name} only applies to {fixed}, not {other}: the non-inferiority test is built "
            "on the fixed-horizon interval only."
        )
    if strata:
        what = "--stratum-column" if cli else "strata"
        return f"{name} cannot be combined with {what} (stratified analysis)."
    if correction in {"holm", "bh"}:
        what = f"--correction {correction}" if cli else f"correction '{correction}'"
        return (
            f"{name} cannot be combined with {what}: its intervals are Bonferroni, so the "
            "verdict would carry the wrong label. Use bonferroni or none."
        )
    if rope:
        what = "--rope or --relative-rope" if cli else "rope or relative_rope"
        return f"{name} cannot be combined with {what}."
    return None


def _validate_non_inferiority(inp: AnalysisInput) -> None:
    margin = inp.non_inferiority_margin
    if margin is None:
        return
    if not _is_finite_number(margin) or not 0.0 < margin < 1.0:
        raise ValueError(
            "non_inferiority_margin is a relative margin, a fraction of the control strictly "
            f"between 0 and 1 (e.g. 0.02 for 2%), got {margin!r}."
        )
    conflict = non_inferiority_conflict(
        method=inp.method,
        correction=effective_correction(inp),
        strata=bool(inp.strata),
        rope=inp.rope is not None or inp.relative_rope is not None,
        cli=False,
    )
    if conflict is not None:
        raise ValueError(conflict)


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

    for variant in inp.variants:
        _check_variant_fields(variant, "", conversions=True)
    names = [v.name for v in inp.variants]
    check_distinct_arms(names)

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

    if not _is_finite_number(inp.alpha):
        raise ValueError(f"alpha must be a number in (0, 1), got {inp.alpha!r}.")
    if inp.alpha <= 0 or inp.alpha >= 1:
        raise ValueError("alpha must be in (0, 1).")
    check_alpha_floor(inp.alpha)

    if not _is_integer(inp.samples):
        raise ValueError(f"samples must be a positive integer, got {inp.samples!r}.")
    # The Bayesian minimum runs first so zero and negative counts also name it (exit 1).
    if inp.method == "bayesian" and inp.samples < MIN_POSTERIOR_SAMPLES:
        raise ValueError(
            f"samples={inp.samples:,} is below the minimum of {MIN_POSTERIOR_SAMPLES:,} "
            "posterior draws; fewer draws make probabilities and credible intervals too "
            "noisy to decide on."
        )
    if inp.samples <= 0:
        raise ValueError("samples must be positive.")
    if not _is_integer(inp.random_seed) or inp.random_seed < 0:
        raise ValueError(f"random_seed must be a non-negative integer, got {inp.random_seed!r}.")
    if inp.strata:
        n_strata, n_treatments = len(inp.strata), len(inp.variants) - 1
        contrasts = n_strata * (n_strata - 1) // 2 * n_treatments
        if contrasts > MAX_INTERACTION_CONTRASTS:
            raise ValueError(
                f"{n_strata:,} strata and {n_treatments} treatment(s) give {contrasts:,} pairwise "
                f"interaction contrasts, over the limit of {MAX_INTERACTION_CONTRASTS:,}. Merge "
                "strata into fewer, broader segments such as platform or country."
            )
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

    if inp.method not in _METHODS:
        raise ValueError("method must be 'bayesian', 'sequential', 'fixed', or 'group-sequential'.")
    _validate_sequential_tau(inp.sequential_tau, inp.method)
    _validate_correction(inp.method, inp.correction)
    _validate_secondary_correction(inp.method, inp.secondary_correction)
    if inp.method == "group-sequential":
        _validate_group_sequential_scope(inp)
    if inp.primary_metric not in SUPPORTED_METRICS:
        raise ValueError(f"primary_metric must be {_METRICS_TEXT}.")
    _validate_priors(inp)
    _validate_rope(inp)
    _validate_non_inferiority(inp)

    if inp.method == "bayesian" and inp.decision_policy.enabled:
        if inp.decision_policy.thresholds is None:
            raise ValueError(
                "Bayesian decision policy is enabled but thresholds were not provided."
            )
        thresholds = inp.decision_policy.thresholds
        prob = thresholds.bayes_prob_beats_control
        if not _is_finite_number(prob) or not 0 < prob < 1:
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
        _check_arpu_comparisons(inp.variants, "")
    elif inp.primary_metric == "ratio":
        _validate_variant_metrics(inp.variants, "ratio", "Primary metric")
    elif inp.primary_metric == "quantile":
        _validate_variant_metrics(inp.variants, "quantile", "Primary metric")
        if inp.strata:
            raise ValueError("Stratified analysis does not support primary_metric 'quantile'.")
        if _has_cuped(inp.variants):
            raise ValueError("CUPED covariate fields do not apply to primary_metric 'quantile'.")
    for variant in inp.variants:
        if inp.primary_metric != "quantile" and variant.values is not None:
            raise ValueError(
                f"'values' only applies to primary_metric 'quantile' ({variant.name})."
            )
    _validate_quantile_level(inp.primary_metric, inp.quantile, inp.method, inp.variants)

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
        ordered, _, _ = _resolve_submetric_variants(inp.variants, sec.variants, sec.metric, label)
        _validate_quantile_level(sec.metric, sec.quantile, inp.method, ordered, label)

    _validate_look_id(inp.look_id)


def _hashed(item: Any) -> Any:
    """``asdict(item)`` without unset quantile fields or guardrail ``test``, so hashes of inputs
    from before they existed are unchanged."""
    out = asdict(item)
    for key in ("values", "quantile", "test", *_ROW_ONLY_FIELDS):
        if out.get(key) is None:
            out.pop(key, None)
    if isinstance(out.get("variants"), list):
        for row in out["variants"]:
            for key in ("values", *_ROW_ONLY_FIELDS):
                if row.get(key) is None:
                    row.pop(key, None)
    return out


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
    policy_canonical = asdict(inp.decision_policy)
    if (
        inp.decision_policy.thresholds is not None
        and inp.decision_policy.thresholds.max_expected_loss is None
        and inp.decision_policy.thresholds.max_relative_expected_loss is None
    ):
        if inp.primary_metric in {"arpu", "ratio"}:
            policy_canonical["thresholds"]["max_relative_expected_loss"] = (
                DEFAULT_MAX_RELATIVE_EXPECTED_LOSS
            )
        else:
            policy_canonical["thresholds"]["max_expected_loss"] = DEFAULT_MAX_EXPECTED_LOSS
    canonical_payload: dict[str, Any] = {
        "experiment_name": inp.experiment_name,
        "method": inp.method,
        "primary_metric": inp.primary_metric,
        "alpha": inp.alpha,
        "sequential_tau": inp.sequential_tau,
        "correction": inp.correction,
        "variants": [_hashed(v) for v in inp.variants],
        "guardrails": [_hashed(g) for g in inp.guardrails],
        "secondary_metrics": [_hashed(s) for s in inp.secondary_metrics],
        "expected_split": inp.expected_split,
        "decision_policy": policy_canonical,
        "samples": inp.samples,
        "random_seed": inp.random_seed,
        "priors": priors_canonical,
        "rope": rope_canonical,
    }
    if inp.secondary_correction not in (None, "per_metric"):
        # Only the opt-in enters the hash, so per-metric runs keep the hashes they had.
        canonical_payload["secondary_correction"] = inp.secondary_correction
    if inp.quantile is not None:
        canonical_payload["quantile"] = inp.quantile
    if inp.non_inferiority_margin is not None:
        # Opt-in only, like secondary_correction, so runs without a margin keep their hashes.
        canonical_payload["non_inferiority_margin"] = inp.non_inferiority_margin
    if inp.strata:
        canonical_payload["strata"] = [_hashed(s) for s in inp.strata]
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
    if not isinstance(correction, str) or correction not in CORRECTIONS:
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
    if method == "group-sequential" and correction not in {"none", "bonferroni"}:
        raise ValueError(
            "method 'group-sequential' computes its boundaries at a per-comparison alpha, so it "
            "supports correction 'bonferroni' or 'none' only."
        )


def _validate_group_sequential_scope(inp: AnalysisInput) -> None:
    """Reject what ``group-sequential`` does not cover yet, rather than analyze it wrongly."""
    unsupported = [
        name
        for name, used in (
            ("recommendations (decision_policy.enabled)", inp.decision_policy.enabled),
            ("statistical guardrails", any(g.variants is not None for g in inp.guardrails)),
            ("secondary_metrics", bool(inp.secondary_metrics)),
            ("strata", bool(inp.strata)),
        )
        if used
    ]
    if unsupported:
        raise ValueError(
            f"method 'group-sequential' does not support {', '.join(unsupported)} yet; analyze "
            "them with method 'sequential', whose always-valid tests allow any number of looks."
        )


SECONDARY_CORRECTIONS = ("per_metric", "bh")


def _validate_secondary_correction(method: str, secondary_correction: str | None) -> None:
    if secondary_correction is None:
        return
    if (
        not isinstance(secondary_correction, str)
        or secondary_correction not in SECONDARY_CORRECTIONS
    ):
        raise ValueError(
            f"secondary_correction must be one of: {', '.join(SECONDARY_CORRECTIONS)}."
        )
    if method == "bayesian" and secondary_correction != "per_metric":
        raise ValueError(
            "secondary_correction 'bh' only applies when method is 'sequential' or 'fixed'; "
            "Bayesian mode has no p-values to adjust. Remove it."
        )


def effective_correction(inp: AnalysisInput) -> str:
    """The correction that runs: the input's, else bonferroni (none for bayesian)."""
    if inp.correction is not None:
        return inp.correction
    return "none" if inp.method == "bayesian" else "bonferroni"


class ExpectedSplitError(ValueError):
    """An ``expected_split`` that does not fit the variants, so callers can say where it came
    from (such as ``[tool.ablift]`` in ``pyproject.toml``)."""


def _validate_weight(value: object, label: str, error: type[ValueError] = ValueError) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise error(f"{label} must be a positive number, got {value!r}.")
    weight = float(value)
    if not math.isfinite(weight) or weight <= 0:
        raise error(f"{label} must be a finite positive number, got {value!r}.")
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
                raise ExpectedSplitError(
                    f"expected_split length ({len(expected_split)}) must match "
                    f"number of variants ({len(variants)})."
                )
            weights = [
                _validate_weight(w, f"expected_split[{i}]", ExpectedSplitError)
                for i, w in enumerate(expected_split)
            ]
        elif isinstance(expected_split, dict):
            variant_names = [v.name for v in variants]
            if len(set(variant_names)) != len(variant_names):
                raise ExpectedSplitError(
                    "expected_split mapping cannot be used when variant names are not unique."
                )
            variant_set = set(variant_names)
            expected_keys = set(expected_split.keys())
            unknown = sorted(str(k) for k in expected_keys - variant_set)
            if unknown:
                raise ExpectedSplitError(
                    f"expected_split contains unknown variant name(s): {', '.join(unknown)}. "
                    f"Expected: {', '.join(variant_names)}."
                )
            missing = [name for name in variant_names if name not in expected_split]
            if missing:
                raise ExpectedSplitError(
                    f"expected_split is missing variant(s): {', '.join(missing)}."
                )
            weights = [
                _validate_weight(
                    expected_split[v.name], f"expected_split[{v.name!r}]", ExpectedSplitError
                )
                for v in variants
            ]
        else:
            raise ExpectedSplitError(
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

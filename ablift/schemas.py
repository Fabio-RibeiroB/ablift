from __future__ import annotations

from copy import deepcopy
from typing import Any

from .did_schema import build_did_output_schema, build_did_validate_output_schema
from .models import SCHEMA_VERSION
from .state import STATE_SCHEMA_VERSION

JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"

SCHEMA_NAMES: tuple[str, ...] = (
    "analyze-input",
    "analyze-output",
    "validate-output",
    "duration-input",
    "duration-output",
    "power-output",
    "srm-input",
    "srm-output",
    "did-output",
    "did-validate-output",
    "doctor-output",
    "sequential-state",
    "group-sequential-state",
    "bayesian-state",
)


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    """Return a JSON Schema accepting either ``schema`` or ``null``."""
    if (
        "type" in schema
        and isinstance(schema["type"], str)
        and set(schema)
        <= {
            "type",
            "description",
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "minLength",
            "enum",
        }
    ):
        out = dict(schema)
        out["type"] = [schema["type"], "null"]
        return out
    return {"anyOf": [schema, {"type": "null"}]}


_E_VALUE_MAP = {
    "type": "object",
    "additionalProperties": {"type": "number", "minimum": 0},
}


_QUANTILE_LEVEL_INPUT: dict[str, Any] = {
    "type": ["number", "null"],
    "exclusiveMinimum": 0,
    "exclusiveMaximum": 1,
    "default": None,
    "description": (
        "Quantile level for metric 'quantile' (0.95 for a p95, 0.5 for the median); required "
        "then and rejected otherwise. Quantile metrics support method 'fixed' only."
    ),
}


def _sequential_look_schema() -> dict[str, Any]:
    """One recorded look of a ``--state`` history (``looks[]`` and ``previous_looks[]``)."""
    return {
        "type": "object",
        "properties": {
            "look_number": {"type": "integer", "minimum": 1},
            "timestamp": {"type": "string", "description": "UTC time of the look (ISO 8601)."},
            "forced": {
                "type": "boolean",
                "description": "True when --force recorded the look despite mismatches.",
            },
            "mismatches": {
                "type": "array",
                "items": {"type": "string"},
                "description": "What this look broke (empty unless forced).",
            },
            "arms": {
                "type": "object",
                "description": (
                    "Cumulative counts per arm: visitors plus conversions (conversion_rate), "
                    "revenue_sum (arpu), or numerator_sum and denominator_sum (ratio)."
                ),
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "visitors": {"type": "integer", "minimum": 0},
                        "conversions": {"type": "integer", "minimum": 0},
                        "revenue_sum": {"type": "number"},
                        "numerator_sum": {"type": "number"},
                        "denominator_sum": {"type": "number"},
                    },
                    "required": ["visitors"],
                    "additionalProperties": False,
                },
            },
            "comparisons": {
                "type": "object",
                "description": "Per treatment: this look's statistics and verdict.",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "e_value": {"type": "number", "minimum": 0},
                        "running_max_e_value": {"type": "number", "minimum": 0},
                        "p_value": {
                            "type": ["number", "null"],
                            "minimum": 0,
                            "maximum": 1,
                            "description": (
                                "Null, with significant, for an ARPU arm with fewer than 2 "
                                "visitors: no variance estimate, so no test."
                            ),
                        },
                        "significant": {"type": ["boolean", "null"]},
                        "absolute_lift": {"type": "number"},
                        "sequential_tau": {
                            "type": "number",
                            "minimum": 0,
                            "description": (
                                "The mSPRT tau this look used; 0 only for an ARPU or ratio "
                                "look whose means and standard error were all 0."
                            ),
                        },
                        "ci_low": {"type": ["number", "null"]},
                        "ci_high": {
                            "type": ["number", "null"],
                            "description": "This look's always-valid interval (absolute lift).",
                        },
                        "running_ci_low": {"type": ["number", "null"]},
                        "running_ci_high": {
                            "type": ["number", "null"],
                            "description": (
                                "The intersection of the always-valid intervals of this look "
                                "and the earlier unforced looks with the same tau; null when "
                                "there is none or they do not overlap."
                            ),
                        },
                    },
                    "required": [
                        "e_value",
                        "running_max_e_value",
                        "p_value",
                        "significant",
                        "absolute_lift",
                        "sequential_tau",
                        "ci_low",
                        "ci_high",
                        "running_ci_low",
                        "running_ci_high",
                    ],
                    "additionalProperties": False,
                },
            },
            "recommendation_action": {
                "type": ["string", "null"],
                "description": "recommendation.action of the look, or null without --recommend.",
            },
        },
        "required": [
            "look_number",
            "timestamp",
            "forced",
            "mismatches",
            "arms",
            "comparisons",
            "recommendation_action",
        ],
        "additionalProperties": False,
    }


def _sequential_state_settings_schema() -> dict[str, Any]:
    """``analysis_settings.sequential_state``: this look's place in a ``--state`` history."""
    return {
        "type": "object",
        "description": (
            "Set with --state (sequential only), null otherwise. The look's place in the "
            "experiment's recorded history."
        ),
        "properties": {
            "look_number": {"type": "integer", "minimum": 1},
            "previous_looks": {
                "type": "array",
                "items": _sequential_look_schema(),
                "description": "Every earlier look, as recorded in the state file.",
            },
            "stopping_rule": {
                "type": "string",
                "enum": ["running_max", "current_look"],
                "description": (
                    "running_max: significant, p_value and raw_p_value come from each "
                    "treatment's running maximum e-value, so a crossed threshold stays crossed "
                    "(none, bonferroni, holm, and bh or ebh with one treatment, where they are "
                    "the same test as bonferroni). current_look: from this look's e-values (bh, "
                    "ebh with two or more treatments)."
                ),
            },
            "sequential_tau": {
                "type": "object",
                "additionalProperties": {"type": "number", "minimum": 0},
                "description": (
                    "The mSPRT tau each treatment used at this look: the pinned one, or this "
                    "look's default while it is not pinned yet (see sequential_tau_pinned; 0 "
                    "only for an ARPU or ratio look whose means and standard error were all 0)."
                ),
            },
            "sequential_tau_pinned": {
                "type": "object",
                "additionalProperties": {"type": "boolean"},
                "description": (
                    "Per treatment, whether its tau is fixed for later looks. A default tau "
                    "from data with no signal (both means 0, a conversion tau at its 1e-6 "
                    "floor, or sparse conversions: an expected 2x2 cell count below 5) is not: "
                    "later looks recompute it until it can be pinned."
                ),
            },
            "default_sequential_tau": {
                "type": "object",
                "additionalProperties": {"type": ["number", "null"], "minimum": 0},
                "description": (
                    "Per treatment, the default tau this look's own data gives (whatever tau "
                    "was used); null when the data is too sparse to set one from."
                ),
            },
            "stale_sequential_tau": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Treatments whose tau is a default pinned at an earlier look (not an "
                    "explicit --sequential-tau, at that look or this one) and more than 10x "
                    "off default_sequential_tau either way; risk_flags then holds "
                    "stale_sequential_tau."
                ),
            },
            "running_max_e_values": {
                **_E_VALUE_MAP,
                "description": (
                    "Each treatment's largest e-value over this look and the earlier looks it "
                    "builds on: not forced, and run with the same tau."
                ),
            },
            "running_max_look_numbers": {
                "type": "object",
                "additionalProperties": {"type": "integer", "minimum": 1},
                "description": "Per treatment, the look its running max e-value came from.",
            },
            "decision_e_values": {
                **_E_VALUE_MAP,
                "description": (
                    "The e-value each treatment's verdict was decided on: the running max "
                    "under running_max, unless the estimate changed sign since its first "
                    "significant look or since the look the running max came from; this "
                    "look's e_value otherwise."
                ),
            },
            "running_intervals": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "ci_low": {"type": ["number", "null"]},
                        "ci_high": {"type": ["number", "null"]},
                    },
                    "required": ["ci_low", "ci_high"],
                    "additionalProperties": False,
                },
                "description": (
                    "Per treatment, the intersection of the always-valid intervals (absolute "
                    "lift) of this look and the earlier looks the running max uses. With tau "
                    "and alpha fixed it has the same coverage as one look's interval. Null "
                    "bounds when no look has an interval or the intervals do not overlap."
                ),
            },
            "forced": {"type": "boolean"},
            "mismatches": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "look_number",
            "previous_looks",
            "stopping_rule",
            "sequential_tau",
            "sequential_tau_pinned",
            "default_sequential_tau",
            "stale_sequential_tau",
            "running_max_e_values",
            "running_max_look_numbers",
            "decision_e_values",
            "running_intervals",
            "forced",
            "mismatches",
        ],
        "additionalProperties": False,
    }


def _group_sequential_look_schema() -> dict[str, Any]:
    """One look recorded in a group-sequential state file."""
    interval = {"type": ["number", "null"]}
    return {
        "type": "object",
        "properties": {
            "look_number": {"type": "integer", "minimum": 1},
            "timestamp": {"type": "string"},
            "arms": {
                "type": "object",
                "description": "Each arm's cumulative counts at this look.",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "visitors": {"type": "integer", "minimum": 0},
                        "conversions": {"type": "integer", "minimum": 0},
                        "revenue_sum": {"type": "number"},
                        "numerator_sum": {"type": "number"},
                        "denominator_sum": {"type": "number"},
                    },
                    "required": ["visitors"],
                    "additionalProperties": False,
                },
            },
            "n_total": {"type": "integer", "minimum": 1},
            "final_look": {
                "type": "boolean",
                "description": "n_total reached max_n_total: the look spent what was left.",
            },
            "comparisons": {
                "type": "object",
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "information_fraction": {
                            "type": "number",
                            "exclusiveMinimum": 0,
                            "description": (
                                "The comparison's information, 1 / (1/n_c + 1/n_t), over what "
                                "it would have at max_n_total with the first look's split."
                            ),
                        },
                        "alpha_spent": {
                            "type": "number",
                            "minimum": 0,
                            "exclusiveMaximum": 1,
                            "description": "Cumulative alpha spent by this look.",
                        },
                        "critical_value": {
                            "type": ["number", "null"],
                            "minimum": 0,
                            "description": (
                                "The look's two-sided boundary on |z|, or null when it had no "
                                "alpha to spend (it could not reject)."
                            ),
                        },
                        "z": {"type": "number"},
                        "repeated_p_value": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "This look's own repeated p-value, unadjusted.",
                        },
                        "p_value": {
                            "type": ["number", "null"],
                            "minimum": 0,
                            "maximum": 1,
                            "description": (
                                "Null, with significant, for an ARPU arm with fewer than 2 "
                                "visitors: no variance estimate, so no test."
                            ),
                        },
                        "significant": {"type": ["boolean", "null"]},
                        "absolute_lift": {"type": "number"},
                        "ci_low": interval,
                        "ci_high": interval,
                        "running_ci_low": interval,
                        "running_ci_high": interval,
                    },
                    "required": [
                        "information_fraction",
                        "alpha_spent",
                        "critical_value",
                        "z",
                        "repeated_p_value",
                        "p_value",
                        "significant",
                        "absolute_lift",
                        "ci_low",
                        "ci_high",
                        "running_ci_low",
                        "running_ci_high",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": [
            "look_number",
            "timestamp",
            "arms",
            "n_total",
            "final_look",
            "comparisons",
        ],
        "additionalProperties": False,
    }


def _group_sequential_settings_schema() -> dict[str, Any]:
    """``analysis_settings.group_sequential``: this look's boundary and history."""
    treatment_map = {"type": "object"}
    return {
        "type": "object",
        "description": (
            "Set with --method group-sequential, null otherwise. A treatment is significant "
            "once |z| reached the boundary at this or an earlier look; raw_p_value is its "
            "smallest repeated p-value across looks."
        ),
        "properties": {
            "spending": {"type": "string", "enum": ["obrien-fleming", "pocock"]},
            "max_n_total": {"type": "integer", "minimum": 2},
            "look_number": {"type": "integer", "minimum": 1},
            "n_total": {"type": "integer", "minimum": 1},
            "final_look": {
                "type": "boolean",
                "description": (
                    "n_total reached max_n_total: this look spent what was left of alpha, and no "
                    "further looks are allowed."
                ),
            },
            "alpha_per_comparison": {"type": "number", "exclusiveMinimum": 0},
            "information_fractions": {
                **treatment_map,
                "additionalProperties": {"type": "number", "exclusiveMinimum": 0},
                "description": (
                    "Per treatment, its information 1 / (1/n_c + 1/n_t) over what it would have "
                    "at max_n_total with the first look's traffic split."
                ),
            },
            "alpha_spent": {
                **treatment_map,
                "additionalProperties": {"type": "number", "minimum": 0},
                "description": "Per treatment, the cumulative alpha spent by this look.",
            },
            "critical_values": {
                **treatment_map,
                "additionalProperties": {"type": ["number", "null"], "minimum": 0},
                "description": (
                    "Per treatment, this look's two-sided boundary on |z| at "
                    "alpha_per_comparison, or null when the look has no alpha to spend."
                ),
            },
            "previous_looks": {"type": "array", "items": _group_sequential_look_schema()},
            "repeated_p_values": {
                **treatment_map,
                "additionalProperties": {"type": "number", "minimum": 0, "maximum": 1},
                "description": "This look's own repeated p-value per treatment, unadjusted.",
            },
            "first_crossing_look": {
                **treatment_map,
                "additionalProperties": {"type": ["integer", "null"], "minimum": 1},
                "description": "The look at which each treatment first crossed, or null.",
            },
            "running_intervals": {
                **treatment_map,
                "additionalProperties": {
                    "type": "object",
                    "properties": {
                        "ci_low": {"type": ["number", "null"]},
                        "ci_high": {"type": ["number", "null"]},
                    },
                    "required": ["ci_low", "ci_high"],
                    "additionalProperties": False,
                },
                "description": (
                    "The intersection of the repeated confidence intervals of every look so "
                    "far, per treatment (null when they do not overlap)."
                ),
            },
        },
        "required": [
            "spending",
            "max_n_total",
            "look_number",
            "n_total",
            "final_look",
            "alpha_per_comparison",
            "information_fractions",
            "alpha_spent",
            "critical_values",
            "previous_looks",
            "repeated_p_values",
            "first_crossing_look",
            "running_intervals",
        ],
        "additionalProperties": False,
    }


def _variant_input_schema(*, submetric: bool = False) -> dict[str, Any]:
    properties: dict[str, Any] = {
        "name": {
            "type": "string",
            "minLength": 1,
            "description": (
                "Variant identifier, unique across variants. Surrounding whitespace is "
                "stripped; names differing only by case or Unicode form, or containing "
                "control characters, are rejected."
            ),
        },
        "visitors": {
            "type": ["integer", "null"] if submetric else "integer",
            "minimum": 1,
            "description": (
                "Denominator units exposed to this variant. "
                + (
                    "Optional for statistical guardrails and secondary metrics; defaults to the "
                    "matching primary variant's visitors."
                    if submetric
                    else "Required positive integer."
                )
            ),
        },
        "conversions": {
            "type": "integer",
            "minimum": 0,
            "description": (
                "Binary success count (0 <= conversions <= visitors). "
                "Required when metric is 'conversion_rate'."
            ),
        },
        "revenue_sum": {
            "type": ["number", "null"],
            "description": "Sum of per-visitor revenue. Required when metric is 'arpu'.",
        },
        "revenue_sum_squares": {
            "type": ["number", "null"],
            "description": (
                "Sum of squared per-visitor revenue (for variance estimation). "
                "Required when metric is 'arpu'. Rejected when float64 rounding of this sum "
                "could hide enough variance to matter: revenue far from zero with a small "
                "spread (1e7 + {0, 1}), or both arms at the same nonzero constant. Pass "
                "row-level data or subtract a constant from every value before aggregating."
            ),
        },
        "numerator_sum": {
            "type": ["number", "null"],
            "description": "Sum of per-unit numerators. Required when metric is 'ratio'.",
        },
        "numerator_sum_squares": {
            "type": ["number", "null"],
            "description": "Sum of squared per-unit numerators. Required when metric is 'ratio'.",
        },
        "denominator_sum": {
            "type": ["number", "null"],
            "description": (
                "Sum of per-unit denominators (must be positive). Required when metric is 'ratio'."
            ),
        },
        "denominator_sum_squares": {
            "type": ["number", "null"],
            "description": "Sum of squared per-unit denominators. Required when metric is 'ratio'.",
        },
        "numerator_denominator_sum": {
            "type": ["number", "null"],
            "description": (
                "Sum of per-unit numerator * denominator cross-products. "
                "Required when metric is 'ratio'."
            ),
        },
        "values": _nullable(
            {
                "type": "array",
                "minItems": 1,
                "items": {"type": "number"},
                "description": (
                    "Row-level observations, one per randomization unit (for example each "
                    "user's latency in ms). Required when metric is 'quantile', and only "
                    "allowed then; visitors defaults to their count."
                ),
            }
        ),
        "is_control": {
            "type": ["boolean", "null"] if submetric else "boolean",
            "description": (
                "Whether this variant is the control arm. "
                + (
                    "Inherited from primary variants if omitted; must not contradict primary."
                    if submetric
                    else "Exactly one variant must set is_control=true."
                )
            ),
        },
    }
    if not submetric:
        properties["expected_share"] = {
            "type": ["number", "null"],
            "exclusiveMinimum": 0,
            "description": (
                "Optional positive traffic-split weight for SRM checks. If used, must be set "
                "on every variant and cannot be combined with top-level expected_split."
            ),
        }
        properties["covariate_sum"] = {
            "type": ["number", "null"],
            "description": (
                "Optional sum of pre-experiment covariate X for CUPED variance reduction. "
                "Must be provided alongside covariate_sum_squares and outcome_covariate_sum on every variant."
            ),
        }
        properties["covariate_sum_squares"] = {
            "type": ["number", "null"],
            "description": (
                "Optional sum of squared pre-experiment covariate X^2 for CUPED variance reduction."
            ),
        }
        properties["outcome_covariate_sum"] = {
            "type": ["number", "null"],
            "description": (
                "Optional sum of outcome * pre-experiment covariate (Y * X) for single-covariate "
                "CUPED variance reduction."
            ),
        }
        properties["covariate_sums"] = _nullable(
            {
                "type": "array",
                "minItems": 1,
                "items": {"type": "number"},
                "description": (
                    "Optional length-p vector of pre-experiment covariate sums (sum_i X_{i,j}) for "
                    "multivariate CUPED. Must be provided alongside covariate_gram and "
                    "outcome_covariate_sums on every variant, and cannot be mixed with "
                    "single-covariate fields."
                ),
            }
        )
        properties["covariate_gram"] = _nullable(
            {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "number"},
                },
                "description": (
                    "Optional symmetric p x p Gram matrix (sum_i X_i X_i^T) for multivariate "
                    "CUPED variance reduction."
                ),
            }
        )
        properties["outcome_covariate_sums"] = _nullable(
            {
                "type": "array",
                "minItems": 1,
                "items": {"type": "number"},
                "description": (
                    "Optional length-p vector of outcome-covariate cross-products "
                    "(sum_i Y_i X_{i,j}) for multivariate CUPED variance reduction."
                ),
            }
        )

    schema: dict[str, Any] = {
        "type": "object",
        "properties": properties,
        "required": ["name"],
        "additionalProperties": False,
    }
    if not submetric:
        # A quantile arm may give its values instead of visitors.
        schema["anyOf"] = [{"required": ["visitors"]}, {"required": ["values"]}]
    return schema


def _ratio_component_schema(side: str) -> dict[str, Any]:
    return {
        "type": "object",
        "description": f"Per-unit {side} mean (sum / visitors) in each arm and its lift.",
        "properties": {
            "control_mean": {"type": "number"},
            "treatment_mean": {"type": "number"},
            "absolute_lift": {"type": "number"},
            "relative_lift": {
                "type": ["number", "null"],
                "description": "absolute_lift / |control_mean|; null when control_mean is 0.",
            },
            "standard_error": {
                "type": "number",
                "minimum": 0,
                "description": (
                    "Unpooled standard error of absolute_lift, sqrt(s_c^2 / n_c + s_t^2 / n_t)."
                ),
            },
        },
        "required": [
            "control_mean",
            "treatment_mean",
            "absolute_lift",
            "relative_lift",
            "standard_error",
        ],
        "additionalProperties": False,
    }


def _comparison_result_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "treatment": {"type": "string"},
            "control": {"type": "string"},
            "metric": {"type": "string", "enum": ["conversion_rate", "arpu", "ratio", "quantile"]},
            "control_rate": {"type": "number"},
            "treatment_rate": {"type": "number"},
            "absolute_lift": {"type": "number"},
            "relative_lift": {
                "type": ["number", "null"],
                "description": (
                    "absolute_lift / |control_rate| (using the unadjusted control mean under "
                    "CUPED); null when the control mean is 0 or within summation rounding of 0."
                ),
            },
            "p_value": {"type": ["number", "null"]},
            "raw_p_value": {"type": ["number", "null"]},
            "test_statistic": {"type": ["number", "null"]},
            "degrees_of_freedom": {"type": ["number", "null"]},
            "e_value": {"type": ["number", "null"]},
            "e_threshold": {"type": ["number", "null"]},
            "significant": {"type": ["boolean", "null"]},
            "probability_beats_control": {"type": ["number", "null"]},
            "expected_loss": {"type": ["number", "null"]},
            "probability_best": {"type": ["number", "null"]},
            "multi_arm_expected_loss": {"type": ["number", "null"]},
            "probability_in_rope": {
                "type": ["number", "null"],
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Bayesian only, when rope or relative_rope is set: posterior probability "
                    "that the lift (absolute, or relative under relative_rope) falls within "
                    "[low, high]."
                ),
            },
            "probability_above_rope": {
                "type": ["number", "null"],
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Bayesian only, when rope or relative_rope is set: posterior probability "
                    "that the lift (absolute, or relative under relative_rope) exceeds high."
                ),
            },
            "probability_below_rope": {
                "type": ["number", "null"],
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Bayesian only, when rope or relative_rope is set: posterior probability "
                    "that the lift (absolute, or relative under relative_rope) is below low."
                ),
            },
            "rope_status": {
                "enum": [
                    "above_rope",
                    "below_rope",
                    "equivalent",
                    "futile",
                    "inconclusive",
                    "undefined",
                    None,
                ],
                "description": (
                    "Where the interval (ci_low/ci_high for rope, relative_ci_low/"
                    "relative_ci_high for relative_rope) lies against the ROPE [low, high]: "
                    "above_rope (all above high), below_rope (all below low), equivalent (all "
                    "inside), futile (below high but reaching under low), inconclusive (reaches "
                    "above high), undefined (no interval, e.g. a relative ROPE with a control "
                    "of 0). null when no ROPE is set. Every method."
                ),
            },
            "non_inferiority": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "margin": {
                                "type": "number",
                                "exclusiveMinimum": 0,
                                "exclusiveMaximum": 1,
                                "description": "The relative margin, a fraction of the control.",
                            },
                            "deciding_bound": {
                                "type": ["number", "null"],
                                "description": (
                                    "relative_ci_low, the lower bound of the "
                                    "(1 - alpha_per_comparison) relative interval; null when "
                                    "there is no finite bound."
                                ),
                            },
                            "non_inferior": {
                                "type": ["boolean", "null"],
                                "description": (
                                    "true when deciding_bound > -margin: a one-sided test at "
                                    "alpha_per_comparison / 2. null with null_reason when "
                                    "deciding_bound is null."
                                ),
                            },
                            "null_reason": {"type": ["string", "null"]},
                        },
                        "required": ["margin", "deciding_bound", "non_inferior", "null_reason"],
                        "additionalProperties": False,
                    },
                    {"type": "null"},
                ],
                "description": (
                    "Fixed primary comparisons with non_inferiority_margin only: the "
                    "non-inferiority verdict on the relative lift. null otherwise, including "
                    "for guardrail and secondary-metric comparisons."
                ),
            },
            "ci_low": {"type": ["number", "null"]},
            "ci_high": {"type": ["number", "null"]},
            "relative_ci_low": {
                "type": ["number", "null"],
                "description": (
                    "Interval for relative_lift at the level of ci_low/ci_high: Bayesian "
                    "1 - alpha posterior quantiles; fixed and sequential (always-valid) Fieller "
                    "interval at 1 - alpha_per_comparison (a fixed conversion_rate without CUPED "
                    "uses the Koopman score interval for the rate ratio instead); null for "
                    "group-sequential. Never below -1 for conversion_rate. Null when the "
                    "control mean is 0 or (Fieller) its own interval contains 0. With "
                    "sparse_conversions, significant follows Fisher's exact test, and this "
                    "interval and ci_low/ci_high can disagree with it either way."
                ),
            },
            "relative_ci_high": {
                "type": ["number", "null"],
                "description": (
                    "Interval for relative_lift at the level of ci_low/ci_high: Bayesian "
                    "1 - alpha posterior quantiles; fixed and sequential (always-valid) Fieller "
                    "interval at 1 - alpha_per_comparison (a fixed conversion_rate without CUPED "
                    "uses the Koopman score interval for the rate ratio instead); null for "
                    "group-sequential. Never below -1 for conversion_rate. Null when the "
                    "control mean is 0 or (Fieller) its own interval contains 0. With "
                    "sparse_conversions, significant follows Fisher's exact test, and this "
                    "interval and ci_low/ci_high can disagree with it either way."
                ),
            },
            "sequential_tau": {
                "type": ["number", "null"],
                "minimum": 0,
                "description": (
                    "Sequential only: the mSPRT mixing scale this comparison used, given or "
                    "default, in the metric's unit; null for other methods. 0 only for an ARPU "
                    "or ratio comparison whose means and standard error are all 0."
                ),
            },
            "ratio_components": {
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "numerator": _ratio_component_schema("numerator"),
                            "denominator": _ratio_component_schema("denominator"),
                        },
                        "required": ["numerator", "denominator"],
                        "additionalProperties": False,
                    },
                    {"type": "null"},
                ],
                "description": (
                    "Ratio metrics only: which side of the ratio moved, as per-unit means of the "
                    "numerator and denominator. Descriptive, with no test or interval. Null for "
                    "other metrics and for stratum-weighted overall rows."
                ),
            },
            "quantile": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "description": (
                    "The quantile level compared (0.95 for a p95) when metric is 'quantile'; "
                    "null otherwise. control_rate and treatment_rate are then the arms' sample "
                    "quantiles."
                ),
            },
            "null_reason": {
                "type": ["string", "null"],
                "description": (
                    "Why the comparison is not tested: an ARPU arm (control or treatment) has "
                    "fewer than 2 visitors, so there is no variance estimate. p_value, "
                    "raw_p_value, test_statistic, significant and the interval are then null "
                    "(read as cannot estimate, never as no effect), and risk_flags holds "
                    "insufficient_arpu_variance. Fixed, sequential and group-sequential only; "
                    "null when the comparison is tested, and always null for Bayesian."
                ),
            },
        },
        "required": [
            "treatment",
            "control",
            "metric",
            "control_rate",
            "treatment_rate",
            "absolute_lift",
            "relative_lift",
            "p_value",
            "raw_p_value",
            "test_statistic",
            "degrees_of_freedom",
            "e_value",
            "e_threshold",
            "significant",
            "probability_beats_control",
            "expected_loss",
            "probability_best",
            "multi_arm_expected_loss",
            "probability_in_rope",
            "probability_above_rope",
            "probability_below_rope",
            "rope_status",
            "non_inferiority",
            "ci_low",
            "ci_high",
            "relative_ci_low",
            "relative_ci_high",
            "sequential_tau",
            "ratio_components",
            "quantile",
            "null_reason",
        ],
        "additionalProperties": False,
    }


def _bayesian_arm_summary_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "variant": {"type": "string"},
            "is_control": {"type": "boolean"},
            "probability_best": {"type": "number", "minimum": 0, "maximum": 1},
            "multi_arm_expected_loss": {"type": "number", "minimum": 0},
        },
        "required": ["variant", "is_control", "probability_best", "multi_arm_expected_loss"],
        "additionalProperties": False,
    }


def build_analyze_input_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift analyze`` JSON input payloads."""
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ablift.dev/schemas/v{SCHEMA_VERSION}/analyze-input.json",
        "title": "ablift analyze input",
        "description": (
            f"Input JSON contract for 'ablift analyze' (schema_version {SCHEMA_VERSION})."
        ),
        "type": "object",
        "$defs": {
            "VariantInput": _variant_input_schema(submetric=False),
            "SubmetricVariantInput": _variant_input_schema(submetric=True),
            "ThresholdGuardrailInput": {
                "type": "object",
                "description": (
                    "Threshold guardrail: a deterministic check comparing two point values "
                    "(control vs treatment) with no uncertainty."
                ),
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "control": {"type": "number"},
                    "treatment": {"type": "number"},
                    "direction": {
                        "type": "string",
                        "enum": ["decrease", "increase"],
                        "default": "decrease",
                        "description": (
                            "'decrease' means lower is better (fails if treatment increases "
                            "beyond max_relative_change); 'increase' means higher is better."
                        ),
                    },
                    "max_relative_change": {
                        "type": "number",
                        "minimum": 0,
                        "default": 0.0,
                        "description": "Maximum tolerated relative regression (e.g. 0.03 for 3%).",
                    },
                },
                "required": ["name", "control", "treatment"],
                "additionalProperties": False,
            },
            "StatisticalGuardrailInput": {
                "type": "object",
                "description": (
                    "Per-variant statistical guardrail evaluated with the active inference method "
                    "(bayesian, sequential, or fixed). Failures exclude only the failing variant(s) "
                    "in A/B/n recommendations."
                ),
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "metric": {
                        "type": "string",
                        "enum": ["conversion_rate", "arpu", "ratio", "quantile"],
                    },
                    "quantile": _QUANTILE_LEVEL_INPUT,
                    "direction": {
                        "type": "string",
                        "enum": ["decrease", "increase"],
                        "default": "decrease",
                    },
                    "max_relative_change": {
                        "type": "number",
                        "minimum": 0,
                        "default": 0.0,
                    },
                    "sequential_tau": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "default": None,
                        "description": (
                            "mSPRT mixing parameter for this guardrail (prior std on the "
                            "absolute effect, in its metric's unit). Only applies when "
                            "method='sequential'; defaults to 10% of the average of its two "
                            "arms' rates or means, and for conversion_rate to at least "
                            "0.01 * sqrt(p * (1 - p)) at their average rate p, so it does not "
                            "collapse at rare rates. Never inherited from the primary metric's "
                            "sequential_tau."
                        ),
                    },
                    "test": {
                        "type": ["string", "null"],
                        "enum": ["harm", "non_inferiority", None],
                        "default": None,
                        "description": (
                            "'harm' (default) fails only when the data show a regression "
                            "beyond the margin. 'non_inferiority' passes only when the data "
                            "rule such a regression out; an inconclusive result neither passes "
                            "nor blocks, but holds that variant's ship recommendation. Both "
                            "test each arm one-sided at alpha, uncorrected across arms."
                        ),
                    },
                    "variants": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"$ref": "#/$defs/SubmetricVariantInput"},
                    },
                },
                "required": ["name", "metric", "variants"],
                "additionalProperties": False,
            },
            "SecondaryMetricInput": {
                "type": "object",
                "description": (
                    "Informational metric evaluated alongside the primary metric. "
                    "Does not block recommendations."
                ),
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "metric": {
                        "type": "string",
                        "enum": ["conversion_rate", "arpu", "ratio", "quantile"],
                    },
                    "quantile": _QUANTILE_LEVEL_INPUT,
                    "sequential_tau": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "default": None,
                        "description": (
                            "mSPRT mixing parameter for this secondary metric (prior std on the "
                            "absolute effect, in its metric's unit). Only applies when "
                            "method='sequential'; defaults to 10% of the average of its two "
                            "arms' rates or means. Never inherited from the primary metric's "
                            "sequential_tau."
                        ),
                    },
                    "variants": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"$ref": "#/$defs/SubmetricVariantInput"},
                    },
                },
                "required": ["name", "metric", "variants"],
                "additionalProperties": False,
            },
            "DecisionPolicyInput": {
                "type": "object",
                "description": (
                    "Opt-in recommendation policy. Set enabled=true for any method to emit a "
                    "recommendation; threshold fields apply in Bayesian mode only, and other "
                    "methods reject a non-null one. Set at most one "
                    "of max_expected_loss and max_relative_expected_loss; with neither, "
                    "conversion_rate defaults to max_expected_loss=0.001 while arpu and ratio "
                    "default to max_relative_expected_loss=0.01."
                ),
                "properties": {
                    "enabled": {"type": "boolean", "default": True},
                    "bayes_prob_beats_control": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "exclusiveMaximum": 1,
                        "default": 0.95,
                    },
                    "max_expected_loss": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": (
                            "Absolute expected-loss cap, in metric units (defaults to 0.001 for "
                            "conversion_rate when neither expected-loss field is set)."
                        ),
                    },
                    "max_relative_expected_loss": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": (
                            "Expected-loss cap as a fraction of |control value| (e.g. 0.01 = "
                            "1% of the observed control rate, mean or ratio; defaults to 0.01 "
                            "for arpu and ratio when neither expected-loss field is set). Never "
                            "met when the control value is 0."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            "BetaPriorInput": {
                "type": "object",
                "description": (
                    "Conjugate Beta(alpha_prior, beta_prior) prior for Bayesian conversion_rate "
                    "(without CUPED)."
                ),
                "properties": {
                    "alpha_prior": {"type": "number", "exclusiveMinimum": 0, "maximum": 1e15},
                    "beta_prior": {"type": "number", "exclusiveMinimum": 0, "maximum": 1e15},
                },
                "required": ["alpha_prior", "beta_prior"],
                "additionalProperties": False,
            },
            "NigPriorInput": {
                "type": "object",
                "description": (
                    "Conjugate Normal-Inverse-Gamma(mu0, kappa0, alpha0, beta0) prior for "
                    "Bayesian ARPU or CUPED-adjusted metrics."
                ),
                "properties": {
                    "mu0": {"type": "number"},
                    "kappa0": {"type": "number", "exclusiveMinimum": 0, "maximum": 1e15},
                    "alpha0": {"type": "number", "exclusiveMinimum": 0, "maximum": 1e15},
                    "beta0": {"type": "number", "exclusiveMinimum": 0},
                },
                "required": ["mu0", "kappa0", "alpha0", "beta0"],
                "additionalProperties": False,
            },
            "BayesianPriorsInput": {
                "type": "object",
                "description": (
                    "Optional custom conjugate priors for Bayesian mode. Use 'beta' for "
                    "unadjusted conversion_rate and 'nig' for ARPU or CUPED-adjusted metrics "
                    "(not supported for ratio)."
                ),
                "properties": {
                    "beta": {"$ref": "#/$defs/BetaPriorInput"},
                    "nig": {"$ref": "#/$defs/NigPriorInput"},
                },
                "minProperties": 1,
                "additionalProperties": False,
            },
            "StratumInput": {
                "type": "object",
                "description": (
                    "One subgroup stratum with per-variant counts or sufficient statistics. "
                    "Every stratum must contain the same variant names and control arm."
                ),
                "properties": {
                    "name": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Stratum identifier (unique across strata).",
                    },
                    "variants": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"$ref": "#/$defs/VariantInput"},
                        "description": "Experiment arms observed within this stratum.",
                    },
                },
                "required": ["name", "variants"],
                "additionalProperties": False,
            },
        },
        "properties": {
            "experiment_name": {
                "type": ["string", "null"],
                "default": "experiment",
                "description": "Human-readable experiment identifier.",
            },
            "look_id": {
                "type": ["string", "null"],
                "minLength": 1,
                "default": None,
                "description": (
                    "Optional caller-supplied identifier for this analysis look (e.g. 'day-2'). "
                    "Echoed in analysis_settings.look_id and excluded from input_hash. With "
                    "method='fixed', adds 'fixed_horizon_peeking' to risk_flags."
                ),
            },
            "method": {
                "type": ["string", "null"],
                "enum": ["bayesian", "sequential", "fixed", "group-sequential", None],
                "description": (
                    "Inference method: 'bayesian', 'sequential' (always-valid mSPRT), "
                    "'fixed' (single-look frequentist), or 'group-sequential' (a few planned "
                    "looks with Lan-DeMets alpha-spending boundaries; needs --state and, at the "
                    "first look, --max-n-total). No default: when this is null or absent, "
                    "--method or [tool.ablift] method must set it, or analyze exits 2."
                ),
            },
            "primary_metric": {
                "type": ["string", "null"],
                "enum": ["conversion_rate", "arpu", "ratio", "quantile", None],
                "default": "conversion_rate",
                "description": (
                    "Primary metric model. 'quantile' needs top-level quantile, per-variant "
                    "values, and method 'fixed'."
                ),
            },
            "quantile": _QUANTILE_LEVEL_INPUT,
            "alpha": {
                "type": ["number", "null"],
                "minimum": 1e-10,
                "exclusiveMaximum": 1,
                "default": 0.05,
                "description": (
                    "Type I error rate for the family of treatment-vs-control comparisons; "
                    "'correction' picks how it is controlled for A/B/n."
                ),
            },
            "correction": {
                "type": ["string", "null"],
                "enum": ["none", "bonferroni", "holm", "bh", "ebh", None],
                "default": None,
                "description": (
                    "Multiple-comparison correction across treatments for method 'sequential' "
                    "or 'fixed': 'bonferroni' (default) or 'holm' control the family-wise error "
                    "rate, 'bh' (Benjamini-Hochberg) and 'ebh' (e-BH on mSPRT e-values, "
                    "sequential only) the false discovery rate, 'none' applies no correction. "
                    "Statistical guardrails ignore it: each arm is tested one-sided at alpha. "
                    "Must be null or 'none' for method 'bayesian'."
                ),
            },
            "sequential_tau": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "default": None,
                "description": (
                    "mSPRT mixing parameter (prior std on absolute effect) for the primary "
                    "metric only. Only applies when method='sequential'; defaults to 10% of "
                    "the average of the two arms' rates or means. Secondary metrics and "
                    "statistical guardrails set their own."
                ),
            },
            "variants": {
                "type": ["array", "null"],
                "minItems": 2,
                "items": {"$ref": "#/$defs/VariantInput"},
                "description": (
                    "Experiment arms (at least 2; exactly one with is_control=true). "
                    "May be omitted when 'strata' is supplied and will be aggregated across strata."
                ),
            },
            "strata": {
                "type": ["array", "null"],
                "default": [],
                "items": {"$ref": "#/$defs/StratumInput"},
                "description": (
                    "Optional subgroup strata (at least 2 when non-empty) for stratified "
                    "analysis and interaction testing. If both 'variants' and 'strata' are "
                    "provided, top-level variant totals must match the summed strata."
                ),
            },
            "expected_split": {
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "number", "exclusiveMinimum": 0},
                    },
                    {
                        "type": "object",
                        "minProperties": 2,
                        "additionalProperties": {"type": "number", "exclusiveMinimum": 0},
                    },
                    {"type": "null"},
                ],
                "default": None,
                "description": (
                    "Expected traffic allocation weights for SRM checks, either in variant order "
                    "or mapped by variant name. Weights are normalized to sum to 1.0."
                ),
            },
            "guardrails": {
                "type": ["array", "null"],
                "default": [],
                "items": {
                    "oneOf": [
                        {"$ref": "#/$defs/StatisticalGuardrailInput"},
                        {"$ref": "#/$defs/ThresholdGuardrailInput"},
                    ]
                },
                "description": "Guardrail checks (per-variant statistical or threshold).",
            },
            "secondary_metrics": {
                "type": ["array", "null"],
                "default": [],
                "items": {"$ref": "#/$defs/SecondaryMetricInput"},
                "description": "Optional secondary metrics evaluated for full-experiment readouts.",
            },
            "secondary_correction": {
                "type": ["string", "null"],
                "enum": ["per_metric", "bh", None],
                "default": None,
                "description": (
                    "How secondary metrics' p-values are adjusted for method 'sequential' or "
                    "'fixed'. 'per_metric' (default): each secondary metric is its own family "
                    "under 'correction'. 'bh': Benjamini-Hochberg false discovery rate control "
                    "at alpha across every (secondary metric, treatment) pair, as e-BH on the "
                    "mSPRT e-values for sequential. Must be null or 'per_metric' for method "
                    "'bayesian'."
                ),
            },
            "decision_policy": _nullable({"$ref": "#/$defs/DecisionPolicyInput"}),
            "samples": {
                "type": ["integer", "null"],
                "minimum": 1000,
                "default": 50000,
                "description": (
                    "Posterior Monte Carlo sample count, at least 1000. Only applies when "
                    "method='bayesian'; "
                    "rejected for sequential and fixed."
                ),
            },
            "random_seed": {
                "type": ["integer", "null"],
                "minimum": 0,
                "default": 7,
                "description": (
                    "Random seed for reproducible Bayesian sampling. Only applies when "
                    "method='bayesian'; rejected for sequential and fixed."
                ),
            },
            "priors": {
                **_nullable({"$ref": "#/$defs/BayesianPriorsInput"}),
                "default": None,
                "description": (
                    "Optional custom conjugate priors for Bayesian mode (beta for unadjusted "
                    "conversion_rate; nig for ARPU or CUPED). Only applies when method='bayesian'."
                ),
            },
            "rope": {
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {"type": "number"},
                    },
                    {"type": "null"},
                ],
                "default": None,
                "description": (
                    "Optional Region of Practical Equivalence [low, high] (low <= 0 < high) on "
                    "absolute lift, in metric units. Every method reports rope_status; with "
                    "the recommendation on, a ship also needs the point estimate >= high "
                    "(or P(above ROPE) >= 0.5 for Bayesian, which can fire when rope_status is "
                    "'inconclusive'), and an interval that rules out lifts above high gives "
                    "do_not_ship. Not with relative_rope."
                ),
            },
            "relative_rope": {
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 2,
                        "items": {"type": "number"},
                    },
                    {"type": "null"},
                ],
                "default": None,
                "description": (
                    "Optional ROPE [low, high] (low <= 0 < high) on relative lift, as a fraction "
                    "of the control (e.g. [-0.02, 0.02]); high is the minimum meaningful lift. "
                    "Gates the recommendation like rope. Not with rope, method='group-sequential', "
                    "or strata outside method='bayesian'."
                ),
            },
            "non_inferiority_margin": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "default": None,
                "description": (
                    "Optional relative non-inferiority margin for the primary metric, a "
                    "fraction of the control (e.g. 0.02 for 2%). method='fixed' only. Each "
                    "comparison reports non_inferiority: non-inferior when relative_ci_low "
                    "> -margin, a one-sided test at alpha_per_comparison / 2. With the "
                    "recommendation on, ships the non-inferior treatment with the largest "
                    "relative lift, otherwise do_not_ship. Not with strata, correction "
                    "'holm' or 'bh', rope or relative_rope."
                ),
            },
            "covariate_names": {
                **_nullable(
                    {
                        "type": "array",
                        "minItems": 1,
                        "uniqueItems": True,
                        "items": {"type": "string", "minLength": 1},
                    }
                ),
                "default": None,
                "description": (
                    "Optional list of distinct non-empty names labeling the CUPED covariate(s) "
                    "for diagnostics (length must match the covariate dimension p)."
                ),
            },
            "input_interpretation": {
                "type": ["object", "null"],
                "description": "Optional metadata describing how tabular inputs were parsed.",
            },
        },
        "anyOf": [
            {"required": ["variants"]},
            {"required": ["strata"]},
        ],
        "additionalProperties": False,
    }


def _srm_result_schema() -> dict[str, Any]:
    """Schema for the SRM check, shared by ``analyze`` (its ``srm`` field) and ``srm``."""
    return {
        "type": "object",
        "properties": {
            "passed": {"type": "boolean"},
            "p_value": {"type": "number", "minimum": 0, "maximum": 1},
            "observed": {
                "type": "array",
                "minItems": 2,
                "items": {"type": "integer", "minimum": 0},
            },
            "expected": {
                "type": "array",
                "minItems": 2,
                "items": {"type": "number", "exclusiveMinimum": 0},
            },
            "expected_proportions": {
                "type": "array",
                "minItems": 2,
                "items": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
            },
            "reason": {"type": "string"},
        },
        "required": [
            "passed",
            "p_value",
            "observed",
            "expected",
            "expected_proportions",
            "reason",
        ],
        "additionalProperties": False,
    }


def build_analyze_output_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift analyze`` JSON output payloads."""
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ablift.dev/schemas/v{SCHEMA_VERSION}/analyze-output.json",
        "title": "ablift analyze output",
        "description": (
            f"Output JSON contract for 'ablift analyze' (schema_version {SCHEMA_VERSION})."
        ),
        "type": "object",
        "$defs": {
            "AnalysisSettings": {
                "type": "object",
                "properties": {
                    "primary_metric": {
                        "type": "string",
                        "enum": ["conversion_rate", "arpu", "ratio", "quantile"],
                    },
                    "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                    "multiple_comparisons": {
                        "type": "object",
                        "properties": {
                            "correction": {
                                "type": "string",
                                "enum": ["none", "bonferroni", "holm", "bh", "ebh"],
                            },
                            "error_rate": {
                                "type": "string",
                                "enum": ["none", "fwer", "fdr"],
                                "description": (
                                    "Error rate controlled at alpha: family-wise (fwer), false "
                                    "discovery rate (fdr) or none. Sequential and fixed only."
                                ),
                            },
                            "n_comparisons": {"type": "integer", "minimum": 1},
                            "alpha_per_comparison": {
                                "type": "number",
                                "exclusiveMinimum": 0,
                                "description": (
                                    "Per-comparison alpha of the confidence intervals: "
                                    "alpha / n_comparisons, or alpha for correction 'none'."
                                ),
                            },
                            "secondary_metrics": {
                                "type": "object",
                                "description": (
                                    "Present only with secondary_correction 'bh': the "
                                    "false-discovery family across every (secondary metric, "
                                    "treatment) pair."
                                ),
                                "properties": {
                                    "correction": {"type": "string", "enum": ["bh"]},
                                    "error_rate": {"type": "string", "enum": ["fdr"]},
                                    "n_comparisons": {"type": "integer", "minimum": 0},
                                },
                                "required": ["correction", "error_rate", "n_comparisons"],
                                "additionalProperties": False,
                            },
                            "credible_level": {
                                "type": "number",
                                "exclusiveMinimum": 0,
                                "maximum": 1,
                                "description": (
                                    "Bayesian only: level of every equal-tailed credible "
                                    "interval, 1 - alpha (Bayesian mode applies no correction; "
                                    "1.0 only when alpha is below float precision)."
                                ),
                            },
                        },
                        "required": ["correction", "n_comparisons"],
                    },
                    "sequential_tau": {"type": ["number", "null"]},
                    "samples": {
                        "type": ["integer", "null"],
                        "minimum": 1000,
                        "description": "Posterior sample count; null unless method is bayesian.",
                    },
                    "random_seed": {
                        "type": ["integer", "null"],
                        "description": (
                            "Seed for Bayesian sampling, row-level ARPU bootstrap, or cross-fitted "
                            "CUPED; null when none ran."
                        ),
                    },
                    "priors": {
                        "description": (
                            "Prior family and resolved parameters used for Bayesian inference "
                            "(Beta(alpha_prior, beta_prior) for conversion_rate, "
                            "Normal-Inverse-Gamma for ARPU/CUPED, either the default reference "
                            "prior or a fixed custom one, delta_normal_asymptotic for ratio, or "
                            "not_applicable for non-Bayesian methods)."
                        ),
                        "oneOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "family": {
                                        "type": "string",
                                        "enum": ["not_applicable", "delta_normal_asymptotic"],
                                    }
                                },
                                "required": ["family"],
                                "additionalProperties": False,
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "family": {"type": "string", "const": "beta_binomial"},
                                    "alpha_prior": {"type": "number", "exclusiveMinimum": 0},
                                    "beta_prior": {"type": "number", "exclusiveMinimum": 0},
                                },
                                "required": ["family", "alpha_prior", "beta_prior"],
                                "additionalProperties": False,
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "family": {
                                        "type": "string",
                                        "enum": [
                                            "normal_inverse_gamma",
                                            "cuped_normal_inverse_gamma",
                                        ],
                                    },
                                    "mu0": {"type": "null"},
                                    "kappa0": {"const": 0.0},
                                    "alpha0": {"const": -0.5},
                                    "beta0": {"const": 0.0},
                                    "beta0_scale": {"const": "reference"},
                                },
                                "required": [
                                    "family",
                                    "mu0",
                                    "kappa0",
                                    "alpha0",
                                    "beta0",
                                    "beta0_scale",
                                ],
                                "additionalProperties": False,
                            },
                            {
                                "type": "object",
                                "properties": {
                                    "family": {
                                        "type": "string",
                                        "enum": [
                                            "normal_inverse_gamma",
                                            "cuped_normal_inverse_gamma",
                                        ],
                                    },
                                    "mu0": {"type": "number"},
                                    "kappa0": {"type": "number", "exclusiveMinimum": 0},
                                    "alpha0": {"type": "number", "exclusiveMinimum": 0},
                                    "beta0": {"type": "number", "minimum": 0},
                                    "beta0_scale": {"const": "fixed"},
                                },
                                "required": [
                                    "family",
                                    "mu0",
                                    "kappa0",
                                    "alpha0",
                                    "beta0",
                                    "beta0_scale",
                                ],
                                "additionalProperties": False,
                            },
                        ],
                    },
                    "decision_policy": {
                        "type": "object",
                        "properties": {
                            "enabled": {"type": "boolean"},
                            "source": {"type": "string", "enum": ["none", "decision_policy"]},
                            "thresholds": {
                                "anyOf": [
                                    {
                                        "type": "object",
                                        "properties": {
                                            "bayes_prob_beats_control": {"type": "number"},
                                            "expected_loss_threshold": {
                                                "type": "string",
                                                "enum": ["absolute", "relative"],
                                                "description": (
                                                    "Which expected-loss threshold applied."
                                                ),
                                            },
                                            "max_expected_loss": {
                                                "type": ["number", "null"],
                                                "description": (
                                                    "Absolute expected-loss cutoff applied, in "
                                                    "metric units: the given value, or "
                                                    "max_relative_expected_loss times "
                                                    "|control value|. Null when the relative "
                                                    "cutoff is undefined (control value 0)."
                                                ),
                                            },
                                            "max_relative_expected_loss": {
                                                "type": ["number", "null"],
                                                "description": (
                                                    "Relative threshold applied (explicit or "
                                                    "default 0.01 for arpu/ratio), or null when "
                                                    "the absolute threshold applied."
                                                ),
                                            },
                                        },
                                        "required": [
                                            "bayes_prob_beats_control",
                                            "expected_loss_threshold",
                                            "max_expected_loss",
                                            "max_relative_expected_loss",
                                        ],
                                    },
                                    {"type": "null"},
                                ]
                            },
                        },
                        "required": ["enabled", "source", "thresholds"],
                    },
                    "input_interpretation": {
                        "type": "object",
                        "properties": {
                            "unit_checks": {
                                "type": "object",
                                "description": (
                                    "Present when --columns maps a unit= column. Counts units, "
                                    "duplicate_rows (rows repeating a unit within an arm), "
                                    "cross_arm_units (units in more than one arm) and "
                                    "blank_units (rows with a blank or NULL-like unit id, "
                                    "not checked). Unit ids are stripped first."
                                ),
                                "properties": {
                                    "unit_column": {"type": "string"},
                                    "units": {"type": "integer", "minimum": 0},
                                    "duplicate_rows": {"type": "integer", "minimum": 0},
                                    "cross_arm_units": {"type": "integer", "minimum": 0},
                                    "blank_units": {"type": "integer", "minimum": 0},
                                },
                            },
                            "blank_outcomes": {
                                "type": "object",
                                "description": (
                                    "Present when row-level rows were skipped because their "
                                    "outcome (or ratio numerator or denominator) was blank: "
                                    "the number skipped per variant. Adds the diagnostic "
                                    "blank_outcomes risk flag; when the blank rate differs "
                                    "across arms (blank_outcome_check.passed is false), "
                                    "blank_outcome_imbalance gates --recommend and fails --aa."
                                ),
                                "additionalProperties": {"type": "integer", "minimum": 0},
                            },
                            "blank_outcome_check": {
                                "type": "object",
                                "description": (
                                    "Present alongside blank_outcomes when at least two arms "
                                    "exist: a 2xK Pearson chi-square test (no Yates correction) "
                                    "of whether the blank-outcome rate differs across arms at "
                                    "p < 0.001 (matching SRM). When passed is false, emits "
                                    "blank_outcome_imbalance, gates --recommend to "
                                    "investigate_data_quality, and fails --aa."
                                ),
                                "properties": {
                                    "passed": {"type": "boolean"},
                                    "p_value": {"type": "number", "minimum": 0, "maximum": 1},
                                    "chi2_statistic": {"type": "number", "minimum": 0},
                                    "degrees_of_freedom": {"type": "integer", "minimum": 1},
                                    "threshold": {
                                        "type": "number",
                                        "exclusiveMinimum": 0,
                                        "exclusiveMaximum": 1,
                                    },
                                    "blank_counts": {
                                        "type": "object",
                                        "additionalProperties": {"type": "integer", "minimum": 0},
                                    },
                                    "total_rows": {
                                        "type": "object",
                                        "additionalProperties": {"type": "integer", "minimum": 1},
                                    },
                                    "blank_rates": {
                                        "type": "object",
                                        "additionalProperties": {
                                            "type": "number",
                                            "minimum": 0,
                                            "maximum": 1,
                                        },
                                    },
                                },
                                "required": [
                                    "passed",
                                    "p_value",
                                    "chi2_statistic",
                                    "degrees_of_freedom",
                                    "threshold",
                                    "blank_counts",
                                    "total_rows",
                                    "blank_rates",
                                ],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "input_hash": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "Deterministic SHA-256 hash ('sha256:<hex>') of the canonicalized "
                            "statistical payload, excluding look_id and input_interpretation."
                        ),
                    },
                    "sequential_state": _nullable(_sequential_state_settings_schema()),
                    "group_sequential": _nullable(_group_sequential_settings_schema()),
                    "config_source": {
                        "type": ["string", "null"],
                        "description": (
                            "Absolute path of the pyproject.toml whose [tool.ablift] table was "
                            "applied, or null when none was found or --no-config was given."
                        ),
                    },
                    "look_id": {
                        "type": ["string", "null"],
                        "minLength": 1,
                        "description": (
                            "Caller-supplied identifier for this look (from --look-id or JSON "
                            "look_id), or null when omitted."
                        ),
                    },
                    "run_at": {
                        "type": ["string", "null"],
                        "description": (
                            "UTC ISO-8601 timestamp (YYYY-MM-DDTHH:MM:SSZ) set by the CLI; null "
                            "in pure-Python engine.analyze() calls."
                        ),
                    },
                    "rope": {
                        "anyOf": [
                            {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": 2,
                                "items": {"type": "number"},
                            },
                            {"type": "null"},
                        ],
                        "description": (
                            "Configured Region of Practical Equivalence [low, high] on absolute "
                            "lift, or null when unset."
                        ),
                    },
                    "relative_rope": {
                        "anyOf": [
                            {
                                "type": "array",
                                "minItems": 2,
                                "maxItems": 2,
                                "items": {"type": "number"},
                            },
                            {"type": "null"},
                        ],
                        "description": (
                            "Configured ROPE [low, high] on relative lift (a fraction of the "
                            "control), or null when unset."
                        ),
                    },
                    "non_inferiority": {
                        "anyOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "margin": {"type": "number"},
                                    "scale": {"const": "relative"},
                                    "one_sided_alpha": {
                                        "type": "number",
                                        "description": (
                                            "multiple_comparisons.alpha_per_comparison / 2, "
                                            "the level of each non-inferiority test."
                                        ),
                                    },
                                },
                                "required": ["margin", "scale", "one_sided_alpha"],
                                "additionalProperties": False,
                            },
                            {"type": "null"},
                        ],
                        "description": (
                            "The configured non-inferiority test (fixed only), or null when "
                            "no non_inferiority_margin is set."
                        ),
                    },
                },
                "required": [
                    "primary_metric",
                    "alpha",
                    "multiple_comparisons",
                    "sequential_tau",
                    "samples",
                    "random_seed",
                    "priors",
                    "decision_policy",
                    "input_interpretation",
                    "input_hash",
                    "sequential_state",
                    "group_sequential",
                    "config_source",
                    "look_id",
                    "run_at",
                    "rope",
                    "relative_rope",
                    "non_inferiority",
                ],
                "additionalProperties": False,
            },
            "ComparisonResult": _comparison_result_schema(),
            "BayesianArmSummary": _bayesian_arm_summary_schema(),
            "GuardrailResult": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "direction": {"type": "string", "enum": ["decrease", "increase"]},
                    "control": {"type": "number"},
                    "treatment": {"type": "number"},
                    "relative_change": {
                        "type": ["number", "null"],
                        "description": "Relative change vs control; null when control is 0.",
                    },
                    "max_relative_change": {"type": "number", "minimum": 0},
                    "passed": {"type": "boolean"},
                    "reason": {"type": "string"},
                    "variant": {"type": ["string", "null"]},
                    "mode": {"type": "string", "enum": ["threshold", "statistical"]},
                    "comparison": _nullable({"$ref": "#/$defs/ComparisonResult"}),
                    "test": {
                        "type": ["string", "null"],
                        "enum": ["harm", "non_inferiority", None],
                        "description": (
                            "The test that set 'passed' for a statistical guardrail; null "
                            "for threshold guardrails."
                        ),
                    },
                    "outcome": {
                        "type": ["string", "null"],
                        "enum": ["regressed", "non_inferior", "inconclusive", None],
                        "description": (
                            "What a statistical guardrail's data showed, whatever its test: "
                            "a regression beyond the margin, one ruled out, or neither. "
                            "null for threshold guardrails."
                        ),
                    },
                },
                "required": [
                    "name",
                    "direction",
                    "control",
                    "treatment",
                    "relative_change",
                    "max_relative_change",
                    "passed",
                    "reason",
                    "variant",
                    "mode",
                    "comparison",
                    "test",
                    "outcome",
                ],
                "additionalProperties": False,
            },
            "SecondaryMetricResult": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "metric": {
                        "type": "string",
                        "enum": ["conversion_rate", "arpu", "ratio", "quantile"],
                    },
                    "comparisons": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/ComparisonResult"},
                    },
                    "bayesian_arms": _nullable(
                        {
                            "type": "array",
                            "items": {"$ref": "#/$defs/BayesianArmSummary"},
                        }
                    ),
                },
                "required": ["name", "metric", "comparisons", "bayesian_arms"],
                "additionalProperties": False,
            },
            "SrmResult": _srm_result_schema(),
            "DecisionEvidence": {
                "type": "object",
                "description": (
                    "The statistic the recommendation was decided on, labelled with what kind "
                    "of number it is. 'probability_beats_control' is a Bayesian posterior "
                    "probability that the treatment beats control. 'p_value' (fixed-horizon), "
                    "'always_valid_p_value' (sequential) and 'repeated_p_value' "
                    "(group-sequential, from the alpha-spending boundary) are adjusted p-values "
                    "from 'comparisons'; 'srm_p_value' is the SRM test's. A p-value is not the "
                    "probability that the effect is real. 'relative_ci_low' (fixed with "
                    "non_inferiority_margin) is the deciding bound of a non-inferiority "
                    "decision: the shipped treatment's relative_ci_low, or the highest one "
                    "when none clears -margin. 'rule' means a failed guardrail, unit "
                    "check, balance check (stratum SRM, covariate imbalance/leakage, differential "
                    "blank outcomes), or compromised --state history decided the action, not one "
                    "statistic; its value is null and the details are in 'rationale', 'guardrails' "
                    "and 'risk_flags'."
                ),
                "oneOf": [
                    {
                        "properties": {
                            "kind": {
                                "type": "string",
                                "enum": [
                                    "probability_beats_control",
                                    "p_value",
                                    "always_valid_p_value",
                                    "repeated_p_value",
                                    "srm_p_value",
                                ],
                            },
                            "value": {"type": "number", "minimum": 0, "maximum": 1},
                        },
                        "required": ["kind", "value"],
                        "additionalProperties": False,
                    },
                    {
                        "properties": {
                            "kind": {"type": "string", "const": "relative_ci_low"},
                            "value": {"type": "number"},
                        },
                        "required": ["kind", "value"],
                        "additionalProperties": False,
                    },
                    {
                        "properties": {
                            "kind": {"type": "string", "const": "rule"},
                            "value": {"type": "null"},
                        },
                        "required": ["kind", "value"],
                        "additionalProperties": False,
                    },
                ],
            },
            "Recommendation": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": (
                            "Recommended action: 'ship_<variant>', 'continue_collecting_data', "
                            "'do_not_ship', 'investigate_data_quality', or 'stop_and_rollback'."
                        ),
                    },
                    "rationale": {"type": "string"},
                    "evidence": {"$ref": "#/$defs/DecisionEvidence"},
                    "next_best_action": {"type": "string"},
                    "risk_flags": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "action",
                    "rationale",
                    "evidence",
                    "next_best_action",
                    "risk_flags",
                ],
                "additionalProperties": False,
            },
            "AaCheck": {
                "type": "object",
                "description": (
                    "A/A pre-period validation summary emitted when 'ablift analyze --aa' "
                    "(or engine.analyze(..., aa_mode=True)) is used."
                ),
                "properties": {
                    "srm_passed": {"type": "boolean"},
                    "srm_failed_strata": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Strata whose within-stratum SRM check failed, at p < 0.001 / S "
                            "for S strata."
                        ),
                    },
                    "covariate_balanced": {"type": ["boolean", "null"]},
                    "unit_checks_passed": {
                        "type": ["boolean", "null"],
                        "description": (
                            "Whether --columns unit= checks passed (no duplicate_units or "
                            "cross_arm_units); null when no unit column was provided."
                        ),
                    },
                    "flagged_variants": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "null_preserved": {"type": "boolean"},
                    "passed": {"type": "boolean"},
                    "reason": {"type": "string"},
                    "resampling": {"$ref": "#/$defs/AaResampling"},
                },
                "required": [
                    "srm_passed",
                    "srm_failed_strata",
                    "covariate_balanced",
                    "unit_checks_passed",
                    "flagged_variants",
                    "null_preserved",
                    "passed",
                    "reason",
                ],
                "additionalProperties": False,
            },
            "AaResampling": {
                "type": "object",
                "description": (
                    "Repeated A/A resampling ('analyze --aa --aa-resamples N', row-level input "
                    "only): the rows reassigned to arms at random N times and the configured "
                    "analysis rerun on each. 'passed' is false, and risk_flags gains "
                    "'aa_resampling_failed', when a comparison's calibration is 'inflated'. "
                    "Each resample is one look, so this cannot validate a sequential stopping "
                    "rule."
                ),
                "properties": {
                    "resamples": {"type": "integer", "minimum": 100},
                    "random_seed": {"type": "integer", "minimum": 0},
                    "assignment": {
                        "const": "complete_randomization",
                        "description": (
                            "Each resample shuffles all rows into arms of fixed sizes from the "
                            "expected split (equal by default)."
                        ),
                    },
                    "arm_sizes": {
                        "type": "object",
                        "additionalProperties": {"type": "integer", "minimum": 2},
                        "description": "Rows assigned to each variant in every resample.",
                    },
                    "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                    "p_value_type": {
                        "enum": ["p_value", "always_valid_p_value", "posterior_two_sided_tail"],
                        "description": (
                            "What each resample's p-value is: the unadjusted p-value (fixed), "
                            "the unadjusted always-valid p-value (sequential), or "
                            "2 * min(P, 1 - P) for P the probability of beating control "
                            "(bayesian): a posterior tail measure, not a frequentist p-value, "
                            "which single-run --aa flags at alpha."
                        ),
                    },
                    "interval_method": {"const": "wilson"},
                    "interval_level": {"const": 0.95},
                    "flagged_resamples": {"type": "integer", "minimum": 0},
                    "flagged_resample_rate": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "Share of resamples in which single-run --aa would flag any variant "
                            "(the configured correction applied)."
                        ),
                    },
                    "comparisons": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/AaResamplingComparison"},
                    },
                    "passed": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": [
                    "resamples",
                    "random_seed",
                    "assignment",
                    "arm_sizes",
                    "alpha",
                    "p_value_type",
                    "interval_method",
                    "interval_level",
                    "flagged_resamples",
                    "flagged_resample_rate",
                    "comparisons",
                    "passed",
                    "reason",
                ],
                "additionalProperties": False,
            },
            "AaResamplingComparison": {
                "type": "object",
                "description": (
                    "One treatment's false-positive rate across the resamples (share with "
                    "p-value <= alpha) and the distribution of its p-values."
                ),
                "properties": {
                    "treatment": {"type": "string"},
                    "control": {"type": "string"},
                    "false_positives": {"type": "integer", "minimum": 0},
                    "false_positive_rate": {"type": "number", "minimum": 0, "maximum": 1},
                    "ci_low": {"type": "number", "minimum": 0, "maximum": 1},
                    "ci_high": {"type": "number", "minimum": 0, "maximum": 1},
                    "inflation_p_value": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": (
                            "Exact binomial P(X >= false_positives) for X ~ Binomial(resamples, "
                            "alpha): small when the rate is above alpha."
                        ),
                    },
                    "calibration": {
                        "enum": ["consistent", "inflated", "conservative"],
                        "description": (
                            "'inflated' when the exact binomial test rejects a rate of at most "
                            "alpha (one-sided 0.025, Holm across treatments); 'conservative' "
                            "when the exact lower-tail test at 0.025 rejects a rate of at least "
                            "alpha; else 'consistent' (no detected departure from alpha)."
                        ),
                    },
                    "p_value_quantiles": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "quantile": {"type": "number"},
                                "p_value": {"type": "number", "minimum": 0, "maximum": 1},
                            },
                            "required": ["quantile", "p_value"],
                            "additionalProperties": False,
                        },
                        "description": (
                            "Empirical p-value quantiles; a calibrated test has each near its "
                            "quantile (uniform p-values)."
                        ),
                    },
                    "ks_statistic": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                        "description": "One-sided Kolmogorov-Smirnov D+ = max(F_n(u) - u).",
                    },
                    "ks_p_value": {"type": "number", "minimum": 0, "maximum": 1},
                    "p_values_too_small": {
                        "type": "boolean",
                        "description": (
                            "True when the one-sided Kolmogorov-Smirnov test finds the p-values "
                            "smaller than uniform at the 0.01 level (approximate p-value). "
                            "One-sided, so valid discrete or conservative p-values (exact "
                            "counts, always-valid) are flagged at most 1% of the time."
                        ),
                    },
                },
                "required": [
                    "treatment",
                    "control",
                    "false_positives",
                    "false_positive_rate",
                    "ci_low",
                    "ci_high",
                    "inflation_p_value",
                    "calibration",
                    "p_value_quantiles",
                    "ks_statistic",
                    "ks_p_value",
                    "p_values_too_small",
                ],
                "additionalProperties": False,
            },
            "StratumResult": {
                "type": "object",
                "description": (
                    "Within-stratum SRM check and inference summary. 'srm.passed' is false "
                    "when 'srm.p_value' < 0.001 / S for S strata."
                ),
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "weight": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
                    "visitors": {"type": "integer", "minimum": 1},
                    "srm": {"$ref": "#/$defs/SrmResult"},
                    "comparisons": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/ComparisonResult"},
                    },
                    "bayesian_arms": _nullable(
                        {
                            "type": "array",
                            "minItems": 2,
                            "items": {"$ref": "#/$defs/BayesianArmSummary"},
                        }
                    ),
                },
                "required": [
                    "name",
                    "weight",
                    "visitors",
                    "srm",
                    "comparisons",
                    "bayesian_arms",
                ],
                "additionalProperties": False,
            },
            "InteractionContrast": {
                "type": "object",
                "description": (
                    "Pairwise difference-in-lifts contrast (lift_b - lift_a) between two strata."
                ),
                "properties": {
                    "stratum_a": {"type": "string", "minLength": 1},
                    "stratum_b": {"type": "string", "minLength": 1},
                    "lift_a": {"type": "number"},
                    "lift_b": {"type": "number"},
                    "contrast": {"type": "number"},
                    "se": {"type": ["number", "null"], "minimum": 0},
                    "p_value": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
                    "raw_p_value": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
                    "test_statistic": {"type": ["number", "null"]},
                    "degrees_of_freedom": {"type": ["number", "null"], "exclusiveMinimum": 0},
                    "e_value": {"type": ["number", "null"], "minimum": 0},
                    "e_threshold": {"type": ["number", "null"], "minimum": 0},
                    "significant": {"type": ["boolean", "null"]},
                    "probability_positive": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "maximum": 1,
                        "description": "Bayesian only: posterior P(lift_b > lift_a).",
                    },
                    "ci_low": {"type": ["number", "null"]},
                    "ci_high": {"type": ["number", "null"]},
                    "sequential_tau": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": (
                            "Sequential only: the mSPRT mixing scale this interaction contrast "
                            "used, given or default, in the metric's unit; null for other methods."
                        ),
                    },
                    "null_reason": {
                        "type": ["string", "null"],
                        "description": (
                            "Why the contrast is not tested: a stratum's effect variance is zero "
                            "or not estimable, so se, p-values, interval, and significant are "
                            "null, as for omnibus_q. Bayesian ARPU under a custom priors.nig "
                            "and Bayesian or sequential conversion contrasts are always tested, "
                            "since their posterior or smoothed SE never collapses. Null when "
                            "the contrast is tested."
                        ),
                    },
                },
                "required": [
                    "stratum_a",
                    "stratum_b",
                    "lift_a",
                    "lift_b",
                    "contrast",
                    "se",
                    "p_value",
                    "raw_p_value",
                    "test_statistic",
                    "degrees_of_freedom",
                    "e_value",
                    "e_threshold",
                    "significant",
                    "probability_positive",
                    "ci_low",
                    "ci_high",
                    "sequential_tau",
                    "null_reason",
                ],
                "additionalProperties": False,
            },
            "InteractionResult": {
                "type": "object",
                "description": (
                    "Treatment-by-stratum heterogeneity test (Cochran's Q in fixed mode) and "
                    "pairwise interaction contrasts for one treatment arm."
                ),
                "properties": {
                    "treatment": {"type": "string"},
                    "control": {"type": "string"},
                    "metric": {"type": "string", "enum": ["conversion_rate", "arpu", "ratio"]},
                    "omnibus_q": {"type": ["number", "null"], "minimum": 0},
                    "omnibus_df": {"type": ["integer", "null"], "minimum": 1},
                    "omnibus_p_value": {"type": ["number", "null"], "minimum": 0, "maximum": 1},
                    "omnibus_significant": {"type": ["boolean", "null"]},
                    "contrasts": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/InteractionContrast"},
                    },
                },
                "required": [
                    "treatment",
                    "control",
                    "metric",
                    "omnibus_q",
                    "omnibus_df",
                    "omnibus_p_value",
                    "omnibus_significant",
                    "contrasts",
                ],
                "additionalProperties": False,
            },
            "StratifiedResult": {
                "type": "object",
                "description": (
                    "Stratified analysis results: per-stratum summaries, stratum-weighted "
                    "overall effect estimates, and treatment-by-stratum interaction tests."
                ),
                "properties": {
                    "strata": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"$ref": "#/$defs/StratumResult"},
                    },
                    "overall": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/ComparisonResult"},
                    },
                    "interactions": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"$ref": "#/$defs/InteractionResult"},
                    },
                    "bayesian_arms": _nullable(
                        {
                            "type": "array",
                            "minItems": 2,
                            "items": {"$ref": "#/$defs/BayesianArmSummary"},
                        }
                    ),
                    "risk_flags": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": [
                    "strata",
                    "overall",
                    "interactions",
                    "bayesian_arms",
                    "risk_flags",
                ],
                "additionalProperties": False,
            },
        },
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            "experiment_name": {"type": "string"},
            "method": {
                "type": "string",
                "enum": ["bayesian", "sequential", "fixed", "group-sequential"],
            },
            "analysis_settings": {"$ref": "#/$defs/AnalysisSettings"},
            "control_variant": {"type": "string"},
            "comparisons": {
                "type": "array",
                "minItems": 1,
                "items": {"$ref": "#/$defs/ComparisonResult"},
            },
            "guardrails_passed": {"type": "boolean"},
            "guardrails": {"type": "array", "items": {"$ref": "#/$defs/GuardrailResult"}},
            "srm": {"$ref": "#/$defs/SrmResult"},
            "risk_flags": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Experiment and data-quality risk flags (always present, possibly empty, even when "
                    "recommendation is null). Flags meaning assignment, data or validity is broken — "
                    "'srm_detected', 'stratum_srm_detected', 'duplicate_units', 'cross_arm_units', "
                    "'covariate_imbalance', 'covariate_leakage_suspected' (a CUPED covariate copies "
                    "the outcome, or the covariates explain at least 99% of its variance, as a value "
                    "measured after assignment would), 'blank_outcome_imbalance' (differential blank "
                    "outcome rates across arms at p < 0.001), and 'state_mismatch' (a --state history "
                    "compromised by --force) — make an opted-in recommendation "
                    "'investigate_data_quality'; all except 'state_mismatch' (which cannot combine "
                    "with --aa) also fail --aa."
                ),
            },
            "recommendation": _nullable({"$ref": "#/$defs/Recommendation"}),
            "bayesian_arms": _nullable(
                {
                    "type": "array",
                    "minItems": 2,
                    "items": {"$ref": "#/$defs/BayesianArmSummary"},
                }
            ),
            "secondary_metrics": {
                "type": "array",
                "items": {"$ref": "#/$defs/SecondaryMetricResult"},
            },
            "aa_check": _nullable({"$ref": "#/$defs/AaCheck"}),
            "stratified": _nullable({"$ref": "#/$defs/StratifiedResult"}),
        },
        "required": [
            "schema_version",
            "experiment_name",
            "method",
            "analysis_settings",
            "control_variant",
            "comparisons",
            "guardrails_passed",
            "guardrails",
            "srm",
            "risk_flags",
            "recommendation",
            "bayesian_arms",
            "secondary_metrics",
            "aa_check",
            "stratified",
        ],
        "additionalProperties": False,
    }


def build_validate_output_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift analyze --validate-only`` JSON output payloads."""
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ablift.dev/schemas/v{SCHEMA_VERSION}/validate-output.json",
        "title": "ablift analyze --validate-only output",
        "description": (
            f"Output JSON contract for 'ablift analyze --validate-only' "
            f"(schema_version {SCHEMA_VERSION}). Runs input validation and data-quality checks "
            "without running statistical inference."
        ),
        "type": "object",
        "$defs": {
            "SrmResult": _srm_result_schema(),
            "ValidatedVariant": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "visitors": {"type": "integer", "minimum": 1},
                    "is_control": {"type": "boolean"},
                },
                "required": ["name", "visitors", "is_control"],
                "additionalProperties": False,
            },
        },
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            "valid": {"type": "boolean", "const": True},
            "experiment_name": {"type": "string"},
            "method": {
                "type": "string",
                "enum": ["bayesian", "sequential", "fixed", "group-sequential"],
            },
            "primary_metric": {
                "type": "string",
                "enum": ["conversion_rate", "arpu", "ratio", "quantile"],
            },
            "control_variant": {"type": "string"},
            "variants": {
                "type": "array",
                "minItems": 2,
                "items": {"$ref": "#/$defs/ValidatedVariant"},
            },
            "input_hash": {
                "type": "string",
                "minLength": 1,
                "description": (
                    "Deterministic SHA-256 hash ('sha256:<hex>') of the canonicalized "
                    "statistical payload, excluding look_id and input_interpretation."
                ),
            },
            "look_id": {
                "type": ["string", "null"],
                "minLength": 1,
                "description": (
                    "Caller-supplied identifier for this look (from --look-id or JSON look_id), "
                    "or null when omitted."
                ),
            },
            "run_at": {
                "type": ["string", "null"],
                "description": (
                    "UTC ISO-8601 timestamp (YYYY-MM-DDTHH:MM:SSZ) set by the CLI; null in "
                    "pure-Python validate_analysis_input() calls."
                ),
            },
            "config_source": {
                "type": ["string", "null"],
                "description": (
                    "Absolute path of the pyproject.toml whose [tool.ablift] table was applied, "
                    "or null when none was found or --no-config was given."
                ),
            },
            "srm": {"$ref": "#/$defs/SrmResult"},
            "cuped": _nullable(
                {
                    "type": "object",
                    "description": (
                        "CUPED diagnostics, including 'covariate_imbalanced' and "
                        "'covariate_leakage_suspected' (a covariate copies the outcome, listed "
                        "in 'covariates_equal_to_outcome', or the covariates explain at least "
                        "99% of its variance)."
                    ),
                }
            ),
            "arpu_tail_diagnostics": _nullable({"type": "object"}),
            "risk_flags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Data-quality and peeking risk flags detected before inference.",
            },
        },
        "required": [
            "schema_version",
            "valid",
            "experiment_name",
            "method",
            "primary_metric",
            "control_variant",
            "variants",
            "input_hash",
            "look_id",
            "run_at",
            "config_source",
            "srm",
            "cuped",
            "arpu_tail_diagnostics",
            "risk_flags",
        ],
        "additionalProperties": False,
    }


def _clustering_output_schema() -> dict[str, Any]:
    """The ``clustering`` block of ``duration`` and ``power`` output (null without ``--icc``)."""
    return _nullable(
        {
            "type": "object",
            "description": (
                "A cluster-randomized plan (--icc with --cluster-size), or null. Sample sizes "
                "elsewhere count members (users); variance is multiplied by design_effect."
            ),
            "properties": {
                "icc": {"type": "number", "minimum": 0, "maximum": 1},
                "cluster_size": {
                    "type": "number",
                    "minimum": 1,
                    "description": "Mean members per cluster (m).",
                },
                "cluster_size_cv": {
                    "type": "number",
                    "minimum": 0,
                    "description": "Coefficient of variation of cluster sizes (cv); 0 for equal sizes.",
                },
                "design_effect": {"type": "number", "minimum": 1},
                "design_effect_formula": {
                    "type": "string",
                    "enum": ["1 + (m - 1) * icc", "1 + ((1 + cv^2) * m - 1) * icc"],
                    "description": (
                        "Kish's equal-size form when cluster_size_cv is 0, else the unequal-size "
                        "form of Eldridge, Ashby and Kerry (2006)."
                    ),
                },
                "clusters_by_variant": _nullable(
                    {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "integer", "minimum": 1},
                        "description": (
                            "Whole clusters per variant at the mean size, ceil(n / cluster_size), "
                            "in variant order (control first); null when the sample size is."
                        ),
                    }
                ),
                "clusters_total": {"type": ["integer", "null"], "minimum": 2},
            },
            "required": [
                "icc",
                "cluster_size",
                "cluster_size_cv",
                "design_effect",
                "design_effect_formula",
                "clusters_by_variant",
                "clusters_total",
            ],
            "additionalProperties": False,
        }
    )


def build_duration_input_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift duration`` JSON/CSV input payloads."""
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ablift.dev/schemas/v{SCHEMA_VERSION}/duration-input.json",
        "title": "ablift duration input",
        "description": (
            f"Input contract for 'ablift duration --input' (JSON object or named CSV/XLSX "
            f"columns; schema_version {SCHEMA_VERSION}). CLI flags override input fields."
        ),
        "type": "object",
        "properties": {
            "metric": {
                "type": "string",
                "enum": ["conversion_rate", "arpu"],
                "default": "conversion_rate",
                "description": "Metric model to plan for.",
            },
            "method": {
                "type": "string",
                "enum": ["sequential", "fixed", "bayesian", "group-sequential"],
                "description": (
                    "Duration planning method. No default: set it here or pass --method."
                ),
            },
            "baseline_rate": {
                "type": "number",
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "description": "Baseline conversion rate (required for metric='conversion_rate').",
            },
            "baseline_mean": {
                "type": "number",
                "description": (
                    "Baseline ARPU mean (required for metric='arpu'). It may be 0 only with "
                    "absolute_mde and baseline_sd."
                ),
            },
            "baseline_sd": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": (
                    "Baseline ARPU standard deviation (for metric='arpu'; "
                    "mutually exclusive with baseline_cv)."
                ),
            },
            "baseline_cv": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": (
                    "Baseline ARPU coefficient of variation sd / |mean| (for metric='arpu'; "
                    "mutually exclusive with baseline_sd)."
                ),
            },
            "relative_mde": {
                "type": "number",
                "description": (
                    "Non-zero relative minimum detectable effect (e.g. 0.05 for +5%). Give "
                    "exactly one of relative_mde or absolute_mde."
                ),
            },
            "absolute_mde": {
                "type": "number",
                "description": (
                    "Non-zero absolute minimum detectable effect in metric units: a rate "
                    "difference for conversion_rate (0.002 = +0.2 pp), a difference in means "
                    "for arpu. Give exactly one of relative_mde or absolute_mde."
                ),
            },
            "daily_traffic": {
                "type": "integer",
                "minimum": 1,
                "description": "Total daily traffic across all variants.",
            },
            "n_variants": {
                "type": "integer",
                "minimum": 2,
                "default": 2,
                "description": "Number of variants including control.",
            },
            "expected_split": {
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "number", "exclusiveMinimum": 0},
                    },
                    {"type": "string", "minLength": 1},
                    {"type": "null"},
                ],
                "default": None,
                "description": (
                    "Expected traffic allocation weights in variant order (control first), "
                    "either as an array of positive numbers (e.g. [0.9, 0.1] or [90, 10]) or "
                    "comma-separated weights (e.g. '0.9,0.1' in CSV/XLSX). Must have length "
                    "n_variants; weights are normalized to sum to 1.0."
                ),
            },
            "cuped_r_squared": {
                "type": "number",
                "minimum": 0,
                "exclusiveMaximum": 1,
                "default": 0.0,
                "description": (
                    "Expected CUPED variance-reduction R^2 in [0, 1) (e.g. 0.3 for 30% variance "
                    "reduction); scales variance by (1 - R^2) when estimating duration."
                ),
            },
            "icc": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Intraclass correlation of the outcome within a randomized cluster (with "
                    "cluster_size); multiplies variance by the design effect."
                ),
            },
            "cluster_size": {
                "type": "number",
                "minimum": 1,
                "description": "Mean members per randomized cluster (with icc).",
            },
            "cluster_size_cv": {
                "type": "number",
                "minimum": 0,
                "default": 0.0,
                "description": (
                    "Coefficient of variation of cluster sizes (with icc and cluster_size)."
                ),
            },
            "alpha": {
                "type": "number",
                "minimum": 1e-10,
                "exclusiveMaximum": 1,
                "default": 0.05,
                "description": (
                    "Family-wise alpha (sequential, fixed and group-sequential methods only)."
                ),
            },
            "power": {
                "type": "number",
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "default": 0.8,
                "description": (
                    "Target statistical power (sequential, fixed and group-sequential methods "
                    "only)."
                ),
            },
            "sequential_tau": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": (
                    "mSPRT mixing parameter (sequential method only). Defaults to 10% of the "
                    "average planned rate or mean, the rule analyze uses."
                ),
            },
            "looks": {
                "type": "integer",
                "minimum": 1,
                "maximum": 50,
                "default": 5,
                "description": (
                    "Planned looks at equal fractions of the maximum sample size "
                    "(group-sequential method only)."
                ),
            },
            "spending": {
                "type": "string",
                "enum": ["obrien-fleming", "pocock"],
                "default": "obrien-fleming",
                "description": (
                    "Lan-DeMets alpha-spending function (group-sequential method only)."
                ),
            },
            "prob_threshold": {
                "type": "number",
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "default": 0.95,
                "description": "Bayesian P(win) threshold (bayesian method only).",
            },
            "max_expected_loss": {
                "type": "number",
                "minimum": 0,
                "description": (
                    "Bayesian absolute expected-loss threshold in metric units (bayesian "
                    "method only; not with max_relative_expected_loss; defaults to 0.001 for "
                    "unclustered conversion_rate when neither expected-loss field is set)."
                ),
            },
            "max_relative_expected_loss": {
                "type": "number",
                "minimum": 0,
                "description": (
                    "Bayesian expected-loss threshold as a fraction of |baseline| (bayesian "
                    "method only; not with max_expected_loss; defaults to 0.01 for arpu and "
                    "clustered ratio plans when neither expected-loss field is set)."
                ),
            },
            "assurance_target": {
                "type": "number",
                "exclusiveMinimum": 0,
                "exclusiveMaximum": 1,
                "default": 0.8,
                "description": (
                    "Bayesian probability of reaching a decision within max_days "
                    "(bayesian method only)."
                ),
            },
            "max_days": {
                "type": "integer",
                "minimum": 1,
                "maximum": 36500,
                "default": 60,
                "description": "Maximum search horizon in days, at most 36500 (bayesian method only).",
            },
        },
        "additionalProperties": False,
    }


_PLANNING_CONFIG_SOURCE = {
    "type": ["string", "null"],
    "description": (
        "Absolute path of the pyproject.toml whose [tool.ablift] table was loaded (it can set "
        "cuped_r_squared), or null when none was found or --no-config was given."
    ),
}


def build_duration_output_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift duration`` JSON output payloads."""
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ablift.dev/schemas/v{SCHEMA_VERSION}/duration-output.json",
        "title": "ablift duration output",
        "description": (
            f"Output JSON contract for 'ablift duration' (schema_version {SCHEMA_VERSION})."
        ),
        "type": "object",
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            "method": {
                "type": "string",
                "enum": ["sequential", "fixed", "bayesian", "group-sequential"],
            },
            "estimated_days": {
                "type": ["number", "null"],
                "exclusiveMinimum": 0,
                "description": (
                    "Estimated runtime in days, or null if Bayesian assurance target was not "
                    "reached within max_days."
                ),
            },
            "recommended_weeks": {
                "type": ["integer", "null"],
                "minimum": 1,
                "description": (
                    "estimated_days rounded up to whole weeks, at least 1, so every day of the "
                    "week is sampled equally often; null when estimated_days is null."
                ),
            },
            "recommended_days": {
                "type": ["integer", "null"],
                "minimum": 7,
                "description": "7 * recommended_weeks; null when estimated_days is null.",
            },
            "n_per_variant": {
                "type": ["integer", "null"],
                "minimum": 1,
                "description": (
                    "Required sample size for the control arm (equal to every arm under an "
                    "equal split), or null if Bayesian assurance target was not reached "
                    "within max_days."
                ),
            },
            "n_by_variant": _nullable(
                {
                    "type": "array",
                    "minItems": 2,
                    "items": {"type": "integer", "minimum": 1},
                    "description": (
                        "Required sample size for each variant in variant order (control first), "
                        "or null if Bayesian assurance target was not reached within max_days."
                    ),
                }
            ),
            "n_total": {
                "type": ["integer", "null"],
                "minimum": 2,
                "description": (
                    "Required total sample size across all variants (sum of n_by_variant), "
                    "or null if Bayesian assurance target was not reached within max_days."
                ),
            },
            "assumptions": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": ["conversion_rate", "arpu"]},
                    "relative_mde": {
                        "type": ["number", "null"],
                        "description": (
                            "The relative MDE given, or implied by absolute_mde; null at a "
                            "zero baseline_mean."
                        ),
                    },
                    "absolute_mde": {
                        "type": "number",
                        "description": "The absolute MDE, when given instead of relative_mde.",
                    },
                    "daily_total_traffic": {"type": "integer", "minimum": 1},
                    "n_variants": {"type": "integer", "minimum": 2},
                    "expected_split": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                    },
                    "cuped_r_squared": {
                        "type": "number",
                        "minimum": 0,
                        "exclusiveMaximum": 1,
                        "description": (
                            "Expected CUPED variance-reduction R^2 used to scale variance by "
                            "(1 - R^2); omitted when 0."
                        ),
                    },
                },
                "required": ["metric", "relative_mde", "daily_total_traffic", "n_variants"],
            },
            "diagnostics": {"type": "object"},
            "clustering": _clustering_output_schema(),
            "config_source": _PLANNING_CONFIG_SOURCE,
        },
        "required": [
            "schema_version",
            "method",
            "estimated_days",
            "recommended_weeks",
            "recommended_days",
            "n_per_variant",
            "n_by_variant",
            "n_total",
            "assumptions",
            "diagnostics",
            "clustering",
            "config_source",
        ],
        "additionalProperties": False,
    }


def build_power_output_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift power`` JSON output payloads."""
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ablift.dev/schemas/v{SCHEMA_VERSION}/power-output.json",
        "title": "ablift power output",
        "description": f"Output JSON contract for 'ablift power' (schema_version {SCHEMA_VERSION}).",
        "type": "object",
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            "solved_for": {
                "type": "string",
                "enum": ["power", "relative_mde", "absolute_mde"],
                "description": (
                    "Which quantity was computed from the others: 'absolute_mde' when the MDE "
                    "is solved at a zero baseline_mean, where no relative lift exists."
                ),
            },
            "method": {"type": "string", "enum": ["fixed", "sequential"]},
            "power": {"type": "number", "minimum": 0, "maximum": 1},
            "relative_mde": {
                "type": ["number", "null"],
                "description": (
                    "The relative lift, given, solved, or implied by absolute_mde (signed, so "
                    "negative for a decrease); null at a zero baseline_mean."
                ),
            },
            "absolute_mde": {
                "type": "number",
                "minimum": 0,
                "description": "Size of the difference in metric units (rate or mean).",
            },
            "n_per_variant": {
                "type": "integer",
                "minimum": 2,
                "description": (
                    "Control arm sample size (equal to every arm under an equal split)."
                ),
            },
            "n_by_variant": {
                "type": "array",
                "minItems": 2,
                "items": {"type": "integer", "minimum": 2},
                "description": "Sample size for each variant in variant order (control first).",
            },
            "n_total": {
                "type": "integer",
                "minimum": 4,
                "description": "Total sample size across all variants (sum of n_by_variant).",
            },
            "assumptions": {
                "type": "object",
                "properties": {
                    "metric": {"type": "string", "enum": ["conversion_rate", "arpu"]},
                    "n_per_variant": {"type": "integer", "minimum": 2},
                    "n_total": {"type": "integer", "minimum": 4},
                    "n_variants": {"type": "integer", "minimum": 2},
                    "expected_split": {
                        "type": "array",
                        "minItems": 2,
                        "items": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                    },
                    "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                    "alpha_per_comparison": {"type": "number"},
                    "cuped_r_squared": {
                        "type": "number",
                        "minimum": 0,
                        "exclusiveMaximum": 1,
                        "description": (
                            "Expected CUPED variance-reduction R^2 used to scale variance by "
                            "(1 - R^2); omitted when 0."
                        ),
                    },
                },
                "required": ["metric", "n_per_variant", "n_total", "n_variants", "alpha"],
            },
            "clustering": _clustering_output_schema(),
            "config_source": _PLANNING_CONFIG_SOURCE,
        },
        "required": [
            "schema_version",
            "solved_for",
            "method",
            "power",
            "relative_mde",
            "absolute_mde",
            "n_per_variant",
            "n_by_variant",
            "n_total",
            "assumptions",
            "clustering",
            "config_source",
        ],
        "additionalProperties": False,
    }


def build_srm_input_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift srm`` JSON input payloads."""
    count = {"type": "integer", "minimum": 0}
    weight = {"type": "number", "exclusiveMinimum": 0}
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ablift.dev/schemas/v{SCHEMA_VERSION}/srm-input.json",
        "title": "ablift srm input",
        "description": (
            "Input JSON contract for 'ablift srm' (INPUT, --input or '-' for stdin). "
            "--visitors and --expected-split on the command line take the same values."
        ),
        "type": "object",
        "properties": {
            "visitors": {
                "anyOf": [
                    {
                        "type": "array",
                        "minItems": 2,
                        "items": count,
                        "contains": {"type": "integer", "minimum": 1},
                    },
                    {
                        "type": "object",
                        "minProperties": 2,
                        "propertyNames": {"minLength": 1},
                        "additionalProperties": count,
                        "not": {"additionalProperties": {"const": 0}},
                    },
                ],
                "description": (
                    "Visitors per arm: counts in assignment order, or an object mapping arm "
                    "names to counts. At least one count must be above 0. Arm names are "
                    "stripped of surrounding whitespace; blank names, names containing control "
                    "characters, and names differing only by case or Unicode form are rejected."
                ),
            },
            "expected_split": {
                "anyOf": [
                    {"type": "array", "minItems": 2, "items": weight},
                    {
                        "type": "object",
                        "minProperties": 2,
                        "additionalProperties": weight,
                    },
                    {"type": "null"},
                ],
                "default": None,
                "description": (
                    "Expected traffic split weights, normalized to sum to 1: in arm order, or "
                    "mapped by arm name (which needs named visitors). Null or omitted means an "
                    "equal split; --expected-split overrides it."
                ),
            },
        },
        "required": ["visitors"],
        "if": {
            "properties": {"expected_split": {"type": "object"}},
            "required": ["expected_split"],
        },
        "then": {"properties": {"visitors": {"type": "object"}}},
        "additionalProperties": False,
    }


def build_srm_output_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift srm`` JSON output payloads."""
    srm = _srm_result_schema()
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ablift.dev/schemas/v{SCHEMA_VERSION}/srm-output.json",
        "title": "ablift srm output",
        "description": (
            f"Output JSON contract for 'ablift srm' (schema_version {SCHEMA_VERSION}): the same "
            "object as the 'srm' field of 'ablift analyze' output, plus schema_version."
        ),
        "type": "object",
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            **srm["properties"],
        },
        "required": ["schema_version", *srm["required"]],
        "additionalProperties": False,
    }


def build_doctor_output_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift doctor`` JSON output payloads."""
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ablift.dev/schemas/v{SCHEMA_VERSION}/doctor-output.json",
        "title": "ablift doctor output",
        "description": (
            f"Output JSON contract for 'ablift doctor' (schema_version {SCHEMA_VERSION})."
        ),
        "type": "object",
        "properties": {
            "schema_version": {"type": "string", "const": SCHEMA_VERSION},
            "ok": {"type": "boolean", "description": "True when every check passed."},
            "checks": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": (
                                "'python_version', or 'dependency_<package>' for each "
                                "runtime dependency."
                            ),
                        },
                        "passed": {"type": "boolean"},
                        "detail": {
                            "type": "string",
                            "description": "The installed version, or 'not installed'.",
                        },
                        "required": {
                            "type": "string",
                            "description": "The minimum version, such as '>=3.11'.",
                        },
                    },
                    "required": ["name", "passed", "detail", "required"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["schema_version", "ok", "checks"],
        "additionalProperties": False,
    }


def build_sequential_state_schema() -> dict[str, Any]:
    """Return the JSON Schema for the ``ablift analyze --state`` file."""
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ablift.dev/schemas/state/v{STATE_SCHEMA_VERSION}/sequential-state.json",
        "title": "ablift sequential state file",
        "description": (
            "The file 'ablift analyze --method sequential --state PATH' reads and rewrites: the "
            "experiment's configuration from its first look, and every look since. Versioned "
            f"by state_schema_version ({STATE_SCHEMA_VERSION!r}), separately from the output "
            "schema_version. "
            "Writing it leaves a hidden .<name>.lock file beside it."
        ),
        "type": "object",
        "properties": {
            "state_schema_version": {"type": "string", "const": STATE_SCHEMA_VERSION},
            "experiment_name": {"type": "string"},
            "primary_metric": {"type": "string", "enum": ["conversion_rate", "arpu", "ratio"]},
            "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
            "correction": {
                "type": "string",
                "enum": ["none", "bonferroni", "holm", "bh", "ebh"],
            },
            "control_variant": {"type": "string"},
            "cuped": {
                "type": "boolean",
                "description": (
                    "Whether the first look used CUPED covariates; switching CUPED on or off "
                    "at a later look is a mismatch."
                ),
            },
            "cuped_settings": {
                "type": "object",
                "description": (
                    "The CUPED adjustment of the first look; a later look that changes it is "
                    "a mismatch. Absent without CUPED."
                ),
                "properties": {
                    "covariates": _nullable({"type": "array", "items": {"type": "string"}}),
                    "n_covariates": {"type": "integer", "minimum": 1},
                    "folds": _nullable({"type": "integer", "minimum": 2}),
                    "seed": _nullable({"type": "integer"}),
                },
                "required": ["covariates", "n_covariates", "folds", "seed"],
                "additionalProperties": False,
            },
            "treatments": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "sequential_tau": {
                "type": "object",
                "minProperties": 1,
                "additionalProperties": {
                    "anyOf": [{"type": "number", "exclusiveMinimum": 0}, {"type": "null"}]
                },
                "description": (
                    "The mSPRT tau per treatment, fixed at the treatment's first look; later "
                    "looks reuse it, and an explicit --sequential-tau must match it. null "
                    "while the treatment's looks have had no signal to set the default from "
                    "(both means 0, a conversion tau at its 1e-6 floor, or sparse "
                    "conversions with an expected 2x2 cell count below 5): each look then "
                    "recomputes the default until one can be pinned."
                ),
            },
            "sequential_tau_explicit": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "Treatments whose sequential_tau was pinned from, or later passed as, an explicit "
                    "--sequential-tau rather than the data-dependent default; they are never "
                    "flagged stale_sequential_tau."
                ),
            },
            "created_at": {"type": "string", "description": "UTC time of the first look."},
            "looks": {"type": "array", "minItems": 1, "items": _sequential_look_schema()},
        },
        "required": [
            "state_schema_version",
            "experiment_name",
            "primary_metric",
            "alpha",
            "correction",
            "control_variant",
            "cuped",
            "treatments",
            "sequential_tau",
            "sequential_tau_explicit",
            "created_at",
            "looks",
        ],
        "additionalProperties": False,
    }


def build_group_sequential_state_schema() -> dict[str, Any]:
    """Return the JSON Schema for the ``ablift analyze --method group-sequential --state`` file."""
    sequential = build_sequential_state_schema()["properties"]
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": (
            f"https://ablift.dev/schemas/state/v{STATE_SCHEMA_VERSION}/group-sequential-state.json"
        ),
        "title": "ablift group-sequential state file",
        "description": (
            "The file 'ablift analyze --method group-sequential --state PATH' reads and "
            "rewrites: the experiment's configuration and plan from its first look, and every "
            f"look since. Versioned by state_schema_version ({STATE_SCHEMA_VERSION!r}), "
            "separately from the output schema_version. "
            "Writing it leaves a hidden .<name>.lock file beside it."
        ),
        "type": "object",
        "properties": {
            "state_schema_version": sequential["state_schema_version"],
            "method": {"type": "string", "const": "group-sequential"},
            "experiment_name": sequential["experiment_name"],
            "primary_metric": sequential["primary_metric"],
            "alpha": sequential["alpha"],
            "correction": {"type": "string", "enum": ["none", "bonferroni"]},
            "control_variant": sequential["control_variant"],
            "cuped": sequential["cuped"],
            "cuped_settings": sequential["cuped_settings"],
            "treatments": sequential["treatments"],
            "spending": {
                "type": "string",
                "enum": ["obrien-fleming", "pocock"],
                "description": "The Lan-DeMets alpha-spending function, fixed at the first look.",
            },
            "max_n_total": {
                "type": "integer",
                "minimum": 2,
                "description": (
                    "The planned maximum visitors across all arms, fixed at the first look. "
                    "The look that reaches it is the last."
                ),
            },
            "created_at": sequential["created_at"],
            # maxItems is group_sequential.MAX_LOOKS (not imported: it would load numpy).
            "looks": {
                "type": "array",
                "minItems": 1,
                "maxItems": 50,
                "items": _group_sequential_look_schema(),
            },
        },
        "required": [
            "state_schema_version",
            "method",
            "experiment_name",
            "primary_metric",
            "alpha",
            "correction",
            "control_variant",
            "cuped",
            "treatments",
            "spending",
            "max_n_total",
            "created_at",
            "looks",
        ],
        "additionalProperties": False,
    }


def build_bayesian_state_schema() -> dict[str, Any]:
    """Return the JSON Schema for the ``ablift analyze --method bayesian --state`` file."""
    sequential = build_sequential_state_schema()["properties"]
    look = {
        "type": "object",
        "properties": {
            "look_number": {"type": "integer", "minimum": 1},
            "timestamp": {"type": "string", "description": "UTC time the look was recorded."},
            "look_id": _nullable({"type": "string", "minLength": 1}),
            "input_hash": {
                "type": "string",
                "pattern": "^sha256:[0-9a-f]{64}$",
                "description": (
                    "The look's analysis_settings.input_hash. A run whose hash is already "
                    "recorded is a re-run, not a new look, and is not appended."
                ),
            },
            "visitors": {
                "type": "object",
                "additionalProperties": {"type": "integer", "minimum": 0},
                "description": "Visitors per variant at this look.",
            },
            "recommendation_action": _nullable({"type": "string"}),
            "forced": {
                "type": "boolean",
                "description": (
                    "Whether --force recorded this look past a visitor decrease; that look is "
                    "flagged 'state_mismatch', and later looks are compared with its counts. "
                    "Absent in files written before ablift recorded it (not forced)."
                ),
            },
            "mismatches": {
                "type": "array",
                "items": {"type": "string"},
                "description": "The visitor decreases --force recorded past; empty unless forced.",
            },
        },
        "required": [
            "look_number",
            "timestamp",
            "look_id",
            "input_hash",
            "visitors",
            "recommendation_action",
        ],
        "dependentRequired": {"forced": ["mismatches"], "mismatches": ["forced"]},
        # A look is forced exactly when it records a mismatch.
        "if": {"properties": {"forced": {"const": True}}, "required": ["forced"]},
        "then": {"properties": {"mismatches": {"minItems": 1}}},
        "else": {"properties": {"mismatches": {"maxItems": 0}}},
        "additionalProperties": False,
    }
    return {
        "$schema": JSON_SCHEMA_DRAFT,
        "$id": f"https://ablift.dev/schemas/state/v{STATE_SCHEMA_VERSION}/bayesian-state.json",
        "title": "ablift Bayesian state file",
        "description": (
            "The file 'ablift analyze --method bayesian --state PATH' reads and rewrites: one "
            "entry per distinct look at the experiment. A run is flagged "
            "'bayesian_repeated_looks' once it holds a look with another input_hash. A look "
            "with fewer visitors in an arm than an earlier look (since the last forced look) is "
            "rejected unless it re-runs a recorded payload or passes --force. Versioned "
            f"by state_schema_version ({STATE_SCHEMA_VERSION!r}), separately from the output "
            "schema_version. "
            "Writing it leaves a hidden .<name>.lock file beside it."
        ),
        "type": "object",
        "properties": {
            "state_schema_version": sequential["state_schema_version"],
            "method": {"type": "string", "const": "bayesian"},
            "experiment_name": sequential["experiment_name"],
            "primary_metric": {
                "type": "string",
                "description": (
                    "The experiment's primary_metric; a look with another one is rejected. "
                    "Absent in files written before ablift recorded it, which are not checked."
                ),
            },
            "control_variant": {
                "type": "string",
                "description": (
                    "The experiment's control arm; a look with another control is rejected. "
                    "Absent in files written before ablift recorded it, which are not checked."
                ),
            },
            "created_at": sequential["created_at"],
            "looks": {"type": "array", "minItems": 1, "items": look},
        },
        "required": ["state_schema_version", "method", "experiment_name", "created_at", "looks"],
        "additionalProperties": False,
    }


_SCHEMA_BUILDERS = {
    "analyze-input": build_analyze_input_schema,
    "analyze-output": build_analyze_output_schema,
    "validate-output": build_validate_output_schema,
    "duration-input": build_duration_input_schema,
    "duration-output": build_duration_output_schema,
    "power-output": build_power_output_schema,
    "srm-input": build_srm_input_schema,
    "srm-output": build_srm_output_schema,
    "did-output": build_did_output_schema,
    "did-validate-output": build_did_validate_output_schema,
    "doctor-output": build_doctor_output_schema,
    "sequential-state": build_sequential_state_schema,
    "group-sequential-state": build_group_sequential_state_schema,
    "bayesian-state": build_bayesian_state_schema,
}


def get_schema(name: str) -> dict[str, Any]:
    """Return a fresh copy of the named JSON Schema."""
    builder = _SCHEMA_BUILDERS.get(name)
    if builder is None:
        raise ValueError(f"Unknown schema {name!r}. Choose from: {', '.join(SCHEMA_NAMES)}.")
    return deepcopy(builder())


def get_all_schemas() -> dict[str, Any]:
    """Return all schemas bundled under ``schema_version``."""
    return {
        "schema_version": SCHEMA_VERSION,
        "schemas": {name: get_schema(name) for name in SCHEMA_NAMES},
    }

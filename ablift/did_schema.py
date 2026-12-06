"""JSON Schema for ``ablift did`` output. Kept free of numpy so ``ablift schema`` stays fast."""

from __future__ import annotations

from typing import Any

from .models import SCHEMA_VERSION


def _object(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _optional_number() -> dict[str, Any]:
    return {"type": ["number", "null"]}


def _p_value() -> dict[str, Any]:
    return {"type": ["number", "null"], "minimum": 0, "maximum": 1}


def _shared_properties() -> dict[str, Any]:
    """The properties ``did-output`` and ``did-validate-output`` have in common."""
    count = {"type": "integer", "minimum": 0}
    text = {"type": "string"}
    panel = _object(
        {
            "n_units": count,
            "n_periods": count,
            "n_observations": count,
            "n_ever_treated_units": count,
            "n_never_treated_units": count,
            "n_treated_observations": count,
            "first_period": text,
            "last_period": text,
            "treatment_start": {"type": ["string", "null"]},
            "negative_weight_share": {"type": "number", "minimum": 0},
        }
    )
    pre_trend = _object(
        {
            "status": {
                "type": "string",
                "enum": ["passed", "failed", "not_testable", "not_applicable"],
            },
            "n_pre_periods": {"type": ["integer", "null"], "minimum": 0},
            "p_value": _p_value(),
            "slope_difference": _optional_number(),
            "slope_p_value": _p_value(),
            "joint_p_value": _p_value(),
            "reason": {"type": ["string", "null"]},
        }
    )
    flags = [
        "pre_trend_violation",
        "pre_trend_untested",
        "few_clusters",
        "zero_variance",
        "negative_weights",
    ]
    return {
        "schema_version": {"type": "string", "const": SCHEMA_VERSION},
        "method": {"type": "string", "const": "did"},
        "design": {"type": "string", "enum": ["common_timing", "switchback"]},
        "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
        "panel": panel,
        "pre_trend": pre_trend,
        "risk_flags": {"type": "array", "items": {"type": "string", "enum": flags}},
    }


def _leave_one_out() -> dict[str, Any]:
    number = {"type": "number"}
    units = {"type": "array", "items": {"type": "string"}}
    refit = _object(
        {
            "unit": {"type": "string"},
            "estimate": number,
            "standard_error": {"type": "number", "minimum": 0},
            "df": {"type": "number", "exclusiveMinimum": 0},
            "p_value": _p_value(),
            "ci_low": _optional_number(),
            "ci_high": _optional_number(),
            "significant": {"type": "boolean"},
        }
    )
    return _object(
        {
            "n_refits": {"type": "integer", "minimum": 0},
            "skipped_units": units,
            "estimate_min": _optional_number(),
            "estimate_max": _optional_number(),
            "most_influential_unit": {"type": ["string", "null"]},
            "estimate_without_most_influential": _optional_number(),
            "sign_changes": {"type": "boolean"},
            "significance_changes": {"type": "boolean"},
            "overturning_units": units,
            "refits": {"type": "array", "items": refit},
        }
    )


def build_did_output_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift did`` JSON output payloads."""
    number = {"type": "number"}
    shared = _shared_properties()
    flags = [*shared["risk_flags"]["items"]["enum"], "influential_unit"]
    effect = _object(
        {
            "estimate": number,
            "standard_error": {"type": "number", "minimum": 0},
            "df": {"type": "number", "exclusiveMinimum": 0},
            "t_statistic": _optional_number(),
            "p_value": _p_value(),
            "ci_low": _optional_number(),
            "ci_high": _optional_number(),
            "significant": {"type": "boolean"},
            "treated_mean": number,
            "counterfactual_mean": number,
            "relative_lift": _optional_number(),
        }
    )
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://ablift.dev/schemas/v{SCHEMA_VERSION}/did-output.json",
        "title": "ablift did output",
        "description": (
            f"Output JSON contract for 'ablift did' (schema_version {SCHEMA_VERSION}): a "
            "difference-in-differences estimate on a balanced unit x period panel."
        ),
        **_object(
            {
                "schema_version": shared["schema_version"],
                "method": shared["method"],
                "design": shared["design"],
                "alpha": shared["alpha"],
                "standard_error_type": {"type": "string", "const": "cluster_robust_cr2"},
                "effect": effect,
                "panel": shared["panel"],
                "pre_trend": shared["pre_trend"],
                "leave_one_out": _leave_one_out(),
                "risk_flags": {"type": "array", "items": {"type": "string", "enum": flags}},
            }
        ),
    }


def build_did_validate_output_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift did --validate-only`` JSON output payloads."""
    shared = _shared_properties()
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://ablift.dev/schemas/v{SCHEMA_VERSION}/did-validate-output.json",
        "title": "ablift did --validate-only output",
        "description": (
            f"Output JSON contract for 'ablift did --validate-only' (schema_version "
            f"{SCHEMA_VERSION}): panel checks and pre-flight diagnostics, with no effect "
            "estimate. 'zero_variance' is raised here only when all units move identically "
            "over time; a full run can also raise it."
        ),
        **_object(
            {
                "schema_version": shared["schema_version"],
                "valid": {"type": "boolean", "const": True},
                "method": shared["method"],
                "design": shared["design"],
                "alpha": shared["alpha"],
                "panel": shared["panel"],
                "pre_trend": shared["pre_trend"],
                "risk_flags": shared["risk_flags"],
            }
        ),
    }

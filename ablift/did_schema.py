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


def build_did_output_schema() -> dict[str, Any]:
    """Return the JSON Schema for ``ablift did`` JSON output payloads."""
    number = {"type": "number"}
    optional = {"type": ["number", "null"]}
    p_value = {"type": ["number", "null"], "minimum": 0, "maximum": 1}
    count = {"type": "integer", "minimum": 0}
    text = {"type": "string"}
    effect = _object(
        {
            "estimate": number,
            "standard_error": {"type": "number", "minimum": 0},
            "df": {"type": "number", "exclusiveMinimum": 0},
            "t_statistic": optional,
            "p_value": p_value,
            "ci_low": optional,
            "ci_high": optional,
            "significant": {"type": "boolean"},
            "treated_mean": number,
            "counterfactual_mean": number,
            "relative_lift": optional,
        }
    )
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
            "p_value": p_value,
            "slope_difference": optional,
            "slope_p_value": p_value,
            "joint_p_value": p_value,
            "reason": {"type": ["string", "null"]},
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
                "schema_version": {"type": "string", "const": SCHEMA_VERSION},
                "method": {"type": "string", "const": "did"},
                "design": {"type": "string", "enum": ["common_timing", "switchback"]},
                "alpha": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
                "standard_error_type": {"type": "string", "const": "cluster_robust_cr2"},
                "effect": effect,
                "panel": panel,
                "pre_trend": pre_trend,
                "risk_flags": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": [
                            "pre_trend_violation",
                            "pre_trend_untested",
                            "few_clusters",
                            "zero_variance",
                            "negative_weights",
                        ],
                    },
                },
            }
        ),
    }

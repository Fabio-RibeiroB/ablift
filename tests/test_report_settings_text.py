"""The Markdown report states its settings in words, never as Python reprs (#189)."""

import re
from typing import Any

import numpy as np
import pytest

from ablift.engine import analyze, parse_payload
from ablift.reporting import build_markdown_report

# A Python dict or list repr: `{'key': ...}`, `[{...`, `['a', ...`, `{}`, or a quoted key.
_REPR = re.compile(r"\{'|\[\{|\['|\{\}|'\w+': ")


def _conversion(*rows: tuple[str, int, int]) -> list[dict[str, Any]]:
    return [
        {"name": name, "visitors": n, "conversions": x, "is_control": i == 0}
        for i, (name, n, x) in enumerate(rows)
    ]


def _arpu() -> list[dict[str, Any]]:
    return [
        {
            "name": "control",
            "visitors": 1000,
            "conversions": 100,
            "revenue_sum": 5000.0,
            "revenue_sum_squares": 400000.0,
            "is_control": True,
        },
        {
            "name": "v1",
            "visitors": 1000,
            "conversions": 110,
            "revenue_sum": 5600.0,
            "revenue_sum_squares": 450000.0,
            "is_control": False,
        },
    ]


def _cuped_arpu() -> list[dict[str, Any]]:
    rng = np.random.default_rng(11)
    arms = []
    for name, shift in (("control", 0.0), ("v1", 0.3)):
        x = rng.normal(10.0, 2.0, size=500)
        y = 1.2 * x + shift + rng.normal(0.0, 1.0, size=500)
        arms.append(
            {
                "name": name,
                "is_control": name == "control",
                "visitors": 500,
                "conversions": 500,
                "revenue_sum": float(y.sum()),
                "revenue_sum_squares": float((y * y).sum()),
                "covariate_sum": float(x.sum()),
                "covariate_sum_squares": float((x * x).sum()),
                "outcome_covariate_sum": float((y * x).sum()),
            }
        )
    return arms


def _ratio() -> list[dict[str, Any]]:
    rng = np.random.default_rng(5)
    arms = []
    for name, rate in (("control", 0.10), ("v1", 0.11)):
        x = rng.integers(1, 20, size=800).astype(float)
        y = rng.binomial(x.astype(int), rate).astype(float)
        arms.append(
            {
                "name": name,
                "is_control": name == "control",
                "visitors": 800,
                "numerator_sum": float(y.sum()),
                "numerator_sum_squares": float((y * y).sum()),
                "denominator_sum": float(x.sum()),
                "denominator_sum_squares": float((x * x).sum()),
                "numerator_denominator_sum": float((y * x).sum()),
            }
        )
    return arms


_CONV = _conversion(("control", 10000, 400), ("v1", 10000, 460))
_CONV3 = _conversion(("control", 10000, 400), ("v1", 10000, 460), ("v2", 10000, 410))
_GUARDRAILS = [
    {
        "name": "p95_latency_ms",
        "control": 420.0,
        "treatment": 430.0,
        "direction": "decrease",
        "max_relative_change": 0.05,
    }
]
_SECONDARY = [{"name": "rpv", "metric": "arpu", "variants": _arpu()}]

CASES: dict[str, dict[str, Any]] = {
    "bayesian_default": {"variants": _CONV},
    "bayesian_recommend": {"variants": _CONV, "decision_policy": {"enabled": True}},
    "bayesian_policy_off": {"variants": _CONV, "decision_policy": {"enabled": False}},
    "bayesian_legacy_thresholds": {
        "variants": _CONV3,
        "decision_thresholds": {"bayes_prob_beats_control": 0.9, "max_expected_loss": 0.002},
    },
    "bayesian_relative_loss": {
        "variants": _CONV,
        "decision_policy": {"enabled": True, "max_relative_expected_loss": 0.05},
    },
    "bayesian_custom_beta_rope": {
        "variants": _CONV,
        "priors": {"beta": {"alpha_prior": 2.0, "beta_prior": 48.0}},
        "rope": [-0.001, 0.001],
        "guardrails": _GUARDRAILS,
        "secondary_metrics": _SECONDARY,
    },
    "bayesian_arpu_default": {"primary_metric": "arpu", "variants": _arpu()},
    "bayesian_arpu_custom_nig": {
        "primary_metric": "arpu",
        "variants": _arpu(),
        "priors": {"nig": {"mu0": 5.0, "kappa0": 1.0, "alpha0": 2.0, "beta0": 50.0}},
        "decision_policy": {"enabled": True},
    },
    "bayesian_arpu_cuped": {
        "primary_metric": "arpu",
        "variants": _cuped_arpu(),
        "decision_policy": {"enabled": True},
    },
    "bayesian_ratio": {"primary_metric": "ratio", "variants": _ratio()},
    "fixed": {"method": "fixed", "variants": _CONV3, "decision_policy": {"enabled": True}},
    "sequential": {
        "method": "sequential",
        "variants": _CONV,
        "guardrails": _GUARDRAILS,
        "secondary_metrics": _SECONDARY,
    },
}


def _report(case: dict[str, Any]) -> str:
    payload: dict[str, Any] = {"experiment_name": "settings_text", "method": "bayesian", **case}
    if payload["method"] == "bayesian":
        payload.setdefault("samples", 4000)
        payload.setdefault("random_seed", 3)
    return build_markdown_report(analyze(parse_payload(payload)))


@pytest.mark.parametrize("name", sorted(CASES))
def test_report_has_no_python_reprs(name: str) -> None:
    report = _report(CASES[name])
    dumps = [line for line in report.splitlines() if _REPR.search(line)]
    assert dumps == [], f"{name}: Python repr in report: {dumps}"


def _line(report: str, prefix: str) -> str:
    matches = [line for line in report.splitlines() if line.startswith(prefix)]
    assert len(matches) == 1, f"expected one line starting {prefix!r}, got {matches}"
    return matches[0]


def test_default_beta_prior_sentence() -> None:
    report = _report(CASES["bayesian_default"])
    assert _line(report, "- Prior:") == (
        "- Prior: Beta(1, 1) on each arm's conversion rate (default)"
    )


def test_custom_beta_prior_sentence() -> None:
    report = _report(CASES["bayesian_custom_beta_rope"])
    assert _line(report, "- Prior:") == "- Prior: Beta(2, 48) on each arm's conversion rate"


def test_default_nig_prior_sentence() -> None:
    report = _report(CASES["bayesian_arpu_default"])
    line = _line(report, "- Prior:")
    assert line.startswith("- Prior: Normal-Inverse-Gamma(mu0=0, kappa0=")
    assert "on each arm's mean, beta0 scaled to the pooled sample variance (default)" in line


def test_custom_nig_prior_sentence() -> None:
    report = _report(CASES["bayesian_arpu_custom_nig"])
    assert _line(report, "- Prior:") == (
        "- Prior: Normal-Inverse-Gamma(mu0=5, kappa0=1, alpha0=2, beta0=50) on each arm's mean"
    )


def test_cuped_prior_names_the_adjusted_mean() -> None:
    report = _report(CASES["bayesian_arpu_cuped"])
    assert "on each arm's CUPED-adjusted mean" in _line(report, "- Prior:")


def test_ratio_prior_sentence() -> None:
    report = _report(CASES["bayesian_ratio"])
    assert _line(report, "- Prior:") == (
        "- Prior: none; posterior approximated by a normal on the delta-method ratio estimate"
    )


def test_policy_off_sentence() -> None:
    report = _report(CASES["bayesian_default"])
    assert _line(report, "- Decision policy:") == (
        "- Decision policy: off (add `--recommend` or set `decision_policy.enabled` to opt in)"
    )
    assert _report(CASES["bayesian_policy_off"]).count("- Decision policy: off") == 1


def test_policy_absolute_sentence() -> None:
    report = _report(CASES["bayesian_recommend"])
    assert _line(report, "- Decision policy:") == (
        "- Decision policy: ship when P(beats control) >= 0.95 "
        "and expected loss <= 0.001 (absolute, metric units)"
    )
    assert "Expected-loss threshold" not in report


def test_policy_relative_sentence() -> None:
    report = _report(CASES["bayesian_relative_loss"])
    line = _line(report, "- Decision policy:")
    assert line.startswith("- Decision policy: ship when P(beats control) >= 0.95 ")
    assert line.endswith("(5% of |control value|)")


def test_legacy_thresholds_name_their_source() -> None:
    report = _report(CASES["bayesian_legacy_thresholds"])
    assert _line(report, "- Decision policy:") == (
        "- Decision policy: ship when P(beats control) >= 0.9 "
        "and expected loss <= 0.002 (absolute, metric units), from `decision_thresholds`"
    )

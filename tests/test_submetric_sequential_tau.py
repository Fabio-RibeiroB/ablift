"""Per-metric ``sequential_tau`` for secondary metrics and statistical guardrails (issue #106).

A sub-metric takes its own ``sequential_tau`` (in its own unit) or the default for its own
data, never the primary metric's, and every sequential comparison reports the tau it used.
Conversion guardrails default to a tau that does not collapse at rare rates.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from click.testing import CliRunner

from ablift.cli import cli
from ablift.engine import (
    always_valid_ci_margin,
    analyze,
    msprt_statistic,
    parse_payload,
    sequential_conversion_se,
)
from ablift.reporting import build_markdown_report
from ablift.schemas import get_schema
from ablift.stats import default_guardrail_sequential_tau, default_sequential_tau

N = 10_000
# A tau tuned for an error rate rising by about 0.3 percentage points.
TUNED_TAU = 0.003


def _errors_guardrail(control: int = 3, treatment: int = 40, **extra) -> dict:
    """Issue #106 repro: errors go from 3/10,000 to 40/10,000, a 13x rise."""
    return {
        "name": "errors",
        "metric": "conversion_rate",
        "direction": "decrease",
        "max_relative_change": 0.5,
        "variants": [
            {"name": "control", "conversions": control},
            {"name": "treatment", "conversions": treatment},
        ],
        **extra,
    }


def _clicks_secondary(**extra) -> dict:
    return {
        "name": "clicks",
        "metric": "conversion_rate",
        "variants": [
            {"name": "control", "conversions": 400},
            {"name": "treatment", "conversions": 480},
        ],
        **extra,
    }


def _payload(method: str = "sequential", **extra) -> dict:
    return {
        "method": method,
        "primary_metric": "conversion_rate",
        "variants": [
            {"name": "control", "is_control": True, "visitors": N, "conversions": 500},
            {"name": "treatment", "visitors": N, "conversions": 510},
        ],
        **extra,
    }


def test_issue_106_repro_fails_with_the_rare_event_guardrail_default():
    (guardrail,) = analyze(parse_payload(_payload(guardrails=[_errors_guardrail()]))).guardrails
    assert not guardrail.passed, guardrail.reason
    comp = guardrail.comparison
    assert comp is not None and comp.e_value is not None and comp.e_value > 100
    avg = 0.5 * (3 + 40) / N
    assert comp.sequential_tau == pytest.approx(0.01 * math.sqrt(avg * (1 - avg)))
    # The old default, 10% of the average rate, let it pass (p = 0.25).
    se = sequential_conversion_se(3, N, 40, N)
    old_tau = default_sequential_tau("conversion_rate", 3 / N, 40 / N)
    assert 1 / msprt_statistic(37 / N, se, old_tau) == pytest.approx(0.25, abs=0.01)


def test_smaller_zero_control_rise_needs_a_tuned_per_guardrail_tau():
    """0 -> 15 errors in 10,000 still passes the default; a tau tuned for it catches it."""
    default = _payload(guardrails=[_errors_guardrail(0, 15)])
    (guardrail,) = analyze(parse_payload(default)).guardrails
    assert guardrail.passed, guardrail.reason
    tuned = _payload(guardrails=[_errors_guardrail(0, 15, sequential_tau=TUNED_TAU)])
    (guardrail,) = analyze(parse_payload(tuned)).guardrails
    assert not guardrail.passed, guardrail.reason
    assert guardrail.comparison is not None and guardrail.comparison.sequential_tau == TUNED_TAU


def test_secondary_metrics_keep_the_ten_percent_default_at_rare_rates():
    """The rare-event floor is for guardrails; a secondary metric's default is the primary's rule."""
    rare = {**_errors_guardrail(), "name": "errors_secondary"}
    for key in ("direction", "max_relative_change"):
        rare.pop(key)
    (sec,) = analyze(parse_payload(_payload(secondary_metrics=[rare]))).secondary_metrics
    expected = default_sequential_tau("conversion_rate", 3 / N, 40 / N)
    assert sec.comparisons[0].sequential_tau == pytest.approx(expected)


def test_issue_106_repro_fails_with_a_tuned_per_guardrail_tau():
    payload = _payload(guardrails=[_errors_guardrail(sequential_tau=TUNED_TAU)])
    result = analyze(parse_payload(payload))
    (guardrail,) = result.guardrails
    assert not guardrail.passed, guardrail.reason
    assert not result.guardrails_passed
    assert guardrail.reason.startswith("Statistically significant regression"), guardrail.reason
    comp = guardrail.comparison
    assert comp is not None and comp.sequential_tau == TUNED_TAU
    # The closed-form mSPRT at the given tau (one treatment, so no Bonferroni split).
    se = sequential_conversion_se(3, N, 40, N)
    diff = 37 / N
    assert comp.e_value == pytest.approx(msprt_statistic(diff, se, TUNED_TAU), rel=1e-12)
    # A guardrail is tested one-sided at alpha (issue #173): the two-sided sequence at 2 * alpha.
    margin = always_valid_ci_margin(se, TUNED_TAU, 0.10)
    assert comp.ci_low == pytest.approx(diff - margin, rel=1e-12)
    assert comp.ci_high == pytest.approx(diff + margin, rel=1e-12)


def test_secondary_metric_uses_its_own_tau():
    payload = _payload(
        secondary_metrics=[
            _clicks_secondary(),
            _clicks_secondary(name="clicks_tuned", sequential_tau=0.015),
        ]
    )
    default, tuned = (s.comparisons[0] for s in analyze(parse_payload(payload)).secondary_metrics)
    se = sequential_conversion_se(400, N, 480, N)
    assert tuned.sequential_tau == 0.015
    assert tuned.e_value == pytest.approx(msprt_statistic(80 / N, se, 0.015), rel=1e-12)
    expected_default = default_sequential_tau("conversion_rate", 400 / N, 480 / N)
    assert default.sequential_tau == pytest.approx(expected_default)
    assert default.e_value == pytest.approx(
        msprt_statistic(80 / N, se, expected_default), rel=1e-12
    )


def test_primary_tau_does_not_leak_into_sub_metrics_and_vice_versa():
    base = _payload(guardrails=[_errors_guardrail()], secondary_metrics=[_clicks_secondary()])
    plain = analyze(parse_payload(base))
    with_primary = analyze(parse_payload({**base, "sequential_tau": 0.5}))
    assert with_primary.comparisons[0].sequential_tau == 0.5
    assert plain.guardrails[0].comparison == with_primary.guardrails[0].comparison
    assert plain.secondary_metrics[0].comparisons == with_primary.secondary_metrics[0].comparisons

    with_sub = analyze(
        parse_payload(
            {
                **base,
                "guardrails": [_errors_guardrail(sequential_tau=TUNED_TAU)],
                "secondary_metrics": [_clicks_secondary(sequential_tau=0.015)],
            }
        )
    )
    assert with_sub.comparisons == plain.comparisons
    assert with_sub.analysis_settings.sequential_tau is None


def test_primary_comparison_reports_its_effective_tau():
    default = analyze(parse_payload(_payload())).comparisons[0]
    assert default.sequential_tau == pytest.approx(
        default_sequential_tau("conversion_rate", 500 / N, 510 / N)
    )
    explicit = analyze(parse_payload(_payload(sequential_tau=0.004))).comparisons[0]
    assert explicit.sequential_tau == 0.004


@pytest.mark.parametrize("method", ["bayesian", "fixed"])
def test_non_sequential_comparisons_report_no_tau(method):
    payload = _payload(
        method, guardrails=[_errors_guardrail()], secondary_metrics=[_clicks_secondary()]
    )
    result = analyze(parse_payload(payload))
    assert result.comparisons[0].sequential_tau is None
    assert result.guardrails[0].comparison is not None
    assert result.guardrails[0].comparison.sequential_tau is None
    assert result.secondary_metrics[0].comparisons[0].sequential_tau is None


BAD_TAUS = [0, 0.0, -0.01, math.nan, math.inf, -math.inf, True, "0.01"]


@pytest.mark.parametrize("bad", BAD_TAUS)
def test_bad_guardrail_tau_is_rejected(bad):
    payload = _payload(guardrails=[_errors_guardrail(sequential_tau=bad)])
    with pytest.raises(
        ValueError, match=r"Guardrail 'errors': sequential_tau must be positive and finite"
    ):
        analyze(parse_payload(payload))


@pytest.mark.parametrize("bad", BAD_TAUS)
def test_bad_secondary_tau_is_rejected(bad):
    payload = _payload(secondary_metrics=[_clicks_secondary(sequential_tau=bad)])
    with pytest.raises(
        ValueError, match=r"Secondary metric 'clicks': sequential_tau must be positive and finite"
    ):
        analyze(parse_payload(payload))


@pytest.mark.parametrize("bad", [math.nan, math.inf, 0.0, -1.0, True, "0.01"])
def test_bad_primary_tau_is_rejected(bad):
    with pytest.raises(ValueError, match=r"^sequential_tau must be positive and finite"):
        analyze(parse_payload(_payload(sequential_tau=bad)))


@pytest.mark.parametrize("method", ["bayesian", "fixed"])
@pytest.mark.parametrize(
    "extra",
    [
        {"guardrails": [_errors_guardrail(sequential_tau=TUNED_TAU)]},
        {"secondary_metrics": [_clicks_secondary(sequential_tau=0.015)]},
    ],
    ids=["guardrail", "secondary"],
)
def test_sub_metric_tau_is_rejected_for_other_methods(method, extra):
    with pytest.raises(ValueError, match="sequential_tau only applies when method is 'sequential'"):
        analyze(parse_payload(_payload(method, **extra)))


def test_threshold_guardrail_rejects_tau():
    guardrail = {"name": "latency", "control": 400.0, "treatment": 410.0, "sequential_tau": 5.0}
    with pytest.raises(ValueError, match="'sequential_tau' requires 'variants'"):
        analyze(parse_payload(_payload(guardrails=[guardrail])))


def test_explicit_null_tau_means_the_default():
    payload = _payload(
        guardrails=[_errors_guardrail(sequential_tau=None)],
        secondary_metrics=[_clicks_secondary(sequential_tau=None)],
    )
    plain = _payload(guardrails=[_errors_guardrail()], secondary_metrics=[_clicks_secondary()])
    assert analyze(parse_payload(payload)).to_dict() == analyze(parse_payload(plain)).to_dict()


def _cli_analyze(args: list[str], payload: dict | None = None):
    stdin = json.dumps(payload) if payload is not None else None
    return CliRunner().invoke(cli, ["analyze", *args, "--no-config"], input=stdin)


def test_cli_repro_flips_with_the_per_guardrail_tau():
    before = _cli_analyze(["-"], _payload(guardrails=[_errors_guardrail(0, 15)]))
    assert before.exit_code == 0, before.output
    assert json.loads(before.stdout)["guardrails_passed"] is True
    after = _cli_analyze(
        ["-"], _payload(guardrails=[_errors_guardrail(0, 15, sequential_tau=TUNED_TAU)])
    )
    assert after.exit_code == 0, after.output
    data = json.loads(after.stdout)
    assert data["guardrails_passed"] is False
    assert data["guardrails"][0]["comparison"]["sequential_tau"] == TUNED_TAU


def test_cli_sequential_tau_flag_applies_only_to_the_primary():
    payload = _payload(guardrails=[_errors_guardrail()])
    res = _cli_analyze(["-", "--sequential-tau", "0.5"], payload)
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["comparisons"][0]["sequential_tau"] == 0.5
    assert data["guardrails"][0]["comparison"]["sequential_tau"] == pytest.approx(
        default_guardrail_sequential_tau("conversion_rate", 3 / N, 40 / N)
    )


@pytest.mark.parametrize("method", ["fixed", "bayesian"])
def test_method_flag_override_drops_sub_metric_taus(tmp_path: Path, method):
    """`--method` overriding a sequential file drops its sequential-only settings, sub-metric
    taus included, rather than rejecting them."""
    src = tmp_path / "seq.json"
    payload = _payload(
        sequential_tau=0.01,
        guardrails=[_errors_guardrail(sequential_tau=TUNED_TAU)],
        secondary_metrics=[_clicks_secondary(sequential_tau=0.015)],
    )
    src.write_text(json.dumps(payload), encoding="utf-8")
    args = [str(src), "--method", method]
    if method == "bayesian":
        args += ["--samples", "2000"]
    res = _cli_analyze(args)
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert data["method"] == method
    assert data["guardrails"][0]["comparison"]["sequential_tau"] is None


def test_markdown_report_shows_the_tau_of_each_comparison():
    payload = _payload(
        guardrails=[_errors_guardrail(sequential_tau=TUNED_TAU)],
        secondary_metrics=[_clicks_secondary(sequential_tau=0.015)],
    )
    report = build_markdown_report(analyze(parse_payload(payload)))
    assert "- mSPRT tau (primary metric): `default" in report
    assert "  - mSPRT tau: 0.003" in report
    assert "  - mSPRT tau: 0.015" in report


def test_input_schema_documents_per_metric_tau():
    defs = get_schema("analyze-input")["$defs"]
    for name in ("StatisticalGuardrailInput", "SecondaryMetricInput"):
        prop = defs[name]["properties"]["sequential_tau"]
        assert prop["type"] == ["number", "null"]
        assert prop["exclusiveMinimum"] == 0
        assert "primary" in prop["description"]
    assert "sequential_tau" not in defs["ThresholdGuardrailInput"]["properties"]
    comparison = get_schema("analyze-output")["$defs"]["ComparisonResult"]["properties"]
    assert comparison["sequential_tau"]["type"] == ["number", "null"]

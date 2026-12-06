"""Opt-in false discovery rate control across secondary metrics (issue #174).

``secondary_correction: "bh"`` pools every (secondary metric, treatment) pair into one family:
Benjamini-Hochberg on the raw p-values for fixed runs, checked against statsmodels
``multipletests(method="fdr_bh")``, and e-BH on the mSPRT e-values for sequential runs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner
from statsmodels.stats.multitest import multipletests
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.engine import analyze, parse_payload, validate_input
from ablift.models import AnalysisResult, ComparisonResult
from ablift.reporting import build_markdown_report
from ablift.schemas import get_schema
from ablift.stats import e_value_threshold

ALPHA = 0.05
VISITORS = 20_000
ARMS = ["control", "b", "c"]
# Secondary conversions per arm (control first): strong, borderline, null and mixed effects.
SECONDARY = {
    "clicks": [2_000, 2_400, 2_010],
    "signups": [1_000, 1_102, 1_040],
    "shares": [400, 405, 395],
    "returns": [3_000, 3_020, 3_400],
}


def payload(method: str, secondary_correction: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "method": method,
        "alpha": ALPHA,
        "variants": [
            {
                "name": arm,
                "visitors": VISITORS,
                "conversions": 2_000,
                "is_control": arm == "control",
            }
            for arm in ARMS
        ],
        "secondary_metrics": [
            {
                "name": name,
                "metric": "conversion_rate",
                "variants": [
                    {"name": arm, "conversions": x} for arm, x in zip(ARMS, counts, strict=True)
                ],
            }
            for name, counts in SECONDARY.items()
        ],
    }
    if method == "bayesian":
        out["samples"] = 2_000
    if secondary_correction is not None:
        out["secondary_correction"] = secondary_correction
    return out


def run(body: dict[str, Any]) -> AnalysisResult:
    return analyze(parse_payload(body))


def family(result: AnalysisResult) -> list[ComparisonResult]:
    return [comp for sec in result.secondary_metrics for comp in sec.comparisons]


def raw(comps: list[ComparisonResult]) -> list[float]:
    out = []
    for comp in comps:
        assert comp.raw_p_value is not None
        out.append(comp.raw_p_value)
    return out


def test_fixed_bh_matches_statsmodels_across_the_whole_family() -> None:
    per_metric = run(payload("fixed"))
    pooled = run(payload("fixed", "bh"))
    comps = family(pooled)
    assert len(comps) == len(SECONDARY) * (len(ARMS) - 1)
    # raw_p_value is untouched by the correction.
    assert raw(comps) == raw(family(per_metric))
    reject, expected, _, _ = multipletests(raw(comps), alpha=ALPHA, method="fdr_bh")
    np.testing.assert_allclose([c.p_value for c in comps], expected, rtol=1e-12)
    assert [c.significant for c in comps] == [bool(r) for r in reject]
    # The fixture has both rejections and non-rejections, so the test discriminates.
    assert 0 < sum(reject) < len(comps)


def test_bh_only_touches_secondary_p_values_and_verdicts() -> None:
    per_metric = run(payload("fixed"))
    pooled = run(payload("fixed", "bh"))
    assert pooled.comparisons == per_metric.comparisons
    assert pooled.guardrails == per_metric.guardrails
    for before, after in zip(family(per_metric), family(pooled), strict=True):
        # Intervals keep each metric's own correction.
        assert (after.ci_low, after.ci_high) == (before.ci_low, before.ci_high)
        assert after.absolute_lift == before.absolute_lift


def test_a_lone_per_metric_finding_does_not_survive_the_family() -> None:
    per_metric = {
        (sec.name, c.treatment): c.significant
        for sec in run(payload("fixed")).secondary_metrics
        for c in sec.comparisons
    }
    pooled = {
        (sec.name, c.treatment): c.significant
        for sec in run(payload("fixed", "bh")).secondary_metrics
        for c in sec.comparisons
    }
    lost = {key for key, sig in per_metric.items() if sig and not pooled[key]}
    assert lost, "the fixture should have a borderline per-metric finding BH drops"


def test_sequential_bh_is_e_bh_across_the_whole_family() -> None:
    per_metric = run(payload("sequential"))
    pooled = run(payload("sequential", "bh"))
    comps = family(pooled)
    e_values = [c.e_value for c in comps]
    assert all(e is not None for e in e_values)
    es = [float(e) for e in e_values if e is not None]
    assert es == [c.e_value for c in family(per_metric)]
    # BH on the always-valid p-values min(1, 1/e) ...
    always_valid = [min(1.0, 1.0 / e) for e in es]
    assert raw(comps) == pytest.approx(always_valid, rel=1e-12)
    expected = multipletests(always_valid, alpha=ALPHA, method="fdr_bh")[1]
    np.testing.assert_allclose([c.p_value for c in comps], expected, rtol=1e-12)
    # ... decided on the e-values: reject the k* largest, k* = max{k : e_(k) >= m/(alpha k)}.
    m = len(es)
    ranked = sorted(es, reverse=True)
    k_star = max((k for k in range(1, m + 1) if ranked[k - 1] >= m / (ALPHA * k)), default=0)
    threshold = e_value_threshold(es, ALPHA, "bh")
    assert threshold == pytest.approx(m / (ALPHA * max(k_star, 1)), rel=1e-12)
    assert all(c.e_threshold == threshold for c in comps)
    assert [c.significant for c in comps] == [e >= threshold for e in es]
    assert sum(c.significant for c in comps) == k_star
    assert 0 < k_star < m


def test_settings_record_the_family_only_when_opted_in() -> None:
    assert "secondary_metrics" not in run(payload("fixed")).analysis_settings.multiple_comparisons
    explicit = run(payload("fixed", "per_metric"))
    assert "secondary_metrics" not in explicit.analysis_settings.multiple_comparisons
    pooled = run(payload("fixed", "bh"))
    assert pooled.analysis_settings.multiple_comparisons["secondary_metrics"] == {
        "correction": "bh",
        "error_rate": "fdr",
        "n_comparisons": 8,
    }


def test_default_and_explicit_per_metric_keep_the_input_hash() -> None:
    default = run(payload("fixed")).analysis_settings.input_hash
    assert run(payload("fixed", "per_metric")).analysis_settings.input_hash == default
    assert run(payload("fixed", "bh")).analysis_settings.input_hash != default


def test_output_and_input_validate_against_the_schemas() -> None:
    body = payload("sequential", "bh")
    assert validate_json_schema(body, get_schema("analyze-input")) == []
    out = json.loads(json.dumps(run(body).to_dict()))
    assert validate_json_schema(out, get_schema("analyze-output")) == []


def test_report_names_the_family() -> None:
    fixed = build_markdown_report(run(payload("fixed", "bh")))
    assert "Benjamini-Hochberg false discovery rate control at alpha `0.05` across all 8" in fixed
    assert "e-BH" not in fixed
    assert "e-BH on the e-values" in build_markdown_report(run(payload("sequential", "bh")))
    assert "Benjamini-Hochberg" not in build_markdown_report(run(payload("fixed")))


@pytest.mark.parametrize(
    ("method", "value", "message"),
    [
        ("bayesian", "bh", "only applies when method is 'sequential' or 'fixed'"),
        ("fixed", "holm", "secondary_correction must be one of: per_metric, bh"),
        ("fixed", "", "secondary_correction must be one of"),
        ("fixed", 1, "secondary_correction must be one of"),
    ],
)
def test_invalid_values_are_rejected(method: str, value: Any, message: str) -> None:
    body = payload(method)
    body["secondary_correction"] = value
    with pytest.raises(ValueError, match=message):
        validate_input(parse_payload(body))


def test_bayesian_accepts_per_metric() -> None:
    result = run(payload("bayesian", "per_metric"))
    assert "secondary_metrics" not in result.analysis_settings.multiple_comparisons


def test_cli_input_field_and_bayesian_exit_one(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    good.write_text(json.dumps(payload("fixed", "bh")))
    result = CliRunner().invoke(cli, ["analyze", "--no-config", str(good)])
    assert result.exit_code == 0, result.output
    mc = json.loads(result.output)["analysis_settings"]["multiple_comparisons"]
    assert mc["secondary_metrics"]["correction"] == "bh"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(payload("bayesian", "bh")))
    result = CliRunner().invoke(cli, ["analyze", "--no-config", str(bad)])
    assert result.exit_code == 1
    assert "secondary_correction 'bh'" in result.output


def test_project_config_applies_and_bayesian_runs_ignore_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[tool.ablift]\nsecondary_correction = "bh"\n')
    (tmp_path / "in.json").write_text(json.dumps(payload("fixed")))
    runner = CliRunner()
    fixed = runner.invoke(cli, ["analyze", "in.json"])
    assert fixed.exit_code == 0, fixed.output
    mc = json.loads(fixed.output)["analysis_settings"]["multiple_comparisons"]
    assert mc["secondary_metrics"]["correction"] == "bh"
    # A project default is not an explicit request, so a Bayesian run ignores it.
    bayesian = runner.invoke(
        cli, ["analyze", "in.json", "--method", "bayesian", "--samples", "2000"]
    )
    assert bayesian.exit_code == 0, bayesian.output


@pytest.mark.slow
@pytest.mark.parametrize("method", ["fixed", "sequential"])
def test_global_null_false_discovery_rate(method: str) -> None:
    """Ten independent null secondary metrics, one treatment: under the global null the FDR is
    the chance of any rejection. Per metric it is about 1 - 0.95^10 = 40%; pooled, <= alpha."""
    rng = np.random.default_rng(174)
    reps, k, n, rate = 400, 10, 5_000, 0.1
    any_per_metric = any_pooled = 0
    for _ in range(reps):
        body: dict[str, Any] = {
            "method": method,
            "alpha": ALPHA,
            "variants": [
                {"name": "control", "visitors": n, "conversions": 500, "is_control": True},
                {"name": "b", "visitors": n, "conversions": 500},
            ],
            "secondary_metrics": [
                {
                    "name": f"m{j}",
                    "metric": "conversion_rate",
                    "variants": [
                        {"name": arm, "conversions": int(rng.binomial(n, rate))}
                        for arm in ("control", "b")
                    ],
                }
                for j in range(k)
            ],
        }
        any_per_metric += any(c.significant for c in family(run(body)))
        any_pooled += any(c.significant for c in family(run(body | {"secondary_correction": "bh"})))
    slack = 3 * math.sqrt(ALPHA * (1 - ALPHA) / reps)
    assert any_pooled / reps <= ALPHA + slack
    if method == "fixed":
        # The problem the option fixes: per metric, a null experiment often has a mover.
        assert any_per_metric / reps > 0.25

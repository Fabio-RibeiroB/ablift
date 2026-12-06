"""Bayesian credible intervals follow ``alpha`` (issue #171)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner
from scipy import integrate, optimize, stats
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.engine import analyze, parse_payload
from ablift.reporting import build_markdown_report
from ablift.schemas import get_schema

ROOT = Path(__file__).resolve().parents[1]


def _conv_payload(alpha: float, *, ctrl=(20000, 1000), trt=(20000, 1100), **extra) -> dict:
    return {
        "experiment_name": "credible_level",
        "method": "bayesian",
        "primary_metric": "conversion_rate",
        "alpha": alpha,
        "samples": 200_000,
        "random_seed": 11,
        "variants": [
            {"name": "control", "visitors": ctrl[0], "conversions": ctrl[1], "is_control": True},
            {"name": "treatment", "visitors": trt[0], "conversions": trt[1], "is_control": False},
        ],
        **extra,
    }


def _beta_difference_quantile(q: float, ctrl: tuple[int, int], trt: tuple[int, int]) -> float:
    """Exact quantile of T - C for independent Beta(1 + x, 1 + n - x) posteriors (scipy)."""
    c = stats.beta(1 + ctrl[1], 1 + ctrl[0] - ctrl[1])
    t = stats.beta(1 + trt[1], 1 + trt[0] - trt[1])
    lo, hi = c.ppf(1e-12), c.ppf(1 - 1e-12)

    def cdf(d: float) -> float:
        return integrate.quad(lambda x: c.pdf(x) * t.cdf(x + d), lo, hi, limit=200)[0]

    return optimize.brentq(lambda d: cdf(d) - q, -0.2, 0.2, xtol=1e-10)


def test_cli_interval_follows_alpha_on_the_issue_example():
    rows = {}
    for alpha in (0.01, 0.05, 0.2):
        res = CliRunner().invoke(
            cli,
            [
                "analyze",
                str(ROOT / "examples" / "checkout_test.csv"),
                "--no-config",
                "--alpha",
                str(alpha),
            ],
        )
        assert res.exit_code == 0, res.output
        data = json.loads(res.stdout)
        assert data["method"] == "bayesian"
        assert validate_json_schema(data, get_schema("analyze-output")) == []
        mc = data["analysis_settings"]["multiple_comparisons"]
        assert mc["credible_level"] == pytest.approx(1 - alpha)
        rows[alpha] = next(c for c in data["comparisons"] if c["treatment"] == "new_checkout")
    # Same seed, same draws: a lower alpha gives a strictly wider interval.
    assert rows[0.01]["ci_low"] < rows[0.05]["ci_low"] < rows[0.2]["ci_low"]
    assert rows[0.01]["ci_high"] > rows[0.05]["ci_high"] > rows[0.2]["ci_high"]
    assert rows[0.01]["relative_ci_low"] < rows[0.05]["relative_ci_low"]
    assert rows[0.01]["relative_ci_high"] > rows[0.05]["relative_ci_high"]


def test_credible_level_reads_as_the_alpha_given():
    res = CliRunner().invoke(
        cli,
        ["analyze", str(ROOT / "examples" / "checkout_test.csv"), "--no-config", "--alpha", "0.07"],
    )
    assert res.exit_code == 0, res.output
    assert (
        json.loads(res.stdout)["analysis_settings"]["multiple_comparisons"]["credible_level"]
        == 0.93
    )
    assert "0.9299999" not in res.output


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.2])
def test_interval_matches_exact_beta_difference_quantiles(alpha: float):
    ctrl, trt = (20000, 1000), (20000, 1100)
    comp = analyze(parse_payload(_conv_payload(alpha, ctrl=ctrl, trt=trt))).comparisons[0]
    # Monte Carlo SE of the 99% endpoints with 200k draws is ~2.4e-5; allow 5e-5 (about 2 SE).
    assert comp.ci_low == pytest.approx(_beta_difference_quantile(alpha / 2, ctrl, trt), abs=5e-5)
    assert comp.ci_high == pytest.approx(
        _beta_difference_quantile(1 - alpha / 2, ctrl, trt), abs=5e-5
    )


@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_aa_check_agrees_with_the_interval(alpha: float):
    # The issue's example: P(beats) ~ 0.9875, so a 95% interval excludes 0 and a 99% one does
    # not. The A/A check flags at 1 - alpha/2, so it must fail exactly when the interval
    # excludes 0.
    result = analyze(parse_payload(_conv_payload(alpha)), aa_mode=True)
    comp = result.comparisons[0]
    assert result.aa_check is not None
    assert comp.ci_low is not None and comp.ci_high is not None
    excludes_zero = comp.ci_low > 0 or comp.ci_high < 0
    assert result.aa_check["passed"] is (not excludes_zero)
    assert excludes_zero is (alpha == 0.05)


@pytest.mark.parametrize("alpha", [0.01, 0.05])
def test_guardrail_never_passes_beside_an_interval_beyond_its_margin(alpha: float):
    payload = _conv_payload(
        alpha,
        guardrails=[
            {
                "name": "errors",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.0,
                "variants": [
                    {"name": "control", "visitors": 20000, "conversions": 1000},
                    {"name": "treatment", "visitors": 20000, "conversions": 1100},
                ],
            }
        ],
    )
    (guardrail,) = analyze(parse_payload(payload)).guardrails
    assert guardrail.comparison is not None and guardrail.comparison.ci_low is not None
    interval_regressed = guardrail.comparison.ci_low > 0.0
    # Interval beyond the margin implies P(regressed) >= 1 - alpha/2 > 1 - alpha.
    if interval_regressed:
        assert guardrail.passed is False
    assert interval_regressed is (alpha == 0.05)


def _arpu_payload(alpha: float) -> dict:
    # Control mean 2.33 with posterior sd ~1: about 1% of its draws are <= 0.
    n, mean, sd = 100, 2.33, 10.0
    arm = {
        "visitors": n,
        "revenue_sum": n * mean,
        "revenue_sum_squares": (n - 1) * sd**2 + n * mean**2,
    }
    return {
        "experiment_name": "relative_null",
        "method": "bayesian",
        "primary_metric": "arpu",
        "alpha": alpha,
        "samples": 200_000,
        "random_seed": 3,
        "variants": [
            {"name": "control", **arm, "is_control": True},
            {
                "name": "treatment",
                **arm,
                "revenue_sum": n * 3.0,
                "revenue_sum_squares": (n - 1) * sd**2 + n * 9.0,
                "is_control": False,
            },
        ],
    }


def test_relative_interval_is_nulled_at_the_same_level():
    # The control's 95% interval excludes 0 (1% of draws <= 0 < 2.5%), its 99% one does not
    # (1% > 0.5%), so the relative interval is defined only at alpha 0.05.
    loose = analyze(parse_payload(_arpu_payload(0.05))).comparisons[0]
    strict = analyze(parse_payload(_arpu_payload(0.01))).comparisons[0]
    assert loose.relative_ci_low is not None and loose.relative_ci_high is not None
    assert strict.relative_ci_low is None and strict.relative_ci_high is None


def test_stratified_contrast_and_interaction_flag_follow_alpha():
    def run(alpha: float):
        strata = [
            ("a", 10000, 500, 10000, 500),
            ("b", 10000, 500, 10000, 600),
        ]
        payload = {
            "experiment_name": "strat",
            "method": "bayesian",
            "primary_metric": "conversion_rate",
            "alpha": alpha,
            "samples": 100_000,
            "random_seed": 5,
            "strata": [
                {
                    "name": name,
                    "variants": [
                        {"name": "control", "visitors": nc, "conversions": xc, "is_control": True},
                        {"name": "treatment", "visitors": nt, "conversions": xt},
                    ],
                }
                for name, nc, xc, nt, xt in strata
            ],
        }
        return analyze(parse_payload(payload))

    loose, strict = run(0.05), run(0.01)
    (c_loose,) = loose.stratified.interactions[0].contrasts
    (c_strict,) = strict.stratified.interactions[0].contrasts
    assert c_strict.ci_low < c_loose.ci_low and c_strict.ci_high > c_loose.ci_high
    assert c_loose.ci_low > 0 and c_strict.ci_low < 0
    assert "subgroup_interaction_detected" in loose.risk_flags
    assert "subgroup_interaction_detected" not in strict.risk_flags
    report = build_markdown_report(strict)
    assert "99% Credible Interval" in report and "95% Credible Interval" not in report


def test_report_labels_state_the_level():
    report = build_markdown_report(analyze(parse_payload(_conv_payload(0.01))))
    assert "99% credible interval (absolute lift)" in report
    assert "99% range:" in report
    assert "95%" not in report
    default = build_markdown_report(analyze(parse_payload(_conv_payload(0.05))))
    assert "95% credible interval (absolute lift)" in default

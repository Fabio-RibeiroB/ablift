"""#261: analysis settings that exit with a message naming the real cause and the fix.

Each case once exited cleanly but blamed the wrong input or leaked a Python internal.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from ablift.cli import cli

ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = str(ROOT / "examples" / "checkout_test.csv")
ARPU = str(ROOT / "examples" / "arpu_bayesian.csv")


def _run(*args: str) -> Result:
    return CliRunner().invoke(cli, [*args, "--no-config"])


def _fails(result: Result, phrase: str, exit_code: int = 1) -> None:
    assert result.exit_code == exit_code, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert phrase in result.output, result.output
    assert "p must be in the range" not in result.output


@pytest.mark.parametrize(
    "args",
    [
        ("analyze", CHECKOUT, "--method", "fixed"),
        ("analyze", CHECKOUT, "--method", "sequential"),
        ("analyze", CHECKOUT, "--method", "bayesian"),
        (
            "duration",
            "--method",
            "fixed",
            "--baseline-rate",
            "0.05",
            "--relative-mde",
            "0.05",
            "--daily-traffic",
            "1000",
        ),
        (
            "power",
            "--method",
            "fixed",
            "--baseline-rate",
            "0.05",
            "--relative-mde",
            "0.05",
            "--n-per-variant",
            "1000",
        ),
    ],  # fmt: skip
)
@pytest.mark.parametrize("alpha", ["1e-17", "1e-11"])
def test_alpha_below_the_floor_names_the_normal_quantile(args, alpha):
    _fails(_run(*args, "--alpha", alpha), f"alpha {alpha} is below the supported minimum of 1e-10")


def test_did_alpha_below_the_floor_names_the_normal_quantile():
    result = CliRunner().invoke(
        cli,
        ["did", str(ROOT / "examples" / "geo_panel.csv"),
         "--columns", "unit=region,period=week,outcome=sales,treated=live", "--alpha", "1e-17"],
    )  # fmt: skip
    _fails(result, "alpha 1e-17 is below the supported minimum of 1e-10")


def test_alpha_at_the_floor_still_analyzes():
    assert _run("analyze", CHECKOUT, "--method", "fixed", "--alpha", "1e-10").exit_code == 0


@pytest.mark.parametrize(
    "plan",
    [
        (
            "--metric",
            "arpu",
            "--baseline-mean",
            "12.5",
            "--baseline-sd",
            "25",
            "--relative-mde",
            "0.05",
        ),
        ("--baseline-rate", "0.05", "--relative-mde", "0.05", "--expected-split", "0.3,0.7"),
    ],  # fmt: skip
)
def test_tiny_explicit_tau_blames_tau_not_the_effect(plan):
    result = _run("duration", "--method", "sequential", "--daily-traffic", "1000", *plan,
                  "--sequential-tau", "1e-12")  # fmt: skip
    _fails(result, "sequential_tau=1e-12 against an effect of")
    assert "Set --sequential-tau near the effect size" in result.output
    assert "Effect is too small" not in result.output


def _bayesian_state(tmp_path: Path) -> Path:
    state = tmp_path / "state.json"
    assert _run("analyze", CHECKOUT, "--method", "bayesian", "--state", str(state)).exit_code == 0
    return state


def test_bayesian_state_without_method_says_the_field_is_missing(tmp_path):
    state = _bayesian_state(tmp_path)
    data = json.loads(state.read_text())
    del data["method"]
    state.write_text(json.dumps(data))
    result = _run("analyze", CHECKOUT, "--method", "bayesian", "--state", str(state))
    _fails(result, 'it has no "method" field')
    assert "sequential" not in result.output


def test_sequential_state_under_bayesian_still_points_at_sequential(tmp_path):
    state = tmp_path / "seq.json"
    assert _run("analyze", CHECKOUT, "--method", "sequential", "--state", str(state)).exit_code == 0
    result = _run("analyze", CHECKOUT, "--method", "bayesian", "--state", str(state))
    _fails(result, "it records a sequential test; analyze it with --method sequential")


def test_bayesian_state_with_unknown_method_quotes_it(tmp_path):
    state = _bayesian_state(tmp_path)
    data = json.loads(state.read_text())
    data["method"] = "frequentist"
    state.write_text(json.dumps(data))
    result = _run("analyze", CHECKOUT, "--method", "bayesian", "--state", str(state))
    _fails(result, '"method" is \'frequentist\', not "bayesian"')


def test_variant_names_differing_by_whitespace_are_named(tmp_path):
    path = tmp_path / "dup.csv"
    path.write_text("variant,visitors,conversions\ncontrol,1000,50\ncontrol ,1000,60\n")
    for extra in ((), ("--columns", "variant=variant,visitors=visitors,conversions=conversions")):
        result = _run("analyze", str(path), "--method", "fixed", *extra)
        _fails(result, "Labels 'control', 'control ' in column 'variant' differ only by")
        assert "Row-level input" not in result.output


def test_stratum_labels_differing_by_whitespace_are_quoted_raw(tmp_path):
    path = tmp_path / "strata.csv"
    path.write_text(
        "variant,visitors,conversions,segment\n"
        "control,1000,50,mobile\ncontrol,1000,50, mobile\nv1,1000,55,mobile\n"
    )
    result = _run("analyze", str(path), "--method", "fixed", "--stratum-column", "segment")
    _fails(result, "Labels 'mobile', ' mobile' in column 'segment' differ only by")
    assert "Row-level input" not in result.output


def test_row_level_labels_with_stray_spaces_still_merge(tmp_path):
    path = tmp_path / "rows.csv"
    path.write_text("variant,converted\n" + "control,0\ncontrol ,1\nv1,1\nv1,0\n" * 10)
    result = _run("analyze", str(path), "--method", "fixed")
    assert result.exit_code == 0, result.output
    [comparison] = json.loads(result.stdout)["comparisons"]
    assert (comparison["control"], comparison["control_rate"]) == ("control", 0.5)


@pytest.mark.parametrize(
    ("flags", "named"),
    [
        (("--recommend",), "--recommend"),
        (("--prob-threshold", "0.9"), "--prob-threshold"),
        (
            ("--max-expected-loss", "0.01", "--max-relative-expected-loss", "0.01"),
            "--max-expected-loss, --max-relative-expected-loss",
        ),
    ],  # fmt: skip
)
def test_validate_only_rejects_recommendation_flags(flags, named):
    result = _run("analyze", CHECKOUT, "--method", "bayesian", "--validate-only", *flags)
    _fails(result, f"--validate-only cannot be combined with {named}", exit_code=2)


def test_validate_only_accepts_no_recommend():
    result = _run("analyze", CHECKOUT, "--method", "bayesian", "--validate-only", "--no-recommend")
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    ("args", "field"),
    [
        ((CHECKOUT, "--prior-beta", "1e308,1e308"), "priors.beta.alpha_prior 1e+308"),
        ((CHECKOUT, "--prior-beta", "1,1e16"), "priors.beta.beta_prior 1e+16"),
        ((ARPU, "--prior-nig", "2,1e30,2,50"), "priors.nig.kappa0 1e+30"),
        ((ARPU, "--prior-nig", "2,1,1e30,50"), "priors.nig.alpha0 1e+30"),
    ],
)
def test_absurd_prior_pseudo_counts_are_rejected(args, field):
    result = _run("analyze", *args, "--method", "bayesian")
    _fails(result, f"{field} exceeds the supported pseudo-count limit of 1e15")


def test_prior_pseudo_count_at_the_cap_still_analyzes():
    result = _run("analyze", CHECKOUT, "--method", "bayesian", "--prior-beta", "1e15,1e15")
    assert result.exit_code == 0, result.output

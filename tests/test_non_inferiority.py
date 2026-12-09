"""Non-inferiority margin on the primary metric of ``analyze --method fixed`` (issue #372).

The test is one-sided at alpha_per_comparison / 2: a treatment is non-inferior when the lower
bound of its reported (1 - alpha_per_comparison) relative interval lies above -margin.
"""

from __future__ import annotations

import json
import math
import os
from statistics import NormalDist

import numpy as np
import pytest
from click.testing import CliRunner, Result
from statsmodels.stats.proportion import confint_proportions_2indep
from statsmodels.stats.proportion import test_proportions_2indep as score_test
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.schemas import get_schema


def run(csv: str, *args: str) -> Result:
    return CliRunner().invoke(cli, ["analyze", "-", "--no-config", *args], input=csv)


def payload(result: Result) -> dict:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def two_arms(c: tuple[int, int], t: tuple[int, int]) -> str:
    return f"variant,visitors,conversions\ncontrol,{c[0]},{c[1]}\ntreatment,{t[0]},{t[1]}\n"


# Treatment conversions against 1,000 of 20,000 in the control: with a 10% margin at alpha 0.05
# the first three pass and the last three fail, the middle ones close to the boundary.
@pytest.mark.parametrize("treatment", [1000, 990, 983, 980, 960, 930])
@pytest.mark.parametrize("alpha", [0.05, 0.10])
def test_fixed_conversion_matches_the_statsmodels_score_test_of_the_rate_ratio(
    treatment: int, alpha: float
) -> None:
    n, control, margin = 20_000, 1000, 0.10
    data = payload(
        run(
            two_arms((n, control), (n, treatment)),
            "--method",
            "fixed",
            "--alpha",
            str(alpha),
            "--non-inferiority-margin",
            str(margin),
        )
    )
    (comp,) = data["comparisons"]
    # The deciding bound is the Koopman score interval's lower bound for the rate ratio.
    low, _ = confint_proportions_2indep(
        treatment, n, control, n, method="score", compare="ratio", alpha=alpha, correction=False
    )
    ni = comp["non_inferiority"]
    assert ni["margin"] == margin
    assert ni["deciding_bound"] == comp["relative_ci_low"]
    assert ni["deciding_bound"] == pytest.approx(low - 1.0, rel=1e-7, abs=1e-9)
    # One-sided score test of H0: p_t / p_c <= 1 - margin at alpha / 2.
    p = score_test(
        treatment,
        n,
        control,
        n,
        value=1.0 - margin,
        method="score",
        compare="ratio",
        alternative="larger",
        correction=False,
    ).pvalue
    assert ni["non_inferior"] == (p < alpha / 2)
    assert ni["null_reason"] is None


def arpu_arm(name: str, n: int, mean: float, sd: float, *, control: bool = False) -> dict:
    """An ARPU arm with these sample moments (sample variance sd**2, ddof 1)."""
    total = n * mean
    return {
        "name": name,
        "visitors": n,
        "conversions": n // 2,
        "revenue_sum": total,
        "revenue_sum_squares": sd * sd * (n - 1) + total * total / n,
        "is_control": control,
    }


def run_json(body: dict, *args: str) -> dict:
    result = CliRunner().invoke(cli, ["analyze", "-", "--no-config", *args], input=json.dumps(body))
    return payload(result)


@pytest.mark.parametrize("treatment_mean", [10.0, 9.85, 9.7, 9.6])
def test_fixed_arpu_matches_the_closed_form_one_sided_test_at_the_margin(
    treatment_mean: float,
) -> None:
    """Fieller's lower bound clears 1 - margin exactly when the one-sided test of
    H0: mu_t <= (1 - margin) mu_c rejects at alpha / 2 (z at these sample sizes)."""
    n, sd, margin, alpha = 20_000, 8.0, 0.03, 0.05
    body = {
        "method": "fixed",
        "primary_metric": "arpu",
        "alpha": alpha,
        "non_inferiority_margin": margin,
        "variants": [
            arpu_arm("control", n, 10.0, sd, control=True),
            arpu_arm("treatment", n, treatment_mean, sd),
        ],
    }
    (comp,) = run_json(body)["comparisons"]
    k = 1.0 - margin
    z = (treatment_mean - k * 10.0) / math.sqrt(sd * sd / n + k * k * sd * sd / n)
    critical = NormalDist().inv_cdf(1 - alpha / 2)
    assert abs(z - critical) > 0.05, "too close to the boundary to tell t from z"
    ni = comp["non_inferiority"]
    assert ni["deciding_bound"] == comp["relative_ci_low"]
    assert ni["non_inferior"] == (z > critical)


def three_arms() -> str:
    return "variant,visitors,conversions\ncontrol,20000,1000\nsame,20000,1000\nworse,20000,930\n"


@pytest.mark.parametrize(("correction", "per_comparison"), [("bonferroni", 0.025), ("none", 0.05)])
def test_bonferroni_and_none_set_the_level_of_the_deciding_bound(
    correction: str, per_comparison: float
) -> None:
    data = payload(
        run(
            three_arms(),
            "--method",
            "fixed",
            "--correction",
            correction,
            "--non-inferiority-margin",
            "0.08",
        )
    )
    assert data["analysis_settings"]["non_inferiority"] == {
        "margin": 0.08,
        "scale": "relative",
        "one_sided_alpha": pytest.approx(per_comparison / 2),
    }
    for comp in data["comparisons"]:
        conversions = 1000 if comp["treatment"] == "same" else 930
        low, _ = confint_proportions_2indep(
            conversions,
            20_000,
            1000,
            20_000,
            method="score",
            compare="ratio",
            alpha=per_comparison,
            correction=False,
        )
        ni = comp["non_inferiority"]
        assert ni["deciding_bound"] == pytest.approx(low - 1.0, rel=1e-7)
        assert ni["non_inferior"] == (low - 1.0 > -0.08)


def test_cuped_decides_on_the_adjusted_relative_interval() -> None:
    rng = np.random.default_rng(372)
    arms = []
    for name, lift in (("control", 1.0), ("treatment", 0.99)):
        x = rng.standard_normal(4000)
        y = (10.0 + 3.0 * (0.7 * x + 0.714 * rng.standard_normal(4000))) * lift
        arms.append(
            {
                "name": name,
                "visitors": 4000,
                "conversions": 4000,
                "revenue_sum": float(y.sum()),
                "revenue_sum_squares": float((y * y).sum()),
                "covariate_sum": float(x.sum()),
                "covariate_sum_squares": float((x * x).sum()),
                "outcome_covariate_sum": float((x * y).sum()),
                "is_control": name == "control",
            }
        )
    body = {"method": "fixed", "primary_metric": "arpu", "variants": arms}
    plain = run_json(body)["comparisons"][0]
    data = run_json({**body, "non_inferiority_margin": 0.02})
    (comp,) = data["comparisons"]
    assert data["analysis_settings"]["input_interpretation"]["cuped"] is not None
    ni = comp["non_inferiority"]
    # The margin changes no estimate; it only reads the CUPED-adjusted interval.
    assert comp["relative_ci_low"] == plain["relative_ci_low"]
    assert ni["deciding_bound"] == comp["relative_ci_low"]
    assert ni["non_inferior"] == (comp["relative_ci_low"] > -0.02)


def test_no_finite_relative_bound_gives_no_verdict() -> None:
    data = payload(
        run(
            two_arms((20_000, 0), (20_000, 3)),
            "--method",
            "fixed",
            "--non-inferiority-margin",
            "0.05",
        )
    )
    ni = data["comparisons"][0]["non_inferiority"]
    assert ni["deciding_bound"] is None
    assert ni["non_inferior"] is None
    assert "no finite relative interval" in ni["null_reason"]


def test_without_a_margin_nothing_changes() -> None:
    data = payload(run(three_arms(), "--method", "fixed"))
    assert data["analysis_settings"]["non_inferiority"] is None
    assert all(c["non_inferiority"] is None for c in data["comparisons"])


STRATIFIED = (
    "segment,variant,visitors,conversions\n"
    "mobile,control,2000,100\nmobile,treatment,2000,140\n"
    "desktop,control,2000,200\ndesktop,treatment,2000,205\n"
)


@pytest.mark.parametrize(
    ("csv", "args", "message"),
    [
        (three_arms(), ["--method", "sequential"], "only applies to --method fixed"),
        (three_arms(), ["--method", "bayesian"], "only applies to --method fixed"),
        (
            three_arms(),
            ["--method", "group-sequential", "--state", "gs.json", "--max-n-total", "90000"],
            "only applies to --method fixed",
        ),
        (STRATIFIED, ["--method", "fixed", "--stratum-column", "segment"], "--stratum-column"),
        (three_arms(), ["--method", "fixed", "--correction", "holm"], "--correction holm"),
        (three_arms(), ["--method", "fixed", "--correction", "bh"], "--correction bh"),
        (three_arms(), ["--method", "fixed", "--rope", "0.001"], "--rope or --relative-rope"),
        (three_arms(), ["--method", "fixed", "--relative-rope", "0.05"], "--relative-rope"),
    ],
)
def test_combinations_without_a_non_inferiority_test_are_usage_errors(
    csv: str, args: list[str], message: str
) -> None:
    with CliRunner().isolated_filesystem():
        result = run(csv, *args, "--non-inferiority-margin", "0.02")
        assert result.exit_code == 2, result.output
        assert message in result.stderr
        assert "Traceback" not in result.output
        assert not os.path.exists("gs.json")


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"method": "sequential"}, "only applies to --method fixed"),
        ({"method": "fixed", "correction": "holm"}, "--correction holm"),
        ({"method": "fixed", "relative_rope": [-0.01, 0.01]}, "--rope or --relative-rope"),
    ],
)
def test_json_input_with_a_flag_margin_is_rejected_the_same_way(body: dict, message: str) -> None:
    body = {
        **body,
        "variants": [arpu_arm("c", 100, 5.0, 2.0, control=True), arpu_arm("t", 100, 5.0, 2.0)],
    }
    result = CliRunner().invoke(
        cli,
        ["analyze", "-", "--no-config", "--non-inferiority-margin", "0.02"],
        input=json.dumps({**body, "primary_metric": "arpu"}),
    )
    assert result.exit_code == 2, result.output
    assert message in result.stderr


def test_a_margin_in_the_json_names_the_json_field() -> None:
    body = {
        "method": "bayesian",
        "primary_metric": "arpu",
        "non_inferiority_margin": 0.02,
        "variants": [arpu_arm("c", 100, 5.0, 2.0, control=True), arpu_arm("t", 100, 5.0, 2.0)],
    }
    result = CliRunner().invoke(cli, ["analyze", "-", "--no-config"], input=json.dumps(body))
    assert result.exit_code == 2, result.output
    assert "non_inferiority_margin only applies to method 'fixed'" in result.stderr


@pytest.mark.parametrize("margin", ["0", "-0.02", "1", "1.5", "nan", "inf"])
def test_a_margin_outside_0_and_1_is_a_value_error(margin: str) -> None:
    result = run(three_arms(), "--method", "fixed", f"--non-inferiority-margin={margin}")
    assert result.exit_code == 1, result.output
    assert "strictly between 0 and 1" in result.stderr


def test_the_engine_rejects_what_the_cli_rejects() -> None:
    from ablift.engine import analyze, parse_payload

    base = {
        "primary_metric": "arpu",
        "non_inferiority_margin": 0.02,
        "variants": [arpu_arm("c", 100, 5.0, 2.0, control=True), arpu_arm("t", 100, 5.0, 2.0)],
    }
    for extra, message in (
        ({"method": "sequential"}, "only applies to method 'fixed'"),
        ({"method": "fixed", "correction": "bh"}, "correction 'bh'"),
        ({"method": "fixed", "rope": [-0.1, 0.1]}, "rope or relative_rope"),
    ):
        with pytest.raises(ValueError, match=message):
            analyze(parse_payload({**base, **extra}))


# --- --recommend ---------------------------------------------------------------------------


def recommend(csv: str, margin: str = "0.10", *args: str) -> dict:
    return payload(
        run(csv, "--method", "fixed", "--recommend", "--non-inferiority-margin", margin, *args)
    )


def test_ships_the_non_inferior_arm_and_cites_its_deciding_bound() -> None:
    data = recommend(three_arms())
    same, worse = data["comparisons"]
    assert same["non_inferiority"]["non_inferior"] is True
    assert worse["non_inferiority"]["non_inferior"] is False
    rec = data["recommendation"]
    assert rec["action"] == "ship_same"
    assert rec["evidence"] == {
        "kind": "relative_ci_low",
        "value": same["non_inferiority"]["deciding_bound"],
    }
    assert "non-inferior" in rec["rationale"]
    # Not significant against 0: the plain fixed test would not ship it.
    assert same["significant"] is False
    plain = payload(run(three_arms(), "--method", "fixed", "--recommend"))
    assert plain["recommendation"]["action"] == "do_not_ship"


def test_ships_the_non_inferior_arm_with_the_largest_relative_lift() -> None:
    csv = "variant,visitors,conversions\ncontrol,20000,1000\na,20000,1010\nb,20000,1030\n"
    data = recommend(csv)
    assert [c["non_inferiority"]["non_inferior"] for c in data["comparisons"]] == [True, True]
    rec = data["recommendation"]
    assert rec["action"] == "ship_b"
    assert rec["evidence"]["value"] == data["comparisons"][1]["non_inferiority"]["deciding_bound"]


def test_superiority_is_claimed_only_when_the_test_against_0_is_significant() -> None:
    # Sparse: Fisher's exact test decides `significant` and no interval inverts it, so an
    # interval above 0 must not be read as beating the control (review of #398).
    data = recommend(two_arms((20, 1), (20, 6)))
    (comp,) = data["comparisons"]
    assert "sparse_conversions" in data["risk_flags"]
    assert comp["non_inferiority"]["deciding_bound"] > 0
    assert comp["significant"] is False
    rec = data["recommendation"]
    assert rec["action"] == "ship_treatment"
    assert "beats the control" not in rec["rationale"]
    # A large significant win still says so.
    win = recommend(two_arms((20_000, 1000), (20_000, 1200)))
    assert win["comparisons"][0]["significant"] is True
    assert "beats the control" in win["recommendation"]["rationale"]


def test_no_non_inferior_arm_does_not_ship_and_cites_the_closest_bound() -> None:
    csv = "variant,visitors,conversions\ncontrol,20000,1000\nworse,20000,930\nworst,20000,900\n"
    data = recommend(csv)
    rec = data["recommendation"]
    assert rec["action"] == "do_not_ship"
    bounds = [c["non_inferiority"]["deciding_bound"] for c in data["comparisons"]]
    assert rec["evidence"] == {"kind": "relative_ci_low", "value": max(bounds)}
    assert "-10.00%" in rec["rationale"]


def test_no_finite_bound_does_not_ship_on_a_rule() -> None:
    data = recommend(two_arms((20_000, 0), (20_000, 3)), "0.05")
    rec = data["recommendation"]
    assert rec["action"] == "do_not_ship"
    assert rec["evidence"] == {"kind": "rule", "value": None}


def test_srm_still_gates_before_non_inferiority() -> None:
    csv = "variant,visitors,conversions\ncontrol,20000,1000\nsame,23000,1150\n"
    rec = recommend(csv)["recommendation"]
    assert rec["action"] == "investigate_data_quality"
    assert rec["evidence"]["kind"] == "srm_p_value"


def test_a_failed_guardrail_excludes_its_arm_from_shipping() -> None:
    def arm(name: str, conversions: int, bounces: int) -> tuple[dict, dict]:
        return (
            {"name": name, "visitors": 20_000, "conversions": conversions},
            {"name": name, "visitors": 20_000, "conversions": bounces},
        )

    arms = [arm("control", 1000, 6000), arm("a", 1010, 6000), arm("b", 1030, 7000)]
    body = {
        "method": "fixed",
        "primary_metric": "conversion_rate",
        "non_inferiority_margin": 0.10,
        "decision_policy": {"enabled": True},
        "variants": [{**a, "is_control": a["name"] == "control"} for a, _ in arms],
        "guardrails": [
            {
                "name": "bounce_rate",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.02,
                "variants": [g for _, g in arms],
            }
        ],
    }
    data = run_json(body)
    rec = data["recommendation"]
    assert rec["action"] == "ship_a"
    assert "other_variant_guardrail_failure" in rec["risk_flags"]
    # The guardrail's own comparison is not the primary metric, so it has no verdict.
    assert data["guardrails"][0]["comparison"]["non_inferiority"] is None


# --- Contract: schema, config, report --------------------------------------------------------


@pytest.mark.parametrize(
    "csv",
    [
        three_arms(),
        "variant,visitors,conversions\ncontrol,20000,1000\nworse,20000,930\n",
        two_arms((20_000, 0), (20_000, 3)),
    ],
)
def test_output_matches_the_published_schema(csv: str) -> None:
    out = recommend(csv)
    assert validate_json_schema(out, get_schema("analyze-output")) == []


def test_the_schema_rejects_a_verdict_without_its_bound() -> None:
    out = recommend(three_arms())
    out["comparisons"][0]["non_inferiority"].pop("deciding_bound")
    assert validate_json_schema(out, get_schema("analyze-output")) != []


def test_input_schema_documents_the_margin() -> None:
    field = get_schema("analyze-input")["properties"]["non_inferiority_margin"]
    assert field["exclusiveMinimum"] == 0 and field["exclusiveMaximum"] == 1


def test_the_margin_can_come_from_tool_ablift() -> None:
    runner = CliRunner()
    with runner.isolated_filesystem():
        with open("pyproject.toml", "w", encoding="utf-8") as fh:
            fh.write('[tool.ablift]\nmethod = "fixed"\nnon_inferiority_margin = 0.1\n')
        result = runner.invoke(cli, ["analyze", "-", "--recommend"], input=three_arms())
        data = payload(result)
    assert data["analysis_settings"]["non_inferiority"]["margin"] == 0.1
    assert data["recommendation"]["action"] == "ship_same"


def test_a_tool_ablift_margin_with_another_method_is_rejected() -> None:
    runner = CliRunner()
    with runner.isolated_filesystem():
        with open("pyproject.toml", "w", encoding="utf-8") as fh:
            fh.write("[tool.ablift]\nnon_inferiority_margin = 0.1\n")
        result = runner.invoke(cli, ["analyze", "-", "--method", "sequential"], input=three_arms())
    assert result.exit_code == 2, result.output
    assert "non_inferiority_margin only applies to method 'fixed'" in result.stderr


def test_the_report_states_the_margin_and_each_verdict(tmp_path) -> None:
    report = tmp_path / "report.md"
    result = run(
        three_arms(),
        "--method",
        "fixed",
        "--recommend",
        "--non-inferiority-margin",
        "0.10",
        "--output",
        str(tmp_path / "out.json"),
        "--report",
        str(report),
    )
    assert result.exit_code == 0, result.output
    text = report.read_text(encoding="utf-8")
    assert "Non-inferiority margin (relative lift): `-10.00%`" in text
    assert "Non-inferiority: non-inferior (lower bound -9.30% > -10.00%)" in text
    assert "Non-inferiority: not shown (lower bound -15.81% <= -10.00%)" in text
    assert "`relative_ci_low` = -0.0930" in text

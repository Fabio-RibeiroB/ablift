"""Quantile metrics (issue #186): p50/p95 comparisons on row-level values, fixed-horizon only."""

from __future__ import annotations

import copy
import json
import math
import statistics
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.engine import analyze, compute_input_hash, parse_payload, validate_analysis_input
from ablift.models import ComparisonResult
from ablift.reporting import build_markdown_report
from ablift.schemas import get_schema
from ablift.stats import (
    QUANTILE_BRACKET_Z,
    _quantile_bracket,
    min_quantile_sample,
    quantile_and_variance,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _lognormal(seed: int, n: int, mu: float = 5.5, sigma: float = 0.6) -> list[float]:
    return np.random.default_rng(seed).lognormal(mu, sigma, n).tolist()


def _payload(**overrides) -> dict:
    """A fixed-horizon conversion test with one p95 latency guardrail."""
    payload = {
        "method": "fixed",
        "variants": [
            {"name": "control", "visitors": 2000, "conversions": 100, "is_control": True},
            {"name": "v1", "visitors": 2000, "conversions": 110},
        ],
        "guardrails": [
            {
                "name": "p95_latency_ms",
                "metric": "quantile",
                "quantile": 0.95,
                "direction": "decrease",
                "max_relative_change": 0.05,
                "variants": [
                    {"name": "control", "values": _lognormal(1, 2000)},
                    {"name": "v1", "values": _lognormal(2, 2000)},
                ],
            }
        ],
    }
    payload.update(overrides)
    return payload


def _ci(comp: ComparisonResult | None) -> tuple[float, float]:
    assert comp is not None and comp.ci_low is not None and comp.ci_high is not None
    return comp.ci_low, comp.ci_high


def _quantile_primary(control: list[float], treatment: list[float], q: float = 0.95) -> dict:
    return {
        "method": "fixed",
        "primary_metric": "quantile",
        "quantile": q,
        "variants": [
            {"name": "control", "values": control, "is_control": True},
            {"name": "v1", "values": treatment, "is_control": False},
        ],
    }


# --- The estimator --------------------------------------------------------------------------


def test_standard_error_by_hand() -> None:
    """Values 1..100 at the median: ranks 50 -/+ 1.96 * 5 = 40.2 and 59.8, rounded outwards to
    40 and 60, so the standard error is (60 - 40) / (2 * 1.96)."""
    q, var = quantile_and_variance(np.arange(1.0, 101.0), 0.5, label="x")
    assert q == 50.5
    assert _quantile_bracket(100, 0.5) == (40, 60)
    assert math.sqrt(var) == pytest.approx(20.0 / (2.0 * QUANTILE_BRACKET_Z), rel=1e-12)
    # Order does not matter.
    shuffled = np.random.default_rng(0).permutation(np.arange(1.0, 101.0))
    assert quantile_and_variance(shuffled, 0.5, label="x") == (q, var)


@pytest.mark.parametrize("p", [0.05, 0.5, 0.9, 0.95, 0.99, 0.999])
def test_min_quantile_sample_is_the_smallest_valid_size(p: float) -> None:
    n = min_quantile_sample(p)
    assert _quantile_bracket(n, p) is not None
    assert all(_quantile_bracket(k, p) is None for k in range(2, n))


def test_estimate_is_type_7_like_statistics_quantiles() -> None:
    """Reference: the standard library's 'inclusive' method is Hyndman-Fan type 7."""
    values = _lognormal(3, 999)
    cuts = statistics.quantiles(values, n=100, method="inclusive")
    for p, cut in ((0.5, cuts[49]), (0.9, cuts[89]), (0.95, cuts[94]), (0.99, cuts[98])):
        assert quantile_and_variance(values, p, label="x")[0] == pytest.approx(cut, rel=1e-12)


@pytest.mark.parametrize(("n", "p"), [(20_000, 0.5), (20_000, 0.95), (50_000, 0.99)])
def test_bracket_matches_scipy_binomial_quantile_interval(n: int, p: float) -> None:
    """Reference: the bracketing order statistics are the 95% distribution-free interval for
    the quantile, which scipy computes from the exact binomial distribution. The normal
    approximation to the binomial ranks may differ from scipy's by a rank, no more."""
    stats = pytest.importorskip("scipy.stats")
    values = np.sort(np.random.default_rng(n + int(p * 100)).lognormal(0.0, 1.0, n))
    q, var = quantile_and_variance(values, p, label="x")
    ci = stats.quantile_test(values, q=q, p=p).confidence_interval(0.95)
    bracket = _quantile_bracket(n, p)
    assert bracket is not None
    lo, hi = bracket
    ranks = np.arange(1, n + 1)
    assert abs(int(ranks[values == ci.low][0]) - lo) <= 1
    assert abs(int(ranks[values == ci.high][0]) - hi) <= 1
    width = 2.0 * QUANTILE_BRACKET_Z * math.sqrt(var)
    assert width == pytest.approx(ci.high - ci.low, rel=0.01)


@pytest.mark.parametrize(("n", "p"), [(20_000, 0.5), (20_000, 0.95), (50_000, 0.99)])
def test_difference_and_standard_error_match_statsmodels_quantile_regression(
    n: int, p: float
) -> None:
    """Reference: quantile regression on an intercept and a treatment dummy estimates the
    difference in quantiles, with a kernel (Hall-Sheather bandwidth) sandwich standard error.
    The difference agrees closely; the two density estimates agree to within ~20%."""
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(7 + n)
    control, treatment = rng.lognormal(0.0, 1.0, n), rng.lognormal(0.05, 1.0, n)
    result = analyze(parse_payload(_quantile_primary(control.tolist(), treatment.tolist(), p)))
    comp = result.comparisons[0]
    design = sm.add_constant(np.r_[np.zeros(n), np.ones(n)])
    fit = sm.QuantReg(np.r_[control, treatment], design).fit(q=p)
    assert comp.absolute_lift == pytest.approx(fit.params[1], rel=0.01)
    lo, hi = _ci(comp)
    se = (hi - lo) / (2.0 * NormalDist().inv_cdf(0.975))
    assert 0.8 < se / fit.bse[1] < 1.25


def test_interval_is_the_difference_plus_minus_z_standard_errors() -> None:
    control, treatment = _lognormal(4, 3000), _lognormal(5, 2500, mu=5.6)
    comp = analyze(parse_payload(_quantile_primary(control, treatment))).comparisons[0]
    qc, vc = quantile_and_variance(control, 0.95, label="c")
    qt, vt = quantile_and_variance(treatment, 0.95, label="t")
    se = math.sqrt(vc + vt)
    z = NormalDist().inv_cdf(0.975)
    assert comp.metric == "quantile" and comp.quantile == 0.95
    assert (comp.control_rate, comp.treatment_rate) == (qc, qt)
    assert _ci(comp) == (
        pytest.approx(qt - qc - z * se, rel=1e-12),
        pytest.approx(qt - qc + z * se, rel=1e-12),
    )
    assert comp.test_statistic == pytest.approx((qt - qc) / se, rel=1e-12)
    assert comp.relative_lift == pytest.approx((qt - qc) / qc, rel=1e-12)
    assert comp.p_value == comp.raw_p_value
    assert comp.p_value is not None and comp.significant == (comp.p_value <= 0.05)


def test_relative_interval_is_fieller_on_the_control_quantile() -> None:
    """The relative interval (#177) holds every ``r`` whose test of ``q_t - (1 + r) q_c = 0``
    does not reject. With ``k = 1 + r`` its ends are the roots of
    ``(q_c^2 - z^2 v_c) k^2 - 2 q_t q_c k + q_t^2 - z^2 v_t = 0``."""
    control, treatment = _lognormal(4, 3000), _lognormal(5, 2500, mu=5.6)
    comp = analyze(parse_payload(_quantile_primary(control, treatment))).comparisons[0]
    qc, vc = quantile_and_variance(control, 0.95, label="c")
    qt, vt = quantile_and_variance(treatment, 0.95, label="t")
    z2 = NormalDist().inv_cdf(0.975) ** 2
    roots = np.roots([qc**2 - z2 * vc, -2.0 * qt * qc, qt**2 - z2 * vt])
    low, high = sorted(float(k) - 1.0 for k in roots)
    assert (comp.relative_ci_low, comp.relative_ci_high) == (
        pytest.approx(low, rel=1e-9),
        pytest.approx(high, rel=1e-9),
    )
    assert comp.relative_lift is not None and low < comp.relative_lift < high


def test_bonferroni_widens_the_interval_but_not_the_standard_error() -> None:
    control = _lognormal(6, 2000)
    base = _quantile_primary(control, _lognormal(7, 2000))
    base["variants"].append({"name": "v2", "values": _lognormal(8, 2000), "is_control": False})
    one = analyze(parse_payload({**base, "correction": "none"})).comparisons[0]
    two = analyze(parse_payload(base)).comparisons[0]
    z1, z2 = NormalDist().inv_cdf(0.975), NormalDist().inv_cdf(1 - 0.025 / 2)
    width = [hi - lo for lo, hi in (_ci(one), _ci(two))]
    assert width[1] / width[0] == pytest.approx(z2 / z1)
    assert two.test_statistic == one.test_statistic


def test_results_do_not_depend_on_the_unit() -> None:
    control, treatment = _lognormal(9, 1500), _lognormal(10, 1500, mu=5.65)
    ms = analyze(parse_payload(_quantile_primary(control, treatment))).comparisons[0]
    seconds = analyze(
        parse_payload(_quantile_primary([v / 1000 for v in control], [v / 1000 for v in treatment]))
    ).comparisons[0]
    assert seconds.p_value == pytest.approx(ms.p_value, rel=1e-9)
    assert seconds.relative_lift == pytest.approx(ms.relative_lift, rel=1e-9)
    assert _ci(seconds)[0] * 1000 == pytest.approx(_ci(ms)[0], rel=1e-9)


def test_a_zero_control_quantile_has_no_relative_lift() -> None:
    control = np.linspace(-1.0, 1.0, 201).tolist()
    treatment = np.linspace(-0.9, 1.1, 201).tolist()
    comp = analyze(parse_payload(_quantile_primary(control, treatment, q=0.5))).comparisons[0]
    assert comp.control_rate == 0.0
    assert comp.relative_lift is None


# --- Statistical guardrails and secondary metrics -------------------------------------------


@pytest.mark.parametrize(("n", "passed"), [(80, True), (20_000, False)])
def test_a_p95_regression_fails_the_guardrail_only_when_measured_precisely(
    n: int, passed: bool
) -> None:
    """The issue's case: the same 10% p95 regression (treatment = 1.1 x control, value by
    value) passes on 80 users a side, where its interval is wide, and fails on 20,000, where
    the whole interval lies beyond the 5% allowance. A threshold guardrail fails both."""
    control = _lognormal(1, n)
    payload = _payload()
    payload["guardrails"][0]["variants"] = [
        {"name": "control", "values": control},
        {"name": "v1", "values": [1.1 * v for v in control]},
    ]
    result = analyze(parse_payload(payload))
    (guardrail,) = result.guardrails
    assert guardrail.mode == "statistical" and guardrail.passed is passed
    assert guardrail.relative_change == pytest.approx(0.1)
    assert guardrail.comparison is not None and guardrail.comparison.quantile == 0.95
    assert (_ci(guardrail.comparison)[0] > 0.05 * guardrail.control) is not passed
    assert ("guardrail_failure" in result.risk_flags) is not passed


def test_relative_margin_tests_the_contrast_of_the_quantiles() -> None:
    """A relative margin is tested on ``q_t - 1.05 q_c`` (issue #172), whose variance is the
    quantiles' own, ``SE_t^2 + 1.05^2 SE_c^2``, never a conversion rate's."""
    payload = _payload()
    guardrail = payload["guardrails"][0]
    (c_values, t_values) = (v["values"] for v in guardrail["variants"])
    q_c, var_c = quantile_and_variance(c_values, 0.95, label="c")
    q_t, var_t = quantile_and_variance(t_values, 0.95, label="t")
    estimate, se = q_t - 1.05 * q_c, math.sqrt(var_t + 1.05**2 * var_c)
    z = NormalDist().inv_cdf(0.95)
    (result,) = analyze(parse_payload(payload)).guardrails
    assert f"lower bound {estimate - z * se:.6g} " in result.reason
    assert "treatment - 1.05 x control" in result.reason


@pytest.mark.parametrize(("n", "outcome"), [(200, "inconclusive"), (50_000, "non_inferior")])
def test_non_inferiority_quantile_guardrail_needs_a_precise_p95(n: int, outcome: str) -> None:
    control = _lognormal(1, n)
    payload = _payload()
    guardrail = payload["guardrails"][0]
    guardrail["test"] = "non_inferiority"
    guardrail["variants"] = [
        {"name": "control", "values": control},
        {"name": "v1", "values": _lognormal(2, n)},
    ]
    (result,) = analyze(parse_payload(payload)).guardrails
    assert result.outcome == outcome
    assert result.passed is (outcome == "non_inferior")


def test_quantile_secondary_metric_and_markdown_report() -> None:
    payload = _payload(
        secondary_metrics=[
            {
                "name": "median_time_to_action_s",
                "metric": "quantile",
                "quantile": 0.5,
                "variants": [
                    {"name": "control", "values": _lognormal(11, 500, mu=2.0)},
                    {"name": "v1", "values": _lognormal(12, 500, mu=2.1)},
                ],
            }
        ]
    )
    result = analyze(parse_payload(payload))
    (secondary,) = result.secondary_metrics
    assert secondary.metric == "quantile"
    assert secondary.comparisons[0].quantile == 0.5
    report = build_markdown_report(result)
    assert "Control p50:" in report


def test_quantile_visitors_default_to_the_number_of_values() -> None:
    variants = parse_payload(_payload()).guardrails[0].variants
    assert variants is not None and [v.visitors for v in variants] == [2000, 2000]
    explicit = _payload()
    explicit["guardrails"][0]["variants"][0]["visitors"] = 1999
    with pytest.raises(ValueError, match="visitors is 1999 but there are 2000 values"):
        analyze(parse_payload(explicit))


def test_input_hash_tracks_quantile_settings() -> None:
    base = compute_input_hash(parse_payload(_payload()))
    other_level = _payload()
    other_level["guardrails"][0]["quantile"] = 0.9
    assert compute_input_hash(parse_payload(other_level)) != base
    other_values = _payload()
    other_values["guardrails"][0]["variants"][0]["values"][0] += 1.0
    assert compute_input_hash(parse_payload(other_values)) != base


# --- Input errors ---------------------------------------------------------------------------


def _guardrail_error(mutate) -> str:
    payload = _payload()
    mutate(payload["guardrails"][0], payload)
    with pytest.raises(ValueError) as exc:
        analyze(parse_payload(payload))
    return str(exc.value)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda g, p: g.pop("quantile"), "requires 'quantile'"),
        (lambda g, p: g.update(quantile=1.0), r"quantile must be a number in \(0, 1\)"),
        (lambda g, p: g.update(quantile=0), r"quantile must be a number in \(0, 1\)"),
        (lambda g, p: g.update(quantile=True), r"quantile must be a number in \(0, 1\)"),
        (lambda g, p: p.update(method="bayesian"), "method 'fixed' only, got 'bayesian'"),
        (lambda g, p: p.update(method="sequential"), "method 'fixed' only, got 'sequential'"),
        (lambda g, p: g["variants"][0].pop("values"), "requires a non-empty 'values' list"),
        (lambda g, p: g["variants"][0].update(values=[]), "requires a non-empty 'values' list"),
        (lambda g, p: g["variants"][0]["values"].append("1.5"), "must all be numbers"),
        (lambda g, p: g["variants"][0]["values"].append(True), "must all be numbers"),
        (lambda g, p: g["variants"][0]["values"].append(10**400), "too large for a float"),
        (lambda g, p: g["variants"][0]["values"].append(1e200), "beyond the supported magnitude"),
        (lambda g, p: g.update(metric="arpu"), "'values' only applies to metric 'quantile'"),
        (
            lambda g, p: g["variants"][0].update(values=_lognormal(1, 72)),
            r"\(control\): the 0.95 quantile needs at least 73 values per arm",
        ),
        (
            lambda g, p: g["variants"][1].update(values=_lognormal(3, 200, mu=4) + [400.0] * 1800),
            r"Guardrail 'p95_latency_ms' \(v1\): .* needs at least 7 distinct values around "
            r"it, but the \d+ values there take only 1 \(400.0\)",
        ),
    ],
)
def test_guardrail_input_errors(mutate, message: str) -> None:
    import re

    assert re.search(message, _guardrail_error(mutate))


def test_coarsely_rounded_values_are_rejected_not_overconfident() -> None:
    """Review finding: integer-ms latency over a million users puts the p95 bracket inside
    one or two distinct values, and the interval then rejects a true null about half the
    time. Such data is an input error; the same data at a finer resolution is accepted."""
    rng = np.random.default_rng(186)
    raw = rng.exponential(33.547724, 1_000_000)  # p95 = 100.5 ms, on a rounding boundary
    with pytest.raises(ValueError, match=r"needs at least 7 distinct values .* take only [12] "):
        quantile_and_variance(np.floor(raw), 0.95, label="x")
    q, var = quantile_and_variance(np.floor(raw * 100) / 100, 0.95, label="x")
    assert q == pytest.approx(100.5, rel=0.01) and var > 0


def test_values_too_small_to_square_are_rejected() -> None:
    """Review finding: an underflowing variance turned a p of 0.51 into 0."""
    tiny = [v * 1e-170 for v in _lognormal(1, 500)]
    with pytest.raises(ValueError, match="too small to square without losing precision"):
        quantile_and_variance(tiny, 0.5, label="x")


def test_quantile_level_is_rejected_where_it_does_not_apply() -> None:
    payload = _payload()
    payload["quantile"] = 0.95
    with pytest.raises(ValueError, match="'quantile' only applies to metric 'quantile'"):
        analyze(parse_payload(payload))
    threshold = _payload(
        guardrails=[{"name": "p95", "control": 1.0, "treatment": 1.0, "quantile": 0.95}]
    )
    with pytest.raises(ValueError, match="'quantile' requires 'variants'"):
        analyze(parse_payload(threshold))
    values_on_primary = _payload()
    values_on_primary["variants"][0]["values"] = [1.0, 2.0]
    with pytest.raises(ValueError, match="'values' only applies to primary_metric 'quantile'"):
        analyze(parse_payload(values_on_primary))


def test_quantile_primary_rejects_strata_and_cuped() -> None:
    payload = _quantile_primary(_lognormal(1, 100), _lognormal(2, 100))
    cuped = copy.deepcopy(payload)
    for v in cuped["variants"]:
        v.update(covariate_sum=1.0, covariate_sum_squares=1.0, outcome_covariate_sum=1.0)
    with pytest.raises(ValueError, match="CUPED covariate fields do not apply"):
        analyze(parse_payload(cuped))


def test_validate_only_reports_too_few_values() -> None:
    payload = _quantile_primary(_lognormal(1, 50), _lognormal(2, 500))
    with pytest.raises(ValueError, match=r"Primary metric \(control\): .* at least 73 values"):
        validate_analysis_input(parse_payload(payload))


# --- CLI and schemas ------------------------------------------------------------------------


def _cli(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(cli, ["analyze", *args, "--no-config"])
    return result.exit_code, result.output


def test_cli_row_level_quantile_primary_metric() -> None:
    code, out = _cli(
        str(EXAMPLES / "latency_rows.csv"),
        "--method",
        "fixed",
        "--primary-metric",
        "quantile",
        "--quantile",
        "0.95",
    )
    assert code == 0, out
    result = json.loads(out)
    comp = result["comparisons"][0]
    assert (comp["metric"], comp["quantile"]) == ("quantile", 0.95)
    assert comp["significant"] is True
    assert result["analysis_settings"]["primary_metric"] == "quantile"
    assert "arpu_tail_diagnostics" not in result["analysis_settings"]["input_interpretation"]
    assert not validate_json_schema(result, get_schema("analyze-output"))


@pytest.mark.parametrize(
    ("extra", "code", "message"),
    [
        (["--quantile", "1.5"], 2, "--quantile must be strictly between 0 and 1"),
        (["--quantile", "0.95", "--winsorize", "0.99"], 2, "only supported for row-level ARPU"),
        ([], 1, r"requires 'quantile' \(--quantile on the command line\)"),
    ],
)
def test_cli_quantile_errors(extra: list[str], code: int, message: str) -> None:
    import re

    exit_code, out = _cli(
        str(EXAMPLES / "latency_rows.csv"),
        "--method",
        "fixed",
        "--primary-metric",
        "quantile",
        *extra,
    )
    assert exit_code == code, out
    assert re.search(message, out), out


@pytest.mark.parametrize(
    ("header", "option"),
    [
        ("variant,latency_ms,pre_latency", ["--covariate-column", "pre_latency"]),
        ("variant,latency_ms,platform", ["--stratum-column", "platform"]),
    ],
)
def test_cli_rejects_covariates_and_strata(tmp_path: Path, header: str, option: list) -> None:
    rng = np.random.default_rng(0)
    rows = [header] + [
        f"{arm},{rng.lognormal(5, 0.5):.2f},{i % 2 + rng.lognormal(5, 0.5):.2f}"
        for arm in ("control", "treatment")
        for i in range(200)
    ]
    if "platform" in header:
        rows = [header] + [f"{r.rsplit(',', 1)[0]},p{i % 2}" for i, r in enumerate(rows[1:])]
    path = tmp_path / "rows.csv"
    path.write_text("\n".join(rows) + "\n")
    code, out = _cli(
        str(path), "--method", "fixed", "--primary-metric", "quantile", "--quantile", "0.5", *option
    )
    assert code == 2 and "--primary-metric quantile cannot be combined" in out, out


def test_cli_rejects_aggregated_table_and_default_method() -> None:
    code, out = _cli(
        str(EXAMPLES / "checkout_test.csv"),
        "--method",
        "fixed",
        "--primary-metric",
        "quantile",
        "--quantile",
        "0.5",
    )
    assert code == 1 and "needs row-level input" in out
    code, out = _cli(
        str(EXAMPLES / "latency_rows.csv"), "--primary-metric", "quantile", "--quantile", "0.5"
    )
    assert code == 1 and "method 'fixed' only, got 'bayesian'" in out


def test_cli_rejects_group_sequential(tmp_path: Path) -> None:
    code, out = _cli(
        str(EXAMPLES / "latency_rows.csv"),
        "--method",
        "group-sequential",
        "--state",
        str(tmp_path / "state.json"),
        "--max-n-total",
        "6000",
        "--primary-metric",
        "quantile",
        "--quantile",
        "0.95",
    )
    assert code == 1 and "method 'fixed' only, got 'group-sequential'" in out, out
    assert not (tmp_path / "state.json").exists()


def test_guardrail_example_matches_the_schemas() -> None:
    payload = json.loads((EXAMPLES / "latency_guardrail.json").read_text())
    assert not validate_json_schema(payload, get_schema("analyze-input"))
    code, out = _cli(str(EXAMPLES / "latency_guardrail.json"))
    assert code == 0, out
    result = json.loads(out)
    assert not validate_json_schema(result, get_schema("analyze-output"))
    assert result["guardrails"][0]["comparison"]["quantile"] == 0.95
    primary = _quantile_primary(_lognormal(1, 100), _lognormal(2, 100))
    assert not validate_json_schema(primary, get_schema("analyze-input"))


# --- Coverage -------------------------------------------------------------------------------

_Z = NormalDist().inv_cdf


def _lognormal_q(mu: float, sigma: float, p: float) -> float:
    return math.exp(mu + sigma * _Z(p))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "p", "n_c", "n_t", "draw_c", "draw_t", "true_diff"),
    [
        (
            "lognormal median, null",
            0.5,
            2000,
            2000,
            lambda r, n: r.lognormal(0.0, 1.0, n),
            lambda r, n: r.lognormal(0.0, 1.0, n),
            0.0,
        ),
        (
            "lognormal p95, 10% slower",
            0.95,
            2000,
            2000,
            lambda r, n: r.lognormal(0.0, 1.0, n),
            lambda r, n: 1.1 * r.lognormal(0.0, 1.0, n),
            0.1 * _lognormal_q(0.0, 1.0, 0.95),
        ),
        (
            "heavy lognormal p95, null",
            0.95,
            5000,
            5000,
            lambda r, n: r.lognormal(0.0, 2.0, n),
            lambda r, n: r.lognormal(0.0, 2.0, n),
            0.0,
        ),
        (
            "exponential p90, unequal arms, shifted",
            0.9,
            2000,
            3000,
            lambda r, n: r.exponential(1.0, n),
            lambda r, n: 0.3 + r.exponential(1.0, n),
            0.3,
        ),
        (
            "Pareto(1.5) p99, null",
            0.99,
            10_000,
            10_000,
            lambda r, n: r.pareto(1.5, n),
            lambda r, n: r.pareto(1.5, n),
            0.0,
        ),
        (
            "different shapes p95",
            0.95,
            3000,
            3000,
            lambda r, n: r.lognormal(0.0, 1.0, n),
            lambda r, n: r.lognormal(0.1, 1.3, n),
            _lognormal_q(0.1, 1.3, 0.95) - _lognormal_q(0.0, 1.0, 0.95),
        ),
    ],
)
def test_interval_coverage_is_near_nominal_on_skewed_data(
    name: str, p: float, n_c: int, n_t: int, draw_c, draw_t, true_diff: float
) -> None:
    """The 95% interval for the difference in quantiles covers the true difference close to
    95% of the time on skewed data. 4,000 replications give a Monte Carlo standard error of
    0.35 percentage points; the order-statistic standard error is slightly conservative at
    these sizes, so the band allows up to 97.5%."""
    reps = 4000
    rng = np.random.default_rng(186)
    z = _Z(0.975)
    hits = 0
    for _ in range(reps):
        qc, vc = quantile_and_variance(draw_c(rng, n_c), p, label="c")
        qt, vt = quantile_and_variance(draw_t(rng, n_t), p, label="t")
        hits += abs(qt - qc - true_diff) <= z * math.sqrt(vc + vt)
    coverage = hits / reps
    assert 0.935 <= coverage <= 0.975, (name, coverage)


def test_inputs_without_quantiles_keep_their_input_hash() -> None:
    """The new fields are left out of the hash when unset, so the hashes of existing inputs,
    sub-metrics and strata included, are the ones earlier releases computed."""
    result = CliRunner().invoke(cli, ["example-input"])
    example = json.loads(result.stdout)
    stratified = {
        "method": "fixed",
        "strata": [
            {
                "name": name,
                "variants": [
                    {"name": "control", "visitors": 5000, "conversions": c, "is_control": True},
                    {"name": "t", "visitors": 5000, "conversions": t, "is_control": False},
                ],
            }
            for name, c, t in (("m", 200, 260), ("d", 400, 410))
        ],
    }
    assert compute_input_hash(parse_payload(example)) == (
        "sha256:12e12112efc15977578b31055531bbb9d83e74b097cc97987954bc3d8c762e8b"
    )
    assert compute_input_hash(parse_payload(stratified)) == (
        "sha256:6409b64e53fd5b32c810f39712c977aaf90e59b089a8efc475bb73df2b028f43"
    )


@pytest.mark.slow
@pytest.mark.parametrize("delta", [0.5, 0.67])
def test_rounded_values_that_pass_validation_keep_the_false_positive_rate(delta: float) -> None:
    """Values rounded down to a grid of ``delta`` with the true p95 (100) on a grid point,
    the worst case. Brackets at these resolutions hold 5 to 9 distinct values; those
    validation accepts must reject a true null about 5% of the time (Monte Carlo SE 0.5
    percentage points at 2,000 accepted replications)."""
    rng = np.random.default_rng(int(delta * 100))
    scale = 100 / math.log(20)
    accepted = rejected = 0
    while accepted < 2000:
        try:
            (qc, vc), (qt, vt) = (
                quantile_and_variance(
                    delta * np.floor(rng.exponential(scale, 20_000) / delta), 0.95, label="x"
                )
                for _ in range(2)
            )
        except ValueError:
            continue
        accepted += 1
        rejected += abs(qt - qc) > _Z(0.975) * math.sqrt(vc + vt)
    assert rejected / accepted <= 0.065, rejected / accepted

"""Repeated A/A resampling (``analyze --aa --aa-resamples N``).

The interval and uniformity statistics are checked against statsmodels and scipy; the end-to-end
tests check that a calibrated analysis comes out near alpha and a deliberately miscalibrated
one is caught.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
from test_schema import validate_json_schema

from ablift.aa_resampling import (
    VERDICT_LEVEL,
    _binomial_tails,
    allocate,
    holm_rejections,
    ks_below_uniform,
    resample_aa,
    split_resample_seed,
    wilson_interval,
)
from ablift.cli import cli
from ablift.cli_config import _load_analysis_payload
from ablift.engine import analyze, parse_payload
from ablift.schemas import get_schema


def _write_rows(path: Path, header: str, rows: list[str]) -> str:
    path.write_text(header + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return str(path)


def _revenue_csv(tmp_path: Path, n: int = 2000, seed: int = 1) -> str:
    """Heavy-tailed revenue: 10% of users pay, lognormal amounts."""
    rng = np.random.default_rng(seed)
    revenue = np.where(rng.random(n) < 0.1, rng.lognormal(3.0, 1.5, n), 0.0)
    arms = np.where(rng.random(n) < 0.5, "control", "treatment")
    rows = [f"{a},{r:.4f}" for a, r in zip(arms, revenue, strict=True)]
    return _write_rows(tmp_path / "revenue.csv", "variant,revenue", rows)


def _conversion_csv(tmp_path: Path, n: int = 3000, seed: int = 2) -> str:
    rng = np.random.default_rng(seed)
    converted = (rng.random(n) < 0.1).astype(int)
    arms = np.where(rng.random(n) < 0.5, "control", "treatment")
    rows = [f"{a},{c}" for a, c in zip(arms, converted, strict=True)]
    return _write_rows(tmp_path / "conversion.csv", "variant,converted", rows)


def _run(args: list[str]) -> dict:
    res = CliRunner().invoke(cli, ["analyze", "--no-config", *args])
    assert res.exit_code == 0, res.output
    return json.loads(res.stdout)


def _load(path: str, **defaults):
    """The real-assignment analysis input, plus the rows and payload builder, as the CLI does."""
    base = {"method": "fixed", "random_seed": None, **defaults}
    payload, source = _load_analysis_payload(
        input_path=path, input_format=None, sheet=None, defaults=base, config_payload={}
    )
    assert source is not None
    payload, seed = split_resample_seed(payload)
    rows, build = source
    return parse_payload(payload), rows, build, seed


# --- Statistics against independent references -------------------------------------------


@pytest.mark.parametrize(("successes", "trials"), [(0, 100), (120, 1000)])
def test_wilson_interval_matches_statsmodels(successes, trials):
    low, high = wilson_interval(successes, trials)
    ref_low, ref_high = proportion_confint(successes, trials, alpha=0.05, method="wilson")
    assert low == pytest.approx(ref_low, abs=1e-12)
    assert high == pytest.approx(ref_high, abs=1e-12)


@pytest.mark.parametrize(("n", "shape"), [(100, 1.25), (2000, 0.8)])
def test_ks_below_uniform_matches_scipy(n, shape):
    # shape > 1 pushes the p-values below uniform, so small KS p-values are covered too.
    p_values = np.random.default_rng(n).random(n) ** shape
    d, p = ks_below_uniform(p_values)
    ref = stats.kstest(p_values, "uniform", alternative="greater", method="exact")
    assert d == pytest.approx(ref.statistic, abs=1e-12)
    assert p == pytest.approx(ref.pvalue, abs=0.002)


@pytest.mark.parametrize(
    ("k", "n", "p"),
    [(9, 100, 0.05), (5000, 100000, 0.05)],
)
def test_binomial_tails_match_scipy(k, n, p):
    upper, lower = _binomial_tails(k, n, p)
    assert upper == pytest.approx(stats.binom.sf(k - 1, n, p), rel=1e-9, abs=1e-300)
    assert lower == pytest.approx(stats.binom.cdf(k, n, p), rel=1e-9, abs=1e-300)


@pytest.mark.parametrize(("n", "alpha"), [(100, 0.01), (400, 0.05)])
def test_inflated_verdict_false_alarm_rate_is_at_most_its_level(n, alpha):
    """With the true rate exactly alpha, "inflated" is called at most 2.5% of the time."""
    k = np.arange(n + 1)
    flagged = [_binomial_tails(int(j), n, alpha)[0] <= VERDICT_LEVEL for j in k]
    assert stats.binom.pmf(k, n, alpha)[flagged].sum() <= VERDICT_LEVEL


def test_holm_rejections():
    assert holm_rejections([0.01, 0.04, 0.03], 0.05) == [True, False, False]
    assert holm_rejections([0.01, 0.02, 0.03], 0.05) == [True, True, True]
    assert holm_rejections([0.2, 0.001], 0.025) == [False, True]


def test_allocate_uses_expected_split():
    assert allocate(1001, [0.5, 0.5]) == [501, 500]
    assert allocate(1000, [0.9, 0.1]) == [900, 100]
    assert allocate(10, [1 / 3, 1 / 3, 1 / 3]) == [4, 3, 3]
    assert sum(allocate(9973, [0.2, 0.3, 0.5])) == 9973


# --- Calibrated and miscalibrated analyses ------------------------------------------------


def test_calibrated_fixed_analysis_has_false_positive_rate_near_alpha(tmp_path):
    path = _conversion_csv(tmp_path)
    data = _run([path, "--method", "fixed", "--aa", "--aa-resamples", "400"])
    resampling = data["aa_check"]["resampling"]
    assert validate_json_schema(data, get_schema("analyze-output")) == []
    assert resampling["passed"] is True
    assert "aa_resampling_failed" not in data["risk_flags"]
    [comp] = resampling["comparisons"]
    assert comp["calibration"] == "consistent"
    assert comp["ci_low"] <= 0.05 <= comp["ci_high"]
    assert comp["p_values_too_small"] is False
    assert resampling["arm_sizes"] == {"control": 1500, "treatment": 1500}
    assert resampling["p_value_type"] == "p_value"


def test_heavy_tailed_revenue_shows_non_uniform_p_values(tmp_path):
    """Welch's t on very skewed revenue: conservative at alpha, yet p-values below uniform.

    The t statistic's distribution is not Student's t here: fewer extreme values than the test
    assumes and more moderate ones, so p <= 0.05 is rare while the median p-value is low.
    """
    path = _revenue_csv(tmp_path)
    data = _run([path, "--method", "fixed", "--aa", "--aa-resamples", "400"])
    assert "heavy_tailed_revenue" in data["risk_flags"]
    resampling = data["aa_check"]["resampling"]
    [comp] = resampling["comparisons"]
    assert resampling["passed"] is True
    assert comp["calibration"] == "conservative"
    assert comp["p_values_too_small"] is True
    median = next(q["p_value"] for q in comp["p_value_quantiles"] if q["quantile"] == 0.5)
    assert median < 0.45
    assert "other alpha levels may not be calibrated" in resampling["reason"]


def test_miscalibrated_analysis_is_caught(tmp_path):
    """An analysis that understates its standard error by a third flags far more than alpha."""
    inp, rows, build, seed = _load(_conversion_csv(tmp_path))

    def overconfident(table, seed):
        payload = split_resample_seed({**build(table), "random_seed": seed})[0]
        result = analyze(parse_payload(payload), aa_mode=True)
        comps = []
        for c in result.comparisons:
            assert c.test_statistic is not None
            p = math.erfc(1.5 * abs(c.test_statistic) / math.sqrt(2.0))
            comps.append(replace(c, raw_p_value=p, p_value=p))
        result.comparisons = comps
        return result

    summary = resample_aa(rows, overconfident, inp, resamples=400, seed=seed)
    [comp] = summary["comparisons"]
    # True rate: P(|Z| > 1.96 / 1.5) = 19%.
    assert comp["calibration"] == "inflated"
    assert comp["inflation_p_value"] < 1e-6
    assert comp["ci_low"] > 0.1
    assert comp["p_values_too_small"] is True
    # The p-values sit below their uniform quantiles: the direction of the miscalibration.
    assert all(q["p_value"] < q["quantile"] for q in comp["p_value_quantiles"])
    assert summary["passed"] is False
    assert "A/A resampling failed" in summary["reason"]
    assert "smaller than uniform" in summary["reason"]


def test_failed_resampling_adds_risk_flag_and_report_line(tmp_path, monkeypatch):
    import ablift.aa_resampling as aa

    path = _conversion_csv(tmp_path)
    monkeypatch.setattr(aa, "null_p_value", lambda comp: 0.0)
    report = tmp_path / "report.md"
    out = tmp_path / "out.json"
    args = [path, "--method", "fixed", "--aa", "--aa-resamples", "100"]
    res = CliRunner().invoke(
        cli, ["analyze", "--no-config", *args, "--output", str(out), "--report", str(report)]
    )
    assert res.exit_code == 0, res.output
    data = json.loads(out.read_text())
    assert data["aa_check"]["resampling"]["passed"] is False
    assert "aa_resampling_failed" in data["risk_flags"]
    text = report.read_text()
    assert "A/A resampling passed: `False`" in text
    assert "flags more A/A differences than alpha" in text


def test_conversion_sequential_is_conservative(tmp_path):
    path = _conversion_csv(tmp_path)
    data = _run([path, "--method", "sequential", "--aa", "--aa-resamples", "200"])
    resampling = data["aa_check"]["resampling"]
    [comp] = resampling["comparisons"]
    assert resampling["p_value_type"] == "always_valid_p_value"
    assert resampling["passed"] is True
    assert comp["calibration"] == "conservative"
    # Always-valid p-values sit above uniform, which the one-sided check does not flag.
    assert comp["p_values_too_small"] is False
    assert all(q["p_value"] >= q["quantile"] for q in comp["p_value_quantiles"])
    assert "conservative at a single look" in resampling["reason"]


@pytest.mark.slow
def test_bayesian_two_sided_tail_is_near_alpha(tmp_path):
    path = _conversion_csv(tmp_path)
    data = _run(
        [path, "--method", "bayesian", "--aa", "--aa-resamples", "400", "--samples", "20000"]
    )
    resampling = data["aa_check"]["resampling"]
    assert validate_json_schema(data, get_schema("analyze-output")) == []
    assert resampling["p_value_type"] == "posterior_two_sided_tail"
    [comp] = resampling["comparisons"]
    assert comp["ci_low"] <= 0.05 <= comp["ci_high"]
    assert resampling["flagged_resamples"] == comp["false_positives"]


# --- Reproducibility and the real-assignment analysis ------------------------------------


def test_seeded_runs_are_reproducible(tmp_path):
    path = _revenue_csv(tmp_path, n=600)
    args = [path, "--method", "fixed", "--aa", "--aa-resamples", "150"]
    first = _run([*args, "--random-seed", "11"])["aa_check"]["resampling"]
    again = _run([*args, "--random-seed", "11"])["aa_check"]["resampling"]
    other = _run([*args, "--random-seed", "12"])["aa_check"]["resampling"]
    default = _run(args)["aa_check"]["resampling"]
    assert first == again
    assert first["random_seed"] == 11 and default["random_seed"] == 7
    assert first["comparisons"] != other["comparisons"]


def test_real_assignment_analysis_is_unchanged(tmp_path):
    path = _revenue_csv(tmp_path, n=600)
    plain = _run([path, "--method", "fixed", "--aa"])
    resampled = _run([path, "--method", "fixed", "--aa", "--aa-resamples", "100"])
    resampling = resampled["aa_check"].pop("resampling")
    for d in (plain, resampled):
        d["analysis_settings"].pop("run_at")
    assert plain == resampled
    assert resampling["resamples"] == 100


def test_control_column_and_expected_split_follow_the_arms(tmp_path):
    rng = np.random.default_rng(3)
    rows = [
        f"{'A' if i % 10 else 'B'},{v:.3f},{'false' if i % 10 else 'true'}"
        for i, v in enumerate(rng.normal(10.0, 2.0, 1000))
    ]
    path = _write_rows(tmp_path / "ctrl.csv", "variant,spend,is_control", rows)
    data = _run(
        [path, "--method", "fixed", "--aa", "--aa-resamples", "100", "--expected-split", "B=1,A=9"]
    )
    resampling = data["aa_check"]["resampling"]
    assert resampling["arm_sizes"] == {"A": 900, "B": 100}
    assert [(c["treatment"], c["control"]) for c in resampling["comparisons"]] == [("A", "B")]


def test_cuped_and_winsorize_run_in_every_resample(tmp_path):
    rng = np.random.default_rng(4)
    pre = rng.lognormal(2.0, 1.0, 800)
    post = pre * rng.lognormal(0.0, 0.3, 800)
    arms = np.where(rng.random(800) < 0.5, "control", "treatment")
    rows = [f"{a},{y:.4f},{x:.4f}" for a, y, x in zip(arms, post, pre, strict=True)]
    path = _write_rows(tmp_path / "cuped.csv", "variant,revenue,pre_revenue", rows)
    data = _run(
        [path, "--method", "fixed", "--aa", "--aa-resamples", "100"]
        + ["--covariate-column", "pre_revenue", "--winsorize", "0.99"]
    )
    assert data["aa_check"]["resampling"]["passed"] is True
    assert validate_json_schema(data, get_schema("analyze-output")) == []


# --- Rejected inputs ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("extra", "code", "message"),
    [
        (["--aa-resamples", "200"], 2, "--aa-resamples requires --aa"),
        (["--aa", "--aa-resamples", "99"], 1, "must be an integer from 100 to 10,000"),
    ],
)
def test_usage_errors(tmp_path, extra, code, message):
    res = CliRunner().invoke(
        cli, ["analyze", "--no-config", _revenue_csv(tmp_path, n=200), "--method", "fixed", *extra]
    )
    assert res.exit_code == code
    assert message in res.output


def test_rejects_json_and_aggregated_input(tmp_path):
    json_path = tmp_path / "in.json"
    json_path.write_text(
        json.dumps(
            {
                "method": "fixed",
                "variants": [
                    {"name": "control", "visitors": 1000, "conversions": 100, "is_control": True},
                    {"name": "treatment", "visitors": 1000, "conversions": 110},
                ],
            }
        )
    )
    res = CliRunner().invoke(
        cli, ["analyze", "--no-config", str(json_path), "--aa", "--aa-resamples", "100"]
    )
    assert res.exit_code == 2 and "not JSON" in res.output

    agg = _write_rows(
        tmp_path / "agg.csv",
        "name,visitors,conversions",
        ["control,1000,100", "treatment,1000,110"],
    )
    res = CliRunner().invoke(
        cli, ["analyze", "--no-config", agg, "--method", "fixed", "--aa", "--aa-resamples", "100"]
    )
    assert res.exit_code == 1 and "not aggregated per-variant totals" in res.output


def test_rejects_repeated_units(tmp_path):
    rows = [f"u{i // 2},{'control' if i % 4 < 2 else 'treatment'},{i % 3}" for i in range(400)]
    path = _write_rows(tmp_path / "units.csv", "user,variant,spend", rows)
    res = CliRunner().invoke(
        cli,
        ["analyze", "--no-config", path, "--method", "fixed", "--aa", "--aa-resamples", "100"]
        + ["--columns", "unit=user,variant=variant,outcome=spend"],
    )
    assert res.exit_code == 1
    assert "more than one row" in res.output


def test_control_inferred_from_arm_order_stays_the_control(tmp_path):
    """No control column and no arm named control: the first arm is control in every resample."""
    rng = np.random.default_rng(5)
    rows = [f"{'A' if i % 2 else 'B'},{v:.3f}" for i, v in enumerate(rng.normal(5.0, 1.0, 400))]
    path = _write_rows(tmp_path / "ab.csv", "variant,spend", rows)
    data = _run([path, "--method", "fixed", "--aa", "--aa-resamples", "100"])
    assert data["control_variant"] == "B"
    [comp] = data["aa_check"]["resampling"]["comparisons"]
    assert (comp["treatment"], comp["control"]) == ("A", "B")


def test_blank_arpu_outcomes_are_not_reassigned(tmp_path):
    rows = [f"{'control' if i % 2 else 'treatment'},{'' if i >= 40 else i % 7}" for i in range(400)]
    path = _write_rows(tmp_path / "blanks.csv", "variant,revenue", rows)
    data = _run([path, "--method", "fixed", "--aa", "--aa-resamples", "100"])
    assert data["aa_check"]["resampling"]["arm_sizes"] == {"treatment": 20, "control": 20}


def test_project_config_seed_seeds_fixed_resampling(tmp_path, monkeypatch):
    path = _revenue_csv(tmp_path, n=400)
    (tmp_path / "pyproject.toml").write_text("[tool.ablift]\nrandom_seed = 123\n")
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(
        cli, ["analyze", path, "--method", "fixed", "--aa", "--aa-resamples", "100"]
    )
    assert res.exit_code == 0, res.output
    assert json.loads(res.stdout)["aa_check"]["resampling"]["random_seed"] == 123


def test_each_resample_analysis_draws_with_its_own_seed(tmp_path, monkeypatch):
    """#307: one shared seed would couple the posterior draws of every resample."""
    import ablift.engine as engine

    real = engine.analyze

    def seeds(*args: str) -> list[int]:
        seen: list[int] = []

        def recording(inp, **kwargs):
            seen.append(inp.random_seed)
            return real(inp, **kwargs)

        monkeypatch.setattr(engine, "analyze", recording)
        _run(
            [
                _conversion_csv(tmp_path),
                "--method",
                "bayesian",
                "--aa",
                "--aa-resamples",
                "100",
                *args,
            ]
        )
        monkeypatch.setattr(engine, "analyze", real)
        return seen

    first = seeds("--samples", "1000", "--random-seed", "11")
    assert first[0] == 11  # the real assignment keeps the seed it was given
    assert len(first) == 101 and len(set(first[1:])) == 100
    assert seeds("--samples", "1000", "--random-seed", "11") == first
    assert seeds("--samples", "1000", "--random-seed", "12")[1:] != first[1:]


_TIE = 0.1  # 10 x 0.1 and 7 x 0.1 have means that differ by float rounding only


def _tied_rows(sizes: dict[str, int], extra=lambda i: [], value: float = _TIE) -> list[str]:
    return [
        ",".join([arm, repr(value), *map(str, extra(i))])
        for arm, n in sizes.items()
        for i in range(n)
    ]


@pytest.mark.parametrize(
    ("header", "sizes", "extra", "args"),
    [
        ("variant,arpu", {"control": 10, "treatment": 7}, lambda i: [], []),
        ("variant,arpu", {"control": 10, "b": 7, "c": 13}, lambda i: [], []),
        (
            "variant,arpu,pre",
            {"control": 10, "treatment": 7},
            lambda i: [i * 0.37 % 1],
            ["--covariate-column", "pre"],
        ),
        (
            "variant,num,den",
            {"control": 10, "treatment": 7},
            lambda i: [3],
            ["--columns", "variant=variant,numerator=num,denominator=den"],
        ),
    ],
    ids=["two-arm", "multi-arm", "cuped", "ratio"],
)
def test_bayesian_rounding_tie_passes_aa_and_resampling(tmp_path, header, sizes, extra, args):
    """Constant arms whose means differ by float rounding only are an exact tie (#399).

    The tie snapping set the interval to [0, 0], but the lift kept the rounding residue, so
    every resample read as P(beats control) = 0 and was flagged.
    """
    # Ratio rows of (0.3, 3): a constant ratio of 0.1 with zero Delta-method variance.
    value = 0.3 if "num" in header else _TIE
    path = _write_rows(tmp_path / "tie.csv", header, _tied_rows(sizes, extra, value))
    split = ",".join(map(str, sizes.values()))
    data = _run(
        [path, "--method", "bayesian", "--expected-split", split, *args]
        + ["--aa", "--aa-resamples", "100", "--samples", "1000", "--random-seed", "42"]
    )
    for comp in data["comparisons"]:
        assert comp["absolute_lift"] == 0.0 and comp["relative_lift"] == 0.0
        assert comp["ci_low"] <= 0.0 <= comp["ci_high"]
    assert data["aa_check"]["passed"] is True
    assert data["aa_check"]["resampling"]["passed"] is True
    assert data["aa_check"]["resampling"]["flagged_resamples"] == 0


def test_bayesian_rounding_tie_per_stratum_has_zero_lift(tmp_path):
    rows = _tied_rows({"control": 20, "treatment": 14}, lambda i: ["eu" if i % 2 else "us"])
    path = _write_rows(tmp_path / "tie.csv", "variant,arpu,region", rows)
    data = _run(
        [path, "--method", "bayesian", "--stratum-column", "region", "--aa"]
        + ["--samples", "1000", "--random-seed", "42"]
    )
    strata = data["stratified"]["strata"]
    assert len(strata) == 2
    for stratum in strata:
        [comp] = stratum["comparisons"]
        assert (comp["absolute_lift"], comp["ci_low"], comp["ci_high"]) == (0.0, 0.0, 0.0)
    assert data["aa_check"]["passed"] is True

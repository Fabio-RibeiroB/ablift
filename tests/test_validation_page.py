"""docs/validation.md (issue #373): its counts, its claims, and that they still reproduce.

The fast tests read the counts embedded in the page. The slow ones rerun every (row, part)
with ``scripts/make_validation_page.py`` and compare the counts exactly, so a change that
moves a number must regenerate the page in the same diff.
"""

from __future__ import annotations

import math
import re
import sys
import zlib
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_validation_page as page  # noqa: E402

TEXT = page.PAGE.read_text(encoding="utf-8")
DATA: dict[str, Any] = page.load(TEXT)
COUNTS: dict[str, dict[str, dict[str, Any]]] = DATA["rows"]

CALIBRATED = [r for r in page.ROWS if r.method in {"fixed", "sequential", "group-sequential"}]
CALIBRATED = [r for r in CALIBRATED if r.table == 1 or (r.table == 2 and r.method != "fixed")]
NON_INFERIORITY = [r for r in page.ROWS if r.table == 3]
MISUSE = [r for r in page.ROWS if r.table == 2 and r.method in {"fixed", "bayesian"}]
MATCHED = "calibration/conv-5/matched-prior"
DEFAULT_PRIOR = "calibration/conv-5/default-prior"
REVENUE_5 = "calibration/revenue-heavy/lift-sd-5"
REVENUE_25 = "calibration/revenue-heavy/lift-sd-25"
ADDITIVE_25 = "calibration/revenue-heavy/additive-lift-sd-25"


def _se(p: float, runs: int) -> float:
    return math.sqrt(p * (1.0 - p) / runs)


# --- Fast: the page and its rows -------------------------------------------------------------


def test_page_is_rendered_from_its_counts() -> None:
    assert page.render(DATA) == TEXT, "regenerate: uv run python scripts/make_validation_page.py"


def test_page_rows_follow_the_scenario_list_in_order() -> None:
    one_look = [(r.scenario, r.method) for r in page.ROWS if r.table == 1]
    assert one_look == [(s, m) for s in page.SCENARIOS for m in ("fixed", "sequential", "bayesian")]
    many = [(r.scenario, r.method) for r in page.ROWS if r.table == 2]
    methods = ("fixed", "bayesian", "sequential", "group-sequential")
    assert many == [(s, m) for s in ("conv-5", "revenue-heavy") for m in methods]
    non_inferiority = [(r.scenario, r.method, r.margin) for r in NON_INFERIORITY]
    assert non_inferiority == [(s, "fixed", m) for s, m in page.NON_INFERIORITY_MARGINS.items()]
    reliability = [
        (r.id, r.scenario, r.method, r.prior, r.lift_sd, r.claim) for r in page.ROWS if r.table == 4
    ]
    assert reliability == [
        (MATCHED, "conv-5", "bayesian", page.CONV_TRUTH, None, "calibration"),
        (DEFAULT_PRIOR, "conv-5", "bayesian", None, None, "none"),
        (REVENUE_5, "revenue-heavy", "bayesian", None, 0.05, "model_check"),
        (REVENUE_25, "revenue-heavy", "bayesian", None, 0.25, "model_check"),
        (ADDITIVE_25, "revenue-heavy", "bayesian", None, 0.25, "corrected"),
    ]
    assert [r.id for r in page.ROWS if r.additive_lift] == [ADDITIVE_25]
    assert page.ROWS_BY_ID[MATCHED].label == "bayesian, matched prior Beta(200, 3800)"
    assert page.ROWS_BY_ID[DEFAULT_PRIOR].label == "bayesian, default prior Beta(1, 1)"
    assert page.ROWS_BY_ID[REVENUE_5].label == "bayesian, multiplicative lifts ~ N(0, 5%)"
    assert page.ROWS_BY_ID[REVENUE_25].label == "bayesian, multiplicative lifts ~ N(0, 25%)"
    assert page.ROWS_BY_ID[ADDITIVE_25].label == "bayesian, additive lifts ~ N(0, 25%)"
    table_rows = re.findall(r"^\| `([\w-]+)` \| ([^|]+) \|", TEXT, re.M)
    assert table_rows == [(r.scenario, r.label) for r in page.ROWS]
    assert sorted(COUNTS) == sorted(r.id for r in page.ROWS)
    assert {rid: sorted(parts) for rid, parts in COUNTS.items()} == {
        r.id: [str(p) for p in r.parts] for r in page.ROWS
    }


def test_seeds_depend_only_on_the_scenario_and_part() -> None:
    for scenario in page.SCENARIOS:
        for part in (0, 1, 2, 3):
            assert page.seed_sequence(scenario, part) == [
                page.BASE,
                zlib.crc32(scenario.encode()),
                part,
            ]
    parts = (0, 1, 2, 3)
    seeds = {tuple(page.seed_sequence(s, p)) for s in page.SCENARIOS for p in parts}
    assert len(seeds) == len(parts) * len(page.SCENARIOS)
    posterior = {
        page.posterior_seed(s, p, run) for s in page.SCENARIOS for p in parts for run in range(10)
    }
    assert len(posterior) == len(parts) * len(page.SCENARIOS) * 10


def test_every_method_sees_the_same_experiments() -> None:
    # The one-look fixed row and the 20-look fixed row analyse the same first 1,000
    # experiments, so the 20-look row's last look reproduces the one-look verdicts. A run
    # flagged at its last look is flagged at some look, so the misuse row counts at least as
    # many false positives as the one-look row over its first 1,000 runs.
    first = page.simulate("one-look/conv-5/fixed", 0, runs=200)
    many = page.simulate(f"{page.LOOKS}-looks/conv-5/fixed", 0, runs=200)
    assert first["false_positives"] <= many["false_positives"]


def test_both_conv_5_calibration_rows_see_the_same_experiments() -> None:
    matched, default = page.ROWS_BY_ID[MATCHED], page.ROWS_BY_ID[DEFAULT_PRIOR]
    assert matched.parts == default.parts == (3,)
    assert matched.runs == default.runs
    experiments = page.calibration_experiments(matched, 3, 200)
    assert page.calibration_experiments(default, 3, 200) == experiments
    # The truth varies from run to run, so equal lists are not a constant.
    assert len({(control, treatment) for control, treatment, _ in experiments}) == 200


def test_the_matched_prior_changes_the_reported_probabilities() -> None:
    # Same experiments, so the same runs truly win; only the reported probabilities move.
    matched = page.simulate(MATCHED, 3, runs=200)
    default = page.simulate(DEFAULT_PRIOR, 3, runs=200)
    assert sum(b["wins"] for b in matched["bins"]) == sum(b["wins"] for b in default["bins"])
    assert [b["reported_sum"] for b in matched["bins"]] != [
        b["reported_sum"] for b in default["bins"]
    ]


def test_run_counts_match_the_spec() -> None:
    for row in page.ROWS:
        if row.table == 4:
            expected = 20_000
        else:
            expected = 1_000 if row.method == "bayesian" or row.table == 2 else 2_000
        assert row.runs == expected
        assert all(c["runs"] == expected for c in COUNTS[row.id].values())


# --- Fast: the claims ---------------------------------------------------------------------------


def _claim_cases() -> list[Any]:
    cases = []
    for row in CALIBRATED:
        kinds = ["fp"]
        if "1" in COUNTS[row.id]:
            kinds += [k for k in ("abs", "rel") if f"{k}_covered" in COUNTS[row.id]["1"]]
        for kind in kinds:
            cases.append(pytest.param(row.id, kind, id=f"{row.id}-{kind}"))
    return cases


@pytest.mark.parametrize(("row_id", "kind"), _claim_cases())
def test_calibrated_rows_meet_their_claims(row_id: str, kind: str) -> None:
    """At most 5% false positives and at least 95% coverage, within 3 SE of the nominal rate."""
    if kind == "fp":
        counts = COUNTS[row_id]["0"]
        rate = counts["false_positives"] / counts["runs"]
        assert rate <= 0.05 + 3 * _se(0.05, counts["runs"])
    else:
        counts = COUNTS[row_id]["1"]
        rate = counts[f"{kind}_covered"] / counts["runs"]
        assert rate >= 0.95 - 3 * _se(0.05, counts["runs"])


def test_rows_marked_approximate_are_the_rows_that_miss_a_claim() -> None:
    lines = re.findall(r"^\| `[\w-]+` \|.*$", TEXT, re.M)
    assert len(lines) == len(page.ROWS)
    marked = {r.id for r, line in zip(page.ROWS, lines, strict=True) if "approximate" in line}
    assert marked == {r.id for r in page.ROWS if page.claim_misses(r, COUNTS)}


@pytest.mark.parametrize("row_id", [r.id for r in NON_INFERIORITY])
def test_non_inferiority_rows_pass_at_the_margin_at_most_alpha_over_2(row_id: str) -> None:
    """A treatment exactly the margin worse is called non-inferior at most 2.5% of the time,
    within 3 SE."""
    counts = COUNTS[row_id]["2"]
    rate = counts["non_inferior"] / counts["runs"]
    assert rate <= 0.025 + 3 * _se(0.025, counts["runs"])


@pytest.mark.parametrize("row_id", [r.id for r in MISUSE])
def test_checking_a_fixed_or_bayesian_analysis_at_every_look_inflates_false_positives(
    row_id: str,
) -> None:
    counts = COUNTS[row_id]["0"]
    assert counts["false_positives"] / counts["runs"] >= 0.10


def _exact_size_of_pooled_z_test(n: int, p: float, alpha: float) -> float:
    """P(|z| >= z_crit) for the pooled two-proportion z-test, summed over a +/-9 SD grid."""
    sd = math.sqrt(n * p * (1 - p))
    x = np.arange(max(0, math.floor(n * p - 9 * sd)), math.ceil(n * p + 9 * sd) + 1)
    pmf = stats.binom.pmf(x, n, p)
    x1, x2 = np.meshgrid(x, x, indexing="ij")
    pooled = (x1 + x2) / (2 * n)
    z = (x2 - x1) / n / np.sqrt(pooled * (1 - pooled) * 2 / n)
    reject = np.abs(z) >= NormalDist().inv_cdf(1 - alpha / 2)
    return float(np.sum(np.outer(pmf, pmf) * reject))


def test_fixed_conversion_rate_matches_the_exact_size_of_the_z_test() -> None:
    size = _exact_size_of_pooled_z_test(10_000, 0.05, 0.05)
    assert size == pytest.approx(0.05, abs=0.002)
    counts = COUNTS["one-look/conv-5/fixed"]["0"]
    rate = counts["false_positives"] / counts["runs"]
    assert abs(rate - size) <= 3 * _se(size, counts["runs"])


def test_fixed_checked_at_20_looks_matches_armitage_mcpherson_rowe() -> None:
    # Armitage, McPherson & Rowe (1969): 20 looks at a nominal 5% two-sided test reject a true
    # null about 24.8% of the time (normal data, equal increments).
    counts = COUNTS[f"{page.LOOKS}-looks/conv-5/fixed"]["0"]
    rate = counts["false_positives"] / counts["runs"]
    assert abs(rate - 0.248) <= 3 * _se(0.248, counts["runs"]) + 0.02


# --- Fast: the calibration helpers -----------------------------------------------------------------

BIN_BOUNDS = [
    (0.0, 0.01),
    (0.01, 0.05),
    (0.05, 0.1),
    *((k / 10, (k + 1) / 10) for k in range(1, 9)),
    (0.9, 0.95),
    (0.95, 0.99),
    (0.99, 1.0),
]


def test_calibration_bins_cover_0_to_1_without_gaps_or_overlaps() -> None:
    # Every reported probability is k / samples; each lands in exactly the bin whose
    # [low, high) holds it, with 1.0 in the top bin.
    for k in range(page.BAYES_SAMPLES + 1):
        p = k / page.BAYES_SAMPLES
        holding = [
            i
            for i, (low, high) in enumerate(BIN_BOUNDS)
            if low - 1e-12 <= p < high - 1e-12 or (p == 1.0 and i == len(BIN_BOUNDS) - 1)
        ]
        assert holding == [page.calibration_bin(p)], p


@pytest.mark.parametrize(
    ("p", "bounds"),
    [(0.0, (0.0, 0.01)), (0.5, (0.5, 0.6)), (0.95, (0.95, 0.99)), (0.99, (0.99, 1.0))]
    + [(1.0, (0.99, 1.0)), (3799 / 4000, (0.9, 0.95)), (39 / 4000, (0.0, 0.01))],
)
def test_edge_probabilities_land_in_the_right_bin(p: float, bounds: tuple[float, float]) -> None:
    assert BIN_BOUNDS[page.calibration_bin(p)] == bounds


def test_bin_edges_mirror_around_one_half() -> None:
    edges = page.CALIBRATION_EDGES
    assert len(edges) == 15
    assert [round(1 - e, 10) for e in reversed(edges)] == [round(e, 10) for e in edges]


def test_observed_se_is_the_binomial_standard_error() -> None:
    se = page.observed_se({"runs": 400, "wins": 360, "reported_sum": 362.0})
    assert se == pytest.approx(stats.binom.std(400, 0.9) / 400)
    assert se == pytest.approx(0.015)
    assert page.observed_se({"runs": 0, "wins": 0, "reported_sum": 0.0}) is None


def _bin(runs: int, mean_reported: float, observed: float) -> dict[str, Any]:
    return {"runs": runs, "wins": round(observed * runs), "reported_sum": mean_reported * runs}


def test_a_bin_is_within_up_to_3_se_of_its_mean_reported_probability() -> None:
    # m = 0.9 at 400 runs: 3 SE = 3 * sqrt(0.9 * 0.1 / 400) = 0.045, i.e. 18 wins.
    assert page.bin_verdict(_bin(400, 0.9, 0.9 - 0.0425)) == "within"  # 17 wins short
    assert page.bin_verdict(_bin(400, 0.9, 0.9 - 0.0475)) == "outside"  # 19 wins short
    assert page.bin_verdict(_bin(400, 0.9, 0.9 + 0.0425)) == "within"
    assert page.bin_verdict(_bin(400, 0.9, 0.9 + 0.0475)) == "outside"


def test_the_se_is_taken_at_the_mean_reported_probability() -> None:
    # Observed 1.0 has an SE of 0, yet 1.0 is within 3 * sqrt(0.99 * 0.01 / 400) = 0.0149 of 0.99.
    assert page.bin_verdict(_bin(400, 0.99, 1.0)) == "within"


def test_only_bins_with_at_least_100_runs_are_judged() -> None:
    assert page.bin_verdict(_bin(99, 0.5, 0.0)) == "not judged"
    assert page.bin_verdict(_bin(100, 0.5, 0.0)) == "outside"
    assert page.bin_verdict(_bin(100, 0.5, 0.5)) == "within"
    assert page.bin_verdict({"runs": 0, "wins": 0, "reported_sum": 0.0}) == "not judged"


def test_a_row_misses_its_claim_exactly_in_the_bins_outside() -> None:
    bins = [_bin(100, 0.5, 0.5)] * 14
    assert page.calibration_misses(bins) == []
    bins = [*bins[:13], _bin(400, 0.995, 0.9)]
    (miss,) = page.calibration_misses(bins)
    assert "0.99–1.00" in miss


def test_an_illustration_row_is_never_judged() -> None:
    # Every bin is far from its mean reported probability, so a judged row misses in all 14.
    bins = [_bin(1_000, 0.95, 0.5)] * 14
    counts = {"3": {"runs": 14_000, "bins": bins}}
    default, matched = page.ROWS_BY_ID[DEFAULT_PRIOR], page.ROWS_BY_ID[MATCHED]
    assert page.claim_misses(default, {DEFAULT_PRIOR: counts}) == []
    assert page.bin_verdicts(default, bins) == ["not judged"] * 14
    assert len(page.claim_misses(matched, {MATCHED: counts})) == 14
    assert page.bin_verdicts(matched, bins) == ["outside"] * 14


def test_the_page_marks_the_default_prior_row_as_an_illustration() -> None:
    row = page.ROWS_BY_ID[DEFAULT_PRIOR]
    (summary,) = re.findall(rf"^\| `conv-5` \| {re.escape(row.label)} \|.*$", TEXT, re.M)
    assert "none (illustration)" in summary
    assert "reported only" in summary
    section = TEXT.split(f"`conv-5`, {row.label}:", 1)[1].split("\n\n", 2)[1]
    verdicts = re.findall(r"^\| \d\.\d\d–.* \| ([^|]+) \|$", section, re.M)
    assert verdicts == ["not judged"] * 14


def test_matched_prior_truth_rates_follow_beta_200_3800() -> None:
    rng = np.random.default_rng(0)
    rates = np.array([page.draw_conv_truth(rng) for _ in range(20_000)])
    mean, var = stats.beta.stats(200, 3800, moments="mv")
    sd = math.sqrt(var)
    n = rates.size
    assert mean == pytest.approx(0.05)
    assert abs(rates.mean() - mean) <= 4 * sd / math.sqrt(n)
    # The SE of a sample SD is about sd / sqrt(2n) for a near-normal Beta.
    assert abs(rates.std(ddof=1) - sd) <= 4 * sd / math.sqrt(2 * n)
    # Control and treatment are independent draws.
    assert abs(np.corrcoef(rates[:, 0], rates[:, 1])[0, 1]) <= 4 / math.sqrt(rates.shape[0])


def test_the_treatment_truly_wins_only_when_its_rate_is_above_control() -> None:
    assert page.truly_wins(0.05, 0.051)
    assert not page.truly_wins(0.051, 0.05)
    assert not page.truly_wins(0.05, 0.05)


@pytest.mark.parametrize("row_id", [r.id for r in page.ROWS if r.table == 4])
def test_reliability_rows_have_14_bins_that_add_up(row_id: str) -> None:
    counts = COUNTS[row_id]["3"]
    bins = counts["bins"]
    assert len(bins) == 14
    assert sum(b["runs"] for b in bins) == counts["runs"]
    for i, b in enumerate(bins):
        assert 0 <= b["wins"] <= b["runs"]
        low, high = BIN_BOUNDS[i]
        if b["runs"]:
            mean = b["reported_sum"] / b["runs"]
            assert low <= mean <= high


@pytest.mark.parametrize("row_id", [MATCHED, REVENUE_5])
def test_a_small_calibration_run_bins_every_run(row_id: str) -> None:
    counts = page.simulate(row_id, 3, runs=300)
    bins = counts["bins"]
    assert counts["runs"] == 300
    assert len(bins) == 14
    assert sum(b["runs"] for b in bins) == 300
    assert all(0 <= b["wins"] <= b["runs"] for b in bins)
    assert page.simulate(row_id, 3, runs=300) == counts


# --- Fast: the revenue rows and their baseline ------------------------------------------------


def test_baseline_matches_scipy_over_a_grid() -> None:
    for z in (-4.0, -1.645, -0.3, 0.0, 0.7, 1.96, 3.5):
        for sigma in (0.01, 0.1, 0.194, 0.5):
            for tau in (0.01, 0.05, 0.25, 1.0):
                expected = stats.norm.cdf(z * tau / math.sqrt(tau**2 + sigma**2))
                assert page.baseline(z, sigma, tau) == pytest.approx(expected, abs=1e-12)


def test_baseline_tends_to_the_flat_prior_and_to_one_half() -> None:
    # A huge tau is a flat prior, so the baseline is Phi(z); a tiny one pins r at 0.
    for z in (-2.0, 0.5, 1.645):
        assert page.baseline(z, 0.194, 1e6) == pytest.approx(stats.norm.cdf(z), abs=1e-9)
        assert page.baseline(z, 0.194, 1e-9) == pytest.approx(0.5, abs=1e-8)


def test_baseline_is_symmetric_and_increasing_in_z() -> None:
    zs = np.linspace(-5, 5, 41)
    values = [page.baseline(float(z), 0.194, 0.05) for z in zs]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))
    for z in zs:
        z = float(z)
        assert page.baseline(-z, 0.194, 0.05) == pytest.approx(1 - page.baseline(z, 0.194, 0.05))


@pytest.mark.parametrize(
    ("tau", "expected"), [(0.05, 0.659), (0.10, 0.775), (0.20, 0.881), (0.30, 0.916)]
)
def test_baseline_reproduces_fabios_table(tau: float, expected: float) -> None:
    # Issue #395: at z = 1.645 (a flat-prior 0.95) and a relative SE of 19.4%. The table is to
    # 3 decimals and gives 0.775 for 0.77449, so it is matched to 0.001.
    assert page.baseline(1.645, 0.194, tau) == pytest.approx(expected, abs=1e-3)


def _revenue_arm(n: int, mean: float, sd: float) -> dict[str, Any]:
    return {
        "visitors": n,
        "revenue_sum": n * mean,
        "revenue_sum_squares": (n - 1) * sd**2 + n * mean**2,
    }


def test_relative_z_and_se_comes_from_the_difference_and_the_true_control_mean() -> None:
    # Control mean 10, sd 20; treatment mean 11, sd 30; 400 per arm; true control mean 9.5.
    control, treatment = _revenue_arm(400, 10.0, 20.0), _revenue_arm(400, 11.0, 30.0)
    z, sigma = page.relative_z_and_se(control, treatment, 9.5)
    se = math.sqrt(900 / 400 + 400 / 400)
    assert z == pytest.approx(1.0 / se)
    assert sigma == pytest.approx(se / 9.5)


def test_posted_sigma_is_the_delta_method_se_of_the_ratio() -> None:
    # The same arms. rel = 11 / 10 - 1 = 0.1, and by hand
    # sigma = 1.1 * sqrt(900 / (400 * 121) + 400 / (400 * 100)) = 1.1 * sqrt(0.0285950) = 0.186011.
    control, treatment = _revenue_arm(400, 10.0, 20.0), _revenue_arm(400, 11.0, 30.0)
    z, sigma = page.posted_relative_z_and_se(control, treatment)
    assert sigma == pytest.approx(0.186011, abs=1e-6)
    assert z == pytest.approx(0.1 / 0.186011, abs=1e-5)


def test_the_baseline_is_the_true_posterior_on_normal_arms() -> None:
    """With exactly Normal arm means and an SD that does not change with the lift, the
    baseline is P(r > 0 | data), so in every bin of it the true win rate matches its mean
    within Monte Carlo error. This is the only case the baseline claims to be exact in. A
    relative SE that moves with the control's noise fails it. So does scaling the treatment's
    SD by 1 + r, as the revenue rows do, which the page says."""
    rng = np.random.default_rng(7)
    n, mu, sd, runs = 5_000, 6.0, 60.0, 100_000
    for tau in (0.05, 0.25):
        r = tau * rng.standard_normal(runs)
        means = [rng.normal(mu * lift, sd / math.sqrt(n)) for lift in (np.ones(runs), 1 + r)]
        variances = sd**2 * rng.chisquare(n - 1, (2, runs)) / (n - 1)
        arms = [
            [
                {
                    "visitors": n,
                    "revenue_sum": n * m,
                    "revenue_sum_squares": (n - 1) * v + n * m * m,
                }
                for m, v in zip(means[k], variances[k], strict=True)
            ]
            for k in (0, 1)
        ]
        base = np.array(
            [
                page.baseline(*page.relative_z_and_se(c, t, mu), tau)
                for c, t in zip(*arms, strict=True)
            ]
        )
        edges = np.quantile(base, np.linspace(0, 1, 11))
        for low, high in zip(edges, edges[1:], strict=False):
            in_bin = (base >= low) & (base <= high)
            b = base[in_bin].mean()
            assert abs((r[in_bin] > 0).mean() - b) <= 4 * math.sqrt(b * (1 - b) / in_bin.sum())


def test_revenue_lifts_have_sd_tau_and_both_multiplicative_rows_share_u() -> None:
    n = 2_000
    low = page.revenue_experiments(page.ROWS_BY_ID[REVENUE_5], 3, n)
    wide = page.revenue_experiments(page.ROWS_BY_ID[REVENUE_25], 3, n)
    for tau, experiments in ((0.05, low), (0.25, wide)):
        r = np.array([lift for lift, _ in experiments])
        assert abs(r.mean()) <= 4 * tau / math.sqrt(n)
        assert abs(r.std(ddof=1) - tau) <= 4 * tau / math.sqrt(2 * n)
    for (r_low, arms_low), (r_wide, arms_wide) in zip(low, wide, strict=True):
        assert r_wide == pytest.approx(5 * r_low)
        assert arms_low[0] == arms_wide[0]


@pytest.mark.parametrize("row_id", [REVENUE_25, ADDITIVE_25])
def test_a_revenue_treatment_truly_wins_exactly_when_r_is_positive(row_id: str) -> None:
    row = page.ROWS_BY_ID[row_id]
    lifts = [r for r, _ in page.revenue_experiments(row, 3, 200)]
    counts = page.simulate(row_id, 3, runs=200)
    assert 0 < sum(r > 0 for r in lifts) < 200
    assert sum(b["wins"] for b in counts["bins"]) == sum(r > 0 for r in lifts)


def test_the_additive_row_shifts_the_25_percent_rows_treatment_without_scaling_its_sd() -> None:
    """Same r, control and untreated treatment draws as the multiplicative 25% row, so the
    two rows are a paired comparison. Multiplying by 1 + r scales the treatment's mean and SD;
    adding mu_c * r moves its mean by the same expected amount and leaves its SD."""
    mu_c = page.SCENARIOS["revenue-heavy"].control_mean
    n = page.SCENARIOS["revenue-heavy"].n_treatment
    additive = page.revenue_experiments(page.ROWS_BY_ID[ADDITIVE_25], 3, 50)
    multiplicative = page.revenue_experiments(page.ROWS_BY_ID[REVENUE_25], 3, 50)
    for (r_add, (c_add, t_add)), (r_mul, (c_mul, t_mul)) in zip(
        additive, multiplicative, strict=True
    ):
        assert r_add == r_mul
        assert c_add == c_mul
        (m_add, v_add), (m_mul, v_mul) = page._mean_and_var(t_add), page._mean_and_var(t_mul)
        untreated_mean, untreated_var = m_mul / (1 + r_mul), v_mul / (1 + r_mul) ** 2
        assert m_add == pytest.approx(untreated_mean + mu_c * r_add, rel=1e-9, abs=1e-9)
        assert v_add == pytest.approx(untreated_var, rel=1e-6)
        assert t_add["visitors"] == n


def _rbin(
    runs: int,
    mean_posted: float,
    observed: float,
    mean_reported: float = 0.5,
    mean_corrected: float | None = None,
) -> Any:
    corrected = mean_posted if mean_corrected is None else mean_corrected
    return _bin(runs, mean_reported, observed) | {
        "posted_baseline_sum": mean_posted * runs,
        "baseline_sum": corrected * runs,
    }


def test_revenue_bins_use_the_floor_when_3_se_is_smaller() -> None:
    # b = 0.95 at 10,000 runs: 3 SE = 0.0065, so the 0.02 floor applies.
    assert page.bin_verdict(_rbin(10_000, 0.95, 0.95 - 0.019), "model_check") == "within"
    assert page.bin_verdict(_rbin(10_000, 0.95, 0.95 - 0.021), "model_check") == "outside"
    assert page.bin_verdict(_rbin(10_000, 0.95, 0.95 + 0.019), "model_check") == "within"
    assert page.bin_verdict(_rbin(10_000, 0.95, 0.95 + 0.021), "model_check") == "outside"


def test_revenue_bins_use_3_se_when_it_is_larger_than_the_floor() -> None:
    # b = 0.5 at 400 runs: 3 SE = 3 * sqrt(0.25 / 400) = 0.075.
    assert page.bin_verdict(_rbin(400, 0.5, 0.5 - 0.0725), "model_check") == "within"
    assert page.bin_verdict(_rbin(400, 0.5, 0.5 - 0.0775), "model_check") == "outside"


def test_revenue_bins_ignore_the_reported_probability_and_small_bins() -> None:
    # Reported 0.99 against an observed and baseline 0.6: no claim on that gap.
    assert page.bin_verdict(_rbin(1_000, 0.6, 0.6, mean_reported=0.99), "model_check") == "within"
    assert page.bin_verdict(_rbin(99, 0.5, 0.0), "model_check") == "not judged"
    assert page.bin_verdict(_rbin(100, 0.5, 0.0), "model_check") == "outside"


def test_a_revenue_row_misses_its_claim_exactly_in_the_bins_outside() -> None:
    bins = [_rbin(1_000, 0.6, 0.6, mean_reported=0.99)] * 14
    counts = {"3": {"runs": 14_000, "bins": bins}}
    row = page.ROWS_BY_ID[REVENUE_5]
    assert page.claim_misses(row, {REVENUE_5: counts}) == []
    bins = [*bins[:13], _rbin(1_000, 0.6, 0.5)]
    (miss,) = page.claim_misses(row, {REVENUE_5: {"3": {"runs": 14_000, "bins": bins}}})
    assert "0.99–1.00" in miss and "posted baseline" in miss
    assert page.bin_verdicts(row, bins) == ["within"] * 13 + ["outside"]


def test_the_status_uses_the_posted_baseline_and_the_corrected_line_its_own() -> None:
    # The 5% row is far from its posted baseline in one bin and on its corrected baseline in
    # all; the 25% row the other way round in two bins.
    good = _rbin(1_000, 0.6, 0.6)
    rows = {
        REVENUE_5: {
            "3": {
                "runs": 14_000,
                "bins": [good] * 13 + [_rbin(1_000, 0.3, 0.6, mean_corrected=0.6)],
            }
        },
        REVENUE_25: {
            "3": {
                "runs": 14_000,
                "bins": [good] * 12 + [_rbin(1_000, 0.6, 0.6, mean_corrected=0.3)] * 2,
            }
        },
    }
    assert len(page.claim_misses(page.ROWS_BY_ID[REVENUE_5], rows)) == 1
    assert page.claim_misses(page.ROWS_BY_ID[REVENUE_25], rows) == []
    assert page._status_text(page.ROWS_BY_ID[REVENUE_5], rows) == "**approximate**"
    assert page._status_text(page.ROWS_BY_ID[REVENUE_25], rows) == "meets claim"
    assert page._revenue_result(rows, "corrected") == (
        "the multiplicative 5% row is within in all 14 judged bins and the multiplicative 25% "
        "row misses in 2 of 14 judged bins"
    )
    assert page._revenue_result(rows, "model_check") == (
        "the multiplicative 5% row misses in 1 of 14 judged bins and the multiplicative 25% "
        "row is within in all 14 judged bins"
    )


def test_the_page_scores_the_revenue_rows_on_the_posted_baseline() -> None:
    # Measured twice before this page: 6 and 11 misses on the posted rule, 0 and 5 on the
    # corrected one.
    for row_id, posted, corrected in ((REVENUE_5, 6, 0), (REVENUE_25, 11, 5)):
        bins = COUNTS[row_id]["3"]["bins"]
        assert len(page.claim_misses(page.ROWS_BY_ID[row_id], COUNTS)) == posted
        assert len(page.calibration_misses(bins, "corrected")) == corrected
    assert (
        "Against the corrected baseline, the multiplicative 5% row is within in all 14 judged "
        "bins and the multiplicative 25% row misses in 5 of 14 judged bins." in TEXT
    )


def test_the_additive_row_is_scored_on_the_corrected_baseline() -> None:
    # Far from the posted baseline in every bin and on the corrected one: meets its claim.
    row = page.ROWS_BY_ID[ADDITIVE_25]
    good = _rbin(1_000, 0.3, 0.6, mean_corrected=0.6)
    rows = {ADDITIVE_25: {"3": {"runs": 14_000, "bins": [good] * 14}}}
    assert page.claim_misses(row, rows) == []
    assert page._status_text(row, rows) == "meets claim"
    bins = [good] * 13 + [_rbin(1_000, 0.6, 0.6, mean_corrected=0.3)]
    (miss,) = page.claim_misses(row, {ADDITIVE_25: {"3": {"runs": 14_000, "bins": bins}}})
    assert "0.99–1.00" in miss and "corrected baseline" in miss
    assert page.bin_verdicts(row, bins) == ["within"] * 13 + ["outside"]


def test_the_page_reports_the_additive_row_against_its_posted_rule() -> None:
    # Pre-registered on #434; measured on this page's run: 0 misses in 14 judged bins.
    bins = COUNTS[ADDITIVE_25]["3"]["bins"]
    assert [page.bin_verdict(b, "corrected") for b in bins] == ["within"] * 14
    assert page._status_text(page.ROWS_BY_ID[ADDITIVE_25], COUNTS) == "meets claim"
    assert "the revenue row meets its rule in every judged bin" in TEXT


def test_realistic_revenue_baseline_near_the_exact_normal_expectation() -> None:
    """In the 0.95-0.99 bin of the 5% row, a flat prior reports about Phi(z), so the bin's mean
    reported probability gives its typical z. Fabio's closed form Phi(z * tau / sqrt(tau^2 +
    sigma^2)) at that z, tau = 0.05 and sigma = 0.194 (the scenario's relative SE) gives 0.68.

    The tolerance is 0.03. Runs reach a high z more often when the sample variance is small
    (no large buyer), so the runs in this bin average sigma = 0.176, not 0.194, which lifts
    the closed form by about 0.016. The spread of sigma across runs (SD 0.048) adds about
    0.007 more. A gap beyond 0.03 means the baseline is not the closed form."""
    bins = COUNTS[REVENUE_5]["3"]["bins"]
    (b,) = [b for i, b in enumerate(bins) if page.bin_label(i) == "0.95–0.99"]
    z = NormalDist().inv_cdf(b["reported_sum"] / b["runs"])
    expected = page.baseline(z, 0.194, 0.05)
    assert expected == pytest.approx(0.68, abs=0.01)
    assert abs(b["baseline_sum"] / b["runs"] - expected) <= 0.03


# --- Fast: docs/methods.md's win rate of a reported probability (issue #433) -------------------

METHODS = (ROOT / "docs" / "methods.md").read_text(encoding="utf-8")
WIN_RATE_SECTION = METHODS.split("## How often a reported probability wins", 1)[1].split("\n## ")[0]
_N = NormalDist()


def _win_rate(reported: float, sigma_over_tau: float) -> float:
    return _N.cdf(_N.inv_cdf(reported) / math.sqrt(1.0 + sigma_over_tau**2))


def test_the_win_rate_table_follows_its_formula() -> None:
    lines = [line for line in WIN_RATE_SECTION.splitlines() if line.startswith("|")]
    reported = [float(cell.split()[-1]) for cell in lines[0].strip("|").split("|")[1:]]
    rows = {line.strip("|").split("|")[0].strip(): line for line in lines[2:]}
    assert reported == [0.80, 0.90, 0.95, 0.97, 0.99]
    assert list(rows) == ["1", "2", "4"]
    for ratio, line in rows.items():
        cells = [float(cell) for cell in line.strip("|").split("|")[1:]]
        assert cells == [round(_win_rate(p, float(ratio)), 3) for p in reported], ratio


def test_the_win_rate_matches_a_flat_prior_from_a_normal_prior_on_the_lift() -> None:
    # Lift ~ N(0, tau^2), estimate ~ N(lift, sigma^2): the flat prior reports Phi(x / sigma),
    # the true posterior is Phi(x tau / (sigma sqrt(tau^2 + sigma^2))).
    for sigma, tau in ((0.5, 1.0), (1.0, 1.0), (2.0, 0.5), (0.194, 0.05)):
        for x in (z * sigma for z in (-2.0, 0.3, 1.0, 3.0)):
            reported = stats.norm.cdf(x / sigma)
            posterior = stats.norm.cdf(x * tau / (sigma * math.sqrt(tau**2 + sigma**2)))
            assert _win_rate(reported, sigma / tau) == pytest.approx(posterior, abs=1e-9)


def _conv_5_sigma_over_tau() -> float:
    # Both arms' rates ~ Beta(200, 3800), 10,000 visitors each, at the 5% mean.
    a, b, n = 200, 3800, 10_000
    tau = math.sqrt(2 * a * b / ((a + b) ** 2 * (a + b + 1)))
    sigma = math.sqrt(2 * 0.05 * 0.95 / n)
    return sigma / tau


def _revenue_relative_se() -> float:
    # 10% buyers spending exp(3 + 1.5 z): CV^2 = E[Y^2] / E[Y]^2 - 1 = exp(1.5^2) / 0.1 - 1,
    # and the difference of two arms of 5,000 has relative SE sqrt(2 CV^2 / 5,000).
    cv2 = math.exp(1.5**2) / 0.10 - 1
    return math.sqrt(2 * cv2 / 5_000)


REVENUE_5_SIGMA_OVER_TAU = _revenue_relative_se() / 0.05


@pytest.mark.parametrize(
    ("row_id", "sigma_over_tau"),
    [(DEFAULT_PRIOR, _conv_5_sigma_over_tau()), (REVENUE_5, REVENUE_5_SIGMA_OVER_TAU)],
)
def test_the_win_rate_formula_predicts_the_flat_prior_rows(
    row_id: str, sigma_over_tau: float
) -> None:
    bins = [b for b in COUNTS[row_id]["3"]["bins"] if b["runs"] >= 100]
    assert len(bins) == 14
    for b in bins:
        expected = _win_rate(b["reported_sum"] / b["runs"], sigma_over_tau)
        assert abs(b["wins"] / b["runs"] - expected) <= 3 * _se(expected, b["runs"]), b


def _quoted(text: str) -> None:
    assert text in WIN_RATE_SECTION, text


def test_the_quoted_win_rates_follow_the_formula_and_the_counts() -> None:
    conv = _conv_5_sigma_over_tau()
    _quoted(f"σ/τ ≈ {conv:.2f}, so a reported 0.95 wins about {_win_rate(0.95, conv):.3f}")
    _quoted(f"a relative SE of about {_revenue_relative_se():.1%}")
    top = COUNTS[REVENUE_5]["3"]["bins"][page.CALIBRATION_EDGES.index(0.95)]
    _quoted(
        f"σ/τ near {REVENUE_5_SIGMA_OVER_TAU:.1f}, so a reported 0.97 wins about "
        f"{_win_rate(0.97, REVENUE_5_SIGMA_OVER_TAU):.2f} (observed {top['wins'] / top['runs']:.2f})"
    )
    power_80 = _N.inv_cdf(0.975) + _N.inv_cdf(0.80)
    _quoted(
        f"σ ≈ τ / {power_80:.1f}, so a reported 0.95 wins about {_win_rate(0.95, 1 / power_80):.2f}"
    )
    larger = [_win_rate(0.95, k / power_80) for k in (2, 3)]
    _quoted(
        f"wins about {larger[0]:.2f} when the planned lift is 2τ and {larger[1]:.2f} when it is 3τ"
    )
    # The reported probability whose win rate is 0.95.
    needed = [_N.cdf(_N.inv_cdf(0.95) * math.sqrt(1 + k**2)) for k in (1, 2)]
    _quoted(f"needs a reported {needed[0]:.3f} at σ/τ = 1 and {needed[1]:.4f} at σ/τ = 2")
    additive = [b for b in COUNTS[ADDITIVE_25]["3"]["bins"] if b["runs"] >= 100]
    gap = max(abs(b["wins"] - b["baseline_sum"]) / b["runs"] for b in additive)
    _quoted(f"was at most {gap:.3f} from a correctly specified model's")


def test_agents_md_quotes_the_win_rate_at_sigma_twice_tau() -> None:
    agents = (ROOT / "docs" / "agents.md").read_text(encoding="utf-8")
    assert f"a reported 0.95 wins about {_win_rate(0.95, 2.0):.0%} of the time" in agents


# --- Slow: the counts still reproduce ----------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize(
    ("row_id", "part"),
    [pytest.param(r.id, p, id=f"{r.id}-{p}") for r in page.ROWS for p in r.parts],
)
def test_counts_on_the_page_reproduce(row_id: str, part: int) -> None:
    """Integer counts and reported sums exactly; the two baseline sums, float sums of 20,000
    terms, to 1e-5, since their last bits can differ across platforms and NumPy versions."""
    counts = page.simulate(row_id, part)
    stored = COUNTS[row_id][str(part)]
    message = (
        "the counts moved: regenerate with uv run python scripts/make_validation_page.py --jobs 2"
    )
    if "bins" in counts:
        for got, want in zip(counts["bins"], stored["bins"], strict=True):
            assert got.keys() == want.keys(), message
            for key in ("baseline_sum", "posted_baseline_sum"):
                if key in got:
                    assert got.pop(key) == pytest.approx(want[key], abs=1e-5), message
                    want = {k: v for k, v in want.items() if k != key}
            assert got == want, message
        assert counts["runs"] == stored["runs"], message
    else:
        assert counts == stored, message

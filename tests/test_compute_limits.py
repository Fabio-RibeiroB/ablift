"""Expensive computations fail fast with clean errors instead of exhausting memory or time."""

import numpy as np
import pytest
from click.testing import CliRunner

from ablift import did as did_module
from ablift import engine as engine_module
from ablift.cli import cli
from ablift.engine import MAX_POSTERIOR_DRAWS, sample_mean_posterior_from_moments
from ablift.planning import _first_day_reaching, bayesian_duration_conversion

CHECKOUT = "examples/checkout_test.csv"  # 3 variants
GEO_COLUMNS = "unit=region,period=week,outcome=sales,treated=live"


def invoke(*args: str):
    return CliRunner().invoke(cli, list(args))


def test_bayesian_samples_over_memory_budget_is_a_clean_error():
    too_many = MAX_POSTERIOR_DRAWS // 3 + 1
    res = invoke("analyze", "--input", CHECKOUT, "--method", "bayesian", "--samples", str(too_many))
    assert res.exit_code == 1
    assert "posterior-draw memory limit" in res.output
    assert f"{MAX_POSTERIOR_DRAWS // 3:,}" in res.output
    assert res.exception is None or isinstance(res.exception, SystemExit)


def test_bootstrap_over_budget_is_a_usage_error(tmp_path):
    rng = np.random.default_rng(1)
    rows = ["variant,revenue"] + [
        f"{v},{x:.2f}" for v in ("a", "b") for x in rng.exponential(10.0, size=5000)
    ]
    path = tmp_path / "rows.csv"
    path.write_text("\n".join(rows) + "\n")
    res = invoke(
        "analyze", "--input", str(path), "--method", "bayesian", "--bootstrap-samples", "1000000"
    )
    assert res.exit_code == 2
    assert "use at most 100,000" in res.output


def test_out_of_memory_becomes_a_clean_error(monkeypatch):
    def boom(*_args, **_kwargs):
        raise MemoryError

    monkeypatch.setattr(engine_module, "analyze", boom)
    res = invoke("analyze", "--input", CHECKOUT, "--method", "bayesian")
    assert res.exit_code == 1
    assert "Ran out of memory" in res.output
    assert "Traceback" not in res.output


def _raise_memory_error(*_args, **_kwargs):
    raise MemoryError


@pytest.mark.parametrize(
    ("module", "name", "args", "needle"),
    [
        (
            did_module,
            "analyze_panel",
            ("did", "examples/geo_panel.csv", "--columns", GEO_COLUMNS),
            "fewer units or periods",
        ),
        (engine_module, "evaluate_srm", ("srm", "--visitors", "500,510"), "fewer visitor counts"),
    ],
)
def test_did_and_srm_out_of_memory_is_a_clean_error(monkeypatch, module, name, args, needle):
    monkeypatch.setattr(module, name, _raise_memory_error)
    res = invoke(*args)
    assert res.exit_code == 1
    assert "Ran out of memory." in res.output and needle in res.output
    assert isinstance(res.exception, SystemExit)


def _conversion_rows(tmp_path, n: int = 200) -> str:
    rows = ["variant,converted"] + [f"{'ab'[i % 2]},{int(i % 7 == 0)}" for i in range(n)]
    path = tmp_path / "rows.csv"
    path.write_text("\n".join(rows) + "\n")
    return str(path)


def test_aa_resamples_above_the_cap_is_a_clean_error(tmp_path):
    res = invoke(
        "analyze",
        _conversion_rows(tmp_path),
        "--method",
        "fixed",
        "--aa",
        "--aa-resamples",
        "10001",
    )
    assert res.exit_code == 1
    assert "--aa-resamples must be an integer from 100 to 10,000." in res.output


def test_aa_resamples_over_the_work_budget_fails_before_resampling(tmp_path):
    res = invoke(
        "analyze",
        _conversion_rows(tmp_path),
        "--method",
        "bayesian",
        "--samples",
        "1000000",
        "--aa",
        "--aa-resamples",
        "1000",
    )
    assert res.exit_code == 1
    assert "200 rows and 2,000,000 posterior draws per resample" in res.output
    assert "use at most 499." in res.output


@pytest.mark.parametrize("target_day", [1, 200])
def test_day_search_matches_linear_scan_with_few_evaluations(target_day):
    days = list(range(1, 366))
    calls = []

    def ships(day: int) -> int:
        calls.append(day)
        return 90 if day >= target_day else 10

    found = _first_day_reaching(0.8, days, ships, 100)
    assert found is not None
    assert (found[0], found[1].estimate) == (target_day, 0.9)
    assert len(set(calls)) <= 2 * 9 + 2  # O(log2 365) days, not 365


def test_day_search_passes_over_a_day_just_under_the_target():
    # Issue #286: day 4 has true assurance 0.7956, just under the 0.8 target (the reference
    # value at 120,000 per arm in the issue). One batch of 300 sims puts it at or above the target
    # about 46% of the time, and even 4,800 sims about 23% of the time.
    truth = {3: 0.60, 4: 0.7956, 5: 0.87}
    for seed in range(40):
        rng = np.random.default_rng(seed)
        found = _first_day_reaching(
            0.8, [3, 4, 5], lambda day, rng=rng: int(rng.binomial(300, truth[day])), 300
        )
        assert found is not None
        day, assurance = found
        assert day == 5
        assert assurance.estimate - 0.8 >= 3 * (0.8 * 0.2 / assurance.sims) ** 0.5


def test_vectorised_nig_draws_match_scalar_distribution():
    rng = np.random.default_rng(0)
    means = np.array([[10.0], [20.0]])
    ss = np.array([[400.0], [900.0]])
    draws = sample_mean_posterior_from_moments(100, means, ss, (2, 200_000), rng)
    scalar = sample_mean_posterior_from_moments(100, 10.0, 400.0, 200_000, rng)
    assert draws.shape == (2, 200_000)
    assert draws[0].mean() == pytest.approx(scalar.mean(), abs=0.01)
    assert draws[0].std() == pytest.approx(scalar.std(), rel=0.02)
    assert draws[1].mean() == pytest.approx(20.0, abs=0.01)


def test_long_bayesian_duration_search_is_fast_and_reports_none():
    plan = bayesian_duration_conversion(0.04, 0.01, 1000, max_days=365)
    assert plan.estimated_days is None

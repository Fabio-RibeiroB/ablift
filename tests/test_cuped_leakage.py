"""A CUPED covariate that explains nearly all of the outcome is flagged and gated (#156)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import statsmodels.api as sm
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.schemas import get_schema
from ablift.stats import (
    COVARIATE_LEAKAGE_R_SQUARED,
    CupedSums,
    compute_cross_fitted_cuped,
    compute_cuped_adjustment,
)

FLAG = "covariate_leakage_suspected"
N = 2000


def _rows(seed: int = 156) -> dict[str, dict[str, np.ndarray]]:
    """Revenue with a real lift of 1.0, a pre-period covariate (R^2 about 0.6), a second weak
    one, an exact copy of the outcome, and a copy with noise at 3% of the outcome's spread."""
    rng = np.random.default_rng(seed)
    arms: dict[str, dict[str, np.ndarray]] = {}
    for name, lift in (("control", 0.0), ("treatment", 1.0)):
        pre = rng.gamma(2.0, 5.0, N)
        revenue = np.round(10.0 + lift + 0.8 * pre + rng.normal(0.0, 4.5, N), 2)
        arms[name] = {
            "revenue": revenue,
            "pre": np.round(pre, 2),
            "tenure": np.round(rng.normal(12.0, 3.0, N), 2),
            "post_outcome": revenue,
            "near_copy": revenue + rng.normal(0.0, 0.03 * revenue.std(), N),
        }
    return arms


@pytest.fixture(scope="module")
def csv_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    arms = _rows()
    columns = ["revenue", "pre", "tenure", "post_outcome", "near_copy"]
    lines = ["variant," + ",".join(columns)]
    for name, data in arms.items():
        lines += [f"{name}," + ",".join(repr(float(data[c][i])) for c in columns) for i in range(N)]
    path = tmp_path_factory.mktemp("leakage") / "rows.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _analyze(csv_path: Path, covariate: str, *extra: str) -> dict:
    args = ["analyze", str(csv_path), "--no-config", "--primary-metric", "arpu"]
    args += ["--columns", "variant=variant,outcome=revenue", "--covariate-column", covariate]
    res = CliRunner().invoke(cli, [*args, *extra])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    schema = "validate-output" if "--validate-only" in extra else "analyze-output"
    assert validate_json_schema(data, get_schema(schema)) == []
    return data


def _cuped(data: dict) -> dict:
    return data["analysis_settings"]["input_interpretation"]["cuped"]


@pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
@pytest.mark.parametrize("covariate", ["post_outcome", "near_copy"])
def test_outcome_as_covariate_is_flagged_and_blocks_ship(
    csv_path: Path, method: str, covariate: str
) -> None:
    data = _analyze(csv_path, covariate, "--method", method, "--recommend")
    assert FLAG in data["risk_flags"]
    assert _cuped(data)[FLAG] is True
    assert _cuped(data)["r_squared"] >= COVARIATE_LEAKAGE_R_SQUARED
    rec = data["recommendation"]
    assert rec["action"] == "investigate_data_quality"
    assert FLAG in rec["risk_flags"]
    assert rec["evidence"] == {"kind": "rule", "value": None}
    if covariate == "post_outcome":
        assert _cuped(data)["covariates_equal_to_outcome"] == ["post_outcome"]
        assert "'post_outcome' holds the outcome's own value on every row" in rec["rationale"]
    else:
        assert "covariates_equal_to_outcome" not in _cuped(data)
        assert "measured after assignment" in rec["rationale"]
    assert "measured before assignment" in rec["next_best_action"]


def test_leakage_alone_gates_when_the_covariate_is_balanced(tmp_path: Path) -> None:
    # No real effect, as in the issue: the copied outcome is balanced, so nothing else fires.
    rng = np.random.default_rng(3)
    lines = ["variant,revenue,post_outcome"]
    for name in ("control", "treatment"):
        lines += [f"{name},{v!r},{v!r}" for v in np.round(rng.gamma(2.0, 5.0, 500), 2).tolist()]
    src = tmp_path / "null.csv"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    data = _analyze(src, "post_outcome", "--method", "fixed", "--recommend")
    assert data["risk_flags"] == [FLAG]
    rec = data["recommendation"]
    assert rec["action"] == "investigate_data_quality"
    assert rec["risk_flags"] == [FLAG]
    assert rec["rationale"].startswith("CUPED covariate 'post_outcome' holds the outcome's own")


@pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
def test_genuine_pre_period_covariate_is_not_flagged(csv_path: Path, method: str) -> None:
    data = _analyze(csv_path, "pre", "--method", method, "--recommend")
    assert 0.5 < _cuped(data)["r_squared"] < 0.7
    assert _cuped(data)[FLAG] is False
    assert data["risk_flags"] == []
    assert data["recommendation"]["action"] == "ship_treatment"


def test_leaked_column_among_several_covariates_is_flagged(csv_path: Path) -> None:
    clean = _analyze(csv_path, "pre,tenure", "--method", "fixed")
    assert _cuped(clean)[FLAG] is False
    assert FLAG not in clean["risk_flags"]
    leaked = _analyze(csv_path, "pre,near_copy", "--method", "fixed")
    assert _cuped(leaked)[FLAG] is True
    assert FLAG in leaked["risk_flags"]


def test_cross_fitted_cuped_flags_leakage(csv_path: Path) -> None:
    leaked = _analyze(csv_path, "near_copy", "--method", "fixed", "--cuped-folds", "5")
    assert _cuped(leaked)["cross_fitted"] is True
    assert _cuped(leaked)[FLAG] is True
    assert FLAG in leaked["risk_flags"]
    clean = _analyze(csv_path, "pre", "--method", "fixed", "--cuped-folds", "5")
    assert _cuped(clean)[FLAG] is False
    assert FLAG not in clean["risk_flags"]


def test_validate_only_and_aa_report_leakage(csv_path: Path) -> None:
    validated = _analyze(csv_path, "post_outcome", "--validate-only")
    assert FLAG in validated["risk_flags"]
    assert validated["cuped"][FLAG] is True

    aa = _analyze(csv_path, "post_outcome", "--method", "fixed", "--aa")
    assert aa["aa_check"]["passed"] is False
    assert FLAG in aa["aa_check"]["reason"]
    assert FLAG in aa["risk_flags"]

    clean = _analyze(csv_path, "pre", "--method", "fixed", "--aa")
    assert FLAG not in clean["aa_check"]["reason"]
    assert FLAG not in clean["risk_flags"]


def test_report_notes_leakage(csv_path: Path, tmp_path: Path) -> None:
    def report(covariate: str) -> str:
        res = CliRunner().invoke(
            cli,
            [
                "analyze",
                str(csv_path),
                "--no-config",
                "--primary-metric",
                "arpu",
                "--method",
                "fixed",
                "--columns",
                "variant=variant,outcome=revenue",
                "--covariate-column",
                covariate,
                "--output",
                str(tmp_path / "out.json"),
                "--report",
                "-",
            ],
        )
        assert res.exit_code == 0, res.output
        return res.output

    leaked = report("near_copy")
    status = next(line for line in leaked.splitlines() if line.startswith("- **Status**"))
    next_step = next(line for line in leaked.splitlines() if line.startswith("- **Next step**"))
    assert "Data quality warning" in status
    assert f"`{FLAG}`" in status
    assert "measured before assignment" in next_step
    assert f"CUPED covariate leakage warning (`{FLAG}`)" in leaked
    assert FLAG not in report("pre")


def _copy_csv(path: Path, arms: dict[str, np.ndarray], blank: np.ndarray | None = None) -> Path:
    """Rows of ``variant,revenue,post_outcome`` with the outcome copied into the covariate,
    left blank where ``blank`` is set."""
    lines = ["variant,revenue,post_outcome"]
    for name, values in arms.items():
        for i, v in enumerate(values.tolist()):
            lines.append(f"{name},{v!r},{'' if blank is not None and blank[i] else repr(v)}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_capping_the_outcome_does_not_hide_a_copied_column(tmp_path: Path) -> None:
    # --winsorize caps the outcome but not the covariate, so on heavy tails the copy
    # explains far less than 99% of the capped outcome.
    rng = np.random.default_rng(123)
    arms = {
        "control": rng.pareto(1.8, 2000) * 10.0,
        "treatment": rng.pareto(1.8, 2000) * 10.0 + 0.5,
    }
    src = _copy_csv(tmp_path / "heavy.csv", arms)
    data = _analyze(src, "post_outcome", "--method", "fixed", "--winsorize", "0.95", "--recommend")
    assert _cuped(data)["r_squared"] < 0.5
    assert _cuped(data)["covariates_equal_to_outcome"] == ["post_outcome"]
    assert FLAG in data["risk_flags"]
    assert data["recommendation"]["action"] == "investigate_data_quality"


def test_blank_cells_do_not_hide_a_copied_column(tmp_path: Path) -> None:
    # --cuped-missing indicator fills blanks with 0, so 2% of blank rows keep all their
    # variance and the copy explains under 99%.
    rng = np.random.default_rng(456)
    arms = {"control": rng.gamma(2.0, 5.0, 2000), "treatment": rng.gamma(2.0, 5.0, 2000) + 0.5}
    src = _copy_csv(tmp_path / "blanks.csv", arms, blank=rng.random(2000) < 0.02)
    data = _analyze(
        src, "post_outcome", "--method", "fixed", "--cuped-missing", "indicator", "--recommend"
    )
    assert _cuped(data)["adjusted_r_squared"] < COVARIATE_LEAKAGE_R_SQUARED
    assert _cuped(data)["covariates_equal_to_outcome"] == ["post_outcome"]
    assert FLAG in data["risk_flags"]
    assert data["recommendation"]["action"] == "investigate_data_quality"


def test_conversion_outcome_copied_into_the_covariate_is_flagged(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    lines = ["variant,converted,pre_converted,copy"]
    for name, rate in (("control", 0.10), ("treatment", 0.12)):
        pre = rng.random(3000) < 0.10
        converted = np.where(rng.random(3000) < 0.6, pre, rng.random(3000) < rate)
        lines += [f"{name},{int(c)},{int(p)},{int(c)}" for c, p in zip(converted, pre, strict=True)]
    src = tmp_path / "conversions.csv"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run(covariate: str) -> dict:
        res = CliRunner().invoke(
            cli,
            ["analyze", str(src), "--no-config", "--method", "fixed"]
            + ["--columns", "variant=variant,outcome=converted", "--covariate-column", covariate],
        )
        assert res.exit_code == 0, res.output
        return json.loads(res.stdout)

    leaked = run("copy")
    assert _cuped(leaked)["covariates_equal_to_outcome"] == ["copy"]
    assert FLAG in leaked["risk_flags"]
    clean = run("pre_converted")
    assert _cuped(clean)[FLAG] is False
    assert clean["risk_flags"] == []


def test_equal_constant_columns_are_not_a_copy(tmp_path: Path) -> None:
    lines = ["variant,revenue,flat,pre"]
    rng = np.random.default_rng(4)
    for name in ("control", "treatment"):
        lines += [f"{name},5.0,5.0,{v!r}" for v in rng.normal(3.0, 1.0, 50).tolist()]
    src = tmp_path / "flat.csv"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")
    data = _analyze(src, "flat,pre", "--method", "fixed")
    assert "covariates_equal_to_outcome" not in _cuped(data)
    assert FLAG not in data["risk_flags"]


def _sums(name: str, y: np.ndarray, x: np.ndarray) -> CupedSums:
    return CupedSums(
        name,
        name == "control",
        int(y.size),
        float(y.sum()),
        float(y @ y),
        float(x.sum()),
        float(x @ x),
        float(x @ y),
    )


def _noisy_copy(rng: np.random.Generator, y: np.ndarray, r_squared: float) -> np.ndarray:
    """A copy of ``y`` plus noise, with exactly ``r_squared`` in-sample."""
    noise = rng.normal(size=y.size)
    yc = y - y.mean()
    noise -= noise.mean()
    noise -= (noise @ yc) / (yc @ yc) * yc
    scale = np.sqrt((1.0 / r_squared - 1.0) * (yc @ yc) / (noise @ noise))
    return y + scale * noise


def test_aggregated_input_flags_the_outcome_as_covariate(tmp_path: Path) -> None:
    arms = _rows()
    variants = []
    for name, data in arms.items():
        y = data["revenue"]
        variants.append(
            {
                "name": name,
                "is_control": name == "control",
                "visitors": N,
                "revenue_sum": float(y.sum()),
                "revenue_sum_squares": float(y @ y),
                "covariate_sum": float(y.sum()),
                "covariate_sum_squares": float(y @ y),
                "outcome_covariate_sum": float(y @ y),
            }
        )
    src = tmp_path / "aggregated.json"
    payload = {
        "experiment_name": "leak",
        "method": "fixed",
        "primary_metric": "arpu",
        "variants": variants,
    }
    src.write_text(json.dumps(payload), encoding="utf-8")
    res = CliRunner().invoke(cli, ["analyze", str(src), "--no-config", "--recommend"])
    assert res.exit_code == 0, res.output
    data = json.loads(res.stdout)
    assert FLAG in data["risk_flags"]
    assert data["recommendation"]["action"] == "investigate_data_quality"


@pytest.mark.parametrize(
    ("r_squared", "flagged"),
    [(0.5, False), (0.9, False), (0.98, False), (0.9895, False), (0.9905, True), (0.9999, True)],
)
def test_threshold_matches_per_arm_ols_from_statsmodels(r_squared: float, flagged: bool) -> None:
    """The flag fires when the per-arm OLS fits (statsmodels) leave at most 1% of the pooled
    within-arm outcome variance, after each arm's degrees-of-freedom correction."""
    rng = np.random.default_rng(11)
    entries = []
    residual = 0.0
    total = 0.0
    for name, n in (("control", 400), ("treatment", 300)):
        y = rng.gamma(2.0, 5.0, n)
        x = 3.0 - 2.0 * _noisy_copy(rng, y, r_squared)
        entries.append(_sums(name, y, x))
        fit = sm.OLS(y, sm.add_constant(x)).fit()
        assert fit.rsquared == pytest.approx(r_squared, abs=1e-9)
        residual += fit.mse_resid * (n - 1)
        total += fit.centered_tss
    assert bool(1.0 - residual / total >= COVARIATE_LEAKAGE_R_SQUARED) is flagged
    _, diag = compute_cuped_adjustment(entries)
    assert diag["r_squared"] == pytest.approx(r_squared, abs=1e-7)
    assert diag[FLAG] is flagged


def test_few_rows_are_judged_on_the_degrees_of_freedom_corrected_share() -> None:
    # Four rows per arm at an in-sample R^2 of 0.992: one slope leaves 2 of 3 degrees of
    # freedom, so the corrected share is 1 - 0.008 * 3 / 2 = 0.988, below the threshold.
    rng = np.random.default_rng(5)
    entries = []
    for name in ("control", "treatment"):
        y = rng.normal(10.0, 2.0, 4)
        entries.append(_sums(name, y, _noisy_copy(rng, y, 0.992)))
    _, diag = compute_cuped_adjustment(entries)
    assert diag["r_squared"] == pytest.approx(0.992, abs=1e-9)
    assert diag[FLAG] is False


def test_constant_outcome_or_covariate_is_not_flagged() -> None:
    rng = np.random.default_rng(2)
    y = rng.normal(5.0, 1.0, 50)
    flat = np.full(50, 3.0)
    for outcome, covariate in ((y, flat), (flat, y), (flat, flat)):
        _, diag = compute_cuped_adjustment(
            [_sums("control", outcome, covariate), _sums("treatment", outcome, covariate)]
        )
        assert diag[FLAG] is False
    _, diag = compute_cross_fitted_cuped(
        [("control", True, y, flat), ("treatment", False, y[::-1].copy(), flat)], n_folds=2
    )
    assert diag[FLAG] is False


@pytest.mark.parametrize(("n", "folds"), [(10, 5), (20, 2), (40, 2)])
def test_cross_fitted_exact_copy_is_flagged_on_small_arms(
    tmp_path: Path, n: int, folds: int
) -> None:
    # Each fold's training-set covariate mean shifts an exact copy's residual by a different
    # constant, which out-of-fold R^2 counts as unexplained; the leakage check must not.
    for seed in range(10):
        rng = np.random.default_rng(seed)
        lines = ["variant,revenue,post_outcome"]
        for arm, mean in (("control", 10.0), ("treatment", 10.5)):
            lines += [f"{arm},{y:.4f},{y:.4f}" for y in np.round(rng.normal(mean, 2.0, n), 4)]
        path = tmp_path / f"copy-{seed}.csv"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        data = _analyze(path, "post_outcome", "--cuped-folds", str(folds))
        assert _cuped(data)["covariate_leakage_suspected"] is True, seed
        assert "covariate_leakage_suspected" in data["risk_flags"], seed


def test_cross_fitted_genuine_covariate_is_not_flagged_on_small_arms(tmp_path: Path) -> None:
    for seed in range(10):
        rng = np.random.default_rng(seed)
        lines = ["variant,revenue,pre"]
        for arm, mean in (("control", 10.0), ("treatment", 10.5)):
            y = rng.normal(mean, 2.0, 40)
            x = _noisy_copy(rng, y, 0.9)
            lines += [f"{arm},{a:.6f},{b:.6f}" for a, b in zip(y, x, strict=True)]
        path = tmp_path / f"pre-{seed}.csv"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        data = _analyze(path, "pre", "--cuped-folds", "2")
        assert _cuped(data)["covariate_leakage_suspected"] is False, seed

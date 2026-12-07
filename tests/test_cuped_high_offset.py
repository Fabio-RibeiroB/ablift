"""Row-level CUPED must not lose precision on covariates with a large constant offset.

Uncentred second moments (``sum(x^2)``) of ``x = 1e9 + z`` need ~60 bits, so the centred
``S_xx`` is unrecoverable from them. Row-level connectors hold the raw rows and centre them.
"""

from __future__ import annotations

import io
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import statsmodels.api as sm
from click.testing import CliRunner
from scipy import stats as scipy_stats

from ablift.cli import cli
from ablift.connectors import build_payload_from_rows
from ablift.engine import analyze, compute_input_hash, parse_payload, validate_analysis_input
from ablift.reporting import build_markdown_report

ARMS = ("control", "treatment")
OFFSETS = (1e9, 1e11)
_RESERVED = "_cuped_row_moments"


def _grid(values: np.ndarray) -> np.ndarray:
    """Snap to multiples of 2^-10, so ``values + 1e11`` is exact in float64."""
    return np.round(values * 1024.0) / 1024.0


def _dataset(
    p: int = 1, *, metric: str = "arpu", n: tuple[int, int] = (900, 1100), seed: int = 41
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    betas = np.array([1.5, -0.7, 0.4])[:p]
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for arm, size in zip(ARMS, n, strict=True):
        x = _grid(rng.standard_normal((size, p)))
        signal = x @ betas + rng.standard_normal(size) + (0.2 if arm == "treatment" else 0.0)
        y = (signal > 0.5).astype(float) if metric == "conversion_rate" else _grid(20.0 + signal)
        out[arm] = (y, x)
    return out


def _rows(
    data: dict[str, tuple[np.ndarray, np.ndarray]], offset: float = 0.0, y_offset: float = 0.0
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for arm, (y, x) in data.items():
        for y_i, x_i in zip(y, x, strict=True):
            row: dict[str, Any] = {"variant": arm, "outcome": repr(float(y_i + y_offset))}
            if y_offset == 0.0 and y_i in (0.0, 1.0):
                row["outcome"] = str(int(y_i))
            for j, value in enumerate(x_i):
                row[f"x{j + 1}"] = repr(float(value + offset))
            rows.append(row)
    return rows


def _payload(rows: list[dict[str, Any]], **defaults: Any) -> dict[str, Any]:
    p = sum(1 for key in rows[0] if key.startswith("x"))
    defaults.setdefault("covariate_column", ",".join(f"x{j + 1}" for j in range(p)))
    defaults.setdefault("method", "fixed")
    return build_payload_from_rows(rows, defaults=defaults)


def _run(rows: list[dict[str, Any]], **defaults: Any) -> dict[str, Any]:
    return analyze(parse_payload(_payload(rows, **defaults))).to_dict()


def _cuped(result: dict[str, Any]) -> dict[str, Any]:
    return result["analysis_settings"]["input_interpretation"]["cuped"]


def _means(cuped: dict[str, Any]) -> list[float]:
    mean = cuped["pooled_covariate_mean"]
    return mean if isinstance(mean, list) else [mean]


def _assert_close(actual: Any, expected: Any, rel: float, path: str) -> None:
    if isinstance(expected, dict):
        assert set(actual) == set(expected), path
        for key in expected:
            _assert_close(actual[key], expected[key], rel, f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, item in enumerate(expected):
            _assert_close(actual[i], item, rel, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=rel, abs=1e-12), path
    else:
        assert actual == expected, path


def _assert_shift_invariant(
    moved: dict[str, Any], base: dict[str, Any], offset: float, *, rel: float = 1e-8
) -> None:
    moved_cuped, base_cuped = dict(_cuped(moved)), dict(_cuped(base))
    assert _means(moved_cuped) == pytest.approx(
        [m + offset for m in _means(base_cuped)], rel=0, abs=2 * np.spacing(offset)
    )
    for diag in (moved_cuped, base_cuped):
        diag.pop("pooled_covariate_mean")
        if "covariates" in diag:
            diag["covariates"] = [
                {k: v for k, v in c.items() if k != "pooled_mean"} for c in diag["covariates"]
            ]
    assert base_cuped["r_squared"] > 0.2
    _assert_close(moved_cuped, base_cuped, rel, "cuped")
    _assert_close(moved["comparisons"], base["comparisons"], rel, "comparisons")
    _assert_close(
        moved["analysis_settings"]["priors"], base["analysis_settings"]["priors"], rel, "priors"
    )
    assert moved["risk_flags"] == base["risk_flags"]


@pytest.mark.parametrize("metric", ["arpu", "conversion_rate"])
@pytest.mark.parametrize("p", [1, 3])
@pytest.mark.parametrize("folds", [None, 5])
@pytest.mark.parametrize("method", ["fixed", "sequential", "bayesian"])
def test_results_do_not_depend_on_the_covariate_offset(
    metric: str, p: int, folds: int | None, method: str
) -> None:
    data = _dataset(p, metric=metric)
    settings: dict[str, Any] = {"method": method, "cuped_folds": folds}
    if method == "bayesian":
        settings["samples"] = 4000
        settings["priors"] = {"nig": {"mu0": 0.0, "kappa0": 0.5, "alpha0": 2.0, "beta0": 1.0}}
        settings["rope"] = [-0.05, 0.05]
    base = _run(_rows(data), **settings)
    for offset in OFFSETS:
        _assert_shift_invariant(_run(_rows(data, offset), **settings), base, offset)


@pytest.mark.parametrize("offset", [0.0, *OFFSETS])
@pytest.mark.parametrize("p", [1, 3])
def test_matches_statsmodels_ancova_and_scipy_at_high_offset(p: int, offset: float) -> None:
    data = _dataset(p)
    y = np.concatenate([data[a][0] for a in ARMS])
    x = np.vstack([data[a][1] for a in ARMS])  # unshifted: the exact reference
    treated = np.repeat([0.0, 1.0], [data[a][0].size for a in ARMS])
    x_c = x - x.mean(axis=0)
    # Interacted ANCOVA (Lin 2013): a slope per arm, the covariates centred on the pooled mean.
    fit = sm.OLS(y, np.column_stack([np.ones_like(y), treated, x_c, treated[:, None] * x_c])).fit()
    slopes = (fit.params[2 : 2 + p], fit.params[2 : 2 + p] + fit.params[2 + p :])
    arms = [treated == 0, treated == 1]
    adjusted = [y[m] - x_c[m] @ b for m, b in zip(arms, slopes, strict=True)]
    # Residual variance on n - 1 - p degrees of freedom, and the treatment arm's share of the
    # variance of the pooled covariate mean under the slope difference d.
    s_x = sum(np.cov(x[m], rowvar=False, ddof=0) * m.sum() for m in arms) / (y.size - 2)
    d = slopes[1] - slopes[0]
    spread = float(d @ np.atleast_2d(s_x) @ d) * arms[1].sum() / y.size
    var_c, var_t = (
        (np.sum((a - a.mean()) ** 2) / (a.size - 1 - p) + extra) / a.size
        for a, extra in zip(adjusted, (0.0, spread), strict=True)
    )
    control, treatment = adjusted
    df = (var_c + var_t) ** 2 / (var_c**2 / (control.size - 1) + var_t**2 / (treatment.size - 1))
    p_value = 2.0 * scipy_stats.t.sf(abs(fit.params[1]) / np.sqrt(var_c + var_t), df)

    result = _run(_rows(data, offset))
    cuped, comp = _cuped(result), result["comparisons"][0]
    assert np.atleast_1d(cuped["theta"]) == pytest.approx(slopes[0], rel=1e-9)
    assert np.atleast_1d(cuped["theta_by_arm"]["treatment"]) == pytest.approx(slopes[1], rel=1e-9)
    assert comp["absolute_lift"] == pytest.approx(fit.params[1], rel=1e-9)
    assert comp["p_value"] == pytest.approx(p_value, rel=1e-8)
    half = scipy_stats.t.ppf(0.975, df) * np.sqrt(var_c + var_t)
    assert comp["ci_low"] == pytest.approx(fit.params[1] - half, rel=1e-8)
    assert comp["ci_high"] == pytest.approx(fit.params[1] + half, rel=1e-8)

    z_p = [
        2.0
        * scipy_stats.norm.sf(
            abs(x[treated == 1, j].mean() - x[treated == 0, j].mean())
            / np.sqrt(sum(x[treated == k, j].var(ddof=1) / np.sum(treated == k) for k in (0, 1)))
        )
        for j in range(p)
    ]
    if p == 1:
        assert cuped["covariate_balance_p_value"] == pytest.approx(z_p[0], rel=1e-8)
    else:
        assert [c["balance_p_value"] for c in cuped["covariates"]] == pytest.approx(z_p, rel=1e-8)
    assert _means(cuped) == pytest.approx(
        x.mean(axis=0) + offset, rel=0, abs=max(2 * np.spacing(offset), 1e-14)
    )


@pytest.mark.parametrize("folds", [None, 5])
@pytest.mark.parametrize("p", [1, 2])
def test_large_outcome_offset_keeps_the_outcome_variance(p: int, folds: int | None) -> None:
    data = _dataset(p)
    base = _run(_rows(data, 1e9), cuped_folds=folds)
    moved = _run(_rows(data, 1e9, y_offset=1e9), cuped_folds=folds)
    for key in ("theta", "r_squared", "variance_reduction_pct"):
        assert _cuped(moved)[key] == pytest.approx(_cuped(base)[key], rel=1e-6), key
    # The reported arm means sit at 1e9, where float64 resolves a lift to about 1e-7.
    for key in ("absolute_lift", "p_value", "ci_low", "ci_high"):
        assert moved["comparisons"][0][key] == pytest.approx(
            base["comparisons"][0][key], rel=1e-4
        ), key


@pytest.mark.parametrize("folds", [None, 5])
@pytest.mark.parametrize("offset", OFFSETS)
def test_high_offset_imbalance_is_detected(offset: float, folds: int | None) -> None:
    data = _dataset(1)
    y, x = data["treatment"]
    data["treatment"] = (y, x + 0.5)
    base = _run(_rows(data), cuped_folds=folds)
    moved = _run(_rows(data, offset), cuped_folds=folds)
    assert _cuped(moved)["covariate_imbalanced"] is True
    assert "covariate_imbalance" in moved["risk_flags"]
    _assert_shift_invariant(moved, base, offset)


@pytest.mark.parametrize("folds", [None, 5])
@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize(
    ("value", "shifted"),
    [(0.1, 0.15), (123456.789, 123456.79), (1e9, 1e9 + 5.0), (1e9, 1e9 + 0.001)],
)
def test_constant_covariate_is_ignored_but_a_shift_is_not(
    value: float, shifted: float, p: int, folds: int | None
) -> None:
    def run(treatment_value: float) -> dict[str, Any]:
        data = _dataset(1, n=(901, 1303))
        for arm, constant in zip(ARMS, (value, treatment_value), strict=True):
            y, x = data[arm]
            column = np.full((y.size, 1), constant)
            data[arm] = (y, column if p == 1 else np.column_stack([x, column]))
        return _cuped(_run(_rows(data), cuped_folds=folds))

    same = run(value)
    assert np.atleast_1d(same["theta"])[-1] == 0.0
    assert _means(same)[-1] == value
    if p == 1:
        assert same["r_squared"] == 0.0
        assert same["covariate_balance_p_value"] == 1.0
    else:
        assert same["covariates"][-1]["balance_p_value"] == 1.0
        assert same["covariate_balance_p_value"] > 0.001
    moved = run(shifted)
    assert moved["covariate_balance_p_value"] == 0.0
    assert moved["covariate_imbalanced"] is True
    assert np.atleast_1d(moved["theta"])[-1] == 0.0


def test_rounding_noise_in_a_computed_constant_is_not_a_shift() -> None:
    data = _dataset(1)
    for arm, constant in zip(ARMS, (0.3, 0.1 + 0.2), strict=True):
        y, _ = data[arm]
        data[arm] = (y, np.full((y.size, 1), constant))
    cuped = _cuped(_run(_rows(data)))
    assert cuped["theta"] == 0.0
    assert cuped["covariate_balance_p_value"] == 1.0


def test_small_real_spread_on_a_huge_offset_is_not_treated_as_constant() -> None:
    data = _dataset(1)
    scaled = {arm: (y, x / 1024.0) for arm, (y, x) in data.items()}
    base = _run(_rows(scaled))
    _assert_shift_invariant(_run(_rows(scaled, 1.7e9)), base, 1.7e9, rel=1e-3)


@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("where", ["input_interpretation", "top"])
def test_json_cannot_supply_row_moments(p: int, where: str) -> None:
    payload = _payload(_rows(_dataset(p)))
    carrier = payload["input_interpretation"].pop(_RESERVED)
    payload["input_interpretation"].pop("_arpu_row_moments", None)
    spoof = {"covariate_origin": carrier.covariate_origin, "arms": carrier.arms}
    plain = json.loads(json.dumps(payload))
    if where == "top":
        plain[_RESERVED] = spoof
        match = _RESERVED
    else:
        plain["input_interpretation"][_RESERVED] = spoof
        match = "reserved for internal row-level"
    with pytest.raises(ValueError, match=match):
        parse_payload(plain)
    res = CliRunner().invoke(cli, ["analyze", "-", "--no-config"], input=json.dumps(plain))
    assert res.exit_code == 1, res.output
    assert _RESERVED in res.output


@pytest.mark.parametrize("p", [1, 2])
def test_row_moments_never_reach_the_output(p: int) -> None:
    inp = parse_payload(_payload(_rows(_dataset(p), 1e9)))
    assert _RESERVED not in inp.input_interpretation
    assert _RESERVED not in json.dumps(analyze(inp).to_dict())
    assert _RESERVED not in json.dumps(validate_analysis_input(inp))


def test_row_moments_must_match_the_variants() -> None:
    inp = parse_payload(_payload(_rows(_dataset(1))))
    inp.variants[0].visitors += 1
    with pytest.raises(ValueError, match="does not match visitors"):
        analyze(inp)


@pytest.mark.parametrize("folds", [None, 5])
@pytest.mark.parametrize("p", [1, 2])
def test_input_hash_includes_the_centred_moments(p: int, folds: int | None) -> None:
    rng = np.random.default_rng(8)
    data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for arm in ARMS:
        half = _grid(rng.standard_normal((200, p)))
        x = np.vstack([half, -half])  # sum(x) is exactly 0, so +z and -z share sum(x)
        data[arm] = (_grid(x @ np.ones(p) + rng.standard_normal(400)), x)
    flipped = {arm: (y, -x) for arm, (y, x) in data.items()}
    plus = _payload(_rows(data, 1e9), cuped_folds=folds)
    minus = _payload(_rows(flipped, 1e9), cuped_folds=folds)
    # Even with identical uncentred aggregates, the two datasets are different inputs.
    minus["variants"] = plus["variants"]
    assert compute_input_hash(parse_payload(plus)) != compute_input_hash(parse_payload(minus))


def _csv_text(rows: list[dict[str, Any]]) -> str:
    keys = list(rows[0])
    return "\n".join([",".join(keys), *(",".join(str(r[k]) for k in keys) for r in rows)]) + "\n"


@pytest.mark.parametrize("p", [1, 2])
def test_cli_csv_stdin_xlsx_validate_aa_state_and_markdown(p: int, tmp_path: Path) -> None:
    openpyxl = pytest.importorskip("openpyxl")
    # openpyxl writes 16 significant digits, so keep 1e9 + x exact at that precision.
    data = {arm: (y, np.round(x * 64.0) / 64.0) for arm, (y, x) in _dataset(p).items()}
    rows = _rows(data, 1e9)
    text = _csv_text(rows)
    csv_path = tmp_path / "offset.csv"
    csv_path.write_text(text, encoding="utf-8")
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.append(list(rows[0]))
    for row in rows:
        sheet.append([row["variant"], *(float(row[k]) for k in list(row)[1:])])
    xlsx_path = tmp_path / "offset.xlsx"
    book.save(xlsx_path)

    covariates = ",".join(f"x{j + 1}" for j in range(p))
    common = ["--no-config", "--method", "fixed", "--covariate-column", covariates]
    expected = _cuped(_run(_rows(data)))["r_squared"]
    runner = CliRunner()

    def invoke(*args: str, **kwargs: Any) -> dict[str, Any]:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res = runner.invoke(cli, ["analyze", *args, *common], **kwargs)
        assert res.exit_code == 0, res.output
        return json.loads(res.stdout)

    for out in (
        invoke(str(csv_path)),
        invoke(str(xlsx_path)),
        invoke("-", "--input-format", "csv", input=io.BytesIO(text.encode())),
    ):
        assert _cuped(out)["r_squared"] == pytest.approx(expected, rel=1e-9)

    checked = invoke(str(csv_path), "--validate-only")
    assert checked["cuped"]["r_squared"] == pytest.approx(expected, rel=1e-9)
    aa = invoke(str(csv_path), "--aa")
    assert aa["aa_check"]["covariate_balanced"] is True

    state = tmp_path / "state.json"
    look = ["analyze", str(csv_path), "--no-config", "--method", "sequential"]
    look += ["--covariate-column", covariates, "--state", str(state)]
    for number in (1, 2):
        res = runner.invoke(cli, look)
        assert res.exit_code == 0, res.output
        out = json.loads(res.stdout)
        assert out["analysis_settings"]["sequential_state"]["look_number"] == number
        assert _cuped(out)["r_squared"] == pytest.approx(expected, rel=1e-9)

    report = build_markdown_report(analyze(parse_payload(_payload(rows))))
    assert "variance reduction=0.00%" not in report
    if p == 2:
        assert "| 1000000000.0" in report or "| 999999999.9" in report


@pytest.mark.parametrize("p", [1, 2])
def test_values_beyond_the_supported_magnitude_still_fail_cleanly(p: int) -> None:
    rows = _rows(_dataset(p))
    rows[0]["x1"] = "1e200"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="supported magnitude|finite number"):
            _run(rows)


@pytest.mark.parametrize("folds", [None, 2])
def test_arm_with_only_blank_outcomes_still_fails_cleanly(folds: int | None) -> None:
    rows = _rows(_dataset(1))
    for row in rows:
        if row["variant"] == "treatment":
            row["outcome"] = ""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match="has a blank outcome in all"):
            _run(rows, cuped_folds=folds, primary_metric="arpu")


@pytest.mark.parametrize("p", [1, 2])
def test_cross_fit_with_no_usable_covariate_reports_exactly_zero_reduction(p: int) -> None:
    # r_squared compares two sums of squares of the same values; they must not differ by an ulp.
    for seed in range(40):
        rng = np.random.default_rng(seed)
        data = {
            arm: (20.0 + rng.standard_normal(n) * 1.7, np.full((n, p), 0.1))
            for arm, n in (("control", 101), ("treatment", 137))
        }
        cuped = _cuped(_run(_rows(data), cuped_folds=5))
        assert cuped["r_squared"] == 0.0, seed
        assert cuped["adjusted_r_squared"] == 0.0, seed
        assert cuped["variance_reduction_pct"] == 0.0, seed


def _analyze_huge(
    tmp_path: Path, *, outcome: str | None, covariate: str | None, p: int, folds: int | None
) -> Any:
    names = [f"x{j + 1}" for j in range(p)]
    lines = [",".join(["variant", "revenue", *names])]
    for arm in ARMS:
        # Six rows: each arm's own slope must leave residual degrees of freedom in 2 folds.
        for i in range(6):
            values = [covariate or str(i * 0.7), *(str(1.0 + i * 0.5) for _ in names[1:])]
            lines.append(",".join([arm, outcome or str(10 + i * 1.5), *values]))
    path = tmp_path / "huge.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args = ["analyze", str(path), "--no-config", "--method", "fixed"]
    args += ["--covariate-column", ",".join(names)]
    if folds is not None:
        args += ["--cuped-folds", str(folds)]
    with warnings.catch_warnings():
        # A huge outcome also overflows the plain revenue sums, with or without CUPED.
        warnings.simplefilter("error" if outcome is None else "ignore", RuntimeWarning)
        res = CliRunner().invoke(cli, args)
    assert res.exit_code == 1, res.output
    assert isinstance(res.exception, SystemExit), repr(res.exception)
    assert "RuntimeWarning" not in res.stderr
    assert "Traceback" not in res.output
    return res


@pytest.mark.parametrize("folds", [None, 2])
@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("value", ["1e200", "-1e308"])
def test_huge_covariates_fail_cleanly(
    value: str, p: int, folds: int | None, tmp_path: Path
) -> None:
    res = _analyze_huge(tmp_path, outcome=None, covariate=value, p=p, folds=folds)
    assert "Variant 'control': covariate_" in res.output


@pytest.mark.parametrize("folds", [None, 2])
@pytest.mark.parametrize("p", [1, 2])
@pytest.mark.parametrize("value", ["1e200", "-1e308"])
def test_huge_outcomes_with_a_covariate_fail_cleanly(
    value: str, p: int, folds: int | None, tmp_path: Path
) -> None:
    res = _analyze_huge(tmp_path, outcome=value, covariate=None, p=p, folds=folds)
    assert "revenue_sum" in res.output

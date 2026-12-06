"""`ablift analyze` on aggregates of extreme magnitude: a clean result or an `Error:` (issue #86).

Every metric (conversion_rate, arpu, ratio, CUPED covariates) and method gets sums anywhere from
1e-300 to the largest double. Each run must either exit 0 with JSON that holds no NaN or
infinity (neither is valid JSON, and the output schema allows only finite numbers), or exit 1
with an `Error:` line. A traceback is never acceptable.
"""

from __future__ import annotations

import json
import sys
import warnings
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner, Result
from hypothesis import example, given
from hypothesis import strategies as st
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.schemas import get_schema
from ablift.stats import CupedSums, compute_cuped_adjustment, ratio_mean_and_var

MAX = sys.float_info.max


def magnitudes(max_exponent: float) -> st.SearchStrategy[float]:
    """Magnitudes spread evenly in log space up to ``10**max_exponent``, plus edge values."""
    edges = [0.0, 1e-300, 5e-324, 1.0, 1e150, 1e154, 1e300, 5e307, MAX]
    values = st.one_of(
        st.floats(min_value=-300.0, max_value=max_exponent).map(lambda e: 10.0**e),
        st.sampled_from([v for v in edges if v <= 10.0**max_exponent]),
    )
    return st.one_of(values, values.map(lambda v: -v))


VISITORS = st.one_of(
    st.integers(min_value=1, max_value=1_000_000),
    st.sampled_from([2, 10, 10**12, 10**18, 10**30, 10**300]),
)

FIELDS = {
    "arpu": ("revenue_sum", "revenue_sum_squares"),
    "ratio": (
        "numerator_sum",
        "numerator_sum_squares",
        "denominator_sum",
        "denominator_sum_squares",
        "numerator_denominator_sum",
    ),
    "conversion_rate": (),
}
CUPED_FIELDS = ("covariate_sum", "covariate_sum_squares", "outcome_covariate_sum")


@st.composite
def payloads(draw: st.DrawFn, max_exponent: float = 308.25) -> dict:
    values = magnitudes(max_exponent)
    metric = draw(st.sampled_from(sorted(FIELDS)))
    method = draw(st.sampled_from(["bayesian", "sequential", "fixed"]))
    cuped = metric != "ratio" and draw(st.booleans())
    # Sums of squares are non-negative in real data, but invalid input must fail cleanly too.
    positive = st.booleans()
    variants = []
    for i in range(draw(st.integers(min_value=2, max_value=3))):
        n = draw(VISITORS)
        row: dict[str, Any] = {"name": f"arm{i}", "is_control": i == 0, "visitors": n}
        if metric == "conversion_rate":
            row["conversions"] = draw(st.integers(min_value=0, max_value=n))
        for field in FIELDS[metric] + (CUPED_FIELDS if cuped else ()):
            value = draw(values)
            row[field] = abs(value) if draw(positive) else value
        variants.append(row)
    payload: dict[str, Any] = {"method": method, "primary_metric": metric, "variants": variants}
    if method == "bayesian":
        payload["samples"] = 1_000
    return payload


def _reject_non_finite(token: str) -> float:
    raise AssertionError(f"non-finite number {token} in the JSON output")


def analyze(payload: dict) -> Result:
    return CliRunner().invoke(cli, ["analyze", "--input", "-"], input=json.dumps(payload))


def check_clean(payload: dict) -> None:
    # A numpy RuntimeWarning would print above the result or the error in a real run.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = analyze(payload)
    assert result.exit_code in (0, 1), result.output
    # Click raised SystemExit itself: no exception escaped from ablift.
    assert result.exception is None or isinstance(result.exception, SystemExit), (
        repr(result.exception),
        result.output,
    )
    assert "Traceback" not in result.output
    if result.exit_code == 1:
        assert result.stderr.startswith("Error: "), result.output
        return
    output = json.loads(result.stdout, parse_constant=_reject_non_finite)
    validate_json_schema(output, get_schema("analyze-output"))


def _arms(metric: str, **fields: float) -> dict:
    return {
        "method": "fixed",
        "primary_metric": metric,
        "variants": [
            {"name": "control", "is_control": True, "visitors": 10, **fields},
            {"name": "treatment", "visitors": 10, **fields},
        ],
    }


ISSUE_86_ARPU = _arms("arpu", revenue_sum=1e300, revenue_sum_squares=MAX)
ISSUE_86_RATIO = _arms(
    "ratio",
    numerator_sum=5e307,
    numerator_sum_squares=5e307,
    denominator_sum=5e307,
    denominator_sum_squares=5e307,
    numerator_denominator_sum=5e307,
)


@pytest.mark.parametrize("method", ["bayesian", "sequential", "fixed"])
@pytest.mark.parametrize("payload", [ISSUE_86_ARPU, ISSUE_86_RATIO], ids=["arpu", "ratio"])
def test_issue_86_huge_sums_give_an_error_naming_the_field(payload: dict, method: str) -> None:
    result = analyze(dict(payload, method=method))
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Traceback" not in result.output
    field = "revenue_sum" if payload["primary_metric"] == "arpu" else "numerator_sum"
    assert result.stderr.startswith("Error: "), result.stderr
    assert field in result.stderr, result.stderr


@example(ISSUE_86_ARPU)
@example(ISSUE_86_RATIO)
@given(payloads())
def test_extreme_magnitudes_never_crash_or_emit_non_finite_json(payload: dict) -> None:
    check_clean(payload)


# Within the supported magnitude almost every input reaches the arithmetic instead of failing
# validation, so this searches the engine itself for overflow, underflow and NaN.
@given(payloads(max_exponent=150.0))
def test_supported_magnitudes_never_crash_or_emit_non_finite_json(payload: dict) -> None:
    check_clean(payload)


# Tiny but valid aggregates whose products of two moments underflow to 0. Dividing by such a
# product raised ZeroDivisionError; dividing by one factor at a time does not.


def test_ratio_variance_with_a_denominator_mean_whose_square_underflows() -> None:
    # Ten users, numerators 1e-200 or 2e-200 and denominators 1e-200: x_bar^2 is 1e-400,
    # which is 0 in doubles, and so was the old divisor n * x_bar^2.
    n, num_sum, den_sum = 10, 1.5e-199, 1e-199
    ratio, var = ratio_mean_and_var(n, num_sum, 0.0, den_sum, 0.0, 0.0)
    assert ratio == pytest.approx(1.5)
    assert var == 0.0


def test_cuped_r_squared_when_the_product_of_sums_of_squares_underflows() -> None:
    # Outcome and covariate around 1e-85 with real spread: each centred sum of squares is
    # about 1e-170, so s_xx * s_yy (about 1e-340) is 0, as is s_xy^2 (the old r^2).
    scale = 1e-85
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    x = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 6.0])

    def sums(name: str, is_control: bool) -> CupedSums:
        ys, xs = y * scale, x * scale
        return CupedSums(
            name,
            is_control,
            len(y),
            float(ys.sum()),
            float((ys * ys).sum()),
            float(xs.sum()),
            float((xs * xs).sum()),
            float((xs * ys).sum()),
        )

    _, diagnostics = compute_cuped_adjustment([sums("control", True), sums("treatment", False)])
    expected = float(np.corrcoef(x, y)[0, 1] ** 2)
    assert diagnostics["r_squared"] == pytest.approx(expected, rel=1e-9)


def test_a_sum_just_past_the_cap_is_quoted_so_it_differs_from_the_cap() -> None:
    payload = _arms("arpu", revenue_sum=1.0000001e150, revenue_sum_squares=1.0)
    result = analyze(payload)
    assert result.exit_code == 1, result.output
    assert "revenue_sum for control is 1.0000001e+150, beyond" in result.stderr, result.stderr


def test_a_count_too_large_to_square_is_reported_as_a_count() -> None:
    payload = _arms("conversion_rate", conversions=5)
    payload["variants"][0]["visitors"] = 10**400
    result = analyze(payload)
    assert result.exit_code == 1, result.output
    assert result.stderr.startswith("Error: visitors for control is a 401-digit integer"), (
        result.stderr
    )
    assert "largest supported count" in result.stderr
    assert "Rescale" not in result.stderr


def test_srm_with_a_count_too_large_to_square_is_an_error_not_a_traceback() -> None:
    result = CliRunner().invoke(
        cli, ["srm", "--input", "-"], input=json.dumps({"visitors": [10**400, 5]})
    )
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "largest supported count" in result.stderr, result.stderr

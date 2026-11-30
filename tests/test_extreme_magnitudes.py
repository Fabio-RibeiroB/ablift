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

import pytest
from click.testing import CliRunner, Result
from hypothesis import example, given
from hypothesis import strategies as st
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.schemas import get_schema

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
        payload["samples"] = 500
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

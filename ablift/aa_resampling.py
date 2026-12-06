"""Repeated A/A resampling (``analyze --aa --aa-resamples N``) on row-level input.

One A/A run cannot show whether an analysis is calibrated on a dataset: a calibrated test
flags ``alpha`` of them anyway, and a miscalibrated one passes most. This reassigns the rows
to arms at random ``N`` times, reruns the configured analysis on each reassignment, and
reports how often each comparison came out significant (with a binomial interval) and
whether its p-values are smaller than uniform (Kohavi, Tang & Xu 2020, ch. 19).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .connectors import _column_codes
from .models import AnalysisInput, AnalysisResult, ComparisonResult
from .parsing import DEFAULT_RANDOM_SEED, _uses_random_seed, resolve_expected_proportions
from .table import Table

Rows = Sequence[dict[str, Any]]

MIN_AA_RESAMPLES = 100
INTERVAL_LEVEL = 0.95
# Standard normal quantile at 0.975, for the two-sided 95% Wilson interval.
_Z = 1.959963984540054
P_VALUE_QUANTILES = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9)
# One-sided Kolmogorov-Smirnov level below which the p-values count as smaller than uniform.
UNIFORMITY_LEVEL = 0.01


def split_resample_seed(payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """The resampling seed, and the payload without it when only the resampling uses it.

    ``random_seed`` (``--random-seed``, default 7) also seeds the reassignments. The engine
    rejects a seed the analysis itself would not use (e.g. ``fixed`` without a bootstrap), so
    such a seed is taken out of the payload here.
    """
    raw = payload.get("random_seed")
    if raw is None:
        return payload, DEFAULT_RANDOM_SEED
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"random_seed must be a non-negative integer, got {raw!r}.")
    interp = payload.get("input_interpretation") or {}
    method = str(payload.get("method") or "bayesian")
    if _uses_random_seed(method, interp, cross_fit_cuped=interp.get("_cuped_cross_fit")):
        return payload, raw
    return {**payload, "random_seed": None}, raw


def check_resample_input(inp: AnalysisInput) -> None:
    """Reject inputs a row-by-row reassignment cannot reproduce."""
    interp = inp.input_interpretation
    if interp.get("source_type") != "row_level":
        raise ValueError(
            "--aa-resamples reassigns rows to arms, so it needs row-level CSV, XLSX, or stdin "
            "input (one row per unit), not aggregated per-variant totals."
        )
    if inp.strata:
        raise ValueError("--aa-resamples cannot be combined with stratified analysis.")
    units = interp.get("unit_checks")
    if units and (units["duplicate_rows"] or units["cross_arm_units"]):
        raise ValueError(
            f"--aa-resamples reassigns rows one at a time, but units in column "
            f"'{units['unit_column']}' have more than one row; aggregate to one row per unit."
        )


def allocate(n: int, proportions: Sequence[float]) -> list[int]:
    """Split ``n`` rows into arms of the expected proportions (largest remainder)."""
    exact = np.asarray(proportions, dtype=float) * n
    sizes = np.floor(exact).astype(np.int64)
    short = n - int(sizes.sum())
    sizes[np.argsort(sizes - exact, kind="stable")[:short]] += 1
    return [int(s) for s in sizes]


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    p = successes / trials
    z2 = _Z * _Z
    denom = 1.0 + z2 / trials
    centre = (p + z2 / (2.0 * trials)) / denom
    half = _Z * math.sqrt(p * (1.0 - p) / trials + z2 / (4.0 * trials * trials)) / denom
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == trials else min(1.0, centre + half)
    return low, high


def ks_below_uniform(p_values: np.ndarray) -> tuple[float, float]:
    """One-sided Kolmogorov-Smirnov test that p-values are no smaller than Uniform(0, 1).

    Returns ``D+ = max(F_n(u) - u)`` and its p-value by the Maag & Dicaire (1971)
    approximation ``exp(-(6 n D+ + 1)^2 / (18 n))``. One-sided, because only p-values that
    are too small produce false positives; a valid but discrete or conservative test (exact
    conversion counts, always-valid p-values) has ``P(p <= u) <= u`` and so is not rejected.
    """
    x = np.sort(np.asarray(p_values, dtype=float))
    n = x.size
    d = max(0.0, float(np.max(np.arange(1, n + 1) / n - x)))
    return d, min(1.0, math.exp(-((6.0 * n * d + 1.0) ** 2) / (18.0 * n)))


def null_p_value(comp: ComparisonResult) -> float:
    """The comparison's unadjusted p-value; for Bayesian ones, ``2 * min(P, 1 - P)``.

    With ``P`` the probability that the treatment beats control, ``2 * min(P, 1 - P) <= alpha``
    is the rule single-run ``--aa`` flags a Bayesian comparison by.
    """
    prob = comp.probability_beats_control
    if prob is not None:
        # Identical zero-variance arms: exact null equality, which --aa does not flag.
        if comp.absolute_lift == 0.0 and comp.ci_low == 0.0 and comp.ci_high == 0.0:
            return 1.0
        return min(1.0, 2.0 * min(prob, 1.0 - prob))
    p = comp.raw_p_value if comp.raw_p_value is not None else comp.p_value
    if p is None:
        raise ValueError(f"The comparison of {comp.treatment} has no p-value to resample.")
    return p


def _calibration(ci_low: float, ci_high: float, alpha: float) -> str:
    if ci_low > alpha:
        return "inflated"
    if ci_high < alpha:
        return "conservative"
    return "consistent"


def _summarize_comparison(
    treatment: str, control: str, p_values: np.ndarray, alpha: float
) -> dict[str, Any]:
    n = int(p_values.size)
    hits = int(np.count_nonzero(p_values <= alpha))
    ci_low, ci_high = wilson_interval(hits, n)
    quantiles = np.quantile(p_values, P_VALUE_QUANTILES)
    ks_statistic, ks_p_value = ks_below_uniform(p_values)
    return {
        "treatment": treatment,
        "control": control,
        "false_positives": hits,
        "false_positive_rate": hits / n,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "calibration": _calibration(ci_low, ci_high, alpha),
        "p_value_quantiles": [
            {"quantile": q, "p_value": float(v)}
            for q, v in zip(P_VALUE_QUANTILES, quantiles, strict=True)
        ],
        "ks_statistic": ks_statistic,
        "ks_p_value": ks_p_value,
        "p_values_too_small": ks_p_value < UNIFORMITY_LEVEL,
    }


def _reason(comparisons: list[dict[str, Any]], resamples: int, alpha: float, method: str) -> str:
    def describe(c: dict[str, Any]) -> str:
        return (
            f"{c['treatment']}: {c['false_positive_rate']:.1%} "
            f"(95% CI {c['ci_low']:.1%} to {c['ci_high']:.1%})"
        )

    inflated = [c for c in comparisons if c["calibration"] == "inflated"]
    if inflated:
        reason = (
            f"A/A resampling failed: across {resamples} random reassignments the false-positive "
            f"rate is above alpha = {alpha:g} for {'; '.join(map(describe, inflated))}. The "
            "analysis flags differences that are not there more often than alpha on this data."
        )
    else:
        reason = (
            f"A/A resampling passed: across {resamples} random reassignments no comparison's "
            f"false-positive rate is above alpha = {alpha:g} "
            f"({'; '.join(map(describe, comparisons))})."
        )
        if method == "sequential":
            reason += " Always-valid p-values are conservative at a single look, as expected."
        elif any(c["calibration"] == "conservative" for c in comparisons):
            reason += " A rate below alpha means the test is conservative, so it loses power."
    too_small = [c["treatment"] for c in comparisons if c["p_values_too_small"]]
    if too_small:
        reason += (
            f" The p-values of {', '.join(too_small)} are smaller than uniform (one-sided "
            f"Kolmogorov-Smirnov p < {UNIFORMITY_LEVEL:g}), so other alpha levels may not be "
            "calibrated; see p_value_quantiles."
        )
    return reason


def resample_aa(
    rows: Rows,
    analyze_rows: Callable[[Rows], AnalysisResult],
    inp: AnalysisInput,
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Reassign ``rows`` to arms ``resamples`` times and summarize ``analyze_rows`` on each.

    ``inp`` is the analysis of the real assignment. Each reassignment shuffles the rows into
    arms of fixed sizes from the expected split (complete randomization), so every arm keeps
    its name and control flag and only the outcomes move. ``analyze_rows`` must run the
    configured analysis with ``aa_mode`` on.
    """
    check_resample_input(inp)
    table = Table.from_rows(rows)
    roles = inp.input_interpretation["column_roles"]
    variant_col = roles["variant"]
    control_col = roles.get("is_control")
    names, codes = _column_codes(table, variant_col)
    named = np.flatnonzero(codes < len(names))
    if named.size < table.n_rows:
        table = table.subset(named)
        codes = codes[named]
    flags = table.columns[control_col].flags() if control_col is not None else None

    # One row per arm carries its variant name (and control flag) into the reassigned rows.
    carriers: list[int] = []
    for variant in inp.variants:
        arm_rows = np.flatnonzero(codes == names.index(variant.name))
        if flags is not None:
            matching = arm_rows[flags[arm_rows] == variant.is_control]
            arm_rows = matching if matching.size else arm_rows
        carriers.append(int(arm_rows[0]))
    sizes = allocate(table.n_rows, resolve_expected_proportions(inp.variants, inp.expected_split))
    if min(sizes) < 2:
        raise ValueError(
            f"--aa-resamples needs at least 2 rows per arm; {table.n_rows} rows split "
            f"{'/'.join(map(str, sizes))}."
        )
    labels = np.repeat(np.asarray(carriers, dtype=np.int64), sizes)
    arm_cols = {variant_col} | ({control_col} if control_col is not None else set())

    rng = np.random.default_rng(seed)
    control = next(v.name for v in inp.variants if v.is_control)
    treatments = [v.name for v in inp.variants if not v.is_control]
    p_values = np.empty((resamples, len(treatments)))
    flagged = 0
    for i in range(resamples):
        assigned = rng.permutation(labels)
        columns = {
            key: col.subset(assigned) if key in arm_cols else col
            for key, col in table.columns.items()
        }
        result = analyze_rows(Table(columns, table.n_rows, table.roles))
        by_treatment = {c.treatment: c for c in result.comparisons}
        p_values[i] = [null_p_value(by_treatment[t]) for t in treatments]
        assert result.aa_check is not None
        flagged += not result.aa_check["null_preserved"]

    comparisons = [
        _summarize_comparison(t, control, p_values[:, j], inp.alpha)
        for j, t in enumerate(treatments)
    ]
    return {
        "resamples": resamples,
        "random_seed": seed,
        "assignment": "complete_randomization",
        "arm_sizes": {v.name: size for v, size in zip(inp.variants, sizes, strict=True)},
        "alpha": inp.alpha,
        "p_value_type": {
            "bayesian": "posterior_two_sided_tail",
            "sequential": "always_valid_p_value",
        }.get(inp.method, "p_value"),
        "interval_method": "wilson",
        "interval_level": INTERVAL_LEVEL,
        "flagged_resamples": flagged,
        "flagged_resample_rate": flagged / resamples,
        "comparisons": comparisons,
        "passed": all(c["calibration"] != "inflated" for c in comparisons),
        "reason": _reason(comparisons, resamples, inp.alpha, inp.method),
    }


def attach_aa_resampling(
    result: AnalysisResult,
    inp: AnalysisInput,
    rows: Rows,
    analyze_rows: Callable[[Rows], AnalysisResult],
    *,
    resamples: int,
    seed: int,
) -> None:
    """Add ``aa_check.resampling`` to an ``aa_mode`` result, and a risk flag if it failed."""
    assert result.aa_check is not None
    summary = resample_aa(rows, analyze_rows, inp, resamples=resamples, seed=seed)
    result.aa_check["resampling"] = summary
    if not summary["passed"] and "aa_resampling_failed" not in result.risk_flags:
        result.risk_flags.append("aa_resampling_failed")

"""Difference-in-differences on a balanced unit x period panel (geo and switchback tests).

The estimator is two-way fixed effects, ``y_it = a_i + g_t + tau * d_it + e_it``. On a balanced
panel it reduces to least squares of the double-demeaned outcome on the double-demeaned
treatment, so nothing here builds the dummy matrix.

Standard errors are cluster-robust by unit with the CR2 small-sample correction, and the t test
uses Bell-McCaffrey (Satterthwaite) degrees of freedom (Pustejovsky & Tipton, 2018). With a
common treatment window this is the unpooled two-sample variance of each unit's mean change.

The same model is refitted once per unit with that unit left out, to show whether one unit
carries the result (MacKinnon, Nielsen & Webb, 2023).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

import numpy as np

from .frequentist import student_t_ppf, student_t_two_sided_p
from .models import SCHEMA_VERSION
from .stats import _krishnamoorthy_yu_df, check_alpha_floor, f_survival
from .table import UsageOptionError, parse_number, variant_name

PANEL_ROLES = ("unit", "period", "outcome", "treated")

_EPS = float(np.finfo(float).eps)
_MAX_MAGNITUDE = 1e150
_FEW_UNITS = 5
_FEW_DF = 4.0
# Small randomized switchbacks often reach a few percent by chance; flag only more than that.
_NEGATIVE_WEIGHT_SHARE = 0.05
# Leave-one-out refits a (units - 1) x periods panel for every unit, so its work grows with
# units^2 x periods whatever the schedule. 3,200 units over 100 periods reach 1e9: about a minute
# for a random switchback, which also rebuilds the design per schedule, and less for a geo panel.
MAX_LEAVE_ONE_OUT_CELLS = 1_000_000_000
_TREATED_WORDS = {"1": True, "true": True, "yes": True, "y": True}
_UNTREATED_WORDS = {"0": False, "false": False, "no": False, "n": False}


@dataclass(frozen=True)
class Panel:
    """A balanced panel: ``outcome`` and ``treated`` are (units, periods) arrays."""

    units: list[str]
    periods: list[str]
    outcome: np.ndarray
    treated: np.ndarray


def _treated_flag(value: Any, where: str) -> bool:
    if isinstance(value, bool):
        return value
    text = "" if value is None else str(value).strip().lower()
    words = {**_TREATED_WORDS, **_UNTREATED_WORDS}
    if text in words:
        return words[text]
    number = parse_number(text)
    if number in (0.0, 1.0):
        return number == 1.0
    raise ValueError(f"'treated' must be 0 or 1 (or true/false) {where}, got {value!r}.")


def _period_text(value: Any) -> str:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return "" if value is None else str(value).strip()


def _period_keys(labels: Sequence[str]) -> list[Any]:
    """Sort keys for period labels: all finite numbers, or all ISO 8601 dates or datetimes."""
    numbers = [parse_number(label) for label in labels]
    if None not in numbers:
        return numbers
    try:
        stamps = [datetime.fromisoformat(label) for label in labels]
    except ValueError:
        stamps = []
    if stamps and len({s.tzinfo is None for s in stamps}) == 1:
        return stamps
    raise ValueError(
        "Periods must all be numbers or all ISO 8601 dates (YYYY-MM-DD, optionally with a time "
        "and either all with or all without a UTC offset), so they can be put in order."
    )


def _pre_period_times(labels: Sequence[str]) -> np.ndarray:
    """Centered times of the pre-periods, in units of their average spacing.

    Evenly spaced periods get 0, 1, 2, ... (centered) as they always have; uneven ones keep
    their real gaps, so a slope is per average pre-period step either way. The gaps are
    exact decimals, so huge, tiny or long-decimal labels neither overflow nor look uneven.
    """
    keys = _period_keys(labels)
    if isinstance(keys[0], datetime):
        elapsed = [Decimal((k - keys[0]) // timedelta(microseconds=1)) for k in keys]
    else:
        elapsed = [Decimal(label.strip()) - Decimal(labels[0].strip()) for label in labels]
    steps = [b - a for a, b in zip(elapsed, elapsed[1:], strict=False)]
    n = len(labels)
    # Labels written from binary floats (0.30000000000000004) are evenly spaced too.
    if max(steps) - min(steps) <= Decimal("1e-9") * max(abs(step) for step in steps):
        return np.arange(n) - (n - 1) / 2.0
    time = np.array([float(e * (n - 1) / elapsed[-1]) for e in elapsed])
    return time - time.mean()


def build_panel(rows: Sequence[Mapping[str, Any]], columns: Mapping[str, str]) -> Panel:
    """Validate long-format rows (one per unit and period) into a balanced ``Panel``."""
    if not rows:
        raise ValueError("Panel input has no data rows.")
    first = rows[0]
    missing = [f"{role} ({columns[role]!r})" for role in PANEL_ROLES if columns[role] not in first]
    if missing:
        raise UsageOptionError(
            f"Panel input is missing column(s) {', '.join(missing)}; map your headers with "
            "--columns unit=...,period=...,outcome=...,treated=...."
        )

    units: list[str] = []
    labels: list[str] = []
    outcomes: list[float] = []
    treated: list[bool] = []
    for number, row in enumerate(rows, start=1):
        where = f"in data row {number}"
        unit = variant_name(row.get(columns["unit"]))
        label = _period_text(row.get(columns["period"]))
        if not unit or not label:
            raise ValueError(f"'unit' and 'period' must not be blank {where}.")
        cell = row.get(columns["outcome"])
        value = parse_number(cell)
        if value is None:
            raise ValueError(
                f"'outcome' (column {columns['outcome']!r}) must be a finite number {where}, "
                f"got {cell!r}."
            )
        if abs(value) > _MAX_MAGNITUDE:
            raise ValueError(f"'outcome' {where} is larger than {_MAX_MAGNITUDE:g} in magnitude.")
        units.append(unit)
        labels.append(label)
        outcomes.append(value)
        treated.append(_treated_flag(row.get(columns["treated"]), where))

    distinct_labels = list(dict.fromkeys(labels))
    key_of = dict(zip(distinct_labels, _period_keys(distinct_labels), strict=True))
    label_of: dict[Any, str] = {}
    for label in distinct_labels:
        label_of.setdefault(key_of[label], label)  # "1" and "1.0" are one period
    ordered = sorted(label_of)
    period_index = {key: j for j, key in enumerate(ordered)}
    unit_names = list(dict.fromkeys(units))
    unit_index = {name: i for i, name in enumerate(unit_names)}

    cells: dict[tuple[int, int], int] = {}
    for n, (unit, label) in enumerate(zip(units, labels, strict=True)):
        cell = (unit_index[unit], period_index[key_of[label]])
        if cell in cells:
            raise ValueError(
                f"Unit {unit!r} has more than one row for period {label!r} (data rows "
                f"{cells[cell] + 1} and {n + 1}); aggregate to one row per unit and period."
            )
        cells[cell] = n

    shape = (len(unit_names), len(ordered))
    if len(cells) != shape[0] * shape[1]:
        for i, name in enumerate(unit_names):
            for j, key in enumerate(ordered):
                if (i, j) not in cells:
                    raise ValueError(
                        f"The panel is unbalanced: unit {name!r} has no row for period "
                        f"{label_of[key]!r}. Every unit needs every period ({shape[0]} units x "
                        f"{shape[1]} periods, {len(cells)} rows found); fill the gaps or drop "
                        "the unit or period."
                    )
    y = np.empty(shape)
    d = np.empty(shape, dtype=bool)
    for (i, j), n in cells.items():
        y[i, j] = outcomes[n]
        d[i, j] = treated[n]
    return Panel(unit_names, [label_of[key] for key in ordered], y, d)


def _check_leave_one_out_size(panel: Panel) -> None:
    n_units, n_periods = panel.treated.shape
    cells = n_units * n_units * n_periods
    if cells > MAX_LEAVE_ONE_OUT_CELLS:
        raise ValueError(
            f"The leave-one-out check would refit the panel once per unit: {n_units:,} refits "
            f"of {n_units - 1:,} units x {n_periods:,} periods ({cells:,} cells in all), over the "
            f"limit of {MAX_LEAVE_ONE_OUT_CELLS:,}. Aggregate units into fewer, larger clusters "
            "or periods into coarser ones (for example hours into days)."
        )


def _demean(a: np.ndarray) -> np.ndarray:
    """Remove unit and period means from a balanced (units, periods) array."""
    a = a - a.mean(axis=1, keepdims=True)
    return a - a.mean(axis=0, keepdims=True)


def _design(panel: Panel) -> str:
    """``common_timing`` (one treated group on one schedule, with a never-treated group and a
    pre-period) or ``switchback``. Staggered adoption and unidentified designs are errors."""
    d = panel.treated
    n_units, n_periods = d.shape
    if n_units < 4 or n_periods < 2:
        raise ValueError(
            f"DiD needs at least 4 units and 2 periods, got {n_units} units and "
            f"{n_periods} periods. Each row is one unit (region, store, market) in one period; "
            "aggregate customer- or event-level rows to that first, and note that a test with "
            "one treated and one control region cannot give a valid standard error."
        )
    if not d.any():
        raise ValueError("No row is treated: 'treated' is 0 everywhere.")
    if (d == d[:, :1]).all():
        raise ValueError(
            "'treated' never changes within a unit, so there is no before/after contrast. If "
            "the test started in the first period, add periods from before launch, with "
            "'treated' 0 for every unit. If 'treated' marks the treated group, mark it 1 only "
            "from launch onward."
        )
    if (d == d[:1, :]).all():
        raise ValueError(
            "Every unit has the same 'treated' schedule, so it cannot be told apart from the "
            "period effects. DiD needs units treated and untreated in the same period. "
            "'treated' marks unit-periods that received treatment (treated unit AND after "
            "launch), not a post-period flag shared by every unit."
        )
    ever = d.any(axis=1)
    schedules = np.unique(d[ever], axis=0)
    if len(schedules) == 1 and not ever.all() and not schedules[0, 0]:
        return "common_timing"
    changes = d[:, 1:] != d[:, :-1]
    if (changes.sum(axis=1) <= 1).all():
        # Each unit switches at most once: on (adoption) or off (rollback), never back.
        switched = changes.any(axis=1)
        times = sorted({int(j) + 1 for j in np.argmax(changes[switched], axis=1)})
        always = d.all(axis=1)  # treated throughout: it adopted before the first period
        if len(times) > 1 or always.any():
            raise ValueError(
                "Staggered adoption or rollback is not supported: units switch treatment once, "
                f"at different times ({', '.join(repr(panel.periods[j]) for j in times[:5])}"
                f"{', or before the first period' if always.any() else ''}), "
                "where two-way fixed effects can be badly biased. Analyse one cohort at a "
                "time against units whose treatment never changes."
            )
    return "switchback"


@dataclass(frozen=True)
class _Weights:
    """What the treatment schedule alone determines, whatever the outcomes are."""

    d: np.ndarray  # double-demeaned treatment
    s: float  # sum of d squared
    c: np.ndarray  # CR2 adjustment of each unit's score
    df: float
    negative_weight_share: float


@dataclass(frozen=True)
class _Fit:
    estimate: float
    standard_error: float
    df: float
    zero_variance: bool
    negative_weight_share: float


def _design_weights(panel: Panel) -> _Weights:
    """CR2 weights, Bell-McCaffrey df and negative-weight share; unidentified effects raise."""
    d = _demean(panel.treated.astype(float))
    n_units = d.shape[0]
    s = float(np.sum(d * d))
    if s <= 1e-9:
        raise ValueError(
            "'treated' is explained entirely by the unit and period effects, so the effect is "
            "not identified."
        )
    leverage = np.sum(d * d, axis=1)
    informative = leverage > 1e-12 * s
    denom = 1.0 - 1.0 / n_units - leverage / s
    if np.any(informative & (denom <= 1e-9)):
        i = int(np.argmax(informative & (denom <= 1e-9)))
        lone = panel.units[i]
        if not panel.treated[i].any():
            raise ValueError(
                f"Unit {lone!r} is the only never-treated unit, so it alone sets the comparison "
                "and no cluster-robust standard error exists. DiD needs at least two treated and "
                "two untreated units: add more untreated units as controls."
            )
        raise ValueError(
            f"Unit {lone!r} alone determines the effect, so no cluster-robust standard error "
            "exists. DiD needs at least two treated and two untreated units. With a single "
            "treated unit (one state or city), use synthetic control or a placebo test across "
            "the untreated units instead; ablift does not do these."
        )
    c = np.where(informative, 1.0 / np.sqrt(np.where(informative, denom, 1.0)), 0.0)

    # Bell-McCaffrey df = tr(P)^2 / tr(P^2) with P = diag(delta) - W W', where tr(P) = s.
    delta = c * c * leverage
    w = np.column_stack([c[:, None] * d / math.sqrt(n_units), c * leverage / math.sqrt(s)])
    # ||W'W||_F = ||WW'||_F, so build whichever product is smaller.
    gram = w.T @ w if w.shape[1] <= w.shape[0] else w @ w.T
    trace_sq = float(np.sum(delta**2) - 2.0 * np.sum(delta * np.sum(w * w, axis=1)))
    trace_sq += float(np.vdot(gram, gram))
    df = s * s / trace_sq
    # Treated cells with a negative demeaned treatment get negative weight in the estimate.
    negative = max(0.0, float(-np.sum(d[panel.treated & (d < -1e-12)])) / s)
    return _Weights(d, s, c, df, negative)


def _changes(panel: Panel) -> tuple[np.ndarray, float]:
    """Each unit's outcome relative to its first period, and the rounding noise in those values.

    Subtracting the first value is absorbed by the unit fixed effect and keeps precision when
    units sit at large, different levels.
    """
    changes = panel.outcome - panel.outcome[:, :1]
    # Rounding already in the stored values, plus that of the arithmetic on their changes.
    largest = float(np.abs(panel.outcome).max())
    return changes, _EPS * (largest + 16.0 * float(np.abs(changes).max()))


def _no_residual_variation(panel: Panel) -> bool:
    """Do all units move identically over time (a constant outcome included)?

    Unit and period effects then explain every value, so no standard error can exist. This
    needs no look at the treatment, which makes it safe for ``validate_panel``.
    """
    changes, noise = _changes(panel)
    return bool(np.ptp(changes, axis=0).max() <= noise)


def _fit(panel: Panel, weights: _Weights) -> _Fit:
    """Two-way fixed-effects estimate with its CR2 standard error and Bell-McCaffrey df."""
    d, s = weights.d, weights.s
    changes, noise = _changes(panel)
    y = _demean(changes)
    tau = float(np.sum(d * y)) / s
    residual = y - tau * d
    scores = weights.c * np.sum(d * residual, axis=1)
    se = math.sqrt(float(np.sum(scores * scores))) / s
    rounding = noise * float(np.abs(d).sum()) / s
    zero_variance = se <= rounding or _no_residual_variation(panel)
    return _Fit(tau, se, weights.df, zero_variance, weights.negative_weight_share)


def _group_df(n1: int, n2: int) -> float:
    """Bell-McCaffrey df of a two-group comparison: it depends on the group sizes only.

    Welch's df, estimated from the sample variances, rejects far too often when one group is
    tiny and happens to look quiet. This df is at least the smaller size minus 1.
    """
    w1, w2 = 1.0 / n1, 1.0 / n2
    return (w1 + w2) ** 2 / (w1 * w1 / (n1 - 1) + w2 * w2 / (n2 - 1))


def _pre_trend(panel: Panel, alpha: float) -> dict[str, Any]:
    """Did the treated and never-treated groups move in parallel before treatment?

    Two tests on unit-level pre-period data: an unequal-variance t test of each unit's linear
    slope (the same CR2 errors and Bell-McCaffrey df as the effect), and,
    when there are enough units, a Hotelling T^2 test that the group gap is the same in every
    pre-period (which also catches a one-period jump). The p-value is Bonferroni-adjusted.
    """
    ever = panel.treated.any(axis=1)
    start = int(np.argmax(panel.treated[ever][0]))
    report: dict[str, Any] = {
        "status": "not_testable",
        "n_pre_periods": start,
        "p_value": None,
        "slope_difference": None,
        "slope_p_value": None,
        "joint_p_value": None,
        "reason": None,
    }
    if start < 2:
        report["reason"] = "Testing pre-trends needs at least 2 periods before treatment."
        return report

    raw = panel.outcome[:, :start]
    y = raw - raw[:, :1]
    rounding = _EPS * (float(np.abs(raw).max()) + 64.0 * float(np.abs(y).max()))
    time = _pre_period_times(panel.periods[:start])
    slopes = y @ time / float(time @ time)
    groups = [slopes[ever], slopes[~ever]]
    difference = float(groups[0].mean() - groups[1].mean())
    df = _group_df(groups[0].size, groups[1].size)
    parts = [float(g.var(ddof=1)) / g.size for g in groups]
    se = math.sqrt(sum(parts))
    if se <= rounding:
        slope_p = 1.0 if abs(difference) <= rounding else 0.0
    else:
        slope_p = student_t_two_sided_p(difference / se, df)
    p_values = [slope_p]

    q = start - 1
    joint_p = None
    smallest = int(min(ever.sum(), (~ever).sum()))
    # With fewer than 2q units in a group the covariance of q changes is too poorly
    # estimated: simulations with unequal group variances then reject far above alpha.
    if q >= 2 and smallest >= 2 * q:
        changes = y[:, :-1] - y[:, -1:]
        arms = [changes[ever], changes[~ever]]
        covariances = [np.cov(a, rowvar=False) / len(a) for a in arms]
        total = covariances[0] + covariances[1]
        eigenvalues, eigenvectors = np.linalg.eigh(total)
        if eigenvalues[0] > max(1e-12 * eigenvalues[-1], rounding * rounding):
            whiten = eigenvectors / np.sqrt(eigenvalues)
            gap = whiten.T @ (arms[0].mean(axis=0) - arms[1].mean(axis=0))
            # The smaller of the design df and the Krishnamoorthy-Yu df estimated from the
            # data: the first guards against a tiny quiet group, the second a tiny noisy one.
            estimated = _krishnamoorthy_yu_df(
                [(whiten.T @ v @ whiten, len(a)) for v, a in zip(covariances, arms, strict=True)]
            )
            nu = min(df, estimated)
            if nu - q + 1 > 0:
                f_stat = (nu - q + 1) / (nu * q) * float(gap @ gap)
                joint_p = f_survival(f_stat, q, nu - q + 1)
                p_values.append(joint_p)

    p_value = min(1.0, len(p_values) * min(p_values))
    report.update(
        status="failed" if p_value < alpha else "passed",
        p_value=p_value,
        slope_difference=difference,
        slope_p_value=slope_p,
        joint_p_value=joint_p,
    )
    if joint_p is None:
        report["reason"] = (
            "Only the linear-slope test ran: the joint test needs at least 3 pre-periods, at "
            "least 2 x (pre-periods - 1) units in each group, and pre-period changes that vary."
        )
    return report


def _normalise(panel: Panel, alpha: float) -> tuple[Panel, float]:
    """Check ``alpha`` and the outcomes; return the panel rescaled to near 1, and the scale."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha!r}.")
    check_alpha_floor(alpha)
    largest = float(np.abs(panel.outcome).max())
    if not largest <= _MAX_MAGNITUDE:  # also catches NaN
        raise ValueError(f"Outcomes must be finite and at most {_MAX_MAGNITUDE:g} in magnitude.")
    # Work near 1 so that squares neither underflow nor overflow. A power of two is exact.
    scale = math.ldexp(1.0, math.frexp(largest)[1] - 1) if largest > 0.0 else 1.0
    return replace(panel, outcome=panel.outcome / scale), scale


def _pre_trend_report(panel: Panel, design: str, alpha: float, scale: float) -> dict[str, Any]:
    """The ``pre_trend`` object, with the slope difference in the outcome's own unit."""
    if design != "common_timing":
        return {
            "status": "not_applicable",
            "n_pre_periods": None,
            "p_value": None,
            "slope_difference": None,
            "slope_p_value": None,
            "joint_p_value": None,
            "reason": "Units do not share one treatment schedule with a never-treated group.",
        }
    report = _pre_trend(panel, alpha)
    if report["slope_difference"] is not None:
        report["slope_difference"] *= scale
    return report


def _panel_summary(panel: Panel, design: str, negative_weight_share: float) -> dict[str, Any]:
    ever = panel.treated.any(axis=1)
    start = None
    if design == "common_timing":
        start = panel.periods[int(np.argmax(panel.treated[ever][0]))]
    return {
        "n_units": len(panel.units),
        "n_periods": len(panel.periods),
        "n_observations": int(panel.outcome.size),
        "n_ever_treated_units": int(ever.sum()),
        "n_never_treated_units": int((~ever).sum()),
        "n_treated_observations": int(panel.treated.sum()),
        "first_period": panel.periods[0],
        "last_period": panel.periods[-1],
        "treatment_start": start,
        "negative_weight_share": negative_weight_share,
    }


def _risk_flags(
    summary: Mapping[str, Any], pre_trend: Mapping[str, Any], df: float, zero_variance: bool
) -> list[str]:
    smallest = min(summary["n_ever_treated_units"], summary["n_never_treated_units"])
    # Only a common_timing design has a treatment start.
    few_in_a_group = summary["treatment_start"] is not None and smallest < _FEW_UNITS
    flags = []
    if pre_trend["status"] == "failed":
        flags.append("pre_trend_violation")
    if pre_trend["status"] == "not_testable":
        flags.append("pre_trend_untested")
    if df < _FEW_DF or few_in_a_group:
        flags.append("few_clusters")
    if zero_variance:
        flags.append("zero_variance")
    if summary["negative_weight_share"] > _NEGATIVE_WEIGHT_SHARE:
        flags.append("negative_weights")
    return flags


def validate_panel(panel: Panel, *, alpha: float = 0.05) -> dict[str, Any]:
    """The ``ablift did --validate-only`` result (``ablift schema did-validate-output``).

    Checks that the effect is identified and runs the diagnostics that need no effect estimate.
    ``zero_variance`` is raised here only when all units move identically over time;
    ``analyze_panel`` also raises it when the model fits the panel exactly with the treatment.
    """
    _check_leave_one_out_size(panel)
    panel, scale = _normalise(panel, alpha)
    design = _design(panel)
    weights = _design_weights(panel)
    summary = _panel_summary(panel, design, weights.negative_weight_share)
    pre_trend = _pre_trend_report(panel, design, alpha, scale)
    return {
        "schema_version": SCHEMA_VERSION,
        "valid": True,
        "method": "did",
        "design": design,
        "alpha": alpha,
        "panel": summary,
        "pre_trend": pre_trend,
        "risk_flags": _risk_flags(summary, pre_trend, weights.df, _no_residual_variation(panel)),
    }


def _inference(fit: _Fit, alpha: float) -> dict[str, Any]:
    """The estimate with its standard error, t test and interval, on the fitted panel's scale."""
    result: dict[str, Any] = {
        "estimate": fit.estimate,
        "standard_error": 0.0 if fit.zero_variance else fit.standard_error,
        "df": fit.df,
        "t_statistic": None,
        "p_value": None,
        "ci_low": None,
        "ci_high": None,
        "significant": False,
    }
    if not fit.zero_variance:
        t_stat = fit.estimate / fit.standard_error
        p_value = student_t_two_sided_p(t_stat, fit.df)
        margin = student_t_ppf(1.0 - alpha / 2.0, fit.df) * fit.standard_error
        result.update(
            t_statistic=t_stat,
            p_value=p_value,
            ci_low=fit.estimate - margin,
            ci_high=fit.estimate + margin,
            significant=p_value < alpha,
        )
    return result


def _leave_one_out(panel: Panel, effect: Mapping[str, Any], alpha: float) -> dict[str, Any]:
    """Refit without each unit in turn: does the result rest on one unit?

    ``panel`` is in the outcome's unit, not rescaled: each reduced panel gets its own scale, since
    the dropped unit may be the one that set it. ``effect`` is the full-panel effect. A unit is skipped when the panel
    without it no longer identifies the effect with a cluster-robust standard error (for one
    treatment window, fewer than 2 treated or 2 never-treated units left) or has an unsupported
    design.

    The design and its weights depend on the treatment alone, so they are built once per distinct
    schedule of the dropped unit and reordered for each unit that shares it. Units are visited
    one schedule at a time, so only one schedule's weights are held: a random switchback, where
    nearly every unit has its own schedule, would otherwise keep one (N-1) x T matrix per unit.
    """
    n_units = len(panel.units)
    _, schedule = np.unique(panel.treated, axis=0, return_inverse=True)
    schedule = schedule.reshape(-1)  # NumPy 2.0.0 returns (n, 1)
    by_unit: list[dict[str, Any] | None] = [None] * n_units
    current, first, built = -1, -1, None
    for i in (int(i) for i in np.argsort(schedule, kind="stable")):
        unit = panel.units[i]
        keep = np.arange(n_units) != i
        reduced = Panel(
            [name for j, name in enumerate(panel.units) if j != i],
            panel.periods,
            panel.outcome[keep],
            panel.treated[keep],
        )
        if int(schedule[i]) != current:
            current, first = int(schedule[i]), i
            try:
                _design(reduced)
                built = _design_weights(reduced)
            except ValueError:
                built = None
        if built is None:
            continue
        # Unit ``first`` takes unit i's place among the rows built without ``first``.
        rows = np.where(np.arange(n_units) == first, i, np.arange(n_units))[keep]
        rows = rows - (rows > first)
        weights = replace(built, d=built.d[rows], c=built.c[rows])
        try:
            reduced, scale = _normalise(reduced, alpha)
            inference = _inference(_fit(reduced, weights), alpha)
        except ValueError:
            continue
        names = ("estimate", "standard_error", "df", "p_value", "ci_low", "ci_high", "significant")
        refit: dict[str, Any] = {"unit": unit, **{name: inference[name] for name in names}}
        for name in ("estimate", "standard_error", "ci_low", "ci_high"):
            if refit[name] is not None:
                refit[name] *= scale
        if all(math.isfinite(v) for v in refit.values() if isinstance(v, float)):
            by_unit[i] = refit
    refits = [refit for refit in by_unit if refit is not None]
    skipped = [unit for unit, refit in zip(panel.units, by_unit, strict=True) if refit is None]

    estimate, significant = effect["estimate"], effect["significant"]
    estimates = [refit["estimate"] for refit in refits]
    influential = None
    if refits:
        influential = refits[int(np.argmax([abs(e - estimate) for e in estimates]))]
    overturning = []
    if significant:
        # A refit has one unit fewer, so it loses significance easily: with 3 treated units it
        # usually does even when the dropped unit is typical. Count it only when the estimate
        # itself moved inside the full panel's margin, or flipped sign.
        margin = effect["ci_high"] - estimate
        for refit in refits:
            flipped = refit["estimate"] * estimate < 0.0
            moved = not refit["significant"] and abs(refit["estimate"]) < margin
            if flipped or moved:
                overturning.append(refit["unit"])
    elif effect["p_value"] is not None:
        # The other direction: an inconclusive result that one unit decides (#310). Dropping
        # one of many ordinary units nudges a borderline p-value below alpha by chance, so a
        # significant refit counts only when its interval also excludes the full-panel estimate.
        for refit in refits:
            low, high = refit["ci_low"], refit["ci_high"]
            excludes = low is not None and high is not None and not low <= estimate <= high
            if refit["significant"] and excludes:
                overturning.append(refit["unit"])
    return {
        "n_refits": len(refits),
        "skipped_units": skipped,
        "estimate_min": min(estimates, default=None),
        "estimate_max": max(estimates, default=None),
        "most_influential_unit": None if influential is None else influential["unit"],
        "estimate_without_most_influential": (
            None if influential is None else influential["estimate"]
        ),
        "sign_changes": any(e * estimate < 0.0 for e in estimates),
        "significance_changes": any(refit["significant"] != significant for refit in refits),
        "overturning_units": overturning,
        "refits": refits,
    }


def analyze_panel(panel: Panel, *, alpha: float = 0.05) -> dict[str, Any]:
    """The ``ablift did`` result for a validated panel (``ablift schema did-output``)."""
    _check_leave_one_out_size(panel)
    raw = panel
    panel, scale = _normalise(panel, alpha)
    design = _design(panel)
    fit = _fit(panel, _design_weights(panel))
    treated_mean = float(panel.outcome[panel.treated].mean())
    counterfactual = treated_mean - fit.estimate

    effect: dict[str, Any] = {
        **_inference(fit, alpha),
        "treated_mean": treated_mean,
        "counterfactual_mean": counterfactual,
        "relative_lift": None,
    }
    if counterfactual > 64.0 * _EPS * float(np.abs(panel.outcome).max()):
        effect["relative_lift"] = fit.estimate / counterfactual

    summary = _panel_summary(panel, design, fit.negative_weight_share)
    pre_trend = _pre_trend_report(panel, design, alpha, scale)
    flags = _risk_flags(summary, pre_trend, fit.df, fit.zero_variance)

    # Back to the outcome's unit.
    in_unit = ("estimate", "standard_error", "ci_low", "ci_high")
    for name in (*in_unit, "treated_mean", "counterfactual_mean"):
        if effect[name] is not None:
            effect[name] *= scale
    for name, value in effect.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"The panel is too extreme to analyse: {name} is not finite.")

    leave_one_out = _leave_one_out(raw, effect, alpha)
    if leave_one_out["overturning_units"]:
        flags.append("influential_unit")

    return {
        "schema_version": SCHEMA_VERSION,
        "method": "did",
        "design": design,
        "alpha": alpha,
        "standard_error_type": "cluster_robust_cr2",
        "effect": effect,
        "panel": summary,
        "pre_trend": pre_trend,
        "leave_one_out": leave_one_out,
        "risk_flags": flags,
    }

"""Difference-in-differences on a balanced unit x period panel (geo and switchback tests).

The estimator is two-way fixed effects, ``y_it = a_i + g_t + tau * d_it + e_it``. On a balanced
panel it reduces to least squares of the double-demeaned outcome on the double-demeaned
treatment, so nothing here builds the dummy matrix.

Standard errors are cluster-robust by unit with the CR2 small-sample correction, and the t test
uses Bell-McCaffrey (Satterthwaite) degrees of freedom (Pustejovsky & Tipton, 2018). With a
common treatment window this is the unpooled two-sample variance of each unit's mean change.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Any

import numpy as np

from .engine import student_t_ppf, student_t_two_sided_p
from .models import SCHEMA_VERSION
from .stats import _krishnamoorthy_yu_df, f_survival
from .table import UsageOptionError, to_finite_float, variant_name

PANEL_ROLES = ("unit", "period", "outcome", "treated")

_EPS = float(np.finfo(float).eps)
_MAX_MAGNITUDE = 1e150
_FEW_UNITS = 5
_FEW_DF = 4.0
# Small randomized switchbacks often reach a few percent by chance; flag only more than that.
_NEGATIVE_WEIGHT_SHARE = 0.05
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
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    if number in (0.0, 1.0):
        return number == 1.0
    raise ValueError(f"'treated' must be 0 or 1 (or true/false) {where}, got {value!r}.")


def _period_text(value: Any) -> str:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return "" if value is None else str(value).strip()


def _period_keys(labels: Sequence[str]) -> list[Any]:
    """Sort keys for period labels: all finite numbers, or all ISO 8601 dates or datetimes."""
    try:
        numbers = [float(label) for label in labels]
    except ValueError:
        pass
    else:
        if all(map(math.isfinite, numbers)):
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
        value = to_finite_float(row.get(columns["outcome"]), f"'outcome' {where}")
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
            "'treated' never changes within a unit, so there is no before/after contrast. Mark "
            "'treated' 1 only in the periods where the unit actually received treatment, not "
            "for every period of a treated-group unit."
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
class _Fit:
    estimate: float
    standard_error: float
    df: float
    zero_variance: bool
    negative_weight_share: float


def _fit(panel: Panel) -> _Fit:
    """Two-way fixed-effects estimate with its CR2 standard error and Bell-McCaffrey df."""
    d = _demean(panel.treated.astype(float))
    # Subtracting each unit's first value is absorbed by its fixed effect and keeps precision
    # when units sit at large, different levels.
    y = _demean(panel.outcome - panel.outcome[:, :1])
    n_units = d.shape[0]
    s = float(np.sum(d * d))
    if s <= 1e-9:
        raise ValueError(
            "'treated' is explained entirely by the unit and period effects, so the effect is "
            "not identified."
        )
    tau = float(np.sum(d * y)) / s
    residual = y - tau * d
    leverage = np.sum(d * d, axis=1)
    informative = leverage > 1e-12 * s
    denom = 1.0 - 1.0 / n_units - leverage / s
    if np.any(informative & (denom <= 1e-9)):
        lone = panel.units[int(np.argmax(informative & (denom <= 1e-9)))]
        raise ValueError(
            f"Unit {lone!r} alone determines the effect, so no cluster-robust standard error "
            "exists. DiD needs at least two treated and two untreated units. With a single "
            "treated unit (one state or city), use synthetic control or a placebo test across "
            "the untreated units instead; ablift does not do these."
        )
    c = np.where(informative, 1.0 / np.sqrt(np.where(informative, denom, 1.0)), 0.0)
    scores = c * np.sum(d * residual, axis=1)
    se = math.sqrt(float(np.sum(scores * scores))) / s

    # Bell-McCaffrey df = tr(P)^2 / tr(P^2) with P = diag(delta) - W W', where tr(P) = s.
    delta = c * c * leverage
    w = np.column_stack([c[:, None] * d / math.sqrt(n_units), c * leverage / math.sqrt(s)])
    # ||W'W||_F = ||WW'||_F, so build whichever product is smaller.
    gram = w.T @ w if w.shape[1] <= w.shape[0] else w @ w.T
    trace_sq = float(np.sum(delta**2) - 2.0 * np.sum(delta * np.sum(w * w, axis=1)))
    trace_sq += float(np.vdot(gram, gram))
    df = s * s / trace_sq

    # Rounding already in the stored values, plus that of the arithmetic on their changes.
    anchored = float(np.abs(panel.outcome - panel.outcome[:, :1]).max())
    noise = _EPS * (float(np.abs(panel.outcome).max()) + 16.0 * anchored)
    rounding = noise * float(np.abs(d).sum()) / s
    # Treated cells with a negative demeaned treatment get negative weight in the estimate.
    negative = max(0.0, float(-np.sum(d[panel.treated & (d < -1e-12)])) / s)
    return _Fit(tau, se, df, se <= rounding, negative)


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
    time = np.arange(start) - (start - 1) / 2.0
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


def analyze_panel(panel: Panel, *, alpha: float = 0.05) -> dict[str, Any]:
    """The ``ablift did`` result for a validated panel (``ablift schema did-output``)."""
    # Work near 1 so that squares neither underflow nor overflow. A power of two is exact.
    largest = float(np.abs(panel.outcome).max())
    scale = math.ldexp(1.0, math.frexp(largest)[1] - 1) if largest > 0.0 else 1.0
    panel = replace(panel, outcome=panel.outcome / scale)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha!r}.")
    design = _design(panel)
    fit = _fit(panel)
    ever = panel.treated.any(axis=1)
    n_treated, n_never = int(ever.sum()), int((~ever).sum())
    treated_mean = float(panel.outcome[panel.treated].mean())
    counterfactual = treated_mean - fit.estimate

    effect: dict[str, Any] = {
        "estimate": fit.estimate,
        "standard_error": 0.0 if fit.zero_variance else fit.standard_error,
        "df": fit.df,
        "t_statistic": None,
        "p_value": None,
        "ci_low": None,
        "ci_high": None,
        "significant": False,
        "treated_mean": treated_mean,
        "counterfactual_mean": counterfactual,
        "relative_lift": None,
    }
    if counterfactual > 64.0 * _EPS * float(np.abs(panel.outcome).max()):
        effect["relative_lift"] = fit.estimate / counterfactual
    if not fit.zero_variance:
        t_stat = fit.estimate / fit.standard_error
        p_value = student_t_two_sided_p(t_stat, fit.df)
        margin = student_t_ppf(1.0 - alpha / 2.0, fit.df) * fit.standard_error
        effect.update(
            t_statistic=t_stat,
            p_value=p_value,
            ci_low=fit.estimate - margin,
            ci_high=fit.estimate + margin,
            significant=p_value < alpha,
        )

    pre_trend: dict[str, Any]
    if design == "common_timing":
        pre_trend = _pre_trend(panel, alpha)
        start = panel.periods[int(np.argmax(panel.treated[ever][0]))]
    else:
        pre_trend = {
            "status": "not_applicable",
            "n_pre_periods": None,
            "p_value": None,
            "slope_difference": None,
            "slope_p_value": None,
            "joint_p_value": None,
            "reason": "Units do not share one treatment schedule with a never-treated group.",
        }
        start = None

    flags = []
    if pre_trend["status"] == "failed":
        flags.append("pre_trend_violation")
    if pre_trend["status"] == "not_testable":
        flags.append("pre_trend_untested")
    if fit.df < _FEW_DF or (design == "common_timing" and min(n_treated, n_never) < _FEW_UNITS):
        flags.append("few_clusters")
    if fit.zero_variance:
        flags.append("zero_variance")
    if fit.negative_weight_share > _NEGATIVE_WEIGHT_SHARE:
        flags.append("negative_weights")

    # Back to the outcome's unit.
    in_unit = ("estimate", "standard_error", "ci_low", "ci_high")
    for name in (*in_unit, "treated_mean", "counterfactual_mean"):
        if effect[name] is not None:
            effect[name] *= scale
    if pre_trend["slope_difference"] is not None:
        pre_trend["slope_difference"] *= scale

    result = {
        "schema_version": SCHEMA_VERSION,
        "method": "did",
        "design": design,
        "alpha": alpha,
        "standard_error_type": "cluster_robust_cr2",
        "effect": effect,
        "panel": {
            "n_units": len(panel.units),
            "n_periods": len(panel.periods),
            "n_observations": int(panel.outcome.size),
            "n_ever_treated_units": n_treated,
            "n_never_treated_units": n_never,
            "n_treated_observations": int(panel.treated.sum()),
            "first_period": panel.periods[0],
            "last_period": panel.periods[-1],
            "treatment_start": start,
            "negative_weight_share": fit.negative_weight_share,
        },
        "pre_trend": pre_trend,
        "risk_flags": flags,
    }
    for name, value in effect.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"The panel is too extreme to analyse: {name} is not finite.")
    return result

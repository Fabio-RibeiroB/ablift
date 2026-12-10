"""Shared helpers for building :class:`ComparisonResult` rows.

Ratio-metric moments, zero-control detection, and relative lift, used by both the
frequentist and Bayesian comparison paths.
"""

from __future__ import annotations

import math
import sys
from typing import Any

from .models import (
    ComparisonResult,
    NonInferiorityResult,
    RatioComponentLift,
    RatioComponents,
    VariantInput,
)
from .parsing import _RATIO_FIELDS
from .stats import ratio_mean_and_var, validate_ratio_aggregates

_EPS = sys.float_info.epsilon


def _mean_rounding_error(n1: int, mean1: float, n2: int, mean2: float) -> float:
    """Bound on the rounding error of ``mean2 - mean1`` when each mean is ``sum / n``.

    Two arms where every user spent the same amount can have means a few ulps apart
    (999 x 0.70 vs 1000 x 0.70); a difference this small is not a real difference.
    """
    return (n1 + n2) * _EPS * max(abs(mean1), abs(mean2))


def _ratio_mean_and_var(variant: VariantInput) -> tuple[float, float]:
    """Ratio estimate and its Delta-method variance; the fields are validated beforehand."""
    return ratio_mean_and_var(
        variant.visitors,
        *(float(getattr(variant, f)) for f in _RATIO_FIELDS),
        label=f"Variant {variant.name!r}",
    )


# Slack on top of the n-ulp summation bound when deciding whether an arm's mean is 0 up to
# floating-point cancellation (e.g. refunds netting to 0.1 + 0.2 - 0.3 = 5.55e-17).
_CONTROL_ZERO_ULPS = 16


def _unadjusted_control_mean(control: VariantInput, metric: str) -> float:
    """Control arm's unadjusted rate, ARPU mean, or ratio (before any CUPED shift)."""
    if metric == "conversion_rate":
        return control.conversions / control.visitors
    if metric == "ratio":
        return float(control.numerator_sum or 0.0) / float(control.denominator_sum or 1.0)
    return float(control.revenue_sum or 0.0) / control.visitors


def _control_mean_is_zero(control: VariantInput, metric: str) -> bool:
    """True when the unadjusted control mean is 0 or within summation rounding of 0.

    For ARPU and ratio metrics, summing ``n`` signed values (such as purchases and refunds) in
    float64 can leave cancellation residue up to about ``(n / 2) * eps * sum(|y_i|)``, bounded
    via Cauchy-Schwarz by ``n * eps * n * RMS`` (``n * eps * RMS`` on the mean). Scaling by
    ``RMS = sqrt(sum_sq) / sqrt(n)`` keeps the check unit-invariant: genuinely tiny positive
    values (e.g. ``1e-9``) have an equally tiny ``RMS`` and stay non-zero, while cancelled
    sums (``0.1 + 0.2 - 0.3``) have a large ``RMS`` and are treated as 0.
    """
    if metric == "conversion_rate":
        return control.conversions == 0
    if metric == "quantile":
        # A quantile is one of the values, not a sum, so it has no rounding residue: callers
        # compare the estimate (``control_rate``) itself with 0.
        return False
    n = control.visitors
    if metric == "ratio":
        total = float(control.numerator_sum or 0.0)
        sum_sq = float(control.numerator_sum_squares or 0.0)
    else:
        total = float(control.revenue_sum or 0.0)
        sum_sq = float(control.revenue_sum_squares or 0.0)
    if total == 0.0:
        return True
    if sum_sq <= 0.0:
        return False
    rms = math.sqrt(sum_sq) / math.sqrt(n)
    tol = min((n + _CONTROL_ZERO_ULPS) * _EPS, 0.5) * rms
    return abs(total / n) <= tol


def _relative(diff: float, control: float) -> float | None:
    """``diff`` relative to ``|control|``, or ``None`` when that is undefined (control is 0)."""
    if control == 0:
        return None
    rel = diff / abs(control)
    return rel if math.isfinite(rel) else None


def _relative_for_control(diff: float, control: VariantInput, metric: str) -> float | None:
    """``diff`` relative to ``|unadjusted control mean|``, or ``None`` when that is 0 up to rounding."""
    if _control_mean_is_zero(control, metric):
        return None
    return _relative(diff, _unadjusted_control_mean(control, metric))


def _ratio_components(control: VariantInput, treatment: VariantInput) -> RatioComponents:
    """Per-unit numerator and denominator means in each arm, their lifts and standard errors.

    Each side is an ordinary mean per randomization unit, so the standard error of its
    difference is the unpooled ``sqrt(s_c^2 / n_c + s_t^2 / n_t)`` from the validated centred
    sums. They are descriptive: no test or interval is reported.
    """
    arms = []
    for v in (control, treatment):
        n = v.visitors
        sums = [float(getattr(v, f)) for f in _RATIO_FIELDS]
        s_yy, s_xx, _ = validate_ratio_aggregates(n, *sums, label=f"Variant {v.name!r}")
        # (mean, variance of the mean) for the numerator, then the denominator.
        arms.append(((sums[0] / n, s_yy / (n - 1) / n), (sums[2] / n, s_xx / (n - 1) / n)))
    (c_num, c_den), (t_num, t_den) = arms

    def lift(
        c: tuple[float, float], t: tuple[float, float], rel: float | None
    ) -> RatioComponentLift:
        return RatioComponentLift(
            control_mean=c[0],
            treatment_mean=t[0],
            absolute_lift=t[0] - c[0],
            relative_lift=rel,
            standard_error=math.sqrt(c[1] + t[1]),
        )

    num_rel = (
        None
        if _control_mean_is_zero(control, "ratio")
        else _relative(t_num[0] - c_num[0], c_num[0])
    )
    # denominator_sum is validated positive, so the control's denominator mean is never 0.
    return RatioComponents(
        numerator=lift(c_num, t_num, num_rel),
        denominator=lift(c_den, t_den, _relative(t_den[0] - c_den[0], c_den[0])),
    )


def _relative_interval(
    control: VariantInput,
    metric: str,
    absolute: tuple[float | None, float | None],
    den: float,
    denom_var: float,
    fieller: tuple[float, float] | None,
) -> tuple[float | None, float | None]:
    """Interval for ``absolute_lift / |unadjusted control mean|``, or ``(None, None)``.

    ``fieller`` is the interval for ``absolute_lift / den`` (``None`` when unbounded): Fieller's,
    or for a fixed conversion rate the score interval for the ratio, minus 1. ``den``
    is the unadjusted control mean (for a quantile, the control's sample quantile) with
    variance ``denom_var``, and ``absolute`` is the absolute interval. ``None`` when that
    interval is missing, when the control mean is 0, or when the Fieller set is unbounded
    because the control's own interval contains 0 (the Bayesian rule). A control mean known
    exactly leaves only ``absolute`` divided by ``|control|``.
    """
    low, high = absolute
    if low is None or high is None or _control_mean_is_zero(control, metric):
        return None, None
    if denom_var <= 0.0:
        bounds: tuple[float, float] | None = (low / abs(den), high / abs(den))
    else:
        bounds = fieller
        if bounds is not None and den < 0.0:  # diff / |den| = -(diff / den)
            bounds = (-bounds[1], -bounds[0])
    if bounds is None or not all(math.isfinite(b) for b in bounds):
        return None, None
    if metric == "conversion_rate":
        # A rate cannot fall by more than 100%; cutting the set there keeps its coverage.
        bounds = (max(bounds[0], -1.0), max(bounds[1], -1.0))
    return bounds


def _comparison(
    control: VariantInput,
    treatment: VariantInput,
    metric: str,
    control_rate: float,
    treatment_rate: float,
    **stats: Any,
) -> ComparisonResult:
    diff = treatment_rate - control_rate
    if "relative_lift" not in stats:
        # A quantile is the control's estimate itself, with no unadjusted mean behind it.
        stats["relative_lift"] = (
            _relative(diff, control_rate)
            if metric == "quantile"
            else _relative_for_control(diff, control, metric)
        )
    if metric == "ratio":
        stats.setdefault("ratio_components", _ratio_components(control, treatment))
    return ComparisonResult(
        treatment=treatment.name,
        control=control.name,
        metric=metric,
        control_rate=control_rate,
        treatment_rate=treatment_rate,
        absolute_lift=diff,
        **stats,
    )


def classify_rope_status(
    comp: ComparisonResult,
    *,
    rope: tuple[float, float] | None,
    relative_rope: tuple[float, float] | None,
) -> str | None:
    """Classify a comparison's interval against a configured absolute or relative ROPE.

    Returns ``None`` when no ROPE is configured, ``"undefined"`` when the matching interval
    is missing (e.g. control mean is 0 or its interval crosses 0 for ``relative_rope``, or an
    ARPU arm has fewer than 2 visitors), otherwise one of:

    - ``"above_rope"``: ``ci_low > high`` (entire interval exceeds the ROPE upper bound)
    - ``"below_rope"``: ``ci_high < low`` (entire interval lies below the ROPE lower bound)
    - ``"equivalent"``: ``low <= ci_low`` and ``ci_high <= high`` (interval inside the ROPE)
    - ``"futile"``: ``ci_low < low <= ci_high <= high`` (rules out a lift above ``high``)
    - ``"inconclusive"``: ``ci_low <= high < ci_high`` (interval still extends above ``high``)
    """
    if rope is None and relative_rope is None:
        return None
    if rope is not None:
        low, high = rope
        ci_low, ci_high = comp.ci_low, comp.ci_high
    else:
        assert relative_rope is not None
        low, high = relative_rope
        ci_low, ci_high = comp.relative_ci_low, comp.relative_ci_high
    if ci_low is None or ci_high is None or not (math.isfinite(ci_low) and math.isfinite(ci_high)):
        return "undefined"
    if ci_low > high:
        return "above_rope"
    if ci_high < low:
        return "below_rope"
    if ci_low >= low and ci_high <= high:
        return "equivalent"
    if ci_high <= high:
        return "futile"
    return "inconclusive"


def attach_rope_status(
    comparisons: list[ComparisonResult],
    *,
    rope: tuple[float, float] | None,
    relative_rope: tuple[float, float] | None,
) -> list[ComparisonResult]:
    """Populate ``rope_status`` on each comparison in place and return the list."""
    if rope is None and relative_rope is None:
        return comparisons
    for comp in comparisons:
        comp.rope_status = classify_rope_status(comp, rope=rope, relative_rope=relative_rope)
    return comparisons


def attach_non_inferiority(comparisons: list[ComparisonResult], margin: float | None) -> None:
    """Set ``non_inferiority`` on each comparison in place (issue #372).

    A treatment is non-inferior when its relative interval's lower bound lies above
    ``-margin``. The interval is at 1 - alpha_per_comparison, so that is a one-sided test at
    half of alpha_per_comparison. Without a finite bound there is no verdict.
    """
    if margin is None:
        return
    for comp in comparisons:
        bound = comp.relative_ci_low
        if bound is None:
            comp.non_inferiority = NonInferiorityResult(
                margin=margin,
                deciding_bound=None,
                non_inferior=None,
                null_reason=comp.null_reason
                or "no finite relative interval to decide on (for example a control mean of 0, "
                "or a control interval that contains 0)",
            )
            continue
        comp.non_inferiority = NonInferiorityResult(
            margin=margin, deciding_bound=bound, non_inferior=bound > -margin
        )

"""Shared helpers for building :class:`ComparisonResult` rows.

Ratio-metric moments, zero-control detection, and relative lift, used by both the
frequentist and Bayesian comparison paths.
"""

from __future__ import annotations

import math
import sys
from typing import Any

from .models import ComparisonResult, VariantInput
from .parsing import _RATIO_FIELDS
from .stats import ratio_mean_and_var

_EPS = sys.float_info.epsilon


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


def _comparison(
    control: VariantInput,
    treatment: VariantInput,
    metric: str,
    control_rate: float,
    treatment_rate: float,
    **stats: Any,
) -> ComparisonResult:
    diff = treatment_rate - control_rate
    stats.setdefault("relative_lift", _relative_for_control(diff, control, metric))
    return ComparisonResult(
        treatment=treatment.name,
        control=control.name,
        metric=metric,
        control_rate=control_rate,
        treatment_rate=treatment_rate,
        absolute_lift=diff,
        **stats,
    )

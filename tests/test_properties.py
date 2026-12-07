"""Property-based invariants of `analyze` and the planners, generated with Hypothesis.

The examples are deterministic (see the "ci" profile in conftest.py), so a failure here
reproduces exactly; run with HYPOTHESIS_PROFILE=thorough to search more widely.
"""

from __future__ import annotations

import math
import sys
from dataclasses import asdict
from typing import Any

from hypothesis import assume, example, given
from hypothesis import strategies as st

from ablift.engine import analyze, parse_payload
from ablift.models import AnalysisResult
from ablift.planning import (
    fixed_horizon_duration_arpu,
    fixed_horizon_duration_conversion,
    sequential_duration_arpu,
)
from ablift.power import power_analysis
from ablift.stats import default_sequential_tau

ALPHA = 0.05


# Treatment effects are drawn as z-scores (difference / standard error), mostly within 6 SE of
# the control, so p-values and e-values land near the decision thresholds where an
# off-by-one-comparison mistake changes the answer; the rest are arbitrary effects.
Z_SCORES = st.one_of(st.floats(min_value=-6.0, max_value=6.0), st.floats(-60.0, 60.0))


@st.composite
def conversion_arms(draw: st.DrawFn, n_arms: int, min_visitors: int, min_rate: float) -> list:
    base = draw(st.floats(min_value=min_rate, max_value=1.0 - min_rate))
    sizes = [draw(st.integers(min_value=min_visitors, max_value=200_000)) for _ in range(n_arms)]
    arms = [{"visitors": sizes[0], "conversions": round(sizes[0] * base)}]
    for n in sizes[1:]:
        se = math.sqrt(base * (1.0 - base) * (1.0 / sizes[0] + 1.0 / n))
        rate = min(max(base + draw(Z_SCORES) * se, min_rate), 1.0 - min_rate)
        arms.append({"visitors": n, "conversions": round(n * rate)})
    return arms


@st.composite
def arpu_arms(draw: st.DrawFn, n_arms: int) -> list:
    base = draw(st.floats(min_value=0.0, max_value=500.0))
    sizes = [draw(st.integers(min_value=2, max_value=200_000)) for _ in range(n_arms)]
    # Zero, subnormal and tiny SDs exercise the exact zero-variance and Welch underflow paths.
    sd_values = st.one_of(
        st.just(0.0), st.floats(min_value=1e-300, max_value=1e-6), st.floats(0.0, 1_000.0)
    )
    sds = [draw(sd_values) for _ in range(n_arms)]
    arms = []
    for i, (n, sd) in enumerate(zip(sizes, sds, strict=True)):
        se = math.sqrt(sds[0] ** 2 / sizes[0] + sd * sd / n)
        mean = base if i == 0 else max(base + draw(Z_SCORES) * se, 0.0)
        arms.append(
            {
                "visitors": n,
                "revenue_sum": n * mean,
                "revenue_sum_squares": (n - 1) * sd * sd + n * mean * mean,
            }
        )
    return arms


@st.composite
def experiment(draw: st.DrawFn, methods: tuple[str, ...] = ("fixed", "sequential")) -> dict:
    """A 2-6 arm payload; the first arm is the control. Bayesian draws use few samples."""
    method = draw(st.sampled_from(methods))
    metric = draw(st.sampled_from(["conversion_rate", "arpu"]))
    n_arms = draw(st.integers(min_value=2, max_value=6))
    if metric == "arpu":
        arms = draw(arpu_arms(n_arms))
    elif method == "bayesian":
        # Away from 0% / 100% so the Beta(1, 1) prior's pull is small next to the interval width.
        arms = draw(conversion_arms(n_arms, min_visitors=1_000, min_rate=0.01))
    else:
        arms = draw(conversion_arms(n_arms, min_visitors=20, min_rate=0.0))
    variants = [{"name": f"arm{i}", "is_control": i == 0, **arm} for i, arm in enumerate(arms)]
    payload: dict[str, Any] = {
        "method": method,
        "primary_metric": metric,
        "alpha": ALPHA,
        "variants": variants,
    }
    if method == "bayesian":
        payload |= {"samples": 4_000, "random_seed": 1}
    return payload


def run(payload: dict) -> AnalysisResult:
    try:
        return analyze(parse_payload(payload))
    except ValueError as exc:
        # A spread too small for the sums to resolve beside a small difference is rejected
        # rather than read as zero variance (#240); there is no answer to check.
        assume("cannot resolve the variance" not in str(exc))
        raise


def three_arm(method: str, treatment_conversions: int) -> dict:
    """Control and arm2 at 5.0% of 100k; arm1 at ``treatment_conversions`` of 100k."""
    arms = [(5_000, True), (treatment_conversions, False), (5_000, False)]
    return {
        "method": method,
        "primary_metric": "conversion_rate",
        "alpha": ALPHA,
        "variants": [
            {"name": f"arm{i}", "visitors": 100_000, "conversions": x, "is_control": control}
            for i, (x, control) in enumerate(arms)
        ],
    }


def check_p_value_matches_significance(payload: dict) -> None:
    n_comparisons = len(payload["variants"]) - 1
    for comp in run(payload).comparisons:
        assert comp.p_value is not None
        assert comp.significant == (comp.p_value <= ALPHA), asdict(comp)
        if payload["method"] == "fixed":
            # p_value is the Bonferroni-adjusted raw p-value.
            assert comp.raw_p_value is not None
            assert math.isclose(comp.p_value, min(1.0, comp.raw_p_value * n_comparisons))
        else:
            assert comp.e_value is not None and comp.e_threshold is not None
            assert math.isclose(comp.e_threshold, n_comparisons / ALPHA)
            assert comp.significant == (comp.e_value >= comp.e_threshold)


# The explicit examples sit between the per-comparison and family-wise thresholds: raw
# p ~= 0.033 (fixed) and e ~= 29.8 (sequential) with two comparisons, so they are significant
# only if Bonferroni is skipped.
@example(three_arm("fixed", 5_210))
@given(experiment(methods=("fixed",)))
def test_fixed_adjusted_p_value_at_most_alpha_iff_significant(payload: dict) -> None:
    check_p_value_matches_significance(payload)


@example(three_arm("sequential", 5_320))
@given(experiment(methods=("sequential",)))
def test_sequential_adjusted_p_value_at_most_alpha_iff_significant(payload: dict) -> None:
    check_p_value_matches_significance(payload)


@given(experiment(methods=("fixed", "sequential", "bayesian")))
def test_interval_contains_point_estimate(payload: dict) -> None:
    for comp in run(payload).comparisons:
        if comp.ci_low is None or comp.ci_high is None:
            continue  # no variance estimate (e.g. one visitor per arm): no interval is reported
        slack = 1e-12 * max(1.0, abs(comp.absolute_lift))
        assert comp.ci_low - slack <= comp.absolute_lift <= comp.ci_high + slack, asdict(comp)


@given(experiment(methods=("sequential",)))
def test_sequential_interval_excludes_zero_iff_significant(payload: dict) -> None:
    for comp in run(payload).comparisons:
        if comp.ci_low is None or comp.ci_high is None:
            continue
        assert (comp.ci_low > 0 or comp.ci_high < 0) == comp.significant, asdict(comp)


@given(experiment(), st.randoms(use_true_random=False))
def test_reordering_variants_permutes_results(payload: dict, random: Any) -> None:
    shuffled = dict(payload, variants=list(payload["variants"]))
    random.shuffle(shuffled["variants"])

    original, permuted = run(payload), run(shuffled)

    treatments_in_order = [v["name"] for v in shuffled["variants"] if not v["is_control"]]
    assert [c.treatment for c in permuted.comparisons] == treatments_in_order
    by_name = {c.treatment: asdict(c) for c in original.comparisons}
    assert [asdict(c) for c in permuted.comparisons] == [by_name[t] for t in treatments_in_order]
    assert math.isclose(original.srm.p_value, permuted.srm.p_value, rel_tol=1e-9, abs_tol=1e-15)
    assert original.risk_flags == permuted.risk_flags


@given(
    baseline=st.floats(min_value=0.005, max_value=0.6),
    mde=st.floats(min_value=0.02, max_value=0.5),
    bump=st.floats(min_value=1.05, max_value=3.0),
    n_variants=st.integers(min_value=2, max_value=6),
)
def test_fixed_conversion_sample_size_is_monotone(
    baseline: float, mde: float, bump: float, n_variants: int
) -> None:
    def n(
        effect: float = mde, power: float = 0.8, alpha: float = 0.05, arms: int = n_variants
    ) -> int:
        plan = fixed_horizon_duration_conversion(
            baseline_rate=baseline,
            relative_mde=effect,
            daily_total_traffic=10_000,
            n_variants=arms,
            alpha=alpha,
            power=power,
        )
        assert plan.n_per_variant is not None
        return plan.n_per_variant

    base = n()
    assert n(effect=min(mde * bump, 0.99)) <= base  # bigger effect, fewer users
    assert n(power=0.9) >= base  # more power, more users
    assert n(alpha=0.01) >= base  # stricter alpha, more users
    assert n(arms=n_variants + 1) >= base  # more comparisons, stricter Bonferroni alpha


@given(
    mean=st.floats(min_value=0.5, max_value=500.0),
    cv=st.floats(min_value=0.1, max_value=10.0),
    mde=st.floats(min_value=0.01, max_value=0.5),
    bump=st.floats(min_value=1.05, max_value=3.0),
)
def test_fixed_arpu_sample_size_is_monotone(
    mean: float, cv: float, mde: float, bump: float
) -> None:
    def n(sd_scale: float = 1.0, mde_scale: float = 1.0) -> int:
        plan = fixed_horizon_duration_arpu(
            baseline_mean=mean,
            relative_mde=mde * mde_scale,
            daily_total_traffic=10_000,
            baseline_sd=mean * cv * sd_scale,
        )
        assert plan.n_per_variant is not None
        return plan.n_per_variant

    base = n()
    assert n(mde_scale=bump) <= base
    assert n(sd_scale=bump) >= base


def _rescale_revenue(payload: dict, c: float) -> dict:
    """The same experiment in another currency unit: every revenue value multiplied by ``c``."""
    variants = [
        dict(
            v,
            revenue_sum=v["revenue_sum"] * c,
            revenue_sum_squares=v["revenue_sum_squares"] * c * c,
        )
        for v in payload["variants"]
    ]
    return dict(payload, variants=variants)


def _arpu_experiment(method: str) -> st.SearchStrategy[dict]:
    return experiment(methods=(method,)).filter(lambda p: p["primary_metric"] == "arpu")


# Many users at a mean of ~2.5 units with a tiny real spread: at the original scale the 1e-18
# variance floor is negligible, but rescaled to micro-units it swamps the variance (issue #81).
_TINY_SPREAD_ARMS = {
    "method": "sequential",
    "primary_metric": "arpu",
    "alpha": ALPHA,
    "variants": [
        {
            "name": "arm0",
            "is_control": True,
            "visitors": 100_000,
            "revenue_sum": 250_000.0,
            "revenue_sum_squares": 100_000 * 2.5**2 + 99_999 * 1e-4,
        },
        {
            "name": "arm1",
            "is_control": False,
            "visitors": 100_000,
            "revenue_sum": 250_100.0,
            "revenue_sum_squares": 100_000 * 2.501**2 + 99_999 * 1e-4,
        },
    ],
}


_EPS = sys.float_info.epsilon


def _scaling_is_exact_enough(payload: dict) -> bool:
    """True when rescaling cannot change the answer through rounding alone.

    Rescaling rounds ``c * sum`` and ``c^2 * sum_sq`` to the nearest double. That is harmless
    except where the answer hinges on a quantity at the level of rounding error, which no
    implementation can make scale-invariant:

    - a variance ``sum_sq - sum^2 / n`` around 1e-12 of ``sum_sq`` (catastrophic cancellation);
      zero to within a few ulps and at least 1e-6 of ``sum_sq`` are both stable;
    - two zero-variance arms whose means differ by a few rounding units, right at the bound
      of the "equal means" rule; exactly equal means and differences of 1000 units are stable;
    - subnormal means, which have lost precision already.
    """
    moments = []
    for arm in payload["variants"]:
        n, total, ss = arm["visitors"], arm["revenue_sum"], arm["revenue_sum_squares"]
        mean, centered = total / n, ss - total * total / n
        zero_var = abs(centered) <= 8 * _EPS * ss
        if not (zero_var or centered >= 1e-6 * ss) or 0.0 < abs(mean) < 1e-280:
            return False
        moments.append((n, mean, zero_var))
    c_n, c_mean, c_zero = moments[0]
    for t_n, t_mean, t_zero in moments[1:]:
        rounding = (c_n + t_n) * _EPS * max(abs(c_mean), abs(t_mean))
        diff = abs(t_mean - c_mean)
        if c_zero and t_zero and 0.0 < diff < 1e3 * rounding:
            return False
    return True


def check_scale_invariance(payload: dict, c: float) -> None:
    assume(_scaling_is_exact_enough(payload))
    original, scaled = run(payload), run(_rescale_revenue(payload, c))
    for a, b in zip(original.comparisons, scaled.comparisons, strict=True):
        assert a.p_value is not None and b.p_value is not None
        assert math.isclose(a.p_value, b.p_value, rel_tol=1e-6, abs_tol=0.0), (a, b)
        assert a.significant == b.significant, (a, b)


# Log-uniform over 18 orders of magnitude: nano-units to giga-units.
SCALES = st.floats(min_value=-9.0, max_value=9.0).map(lambda e: 10.0**e)


@example(_TINY_SPREAD_ARMS, 1e-6)
@example(dict(_TINY_SPREAD_ARMS, method="fixed"), 1e-6)
@given(_arpu_experiment("sequential"), SCALES)
def test_sequential_arpu_verdict_does_not_depend_on_currency_unit(payload: dict, c: float) -> None:
    check_scale_invariance(payload, c)


@given(_arpu_experiment("fixed"), SCALES)
def test_fixed_arpu_verdict_does_not_depend_on_currency_unit(payload: dict, c: float) -> None:
    check_scale_invariance(payload, c)


@example(dict(_TINY_SPREAD_ARMS, method="bayesian", samples=4_000, random_seed=1), 1e-6)
@given(_arpu_experiment("bayesian"), SCALES)
def test_bayesian_arpu_verdict_does_not_depend_on_currency_unit(payload: dict, c: float) -> None:
    assume(_scaling_is_exact_enough(payload))
    original, scaled = run(payload), run(_rescale_revenue(payload, c))
    for a, b in zip(original.comparisons, scaled.comparisons, strict=True):
        assert a.probability_beats_control is not None and b.probability_beats_control is not None
        assert math.isclose(
            a.probability_beats_control, b.probability_beats_control, rel_tol=1e-6, abs_tol=1e-6
        ), (a, b)
        assert a.expected_loss is not None and b.expected_loss is not None
        assert math.isclose(
            b.expected_loss, a.expected_loss * c, rel_tol=1e-5, abs_tol=1e-12 * c
        ), (a, b)


FINITE = st.floats(min_value=-1e100, max_value=1e100)


@given(
    metric=st.sampled_from(["arpu", "ratio"]),
    c_mean=st.one_of(st.just(0.0), FINITE),
    t_mean=st.one_of(st.just(0.0), FINITE),
    se=st.floats(min_value=1e-100, max_value=1e100),
    k=SCALES,
)
def test_default_tau_rescales_with_the_data(
    metric: str, c_mean: float, t_mean: float, se: float, k: float
) -> None:
    """Issues #93 and #95: no absolute floor, so the default tau carries the data's unit."""
    tau = default_sequential_tau(metric, c_mean, t_mean, se)
    assert tau > 0
    assert math.isclose(
        default_sequential_tau(metric, c_mean * k, t_mean * k, se * k), tau * k, rel_tol=1e-12
    )


@given(
    mean=st.floats(min_value=0.01, max_value=500.0),
    cv=st.floats(min_value=0.1, max_value=10.0),
    mde=st.one_of(st.floats(0.01, 0.5), st.floats(-0.5, -0.01)),
    k=SCALES,
)
def test_sequential_arpu_plan_does_not_depend_on_currency_unit(
    mean: float, cv: float, mde: float, k: float
) -> None:
    """Issue #93: the same plan whatever the currency unit of the baseline."""

    def plan(scale: float) -> tuple[int | None, float]:
        duration = sequential_duration_arpu(
            mean * scale, mde, 50_000, baseline_sd=mean * cv * scale
        )
        achieved = power_analysis(
            method="sequential",
            metric="arpu",
            n_per_variant=10_000,
            relative_mde=mde,
            baseline_mean=mean * scale,
            baseline_sd=mean * cv * scale,
        ).power
        return duration.n_per_variant, achieved

    (n_1, power_1), (n_k, power_k) = plan(1.0), plan(k)
    assert n_1 == n_k
    assert math.isclose(power_1, power_k, rel_tol=1e-9)

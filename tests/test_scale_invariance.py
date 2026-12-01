"""The verdict must not depend on the unit of a continuous metric (issue #81).

Multiplying every revenue value by ``c`` multiplies each sum by ``c`` and each sum of squares or
cross product by the product of the two scales. Means, differences and standard errors scale
with it, so the test statistics, p-values and verdicts do not change. The ARPU property tests
live in ``test_properties.py``; these cover ratio metrics, CUPED and the zero-variance rules.
"""

from __future__ import annotations

import math

import pytest

from ablift.engine import analyze, parse_payload

SCALES = (1e-6, 1e-3, 1.0, 1e3, 1e6)
METHODS = ("fixed", "sequential")


def _arms(n: int, means: tuple[float, float], y_sd: float, x_sd: float, rho: float) -> list:
    """Two arms' moments for an outcome ``y`` (mean per arm) and a covariate ``x`` (mean 1.5)."""
    x_mean = 1.5
    return [
        {
            "n": n,
            "y": n * y_mean,
            "yy": (n - 1) * y_sd**2 + n * y_mean**2,
            "x": n * x_mean,
            "xx": (n - 1) * x_sd**2 + n * x_mean**2,
            "xy": (n - 1) * rho * y_sd * x_sd + n * y_mean * x_mean,
        }
        for y_mean in means
    ]


def _variants(arms: list, fields: tuple[str, ...], cy: float, cx: float) -> list:
    y, yy, x, xx, xy = fields
    return [
        {
            "name": "control" if i == 0 else "treatment",
            "is_control": i == 0,
            "visitors": a["n"],
            y: a["y"] * cy,
            yy: a["yy"] * cy * cy,
            x: a["x"] * cx,
            xx: a["xx"] * cx * cx,
            xy: a["xy"] * cy * cx,
        }
        for i, a in enumerate(arms)
    ]


def _ratio(method: str, arms: list, cy: float, cx: float) -> dict:
    fields = (
        "numerator_sum",
        "numerator_sum_squares",
        "denominator_sum",
        "denominator_sum_squares",
        "numerator_denominator_sum",
    )
    return {
        "method": method,
        "primary_metric": "ratio",
        "variants": _variants(arms, fields, cy, cx),
    }


def _cuped(method: str, arms: list, cy: float, cx: float) -> dict:
    fields = (
        "revenue_sum",
        "revenue_sum_squares",
        "covariate_sum",
        "covariate_sum_squares",
        "outcome_covariate_sum",
    )
    return {"method": method, "primary_metric": "arpu", "variants": _variants(arms, fields, cy, cx)}


def _assert_same_verdict(original: dict, scaled: dict) -> None:
    a = analyze(parse_payload(original)).comparisons[0]
    b = analyze(parse_payload(scaled)).comparisons[0]
    assert a.p_value is not None and b.p_value is not None
    assert math.isclose(a.p_value, b.p_value, rel_tol=1e-6), (a, b)
    assert a.significant == b.significant, (a, b)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("cy", SCALES)
@pytest.mark.parametrize("cx", SCALES)
def test_ratio_verdict_does_not_depend_on_units(method: str, cy: float, cx: float) -> None:
    # A tiny numerator spread: the old absolute 1e-18 variance floor in the sequential ratio
    # test swamped it in micro-units (p = 1 instead of 4e-300).
    arms = _arms(1_000, (2.0, 2.0004), y_sd=1e-4, x_sd=0.0, rho=0.0)
    _assert_same_verdict(_ratio(method, arms, 1.0, 1.0), _ratio(method, arms, cy, cx))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("cy", SCALES)
@pytest.mark.parametrize("cx", SCALES)
def test_cuped_verdict_does_not_depend_on_units(method: str, cy: float, cx: float) -> None:
    # A covariate with a small spread: its pooled sum of squares fell below the old absolute
    # 1e-15 threshold in micro-units, which silently switched the adjustment off (theta = 0).
    arms = _arms(20, (2.0, 2.6), y_sd=1.0, x_sd=0.001, rho=0.9)
    original, scaled = _cuped(method, arms, 1.0, 1.0), _cuped(method, arms, cy, cx)
    _assert_same_verdict(original, scaled)
    reduction = analyze(parse_payload(scaled)).analysis_settings.input_interpretation["cuped"]
    assert reduction["variance_reduction_pct"] == pytest.approx(81.0, rel=1e-6)


def _constant_arms(c_price: float, t_price: float, n: int = 1_000) -> dict:
    return {
        "method": "sequential",
        "primary_metric": "arpu",
        "variants": [
            {
                "name": name,
                "is_control": name == "control",
                "visitors": n,
                "revenue_sum": price * n,
                "revenue_sum_squares": price * price * n,
            }
            for name, price in (("control", c_price), ("treatment", t_price))
        ],
    }


@pytest.mark.parametrize("scale", SCALES)
def test_sequential_constant_arms_at_different_prices_are_decisive_in_any_unit(
    scale: float,
) -> None:
    c = analyze(parse_payload(_constant_arms(2.0 * scale, 3.0 * scale))).comparisons[0]
    assert c.significant
    assert c.p_value is not None and c.p_value < 1e-200


@pytest.mark.parametrize("price", (0.0, 1e-6, 2.0, 1e6))
def test_sequential_constant_arms_at_the_same_price_are_no_evidence(price: float) -> None:
    # Both arms constant at the same value (including all-zero revenue, where se = 0): no
    # evidence, and an interval that contains the zero difference.
    c = analyze(parse_payload(_constant_arms(price, price))).comparisons[0]
    assert not c.significant
    assert c.p_value == 1.0
    assert c.ci_low is not None and c.ci_high is not None
    assert c.ci_low <= 0.0 <= c.ci_high


# At large n the rounding bound on the difference in means, (n1 + n2) * eps * max|mean|, can
# exceed the true standard error. It must stand in for the SE only when there is no variance,
# or a real effect becomes no evidence at all.


def _fixed_and_sequential(payload: dict) -> tuple:
    fixed = analyze(parse_payload(dict(payload, method="fixed"))).comparisons[0]
    sequential = analyze(parse_payload(dict(payload, method="sequential"))).comparisons[0]
    return fixed, sequential


def test_sequential_ratio_finds_a_real_effect_at_a_billion_users_per_arm() -> None:
    # sd 0.002 around a ratio of 1.33 and a lift of 1e-6: z is about 22, while the rounding
    # bound is about 14 times the SE. main gave p = 6e-103; using the bound gave p = 1.
    arms = _arms(10**9, (2.0, 2.0 * (1 + 1e-6)), y_sd=0.002, x_sd=0.0, rho=0.0)
    fixed, sequential = _fixed_and_sequential(_ratio("sequential", arms, 1.0, 1.0))
    assert fixed.significant
    assert sequential.significant
    assert sequential.p_value is not None and sequential.p_value < 1e-50


def test_sequential_cuped_finds_a_real_effect_at_a_billion_users_per_arm() -> None:
    arms = _arms(10**9, (2.0, 2.0 * (1 + 1e-6)), y_sd=0.002, x_sd=0.5, rho=0.5)
    fixed, sequential = _fixed_and_sequential(_cuped("sequential", arms, 1.0, 1.0))
    assert fixed.significant
    assert sequential.significant
    assert sequential.p_value is not None and sequential.p_value < 1e-50


def test_sequential_arpu_finds_a_real_effect_at_a_billion_users_per_arm() -> None:
    # A billion users paying 9.99 in each arm, and 1000 vs 2000 paying 10.00: fixed gives
    # p = 1.8e-74, while main's rounding floor made the sequential test p = 1.
    def arm(name: str, at_ten: int) -> dict:
        n = 10**9
        return {
            "name": name,
            "is_control": name == "control",
            "visitors": n + at_ten,
            "revenue_sum": n * 9.99 + at_ten * 10.0,
            "revenue_sum_squares": n * 9.99**2 + at_ten * 100.0,
        }

    payload = {"primary_metric": "arpu", "variants": [arm("control", 1000), arm("t", 2000)]}
    fixed, sequential = _fixed_and_sequential(payload)
    assert fixed.p_value is not None and fixed.p_value < 1e-60
    assert sequential.significant
    assert sequential.p_value is not None and sequential.p_value < 1e-50


# --- Bayesian ARPU and CUPED unit invariance (issue #118) ----------------------------------

BAYESIAN_SCALES = (1e-9, 1e-6, 1e-4, 1e-3, 1e-2, 1.0, 1e3, 1e6, 1e9)


def _assert_bayesian_scaled(base, scaled, scale: float, *, rel: float = 1e-9) -> None:
    assert scaled.recommendation is not None and base.recommendation is not None
    assert scaled.recommendation.action == base.recommendation.action
    assert scaled.analysis_settings.priors["beta0"] == pytest.approx(
        base.analysis_settings.priors["beta0"] * scale * scale, rel=rel, abs=0.0
    )
    assert scaled.bayesian_arms is not None and base.bayesian_arms is not None
    for a_arm, b_arm in zip(base.bayesian_arms, scaled.bayesian_arms, strict=True):
        assert b_arm.probability_best == pytest.approx(a_arm.probability_best, abs=1e-12)
        assert b_arm.multi_arm_expected_loss == pytest.approx(
            a_arm.multi_arm_expected_loss * scale, rel=rel, abs=1e-15 * scale
        )
    for a, b in zip(base.comparisons, scaled.comparisons, strict=True):
        assert b.probability_beats_control == pytest.approx(a.probability_beats_control, abs=1e-12)
        assert b.probability_best == pytest.approx(a.probability_best, abs=1e-12)
        assert b.absolute_lift == pytest.approx(a.absolute_lift * scale, rel=rel, abs=0.0)
        assert b.ci_low == pytest.approx(a.ci_low * scale, rel=rel, abs=1e-15 * scale)
        assert b.ci_high == pytest.approx(a.ci_high * scale, rel=rel, abs=1e-15 * scale)
        assert b.expected_loss == pytest.approx(a.expected_loss * scale, rel=rel, abs=1e-15 * scale)
        assert b.multi_arm_expected_loss == pytest.approx(
            a.multi_arm_expected_loss * scale, rel=rel, abs=1e-15 * scale
        )
        if a.relative_lift is None:
            assert b.relative_lift is None
        else:
            assert b.relative_lift == pytest.approx(a.relative_lift, rel=rel)
        if a.relative_ci_low is None:
            assert b.relative_ci_low is None and b.relative_ci_high is None
        else:
            assert b.relative_ci_low == pytest.approx(a.relative_ci_low, rel=rel)
            assert b.relative_ci_high == pytest.approx(a.relative_ci_high, rel=rel)


def _bayesian_arpu_payload(variants: list[dict], scale: float) -> dict:
    return {
        "method": "bayesian",
        "primary_metric": "arpu",
        "samples": 20_000,
        "random_seed": 7,
        "decision_policy": {"enabled": True, "max_relative_expected_loss": 0.01},
        "variants": [
            {
                **v,
                "revenue_sum": v["revenue_sum"] * scale,
                "revenue_sum_squares": v["revenue_sum_squares"] * scale * scale,
            }
            for v in variants
        ],
    }


_ISSUE_118_DATASETS = {
    "examples_arpu_bayesian": [
        {
            "name": "control",
            "is_control": True,
            "visitors": 10_000,
            "revenue_sum": 22_000.0,
            "revenue_sum_squares": 150_000.0,
        },
        {
            "name": "v1",
            "is_control": False,
            "visitors": 10_000,
            "revenue_sum": 23_500.0,
            "revenue_sum_squares": 170_000.0,
        },
        {
            "name": "v2",
            "is_control": False,
            "visitors": 10_000,
            "revenue_sum": 23_100.0,
            "revenue_sum_squares": 166_000.0,
        },
    ],
    "arpu_120": [
        {
            "name": "control",
            "is_control": True,
            "visitors": 20_000,
            "revenue_sum": 20_000 * 120.0,
            "revenue_sum_squares": 19_999 * 150.0**2 + 20_000 * 120.0**2,
        },
        {
            "name": "v1",
            "is_control": False,
            "visitors": 20_000,
            "revenue_sum": 20_000 * 122.7,
            "revenue_sum_squares": 19_999 * 150.0**2 + 20_000 * 122.7**2,
        },
    ],
    "low_variance_arpu": [
        {
            "name": "control",
            "is_control": True,
            "visitors": 1_000,
            "revenue_sum": 1_000 * 1.0,
            "revenue_sum_squares": 999 * 0.01**2 + 1_000 * 1.0**2,
        },
        {
            "name": "v1",
            "is_control": False,
            "visitors": 1_000,
            "revenue_sum": 1_000 * 1.001,
            "revenue_sum_squares": 999 * 0.01**2 + 1_000 * 1.001**2,
        },
    ],
}


@pytest.mark.parametrize("dataset", sorted(_ISSUE_118_DATASETS))
@pytest.mark.parametrize("scale", BAYESIAN_SCALES)
def test_bayesian_arpu_is_unit_invariant(dataset: str, scale: float) -> None:
    variants = _ISSUE_118_DATASETS[dataset]
    base = analyze(parse_payload(_bayesian_arpu_payload(variants, 1.0)))
    scaled = analyze(parse_payload(_bayesian_arpu_payload(variants, scale)))
    assert base.recommendation is not None and base.recommendation.action == "ship_v1"
    assert base.analysis_settings.priors["beta0_scale"] == "pooled_sample_variance"
    _assert_bayesian_scaled(base, scaled, scale)


@pytest.mark.parametrize("cy", SCALES)
@pytest.mark.parametrize("cx", SCALES)
def test_bayesian_cuped_is_unit_invariant(cy: float, cx: float) -> None:
    arms = _arms(200, (2.0, 2.2), y_sd=1.0, x_sd=0.001, rho=0.9)
    policy = {"enabled": True, "max_relative_expected_loss": 0.01}
    base = analyze(
        parse_payload(
            {**_cuped("bayesian", arms, 1.0, 1.0), "samples": 20_000, "decision_policy": policy}
        )
    )
    scaled = analyze(
        parse_payload(
            {**_cuped("bayesian", arms, cy, cx), "samples": 20_000, "decision_policy": policy}
        )
    )
    assert scaled.analysis_settings.priors["family"] == "cuped_normal_inverse_gamma"
    assert scaled.analysis_settings.priors["beta0_scale"] == "pooled_sample_variance"
    # x_sd=0.001 with x_mean=1.5 has condition number ~2e6 on sum(x^2) - sum(x)^2 / n,
    # matching the rel=1e-6 tolerance in test_cuped_verdict_does_not_depend_on_units.
    _assert_bayesian_scaled(base, scaled, cy, rel=1e-6)


@pytest.mark.parametrize("scale", BAYESIAN_SCALES)
def test_bayesian_constant_arms_are_unit_invariant(scale: float) -> None:
    # Different constant arms: decisive ship_treatment at every scale, including 1e-9.
    diff_base = analyze(
        parse_payload(
            {
                **_constant_arms(2.0, 3.0),
                "method": "bayesian",
                "samples": 10_000,
                "decision_policy": {"enabled": True, "max_relative_expected_loss": 0.01},
            }
        )
    )
    diff_scaled = analyze(
        parse_payload(
            {
                **_constant_arms(2.0 * scale, 3.0 * scale),
                "method": "bayesian",
                "samples": 10_000,
                "decision_policy": {"enabled": True, "max_relative_expected_loss": 0.01},
            }
        )
    )
    assert diff_scaled.analysis_settings.priors["beta0"] == 0.0
    assert diff_scaled.comparisons[0].probability_beats_control == 1.0
    _assert_bayesian_scaled(diff_base, diff_scaled, scale)

    # Identical constant non-zero arms: no evidence at every scale.
    same_base = analyze(
        parse_payload(
            {
                **_constant_arms(2.0, 2.0),
                "method": "bayesian",
                "samples": 10_000,
                "decision_policy": {"enabled": True, "max_relative_expected_loss": 0.01},
            }
        )
    )
    same_scaled = analyze(
        parse_payload(
            {
                **_constant_arms(2.0 * scale, 2.0 * scale),
                "method": "bayesian",
                "samples": 10_000,
                "decision_policy": {"enabled": True, "max_relative_expected_loss": 0.01},
            }
        )
    )
    assert same_scaled.recommendation is not None
    assert same_scaled.recommendation.action == "continue_collecting_data"
    _assert_bayesian_scaled(same_base, same_scaled, scale)


def test_bayesian_all_zero_arpu_arms_are_clean_and_continue() -> None:
    res = analyze(
        parse_payload(
            {
                **_constant_arms(0.0, 0.0),
                "method": "bayesian",
                "samples": 5_000,
                "decision_policy": {"enabled": True, "max_relative_expected_loss": 0.01},
            }
        )
    )
    comp = res.comparisons[0]
    assert res.analysis_settings.priors["beta0"] == 0.0
    assert comp.absolute_lift == 0.0
    assert comp.expected_loss == 0.0
    assert comp.ci_low == 0.0 and comp.ci_high == 0.0
    assert comp.relative_lift is None
    assert res.recommendation is not None
    assert res.recommendation.action == "continue_collecting_data"


@pytest.mark.parametrize("scale", (1e-6, 1.0, 1e6))
def test_bayesian_mixed_constant_and_noisy_arms_is_unit_invariant(scale: float) -> None:
    # Constant control (ss = 0) vs noisy treatment (ss > 0): constant arm stays tight and
    # the posterior rescales cleanly across units.
    n = 100
    variants = [
        {
            "name": "control",
            "is_control": True,
            "visitors": n,
            "revenue_sum": n * 10.0,
            "revenue_sum_squares": n * 10.0**2,
        },
        {
            "name": "v1",
            "is_control": False,
            "visitors": n,
            "revenue_sum": n * 12.0,
            "revenue_sum_squares": (n - 1) * 5.0**2 + n * 12.0**2,
        },
    ]
    base = analyze(parse_payload(_bayesian_arpu_payload(variants, 1.0)))
    scaled = analyze(parse_payload(_bayesian_arpu_payload(variants, scale)))
    assert base.comparisons[0].probability_beats_control is not None
    assert base.comparisons[0].probability_beats_control > 0.99
    _assert_bayesian_scaled(base, scaled, scale)


@pytest.mark.parametrize("scale", (1e-6, 1e6))
def test_bayesian_secondary_and_guardrail_arpu_are_unit_invariant(scale: float) -> None:
    def payload(s: float) -> dict:
        arms = [
            {
                "name": "control",
                "revenue_sum": 1_000 * 10.0 * s,
                "revenue_sum_squares": (999 * 4.0**2 + 1_000 * 10.0**2) * s * s,
            },
            {
                "name": "v1",
                "revenue_sum": 1_000 * 10.6 * s,
                "revenue_sum_squares": (999 * 4.0**2 + 1_000 * 10.6**2) * s * s,
            },
        ]
        return {
            "method": "bayesian",
            "primary_metric": "conversion_rate",
            "samples": 10_000,
            "random_seed": 7,
            "variants": [
                {"name": "control", "is_control": True, "visitors": 1_000, "conversions": 100},
                {"name": "v1", "is_control": False, "visitors": 1_000, "conversions": 120},
            ],
            "secondary_metrics": [{"name": "rev", "metric": "arpu", "variants": arms}],
            "guardrails": [
                {
                    "name": "refund_cost",
                    "metric": "arpu",
                    "direction": "decrease",
                    "max_relative_change": 0.02,
                    "variants": arms,
                }
            ],
        }

    base = analyze(parse_payload(payload(1.0)))
    scaled = analyze(parse_payload(payload(scale)))
    sec_a = base.secondary_metrics[0].comparisons[0]
    sec_b = scaled.secondary_metrics[0].comparisons[0]
    assert sec_b.probability_beats_control == pytest.approx(
        sec_a.probability_beats_control, abs=1e-12
    )
    assert scaled.guardrails[0].passed == base.guardrails[0].passed
    assert scaled.guardrails[0].passed is False


def test_bayesian_arpu_single_visitor_arms_never_ship_and_are_shift_and_scale_invariant() -> None:
    """Issue #118 review: two single-visitor arms must never ship or depend on the data level."""

    def make_payload(c_val: float, t_val: float) -> dict:
        return {
            "method": "bayesian",
            "primary_metric": "arpu",
            "samples": 20_000,
            "random_seed": 42,
            "decision_policy": {
                "enabled": True,
                "thresholds": {
                    "bayes_prob_beats_control": 0.95,
                    "max_relative_expected_loss": 0.01,
                },
            },
            "variants": [
                {
                    "name": "control",
                    "is_control": True,
                    "visitors": 1,
                    "revenue_sum": c_val,
                    "revenue_sum_squares": c_val * c_val,
                },
                {
                    "name": "a",
                    "is_control": False,
                    "visitors": 1,
                    "revenue_sum": t_val,
                    "revenue_sum_squares": t_val * t_val,
                },
            ],
        }

    base = analyze(parse_payload(make_payload(7.0, 8.0)))
    shifted = analyze(parse_payload(make_payload(1007.0, 1008.0)))
    small = analyze(parse_payload(make_payload(7e-6, 8e-6)))
    large = analyze(parse_payload(make_payload(7e6, 8e6)))

    for res in (base, shifted, small, large):
        assert res.recommendation is not None
        assert res.recommendation.action == "continue_collecting_data"
        assert "insufficient_arpu_variance" in res.risk_flags
        assert "insufficient_arpu_variance" in res.recommendation.risk_flags
        prob = res.comparisons[0].probability_beats_control
        assert prob is not None
        assert 0.5 < prob < 0.85

    p_base = base.comparisons[0].probability_beats_control
    assert p_base is not None
    assert shifted.comparisons[0].probability_beats_control == pytest.approx(p_base, abs=1e-12)
    assert small.comparisons[0].probability_beats_control == pytest.approx(p_base, abs=1e-12)
    assert large.comparisons[0].probability_beats_control == pytest.approx(p_base, abs=1e-12)


@pytest.mark.parametrize("scale", (1e-6, 1.0, 1e6))
def test_bayesian_arpu_single_visitor_control_uses_pooled_unit_information_prior(
    scale: float,
) -> None:
    """A 1-visitor control next to a 30-visitor treatment (sd=2) must not be overconfident."""
    n_t = 30
    t_mean = 8.0 * scale
    t_sd = 2.0 * scale
    c_val = 7.0 * scale
    payload = {
        "method": "bayesian",
        "primary_metric": "arpu",
        "expected_split": [1, n_t],
        "samples": 20_000,
        "random_seed": 19,
        "decision_policy": {
            "enabled": True,
            "thresholds": {
                "bayes_prob_beats_control": 0.95,
                "max_relative_expected_loss": 0.01,
            },
        },
        "variants": [
            {
                "name": "control",
                "is_control": True,
                "visitors": 1,
                "revenue_sum": c_val,
                "revenue_sum_squares": c_val * c_val,
            },
            {
                "name": "treatment",
                "is_control": False,
                "visitors": n_t,
                "revenue_sum": n_t * t_mean,
                "revenue_sum_squares": (n_t - 1) * t_sd**2 + n_t * t_mean**2,
            },
        ],
    }
    res = analyze(parse_payload(payload))
    assert res.recommendation is not None
    assert res.recommendation.action == "continue_collecting_data"
    assert "insufficient_arpu_variance" in res.risk_flags
    prob = res.comparisons[0].probability_beats_control
    assert prob is not None
    assert 0.5 < prob < 0.85


def test_bayesian_arpu_single_visitor_treatment_cannot_ship_even_with_large_lift() -> None:
    """A treatment with only 1 visitor must never ship, while another valid arm still can."""
    n = 100
    c_mean, c_sd = 10.0, 2.0
    v1_mean, v1_sd = 12.0, 2.0
    only_single = analyze(
        parse_payload(
            {
                "method": "bayesian",
                "primary_metric": "arpu",
                "expected_split": [n, 1],
                "samples": 10_000,
                "random_seed": 7,
                "decision_policy": {
                    "enabled": True,
                    "thresholds": {
                        "bayes_prob_beats_control": 0.95,
                        "max_relative_expected_loss": 0.01,
                    },
                },
                "variants": [
                    {
                        "name": "control",
                        "is_control": True,
                        "visitors": n,
                        "revenue_sum": n * c_mean,
                        "revenue_sum_squares": (n - 1) * c_sd**2 + n * c_mean**2,
                    },
                    {
                        "name": "v_single",
                        "is_control": False,
                        "visitors": 1,
                        "revenue_sum": 1_000.0,
                        "revenue_sum_squares": 1_000.0**2,
                    },
                ],
            }
        )
    )
    assert only_single.recommendation is not None
    assert only_single.recommendation.action == "continue_collecting_data"
    assert "insufficient_arpu_variance" in only_single.risk_flags

    three_arm = analyze(
        parse_payload(
            {
                "method": "bayesian",
                "primary_metric": "arpu",
                "expected_split": [n, n, 1],
                "samples": 10_000,
                "random_seed": 7,
                "decision_policy": {
                    "enabled": True,
                    "thresholds": {
                        "bayes_prob_beats_control": 0.95,
                        "max_relative_expected_loss": 0.01,
                    },
                },
                "variants": [
                    {
                        "name": "control",
                        "is_control": True,
                        "visitors": n,
                        "revenue_sum": n * c_mean,
                        "revenue_sum_squares": (n - 1) * c_sd**2 + n * c_mean**2,
                    },
                    {
                        "name": "v1",
                        "is_control": False,
                        "visitors": n,
                        "revenue_sum": n * v1_mean,
                        "revenue_sum_squares": (n - 1) * v1_sd**2 + n * v1_mean**2,
                    },
                    {
                        "name": "v_single",
                        "is_control": False,
                        "visitors": 1,
                        "revenue_sum": 1_000.0,
                        "revenue_sum_squares": 1_000.0**2,
                    },
                ],
            }
        )
    )
    assert three_arm.recommendation is not None
    assert three_arm.recommendation.action == "ship_v1"
    assert "insufficient_arpu_variance" in three_arm.risk_flags


def test_bayesian_duration_arpu_never_plans_single_visitor_arms() -> None:
    """Planning must require at least 2 visitors per arm, matching analyze/recommend."""
    from ablift.planning import bayesian_duration_arpu

    plan = bayesian_duration_arpu(
        baseline_mean=10.0,
        baseline_sd=1.0,
        relative_mde=10.0,
        daily_total_traffic=2,
        max_relative_expected_loss=0.01,
        max_days=14,
        sims=200,
        posterior_draws=500,
        seed=7,
    )
    assert plan.estimated_days is not None
    assert plan.estimated_days >= 2.0
    assert plan.n_per_variant is not None
    assert plan.n_per_variant >= 2

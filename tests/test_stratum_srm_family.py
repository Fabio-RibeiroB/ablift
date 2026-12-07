"""The per-stratum SRM gate is corrected for the number of strata (#212).

Any failing stratum blocks the recommendation and fails ``--aa``, so the gate is one test over
all K strata. Each stratum is checked at ``0.001 / K`` (Bonferroni), which keeps the chance of
blocking a correctly split experiment near 0.001 whatever K is. Uncorrected, that chance is
``1 - 0.999 ** K``: 2.0%, 4.9% and 9.5% at K = 20, 50 and 100.
"""

from __future__ import annotations

import pytest
from scipy.stats import binom, chi2

from ablift.engine import analyze, validate_analysis_input
from ablift.frequentist import SRM_THRESHOLD, evaluate_srm
from ablift.models import VariantInput
from ablift.parsing import parse_payload

STRATUM_SIZE = 4000


def _payload(counts: list[tuple[int, int]], *, recommend: bool = False) -> dict:
    """A fixed-horizon stratified payload, 5% conversion in every cell."""
    payload: dict = {
        "experiment_name": "stratum-srm-family",
        "method": "fixed",
        "primary_metric": "conversion_rate",
        "strata": [
            {
                "name": f"s{idx}",
                "variants": [
                    {
                        "name": "control",
                        "is_control": True,
                        "visitors": control,
                        "conversions": round(0.05 * control),
                    },
                    {
                        "name": "treatment",
                        "visitors": treatment,
                        "conversions": round(0.05 * treatment),
                    },
                ],
            }
            for idx, (control, treatment) in enumerate(counts)
        ],
    }
    if recommend:
        payload["decision_policy"] = {"enabled": True}
    return payload


def _arms(control: int, treatment: int) -> list[VariantInput]:
    return [
        VariantInput(name="control", visitors=control, is_control=True),
        VariantInput(name="treatment", visitors=treatment),
    ]


def _exact_stratum_failure_probability(n: int, share: float, n_strata: int) -> float:
    """P(one correctly split stratum of ``n`` users fails), summed over Binomial(n, share)."""
    return float(
        sum(
            binom.pmf(control, n, share)
            for control in range(n + 1)
            if not evaluate_srm(
                _arms(control, n - control), [share, 1 - share], n_strata=n_strata
            ).passed
        )
    )


def test_exact_false_block_rate_stays_near_nominal() -> None:
    """Closed form: with independent strata, P(block) = 1 - (1 - P(one stratum fails)) ** K.

    Checked at the strongest case: 100 strata at a 50/50 split.
    """
    n_strata, share = 100, 0.5
    per_stratum = _exact_stratum_failure_probability(STRATUM_SIZE, share, n_strata)
    corrected = 1.0 - (1.0 - per_stratum) ** n_strata
    # The binomial is discrete and the chi-square tail approximate, so "near" is within 25%.
    assert 0.5 * SRM_THRESHOLD < corrected < 1.25 * SRM_THRESHOLD

    uncorrected_per_stratum = _exact_stratum_failure_probability(STRATUM_SIZE, share, 1)
    uncorrected = 1.0 - (1.0 - uncorrected_per_stratum) ** n_strata
    assert uncorrected == pytest.approx(1.0 - (1.0 - SRM_THRESHOLD) ** n_strata, rel=0.1)
    assert uncorrected > 15 * corrected


def test_stratum_p_value_and_cutoff_match_scipy() -> None:
    control, treatment = 2110, 1890
    n_strata = 50
    result = evaluate_srm(_arms(control, treatment), n_strata=n_strata)
    expected = (control + treatment) / 2
    statistic = ((control - expected) ** 2 + (treatment - expected) ** 2) / expected
    p_value = float(chi2.sf(statistic, df=1))
    assert result.p_value == pytest.approx(p_value, rel=1e-9)
    assert result.passed is (p_value >= 0.001 / n_strata)


def test_broken_stratum_still_blocks() -> None:
    """One stratum 7.5% short in treatment among K otherwise exact 50/50 strata."""
    n_strata = 20
    counts = [(2000, 2000)] * n_strata
    counts[3] = (2000, 1700)
    inp = parse_payload(_payload(counts, recommend=True))

    result = analyze(inp)
    assert result.stratified is not None
    assert [s.name for s in result.stratified.strata if not s.srm.passed] == ["s3"]
    assert "stratum_srm_detected" in result.risk_flags
    assert result.recommendation is not None
    assert result.recommendation.action == "investigate_data_quality"
    assert "'s3'" in result.recommendation.rationale
    reason = result.stratified.strata[3].srm.reason
    assert f"for each of {n_strata} strata (0.001 / {n_strata})" in reason

    aa = analyze(parse_payload(_payload(counts)), aa_mode=True).aa_check
    assert aa is not None
    assert aa["srm_failed_strata"] == ["s3"]
    assert aa["passed"] is False

    assert "stratum_srm_detected" in validate_analysis_input(inp)["risk_flags"]


def test_cutoff_scales_with_the_number_of_strata() -> None:
    """2000 vs 1780 has p = 3.5e-4: below 0.001 / 2, above 0.001 / 50."""
    skewed = (2000, 1780)
    p_value = float(chi2.sf((220**2) / 3780, df=1))
    assert 0.001 / 50 < p_value < 0.001 / 2

    few = parse_payload(_payload([skewed, (2000, 2000)], recommend=True))
    few_result = analyze(few)
    assert few_result.recommendation is not None
    assert few_result.recommendation.action == "investigate_data_quality"
    assert "stratum_srm_detected" in validate_analysis_input(few)["risk_flags"]

    many_counts = [skewed] + [(2000, 2000)] * 49
    many = parse_payload(_payload(many_counts, recommend=True))
    many_result = analyze(many)
    assert many_result.stratified is not None
    assert many_result.stratified.strata[0].srm.p_value == pytest.approx(p_value, rel=1e-9)
    assert many_result.stratified.strata[0].srm.passed is True
    assert "stratum_srm_detected" not in many_result.risk_flags
    assert many_result.recommendation is not None
    assert many_result.recommendation.action != "investigate_data_quality"
    assert "stratum_srm_detected" not in validate_analysis_input(many)["risk_flags"]
    aa = analyze(parse_payload(_payload(many_counts)), aa_mode=True).aa_check
    assert aa is not None
    assert aa["srm_failed_strata"] == []


def test_pooled_srm_keeps_the_uncorrected_threshold() -> None:
    """The top-level ``srm`` check is one test, whatever the number of strata."""
    # Every stratum is 50 short in treatment: each passes, and the pool of 20 has
    # p = 3.7e-4, which fails at 0.001 and would pass at 0.001 / 20.
    counts = [(2000, 1950)] * 20
    pooled_p = float(chi2.sf((1000**2) / 79000, df=1))
    assert 0.001 / 20 < pooled_p < 0.001
    inp = parse_payload(_payload(counts))
    result = analyze(inp)
    assert result.stratified is not None
    assert all(s.srm.passed for s in result.stratified.strata)
    assert result.srm.p_value == pytest.approx(pooled_p, rel=1e-9)
    assert result.srm.passed is False
    assert result.srm.reason.endswith("< 0.001, the SRM threshold.")
    assert "srm_detected" in result.risk_flags
    assert "stratum_srm_detected" not in result.risk_flags
    assert validate_analysis_input(inp)["risk_flags"] == ["srm_detected"]


def test_three_arm_stratum_matches_scipy() -> None:
    n_strata = 20
    observed = [1480, 1300, 1220]
    split = [0.4, 0.3, 0.3]
    arms = [
        VariantInput(name="control", visitors=observed[0], is_control=True),
        VariantInput(name="a", visitors=observed[1]),
        VariantInput(name="b", visitors=observed[2]),
    ]
    result = evaluate_srm(arms, split, n_strata=n_strata)
    expected = [sum(observed) * share for share in split]
    statistic = sum((o - e) ** 2 / e for o, e in zip(observed, expected, strict=True))
    p_value = float(chi2.sf(statistic, df=2))
    assert 0.001 / 100 < p_value < 0.001 / 2
    assert result.p_value == pytest.approx(p_value, rel=1e-9)
    assert result.passed is (p_value >= 0.001 / n_strata)


def test_reason_tells_a_p_value_from_the_cutoff_it_rounds_to() -> None:
    """p = 4.99992e-05 against 5e-05 must not read ``p = 5e-05 < 5e-05``."""
    result = evaluate_srm(_arms(1380, 1175), n_strata=20)
    assert result.passed is False
    assert "p = 4.9999e-05 < 5e-05, the SRM threshold for each of 20 strata" in result.reason

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class VariantInput:
    name: str
    visitors: int
    conversions: int = 0
    revenue_sum: float | None = None
    revenue_sum_squares: float | None = None
    is_control: bool = False
    expected_share: float | None = None
    numerator_sum: float | None = None
    numerator_sum_squares: float | None = None
    denominator_sum: float | None = None
    denominator_sum_squares: float | None = None
    numerator_denominator_sum: float | None = None
    covariate_sum: float | None = None
    covariate_sum_squares: float | None = None
    outcome_covariate_sum: float | None = None
    covariate_sums: list[float] | None = None
    covariate_gram: list[list[float]] | None = None
    outcome_covariate_sums: list[float] | None = None
    # Row-level observations for a quantile metric, one per randomization unit.
    values: list[float] | None = None
    # Centred sum of squared revenue, set only from raw rows (``RowArpuMomentsPayload``), never
    # from JSON: ``revenue_sum_squares`` cannot resolve it when values sit far from zero.
    revenue_centred_ss: float | None = None
    # Centred ratio sums ``(s_yy, s_xx, s_xy)`` of numerator and denominator, set only from raw
    # rows (``RowRatioMomentsPayload``), never from JSON: the raw sums cannot resolve them when
    # values sit far from zero (issue #402).
    ratio_centred_sums: tuple[float, float, float] | None = None


@dataclass
class GuardrailInput:
    name: str
    control: float | None = None
    treatment: float | None = None
    direction: str = "decrease"
    max_relative_change: float = 0.0
    metric: str | None = None
    variants: list[VariantInput] | None = None
    # mSPRT mixing scale for this statistical guardrail, in its metric's unit; None means the
    # default for its own data. Never the primary metric's sequential_tau.
    sequential_tau: float | None = None
    # Statistical guardrails only: "harm" (the default when None) fails on a proven
    # regression; "non_inferiority" passes only when the data rule one out (issue #172).
    test: str | None = None
    # Quantile level in (0, 1) when metric is 'quantile' (0.95 for a p95).
    quantile: float | None = None


GUARDRAIL_TESTS = ("harm", "non_inferiority")
# Starts the part of a recommendation's rationale that says an inconclusive non-inferiority
# guardrail held the ship decision (issue #172); the report looks for it.
GUARDRAIL_HOLD_NOTE = "Not shipped: the non-inferiority guardrail(s)"


@dataclass
class SecondaryMetricInput:
    name: str
    metric: str
    variants: list[VariantInput]
    # As GuardrailInput.sequential_tau.
    sequential_tau: float | None = None
    # As GuardrailInput.quantile.
    quantile: float | None = None


DEFAULT_MAX_EXPECTED_LOSS = 0.001
DEFAULT_MAX_RELATIVE_EXPECTED_LOSS = 0.01


# The decision_policy fields only Bayesian recommendations read.
BAYESIAN_POLICY_KEYS = (
    "bayes_prob_beats_control",
    "max_expected_loss",
    "max_relative_expected_loss",
)


@dataclass
class DecisionThresholds:
    """Bayesian ship thresholds.

    Expected loss is capped either absolutely (``max_expected_loss``, in metric units) or
    relative to ``|control value|`` (``max_relative_expected_loss``), never both. With
    neither set, ``conversion_rate`` uses the absolute default (``0.001``) and ``arpu`` /
    ``ratio`` use the relative default (``0.01``, i.e. 1% of ``|control value|``).
    """

    bayes_prob_beats_control: float = 0.95
    max_expected_loss: float | None = None
    max_relative_expected_loss: float | None = None


@dataclass
class DecisionPolicy:
    enabled: bool = False
    thresholds: DecisionThresholds | None = None
    source: str = "none"


@dataclass
class BetaPrior:
    alpha_prior: float
    beta_prior: float


@dataclass
class NigPrior:
    mu0: float
    kappa0: float
    alpha0: float
    beta0: float


@dataclass
class BayesianPriors:
    beta: BetaPrior | None = None
    nig: NigPrior | None = None


@dataclass
class StratumInput:
    name: str
    variants: list[VariantInput]


@dataclass(frozen=True)
class CrossFitCupedPayload:
    """Internal carrier for row-level K-fold cross-fitted CUPED moments.

    Instantiated only by row-level connectors, never by JSON deserialization, so
    untrusted JSON input cannot inject arbitrary adjusted arm moments.
    """

    folds: int
    seed: int
    arms: dict[str, dict[str, Any]]
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class RowCupedMomentsPayload:
    """Internal carrier for centred CUPED moments computed from raw rows.

    Instantiated only by row-level connectors, never by JSON deserialization, so
    untrusted JSON input cannot override the moments its aggregates imply. The covariate
    origin is shared by all arms; each arm holds ``n``, ``s_yy``, ``x_offset`` (its covariate
    mean minus the origin), ``s_xx`` and ``s_xy``.
    """

    covariate_origin: list[float]
    arms: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class RowArpuMomentsPayload:
    """Internal carrier for each arm's centred sum of squared revenue, computed from raw rows.

    Instantiated only by row-level connectors, never by JSON deserialization. ``arms`` maps a
    variant name to its centred sum of squares; ``strata`` maps a stratum name to the same.
    """

    arms: dict[str, float]
    strata: dict[str, dict[str, float]]


@dataclass(frozen=True)
class RowRatioMomentsPayload:
    """Internal carrier for each arm's centred ratio sums, computed from raw rows.

    Instantiated only by row-level connectors, never by JSON deserialization. ``arms`` maps a
    variant name to its ``(s_yy, s_xx, s_xy)`` centred sums of squares and cross products of
    numerator and denominator; ``strata`` maps a stratum name to the same.
    """

    arms: dict[str, tuple[float, float, float]]
    strata: dict[str, dict[str, tuple[float, float, float]]]


@dataclass
class AnalysisInput:
    experiment_name: str
    method: str
    variants: list[VariantInput]
    primary_metric: str = "conversion_rate"
    alpha: float = 0.05
    sequential_tau: float | None = None
    # Quantile level in (0, 1) when primary_metric is 'quantile'.
    quantile: float | None = None
    # None means the method's default: bonferroni for sequential/fixed, none for bayesian.
    correction: str | None = None
    guardrails: list[GuardrailInput] = field(default_factory=list)
    secondary_metrics: list[SecondaryMetricInput] = field(default_factory=list)
    # None means 'per_metric': each secondary metric is its own family under `correction`.
    secondary_correction: str | None = None
    decision_policy: DecisionPolicy = field(default_factory=DecisionPolicy)
    random_seed: int = 7
    samples: int = 50000
    input_interpretation: dict[str, Any] = field(default_factory=dict)
    expected_split: list[float] | dict[str, float] | None = None
    look_id: str | None = None
    priors: BayesianPriors | None = None
    rope: tuple[float, float] | None = None
    relative_rope: tuple[float, float] | None = None
    # Relative non-inferiority margin, a fraction of the control (fixed only, issue #372).
    non_inferiority_margin: float | None = None
    strata: list[StratumInput] = field(default_factory=list)
    covariate_names: list[str] | None = None
    cross_fit_cuped: CrossFitCupedPayload | None = None
    cuped_row_moments: RowCupedMomentsPayload | None = None


@dataclass
class AnalysisSettings:
    primary_metric: str
    alpha: float
    multiple_comparisons: dict[str, Any]
    sequential_tau: float | None
    # None when the method does no posterior sampling (and, for the seed, no bootstrap).
    samples: int | None
    random_seed: int | None
    priors: dict[str, Any]
    decision_policy: dict[str, Any]
    input_interpretation: dict[str, Any]
    input_hash: str
    # The look's place in a --state history (sequential only); None without --state.
    sequential_state: dict[str, Any] | None = None
    # The look's boundary and place in a group-sequential --state history; None otherwise.
    group_sequential: dict[str, Any] | None = None
    # Absolute path of the pyproject.toml whose [tool.ablift] was applied; set by the CLI.
    config_source: str | None = None
    # Caller-supplied identifier for this look (from JSON look_id or --look-id).
    look_id: str | None = None
    # UTC ISO-8601 timestamp (YYYY-MM-DDTHH:MM:SSZ) set by the CLI; None in pure-Python analyze().
    run_at: str | None = None
    # Configured Region of Practical Equivalence [low, high] on absolute lift.
    rope: list[float] | None = None
    # Configured Region of Practical Equivalence [low, high] on relative lift.
    relative_rope: list[float] | None = None
    # The non-inferiority test (fixed only): margin, scale and one-sided level; None unset.
    non_inferiority: dict[str, Any] | None = None


@dataclass
class RatioComponentLift:
    """Per-unit mean of one side of a ratio (numerator or denominator) in each arm."""

    control_mean: float
    treatment_mean: float
    absolute_lift: float
    # None when the control mean is 0 (or within summation rounding of 0).
    relative_lift: float | None
    # Unpooled standard error of absolute_lift: sqrt(s_c^2 / n_c + s_t^2 / n_t).
    standard_error: float


@dataclass
class RatioComponents:
    numerator: RatioComponentLift
    denominator: RatioComponentLift


@dataclass
class NonInferiorityResult:
    """A treatment's non-inferiority verdict against a relative margin (issue #372).

    ``non_inferior`` is True when ``deciding_bound`` (the comparison's ``relative_ci_low``, at
    1 - alpha_per_comparison, so a one-sided test at half that) lies above ``-margin``; None,
    with ``null_reason``, when there is no finite bound to decide on.
    """

    margin: float
    deciding_bound: float | None
    non_inferior: bool | None
    null_reason: str | None = None


@dataclass
class ComparisonResult:
    treatment: str
    control: str
    metric: str
    control_rate: float
    treatment_rate: float
    absolute_lift: float
    # None when the control is 0: a change relative to 0 is undefined.
    relative_lift: float | None
    p_value: float | None = None
    raw_p_value: float | None = None
    test_statistic: float | None = None
    degrees_of_freedom: float | None = None
    e_value: float | None = None
    e_threshold: float | None = None
    significant: bool | None = None
    probability_beats_control: float | None = None
    expected_loss: float | None = None
    probability_in_rope: float | None = None
    probability_above_rope: float | None = None
    probability_below_rope: float | None = None
    # Interval relation to the configured ROPE (absolute or relative), or None when unset:
    # "above_rope", "below_rope", "equivalent", "futile", "inconclusive", or "undefined".
    rope_status: str | None = None
    # Primary fixed comparisons with a non_inferiority_margin only; None otherwise.
    non_inferiority: NonInferiorityResult | None = None
    probability_best: float | None = None
    multi_arm_expected_loss: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    relative_ci_low: float | None = None
    relative_ci_high: float | None = None
    # The mSPRT mixing scale this comparison used (given or default); None unless sequential.
    sequential_tau: float | None = None
    # Ratio metrics only: which side of the ratio moved (per-unit means of each side).
    ratio_components: RatioComponents | None = None
    # The quantile level compared (0.95 for a p95); None unless metric is 'quantile'.
    quantile: float | None = None
    # Why the test fields are null when the comparison is not tested (issue #243); as
    # InteractionContrast.null_reason.
    null_reason: str | None = None


@dataclass
class BayesianArmSummary:
    variant: str
    is_control: bool
    probability_best: float
    multi_arm_expected_loss: float


@dataclass
class GuardrailResult:
    name: str
    direction: str
    control: float
    treatment: float
    relative_change: float | None  # None when the control is 0
    max_relative_change: float
    passed: bool
    reason: str
    variant: str | None = None
    mode: str = "threshold"
    comparison: ComparisonResult | None = None
    # Statistical guardrails only: the test that set ``passed`` and what the data showed,
    # "regressed", "non_inferior" or "inconclusive" (issue #172).
    test: str | None = None
    outcome: str | None = None


@dataclass
class SecondaryMetricResult:
    name: str
    metric: str
    comparisons: list[ComparisonResult]
    bayesian_arms: list[BayesianArmSummary] | None = None


@dataclass
class DecisionEvidence:
    """The statistic a recommendation was decided on, labelled with what kind of number it is.

    ``kind`` is ``probability_beats_control`` (a Bayesian posterior probability),
    ``p_value`` (fixed-horizon, adjusted), ``always_valid_p_value`` (sequential, adjusted),
    ``repeated_p_value`` (group-sequential, adjusted), ``srm_p_value`` (the SRM chi-square
    test), ``relative_ci_low`` (the deciding bound of a fixed non-inferiority decision, not a
    probability), or ``rule`` (a failed guardrail, unit check or balance check decided the
    action, not one statistic; ``value`` is ``None``). A p-value is never the probability that
    the effect is real.
    """

    kind: str
    value: float | None


@dataclass
class Recommendation:
    action: str
    rationale: str
    evidence: DecisionEvidence
    next_best_action: str
    risk_flags: list[str] = field(default_factory=list)


@dataclass
class SrmResult:
    passed: bool
    p_value: float
    observed: list[int]
    expected: list[float]
    expected_proportions: list[float]
    reason: str


@dataclass
class StratumResult:
    name: str
    weight: float
    visitors: int
    srm: SrmResult
    comparisons: list[ComparisonResult]
    bayesian_arms: list[BayesianArmSummary] | None = None


@dataclass
class InteractionContrast:
    stratum_a: str
    stratum_b: str
    lift_a: float
    lift_b: float
    contrast: float
    se: float | None = None
    p_value: float | None = None
    raw_p_value: float | None = None
    test_statistic: float | None = None
    degrees_of_freedom: float | None = None
    e_value: float | None = None
    e_threshold: float | None = None
    significant: bool | None = None
    probability_positive: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    sequential_tau: float | None = None
    null_reason: str | None = None


@dataclass
class InteractionResult:
    treatment: str
    control: str
    metric: str
    omnibus_q: float | None = None
    omnibus_df: int | None = None
    omnibus_p_value: float | None = None
    omnibus_significant: bool | None = None
    contrasts: list[InteractionContrast] = field(default_factory=list)


@dataclass
class StratifiedResult:
    strata: list[StratumResult]
    overall: list[ComparisonResult]
    interactions: list[InteractionResult]
    bayesian_arms: list[BayesianArmSummary] | None = None
    risk_flags: list[str] = field(default_factory=list)


SCHEMA_VERSION = "1"


@dataclass
class AnalysisResult:
    experiment_name: str
    method: str
    analysis_settings: AnalysisSettings
    control_variant: str
    comparisons: list[ComparisonResult]
    guardrails_passed: bool
    guardrails: list[GuardrailResult]
    srm: SrmResult
    recommendation: Recommendation | None
    bayesian_arms: list[BayesianArmSummary] | None = None
    secondary_metrics: list[SecondaryMetricResult] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)
    aa_check: dict[str, Any] | None = None
    stratified: StratifiedResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": SCHEMA_VERSION, **asdict(self)}

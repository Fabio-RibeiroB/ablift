# Inputs

How to give `ablift analyze` your experiment data: which metric model to use, the JSON contract, positional CSV/XLSX layouts, named columns for wide exports, stdin, and project-level defaults.

## Choosing the metric model

Use `primary_metric: "conversion_rate"` when each row represents:
- a denominator count
- a success count
- successes that cannot exceed the denominator

Examples that fit this model:
- sessions and click-through sessions
- users and purchasers
- emails delivered and openers
- visits and visits with at least one signup

Use `primary_metric: "arpu"` (average revenue per visitor) when you have row-level per-visitor revenue or aggregate revenue statistics per variant:
- `visitors`
- `revenue_sum`
- `revenue_sum_squares` (needed to estimate variance)

For heavy-tailed row-level ARPU data (e.g. whale-dominated revenue):
- Pass `--winsorize Q` (with `0.5 < Q < 1.0`, e.g. `--winsorize 0.99`) to cap outcomes at the **pooled** Q-quantile across all variants before analysis (preventing any arm from shifting its own cap). Cap value, capped counts, and variance reduction are recorded in `analysis_settings.input_interpretation.winsorization`. Passing `--winsorize` with aggregated inputs or non-ARPU metrics exits with a usage error (exit code 2).
- Add `--winsorize-covariates` to also cap each CUPED covariate (`--covariate-column`) at its own pooled Q-quantile. A pre-period revenue covariate left raw keeps its whales while their outcome is capped, so on heavy-tailed revenue it usually predicts the capped outcome less well and CUPED removes less variance; compare `cuped.variance_reduction_pct` with and without the flag. The cap uses only pre-experiment values, so the covariate stays independent of assignment. With `--cuped-missing indicator`, blank cells take no part in the cap: it is the Q-quantile of the covariate's non-blank values, and the blanks are filled with 0 afterwards. Covariates that only hold 0 and 1 are left as they are. A cap that would make a covariate constant (pre-period revenue that is 0 for over 99% of users, capped at its 0.99 quantile of 0) exits 1 naming the covariate, because CUPED would then remove no variance with it. Each capped covariate's cap and counts are recorded in `winsorization.covariates`.
- `ablift` automatically checks ARPU tail heaviness (exact skewness, max/mean ratio, and Kohavi's $355 g_1^2$ CLT rule for row-level data; CV $> 3.0$ for aggregated data) and attaches `heavy_tailed_revenue` to top-level `risk_flags` and `analysis_settings.input_interpretation.arpu_tail_diagnostics` when tails are heavy.
- Optionally pass `--bootstrap-samples N` (`>= 100`, and at most 1,000,000,000 resampled rows in total, about 10 s of CPU; larger values are a usage error that states the maximum for your data) on row-level ARPU inputs to compute a percentile bootstrap confidence interval cross-check in `analysis_settings.input_interpretation.bootstrap_ci`. Its `confidence_level` is `1 - alpha_per_comparison` for `fixed`, `sequential` and `group-sequential` (the level of the comparison intervals) and `1 - alpha` for `bayesian` (the credible level); the report line states the level. Under `sequential` and `group-sequential` it is a single-look interval and does not hold across repeated looks, which the report line says. `--bootstrap-samples` cannot be combined with CUPED (`--covariate-column` or `covariate=` in `--columns`; exit code 2), because the bootstrap resamples the unadjusted outcome.

Use `primary_metric: "ratio"` when your randomization unit (e.g. `visitors` / users) differs from the metric denominator — such as click-through rate (clicks / impressions), average order value (revenue / orders), or pages per session. `ablift` estimates the variance via the bivariate Delta method (Deng, Knoblich & Lu 2018) across randomization units so intra-user correlation is accounted for accurately across `bayesian`, `sequential`, and `fixed` modes, as well as statistical guardrails and secondary metrics.

Use a **quantile metric** (`quantile`) when the metric is a percentile of a skewed per-unit value, such as p95 page-load latency or median time to first action. It compares the arms' sample quantiles at the level you choose (`0.95` for a p95, `0.5` for the median), so it needs the values themselves: row-level CSV/XLSX/stdin for the primary metric, or a `values` list per arm in JSON, for the primary metric, a secondary metric or a statistical guardrail. A quantile has no sufficient statistics like the sums the other metrics aggregate. Quantile metrics run under `--method fixed` only (any other method is an error), and assume one value per randomization unit; see [Quantile metrics](methods.md#quantile-metrics) for the interval and its limits.

```bash
ablift analyze examples/latency_rows.csv --method fixed --primary-metric quantile --quantile 0.95
ablift analyze examples/latency_guardrail.json
```

For `primary_metric: "ratio"`, provide either:
- **Row-level CSV/XLSX** (one row per randomization unit) with `--primary-metric ratio` and columns `name, numerator, denominator [, is_control]` (per-unit denominator may be `0`, e.g. users with zero orders)
- **Aggregated JSON/CSV/XLSX** with per-variant sufficient statistics:
  - `visitors` (at least `2` randomization units)
  - `numerator_sum`, `numerator_sum_squares`
  - `denominator_sum` (must be positive), `denominator_sum_squares`
  - `numerator_denominator_sum` ($\sum_i Y_i X_i$)

## Input rules

The input contract is strict about semantics, not source column names.

For JSON input, `ablift schema analyze-input` is the contract: anything it rejects, `analyze` rejects with exit `1` or `2`, and no input produces a traceback (checked by `tests/test_input_contract.py`). For an optional field, `null` means the same as leaving the field out, so defaults, CLI flags and (for the settings it accepts) `[tool.ablift]` config still apply: this covers the top-level settings (`experiment_name`, `method`, `primary_metric`, `alpha`, `samples`, `random_seed`, `guardrails`, `secondary_metrics`, `strata`, `input_interpretation`, and `variants` when `strata` is given), the `decision_policy` thresholds, and a guardrail's or secondary metric's per-variant `visitors` and `is_control` (inherited from the primary arm). Any other value must match the schema: `method: ""` or `method: 0` is an error, not the default, and `is_control` must be a JSON boolean everywhere.

`ablift` separates:
- inference settings: method, metric, priors, alpha, posterior sample count, random seed
- decision policy: opt-in rule-based recommendations (off by default across all methods)

By default, `ablift analyze` returns statistical estimates (`comparisons`, `bayesian_arms`), `srm`, `guardrails`, `secondary_metrics`, and top-level `risk_flags`, leaving `recommendation` as `null`. Pass `--recommend` (or set `decision_policy.enabled = true` in JSON or `pyproject.toml`) to opt in to an automated recommendation under `bayesian`, `sequential`, or `fixed` (`group-sequential` does not support one yet: `--recommend` exits `2`, and a policy from the input file or `pyproject.toml` exits `1`). Use `--no-recommend` to disable a policy configured in the input file or `pyproject.toml`.

For analysis inputs:
- at least 2 variants are required
- variant names must be unique, non-empty strings. Surrounding whitespace is stripped on every input path (JSON, CSV, XLSX, including `expected_split` keys), so `" control"` is `control`. Names that differ only by case or Unicode form (`New_Checkout` vs `new_checkout`, composed vs decomposed `café`) are rejected rather than read as two arms, and names may not contain control characters such as NUL. `ablift srm` applies the same rules to named arms
- exactly 1 variant must have `is_control: true` (a JSON boolean; `"true"` as a string is rejected)
- `method` must be `bayesian`, `sequential`, `fixed`, or `group-sequential`, with no default: set it here, with `--method` or with `[tool.ablift] method`, or `analyze` exits `2` (`group-sequential` needs `--state` and, at the first look, `--max-n-total`; see [Group-sequential tests](methods.md#group-sequential-tests))
- `primary_metric` must be `conversion_rate`, `arpu`, `ratio`, or `quantile`
- `visitors` must be a positive integer (at least `2` for `ratio`)
- a `quantile` metric (primary, secondary or statistical guardrail) needs its level, `quantile` in `(0, 1)`, and `method: "fixed"`; each arm needs a non-empty `values` list of finite numbers (`visitors` defaults to their count and must equal it when given), enough of them to bracket the quantile (at least 8 for the median, 73 for p95, 381 for p99), and, when values tie, at least 7 distinct values around the quantile (see [ties and rounding](methods.md#quantile-metrics)). `values` is rejected for any other metric, and a quantile primary metric cannot be stratified or CUPED-adjusted
- `conversions` must be a non-negative integer and cannot exceed `visitors`
- `alpha` must be in `[1e-10, 1)` (below `1e-10` the normal quantile at `1 - alpha/2` cannot be computed accurately); `sequential_tau` (top-level, per secondary metric or per statistical guardrail) must be a positive finite number, and is only valid for `sequential`
- for `arpu`, each variant must also include `revenue_sum` and `revenue_sum_squares`, with `revenue_sum_squares` at least `revenue_sum**2 / visitors` (the sum of each user's squared revenue, not a variance); a shortfall beyond rounding is rejected
- for `ratio`, each variant must include `numerator_sum`, `numerator_sum_squares`, `denominator_sum`, `denominator_sum_squares`, and `numerator_denominator_sum`
- every sum and sum of squares (ARPU, ratio and CUPED fields) must be a finite number no larger than `1e150` in magnitude, so that squaring it cannot overflow; rescale larger values (for example to thousands of the unit), which leaves statistical results unchanged (for Bayesian decisions, use `max_relative_expected_loss` or rescale `max_expected_loss`). Counts (`visitors`, `conversions`) above `1e150` are rejected too, in `ablift analyze` and `ablift srm`. An analysis whose inputs are still too extreme to compute exits `1` with an `Error:` naming the problem rather than emitting `NaN` or `Infinity`

Bayesian defaults:
- posterior sample count defaults to `50000`, and `samples × variants` may not exceed 20,000,000 (about 160 MB per array); larger values are rejected with the maximum for your variant count
- random seed defaults to `7`
- conversion-rate prior is `Beta(1, 1)` (configurable via JSON `priors.beta` or `--prior-beta ALPHA,BETA`)
- ARPU (and CUPED) prior is the location- and scale-invariant Jeffreys / reference prior `p(mu, sigma^2) proportional to 1 / sigma^2` (Normal-Inverse-Gamma limit `mu0=null`, `kappa0=0`, `alpha0=-0.5`, `beta0=0`, `beta0_scale="reference"`), giving each arm with `n >= 2` the exact `Student-t_{n-1}(x_bar, s / sqrt(n))` marginal posterior without shrinking toward zero or pooling variance across arms. Single-visitor ARPU arms (`visitors < 2`) fall back to a unit-information variance prior (`kappa0=0`, `alpha0=0.5`, `beta0 = 0.5 * s2` from the pooled variance or between-arm mean variance). Configurable via JSON `priors.nig` or `--prior-nig MU0,KAPPA0,ALPHA0,BETA0` (which sets `beta0_scale: "fixed"` and applies directly to all arms, including single-visitor arms)
- ratio posterior uses an asymptotic normal approximation parameterized by the Delta-method variance (`delta_normal_asymptotic`); custom priors are not supported for `ratio`
- ROPE (Region of Practical Equivalence) is unset by default; configure via JSON `rope: [low, high]` or `--rope HALF` / `--rope=LOW,HIGH` (absolute lift), or `relative_rope` / `--relative-rope` (relative lift), to report `probability_below_rope`, `probability_in_rope`, and `probability_above_rope`. A ROPE works with every method and gates `--recommend`; see [Minimum meaningful lift](methods.md#minimum-meaningful-lift-rope-gating)

Opt-in recommendations:
- `--recommend` / `--no-recommend` enables or disables automated recommendation output (works with `bayesian`, `sequential`, and `fixed`).
- In Bayesian mode, passing `--prob-threshold` (default `0.95`), `--max-expected-loss` (in metric units; defaults to `0.001` for `conversion_rate`) or `--max-relative-expected-loss` (a fraction of `|control value|`; defaults to `0.01` for `arpu` and `ratio`) also implies `--recommend`. Pass at most one of the two expected-loss flags (both exit `2`); see [Expected-loss thresholds](methods.md#expected-loss-thresholds).

Sequential defaults:
- `alpha` defaults to `0.05`
- `sequential_tau` (CLI `--sequential-tau`) is the mSPRT mixing parameter: the prior standard deviation of the effect on the absolute scale. It defaults to 10% of the average of the two arms' rates (conversion) or absolute means (ARPU and ratios), so a control of 0 does not collapse it (see [Units](methods.md)). `ablift duration` and `ablift power` use the same rule at the planned means (the baseline and the baseline with the MDE applied), so a plan is for the test `analyze` runs. Pass it explicitly if you expect much larger or smaller effects. An explicit value is in the metric's unit (dollars, say), so rescale it along with the data; only the default is unit-free.
- `sequential_tau` and `--sequential-tau` apply to the primary metric only. Each secondary metric and statistical guardrail takes its own optional `sequential_tau` in the JSON payload, in its own metric's unit, or else the default for its own data; it never inherits the primary's. A conversion-rate guardrail's default is at least `0.01 * sqrt(p * (1 - p))` at the average rate `p` (1% of the per-user standard deviation), which only differs from the 10% rule below a ~1% rate: a rare error or crash rate rising from 3/10,000 to 40/10,000 now fails its guardrail, and with 10,000 users per arm a rise from a control of 0 is caught after about 23 events rather than 55. Only guardrails get this floor: `ablift duration` and `ablift power` plan with the 10% rule, so changing the primary or secondary default would make plans disagree with `analyze`, and guardrails are not planned. Set a guardrail's own `sequential_tau` to the size of rise you need to catch (for example `0.003` for 0.3 percentage points) to catch it sooner. Each sequential comparison reports the tau it used as `sequential_tau`.
- You may look at results as often as you like: the false-positive rate stays at `alpha` for the decisions you take at the run where you stop. To act on rejections collected across several runs, keep the default `bonferroni` or use `holm`; see [what peeking covers](methods.md#multiple-comparisons).

Fixed-horizon defaults (`--method fixed`):
- `alpha` defaults to `0.05` (Bonferroni-adjusted across `n_variants - 1` comparisons, matching `ablift duration --method fixed`; pick another [correction](methods.md#multiple-comparisons) with `--correction`).
- **Single-look assumption:** fixed-horizon p-values and confidence intervals are only valid when evaluated **once** at the planned end of the test. Do not peek repeatedly with `--method fixed`; supplying `--look-id` (or JSON `look_id`) with `--method fixed` adds `fixed_horizon_peeking` to `risk_flags`. Use `--method sequential --state` for ongoing monitoring.

Method-scoped CLI flag validation:
- `--sequential-tau` is rejected with exit code 2 unless `--method sequential` is active.
- `--correction` other than `none` is rejected with exit code 2 under `--method bayesian`, and `--correction ebh` unless `--method sequential` is active.
- `--samples`, `--prior-beta`, `--prior-nig`, `--prob-threshold`, `--max-expected-loss`, and `--max-relative-expected-loss` (and `--random-seed` unless `--bootstrap-samples`, `--cuped-folds` or `--aa-resamples` is also passed) are rejected with exit code 2 unless `--method bayesian` is active. Passing both `--prior-beta` and `--prior-nig` also exits with code 2.

Internal field meanings:
- `name`: variant label
- `visitors`: denominator units exposed to the experiment
- `conversions`: success units for the primary outcome
- `is_control`: whether the row is the control variant

## JSON input

Each key may appear only once in an object. A repeated key at any depth exits `1` with an error naming the key, in `analyze` input, `srm --input`, `duration --input` and `--state` files, so a concatenated or templated payload is never read with only its last copy.

Top-level fields:
- `experiment_name` (str)
- `look_id` (optional non-empty str; CLI `--look-id`): caller-supplied identifier for this look, echoed in `analysis_settings.look_id` and excluded from `analysis_settings.input_hash`. With `method: "fixed"`, adds `fixed_horizon_peeking` to `risk_flags`. With `method: "bayesian"` it adds no flag: `bayesian_repeated_looks` comes from the looks recorded in `--state` (see [Repeated Bayesian looks](methods.md#repeated-bayesian-looks))
- `method` (`"bayesian"`, `"sequential"`, `"fixed"`, or `"group-sequential"`)
- `primary_metric` (`"conversion_rate"`, `"arpu"`, `"ratio"`, or `"quantile"`)
- `quantile` (float in `(0, 1)`; CLI `--quantile`): the quantile level, required when `primary_metric` is `"quantile"` and rejected otherwise
- `alpha` (float, default `0.05`)
- `correction` (optional: `"bonferroni"` (default), `"holm"`, `"bh"`, `"ebh"` or `"none"`; sequential, fixed and group-sequential only, `"ebh"` sequential only, and group-sequential `"bonferroni"` or `"none"` only; see [Multiple comparisons](methods.md#multiple-comparisons))
- `sequential_tau` (optional float, sequential mode only; rejected for `bayesian` and `fixed`; default 10% of the average of the two arms' rates or means). It applies to the primary metric only; secondary metrics and statistical guardrails set their own
- `variants` (list): exactly one row must include `"is_control": true`
- `expected_split` (optional): expected traffic allocation weights for the SRM check, either as a list of positive numbers matching `variants` order (e.g. `[0.9, 0.1]` or `[90, 10]`) or an object mapping each variant name to a positive number (e.g. `{"control": 0.8, "v1": 0.2}`). Weights are normalized to sum to `1.0`. Defaults to an equal `1/k` split when omitted. Cannot be combined with per-variant `expected_share`.
- `guardrails` (optional list): supports both **statistical per-variant guardrails** (`metric` + `variants`) and **threshold guardrails** (`control` + `treatment` floats), which compare two point values with no uncertainty; a statistical guardrail takes an optional `test`, `"harm"` (default) or `"non_inferiority"`
- `secondary_metrics` (optional list): additional `conversion_rate`, `arpu`, `ratio`, or `quantile` metrics evaluated with the same inference method for full-experiment readouts (informational only; never block recommendations)
- `secondary_correction` (optional: `"per_metric"` (default) or `"bh"`; sequential and fixed only): `"bh"` controls the false discovery rate across every (secondary metric, treatment) pair, with Benjamini-Hochberg (fixed) or e-BH (sequential); see [Multiple comparisons](methods.md#multiple-comparisons)
- `decision_policy` (optional, opt-in across all methods):
  - `enabled` (bool, default `false` when omitted)
  - `bayes_prob_beats_control` (Bayesian mode only, default `0.95`). This and the two expected-loss fields are rejected under the other methods (exit `1`), which do not read them; `null` still means unset
  - `max_expected_loss` (Bayesian mode only, in metric units; defaults to `0.001` for `conversion_rate`)
  - `max_relative_expected_loss` (Bayesian mode only): expected-loss cap as a fraction of `|control value|`, e.g. `0.01` for 1% (default `0.01` for `arpu` and `ratio`). Not with `max_expected_loss` (exit `1`); see [Expected-loss thresholds](methods.md#expected-loss-thresholds)
  - Any other field is rejected (exit `1`). Threshold fields sit directly in `decision_policy`, not under a nested `thresholds` object as in `analysis_settings.decision_policy` output
- `samples` (default `50000`, at least `1000`, Bayesian mode only; rejected for `sequential` and `fixed`). Lower values, including zero and negative ones, are rejected (see [exit codes](agents.md#exit-codes)). More draws steady results near a decision threshold or at small `alpha`; see [Methods](methods.md)
- `random_seed` (non-negative integer, default `7`, Bayesian mode only; rejected for `sequential` and `fixed`). On the CLI, `--random-seed` also seeds the row-level ARPU `--bootstrap-samples` CI, `--cuped-folds` cross-fitting and `--aa-resamples` reassignments for any method.
- `priors` (optional object, Bayesian mode only; rejected for `sequential` and `fixed`):
  - `beta`: `{"alpha_prior": float in (0, 1e15], "beta_prior": float in (0, 1e15]}` — for unadjusted `conversion_rate` (CLI `--prior-beta ALPHA,BETA`)
  - `nig`: `{"mu0": float, "kappa0": float in (0, 1e15], "alpha0": float in (0, 1e15], "beta0": float > 0}` — for `arpu` and CUPED-adjusted metrics (CLI `--prior-nig MU0,KAPPA0,ALPHA0,BETA0`)
  - Must match the active Bayesian model family (`beta` for unadjusted `conversion_rate`, `nig` for `arpu` or CUPED; rejected for `ratio`). Applies only to the primary metric (never leaks into secondary metrics or statistical guardrails).
- `rope` (optional 2-element list `[low, high]` with `low <= 0 < high`, every method): Region of Practical Equivalence on the **absolute lift** scale (CLI `--rope HALF` for `[-HALF, HALF]`, or `--rope=LOW,HIGH` for explicit bounds). Applies only to the primary metric, adds `rope_status` to each comparison and gates the recommendation (see [Minimum meaningful lift](methods.md#minimum-meaningful-lift-rope-gating)).
- `relative_rope` (optional `[low, high]` with `low <= 0 < high`, `bayesian`, `fixed`, or `sequential`; not with `rope` or `group-sequential`, where `--relative-rope` exits `2` and the JSON field exits `1`): the same on the **relative lift**, as a fraction of the control (CLI `--relative-rope 0.02` or `--relative-rope=-0.01,0.02`). With strata it needs `method: "bayesian"`.
- `non_inferiority_margin` (optional number strictly between 0 and 1, `fixed` only; not with `strata`, `rope`, `relative_rope`, or `correction` `holm` or `bh`): a relative non-inferiority margin for the primary metric, as a fraction of the control (CLI `--non-inferiority-margin 0.02` for 2%). Adds `non_inferiority` to each comparison and, with the recommendation on, ships the non-inferior treatment with the largest relative lift (see [Non-inferiority margin](methods.md#non-inferiority-margin)).

These method-scoped fields mirror the CLI, which rejects `--samples`, `--random-seed`, `--prior-beta`, `--prior-nig`, and `--sequential-tau` for methods that ignore them. When `--method` overrides the file's `method`, the file's settings for its own method are dropped instead of rejected.

Variant row:

```json
{
  "name": "control",
  "visitors": 100000,
  "conversions": 4000,
  "is_control": true
}
```

Each variant row also accepts an optional `expected_share` (positive number) for unequal traffic splits. If used, it must be set on every variant (and not combined with top-level `expected_split`); weights are normalized to sum to `1.0`. On the CLI, `--expected-split` overrides any split from the input file or `pyproject.toml`, accepting either comma-separated weights in variant order (`--expected-split 0.9,0.1` or `--expected-split 90,10`) or `name=weight` pairs (`--expected-split control=0.8,v1=0.2`).

For `primary_metric: "arpu"`, each variant also needs `revenue_sum` and `revenue_sum_squares`. For `primary_metric: "ratio"`, each variant needs `numerator_sum`, `numerator_sum_squares`, `denominator_sum`, `denominator_sum_squares`, and `numerator_denominator_sum`.

For **CUPED / CUPAC variance reduction** on `conversion_rate` or `arpu`:
- **Single covariate (JSON):** include `covariate_sum`, `covariate_sum_squares`, and `outcome_covariate_sum` on every variant (using a strictly pre-experiment covariate `X`).
- **Multiple covariates (JSON):** include `covariate_sums` (length-$p$ vector $\sum_i X_{i,j}$), `covariate_gram` (symmetric $p \times p$ matrix $\sum_i X_i X_i^\top$), and `outcome_covariate_sums` (length-$p$ vector $\sum_i Y_i X_{i,j}$) on every variant, plus optional top-level `covariate_names` (length-$p$ list of distinct non-empty strings for diagnostics). Single- and multi-covariate fields cannot be mixed in the same experiment.
- **Row-level CSV/XLSX/stdin:** pass `--covariate-column <name|1-based-index>` for one covariate, or a comma-separated list (`--covariate-column pre_spend,pre_sessions` or `--covariate-column 3,4`) for multiple covariates. Add `--cuped-folds K` ($K \ge 2$, seeded by `--random-seed`) for K-fold cross-fitting to prevent overfitting with many covariates.
- **Blank covariate cells (new users with no pre-period data):** a blank covariate cell is an error by default. Pass `--cuped-missing indicator` to keep those rows: `ablift` fills each blank with `0` and adds a 0/1 covariate `<column>_missing` marking the blanks of each covariate that has any (a covariate with no blank gets no indicator). With `--state`, the look where a covariate's first blank arrives adds its indicator without a `cuped_settings` mismatch: at the earlier looks that indicator would have been a constant 0, which CUPED gives no weight, so theta and the adjusted means are the ones those looks would have had with it (only the small-sample variance factor $(N - K)/(N - K - \text{rank})$ grows, by about $1/(N - K)$). From that look on, the state file expects the indicator. This is the missing-indicator method (Zhao & Ding, 2024): with the indicator in the model, the fill value does not change the in-sample estimate (with `--cuped-folds` it can, slightly, which is why the fill is fixed at 0), and like any CUPED adjustment the estimate is consistent as long as treatment does not change which users have a pre-period value. The covariate balance check tests the indicators too, so a missing rate that differs clearly between arms raises `covariate_imbalance`. Counts per covariate and arm are in `analysis_settings.input_interpretation.cuped_missing`. The same model by hand is `COALESCE(pre, 0)` plus `CASE WHEN pre IS NULL THEN 1 ELSE 0 END` as a second covariate.

`ablift` estimates a within-arm slope per arm (invariant to treatment effects, and never less precise than the unadjusted difference asymptotically, whatever the split), runs `fixed`, `sequential`, or `bayesian` inference on the CUPED-adjusted arm moments, reports diagnostics (`theta` for the control arm's slope, `theta_by_arm`, `r_squared`, `adjusted_r_squared`, `variance_reduction_pct` for the realised fall in the variance of the treatment-minus-control difference, `covariate_balance_p_value`, and per-covariate details when multivariate) in `analysis_settings.input_interpretation.cuped`, and flags `covariate_imbalance` if pre-experiment covariate balance fails (`p < 0.001`), which also makes an opted-in recommendation `investigate_data_quality`. It flags `covariate_leakage_suspected`, with the same effect on the recommendation, when a covariate copies the outcome column or the covariates explain at least 99% of the outcome's variance: pass only values measured before assignment, never the outcome column or anything the treatment could move (see [Covariate leakage check](methods.md#covariate-leakage-check)). See [CUPED and CUPAC variance reduction](methods.md#cuped-and-cupac-variance-reduction).

Guardrails (`ablift example-input` prints a full multi-metric example). Statistical guardrails and secondary metrics accept an optional `sequential_tau` (sequential mode only; see Sequential defaults above); threshold guardrails do not:

- **Statistical per-variant guardrail** (recommended, especially for A/B/n tests): evaluates each treatment arm against control using the active inference method (`bayesian`, `sequential`, or `fixed`) so noisy small-sample fluctuations do not falsely block shipping, and a guardrail failure on one variant does not block shipping another winning variant. `visitors` and `is_control` are inherited from matching primary `variants` when omitted:

```json
{
  "name": "bounce_rate",
  "metric": "conversion_rate",
  "direction": "decrease",
  "max_relative_change": 0.03,
  "variants": [
    {"name": "control", "visitors": 100000, "conversions": 36000},
    {"name": "treatment_a", "visitors": 100000, "conversions": 36500}
  ]
}
```

  By default a statistical guardrail fails only when the data show a regression beyond the margin, so a guardrail with too little data passes. Set `"test": "non_inferiority"` to require the opposite proof: the guardrail passes only when the data rule out a regression beyond the margin, and an inconclusive result holds that variant's ship recommendation (in `fixed` mode, excluding it so a guardrail-clean qualifying runner-up can ship). Every method tests each arm one-sided at `alpha`, uncorrected across arms; plan a non-inferiority guardrail's sample size for its margin. With `direction: "increase"`, a non-inferiority conversion guardrail needs `max_relative_change` below 1. See [Statistical guardrails](methods.md#statistical-guardrails).

- **Statistical quantile guardrail** (`fixed` only): for a percentile such as p95 latency, give each arm's row-level `values` and the level in `quantile`. By default the guardrail fails only when the data show the p95 rose by more than the allowed change, so a noisy 5.1% rise measured on a few hundred users passes, while a 7% rise measured on a million users per arm fails. `"test": "non_inferiority"` works for quantiles too. Each arm needs at least 73 values for a p95 (the example below is cut short; [examples/latency_guardrail.json](../examples/latency_guardrail.json) has a full input):

```json
{
  "name": "p95_latency_ms",
  "metric": "quantile",
  "quantile": 0.95,
  "direction": "decrease",
  "max_relative_change": 0.05,
  "variants": [
    {"name": "control", "values": [412.0, 388.5, 1250.2, 297.4]},
    {"name": "treatment_a", "values": [430.1, 395.0, 1302.7, 310.9]}
  ]
}
```

- **Threshold guardrail** (a deterministic check that compares two point values with no uncertainty, for when you only have an aggregated readout; prefer a statistical quantile guardrail when you have the per-user values):

```json
{"name": "p95_latency_ms", "control": 420.0, "treatment": 430.0, "direction": "decrease", "max_relative_change": 0.05}
```

Secondary metric entry (`metric` is `"conversion_rate"`, `"arpu"`, `"ratio"`, or `"quantile"` with its `quantile` level and per-arm `values`; `visitors` and `is_control` default to the matching primary variant, and a quantile arm's `visitors` to its number of values):

```json
{
  "name": "revenue_per_visitor",
  "metric": "arpu",
  "variants": [
    {"name": "control", "revenue_sum": 480000.0, "revenue_sum_squares": 28800000.0},
    {"name": "treatment_a", "revenue_sum": 505000.0, "revenue_sum_squares": 30500000.0}
  ]
}
```

Bayesian conversion-rate example with a decision policy:

```json
{
  "experiment_name": "homepage_cta",
  "method": "bayesian",
  "primary_metric": "conversion_rate",
  "decision_policy": {
    "enabled": true,
    "bayes_prob_beats_control": 0.95,
    "max_expected_loss": 0.001
  },
  "variants": [
    {"name": "control", "visitors": 50000, "conversions": 2000, "is_control": true},
    {"name": "v1", "visitors": 50000, "conversions": 2080, "is_control": false},
    {"name": "v2", "visitors": 50000, "conversions": 2140, "is_control": false}
  ]
}
```

Bayesian ARPU example:

```json
{
  "experiment_name": "pricing_page",
  "method": "bayesian",
  "primary_metric": "arpu",
  "variants": [
    {"name": "control", "visitors": 10000, "conversions": 550, "revenue_sum": 22000, "revenue_sum_squares": 150000, "is_control": true},
    {"name": "v1", "visitors": 10000, "conversions": 570, "revenue_sum": 23500, "revenue_sum_squares": 170000, "is_control": false}
  ]
}
```

Sequential ARPU example (re-run it on cumulative data whenever new data arrives):

```json
{
  "experiment_name": "checkout_flow",
  "method": "sequential",
  "primary_metric": "arpu",
  "alpha": 0.05,
  "sequential_tau": 0.2,
  "variants": [
    {"name": "control", "visitors": 12000, "conversions": 610, "revenue_sum": 21000, "revenue_sum_squares": 150000, "is_control": true},
    {"name": "v1", "visitors": 12000, "conversions": 640, "revenue_sum": 22400, "revenue_sum_squares": 167000, "is_control": false}
  ]
}
```

## CSV/XLSX input

By default `ablift analyze` reads CSV and XLSX files using **positional columns**: column names are ignored, column order determines the role. The first row must be a header row. In `.xlsx`/`.xlsm` files, `--sheet` names the worksheet to read. Without it, ablift reads the only sheet that has data; a workbook with more than one such sheet is an input error (exit code 1) that lists their names, since the tab that was active when the file was saved is not a reliable choice. A header row or a note counts as data and so does a hidden sheet; chart sheets and sheets with only formatting or blank text do not. For wide exports with extra columns, name the columns you need with [`--columns`](#named-columns-for-wide-exports) instead. When a positional read fails because a column such as `variant` or `user_id` holds names where a number belongs, the error says the columns were read by position, and when the header names the variant and outcome columns, with or without a unit (for example `user_id,variant,converted`), it suggests the `--columns` mapping to rerun with. A row-level table with an extra text column (such as `country`) gets the same suggestion.

Each header must be distinct (blank header cells may repeat if the extra columns are empty), and in CSV every row must have one cell per header, so an unquoted comma (such as a thousands separator in `50,000`) cannot drop or shift a cell. A repeated header, or a row with too many or too few cells, exits with code 1; the row error names its line. Quote any cell that contains a comma. These rules also apply to `ablift duration --input` and `ablift did`.

CSV files and piped CSV must be UTF-8 (in Excel, save as "CSV UTF-8 (Comma delimited)") and comma-separated, with the header on line 1. A UTF-16 or Windows-1252 file, a semicolon-, tab- or pipe-separated header, `#` comment lines, and a JSON document read as CSV each exit with code 1 and a message that names the problem and how to re-save the file.

Rows with no data at all, such as blank CSV lines or empty spreadsheet rows, are skipped. A row that has data but an empty variant cell is an input error (exit code 1) in CSV and XLSX alike, with or without `--columns`: the message names the first such row, numbered as in a spreadsheet with the header as row 1, so you can fill in the name or delete the row.

In XLSX the headers must be on row 1: an empty row 1, a title above the headers, or (without `--columns`) a cell with data in a column with no header, such as a header merged across two columns or a total beside the table, is an input error (exit code 1) that names the cell. A merged variant name holds its value in its first row only, so unmerge it and fill in every row. Formulas are read from the result Excel saved with them; a formula saved without one, as scripts that write workbooks leave them, is an input error naming the cell, fixed by opening and saving the file in Excel or LibreOffice. Password-protected workbooks and old `.xls` files cannot be read; remove the password and save as `.xlsx`, or export CSV.

A numeric cell holds a plain decimal, with an optional sign and exponent: `1200`, `-0.5`, `.25` and `1.2e3` are numbers. `inf`, `nan`, an exponent too large for a float (`1e400`), thousands separators (`1,000`) and underscores (`1_000`) are not: such a cell is an input error (exit code 1) that names the column, the row (numbered as above) and the cell.

### Aggregated input (one row per variant)

| Columns (in order) | Analysis |
|--------------------|----------|
| `name, visitors, conversions [, is_control]` | `conversion_rate` |
| `name, visitors, revenue_sum, revenue_sum_squares [, is_control]` | `arpu` |
| `name, visitors, conversions, revenue_sum, revenue_sum_squares [, is_control]` | `arpu` by default; `--primary-metric conversion_rate` uses the conversions column |

Notes:
- `is_control` is an optional boolean column anywhere after column 3. If its header contains "control", values may be `true`/`false`, `yes`/`no` or `1`/`0`. Under any other header it must use words (`true`/`false`, `yes`/`no`), with at least one of each, because a numeric 0/1 column could be a real metric. Without it, the variant named `control` (any case) is the control, or the first row when no variant has that name.
- A single revenue column without sum of squares is rejected with a clear error, because variance cannot be estimated. Add `revenue_sum_squares`, or provide row-level data.
- For a 4-column positional table (`name, visitors, revenue_sum, revenue_sum_squares [, is_control]`), if a header names a different recognized role (for example `conversions` in the `revenue_sum` slot, or swapped `revenue_sum`/`revenue_sum_squares`), `ablift` exits 1 and suggests `--columns` instead of silently reading it as ARPU. Matching headers and generic/unrecognized headers continue to work by position.
- Any other number of metric columns is an error.

### Row-level input (one row per observation)

| Col 1 | Col 2 | Col 3 (optional) |
|-------|-------|-----------------|
| variant name | outcome | is_control (boolean) |

- Without `--primary-metric`, outcomes that are all 0/1 are analysed as `conversion_rate` (the tool counts visitors and conversions per variant), and any other numbers as `arpu`, computed exactly from the rows (`revenue_sum` and `revenue_sum_squares` per variant).
- A requested `--primary-metric` (or `primary_metric` in `[tool.ablift]`) is always honoured, so `--primary-metric arpu` analyses a count such as orders per user as a mean even on an early look where every value is 0 or 1. Pin it this way with `--state`, whose state file rejects a later switch of metric.
- `--primary-metric conversion_rate` on outcomes other than 0/1 is a usage error (exit code 2).
- A row whose outcome cell is blank (empty or only spaces), or for row-level ratio whose numerator or denominator is blank, is skipped on every metric: a blank is unmeasured, not `0`, so counting it as a non-converter would pull a rate toward zero. The skipped rows are not visitors, so the SRM check counts only the rows used (blanks concentrated in one arm can also raise `srm_detected`). A stratum with no row left is dropped, and an arm with no row left is an input error. Text such as `NULL`, `None` or `nan` is not blank: it is an error, unlike in a `unit` column. `analysis_settings.input_interpretation.blank_outcomes` gives the count per variant (`{"control": 3, "treatment": 0}`), `analysis_settings.input_interpretation.blank_outcome_check` reports the 2xK Pearson chi-square test of whether the blank rate differs across arms at `p < 0.001` (`passed`, `p_value`, `chi2_statistic`, `degrees_of_freedom`, `threshold`, `blank_counts`, `total_rows`, `blank_rates`), `risk_flags` gets `blank_outcomes`, and the report's Data Quality section prints the counts and balance test. `blank_outcomes` alone is diagnostic and does not gate; when the blank rate differs across arms (`p < 0.001`), `blank_outcome_imbalance` is added to `risk_flags`, gates `--recommend` to `investigate_data_quality`, and fails `--aa`. To count a blank as `0`, fill it before analysis (`COALESCE(outcome, 0)`). A blank covariate cell is a different case: see `--cuped-missing` above.
- With `--primary-metric quantile --quantile Q` (and `--method fixed`) the analysis compares each arm's sample `Q`-quantile of the outcome instead. It cannot be combined with `--covariate-column`, `--stratum-column`, `--winsorize`, or `--bootstrap-samples`, and an aggregated table is an error.
- Rows are detected as row-level when the first column has repeated values.
- Unless a boolean control column is present, the variant named `control` (any case) is the control, or the first variant to appear when no variant has that name.

### Named columns for wide exports

Warehouse and BI exports usually carry more columns than an analysis needs, such as `experiment_id, dt, country, variant_name, exposed_users, converters, revenue_sum`. Pass `--columns role=header,...` to say which header plays which role. `ablift` then reads only the mapped columns, in the positional order of the layout they describe, and ignores every other column, so the column order in the file no longer matters:

```bash
ablift analyze examples/warehouse_export.csv --method sequential \
  --columns variant=variant_name,visitors=exposed_users,conversions=converters,is_control=is_control
ablift analyze examples/warehouse_export.csv --method sequential \
  --columns variant=variant_name,visitors=exposed_users,revenue_sum=revenue_sum,revenue_sum_squares=revenue_sum_squares
```

The roles are the column names of the positional layouts:

| Table | Required roles | Optional roles |
|-------|----------------|----------------|
| Aggregated conversion rate | `variant`, `visitors`, `conversions` | `stratum`, `is_control` |
| Aggregated ARPU | `variant`, `visitors`, `revenue_sum`, `revenue_sum_squares` | `conversions`, `stratum`, `is_control` |
| Aggregated ratio | `variant`, `visitors`, `numerator_sum`, `numerator_sum_squares`, `denominator_sum`, `denominator_sum_squares`, `numerator_denominator_sum` | `stratum`, `is_control` |
| Row-level conversion rate or ARPU | `variant`, `outcome` | `covariate`, `stratum`, `is_control`, `unit` |
| Row-level ratio | `variant`, `numerator`, `denominator` | `stratum`, `is_control`, `unit` |

For example, row-level data takes `--columns variant=arm,outcome=revenue,covariate=pre_revenue`, stratified row-level data takes `--columns variant=arm,outcome=converted,stratum=platform`, and row-level ratio data takes `--columns variant=arm,numerator=clicks,denominator=orders`.

Rules:
- The mapped roles fix the table's shape: `visitors` means aggregated (one row per variant, or one row per `(stratum, variant)` pair when `stratum` is mapped), `outcome` or `numerator`/`denominator` mean row-level (one row per unit). `numerator` and `denominator` imply `--primary-metric ratio`.
- Headers match **exactly** after stripping surrounding whitespace from both the header and the mapping. Matching is case-sensitive. A mapped header that matches more than one column (`conv` twice, or `conv` and ` conv`) is an error; repeated headers that are not mapped are ignored.
- Every row must have one cell per header, so an unquoted comma in any column, mapped or not, cannot shift the mapped cells. A row with too many or too few cells exits with code 1 and names its line. Blank lines are skipped. Positional reads apply the same rule.
- A mapped `is_control` column may hold `true`/`false`, `yes`/`no` or `1`/`0` under any header. Without an `is_control` role, the variant named `control` (any case) is the control, or the first variant when no variant has that name; unmapped columns are never guessed to be the control flag.
- A mapped `unit` column (row-level only, such as `unit=user_id`) checks that each unit appears once and in one arm. It does not change the analysis. `analysis_settings.input_interpretation.unit_checks` reports `units`, `duplicate_rows` (extra rows repeating a unit in the same arm; rows of a unit in a second arm are counted by `cross_arm_units`, not here), `cross_arm_units` (units in more than one arm) and `blank_units` (rows with a blank unit cell, which cannot be checked), and nonzero counts add `duplicate_units`, `cross_arm_units` or `blank_unit_ids` to `risk_flags`. With `duplicate_units` or `cross_arm_units`, an opted-in recommendation is `investigate_data_quality` and the report's status names the flag that fired; `blank_unit_ids` is a warning only and does not change the recommendation. The report's Data Quality section prints all four counts. Unit ids are compared after stripping surrounding whitespace, so a padded `a ` from a fixed-width `CHAR` column is the same unit as `a`. A unit cell holding `NULL`, `None` or `nan` (in any case) is a missing id exported as text: it counts toward `blank_units`, never toward `duplicate_rows` or `cross_arm_units`. Other placeholder ids, such as `0` or `-1`, are kept as real ids; blank them in your query if they mean missing. Deduplicating stays your choice: see [Reference SQL](sql.md). If the repeated unit is a cluster you randomized whole (an account and its users), aggregate to one row per cluster instead: see [Cluster-randomized tests](methods.md#cluster-randomized-tests).
- Once narrowed, the table goes through the positional reader, so every positional rule and error message applies (for example, conversions may not exceed visitors).
- `--covariate-column NAME` (or comma-separated `--covariate-column NAME1,NAME2` for multivariate CUPED) works alongside `--columns` using header names (not column indices); a single covariate is an alias for `covariate=NAME`. Passing both `--covariate-column` and a conflicting `covariate=` in `--columns` is an error, and `stratum` cannot be combined with `covariate` / `--covariate-column` / `--cuped-folds`.
- `--columns` only applies to CSV/XLSX and piped CSV. With JSON input, whose fields are already named, it is a usage error (exit code 2).
- Mapping problems exit with code 2: an unknown role (the message lists the valid ones), a role or header mapped twice, roles from both aggregated and row-level layouts, a missing required role, a header that is not in the file (the message lists the available headers) or that matches more than one column, ratio sums with a `--primary-metric` other than `ratio`, or a column index passed to `--covariate-column` or `--stratum-column`. Data that does not fit the mapping, such as repeated variant names (or repeated `(stratum, variant)` pairs) under an aggregated mapping, exits with code 1.
- A header that contains a comma cannot be named on the command line; map it in [project config](#reusable-project-config) instead.

### Stratified input (`--stratum-column` and JSON `strata`)

To run [stratified analysis and interaction tests](methods.md#stratified-analysis-and-interaction-tests) across 2 or more disjoint subgroups:

- **CSV/XLSX (row-level or aggregated):** pass `--stratum-column NAME` (header name or 1-based column index) on positional tables, or map `stratum=HEADER` inside `--columns`. For aggregated tables, provide one row per `(stratum, variant)` pair (the stratum column may appear first or anywhere else in the table); `ablift` sums across strata to form the pooled totals automatically:

```bash
printf 'segment,variant,visitors,conversions\nmobile,control,5000,200\nmobile,treatment,5000,260\ndesktop,control,5000,400\ndesktop,treatment,5000,410\n' \
  | ablift analyze - --method fixed --stratum-column segment
```

- **JSON input:** provide a top-level `strata` array of `{"name": "...", "variants": [...]}` objects (at least 2 strata with unique non-empty names, each containing the same variant names and control arm). Top-level `variants` may be omitted and will be aggregated by summing across strata; if both `variants` and `strata` are provided, `ablift` verifies that top-level totals match the summed strata and raises an error on mismatch:

```bash
printf '{"method":"fixed","strata":[{"name":"mobile","variants":[{"name":"control","visitors":5000,"conversions":200,"is_control":true},{"name":"treatment","visitors":5000,"conversions":260,"is_control":false}]},{"name":"desktop","variants":[{"name":"control","visitors":5000,"conversions":400,"is_control":true},{"name":"treatment","visitors":5000,"conversions":410,"is_control":false}]}]}\n' \
  | ablift analyze -
```

- `--stratum-column` is rejected on JSON inputs (use top-level `strata` instead) and cannot be combined with `--state`, `--covariate-column`, `--cuped-folds`, `--winsorize`, or `--bootstrap-samples` (exit code 2).
- Every pair of strata gets an interaction contrast per treatment, so `strata × (strata − 1) / 2 × treatments` may not exceed 50,000 (at most 316 strata with one treatment, or 141 with five); more exits `1`. Merge strata into broader groups, and check that a `--stratum-column` holds a low-cardinality segment such as platform or country, not a unit ID.

`ablift duration` does not take `--columns`: its input is a one-row table whose columns are already named (see [Duration planning](duration.md)).

The JSON output records what was detected in `analysis_settings.input_interpretation`:

```json
{
  "source_type": "aggregated",
  "variant_count": 3,
  "column_roles": {
    "variant": "variant_name",
    "visitors": "users",
    "conversions": "orders",
    "is_control": "is_control"
  },
  "control_source": "is_control_column"
}
```

`control_source` says how the control was chosen: `is_control_column`, `variant_name` (a variant named `control`) or `first_variant`. With `first_variant`, `control_inferred` is added to `risk_flags`: check that `control_variant` really is your control, or add an `is_control` column.

### Panel input (`ablift did`)

`ablift did` reads its own long-format table, one row per unit (region, store, market) and period, from CSV, XLSX or CSV on stdin:

| Role | Meaning |
|---|---|
| `unit` | The region or cluster that was randomized or selected |
| `period` | A number or an ISO 8601 date, used to order the periods |
| `outcome` | The metric for that unit and period, already aggregated |
| `treated` | `1` (or `true`) only if the unit received treatment in that period, otherwise `0` |

Columns with these names are used as they are; map other headers with `--columns role=header,...`. Every unit needs exactly one row for every period. An XLSX workbook with more than one sheet holding data needs `--sheet`, as in [CSV/XLSX input](#csvxlsx-input).

The [leave-one-out check](methods.md#difference-in-differences-for-geo-and-switchback-panels) refits the panel once per unit, so its work grows with units² × periods. A panel over 1,000,000,000 (about 3,200 units over 100 periods, or 1,001 units over 1,000 periods) exits `1`, with or without `--validate-only`, whatever its treatment schedule: aggregate units into larger clusters or periods into coarser ones.

```bash
ablift did examples/geo_panel.csv --columns unit=region,period=week,outcome=sales,treated=live
```

Add `--validate-only` to check the panel and its [pre-flight diagnostics](methods.md#difference-in-differences-for-geo-and-switchback-panels) without estimating the effect, `--report report.md` for a Markdown summary beside the JSON, or `--text` to print the summary to stdout instead of the JSON.

### Bundled examples

- [examples/checkout_test.csv](../examples/checkout_test.csv): 3-variant conversion rate with a clear winner (the README demo)
- [examples/conversion_multivariant.csv](../examples/conversion_multivariant.csv): 3-variant conversion rate
- [examples/arpu_bayesian.csv](../examples/arpu_bayesian.csv) and [examples/arpu_bayesian.xlsx](../examples/arpu_bayesian.xlsx): ARPU from aggregates
- [examples/arpu_sequential.csv](../examples/arpu_sequential.csv): ARPU, use with `--method sequential`
- [examples/warehouse_export.csv](../examples/warehouse_export.csv): a wide 10-column export, use with `--columns`
- [examples/latency_rows.csv](../examples/latency_rows.csv): row-level page-load latency, use with `--method fixed --primary-metric quantile --quantile 0.95`
- [examples/latency_guardrail.json](../examples/latency_guardrail.json): a conversion test with a statistical p95 latency guardrail
- [examples/duration_inputs.csv](../examples/duration_inputs.csv) and [examples/duration_inputs.xlsx](../examples/duration_inputs.xlsx): conversion-rate duration assumptions
- [examples/duration_arpu.csv](../examples/duration_arpu.csv): ARPU duration assumptions
- [examples/cluster_accounts.csv](../examples/cluster_accounts.csv): a cluster-randomized test, one row per account, use with `--columns variant=arm,numerator=converted_users,denominator=users,unit=account_id` (see [Cluster-randomized tests](methods.md#cluster-randomized-tests))

`make demo` runs all of them end to end and writes outputs to `examples/out/` (git-ignored).

## Stdin input

`ablift analyze` takes a positional `INPUT` path (or `--input` as an alias, not both). Pass `-` to read stdin; `ablift duration`, `ablift srm` and `ablift did` take the same positional `INPUT` or `-`. Stdin is never read unless you ask for it with `-`, so a caller whose stdin is an open pipe (common for agents and CI jobs) gets an immediate usage error instead of a hang:

```bash
# Analyze a file using the positional INPUT argument
ablift analyze examples/checkout_test.csv --method sequential

# Analyze piped JSON or CSV with '-' (format auto-detected)
ablift example-input | ablift analyze - --method sequential
cat examples/conversion_multivariant.csv | ablift analyze - --method sequential

# Explicit --input - and --input-format still work
cat examples/conversion_multivariant.csv | ablift analyze --input - --input-format csv --method sequential

# Plan duration from piped JSON or CSV (auto-detected if --input-format is omitted)
echo '{"method": "sequential", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}' | ablift duration -
cat examples/duration_inputs.csv | ablift duration - --input-format csv

# Check a split from piped JSON
echo '{"visitors": [50000, 48500]}' | ablift srm -

# Starter inputs for the other commands (ablift example-input TARGET)
ablift example-input duration | ablift duration -
ablift example-input srm | ablift srm -
ablift example-input did | ablift did -
```

Notes:
- When reading stdin in `analyze` or `duration`, omitting `--input-format` auto-detects JSON when the trimmed input starts with `{` or `[`, and treats other input as CSV. For piped CSV in `analyze`, `experiment_name` defaults to `"stdin"` unless `--experiment-name` is passed.
- Running `ablift analyze` with no `INPUT` / `--input` exits with code 2, even when data is piped in (pass `-` to read it). Passing both a positional `INPUT` and `--input` also exits with code 2.
- With `-`, empty or whitespace-only stdin is an input error (exit code 1, `Stdin input is empty.`).
- `--input-format {json,csv}` can also be used with file paths when the extension does not indicate the format.
- `--sheet` is only valid for `.xlsx`/`.xlsm` files and is rejected with exit code 2 on stdin.

## Reusable project config

Use `[tool.ablift]` in `pyproject.toml` (read from the current directory) when you want one decision policy and one set of inference settings reused across analyses in the project. `ablift analyze` reads all analysis defaults; `ablift duration` and `ablift power` read only the optional `cuped_r_squared` planning default (which `analyze` ignores). All three check the whole table the same way (the other commands do not read it): a file that does not parse, a `tool` or `tool.ablift` that is not a table, an unknown key (a typo such as `methd`), or a value of the wrong TOML type exits `1` with an error naming the file and the key. Pass `--no-config` (on `analyze`, `duration` and `power`) to run without the file.

The keys and the value types they take are `experiment_name`, `method`, `primary_metric`, `correction`, `secondary_correction`, `cuped_missing`, `covariate_column` and `stratum_column` (strings); `alpha`, `quantile`, `sequential_tau`, `winsorize` and `cuped_r_squared` (numbers); `samples`, `random_seed`, `cuped_folds` and `bootstrap_samples` (integers); `winsorize_covariates` (boolean); `guardrails` and `secondary_metrics` (arrays); `priors` and `decision_policy` (tables); `rope` and `expected_split` (array or table); `relative_rope` (array); `non_inferiority_margin` (number); and `columns` (string or table). Each value is then checked the way the same field in a JSON input or CLI flag is.

```toml
[tool.ablift]
method = "bayesian"
primary_metric = "conversion_rate"
samples = 50000
random_seed = 7

[tool.ablift.decision_policy]
enabled = true
bayes_prob_beats_control = 0.95
max_expected_loss = 0.001
```

For metrics on very different scales (a 0.03% funnel next to a $120 ARPU), set `max_relative_expected_loss = 0.01` instead of `max_expected_loss` so one policy fits both. Setting both in this table is always an error, even when a CLI flag overrides it; an input file's `decision_policy` threshold or a CLI flag replaces config's, whichever kind it is.

A table of column roles makes `--columns` the project default for CSV/XLSX input. It may also be a string in the `--columns` format (`columns = "variant=arm,outcome=revenue"`). JSON input ignores it, and `--columns` on the command line replaces it whole rather than merging roles. To read a file positionally despite a configured mapping, pass `--no-config`, the only way to bypass it:

```toml
[tool.ablift.columns]
variant = "variant_name"
visitors = "exposed_users"
conversions = "converters"
```

Precedence is:
- CLI flags
- input file
- `pyproject.toml` `[tool.ablift]`
- built-in defaults

Method-scoped config values (`samples`, `random_seed`, `priors`, `sequential_tau`, `correction`, `secondary_correction`, and the `decision_policy` thresholds `bayes_prob_beats_control`, `max_expected_loss` and `max_relative_expected_loss`) only apply to runs of the method that uses them, so a project config tuned for Bayesian runs does not block `--method sequential` or `--method fixed`. A `[tool.ablift.decision_policy]` that turns recommendations on exits `1` under `group-sequential`, naming the file: pass `--no-recommend` or `--no-config`.

A project config may define both `[tool.ablift.priors.beta]` and `[tool.ablift.priors.nig]` alongside per-metric `[tool.ablift.rope]` tables. `ablift` selects only the config entries that match the active Bayesian metric and unit: `[tool.ablift.priors.beta]` for unadjusted `conversion_rate`, `[tool.ablift.priors.nig]` for `arpu` (raw or CUPED ARPU), and neither for `ratio` or CUPED `conversion_rate` (because currency-scale ARPU priors do not match 0–1 proportions; pass explicit JSON `priors.nig` or `--prior-nig` for CUPED `conversion_rate`). A flat `rope = [low, high]` list in `[tool.ablift]` applies only when the active metric matches the config's `primary_metric` (defaulting to `conversion_rate`); use `[tool.ablift.rope]` keyed by `conversion_rate`, `arpu`, and/or `ratio` when a project mixes metrics. Explicit `priors` or `rope` in a JSON input file or `--prior-beta` / `--prior-nig` / `--rope` on the CLI replace the project config's values whole and are strictly validated against the active metric family:

```toml
[tool.ablift.priors.beta]
alpha_prior = 2.0
beta_prior = 18.0

[tool.ablift.priors.nig]
mu0 = 10.0
kappa0 = 1.0
alpha0 = 2.0
beta0 = 50.0

[tool.ablift.rope]
conversion_rate = [-0.005, 0.005]
arpu = [-0.5, 0.5]
```

CLI overrides for Bayesian priors and ROPE:

```bash
ablift analyze examples/checkout_test.csv --method bayesian --prior-beta 2,18 --rope 0.005
ablift analyze examples/arpu_bayesian.csv --method bayesian --prior-nig 10,1,2,50 --rope=-0.25,0.25
```

Every `analyze` output records the file that was applied in `analysis_settings.config_source` (its absolute path, or `null` when no `[tool.ablift]` table was found); `duration` and `power` report it as top-level `config_source`. Pass `--no-config` to ignore `pyproject.toml` entirely, for example when running from a directory whose project config is not meant for this analysis:

```bash
ablift analyze --input examples/checkout_test.csv --no-config --method sequential
```

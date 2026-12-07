# Using ablift from agents and automation

Machine-readable contracts, a step-by-step playbook, exit codes, and the full meaning of every output field.

For a thin, discoverable agent skill covering method selection, SRM-first workflow, `--columns`, and sharp edges, see [`skills/ablift/SKILL.md`](../skills/ablift/SKILL.md).

## Schema introspection

Agents and CI pipelines can discover all supported input fields, enums, constraints, and output contracts directly as JSON Schema (Draft 2020-12) without scraping documentation:

```bash
ablift schema analyze-input
ablift schema analyze-output
ablift schema validate-output
ablift schema duration-input
ablift schema duration-output
ablift schema power-output
ablift schema srm-output
ablift schema did-output
ablift schema did-validate-output
ablift schema sequential-state
ablift schema bayesian-state
ablift schema --all
ablift schema analyze-output --output analyze-output.schema.json
```

## Agent playbook

1. Inspect contracts programmatically with `ablift schema --all` (or `ablift schema analyze-input` / `analyze-output` / `validate-output` / `duration-input` / `duration-output` / `power-output` / `srm-output` / `did-output` / `did-validate-output` / `sequential-state` / `bayesian-state`).
2. Before running expensive inference or mutating a `--state` file, you can run a fast dry-run check with `ablift analyze <file> --validate-only` (optionally with `--state <experiment>.state.json` to check continuity read-only without creating or writing the state file). For pre-period randomization checks before launching an experiment, run `ablift analyze <file> --aa` and inspect `aa_check.passed` (see [A/A validation](methods.md#aa-validation---aa)).
3. Run `ablift analyze <file> --method <sequential|fixed|group-sequential|bayesian>` (or `ablift analyze --input <file>`) with a JSON, CSV, or XLSX file, or pipe JSON/CSV into `ablift analyze -` (or `ablift analyze --input -`) without temporary files. Always choose the method: without `--method`, a JSON `method` field or `[tool.ablift] method`, `analyze` falls back to `bayesian` and prints a deprecation warning on stderr; 1.0 makes the method required. Stdin is only read when you pass `-`, so a run with no input exits 2 at once instead of waiting on an open stdin; stdin auto-detects JSON vs CSV when `--input-format` is omitted. Tag looks with `--look-id <id>` (or JSON `look_id`) so downstream logs can correlate runs alongside `analysis_settings.input_hash` and `analysis_settings.run_at`; note that supplying `--look-id` adds `fixed_horizon_peeking` to `risk_flags` with `--method fixed` (use `--method sequential --state` for repeated looks). Under `--method bayesian` a look ID alone flags nothing: pass `--state <experiment>.bayes.json` on every look, and `bayesian_repeated_looks` is added from the second distinct look on (see [Repeated Bayesian looks](methods.md#repeated-bayesian-looks)). Pass `--report report.md` for a Markdown summary, or `--report - --output result.json` to print Markdown to stdout while writing JSON to a file (passing `--report -` without `--output FILE` exits with code 2). The report states its settings in words (for example the Bayesian prior and decision policy); the exact values are in the JSON `analysis_settings`. Every `--output` also accepts `-` for stdout.
4. For CSV/XLSX (or piped CSV), format data with positional columns (see [CSV/XLSX input](inputs.md#csvxlsx-input)), or map the headers of a wide export with `--columns variant=arm,visitors=users,conversions=orders` (see [Named columns](inputs.md#named-columns-for-wide-exports)).
5. Inspect `srm.passed` (or run `ablift srm --visitors ...` when you only have visitor counts), `guardrails_passed`, top-level `risk_flags`, and `comparisons` (plus `bayesian_arms` in Bayesian mode).
6. If `srm_detected`, `stratum_srm_detected`, `covariate_imbalance`, `covariate_leakage_suspected`, `duplicate_units` or `cross_arm_units` is in `risk_flags`, resolve tracking, randomization or covariate issues before acting on lift estimates.
7. If you want an opt-in rule-based decision summary (`ship_<variant>`, `continue_collecting_data`, `do_not_ship`, `stop_and_rollback`, `investigate_data_quality`), pass `--recommend` (or set `decision_policy.enabled = true`) and read `recommendation`. With `--method sequential`, re-running on cumulative data is always safe, however often you look. Pass `--state <experiment>.state.json` (with `--experiment-name` for CSV/XLSX files named per day) so ablift checks that each look continues the last one, pins `sequential_tau`, and keeps a crossed threshold significant; a look that breaks the state exits `1` with the offending field, and `--force` records it anyway with `state_mismatch` in `risk_flags` (see [Sequential looks](methods.md#sequential-looks---state)).
8. For planning questions, run `ablift duration --method <sequential|fixed|bayesian>` (flags, file, or `--input -`; the method is required and should match the one you will analyze with, `--cuped-r-squared` scales expected variance by $1 - R^2$ when planning a CUPED-adjusted experiment, and `--icc` with `--cluster-size` multiplies it by the design effect when whole clusters are randomized; see [Cluster-randomized plans](duration.md#cluster-randomized-plans)). When the sample size is already fixed, run `ablift power --method <fixed|sequential>` (also accepting `--cuped-r-squared`) to get the power for a given lift, or the smallest detectable lift.

When aggregating raw exposure and event tables in SQL before piping into `ablift`, start from the [reference SQL query](sql.md). For a complete dbt → S3 → LangGraph automation walkthrough with SRM validation, sequential analysis, audit reports, and a human approval gate, see the [end-to-end pipeline example](pipeline-example.md).

Before running analyses in CI or an agent sandbox, check the environment:

```bash
ablift doctor --strict   # JSON results; exit 1 if any check fails
ablift doctor --text     # human-readable results
```

`doctor` prints JSON (`schema_version`, `ok` and a `checks` list) like every other command. The old `--json-output` flag is now a hidden, deprecated no-op that prints a warning on stderr; it will be removed in 1.0.

Exit codes:
- `0`: success
- `1`: analysis or input error (a clean `Error: ...` message on stderr, no traceback), including a corrupt `--state` file or a look that does not continue it
- `2`: CLI usage error (bad flag value, missing file, missing required duration assumptions)

Common errors and fixes:
- `Exactly one variant must have is_control=true`: mark one and only one control row.
- `conversions cannot exceed visitors`: the metric is a repeated-event count rather than a binary outcome. Redefine it as binary per unit.
- `Column '...' looks like revenue, not conversions`: add a `revenue_sum_squares` column (or use row-level data) for ARPU.
- `Unknown duration column(s)`: use only the named columns listed in [Duration planning](duration.md).

## Agent output contract

Output JSON starts with `"schema_version": "1"` (for `analyze`, `analyze --validate-only`, `did`, `did --validate-only`, `duration`, `power`, `srm` and `doctor`).

`analysis_settings` includes `multiple_comparisons` (`correction`, `n_comparisons`, for sequential/fixed `error_rate` and `alpha_per_comparison`, for Bayesian `credible_level` (`1 - alpha`), plus `secondary_metrics` with `correction`, `error_rate` and `n_comparisons` when `secondary_correction` is `"bh"`; see [Multiple comparisons](methods.md#multiple-comparisons)), `sequential_tau`, `samples`, `random_seed`, `priors`, `rope` (`[low, high]` on the absolute-lift scale when configured in Bayesian mode, otherwise `null`), `decision_policy`, `input_interpretation`, `input_hash`, `sequential_state`, `group_sequential`, `config_source`, `look_id`, and `run_at`. With Bayesian thresholds, `decision_policy.thresholds` holds `bayes_prob_beats_control`, `expected_loss_threshold` (`absolute` or `relative`), `max_relative_expected_loss` (`null` when absolute) and `max_expected_loss`, the absolute cutoff applied (`null` when a relative threshold meets a control value of 0). `samples` and `random_seed` are `null` when nothing was sampled: `samples` is set only for `bayesian`, and `random_seed` only for `bayesian`, when a row-level `--bootstrap-samples` CI used it, or when row-level `--cuped-folds` cross-fitting used it. For multivariate or cross-fitted CUPED, `analysis_settings.input_interpretation.cuped` also reports `n_covariates`, `effective_rank`, `cross_fitted`, `folds`, `adjusted_r_squared`, and per-covariate diagnostics in `covariates`.

Look identity fields in `analysis_settings`:
- `input_hash`: deterministic `"sha256:<hex>"` digest of the canonicalized statistical payload (`experiment_name`, `method`, `primary_metric`, `alpha`, `sequential_tau`, `correction`, `variants`, `guardrails`, `secondary_metrics`, `expected_split`, `decision_policy`, `samples`, `random_seed`, `priors`, `rope`, `covariate_names`, plus `secondary_correction` when it is `"bh"`, `strata` when stratified and the out-of-fold arm moments, folds and seed with `--cuped-folds`), excluding `look_id` and `input_interpretation` so identical data with different `--look-id` values or file paths produces the same hash.
- `look_id`: caller-supplied look label echoed from `--look-id` or JSON `look_id` (`null` when omitted). Supplying `look_id` adds `fixed_horizon_peeking` to `risk_flags` with `--method fixed`. It adds nothing under `--method bayesian`, where `bayesian_repeated_looks` comes from the looks recorded in `--state`.
- `run_at`: UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SSZ`) set by the CLI (`null` in pure-Python `engine.analyze()` calls so programmatic outputs stay deterministic).

`analysis_settings.sequential_state` is `null` unless `--state` was passed with `--method sequential` (a Bayesian `--state` file only records looks for `bayesian_repeated_looks`). With it, it holds `look_number`, `previous_looks` (every earlier look as recorded in the state file), `stopping_rule` (`running_max` or `current_look`), `sequential_tau` (the tau each treatment used), `sequential_tau_pinned` (whether that tau is fixed for later looks; `false` while the data has no signal to set the default from, such as sparse conversions), `default_sequential_tau` (the default this look's data gives; `null` while too sparse), `stale_sequential_tau` (treatments whose pinned default is more than 10x off it, which adds `stale_sequential_tau` to `risk_flags`: start a new state file, ideally with an explicit `--sequential-tau`) and per treatment `running_max_e_values`, `running_max_look_numbers` (the look each came from), `decision_e_values` (the e-value the verdict was decided on) and `running_intervals` (`ci_low`/`ci_high`, the intersection of the always-valid intervals across looks; `null` bounds when there is none or they do not overlap), and `forced` and `mismatches` for a look recorded with `--force`. Under `running_max`, `significant`, `p_value` and `raw_p_value` follow the running max e-value (over this look and earlier looks not recorded with `--force`) while `e_value` is this look's own, so a comparison can be significant with `e_value < e_threshold`, and with a `ci_low`/`ci_high` that contains 0: read `running_intervals` for the interval that matches the verdict.

`analysis_settings.group_sequential` is `null` unless `--method group-sequential` was used. With it, it holds `spending`, `max_n_total`, `look_number`, `n_total`, `final_look` (no later look is allowed), `alpha_per_comparison`, `previous_looks`, and per treatment `information_fractions`, `alpha_spent` (cumulative), `critical_values` (this look's boundary on `|z|`; `null` when the look has no alpha to spend), `repeated_p_values` (this look's own), `first_crossing_look` (`null` until it crosses) and `running_intervals` (the intersection of the repeated confidence intervals across looks). See [Group-sequential tests](methods.md#group-sequential-tests).

`analysis_settings.config_source` is the absolute path of the `pyproject.toml` whose `[tool.ablift]` table was applied, or `null` when there was none (no `pyproject.toml` in the current directory, no `[tool.ablift]` table, or `--no-config`). `ablift analyze` reads that file from the directory it runs in, so pass `--no-config` when you want results that depend only on the input and flags.

`srm` includes `passed`, `p_value`, `observed`, `expected`, `expected_proportions` (normalized to sum to `1.0`), and `reason`.

`risk_flags` is a top-level list of strings that is **always present** (empty when nothing was flagged), even when `recommendation` is `null` (e.g. `srm_detected`, `stratum_srm_detected`, `subgroup_interaction_detected`, `guardrail_failure`, `some_variants_guardrail_failure`, `guardrail_inconclusive`, `covariate_imbalance`, `covariate_leakage_suspected`, `heavy_tailed_revenue`, `insufficient_arpu_variance`, `sparse_conversions`, `fixed_horizon_peeking`, `bayesian_repeated_looks`, `aa_validation_failed`, `state_mismatch`, `stale_sequential_tau`, `duplicate_units`, `cross_arm_units`, `blank_unit_ids`, `control_inferred`; `relative_expected_loss_undefined` appears only in an opted-in recommendation).

`aa_check` is `null` unless `--aa` was passed. With `--aa`, it contains `srm_passed`, `srm_failed_strata` (names of strata failing their within-stratum SRM check at `p < 0.001 / S` for `S` strata; `[]` without strata), `covariate_balanced` (`bool | null`), `unit_checks_passed` (`bool | null`; `false` on `duplicate_units` or `cross_arm_units`, `null` without `--columns unit=`), `flagged_variants` (list of treatment names that showed a false-positive difference from control), `null_preserved`, `passed`, and `reason`. `covariate_leakage_suspected` in `risk_flags` also fails the check, and `reason` names it. When `aa_check.passed` is `false`, `aa_validation_failed` is added to `risk_flags`. With `--aa-resamples N` on row-level input, `aa_check.resampling` reports the false-positive rate of the configured analysis over `N` random reassignments of the rows, with a 95% Wilson interval, p-value quantiles and a one-sided uniformity test per treatment; when an exact binomial test (Holm across treatments) finds a rate above `alpha` (`resampling.passed` is `false`), `aa_resampling_failed` is added to `risk_flags` (see [Repeated A/A resampling](methods.md#repeated-aa-resampling---aa-resamples-n)).

`stratified` is `null` for unstratified analyses. When `--stratum-column`, `--columns ...,stratum=...`, or JSON `strata` is supplied, `stratified` contains:
- `strata`: per-stratum list of `{name, weight, visitors, srm, comparisons, bayesian_arms}`
- `overall`: stratum-weighted overall `ComparisonResult` list per treatment (removes confounding from unbalanced stratum allocation)
- `interactions`: per-treatment `InteractionResult` list with Cochran's $Q$ omnibus heterogeneity fields (`omnibus_q`, `omnibus_df`, `omnibus_p_value`, `omnibus_significant`; `fixed` mode only) and pairwise `contrasts` (`stratum_a`, `stratum_b`, `lift_a`, `lift_b`, `contrast`, `se`, `p_value`, `raw_p_value`, `test_statistic`, `degrees_of_freedom`, `e_value`, `e_threshold`, `significant`, `probability_positive`, `ci_low`, `ci_high`, `sequential_tau`, `null_reason`; a contrast against a stratum with zero or non-estimable effect variance is untested, with its test fields `null` and `null_reason` saying why)
- `bayesian_arms`: stratum-weighted multi-arm posterior summary in Bayesian mode (`null` otherwise)
- `risk_flags`: stratified risk flags (`stratum_srm_detected`, `subgroup_interaction_detected`), also merged into top-level `risk_flags`. A stratum fails SRM when its `srm.p_value < 0.001 / S` for `S` strata (Bonferroni, so adding strata does not block clean experiments more often), against the same `expected_split` as the pooled check; `srm.reason` states the cutoff.

`ablift analyze --validate-only` skips inference and emits JSON matching `ablift schema validate-output`: `schema_version`, `valid` (`true`), `experiment_name`, `method`, `primary_metric`, `control_variant`, `variants` (`name`, `visitors`, `is_control`), `input_hash`, `look_id`, `run_at`, `config_source`, `srm`, `cuped` (or `null`), `arpu_tail_diagnostics` (or `null`), and `risk_flags` (including `stratum_srm_detected` when any stratum fails SRM). Cannot be combined with `--report` or `--aa`.

`ablift did` output matches `ablift schema did-output`. Besides `effect`, `panel` and `pre_trend` it has `leave_one_out`: one refit per unit with that unit removed (`refits`, `skipped_units`, `estimate_min`, `estimate_max`, `most_influential_unit`, `estimate_without_most_influential`, `sign_changes`, `significance_changes`, `overturning_units`). `influential_unit` is added to `risk_flags` when a significant estimate flips sign, or stops being significant and falls inside the full panel's margin, without one unit (listed in `overturning_units`); see [Difference-in-differences](methods.md#difference-in-differences-for-geo-and-switchback-panels).

`ablift did --report report.md` writes a Markdown summary beside the JSON, with the same `--report -` and `--output FILE` rules as `analyze`; decide from the JSON.

`ablift did --validate-only` is the same dry run for geo and switchback panels. It estimates no effect and emits JSON matching `ablift schema did-validate-output`: `schema_version`, `valid` (`true`), `method` (`did`), `design`, `alpha`, `panel` and `pre_trend` (both as in `ablift schema did-output`) and `risk_flags` (`pre_trend_violation`, `pre_trend_untested`, `few_clusters`, `negative_weights`, `zero_variance`). A valid panel exits `0` even with flags; `zero_variance` here means only that all units move identically over time (see [Difference-in-differences](methods.md#difference-in-differences-for-geo-and-switchback-panels)). Cannot be combined with `--report`.

Each entry in `comparisons` has:
- `control_rate`, `treatment_rate`, `absolute_lift`, `relative_lift` (`absolute_lift / |control_rate|`, using the unadjusted control mean under CUPED). `relative_lift`, `relative_ci_low` and `relative_ci_high` are `null` when the control mean is 0 (or within summation rounding of 0), since a change relative to 0 is undefined; use `absolute_lift` and `ci_low`/`ci_high` then
- `ci_low`, `ci_high`: interval on the **absolute** lift scale. Bayesian: equal-tailed `(1 - alpha)` credible interval (`multiple_comparisons.credible_level`, 95% by default; Bayesian mode applies no correction). Sequential: always-valid confidence interval. Group-sequential: repeated confidence interval `absolute_lift +/- c * se`, with `c` the treatment's entry in `group_sequential.critical_values`. Fixed: `(1 - alpha_per_comparison)` frequentist confidence interval, simultaneous across treatments unless `correction` is `none` (Newcombe hybrid score for `conversion_rate`, Welch t for `arpu`).
- `relative_ci_low`, `relative_ci_high`: interval on the **relative** lift scale, at the same level as `ci_low`/`ci_high`. Bayesian: `(1 - alpha)` quantiles of the posterior ratio. Fixed: `(1 - alpha_per_comparison)` Fieller interval. Sequential: Fieller interval with the always-valid radius, anytime-valid like `ci_low`/`ci_high` and, under `--state`, this look's own. Group-sequential: `null`. Also `null` when the control's own interval (`(1 - alpha)` posterior, or at the comparison's critical value) contains 0, where the ratio has no bounded interval. See [Relative-lift intervals](methods.md#relative-lift-intervals)
- Bayesian only: `probability_beats_control`, `expected_loss` (pairwise vs. control), `probability_best` (probability this arm is best overall across control and all treatments), `multi_arm_expected_loss` (`E[max_j(theta_j) - theta_i]`), plus `probability_in_rope`, `probability_above_rope`, and `probability_below_rope` (summing to `1.0` up to floating-point rounding on the absolute-lift scale when `rope` is configured, otherwise `null`). For 2-variant tests, `probability_best == probability_beats_control` and `multi_arm_expected_loss == expected_loss`.
- Sequential, group-sequential and fixed: `p_value` (adjusted by `correction`), `raw_p_value` (unadjusted), `significant`
- Group-sequential only: `test_statistic` is this look's `z`; `raw_p_value` is the smallest repeated p-value across the looks so far, and `significant` is true from the first look at which `|z|` reached its boundary (exactly `raw_p_value <= alpha_per_comparison`)
- Sequential only: `raw_p_value` is the always-valid `min(1, 1/e_value)`; `e_value`; `sequential_tau`, the mSPRT mixing scale this comparison used (given or default; `null` for other methods); `e_threshold`, the e-value cut-off the correction applied (`n_comparisons/alpha` for Bonferroni). `significant` is exactly `e_value >= e_threshold`; `p_value <= alpha` agrees except at an exact tie, where rounding can put `p_value` one floating-point step above `alpha`
- Fixed only: `test_statistic` (`z` for `conversion_rate` or `null` on Fisher's exact sparse fallback, Welch `t` for `arpu`, `z` for `ratio` and `quantile`), `degrees_of_freedom` (Welch-Satterthwaite df for `arpu`, `null` otherwise); `significant` is exactly `p_value <= alpha`
- Ratio only: `ratio_components` shows which side of the ratio moved. `numerator` and `denominator` each hold the per-unit mean (`sum / visitors`) as `control_mean` and `treatment_mean`, with `absolute_lift`, `relative_lift` (`null` when the control mean is 0) and `standard_error`, the unpooled `sqrt(s_c^2 / n_c + s_t^2 / n_t)` of `absolute_lift`. They describe the ratio and add no test or interval: a ratio can fall only because its denominator rose (more sessions per user at the same revenue per user). `null` for other metrics and for the stratum-weighted `stratified.overall` rows
- `quantile`: the level compared (`0.95` for a p95) when `metric` is `quantile`, else `null`. `control_rate` and `treatment_rate` are then the arms' sample quantiles and the lift is their difference, in the values' unit

`bayesian_arms` (Bayesian mode only; `null` for other methods) is a list covering **every** arm (control and all treatments, in input order) with `variant`, `is_control`, `probability_best` (sums to `1.0` across all arms), and `multi_arm_expected_loss`.

`guardrails` is a list of evaluated guardrail results. Each entry has `name`, `direction`, `control`, `treatment`, `relative_change`, `max_relative_change`, `passed`, `reason`, plus:
- `relative_change` is `null` when `control` is 0. A relative limit on a control of 0 allows no change: the guardrail fails on any (significant, for statistical guardrails) move in the bad direction, whatever `max_relative_change` is. When `max_relative_change` is not 0, its `reason` says so and the Markdown report shows the limit as `0 absolute`. A sequential conversion guardrail's default `sequential_tau` does not collapse at rare rates, so with 10,000 users per arm it detects a rise from a zero control after about 23 events (55 with the 10% rule); to catch it sooner, set the guardrail's own `sequential_tau` (in its metric's unit, for example `0.003` for a 0.3 percentage-point rise) or use `--method fixed`. The top-level `sequential_tau` and `--sequential-tau` never apply to guardrails or secondary metrics
- `mode`: `"statistical"` for per-variant statistical guardrails, `"threshold"` for legacy scalar guardrails
- `variant`: treatment variant name for statistical guardrails, or `null` for legacy global threshold guardrails
- `comparison`: full `ComparisonResult` statistical estimate (lift, interval, p-value / posterior probability) for statistical guardrails, or `null` for threshold guardrails. Each arm is tested one-sided at `alpha` with no correction, whatever the run's `correction`, so sequential and fixed guardrails carry the uncorrected interval at `1 - 2 * alpha`; see [Statistical guardrails](methods.md#statistical-guardrails)
- `test`: `"harm"` (default) or `"non_inferiority"` for statistical guardrails, the test that set `passed`; `null` for threshold guardrails
- `outcome`: what a statistical guardrail's data showed, whatever its `test`: `"regressed"` (a regression beyond the margin), `"non_inferior"` (one ruled out) or `"inconclusive"`; `null` for threshold guardrails. A `harm` guardrail passes unless `regressed`; a `non_inferiority` guardrail passes only when `non_inferior`

`secondary_metrics` is a list of informational metric readouts (empty list `[]` when omitted), each with `name`, `metric`, `comparisons`, and `bayesian_arms` (Bayesian mode only; `null` otherwise). Secondary metrics never block `recommendation`.

By default each secondary metric is corrected only across its own treatments, so with many secondary metrics some come out significant by chance (about 40% of null fixed-horizon experiments with one treatment and 10 independent metrics at `alpha = 0.05`). Do not report a lone significant secondary metric as a finding: call it exploratory, or set `secondary_correction: "bh"` and quote only comparisons still `significant` after false discovery rate control across all secondary metrics (see [Multiple comparisons](methods.md#multiple-comparisons)). Bayesian runs have no such correction, so the same caution applies to their secondary posteriors.

`recommendation` is `null` by default across all methods (`bayesian`, `sequential`, and `fixed`). When opted in via `--recommend` or `decision_policy.enabled = true`, it contains:
- `action` (`ship_<variant>`, `continue_collecting_data`, `do_not_ship`, `investigate_data_quality`, `stop_and_rollback`)
- `rationale`
- `evidence`: the statistic the recommendation was decided on, as `{"kind": ..., "value": ...}`. `kind` names what `value` is, so you never need `method` to read it:
  - `probability_beats_control`: a Bayesian posterior probability (0 to 1) that the treatment beats control. This is the only kind you may read as "chance the treatment is better".
  - `p_value`: the adjusted fixed-horizon p-value from `comparisons`.
  - `always_valid_p_value`: the adjusted always-valid (mSPRT) p-value from `comparisons`; it follows the running max e-value under `--state`.
  - `repeated_p_value`: the adjusted repeated p-value from the group-sequential alpha-spending boundary, valid at the planned looks but not always valid. Reserved for now: `--method group-sequential` does not support `--recommend` yet.
  - `srm_p_value`: the SRM chi-square p-value (`srm.p_value`).
  - `rule`: a failed guardrail, unit check or balance check (stratum SRM, covariate imbalance) decided the action, not one statistic; `value` is `null`, and the details are in `rationale`, `guardrails` and `risk_flags`.

  A p-value is the probability of data at least this extreme if there were no effect, not the probability that the effect is real, so never show it (or `1 - p`) as "confidence".
- `next_best_action`
- `risk_flags` (mirrors top-level `risk_flags`)

How the Bayesian recommendation is chosen (when opted in):
- `ship_<variant>`: evaluates every eligible treatment (excluding single-visitor ARPU arms, which remain guarded by `insufficient_arpu_variance` even when a custom NIG prior is supplied) against `probability_beats_control > 0.5`, `probability_beats_control >= bayes_prob_beats_control`, and `expected_loss <=` the expected-loss cutoff (`max_expected_loss`, or `max_relative_expected_loss * |control value|`; see [Expected-loss thresholds](methods.md#expected-loss-thresholds)); among qualifying winners, picks the Bayes-optimal arm minimizing `multi_arm_expected_loss` (tie-breaking on higher `probability_beats_control`, then higher `absolute_lift`), so a noisy arm with a slightly higher point estimate cannot overshadow a qualifying winner. `evidence.value` is the winner's `probability_beats_control`.
- `do_not_ship`: only if every eligible treatment (excluding single-visitor ARPU arms) has `probability_beats_control < 0.5`, `probability_beats_control <= 1 - bayes_prob_beats_control`, and `expected_loss > 0`. `evidence.value` is the largest of their `probability_beats_control`.
- `continue_collecting_data`: otherwise, with `evidence.value` set to the leading eligible treatment's `probability_beats_control`. When a relative threshold meets a control value of 0, the cutoff is undefined and `relative_expected_loss_undefined` is added to `risk_flags`.

How the sequential recommendation is chosen (when opted in):
- `ship_<variant>`: the best significantly positive eligible variant, even if others are not significant. `evidence` is the winner's `always_valid_p_value`. If another eligible variant is significantly worse, `other_variant_significantly_worse` is added to `risk_flags`.
- `stop_and_rollback`: only if every eligible treatment is significantly worse. `evidence` is the largest `always_valid_p_value` among the losers.
- `continue_collecting_data`: otherwise. `evidence` is the smallest `always_valid_p_value` among eligible treatments that are not significantly worse, so lower means closer to significance; it stays above `alpha` until a decision is reached. `some_variants_significantly_worse` is added if at least one eligible variant is significantly worse.

How the fixed-horizon recommendation is chosen (when opted in):
- `ship_<variant>`: the best significantly positive eligible variant (`p_value <= alpha`). `evidence` is the winner's `p_value`. Adds `other_variant_significantly_worse` if another eligible treatment is significantly worse.
- `do_not_ship`: if every eligible treatment is significantly worse (`evidence` is the largest `p_value`), or if no eligible treatment reached significance at the planned look (`evidence` is the smallest `p_value` among treatments that are not significantly worse, reminding callers not to peek repeatedly with `--method fixed`).

Applies to all methods when recommendations are opted in, checked first:
- SRM failure gives `investigate_data_quality`, flag `srm_detected`, `evidence` is the `srm_p_value`.
- Otherwise, `duplicate_units` or `cross_arm_units` gives `investigate_data_quality`, `evidence = {"kind": "rule", "value": null}` (see [unit checks](inputs.md)).
- Otherwise, a within-stratum SRM failure (`stratum_srm_detected`) or CUPED covariate imbalance (`covariate_imbalance`) gives `investigate_data_quality`, with the failing strata or the balance p-value in `rationale` and `evidence = {"kind": "rule", "value": null}`. The arms then hold different populations, so neither the pooled lift nor the CUPED-adjusted lift is the treatment effect.
- A CUPED covariate that copies the outcome column (named in `cuped.covariates_equal_to_outcome`), or covariates that explain at least 99% of the outcome's variance, set `covariate_leakage_suspected` and give `investigate_data_quality` too, alone or added to the rationale above. A copy of the outcome, or any value measured after assignment, removes the treatment effect along with the noise, so the adjusted lift sits near 0 inside a far too narrow interval. Confirm every covariate predates assignment, or rerun without it.
- Legacy global threshold guardrail failure, or per-variant statistical guardrail failures on **all** treatments, gives `do_not_ship`, flag `guardrail_failure`, `evidence = {"kind": "rule", "value": null}`.
- Per-variant statistical guardrail failure on a **subset** of treatments excludes only those failing treatment(s) from shipping; another winning treatment can still receive `ship_<variant>` with `other_variant_guardrail_failure` in `risk_flags` (or `some_variants_guardrail_failure` if remaining treatments are inconclusive).
- An `inconclusive` `non_inferiority` guardrail neither passes nor blocks: it adds `guardrail_inconclusive` to `risk_flags`, and when the recommendation would ship that guardrail's variant it holds instead, with `continue_collecting_data` (`sequential`, `bayesian`) or `do_not_ship` (`fixed`) and `guardrail_inconclusive` in the recommendation's `risk_flags`.

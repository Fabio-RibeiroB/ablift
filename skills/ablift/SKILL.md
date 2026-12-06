---
name: ablift
description: Analyze A/B or A/B/n experiments and geo or switchback panels (difference-in-differences), check sample ratio mismatch (SRM), or plan test duration and power with the ablift CLI. Use when choosing a statistical method (sequential, fixed, Bayesian), running ablift on warehouse/CSV/JSON data, or turning ablift output into a ship/wait/rollback decision.
---

`ablift` is an analysis and planning CLI (no traffic allocation or live control loops). Read live CLI flags from `ablift <command> --help` and exact Draft 2020-12 contracts from `ablift schema --all`; follow this workflow for statistical judgement and sharp edges.

## Workflow

### 1. Check SRM, validate inputs, and run A/A checks first

Verify randomization health before trusting any lift estimate.

- Visitor counts only: run `ablift srm --visitors 50000,48500` (pass `--expected-split 90,10` or `control=0.9,v1=0.1` for unequal allocations).
- Pre-flight dry run: pass `--validate-only` on `ablift analyze` to validate inputs and surface SRM, CUPED, and ARPU tail diagnostics without running inference or mutating `--state` (matches `ablift schema validate-output`). For geo or switchback panels, `ablift did --validate-only` checks the panel and design and runs the pre-trend, `few_clusters` and `negative_weights` diagnostics without estimating the effect (matches `ablift schema did-validate-output`); it exits `0` on a valid panel even with flags, so read `risk_flags`.
- Pre-period A/A test: run `ablift analyze <pre-period file> --aa` only on data from before the change launched (or a true A/A split), never on the experiment's results, where a real effect fails it, to verify SRM, CUPED covariate balance, and null preservation across arms (`aa_check.passed`; failures add `aa_validation_failed` to `risk_flags` and still exit `0`). On row-level pre-period data, add `--aa-resamples 1000` to measure the analysis's false-positive rate on that data (`aa_check.resampling`; an inflated rate adds `aa_resampling_failed`), e.g. before trusting a t-test on `heavy_tailed_revenue`.
- Full analysis: inspect `srm.passed` and top-level `risk_flags` in `ablift analyze` JSON first.
- **Gate:** if `srm.passed` is `false`, or `srm_detected`, `stratum_srm_detected`, `covariate_imbalance`, `duplicate_units` or `cross_arm_units` appears in `risk_flags`, halt lift interpretation and report a data-quality investigation first.
- **On a failed SRM check, size and localise it before reporting:**
  - Size: per arm, `srm.observed - srm.expected` (and its share of `expected`) says which arm lost or gained users; lead the report with it ("treatment is 4% short").
  - Localise: rerun the full analysis with `--stratum-column` on platform, browser, country, app version or exposure day and read `stratified.strata[].srm`; a mismatch confined to one stratum points at the cause (`--validate-only` only raises `stratum_srm_detected`, without naming the stratum). Each stratum's `srm.passed` uses `p < 0.001 / S` for `S` strata, so compare `srm.p_value` across strata to localise. Every stratum uses the same expected split, so a stratum run at a different split fails and blocks; after a mid-test ramp check each day with `ablift srm` against the split live that day.
  - Name the likely stage (Fabijan et al. 2019) and what to check there: **assignment** (bucketing bug, ramp that changed the split, users re-entering under a new id; `duplicate_units` / `cross_arm_units` point here), **execution** (one arm redirects, crashes or loads slower, so fewer of its users are logged), **log processing** (bot filtering, deduplication or late data hitting one arm), **analysis** (a filter or join on something the treatment affects, a wrong `--expected-split`), **interference** (overlapping experiments or variants).
  - Recommend fixing the cause and re-running the SRM check; reweighting the counts keeps the bias. Detail: [`docs/methods.md#diagnosing-a-failed-srm-check`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md#diagnosing-a-failed-srm-check).

### 2. Choose the statistical method

Match `--method` to the look cadence and decision frame:

- `sequential` (mSPRT, always-valid): use for interim looks, daily monitoring, and any running experiment re-checked on cumulative data.
- `fixed` (z / Welch t / Fisher exact): use strictly for a single pre-committed final read after the planned sample size or runtime completes.
- `group-sequential` (Lan-DeMets alpha spending): use when the maximum duration is known and the looks are a few scheduled ones (weekly, say). Plan with `ablift duration --method group-sequential --looks K`, then pass its `n_total` as `--max-n-total` and the same `--state` at every look; the test stops at the first look where `significant` turns true.
- `bayesian` (posterior sampling): use when decisions rest on probability to beat control, joint multi-arm `probability_best`, `expected_loss`, or ROPE probabilities (`--rope LOW,HIGH`); supports configurable conjugate priors (`--prior-beta`, `--prior-nig`).

For sizing (`ablift duration --method <sequential|fixed|bayesian|group-sequential>`) or power/MDE (`ablift power --method <fixed|sequential>`), match `--method` to the method you will analyze with. When planning a CUPED-adjusted experiment, pass `--cuped-r-squared R2` (estimated from historical pre/post data, in `[0, 1)`) to scale variance by `1 - R2`. State the effect as `--relative-mde` or, for a target in metric units (+0.2 pp) or a baseline of 0, `--absolute-mde`. Schedule `recommended_days` from `duration`, not `estimated_days`: it rounds up to whole weeks so every day of the week is sampled equally. When whole clusters are randomized, pass `--icc` and `--cluster-size` (plus `--cluster-size-cv` for unequal sizes) to multiply variance by the design effect, and read `clustering.clusters_by_variant`.

### 3. Prepare and map inputs

- **Wide warehouse / dbt / BI exports (CSV or XLSX):** pass `--columns role=header,...` so extra columns are ignored and column order does not matter:
  ```bash
  ablift analyze export.csv --method sequential \
    --columns variant=variant_name,visitors=exposed_users,conversions=converters,is_control=is_control
  ```
- **Raw row-level exports:** add `unit=<user id column>` to `--columns` so duplicate users and users exposed to both arms raise `duplicate_units` / `cross_arm_units`; treat either as a data-quality gate, like SRM. `blank_unit_ids` means some rows had no unit id and were not checked; report it, but it is not a gate.
- **CUPED / CUPAC variance reduction:** pass a single pre-experiment covariate or comma-separated multiple covariates via `--covariate-column pre_orders,pre_spend` (or an external ML baseline prediction column `ml_baseline_score` computed strictly on pre-experiment features for CUPAC); add `--cuped-folds 5` (seeded by `--random-seed`) on row-level data when using many covariates to prevent in-sample overfitting. Blank covariate cells (users with no pre-period data) fail unless you pass `--cuped-missing indicator`, which fills them with 0 and adds a `<column>_missing` 0/1 covariate. Aggregated JSON accepts `covariate_sums`, `covariate_gram`, `outcome_covariate_sums`, and optional top-level `covariate_names`.
- **Piped stdin:** pass `-` (`ablift analyze -`, `ablift duration --input -`); stdin auto-detects JSON vs CSV and is read only when `-` is given.
- **Raw warehouse tables:** follow [`docs/sql.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/sql.md) to deduplicate exposures, `LEFT JOIN` to retain zero-outcome units, and aggregate per unit before squaring `revenue_sum_squares`.
- **Real sufficient statistics only:** compute every count, sum, and sum of squares from raw data or the warehouse (`revenue_sum_squares` for aggregated ARPU; all five sufficient sums for aggregated ratios; `covariate_sums`/`covariate_gram`/`outcome_covariate_sums` for aggregated multivariate CUPED). When required moments are missing, request the row-level export or re-query the warehouse rather than estimating or fabricating summary numbers.

- **Cluster-randomized tests** (accounts, households or stores assigned whole, members measured): never analyse member rows as if members were randomized, since the standard error comes out far too small. Aggregate to one row per cluster and run `ablift analyze clusters.csv --columns variant=arm,numerator=<outcome total>,denominator=<member count>,unit=<cluster id>` (the ratio metric's delta-method SE is the cluster-robust SE; it takes no CUPED covariates). A `duplicate_units` flag on member rows keyed by the cluster id means exactly this; aggregate rather than deduplicate. With fewer than a few dozen clusters per arm, p-values near `alpha` overstate the evidence.
- **Geo or switchback tests** (whole regions treated): pre-flight with `--validate-only`, then run `ablift did panel.csv --columns unit=...,period=...,outcome=...,treated=...` on one row per unit and period. `treated` marks the unit-periods that got treatment (treated unit AND after launch). It needs at least 2 treated and 2 untreated units: a single treated region (one state or city) is an error, because ablift has no synthetic control. Halt interpretation on `pre_trend_violation`; report `negative_weights` (check the schedule was not a staggered rollout), `few_clusters`, `pre_trend_untested` and `influential_unit` (name `leave_one_out.overturning_units`: the significance rests on one unit) with the estimate, and `zero_variance` as no measure of uncertainty. Add `--output did.json --report did.md` for the human audit trail.

### 4. Emit JSON for decisions, Markdown for humans

- Write structured JSON (`--output result.json` or stdout) for programmatic checks and pair it with `--report report.md` (or `--report - --output result.json`) for a human audit trail (PR comments, tickets, stakeholder summaries).
- **Decide from the JSON fields:** inspect `srm.passed`, `guardrails_passed`, top-level `risk_flags`, and `comparisons` (plus `bayesian_arms` in Bayesian mode, `aa_check` under `--aa`, or `stratified` when `--stratum-column` / JSON `strata` is supplied — use `stratified.interactions` for subgroup differences rather than comparing per-stratum p-values directly).
- Tag scheduled looks with `--look-id <id>` (echoed in `analysis_settings.look_id` alongside deterministic `analysis_settings.input_hash` and CLI `analysis_settings.run_at`).
- Pass `--recommend` only when an automated verdict (`recommendation.action`) is wanted; otherwise `recommendation` is `null` by design so you evaluate against the user's own criteria.
- Quote `recommendation.evidence` by its `kind`: `probability_beats_control` is a posterior probability; `p_value`, `always_valid_p_value`, `repeated_p_value` and `srm_p_value` are p-values, never "confidence" or a chance the effect is real; `rule` has no value.
- Pass `--no-config` whenever you want a self-contained, reproducible run unaffected by any `./pyproject.toml` `[tool.ablift]` defaults, and check `analysis_settings.config_source`.

## Sharp edges

- **Method-scoped flags exit 2 on mismatch:** `--prob-threshold`, `--max-expected-loss`, `--max-relative-expected-loss`, `--samples`, `--prior-beta`, `--prior-nig`, and `--rope` apply to `--method bayesian` only (`--prob-threshold` and expected-loss flags imply `--recommend`; pass at most one expected-loss flag and at most one `--prior-*` flag; use `--rope=-0.01,0.01` when the lower bound is negative); `--sequential-tau` and `--correction ebh` apply to `--method sequential` only, `--state` to `sequential` and `group-sequential` (which requires it), and `--max-n-total` and `--spending` to `group-sequential` only; `--correction` other than `none` is rejected under `bayesian`. `--validate-only` rejects `--report` (on `analyze` and `did`) and `--aa`; `--aa` rejects `--validate-only`, `--state`, `--force`, and recommendation flags; `--aa-resamples` requires `--aa` and row-level CSV/XLSX/stdin input, rejects `--stratum-column` and `--bootstrap-samples`, and allows `--random-seed` in every mode; `--stratum-column` / `strata` rejects `--state`, `--covariate-column`, `--cuped-folds`, `--winsorize`, and `--bootstrap-samples`; `--bootstrap-samples` rejects `--covariate-column`; `--cuped-folds` requires row-level CSV/XLSX data with `--covariate-column` (and allows `--random-seed` in `fixed`/`sequential` modes).
- **A passed guardrail is not a safe one:** a statistical guardrail fails only on a proven regression, so an underpowered one passes. Set `"test": "non_inferiority"` on the guardrail when the user needs proof of no harm, and read each guardrail's `outcome` (`regressed`, `non_inferior`, `inconclusive`) and the `guardrail_inconclusive` risk flag.
- **Fixed-horizon peeking warning:** supplying `--look-id` (or JSON `look_id`) with `--method fixed` adds `fixed_horizon_peeking` to `risk_flags` because fixed-horizon tests are valid only for a single planned look; switch to `--method sequential --state` for repeated looks.
- **Bayesian repeated-looks warning:** supplying `--look-id` (or JSON `look_id`) with `--method bayesian` adds `bayesian_repeated_looks` to `risk_flags`. The posterior stays a correct summary of the data, but the default thresholds were not built to be checked at every look: in an A/A simulation with daily looks over 28 days, stopping at the first look that met them shipped 21% of null changes, against 5% when deciding once at day 28. Decide once at a planned sample size, or use `--method sequential --state` for interim looks.
- **Repeated sequential looks:** pass the same `--state <experiment>.state.json` (and `--experiment-name` for per-day CSV files) on every look. A look whose cumulative counts went down or whose settings changed exits 1 naming the field; do not reach for `--force` to get past it, since it adds `state_mismatch` to every later look. `stale_sequential_tau` in `risk_flags` means the default tau pinned at an early look is more than 10x off the current data's: report it, and suggest a new state file with an explicit `--sequential-tau`.
- **Stdout report pairing:** `--report -` requires `--output FILE` (otherwise exit 2) so Markdown and JSON never collide on stdout.
- **Percentile guardrails (p95 latency):** a threshold guardrail (`control`/`treatment` floats) has no uncertainty. With per-user values, use a statistical guardrail with `metric: "quantile"`, `quantile: 0.95` and each arm's `values` under `--method fixed` (the only method quantile metrics support); pass one value per user, not one per page load.
- **Heavy-tailed revenue:** pass row-level ARPU data with `--winsorize Q` (e.g. `0.99`) when whales dominate revenue, plus `--winsorize-covariates` when a CUPED covariate is on the same heavy-tailed scale (such as pre-period revenue); aggregated ARPU cannot be winsorized after aggregation.
- **Expected-loss units:** `--max-expected-loss` (default `0.001`) is in metric units, so it is far too strict for dollar ARPU and toothless for rare conversions. Prefer `--max-relative-expected-loss 0.01` (1% of the control value) and read the applied cutoff from `analysis_settings.decision_policy.thresholds.max_expected_loss`.
- **Which arm is control:** without an `is_control` column, the variant named `control` is the control, otherwise the first row. If `control_inferred` is in `risk_flags`, the control was guessed from row order: confirm `control_variant` before reading any lift.
- **Zero control rate:** `relative_lift` and relative CIs are `null` when `control_rate == 0`; evaluate `absolute_lift` and `ci_low`/`ci_high`.
- **Unverified runtime:** run `ablift doctor --strict` once in CI or a fresh sandbox to verify the installation.

## References

Open these only when the branch requires detail beyond CLI `--help` and `ablift schema --all`:

- [`docs/agents.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/agents.md) — exit codes, full JSON output contract, and opt-in recommendation rules.
- [`docs/inputs.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/inputs.md) — JSON input fields, positional CSV/XLSX layouts, `--columns` role table, CUPED, and `[tool.ablift]` config precedence.
- [`docs/sql.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/sql.md) — portable ANSI SQL for raw exposure/event tables and CUPED aggregates.
- [`docs/methods.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md) — statistical definitions, `sequential_tau` units, and multiple-comparison corrections.
- [`docs/duration.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/duration.md) — sample size, runtime, power, and MDE planning details.

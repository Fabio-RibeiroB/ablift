# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Entries are assembled from `changes/` fragments with towncrier; see [changes/README.md](changes/README.md).

<!-- towncrier release notes start -->

## [0.7.1] - 2026-12-03

### Added

- Row-level `--columns` input takes an optional `unit=` role (such as `unit=user_id`) that counts units repeated within an arm or exposed to more than one arm, reports them in `input_interpretation.unit_checks`, and raises `duplicate_units` / `cross_arm_units` in `risk_flags`, without changing the analysis. ([#143](https://github.com/Fabio-RibeiroB/ablift/issues/143))

### Changed

- Clearer errors and docs from dogfooding on public datasets: SRM's `reason` states the p-value and the 0.001 threshold, positional CSV errors point to `--columns`, `ablift did` explains what `treated` must mark and what to do with a single treated region, a bad `ablift did --columns` header exits 2 like `analyze`, and `SKILL.md` now says `--aa` is for pre-period data only.
- Duplicate or cross-arm units now make an opted-in recommendation `investigate_data_quality` and lead the report's status with a warning, and a control picked from row order (no `is_control` column and no variant named `control`) adds `control_inferred` to `risk_flags`.

### Fixed

- A corrupt, truncated, empty or otherwise malformed `.xlsx`/`.xlsm` input now fails with a clean `Error: ... Could not read Excel workbook` message and exit code 1 in `analyze` (including `--validate-only`), `did` and `duration`, instead of a Python traceback.
- CSV/XLSX input without an `is_control` column now uses the variant named `control` as the control, instead of whichever arm came first, which silently flipped every lift when an export listed another arm first. `analysis_settings.input_interpretation.control_source` reports how the control was chosen.
- Row-level CUPED (`--covariate-column`, with or without `--cuped-folds`) now centres the raw rows, so covariates with a large constant offset (timestamps, high balances, large IDs) no longer lose their spread to float64 rounding and silently get no adjustment or a spurious "inconsistent" error. `input_hash` changes for row-level CUPED inputs.


## [0.7.0] - 2026-12-03

### Added

- Added `ablift analyze --method sequential --state PATH`, a versioned JSON file that records every look of a sequential test. Later looks are rejected (exit 1) when a cumulative count goes down or the experiment's settings change, unless `--force` (flagged `state_mismatch`). The first look's `sequential_tau` is reused (a default from data with no signal yet, such as no conversions or an expected cell count below 5, is recomputed until the data has one, and a pinned default more than 10x off the current look's default is flagged `stale_sequential_tau`), a crossed threshold stays significant through the running max e-value, and `analysis_settings.sequential_state` reports the `look_number`, `previous_looks`, the e-value each verdict was decided on and the running intersection of the always-valid intervals across looks, which the Markdown report quotes. `ablift schema sequential-state` prints the file's schema. ([#11](https://github.com/Fabio-RibeiroB/ablift/issues/11))
- Add `max_relative_expected_loss` (`--max-relative-expected-loss` on `analyze` and `duration --method bayesian`, JSON `decision_policy`, and `[tool.ablift.decision_policy]`): a Bayesian expected-loss cap as a fraction of `|control value|`, so one setting fits a rare-event funnel and a dollar ARPU. It cannot be combined with `max_expected_loss`, and `analysis_settings.decision_policy.thresholds` now reports which threshold applied and its absolute cutoff. ([#34](https://github.com/Fabio-RibeiroB/ablift/issues/34))
- Stratified subgroup analysis and formal treatment-by-stratum interaction testing via `--stratum-column`, `--columns ...,stratum=...`, and JSON `strata`, reporting per-stratum SRM and lifts, stratum-weighted overall estimates, Cochran's Q omnibus heterogeneity tests, and multiplicity-adjusted pairwise interaction contrasts across `fixed`, `sequential`, and `bayesian` methods. ([#51](https://github.com/Fabio-RibeiroB/ablift/issues/51))
- Added multivariate CUPED and CUPAC workflow support: comma-separated multiple pre-experiment covariates via `--covariate-column` (or aggregated `covariate_sums`, `covariate_gram`, `outcome_covariate_sums`, and `covariate_names`), scale-invariant pseudoinverse OLS with finite-sample ANCOVA degrees-of-freedom adjustment and joint Hotelling $T^2$ balance checks, K-fold out-of-fold cross-fitting (`--cuped-folds`) on row-level inputs, and CUPED-adjusted sample-size/power planning via `--cuped-r-squared` (and `[tool.ablift]` / `duration --input` `cuped_r_squared`). ([#53](https://github.com/Fabio-RibeiroB/ablift/issues/53))
- Added configurable Bayesian conjugate priors (`priors.beta` / `--prior-beta`, `priors.nig` / `--prior-nig`, and `[tool.ablift.priors]`) and optional Region of Practical Equivalence (`rope` / `--rope`, reporting `probability_below_rope`, `probability_in_rope`, and `probability_above_rope` on the absolute-lift scale) for `--method bayesian`. ([#54](https://github.com/Fabio-RibeiroB/ablift/issues/54))
- Added agent-contract hardening for `ablift analyze`: look identity (`--look-id` / `look_id`, deterministic `analysis_settings.input_hash`, and CLI `analysis_settings.run_at`), `fixed_horizon_peeking` risk flag when `--look-id` is combined with `--method fixed`, fast `--validate-only` dry-run mode with the new `validate-output` JSON Schema, and `--aa` pre-period A/A validation mode (`aa_check` and `aa_validation_failed`). ([#55](https://github.com/Fabio-RibeiroB/ablift/issues/55))
- `ablift did` analyses geo and switchback tests from a unit x period panel: a difference-in-differences estimate with cluster-robust (CR2) standard errors and, for tests with one treatment window, a pre-trend check. ([#56](https://github.com/Fabio-RibeiroB/ablift/issues/56))
- Secondary metrics and statistical guardrails accept their own `sequential_tau` in the JSON payload (sequential mode, in the metric's unit), and every sequential comparison reports the tau it used as `sequential_tau`. The top-level `sequential_tau` and `--sequential-tau` still apply to the primary metric only. Conversion-rate guardrails now default to a tau of at least 1% of the per-user standard deviation, so a rare error or crash rate rising from about 0 fails its guardrail sooner (3/10,000 to 40/10,000 now fails; it passed before). Guardrails at rates above ~1% are unchanged. ([#106](https://github.com/Fabio-RibeiroB/ablift/issues/106))
- Added a plain-English `## Executive Summary` section at the top of Markdown reports (`ablift analyze --report`) covering decision/status, lift and uncertainty interval, statistical evidence, next step, and data quality, while keeping all detailed analyst sections unchanged below. ([#107](https://github.com/Fabio-RibeiroB/ablift/issues/107))

### Fixed

- `relative_lift`, Bayesian `relative_ci_low`/`relative_ci_high`, and statistical guardrail `relative_change` now return `null` when the control mean is zero within floating-point summation rounding (such as purchases and refunds summing to `0.1 + 0.2 - 0.3 = 5.55e-17`), while preserving finite relative lifts for genuinely small unit-scaled values. Under CUPED, relative lifts and Bayesian relative intervals now divide by the unadjusted control mean rather than the CUPED-adjusted control mean, so an all-zero control no longer produces a spurious lift against a shifted baseline. ([#102](https://github.com/Fabio-RibeiroB/ablift/issues/102))
- CUPED zero-variance detection for pooled covariate and outcome sums of squares now scales its rounding tolerance with each arm's sample size (matching the `(2n + 16) * eps` bound with `1e-9` relative floor used by input consistency validation), preventing summation noise on a constant covariate or outcome at large `n` from producing a spurious non-zero `theta`. ([#103](https://github.com/Fabio-RibeiroB/ablift/issues/103))
- Bayesian ARPU and CUPED analyses and `ablift duration --method bayesian` plans now use a weakly informative, scale-invariant Normal-Inverse-Gamma prior (`alpha0 = 1e-6`, `beta0 = alpha0 * s2_pool` from the pooled within-arm sample variance, with no absolute data-unit floor on posterior standard deviation), so rescaling revenue to any unit leaves probabilities, relative intervals, decisions (under `max_relative_expected_loss` or rescaled `max_expected_loss`), and planned days unchanged. Single-visitor ARPU arms (`visitors < 2`) use a unit-information variance prior (`alpha0 = 0.5`), add `insufficient_arpu_variance` to `risk_flags`, and cannot trigger a ship/reject recommendation. ([#118](https://github.com/Fabio-RibeiroB/ablift/issues/118))
- Sequential (`--method sequential`) conversion-rate tests now use the larger of the Laplace-smoothed pooled null standard error and the unpooled Agresti-Caffo standard error, fixing false-positive inflation above `alpha` at rare rates with uneven traffic splits (e.g. 90/10) while preserving always-valid confidence-interval coverage under the alternative (as a trade-off for validity, detection is more conservative when the smaller arm has the lower rate, such as a small control holdout with zero events); `ablift duration` and `ablift power` use the matching variance for sequential conversion planning. ([#119](https://github.com/Fabio-RibeiroB/ablift/issues/119))

### Documentation

- Added a thin agent skill at `skills/ablift/SKILL.md` covering statistical method choice, SRM-first checks, wide CSV `--columns` mapping, JSON/Markdown output usage, and common sharp edges, linked from `README.md` and `docs/agents.md`. ([#108](https://github.com/Fabio-RibeiroB/ablift/issues/108))
- Added an end-to-end automated experimentation pipeline walkthrough (`docs/pipeline-example.md`) showing a dbt model exporting cumulative per-arm aggregates (with optional CUPED covariates and guardrails) to S3 and a LangGraph workflow orchestrating SRM validation, sequential `ablift analyze` runs, audit report persistence, look-history tracking, and a human approval gate. ([#109](https://github.com/Fabio-RibeiroB/ablift/issues/109))
- Updated `docs/pipeline-example.md` to use built-in sequential `--state` persistence in S3, tightened `AGENTS.md` with targeted `<important if>` blocks, and improved CI and local workflow efficiency (PR CI concurrency cancellation, parallel `make test` / `make test-fast`, and `PIE`/`C4`/`SIM` ruff lint checks).


## [0.6.0] - 2026-11-30

Adds `--columns` for wide warehouse exports and `--correction` (Holm, Benjamini-Hochberg, e-BH) for A/B/n tests, makes commands start faster and large CSVs several times faster to read, and fixes a set of edge cases found by checking results under unit changes and zero controls. Behaviour changes when upgrading:

- `relative_lift`, `relative_ci_low`, `relative_ci_high` and guardrail `relative_change` can now be `null` (control of 0).
- A CSV or XLSX row with data but an empty variant cell is now an error (exit 1) instead of being skipped or analysed as `None`.
- Sequential results and plans with the default `sequential_tau` shift slightly; verdicts no longer depend on the currency unit.

### Added

- `ablift analyze --columns role=header,...` reads wide warehouse and BI exports without preprocessing: it picks the mapped columns by header (for example `variant=arm,visitors=users,conversions=orders` or `variant=arm,outcome=revenue,covariate=pre_revenue`), ignores the rest, and gives the same output as the pre-narrowed positional table. A `[tool.ablift.columns]` table sets a project default mapping. ([#37](https://github.com/Fabio-RibeiroB/ablift/issues/37))
- `ablift analyze --correction` (JSON `correction`, or `[tool.ablift]`) picks the multiple-comparison correction for sequential and fixed-horizon A/B/n tests: `bonferroni` (the default, as before), `holm` (same family-wise error guarantee, never less powerful), `bh` (Benjamini-Hochberg false discovery rate) or `ebh` (e-BH on the mSPRT e-values, sequential only), or `none`. `p_value` and `significant` follow the correction, so recommendations do too; sequential verdicts are taken on the e-values (`significant` is exactly `e_value >= e_threshold`). Secondary metrics use the same correction within each metric. Statistical guardrails keep Bonferroni (or none), because their margin checks run on Bonferroni intervals. Bayesian runs accept only `none`. With the default correction, results are unchanged except for these additions and fixes:
    - `analysis_settings.multiple_comparisons` gains `error_rate` (`fwer`, `fdr` or `none`).
    - Sequential comparisons report the unadjusted always-valid `raw_p_value` (previously `null`).
    - A statistical guardrail with `max_relative_change > 0` now quotes the interval bound that decided it in its `reason`, rather than a p-value against zero that could read as contradicting the verdict.
    - The Markdown report labels alpha by the error rate it controls, and its sequential section shows both the raw and the adjusted always-valid p-value. ([#45](https://github.com/Fabio-RibeiroB/ablift/issues/45))

### Changed

- Commands start about 2.5x faster (`ablift --help` 0.35 s → 0.13 s): numpy, openpyxl and `importlib.metadata` now load only when a command needs them, and openpyxl only for `.xlsx` input.
- Bayesian `analyze` at large `samples` needs half the memory and runs a little faster (4 arms at 2,000,000 samples: peak memory 268 MB to 133 MB, 1.33 s to 1.24 s), with byte-identical output for the same `random_seed`.
- `ablift analyze` reads row-level CSV and XLSX input column by column instead of one row at a time, so a 1M-row CSV is analysed several times faster with the same output and the same error messages. A table with repeated variant names and too many columns is now rejected in well under a second; listing the repeated names used to take time quadratic in the row count, so a 40k-row table took about a minute.

### Fixed

- `--output` and `--report` now write atomically: a failed write (for example a full disk) leaves any existing file unchanged, and when `analyze` writes both files, either both are replaced or neither is. ([#80](https://github.com/Fabio-RibeiroB/ablift/issues/80))
- Sequential ARPU, ratio and CUPED results no longer depend on the currency unit. Absolute variance floors (`1e-18`, `1e-15`) and the `1e-6` default-`sequential_tau` floor for a zero ARPU baseline made the same experiment significant in dollars but `p = 1` in micro-dollars; they are now relative to the data. Sequential tests with very many users and a tiny real spread are no longer reported as `p = 1` either: the rounding bound on the means only replaces the standard error when both arms have zero variance. ([#81](https://github.com/Fabio-RibeiroB/ablift/issues/81))
- `ablift analyze` no longer crashes with an `OverflowError` traceback on huge ARPU, ratio or CUPED sums. Sums above `1e150` in magnitude are rejected with an `Error:` naming the field, and any input still too extreme to compute exits `1` with a clear message instead of a traceback or `NaN`/`Infinity` in the JSON. Visitor and conversion counts above `1e150` get their own `Error:` in `ablift analyze` and `ablift srm`, which used to crash. ([#86](https://github.com/Fabio-RibeiroB/ablift/issues/86))
- `ablift analyze` now rejects a CSV or XLSX row that has data but an empty variant cell, exiting `1` with an error that names the row. XLSX used to analyse such a row as a variant called `None`, and CSV dropped it without a word. Rows with no data at all are still skipped. ([#92](https://github.com/Fabio-RibeiroB/ablift/issues/92))
- `ablift duration` and `ablift power` no longer depend on the ARPU unit for sequential plans: the `1e-6` floor on the default `sequential_tau` is gone, and plans use the same default as `ablift analyze` at the planned means, so the plan is for the test that will run. ([#93](https://github.com/Fabio-RibeiroB/ablift/issues/93))
- Ratio and CUPED inputs whose sums are impossible (a correlation above 1, or a negative variance) are now rejected in every unit. A rounding tolerance with an absolute part let the same impossible input through in small units, such as thousands of a dollar, that was rejected in dollars. ([#94](https://github.com/Fabio-RibeiroB/ablift/issues/94))
- The default `sequential_tau` for ARPU and ratios is now 10% of the average absolute mean of the two arms, so it no longer jumps when the control mean moves from exactly `0` to a tiny positive value (which used to turn an informative test into `p = 1` with an interval of ±24 million). Sequential ARPU and ratio results change slightly when the two means differ. ([#95](https://github.com/Fabio-RibeiroB/ablift/issues/95))
- `relative_lift`, `relative_ci_low` and `relative_ci_high` are now `null` when the control rate or mean is 0, for every method and for primary, secondary and guardrail metrics, instead of a `1e10` sentinel or billion-scale Bayesian intervals; the Markdown report shows `n/a`. The Bayesian relative interval is also `null` when the control's 95% posterior interval contains 0. Guardrail `relative_change` is `null` too, and a relative limit on a control of 0 now allows no regression, where before it was silently applied as an absolute margin. A Bayesian comparison with a negative control mean (for example ARPU dominated by refunds) now reports its relative lift and interval against `|control|` (control -0.5, treatment -0.4: `0.2`), where before it reported `1e11`. ([#96](https://github.com/Fabio-RibeiroB/ablift/issues/96))
- The default `sequential_tau` for conversion rates is now 10% of the average of the two arms' rates, the rule ARPU and ratios use, instead of 10% of the control rate with a `1e-6` floor. A sequential conversion metric or guardrail with a control rate of `0` can now detect a real change: an error rate going from 0/10000 to 1000/10000 used to pass its guardrail. `ablift duration` and `ablift power` use the same rule at the planned rates, so sequential conversion plans and results shift slightly: the default tau moves halfway from the control rate towards the treatment rate, so it is larger for increases and smaller for decreases. Large drops, especially to zero, lose some power. Against a zero control, a sequential test needs about 55 treatment events to detect a rise. ([#101](https://github.com/Fabio-RibeiroB/ablift/issues/101))


## [0.5.1] - 2026-11-29

First stable release (`pip install ablift`, no `--pre` needed). The code is the same as 0.5.0a4. Before release it was checked against published results: the Udacity free-trial screener confidence intervals, the Kaggle `ab_data` z-test, Cookie Cats retention (bootstrap probabilities), the Fabijan et al. SRM example, and R's `power.prop.test`.

## [0.5.0a4] - 2026-11-28

Fourth pre-release (`pip install --pre ablift`). Adds `ablift srm` and a positional `INPUT` for `analyze`, and fixes ARPU edge cases and unwritable output paths. One change in behaviour: `ablift doctor` prints JSON by default (pass `--text` for the old output). See Changed.

### Added

- `ablift analyze` now accepts an optional positional `INPUT` path (keeping `--input` as an alias), `-` reads stdin, and piped JSON or CSV is auto-detected so `--input-format` is optional. Stdin is only read when asked for with `-`, so callers with an open stdin pipe get an immediate usage error instead of a hang. ([#71](https://github.com/Fabio-RibeiroB/ablift/issues/71))
- New `ablift srm` command: a standalone sample ratio mismatch check from visitor counts alone (`ablift srm --visitors 50000,48500`), with the same result as the `srm` block of `ablift analyze`. It accepts `--expected-split`, named counts, and JSON on `--input`, and its output schema is `ablift schema srm-output`. ([#74](https://github.com/Fabio-RibeiroB/ablift/issues/74))

### Changed

- `ablift analyze --help` and `ablift duration --help` now list options under section headings (Input/Output, Method, Sequential, Bayesian, Variance reduction, Robustness, Recommendations, and Planning assumptions for `duration`) instead of one flat list. ([#72](https://github.com/Fabio-RibeiroB/ablift/issues/72))
- `ablift doctor` now prints JSON by default, like every other command, so agents no longer need to special-case it; the JSON starts with `schema_version` like the others. Pass `--text` for the previous human-readable output. `--json-output` is kept for one release as a hidden, deprecated no-op that warns on stderr. ([#73](https://github.com/Fabio-RibeiroB/ablift/issues/73))

### Fixed

- `ablift analyze --report -` now prints the Markdown report to stdout instead of creating a literal `-` file, and `--output -` on every command prints JSON to stdout the same way. Passing `--report -` without `--output FILE` exits with code 2 so the Markdown report and JSON output do not collide on stdout. ([#70](https://github.com/Fabio-RibeiroB/ablift/issues/70))
- An `--output` or `--report` path that cannot be written (under a file, in a read-only directory, or naming a directory) now prints `Error: Could not write <path>: <reason>` and exits 1 on every command, instead of a Python traceback.
- Fixed-horizon ARPU no longer crashes with a `ZeroDivisionError` traceback when an arm's revenue variance is tiny enough (below about 1e-150) for its square to underflow in the Welch-Satterthwaite degrees of freedom.
- Fixed-horizon ARPU no longer fails with `Error: math domain error` when every user in an arm spends the same amount, and two arms at the same constant price are no longer reported as a significant difference because their means differ by floating-point rounding. A variance of a few ulps of rounding, and a mean difference within rounding error, now count as zero, while real variance however small is kept; see "Zero-variance ARPU arms" in `docs/methods.md`.
- The Student t p-value behind fixed-horizon ARPU no longer raises `math domain error` for huge (about 1e9) or vanishing (about 1e-160) t statistics, and stays accurate to within a few 1e-12 for any degrees of freedom, where it previously lost precision far in the tail and returned 0 above 1e7 degrees of freedom.

### Documentation

- Describe ablift as an A/B testing maths toolkit for agents, and show lifts, intervals, probabilities and power in the README demo instead of a significant/not-significant verdict.


## [0.5.0a3] - 2026-11-27

Third pre-release (`pip install --pre ablift`). **Breaking:** recommendations are now opt-in (`--recommend`), `duration` and `power` require `--method`, and method-specific settings are rejected or reported as `null` when the method does not use them. See Changed.

### Added
- `ablift duration` and `ablift power` now accept `--expected-split` (and an `expected_split` field or column in duration `--input` files) to plan sample sizes, run duration, power, and MDE under unequal traffic allocations (such as 90/10 rollouts) across all methods and both `conversion_rate` and `arpu` metrics. Duration and power outputs now report `n_by_variant` and `n_total` alongside `n_per_variant`, and `ablift power` adds `--n-total` so unequal-split plans round-trip cleanly. ([#36](https://github.com/Fabio-RibeiroB/ablift/issues/36))
- `ablift analyze` now reports which `pyproject.toml` it took defaults from in `analysis_settings.config_source` (an absolute path, or `null` when no `[tool.ablift]` table was applied), and a new `--no-config` flag ignores that file entirely so results depend only on the input and flags.
- `ablift analyze` output now has a top-level `risk_flags` list that is always present, even when no recommendation is requested. It reports data-quality and experiment risks such as `srm_detected`, `guardrail_failure`, `covariate_imbalance`, `heavy_tailed_revenue` and `sparse_conversions`.

### Changed
- `ablift analyze` now leaves `recommendation` as `null` by default for every method. Before, `sequential` and `fixed` always produced one. To get a recommendation, pass `--recommend` or set `decision_policy.enabled = true`. The `--enable-recommendation/--no-recommendation` flags are renamed to `--recommend/--no-recommend`. `analyze` now rejects `--sequential-tau` unless the method is `sequential`, and rejects Bayesian-only flags (`--samples`, `--prob-threshold`, `--max-expected-loss`) for `sequential` as well as `fixed`. `ablift example-input` no longer includes a `decision_policy`, and the Markdown report is now titled "A/B Analysis Report".
- `ablift analyze` now reports `analysis_settings.samples` and `analysis_settings.random_seed` as `null` when no posterior sampling happened (`sequential` and `fixed`; `random_seed` stays set when a row-level `--bootstrap-samples` CI used it). JSON input is now held to the same rules as the CLI flags: `samples` or `random_seed` with a `sequential`/`fixed` method, or `sequential_tau` with `bayesian`, is an error instead of being silently ignored. `[tool.ablift]` project defaults for these fields only apply to the method that uses them, so they never block `--method sequential` or `--method fixed`.
- `ablift duration` and `ablift power` no longer pick a method for you. Before, `duration` defaulted to `sequential` and `power` to `fixed`, while `analyze` defaults to `bayesian`, so running them in a row without `--method` silently switched frameworks. Now pass `--method sequential` if you'll check results as they come in, or `--method fixed` for a single planned look (`duration` also takes `bayesian`); for `duration`, a `method` field in the `--input` file counts too. Leaving it out is a usage error (exit code 2). `analyze` keeps its `bayesian` default.

### Documentation
- Added `docs/sql.md` with a verified ANSI SQL reference query (and optional CUPED variant) for aggregating raw exposure and order tables into `ablift`'s aggregated CSV and JSON inputs, along with common pitfalls to avoid. ([#42](https://github.com/Fabio-RibeiroB/ablift/issues/42))

## [0.5.0a2] - 2026-11-27

Second pre-release (`pip install --pre ablift`).

### Added
- `ablift power`: power analysis for a fixed sample size. Give `--relative-mde` to get the power, or leave it out to get the minimum detectable effect at `--power` (default 0.8). It supports conversion rate and ARPU, the `fixed` (default) and `sequential` methods, and Bonferroni across `--n-variants`. Fixed-method power matches statsmodels `NormalIndPower`, and `duration`'s sample size round-trips to the planned power and MDE. The output contract is `ablift schema power-output`.

### Fixed
- `ablift doctor` now enforces minimum dependency versions (`click>=8.0`, `numpy>=1.22`, `openpyxl>=3.1.0`) instead of passing whenever a package is merely installed.
- Malformed `--expected-split` CLI flag values now exit with code `2` (usage error) rather than `1`.
- `ablift analyze` now rejects unknown top-level JSON fields (matching `ablift schema analyze-input` instead of silently ignoring typos), and no longer reports `decision_policy.enabled: false` from `pyproject.toml` on `--method sequential` or `--method fixed` runs.
- Sparse fixed-horizon conversion comparisons using Fisher's exact test now report `test_statistic: null` (and label the test as Fisher's exact in Markdown reports) instead of emitting the unused normal z-statistic.
- `scripts/render_demo.py` now pins both console width and height so `docs/demo.svg` renders deterministically even under `TERM=dumb`.
- Very large `--samples` crashed with a Python `MemoryError` traceback (200M samples needs 1.5 GB per arm). Bayesian runs now reject `samples × variants` above 20,000,000 with a message giving the maximum, and any out-of-memory condition becomes a clean `Error:` with exit code 1.
- `--bootstrap-samples` had no upper bound: 2,000,000 resamples of 40,000 rows ran for minutes with no output. Requests above 1,000,000,000 resampled rows are now a usage error (exit 2) that states the maximum for the data.
- Fixed-horizon conversion intervals used the Wald formula, which collapses to `[0, 0]` at 0% or 100% conversion (claiming certainty from e.g. 0/10 vs 0/10) and undercovers for rare events. They now use Newcombe's hybrid score interval.
- Fixed-horizon conversion p-values used the normal approximation even for sparse tables, so 0/50 vs 4/50 was called significant (p ≈ 0.04). When any expected cell count is below 5, Fisher's exact test is used instead (p ≈ 0.12), and the `sparse_conversions` risk flag is raised.

### Changed
- `duration --method bayesian` is about 25x faster: simulations are vectorised, and the earliest day reaching the assurance target is found by doubling then bisecting instead of scanning every day. A 1% MDE over 365 days went from 37 s to 1.5 s; results agree with the previous scan within simulation noise.

### Documentation
- README rewritten as a front page with a demo image rendered from a real run; reference material moved to `docs/` (inputs, methods, duration planning, agents).
- `tests/test_docs.py`, also run as a pre-commit hook, fails when a CLI command or option is undocumented, a documented example stops running, a link breaks, the install line does not match the release state, or the demo image is stale (`make docs`).
- Added `CONTRIBUTING.md`, issue and pull request templates, Dependabot for GitHub Actions and `CITATION.cff`.

## [0.5.0] - Unreleased

First published as pre-release `0.5.0a1` for early testing (`pip install --pre ablift`).

### Added
- MIT `LICENSE` and license metadata in the package.
- Release workflow that builds, smoke-tests and publishes to PyPI on a `v*` tag (trusted publishing).

### Changed
- Sequential testing now uses mSPRT with always-valid confidence intervals (replacing O'Brien-Fleming).
- Bonferroni correction across treatments in sequential mode.
- Sequential comparisons report an always-valid p-value, and `decision_confidence` reports `1 - p_value` on the same 0–1 scale across ship, rollback, and continue decisions.
- `ci_low`/`ci_high` are on the absolute-lift scale for both methods, with Bayesian `relative_ci_low`/`relative_ci_high`.
- Duration planning methods are now `sequential` (mSPRT sample size, default), `fixed` and `bayesian`, with Bonferroni correction.
- `duration` no longer prompts interactively.
- Duration CSV columns are validated, and `duration` rejects settings the chosen method does not use (e.g. `--alpha`/`--power` with `--method bayesian`) instead of silently ignoring them (including input-file columns unless `--method` overrides the file's `method`). The bundled `examples/duration_inputs.xlsx` uses Bayesian settings.
- CSV/XLSX columns are inferred by position, and `input_interpretation.column_roles` reports the mapping.
- JSON output includes `schema_version`.

### Fixed
- Aggregated ARPU CSV/XLSX inputs (`name`, `visitors`, `conversions`, `revenue_sum`, `revenue_sum_squares`) were silently analysed as conversion rate.
- Aggregated revenue-only input failed validation.
- Row-level ARPU crashed during analysis.
- `make demo` used the removed `--mapping` flag.
- Malformed input produced Python tracebacks instead of clean errors (including JSON arrays, unknown XLSX sheets and non-numeric cells, which now name the offending column).
- Sequential tests declared significance on 1-2 users when an arm had 0% or 100% conversion; the standard error now uses the Agresti-Caffo adjustment, and ARPU arms with fewer than 2 users report no evidence.
- Sequential results could emit `-Infinity` (invalid JSON) for intervals that cannot be estimated; these are now `null`.
- SRM p-value used a Wilson-Hilferty approximation (0.95 for a perfect split); it is now the exact chi-square tail.
- Aggregated tables with a repeated variant name were misread as row-level data; they are now rejected with a layout error.
- A control column with no `true` values was misread as a metric column; columns whose header mentions "control" are now always treated as the control flag.
- A control-flag column placed before the value columns gave a confusing numeric error, and between visitors and revenue columns was silently read as conversions; it is now rejected with a message saying the flag must be the last column.
- A numeric 0/1 metric column (e.g. a tiny `revenue_sum_squares`) could be mistaken for the control flag; numeric control flags now require a header mentioning "control".
- Row-level outcomes written as `1.0`/`0.0` were counted as failures; numeric tokens equal to 1 now count as successes.
- JSON conversion-rate input missing `conversions` silently defaulted to 0; it is now rejected (ARPU input may still omit it).
- Fractional counts (e.g. `n_variants` = 2.5 or `visitors` = 1000.5) were silently truncated; they are now rejected.
- Sequential `p_value` is now Bonferroni-adjusted, so `p_value <= alpha` exactly when `significant`.
- CSVs saved by Excel with a UTF-8 byte-order mark had a corrupted first header, and blank trailing rows in CSV/XLSX broke parsing.

### Removed
- `--mapping`, `--max-looks` and `--prompt-text` options.
- `analyze-file` and `example-duration-prompt` commands.
- `look_index`, `max_looks` and `information_fraction` inputs.
- `arpu_approximate`.

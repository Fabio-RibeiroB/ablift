# SRM and data-quality gates

Read this when `srm.passed` is `false`, a data-quality flag is in `risk_flags`, or you run an A/A check.

## Size and localise a failed SRM check

- Size: per arm, `srm.observed - srm.expected` (and its share of `expected`) says which arm lost or gained users; lead the report with it ("treatment is 4% short").
- Localise: rerun the full analysis with `--stratum-column` on platform, browser, country, app version or exposure day and read `stratified.strata[].srm`; a mismatch confined to one stratum points at the cause (`--validate-only` only raises `stratum_srm_detected`, without naming the stratum). Each stratum's `srm.passed` uses `p < 0.001 / S` for `S` strata, so compare `srm.p_value` across strata to localise. Every stratum uses the same expected split, so a stratum run at a different split fails and blocks; after a mid-test ramp check each day with `ablift srm` against the split live that day.
- Name the likely stage (Fabijan et al. 2019) and what to check there: **assignment** (bucketing bug, ramp that changed the split, users re-entering under a new id; `duplicate_units` / `cross_arm_units` point here), **execution** (one arm redirects, crashes or loads slower, so fewer of its users are logged), **log processing** (bot filtering, deduplication or late data hitting one arm), **analysis** (a filter or join on something the treatment affects, a wrong `--expected-split`), **interference** (overlapping experiments or variants).

## Flags on row-level data

- **Raw row-level exports:** add `unit=<user id column>` to `--columns` so duplicate users and users exposed to both arms raise `duplicate_units` / `cross_arm_units`; treat either as a data-quality gate, like SRM. `blank_unit_ids` means some rows had no unit id (blank, or `NULL`/`None`/`nan` text) and were not checked; report it, but it is not a gate. Ids are stripped, so a padded `a ` still matches `a`. `blank_outcomes` means rows with a blank outcome were skipped (counts per arm in `input_interpretation.blank_outcomes`); report it, and fill blanks with 0 before analysis only if a blank really means 0. When blank rates differ across arms (`p < 0.001` in `input_interpretation.blank_outcome_check`), `blank_outcome_imbalance` is raised and acts as a data-quality gate (gates `--recommend` to `investigate_data_quality` and fails `--aa`).
- `covariate_leakage_suspected` means a CUPED covariate copies the outcome column (`cuped.covariates_equal_to_outcome`) or the covariates explain at least 99% of the outcome's variance, as a value measured after assignment would: check that every `--covariate-column` predates assignment.

## A/A calibration

- On row-level pre-period data, add `--aa-resamples 1000` to measure the analysis's false-positive rate on that data (`aa_check.resampling`; an inflated rate adds `aa_resampling_failed`), e.g. before trusting a t-test on `heavy_tailed_revenue`.

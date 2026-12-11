---
name: ablift
description: Analyze A/B or A/B/n experiments and geo or switchback panels (difference-in-differences), check sample ratio mismatch (SRM), or plan test duration and power with the ablift CLI. Use when choosing a statistical method (sequential, group-sequential, fixed, Bayesian), running ablift on warehouse/CSV/JSON data, or turning ablift output into a ship/wait/rollback decision.
---

`ablift` is an analysis and planning CLI (no traffic allocation or live control loops). Read live CLI flags from `ablift <command> --help` and exact Draft 2020-12 contracts from `ablift schema --all`, and a starter input from `ablift example-input [analyze|duration|srm|did]`; follow this workflow for statistical judgement and sharp edges.

## Workflow

### 1. Check SRM, validate inputs, and run A/A checks first

Verify randomization health before trusting any lift estimate.

- Visitor counts only: run `ablift srm --visitors 50000,48500` (pass `--expected-split 90,10` for unequal allocations, or name both: `--visitors control=50000,v1=48500 --expected-split control=0.9,v1=0.1`).
- Pre-flight dry run: run `ablift analyze <file> --method <method> --validate-only` to validate inputs and surface SRM, CUPED, and ARPU tail diagnostics without running inference or mutating `--state` (matches `ablift schema validate-output`).
- Pre-period A/A test: run `ablift analyze <pre-period file> --method <method> --aa` only on data from before the change launched (or a true A/A split), never on the experiment's results, where a real effect fails it, to verify SRM, CUPED covariate balance, and null preservation across arms (`aa_check.passed`; failures add `aa_validation_failed` to `risk_flags` and still exit `0`).
- Full analysis: inspect `srm.passed` and top-level `risk_flags` in `ablift analyze` JSON first.
- **Gate:** if `srm.passed` is `false`, or `srm_detected`, `stratum_srm_detected`, `covariate_imbalance`, `covariate_leakage_suspected`, `duplicate_units`, `cross_arm_units`, `blank_outcome_imbalance` or `state_mismatch` appears in `risk_flags`, halt lift interpretation and report a data-quality investigation first (each gates `--recommend` to `investigate_data_quality`, and all except `state_mismatch` fail `--aa`).
- **On a failed SRM check, size and localise it before reporting:** size the shortfall per arm, localise it with `--stratum-column`, and name the stage that caused it, following [`references/srm-and-data-quality.md`](references/srm-and-data-quality.md). Recommend fixing the cause and re-running the SRM check; reweighting the counts keeps the bias.

### 2. Choose the statistical method

Always pass `--method`. If the look cadence is unknown, ask the user. When unsure, use `sequential`, which stays valid at any look cadence. Match `--method` to the look cadence and decision frame:

- `sequential` (mSPRT, always-valid): use for interim looks, daily monitoring, and any running experiment re-checked on cumulative data.
- `fixed` (z / Welch t / Fisher exact): use strictly for a single pre-committed final read after the planned sample size or runtime completes.
- `group-sequential` (Lan-DeMets alpha spending): use when the maximum duration is known and the looks are a few scheduled ones (weekly, say; at most 50, after which a look exits `1`). Plan with `ablift duration --method group-sequential --looks K`, then pass its `n_total` as `--max-n-total` and the same `--state` at every look; the test stops at the first look where `significant` turns true.
- `bayesian` (posterior sampling): use when decisions rest on probability to beat control, joint multi-arm `probability_best`, `expected_loss`, or ROPE probabilities; supports configurable conjugate priors (`--prior-beta`, `--prior-nig`).
- Looking at an experiment more than once (`--state`, `--look-id`, scheduled group-sequential looks, repeated Bayesian reads) or asked whether a lift is a novelty effect: read [`references/state-and-peeking.md`](references/state-and-peeking.md) before the second look or the novelty check.

For sizing (`ablift duration --method <sequential|fixed|bayesian|group-sequential>`) or power/MDE (`ablift power --method <fixed|sequential>`), match `--method` to the method you will analyze with. Read [`references/planning.md`](references/planning.md) before planning.

### 3. Prepare and map inputs

- **Wide warehouse / dbt / BI exports (CSV or XLSX):** pass `--columns role=header,...` so extra columns are ignored and column order does not matter:
  ```bash
  ablift analyze export.csv --method sequential \
    --columns variant=variant_name,visitors=exposed_users,conversions=converters,is_control=is_control
  ```
- **Real sufficient statistics only:** compute every count, sum, and sum of squares from raw data or the warehouse (`revenue_sum_squares` for aggregated ARPU; all five sufficient sums for aggregated ratios; `covariate_sums`/`covariate_gram`/`outcome_covariate_sums` for aggregated multivariate CUPED). When required moments are missing, request the row-level export or re-query the warehouse rather than estimating or fabricating summary numbers.
- **XLSX workbooks, piped stdin, CSV that will not parse, raw warehouse tables, or rejected ARPU sums:** read [`references/inputs.md`](references/inputs.md).
- **Row-level exports with a user id:** add `unit=<user id column>` to `--columns`; [`references/srm-and-data-quality.md`](references/srm-and-data-quality.md) explains the unit and blank-outcome flags it raises.
- **Revenue or ratio metrics, CUPED/CUPAC covariates, or cluster-randomized tests** (accounts, households or stores assigned whole): read [`references/metrics-and-cuped.md`](references/metrics-and-cuped.md).
- **Geo or switchback tests** (whole regions treated): read [`references/did.md`](references/did.md) and run `ablift did`.

### 4. Emit JSON for decisions, Markdown for humans

- Write structured JSON (`--output result.json` or stdout) for programmatic checks and pair it with `--report report.md` (or `--report - --output result.json`) for a human audit trail (PR comments, tickets, stakeholder summaries). `--text` prints only the Markdown report to stdout instead of JSON: use it when a human reads the output directly, never when you parse it.
- **Decide from the JSON fields:** inspect `srm.passed`, `guardrails_passed`, top-level `risk_flags`, and `comparisons` (plus `bayesian_arms` in Bayesian mode, `aa_check` under `--aa`, or `stratified` when `--stratum-column` / JSON `strata` is supplied — use `stratified.interactions` (flagged `subgroup_interaction_detected`) for subgroup differences rather than comparing per-stratum p-values directly; a contrast with a non-null `null_reason` was not tested because a stratum's effect variance is zero or not estimable, so read it as no evidence either way).
- Pass `--recommend` only when an automated verdict (`recommendation.action`) is wanted; otherwise `recommendation` is `null` by design so you evaluate against the user's own criteria.
- Quote `recommendation.evidence` by its `kind`: `probability_beats_control` is a posterior probability, and under the default flat prior it overstates how often the treatment truly wins when true lifts are small compared with the noise, so do not read a value just past the threshold as a near-certain win (`docs/methods.md`, "How often a reported probability wins"); `p_value`, `always_valid_p_value`, `repeated_p_value` and `srm_p_value` are p-values, never "confidence" or a chance the effect is real; `rule` has no value.
- Pass `--no-config` (`analyze`, `duration`, `power`) whenever you want a self-contained, reproducible run unaffected by any `./pyproject.toml` `[tool.ablift]` defaults, and check `config_source` (`analysis_settings.config_source` in `analyze`, top level in `duration` and `power`). A malformed `[tool.ablift]` (parse error, unknown key, wrongly typed value) exits `1` naming the file and key in all three.

## Sharp edges

- **Exit codes:** `1` is a value, data or state error; `2` is a command-line invocation error (flags, paths, or `analyze` with no method). A failed SRM or A/A check exits `0`.
- **Method-scoped flags exit 2 on mismatch:** a flag outside its method, or a combination ablift rejects, exits `2` with a message naming it. Read [`references/flag-combinations.md`](references/flag-combinations.md) instead of retrying variations.
- **Thresholds, guardrails and sparse data:** before reporting a passed guardrail, a ROPE or expected-loss verdict, or an interval under `sparse_conversions`, read [`references/metrics-and-cuped.md`](references/metrics-and-cuped.md).
- **Stdout report pairing:** `--report -` requires `--output FILE` (otherwise exit 2) so Markdown and JSON never collide on stdout; `--text` prints the report alone in place of the JSON.
- **Output paths must be distinct files:** an `--output`, `--report` or `--state` that is the input, another of those, or the `./pyproject.toml` being read exits 2 with nothing written. Name outputs differently from inputs.
- **Which arm is control:** without an `is_control` column, the variant named `control` is the control, otherwise the first row. If `control_inferred` is in `risk_flags`, the control was guessed from row order: confirm `control_variant` before reading any lift.
- **Zero control rate:** `relative_lift` and relative CIs are `null` when `control_rate == 0`; evaluate `absolute_lift` and `ci_low`/`ci_high`.
- **Unverified runtime:** run `ablift doctor --strict` once in CI or a fresh sandbox to verify the installation.

## References

Open a reference only when the run takes its branch.

- [`references/srm-and-data-quality.md`](references/srm-and-data-quality.md): sizing and localising a failed SRM check, row-level unit flags, covariate leakage, A/A resampling.
- [`references/state-and-peeking.md`](references/state-and-peeking.md): `--state` and `--look-id` for sequential, group-sequential and Bayesian looks, lock files, fixed-horizon peeking, first-exposure cohorts for novelty effects.
- [`references/planning.md`](references/planning.md): `duration` and `power` inputs, CUPED and cluster planning, Bayesian planning bounds.
- [`references/inputs.md`](references/inputs.md): XLSX sheets, stdin, CSV encoding, warehouse SQL rules, rejected ARPU sums.
- [`references/metrics-and-cuped.md`](references/metrics-and-cuped.md): CUPED/CUPAC, heavy tails, cluster-randomized tests, guardrails, ROPE, expected loss, sparse conversions.
- [`references/did.md`](references/did.md): geo and switchback panels with `ablift did`.
- [`references/flag-combinations.md`](references/flag-combinations.md): which flags each method accepts and which combinations exit `2`.

For flags and output contracts at your installed version, run `ablift <command> --help` and `ablift schema --all`. For derivations, SQL templates and full input tables, read the `docs/` folder of the ablift repository at the tag matching `ablift --version`.

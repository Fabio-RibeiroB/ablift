<img src="https://raw.githubusercontent.com/Fabio-RibeiroB/ablift/main/docs/logo.svg" alt="ablift logo" width="80" align="right">

# ablift

[![PyPI](https://img.shields.io/pypi/v/ablift?label=PyPI)](https://pypi.org/project/ablift/)
[![CI](https://github.com/Fabio-RibeiroB/ablift/actions/workflows/ci.yml/badge.svg)](https://github.com/Fabio-RibeiroB/ablift/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/ablift)](https://pypi.org/project/ablift/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Fabio-RibeiroB/ablift/blob/main/LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

**Rigorous A/B test statistics in one CLI, built for agents and pipelines. JSON in, JSON out.**

Analyze A/B and A/B/n experiments, catch broken randomization (SRM, covariate imbalance, duplicate units), reduce variance with CUPED/CUPAC, plan sample size and power, and run balanced-panel difference-in-differences (multi-region geo and multi-unit switchback designs) straight from CSV, XLSX, JSON, or stdin — without notebook glue or `scipy`/`statsmodels` at runtime.

Supports **sequential** (mSPRT), **group-sequential** (Lan-DeMets alpha spending), **fixed-horizon**, and **Bayesian** inference. Every command outputs structured JSON (and optional Markdown reports) with explicit interval levels and data-quality flags; automated ship/wait/rollback recommendations are off by default until you pass `--recommend`.

![ablift running a sequential A/B/n analysis with automatic SRM checks and planning sample size](https://raw.githubusercontent.com/Fabio-RibeiroB/ablift/main/docs/demo.svg)

> **Alpha.** The statistical implementations are cross-checked against `scipy`, `statsmodels`, and Monte Carlo simulations, but CLI flags and JSON output fields may still change before 1.0.

## Install

```bash
uv tool install ablift   # or: pip install ablift
```

Requires Python 3.11+. Runtime dependencies are `click`, `numpy`, and lazily imported `openpyxl`.

## Quickstart

Every command below works immediately after install with no local files required:

```bash
# Pipe a wide warehouse CSV and run an always-valid sequential test (safe to peek daily)
printf 'dt,arm,users,orders,is_control\n2026-11-28,control,30000,1200,true\n2026-11-28,new_checkout,30000,1410,false\n' \
  | ablift analyze - --method sequential --columns variant=arm,visitors=users,conversions=orders,is_control=is_control

# Pre-flight data quality: standalone SRM check, or validate an input without running inference
ablift srm --visitors 50000,48500
ablift example-input | ablift analyze - --method sequential --validate-only

# Plan how long a test needs to run, or check what lift a fixed sample size can detect
ablift duration --method sequential --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000
ablift power --method fixed --baseline-rate 0.04 --n-per-variant 30000

# Write structured JSON for a pipeline and a Markdown summary for humans in one run
ablift example-input | ablift analyze - --method sequential --output checkout.json --report checkout.md

# Run a Bayesian analysis explicitly (probability to beat control, expected loss, probability_best)
ablift example-input | ablift analyze - --method bayesian
```

Pass a CSV, XLSX, or JSON file path in place of `-`, or use `--report - --output checkout.json` to print the Markdown report to stdout while writing JSON to a file.

## Choosing a method

You choose `--method` explicitly; each method sets what intervals and evidence mean. When unsure, start with `sequential`, which stays valid at any look cadence.

| Method (`--method`) | When to use it | Primary statistics | Metrics |
|---|---|---|---|
| `sequential` | Interim looks or daily monitoring on cumulative data ([`--state`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md#sequential-looks---state)) | mSPRT e-values, always-valid p-values & CIs | Conversion, ARPU, Ratio |
| `group-sequential` | A few scheduled looks (e.g. weekly) with a planned cap ([how](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md#group-sequential-tests)) | Lan-DeMets O'Brien-Fleming or Pocock boundaries, repeated CIs | Conversion, ARPU, Ratio |
| `fixed` | Single pre-committed read at the planned end | Two-proportion z / Fisher exact, Welch t, order-statistic quantiles | Conversion, ARPU, Ratio, Quantile |
| `bayesian` | Posterior probabilities, expected loss, joint `probability_best`, ROPE | Beta-Binomial / Normal-Inverse-Gamma posteriors & credible intervals | Conversion, ARPU, Ratio |

### What else is built in

- **Automatic data-quality gates:** Every analysis checks sample ratio mismatch (including unequal splits via `--expected-split` and standalone `ablift srm`), pre-experiment covariate balance and post-assignment leakage, duplicate or cross-arm unit IDs, and pre-period A/A calibration (`--aa`, `--aa-resamples`). Data-integrity flags populate top-level `risk_flags` and block opt-in recommendations.
- **Multi-variant, stratified, and multi-metric analysis:** Multiple-comparison corrections (`bonferroni`, `holm`, `bh`, `ebh`), per-stratum SRM with Cochran's Q and pairwise interaction contrasts (`--stratum-column`; [details](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md#stratified-analysis-and-interaction-tests)), secondary metrics with optional FDR control, and statistical guardrails with opt-in non-inferiority testing ([details](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md#statistical-guardrails)).
- **CUPED & CUPAC variance reduction:** Univariate or multivariate CUPED with per-arm slopes (Lin 2013), optional K-fold cross-fitting (`--cuped-folds`), missing-value indicators (`--cuped-missing indicator`), or external ML baseline predictions passed as a covariate column — with no ML dependencies ([details](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md#cuped-and-cupac-variance-reduction)).
- **Heavy tails, ratios, clusters, and quantiles:** Pooled winsorization (`--winsorize`, `--winsorize-covariates`) and bootstrap intervals for skewed revenue, ratio metrics with component-level lifts and cluster-robust standard errors, and quantile metrics such as p95 latency under `--method fixed` ([details](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md#quantile-metrics)).
- **Experiment planning:** `ablift duration` and `ablift power` size conversion and ARPU tests for equal or unequal traffic splits, expected CUPED variance reduction (`--cuped-r-squared`), and cluster design effects (`--icc`, `--cluster-size`), rounding schedules up to whole weeks ([details](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/duration.md)).
- **Balanced-panel difference-in-differences (`ablift did`):** Two-way fixed effects for multi-region geo and multi-unit switchback designs (at least 4 units, 2 treated and 2 untreated), with CR2 cluster-robust standard errors, Bell-McCaffrey degrees of freedom, pre-trend checks, and leave-one-unit-out refits ([details](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md#difference-in-differences-for-geo-and-switchback-panels)).
- **Zero-glue I/O:** Reads JSON, CSV, XLSX, or stdin (`-`); selects columns by header from wide warehouse exports (`--columns`); writes JSON, Markdown reports, and `--state` files atomically.

## For AI agents and pipelines

`ablift` is designed to be called directly by coding agents, workflow orchestrators, and CI jobs without scraping formatted text:

- **Strict JSON contracts:** `ablift schema <name>` (or `ablift schema --all`) prints Draft 2020-12 JSON Schemas for every input, output, and `--state` file.
- **Safe dry runs and isolation:** `--validate-only` checks schemas, SRM, CUPED balance, and revenue tails without running inference or mutating `--state`; `--no-config` ignores any local `[tool.ablift]` settings for reproducible runs.
- **Deterministic exit codes:** `0` valid run (even when SRM or A/A flags fire — always inspect `srm.passed` and `risk_flags`), `1` data, value, or state error, `2` CLI invocation error ([exit codes](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/agents.md#exit-codes)).
- **Opt-in recommendations:** `recommendation` is `null` by default so your agent evaluates lifts, intervals, and `risk_flags` against its own criteria; pass `--recommend` (optionally with `--rope` / `--relative-rope`) when a rule-based verdict is wanted.

### Give it to your agent

Point Claude Code, Codex, or Cursor at [`skills/ablift/SKILL.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/skills/ablift/SKILL.md) — a concise operational guide covering method choice, SRM diagnosis, `--columns` mapping, and sharp edges:

```bash
# Claude Code (use ~/.claude/skills/ablift for all projects)
mkdir -p .claude/skills/ablift
curl -fsSL https://raw.githubusercontent.com/Fabio-RibeiroB/ablift/main/skills/ablift/SKILL.md \
  -o .claude/skills/ablift/SKILL.md

# Codex / Cursor (use ~/.agents/skills/ablift for all projects)
mkdir -p .agents/skills/ablift
curl -fsSL https://raw.githubusercontent.com/Fabio-RibeiroB/ablift/main/skills/ablift/SKILL.md \
  -o .agents/skills/ablift/SKILL.md
```

See [Agents and automation](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/agents.md) for the full output contract and [End-to-end pipeline example](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/pipeline-example.md) for a dbt + S3 + LangGraph workflow.

## How the math is verified

`ablift` keeps `scipy`, `statsmodels`, and `hypothesis` out of its runtime dependencies so CLI startup stays fast and installs stay minimal — and runs all three in CI on every commit to verify its own implementations:

- **Reference-library cross-checks:** Distribution functions, Welch's t-test, Fisher's exact test, Koopman / Miettinen-Nurminen risk-ratio score intervals, Fieller relative-lift intervals, multiple-comparison corrections, cluster-robust SEs, and two-way fixed-effects CR2 DiD are checked directly against `scipy`, `statsmodels`, and numerical quadrature in [`tests/test_stats_reference.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_stats_reference.py), [`tests/test_fixed_horizon.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_fixed_horizon.py), [`tests/test_relative_intervals.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_relative_intervals.py), [`tests/test_guardrail_tests.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_guardrail_tests.py), [`tests/test_cluster_randomized.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_cluster_randomized.py), and [`tests/test_did.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_did.py).
- **Monte Carlo calibration and coverage simulations:** The `-m slow` CI suite checks Type-I error control and interval coverage under sequential peeking, group-sequential boundaries, quantile metrics, unequal-split CUPED, guardrails, and A/A resampling in [`tests/test_sequential_tau.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_sequential_tau.py), [`tests/test_group_sequential.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_group_sequential.py), [`tests/test_quantile_metrics.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_quantile_metrics.py), [`tests/test_cuped_unequal_split.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_cuped_unequal_split.py), and [`tests/test_aa_resampling.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_aa_resampling.py).
- **Property-based and scale-invariance tests:** Hypothesis invariants ([`tests/test_properties.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_properties.py)) and unit-rescaling tests ([`tests/test_scale_invariance.py`](https://github.com/Fabio-RibeiroB/ablift/blob/main/tests/test_scale_invariance.py)) check bounds, monotonicity, and invariance across extreme scales.
- **Published methodology:** Every estimator, assumption, edge case, and paper citation (Johari et al. 2017, Lan & DeMets 1983, Deng et al. 2013, Lin 2013, Tang et al. 2020, Wang & Ramdas 2022, Fieller 1954, Koopman 1984, Pustejovsky & Tipton 2018, Fabijan et al. 2019) is documented in [`docs/methods.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md).

## Commands

| Command | What it does |
|---|---|
| `ablift analyze` | Analyze an experiment from JSON, CSV, XLSX, or stdin |
| `ablift duration` | Estimate required sample size and whole-week runtime |
| `ablift power` | Compute achieved power or minimum detectable effect for a given sample size |
| `ablift did` | Balanced-panel difference-in-differences for multi-region geo and multi-unit switchback designs |
| `ablift srm` | Check visitor counts for a sample ratio mismatch without a full analysis |
| `ablift schema` | Print Draft 2020-12 JSON Schemas for inputs, outputs, and state files |
| `ablift example-input` | Print a starter JSON experiment payload |
| `ablift doctor` | Verify the environment as JSON (`--strict` fails CI on problems, `--text` for humans) |

Run `ablift <command> --help` for all options.

## Documentation

- [Inputs](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/inputs.md): choosing a metric, JSON contract, CSV/XLSX layouts, `--columns` header mapping, stdin, and `pyproject.toml` defaults
- [Reference SQL](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/sql.md): portable ANSI SQL for turning raw exposure and event tables into aggregated CSV or CUPED JSON
- [Statistical methods](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md): estimators, intervals, multiple comparisons, guardrails, CUPED/CUPAC, stratification, quantiles, and DiD
- [Duration and power](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/duration.md): sample size, whole-week schedules, power, MDE, clustering, and parameter bounds
- [Agents and automation](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/agents.md): schemas, agent playbook, exit codes, and every output field and risk flag
- [Agent skill (`SKILL.md`)](https://github.com/Fabio-RibeiroB/ablift/blob/main/skills/ablift/SKILL.md): concise operational skill for AI coding agents
- [End-to-end pipeline example](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/pipeline-example.md): dbt model to S3 CSV, LangGraph workflow with SRM checks, sequential `--state`, reports, and human approval
- [Changelog](https://github.com/Fabio-RibeiroB/ablift/blob/main/CHANGELOG.md)

## Limitations

- `recommendation` is `null` by default across all methods until opted in via `--recommend` or `decision_policy.enabled = true`. Its `evidence` object names the statistic behind the action (`probability_beats_control`, `p_value`, `always_valid_p_value`, `repeated_p_value`, `srm_p_value`, or `rule`); only the Bayesian probability reads as a chance the treatment is better.
- Bayesian results are Monte Carlo estimates. `--samples` must be at least 1,000, but results near a `--recommend` threshold can still flip between seeds: keep the default 50,000 draws or more ([details](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md)).
- `ablift analyze` inputs are snapshots without a time dimension (novelty effects and time trends are not modeled). For repeated looks over cumulative snapshots, use `--method sequential --state` or `--method group-sequential --state`; `--method bayesian --state` only records each look and adds `bayesian_repeated_looks` from look 2 onward. Only `ablift did` reads a time panel, and it requires a balanced panel with at least 2 treated and 2 untreated units (no single-treated-unit synthetic control, carryover modeling, or staggered rollouts).
- Aggregated ARPU inputs cannot be winsorized after aggregation (only a CV-based `heavy_tailed_revenue` warning is emitted); pass row-level revenue with `--winsorize Q` (and optionally `--bootstrap-samples N`) when outliers dominate. Check calibration on pre-period rows with `ablift analyze <pre-period rows> --aa --aa-resamples 1000` ([details](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md#repeated-aa-resampling---aa-resamples-n)).
- Aggregated ARPU sums lose a spread that is tiny next to the values (for example revenue near `1e7` varying by about `1`, or one nonzero price for every user in both arms), and `analyze` rejects them when that could matter: pass row-level data or subtract a constant before aggregating. Separately, the default Bayesian ARPU prior centers on 0, which pulls results on revenue far from zero toward no difference ([#281](https://github.com/Fabio-RibeiroB/ablift/issues/281); [details](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md)).
- CUPED variance reduction supports `conversion_rate` and `arpu` primary metrics (not `ratio` or `quantile`).
- Quantile metrics run under `--method fixed` only and require one value per randomization unit (multiple rows per user are not yet corrected for clustering).

## Development

```bash
uv sync                  # install runtime, test, and lint dependencies
uv run pytest -n auto    # full test suite in parallel, including docs checks
make lint                # ruff and ty
make demo                # run every bundled example into examples/out/
make docs                # re-render docs/demo.svg after changing CLI output
```

See [CONTRIBUTING.md](https://github.com/Fabio-RibeiroB/ablift/blob/main/CONTRIBUTING.md) for how changes are checked and released.

## License

MIT. See [LICENSE](https://github.com/Fabio-RibeiroB/ablift/blob/main/LICENSE).

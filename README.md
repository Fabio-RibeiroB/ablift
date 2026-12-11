<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ablift/ablift/main/docs/banner-dark.svg">
    <img src="https://raw.githubusercontent.com/ablift/ablift/main/docs/banner-light.svg" alt="ablift: A/B test statistics in one CLI, built for agents and pipelines. Install with uv tool install ablift" width="440">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/ablift/"><img src="https://img.shields.io/pypi/v/ablift?label=PyPI" alt="PyPI"></a>
  <a href="https://github.com/ablift/ablift/actions/workflows/ci.yml"><img src="https://github.com/ablift/ablift/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/ablift/"><img src="https://img.shields.io/pypi/pyversions/ablift" alt="Python"></a>
  <a href="https://github.com/ablift/ablift/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://github.com/astral-sh/uv"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" alt="uv"></a>
</p>

**Rigorous A/B test statistics in one CLI, built for agents and pipelines. JSON in, JSON out.**

Analyze A/B/n experiments (sequential mSPRT, group-sequential, fixed-horizon, Bayesian), catch broken randomization, apply CUPED/CUPAC, plan sample size and power, and run balanced-panel difference-in-differences (multi-region geo and multi-unit switchback designs) from CSV, XLSX, JSON, or stdin with no notebook glue and no `scipy`/`statsmodels` at runtime. Recommendations are opt-in (`--recommend`).

```bash
ablift analyze examples/checkout_test.csv --method sequential
```

```json
{
  "srm": {"passed": true},
  "risk_flags": [],
  "comparisons": [
    {
      "treatment": "new_checkout",
      "relative_lift": 0.175,
      "relative_ci_low": 0.036,
      "relative_ci_high": 0.335,
      "significant": true
    },
    {
      "treatment": "express_pay",
      "relative_lift": 0.042,
      "relative_ci_low": -0.086,
      "relative_ci_high": 0.188,
      "significant": false
    }
  ]
}
```

*Output trimmed to key fields and rounded to 3 decimal places.*

> Statistics are verified against reference libraries and simulations. From 1.0, flags, JSON fields and exit codes change only in a major release; see [Stability](https://github.com/ablift/ablift/blob/main/docs/stability.md).

## Install

```bash
uv tool install ablift   # or: pip install ablift
```

Python 3.11+. Runtime deps: `click`, `numpy`, and lazy `openpyxl`.

## Quickstart

```bash
# Wide CSV export with sequential testing (safe to peek daily)
printf 'dt,arm,users,orders,is_control\n2026-11-28,control,30000,1200,true\n2026-11-28,new_checkout,30000,1410,false\n' \
  | ablift analyze - --method sequential --columns variant=arm,visitors=users,conversions=orders,is_control=is_control

# Standalone SRM check
ablift srm --visitors 50000,48500

# Sample size and whole-week duration
ablift duration --method sequential --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000

# JSON + Markdown report (Bayesian)
ablift example-input | ablift analyze - --method bayesian --output checkout.json --report checkout.md

# Human-readable Markdown report on stdout
ablift analyze examples/checkout_test.csv --method sequential --text
```

## Choosing a method

Pick by how you'll look at results: continuously, at a few planned points, once, or as posterior probabilities.

| Method (`--method`) | Look cadence | Primary statistics | Metrics |
|---|---|---|---|
| `sequential` | Continuously on cumulative data ([`--state`](https://github.com/ablift/ablift/blob/main/docs/methods.md#sequential-looks---state)) | mSPRT e-values, always-valid p-values & CIs | Conversion, ARPU, Ratio |
| `group-sequential` | Few planned looks; ~3% larger max sample than `fixed` with the default O'Brien-Fleming boundary ([how](https://github.com/ablift/ablift/blob/main/docs/methods.md#group-sequential-tests)) | Lan-DeMets boundaries, repeated CIs | Conversion, ARPU, Ratio |
| `fixed` | Single pre-committed read at planned end | z / Fisher exact, Welch t, quantiles | Conversion, ARPU, Ratio, Quantile |
| `bayesian` | Planned read; repeated looks are flagged (`bayesian_repeated_looks`) | Posterior probabilities, expected loss, `probability_best`, ROPE, credible intervals | Conversion, ARPU, Ratio |

### What else is built in

- **Data-quality gates:** SRM, covariate balance/leakage, duplicate units, differential blank outcomes, looks forced past a `--state` mismatch, and A/A checks in `risk_flags` ([details](https://github.com/ablift/ablift/blob/main/docs/agents.md)).
- **Multi-variant & stratified:** Multiple comparisons, interaction tests, secondary metrics, and non-inferiority guardrails ([details](https://github.com/ablift/ablift/blob/main/docs/methods.md#multiple-comparisons)).
- **Non-inferiority on the primary metric:** `--method fixed --non-inferiority-margin 0.02` tests, one-sided, that a treatment is no more than 2% worse than control, and `--recommend` ships the non-inferior arm citing the deciding bound ([details](https://github.com/ablift/ablift/blob/main/docs/methods.md#non-inferiority-margin)).
- **Variance reduction:** Univariate and multivariate CUPED/CUPAC with cross-fitting and external ML predictions ([details](https://github.com/ablift/ablift/blob/main/docs/methods.md#cuped-and-cupac-variance-reduction)).
- **Messy metrics & clusters:** Winsorization, bootstrap intervals, ratio components, cluster-robust SEs, and quantiles ([details](https://github.com/ablift/ablift/blob/main/docs/methods.md#cluster-randomized-tests)).
- **Planning:** Sample size, whole-week schedules, power, and MDE with unequal splits, CUPED, and clusters ([details](https://github.com/ablift/ablift/blob/main/docs/duration.md)).
- **Difference-in-differences (`ablift did`):** Balanced-panel geo and switchback designs with CR2 SEs, pre-trend checks, and leave-one-out refits ([details](https://github.com/ablift/ablift/blob/main/docs/methods.md#difference-in-differences-for-geo-and-switchback-panels)).

## For AI agents and pipelines

- **Schemas:** `ablift schema --all` prints Draft 2020-12 JSON Schemas for all inputs, outputs, and state files.
- **Dry runs & isolation:** `--validate-only` checks inputs and SRM without inference; `--no-config` ignores `[tool.ablift]`.
- **Exit codes:** `0` valid run (check `srm.passed` and `risk_flags`), `1` invalid input, settings or state, or an output that cannot be written, `2` invalid invocation or conflicting flags ([details](https://github.com/ablift/ablift/blob/main/docs/agents.md#exit-codes)).
- **Opt-in verdicts:** `recommendation` is `null` by default; pass `--recommend` for rule-based actions.

### Give it to your agent

Install the [`skills/ablift/`](https://github.com/ablift/ablift/tree/main/skills/ablift) folder (`SKILL.md` plus the `references/` it loads on demand) for [Claude Code](https://code.claude.com/docs/en/skills), [Codex](https://developers.openai.com/codex/skills), or [Cursor](https://cursor.com/docs/context/skills) (Cursor reads `.agents/skills/` and `.cursor/skills/`):

```bash
# Claude Code: .claude/skills/ablift (or ~/.claude/skills/ablift)
# Codex / Cursor: .agents/skills/ablift (or ~/.agents/skills/ablift)
dest=.claude/skills/ablift
for f in SKILL.md references/did.md references/flag-combinations.md references/inputs.md \
  references/metrics-and-cuped.md references/planning.md references/srm-and-data-quality.md \
  references/state-and-peeking.md; do
  curl -fsSL --create-dirs -o "$dest/$f" \
    "https://raw.githubusercontent.com/ablift/ablift/main/skills/ablift/$f"
done
```

## How the math is verified

Runtime stays lean (`click` + `numpy`), while CI cross-checks estimators against `scipy` and `statsmodels` ([`test_stats_reference.py`](https://github.com/ablift/ablift/blob/main/tests/test_stats_reference.py), [`test_fixed_horizon.py`](https://github.com/ablift/ablift/blob/main/tests/test_fixed_horizon.py), [`test_did.py`](https://github.com/ablift/ablift/blob/main/tests/test_did.py)), calibrates Type-I error and coverage via Monte Carlo ([`test_sequential_tau.py`](https://github.com/ablift/ablift/blob/main/tests/test_sequential_tau.py), [`test_group_sequential.py`](https://github.com/ablift/ablift/blob/main/tests/test_group_sequential.py), [`test_quantile_metrics.py`](https://github.com/ablift/ablift/blob/main/tests/test_quantile_metrics.py)), and runs property-based tests ([`test_properties.py`](https://github.com/ablift/ablift/blob/main/tests/test_properties.py), [`test_scale_invariance.py`](https://github.com/ablift/ablift/blob/main/tests/test_scale_invariance.py)). Full derivations and citations are in [`docs/methods.md`](https://github.com/ablift/ablift/blob/main/docs/methods.md). [`docs/validation.md`](https://github.com/ablift/ablift/blob/main/docs/validation.md) publishes the simulated false-positive rate and interval coverage of each method, including what checking a `fixed` test at every look does to them.

## Commands

| Command | Purpose |
|---|---|
| `ablift analyze` | Analyze JSON, CSV, XLSX, or stdin |
| `ablift duration` | Estimate sample size and whole-week runtime |
| `ablift power` | Compute power or minimum detectable effect |
| `ablift did` | Balanced-panel DiD for geo and switchback designs |
| `ablift srm` | Check visitor counts for SRM |
| `ablift schema` | Print Draft 2020-12 JSON Schemas |
| `ablift example-input` | Print a starter input for `analyze` (default), `duration`, `srm`, or `did` |
| `ablift doctor` | Verify the installation (`--strict`, `--text`) |

## Documentation

- [Inputs](https://github.com/ablift/ablift/blob/main/docs/inputs.md): metric models, formats, `--columns`, and config
- [Reference SQL](https://github.com/ablift/ablift/blob/main/docs/sql.md): ANSI SQL for aggregated CSV and CUPED JSON
- [Statistical methods](https://github.com/ablift/ablift/blob/main/docs/methods.md): estimators, guardrails, CUPED, and DiD
- [Duration and power](https://github.com/ablift/ablift/blob/main/docs/duration.md): sample size, schedules, power, MDE, and bounds
- [Agents and automation](https://github.com/ablift/ablift/blob/main/docs/agents.md): schemas, playbook, exit codes, and output contract
- [Stability](https://github.com/ablift/ablift/blob/main/docs/stability.md): what 1.x keeps stable and what waits for 2.0
- [Agent skill (`SKILL.md`)](https://github.com/ablift/ablift/blob/main/skills/ablift/SKILL.md): operational guide for AI agents
- [End-to-end pipeline example](https://github.com/ablift/ablift/blob/main/docs/pipeline-example.md): dbt, S3, LangGraph, and `--state`
- [Changelog](https://github.com/ablift/ablift/blob/main/CHANGELOG.md)

## Limitations

- `ablift analyze` takes snapshots without a time dimension; use `--state` for repeated looks or `ablift did` for a time panel.
- `ablift did` requires a balanced panel with at least 2 treated and 2 untreated units (no synthetic control, carryover, or staggered rollouts).
- CUPED supports `conversion_rate` and `arpu` primary metrics (not `ratio` or `quantile`).
- Quantile metrics run under `--method fixed` only and require one value per randomization unit.

## Development

```bash
uv sync && uv run pytest -n auto && make lint && make demo
```

See [CONTRIBUTING.md](https://github.com/ablift/ablift/blob/main/CONTRIBUTING.md) and [LICENSE](https://github.com/ablift/ablift/blob/main/LICENSE) (MIT).

# Duration and power

`ablift duration` estimates how many visitors, and how many days, a test needs before it can reach a decision. [`ablift power`](#power-and-minimum-detectable-effect) answers the reverse questions for a sample size you already have.

```bash
# Sequential conversion rate: mSPRT sample size
ablift duration --method sequential --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --n-variants 3

# Classic fixed-horizon (only valid if you look once, at the end)
ablift duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --n-variants 3

# Group-sequential: four planned looks; the maximum sample size, about 2% above fixed-horizon
ablift duration --method group-sequential --looks 4 --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000
ablift duration --method group-sequential --spending pocock --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000

# CUPED-adjusted planning: expected R^2 = 0.30 cuts variance and required traffic by ~30%
ablift duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --cuped-r-squared 0.3

# Cluster-randomized: whole accounts of ~25 users are assigned, intraclass correlation 0.02
ablift duration --method fixed --baseline-rate 0.04 --relative-mde 0.1 --daily-traffic 50000 --icc 0.02 --cluster-size 25

# Unequal traffic splits (e.g. 90/10 canary ramp or 80/10/10 holdout; control first)
ablift duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --expected-split 0.9,0.1
ablift duration --method sequential --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --n-variants 3 --expected-split 80,10,10

# Bayesian assurance (simulation-based)
ablift duration --method bayesian --baseline-rate 0.04 --relative-mde 0.08 --daily-traffic 60000 --max-days 60

# ARPU duration planning (pass --baseline-sd or --baseline-cv)
ablift duration --metric arpu --method sequential --baseline-mean 12.5 --baseline-sd 25.0 --relative-mde 0.05 --daily-traffic 50000
ablift duration --metric arpu --method fixed --baseline-mean 12.5 --baseline-cv 2.0 --relative-mde 0.05 --daily-traffic 50000
ablift duration --metric arpu --method bayesian --baseline-mean 12.5 --baseline-sd 25.0 --relative-mde 0.1 --daily-traffic 50000 --max-expected-loss 0.05
# Same rule, scale-free: expected loss up to 1% of the baseline mean ($0.125 here)
ablift duration --metric arpu --method bayesian --baseline-mean 12.5 --baseline-sd 25.0 --relative-mde 0.1 --daily-traffic 50000 --max-relative-expected-loss 0.01

# Absolute MDE: +0.2 pp conversion, or a difference in means for a metric whose baseline is 0
ablift duration --method fixed --baseline-rate 0.04 --absolute-mde 0.002 --daily-traffic 50000
ablift duration --metric arpu --method fixed --baseline-mean 0 --baseline-sd 5 --absolute-mde 0.25 --daily-traffic 1000

# From a CSV/XLSX/JSON file or stdin (the file's `method` field counts; --method overrides it)
ablift duration examples/duration_inputs.csv
ablift duration examples/duration_inputs.xlsx --sheet Sheet1
ablift duration examples/duration_arpu.csv
echo '{"method": "sequential", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}' | ablift duration -
cat examples/duration_inputs.csv | ablift duration - --input-format csv
```

Methods (there is no default: pass `--method` or a `method` input field, otherwise it is a usage error, exit code 2):
- `sequential`: smallest sample size at which the always-valid mSPRT test reaches the target power for every treatment arm. This is a conservative upper bound, since the test may stop earlier if the true effect exceeds the MDE. Diagnostics include `fixed_horizon_n_per_variant` and `sequential_inflation` (typically about 2x).
- `fixed`: classic fixed-horizon sample size (two-proportion z test for `conversion_rate`, two-sample z test for `arpu`). Only valid if you analyze once.
- `group-sequential`: the maximum sample size of a group-sequential test with `--looks` equally spaced looks (default 5) and a `--spending` function (`obrien-fleming`, the default, or `pocock`): solved for the power of the statistic `analyze` uses. For `arpu` that is the fixed-horizon size times the inflation factor `R` of Jennison & Turnbull (2000, chapter 2), the ratio of the squared drifts at which the boundaries and a single look reach the target power. For `conversion_rate` the analysis standard error is the larger of the pooled null and the unpooled one, so the size is solved for that statistic directly (as the `sequential` plan is): with a skewed split or a large lift, the two-proportion plan scaled by `R` would fall short of the power asked for. Pass the plan's `n_total` to `analyze --method group-sequential --max-n-total`. Diagnostics include `fixed_horizon_n_per_variant`, `fixed_horizon_n_total`, `group_sequential_inflation` (`n_total` over the fixed-horizon `n_total`: 1.025 for five O'Brien-Fleming looks, 1.21 for Pocock, at `alpha` 0.05 and 80% power with an equal split), the `critical_values` of the equally spaced looks, and `expected_n_total_at_mde`, the visitors used on average when the true effect is the MDE, since the test stops at the first crossing. See [Group-sequential tests](methods.md#group-sequential-tests).
- `bayesian`: simulation-based assurance, the probability of reaching the Bayesian decision thresholds within `--max-days`. Simulations are vectorised and the earliest qualifying day is found by doubling then bisecting, so a plan takes from under a second to about 15 seconds even over a 365-day horizon; see [Monte Carlo error](#monte-carlo-error-of-bayesian-assurance) (Beta-Binomial for unadjusted `conversion_rate`, Normal-Inverse-Gamma for `arpu` and for `conversion_rate` when `--cuped-r-squared > 0` or the plan is [cluster-randomized](#cluster-randomized-plans)).

`sequential`, `fixed` and `group-sequential` apply a Bonferroni correction across `n_variants - 1` comparisons.

Inputs:
- `--metric` chooses `conversion_rate` (default) or `arpu`.
- For `conversion_rate`: `--baseline-rate`, `--relative-mde` or `--absolute-mde`, and `--daily-traffic` are required. The planned treatment rate `baseline_rate * (1 + relative_mde)` (or `baseline_rate + absolute_mde`) must stay inside `(0, 1)`; a lift past either end is an error rather than being clamped (the same rule applies to `ablift power`).
- For `arpu`: `--baseline-mean`, either `--baseline-sd` or `--baseline-cv` (`sd = |mean| * cv`, not both), `--relative-mde` or `--absolute-mde`, and `--daily-traffic` are required.
- The effect size is either `--relative-mde` (a fraction of the baseline, e.g. `0.05` for +5%) or `--absolute-mde` (in metric units: a rate difference for `conversion_rate`, so `0.002` is +0.2 pp, or a difference in means for `arpu`), exactly one of them. The sample size depends only on the absolute difference and the standard deviation, so `--absolute-mde` also plans a metric whose baseline is 0 or signed (net revenue change, margin): `--baseline-mean 0` is accepted with `--absolute-mde` and `--baseline-sd` (`--baseline-cv` needs a non-zero mean). At a zero baseline, `assumptions.relative_mde` is `null`; `--method sequential` needs an explicit `--sequential-tau` in metric units, because the default (10% of the average mean) has no scale there, so pass the same value to `analyze`; and `--max-relative-expected-loss` is rejected in favour of `--max-expected-loss`. An `absolute_mde` from `--input` is dropped when `--metric` overrides the file's metric, since its units belong to that metric.
- Required assumptions can come from flags or `--input`. The command never prompts; missing values are a usage error (exit code 2).
- `--method` is required, as a flag or a `method` field in `--input`. Use `sequential` if you will check results as they come in, `fixed` for a single planned look, `group-sequential` for a few planned looks, `bayesian` to plan a Bayesian analysis. Pick the method you will analyze with, since `analyze` needs the same `--method`.
- Optional: `--n-variants` (default 2, including control), `--expected-split` (comma-separated positive weights in variant order, control first, e.g. `0.9,0.1` or `80,10,10`; must have length `n_variants` and are normalized to sum to 1), `--cuped-r-squared` (expected CUPED/CUPAC variance-reduction $R^2 \in [0, 1)$, default `0.0`; scales outcome variance by $(1 - R^2)$ across all methods and metrics, and can also be defaulted via `cuped_r_squared` in `[tool.ablift]`), `--icc`, `--cluster-size` and `--cluster-size-cv` (see [Cluster-randomized plans](#cluster-randomized-plans)), `--alpha` (0.05), `--power` (0.8), `--sequential-tau` (defaults to 10% of the average planned rate or mean, i.e. of the baseline and the baseline with the MDE applied, the same rule `analyze` uses), `--looks` (5, from 1 to 50) and `--spending` (`obrien-fleming`), `--prob-threshold`, `--max-expected-loss` (default `0.001`, in metric units) or `--max-relative-expected-loss` (a fraction of `|baseline_rate|` or `|baseline_mean|`, not both; see [Expected-loss thresholds](methods.md#expected-loss-thresholds)), `--assurance-target`, `--max-days`, `--input-format {json,csv}`, `--output`, `--no-config` (ignore `[tool.ablift]` in `./pyproject.toml`; without it, a malformed config there exits `1`, see [Reusable project config](inputs.md#reusable-project-config)).
- With `--expected-split`, `n_by_variant` is the smallest total whose split (the same split `power` uses for `--n-total`) gives every arm its required share, so feeding `n_total` back into `power` reproduces it. With three or more arms and one arm getting less than about 1 in 300,000 visitors, the search stops early and the total, while still enough for every arm, can exceed the smallest.
- `--input` takes a CSV/XLSX/JSON file or `-` for stdin with **named** fields/columns: `metric`, `method`, `baseline_rate`, `baseline_mean`, `baseline_sd`, `baseline_cv`, `relative_mde` or `absolute_mde`, `daily_traffic`, `n_variants`, `expected_split` (JSON array of positive numbers like `[0.9, 0.1]` or comma-separated string like `"0.9,0.1"` in CSV/XLSX), `cuped_r_squared`, `icc`, `cluster_size`, `cluster_size_cv`, `alpha`, `power`, `sequential_tau`, `looks`, `spending`, `prob_threshold`, `max_expected_loss`, `max_relative_expected_loss`, `assurance_target`, `max_days`. An XLSX workbook with more than one sheet holding data needs `--sheet`, as in `analyze` (see [CSV/XLSX input](inputs.md#csvxlsx-input)). Unknown columns or fields are an error. An input holds one scenario: a single JSON object, or exactly one CSV/XLSX data row under the header (blank rows are ignored). Several data rows, or a JSON array of several entries, exit 1 with an error naming the count; run `ablift duration` once per scenario. CLI flags override input values (which override `[tool.ablift]` `cuped_r_squared`); either expected-loss flag replaces both expected-loss fields from the file, either MDE flag replaces both MDE fields, and a file setting both of a pair is a usage error.
- Settings the chosen metric or method does not use are a usage error rather than being silently ignored: `--baseline-rate` is rejected for `arpu`; `--baseline-mean`, `--baseline-sd`, and `--baseline-cv` are rejected for `conversion_rate`; `--alpha`, `--power` and `--sequential-tau` do not apply to `bayesian`; `--prob-threshold`, `--max-expected-loss`, `--max-relative-expected-loss`, `--assurance-target` and `--max-days` apply only to `bayesian`; `--sequential-tau` applies only to `sequential`; `--looks` and `--spending` apply only to `group-sequential`.
- With neither `--max-expected-loss` nor `--max-relative-expected-loss`, Bayesian plans use `analyze --recommend`'s defaults: `--max-relative-expected-loss 0.01` for `arpu` and clustered (ratio) plans, `--max-expected-loss 0.001` for `conversion_rate`.
- Bayesian plans report `expected_loss_threshold` (`absolute` or `relative`), `max_relative_expected_loss` and `max_expected_loss` (the absolute cutoff simulated) in `assumptions`, matching `analyze`'s `analysis_settings.decision_policy.thresholds`. When `--cuped-r-squared > 0`, `assumptions.cuped_r_squared` is also included.
- `--prob-threshold` and `--assurance-target` must be in `(0, 1)` and `--max-days` from 1 to 36500 (100 years), whether set by flag or `--input` file; anything else exits 1 with the same message form `analyze` gives for an out-of-range threshold. `duration` does not read these three from `[tool.ablift]`; only `cuped_r_squared` comes from there. Every plan gives at least 2 visitors per arm, the minimum `ablift power` accepts: fixed-horizon plans round up to 2, so even a near-perfect `--cuped-r-squared` keeps the duration → power round trip working, and a Bayesian plan only picks a day with at least 2 per arm, reporting no day when `--max-days` is too short for that.
- Output (`ablift schema duration-output`) reports `estimated_days` (`n_total / daily_traffic` for frequentist modes), `recommended_weeks` and `recommended_days` (see [Whole weeks](#whole-weeks)), `n_by_variant` (per-arm sample sizes in variant order), `n_total`, and `n_per_variant` (control arm sample size, equal to every arm under an equal split). With unequal splits, the plan sizes for the worst-case treatment arm so every treatment reaches target power. `clustering` describes a [cluster-randomized plan](#cluster-randomized-plans), or is `null`. `config_source` is the absolute path of the `pyproject.toml` whose `[tool.ablift]` table was loaded (it can set `cuped_r_squared`), or `null` when there was none or `--no-config` was passed.

Example `--input` file:

```csv
method,baseline_rate,relative_mde,daily_traffic,n_variants,alpha,power
sequential,0.04,0.05,50000,3,0.05,0.8
```

ARPU `--input` file:

```csv
metric,method,baseline_mean,baseline_sd,relative_mde,daily_traffic,n_variants,alpha,power
arpu,sequential,12.5,25.0,0.05,50000,2,0.05,0.8
```

### Monte Carlo error of Bayesian assurance

A Bayesian plan estimates assurance by simulating experiments, so each estimate carries Monte Carlo error. With $t$ the `--assurance-target` and $n$ the number of simulated experiments, `duration` measures that error at the target, $s_t = \sqrt{t(1-t)/n}$.

`duration` simulates 300 experiments for each day the search checks. While the estimate is within $3 s_t$ of the target, it simulates more, doubling the total each time, up to 4,800 experiments. A day counts as reaching the target only when its estimate is at least $3 s_t$ above the target. A day still within $3 s_t$ after 4,800 experiments does not count. The rule therefore favors later days: a day whose true assurance is just above the target can be passed over, and, for a target of 0.8, a day just under it clears the target less than 0.5% of the time. At 4,800 experiments, $3 s_t$ is about 0.017 for a target of 0.8.

Days far from the target cost one batch, and only days near the target cost more. A plan with no day near the target runs in under a second. On four cores of an Intel i5-13500, a 5-day plan took about 1.4 seconds, a 43-day plan about 6.4 and a 496-day plan about 6. A slower 4-core machine took up to about 15 seconds.

The output reports the selected day's precision next to `diagnostics.assurance_at_selected_day`:

- `diagnostics.assurance_mc_se` is the plug-in standard error of that estimate, $\sqrt{a(1-a)/n}$, which is a precision guide and not a calibrated interval. Because the number of experiments depends on the results, the estimate scatters somewhat more than this standard error suggests. It is `0` when every simulated experiment ships, which does not mean the assurance is exactly 1.
- `diagnostics.assurance_sims_at_selected_day` is $n$, the number of simulated experiments behind the estimate.

Both are `null` when no day within `--max-days` reaches the target.

### Whole weeks

Traffic and conversion usually differ by day of the week. A 31-day test samples three weekdays five times and the other four only four times, which tilts the estimate toward those three days, so the usual practice is to run complete weeks, and at least one (Kohavi, Longbotham, Sommerfield & Henne 2009; Kohavi, Tang & Xu 2020, ch. 2). Beside the exact `estimated_days`, which is unchanged, `duration` reports `recommended_weeks` (`estimated_days` rounded up to whole weeks, at least 1) and `recommended_days` (`7 * recommended_weeks`); both are `null` when a Bayesian plan finds no day within `--max-days`. When `estimated_days` is under 7, `diagnostics.weekly_cycle_note` says the sample size is reached before a full weekly cycle.

```bash
ablift duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 10000
# "estimated_days": 30.8608, "recommended_weeks": 5, "recommended_days": 35
```

For `--method sequential`, `estimated_days` is an upper bound because the test may stop earlier, and `recommended_days` is the whole-week horizon to schedule. When day-of-week effects matter, also take early stopping decisions at week boundaries (day 7, 14, ...): the mSPRT stays valid at any look, but a stop on day 10 carries the same weekday imbalance.

## Power and minimum detectable effect

`ablift power` takes a fixed sample size (`--n-per-variant` for an equal split, or `--n-total` with optional `--expected-split`) and solves for whichever quantity you leave out:

- give `--relative-mde`, or `--absolute-mde` (in metric units, as in `duration`), to get the **power**: the chance the test detects a lift of that size;
- leave both out to get the **minimum detectable effect (MDE)**: the smallest relative lift detectable at `--power` (default `0.8`), reported with the same difference in metric units as `absolute_mde`. At `--baseline-mean 0` no relative lift exists, so `solved_for` is `absolute_mde` and `relative_mde` is `null`.

```bash
# What power do 10,000 users per variant give for a +10% lift on an 8% baseline?
ablift power --method fixed --baseline-rate 0.08 --n-per-variant 10000 --relative-mde 0.1

# What is the smallest lift 10,000 users per variant can detect with 80% power?
ablift power --method fixed --baseline-rate 0.08 --n-per-variant 10000

# With expected CUPED variance reduction R^2 = 0.40
ablift power --method fixed --baseline-rate 0.08 --n-per-variant 10000 --cuped-r-squared 0.4

# Unequal traffic split: pass total users with --n-total and --expected-split (control first)
ablift power --method fixed --baseline-rate 0.08 --n-total 20000 --expected-split 0.9,0.1 --relative-mde 0.1
ablift power --method fixed --baseline-rate 0.08 --n-total 100000 --n-variants 3 --expected-split 80,10,10

# ARPU, 90% power
ablift power --method fixed --metric arpu --baseline-mean 12.5 --baseline-sd 25 --n-per-variant 20000 --power 0.9

# A signed metric whose baseline is 0: power for a +0.2 difference in means, then the smallest detectable one
ablift power --method fixed --metric arpu --baseline-mean 0 --baseline-sd 5 --n-per-variant 20000 --absolute-mde 0.2
ablift power --method fixed --metric arpu --baseline-mean 0 --baseline-sd 5 --n-per-variant 20000

# The same questions for the always-valid sequential test
ablift power --method sequential --baseline-rate 0.04 --n-per-variant 50000 --relative-mde 0.1

# 120 accounts per arm averaging 25 users (3,000 users), sizes varying with cv 0.6
ablift power --method fixed --baseline-rate 0.04 --n-per-variant 3000 --icc 0.02 --cluster-size 25 --cluster-size-cv 0.6
```

- `--method` is required (no default). `--method fixed` is the classic single-look two-sided z-test, so results match standard power calculators and statsmodels' `NormalIndPower`. `--method sequential` uses the mSPRT, which needs a larger effect for the same power but lets you look as often as you like.
- `--n-variants` applies the same Bonferroni correction as `analyze` and `duration`.
- `--cuped-r-squared` ($0 \le R^2 < 1$, default `0.0`, or `cuped_r_squared` from `[tool.ablift]`) scales outcome variance by $(1 - R^2)$ to compute CUPED-adjusted power or MDE, and is reported in `assumptions.cuped_r_squared` when positive. `--no-config` ignores `[tool.ablift]`; without it, a malformed config exits `1`.
- `--icc`, `--cluster-size` and `--cluster-size-cv` plan a cluster-randomized test as in `duration`; `--n-per-variant` and `--n-total` still count members (users), not clusters.
- For unequal splits, pass `--n-total` together with `--expected-split` (comma-separated positive weights in variant order, control first; `--n-per-variant` and `--n-total` are mutually exclusive). Power and MDE are evaluated for the worst-case treatment arm so every treatment meets the reported guarantee.
- The formulas are shared with `duration`: feeding `duration`'s `n_per_variant` (for equal splits) or `n_total` with the same `--expected-split` and `--cuped-r-squared` back into `power` returns the planned power and MDE.
- Output (`ablift schema power-output`) reports `solved_for` (`power`, `relative_mde`, or `absolute_mde` at a zero baseline), `power`, `relative_mde` (given, solved, or implied by `--absolute-mde`; `null` at a zero baseline), `absolute_mde` (the size of the difference in metric units), `n_per_variant` (control arm size), `n_by_variant`, `n_total`, the `assumptions` used, `clustering` (`null` unless the plan is cluster-randomized), and `config_source` (as in `duration`).

## Cluster-randomized plans

When whole clusters are randomized (accounts and their users, households, stores) and analysed [as a ratio metric on one row per cluster](methods.md#cluster-randomized-tests), members of one cluster are correlated and each adds less information than an independent user. `--icc` and `--cluster-size` on `duration` and `power` multiply the outcome variance by the design effect, so the plan needs that many times more members:

$$\mathrm{DE} = 1 + \bigl((1 + cv^2)\, m - 1\bigr)\, \rho$$

- `--icc` is $\rho \in [0, 1]$, the intraclass correlation of the outcome itself (for `conversion_rate`, of the 0/1 conversion of each member): the share of its variance that lies between clusters.
- `--cluster-size` is $m \ge 1$, the mean members per cluster over the planned test. Clusters gain members as a test runs, so use the mean size over a window as long as the plan; if `estimated_days` comes out much longer or shorter, re-plan with the size over that many days.
- `--cluster-size-cv` is $cv \ge 0$, the coefficient of variation of cluster sizes (their population standard deviation over their mean, default `0`). With `cv = 0` the design effect is Kish's $1 + (m - 1)\rho$ for equal clusters (Kish 1965; Donner & Klar 2000). Unequal sizes make it larger. The $(1 + cv^2)$ form (Eldridge, Ashby & Kerry 2006) is the large-sample variance of the ratio estimator `analyze` uses, which weights each cluster by its size. It assumes independent clusters, a mean outcome per member that does not depend on the cluster's size, the same outcome variance for every member, and the same correlation $\rho$ between any two members of a cluster. When bigger clusters convert or spend differently, the formula no longer applies, and the true variance can be larger or smaller.
- The design effect multiplies variance and applies to every `--metric` and to `--method` `fixed`, `sequential` and `bayesian`. `group-sequential` rejects `--icc`, `--cluster-size` and `--cluster-size-cv` (exit `2`): its ratio analysis counts clusters, not members, toward `--max-n-total`. Sample sizes (`n_per_variant`, `n_by_variant`, `n_total`) and `--daily-traffic` still count members.
- The plan is for the ratio-metric analysis. For `conversion_rate`, `fixed` and `sequential` therefore plan the z-test with unpooled arm variances rather than the pooled two-proportion test, which matters at uneven `--expected-split`. `sequential` uses the ratio metric's default `sequential_tau`, 10% of the average planned rate with no `1e-6` floor. `bayesian` simulates the normal (Normal-Inverse-Gamma) model with members as observations, a good approximation with many clusters.
- `--cuped-r-squared` above 0 (including a `cuped_r_squared` default in `[tool.ablift]`) is an error with `--icc` (exit `1`): the ratio metric takes no CUPED covariates, and adjustment would change the ICC anyway.
- The `clustering` output block reports `icc`, `cluster_size`, `cluster_size_cv`, `design_effect`, `design_effect_formula` (`1 + (m - 1) * icc` or `1 + ((1 + cv^2) * m - 1) * icc`, saying which form was used), `clusters_by_variant` (whole clusters per arm at the mean size, `ceil(n / cluster_size)`, or `null` when a Bayesian plan does not reach its target) and `clusters_total`. Without `--icc`, `clustering` is `null`.
- `--icc` and `--cluster-size` go together, and `--cluster-size-cv` needs both (exit `2` otherwise). Values out of range exit `1`.
- **Estimating the ICC.** Split a past period's clusters into two arms at random (an A/A split) and run `ablift analyze --method fixed` twice: on one row per cluster as a ratio metric, and on each arm's member totals as `conversion_rate` or `arpu`, which treats members as independent. The squared ratio of the two confidence-interval widths estimates the design effect; solve the formula above for $\rho = (\mathrm{DE} - 1) / ((1 + cv^2) m - 1)$. With few clusters the estimate is noisy, so err high.
- With few clusters per arm the analysis rejects a true null more often than `alpha`; see [Cluster-randomized tests](methods.md#cluster-randomized-tests) and check `clusters_by_variant`.

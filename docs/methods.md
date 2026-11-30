# Statistical methods

What `ablift` computes under each `--method`, and how it handles multiple variants and data-quality checks.

- **Conversion rate (Bayesian):** Beta-Binomial posterior with a `Beta(1, 1)` prior. Pairwise (`probability_beats_control`, `expected_loss`) and joint multi-arm (`probability_best`, `multi_arm_expected_loss`) metrics come from the same joint posterior draw matrix across all arms; `ci_low`/`ci_high` are 95% credible intervals.
- **ARPU (Bayesian):** Normal-Inverse-Gamma posterior for the mean revenue per visitor, built from `visitors`, `revenue_sum` and `revenue_sum_squares`, with the same pairwise and joint multi-arm summaries.
- **Sequential (mSPRT):** mixture sequential probability ratio test (Johari et al. 2017) on the difference in means, giving an e-value, an always-valid p-value `raw_p_value = min(1, 1/e_value)` and an always-valid confidence interval. `p_value` is `raw_p_value` adjusted by the `correction` (see [Multiple comparisons](#multiple-comparisons)). A comparison is significant exactly when `e_value >= e_threshold`, which matches `p_value <= alpha` except at an exact tie (see below). The mixing parameter is `sequential_tau`.
- **Fixed-horizon frequentist (`--method fixed`):** two-proportion z-test (Fisher's exact test when any expected cell count is below 5, flagged `sparse_conversions`) with Newcombe hybrid score confidence intervals for `conversion_rate`, and Welch's two-sample t-test (Welch-Satterthwaite degrees of freedom) with t-based confidence intervals for `arpu`. Only valid when evaluated **once** at the planned experiment end; do not peek repeatedly.
- **Zero-variance ARPU arms:** when both arms have zero variance (every user in an arm spent the same amount, to within a few ulps of floating-point rounding in the sum of squares), the difference in means is known exactly. Fixed-horizon then reports `p_value` `0` and an interval collapsed to the difference (`test_statistic` is `null`), or `p_value` `1` when the means are equal. Sequential gives an e-value that is decisive for any real difference and no evidence for equal means (`p_value` `1`, with an interval that contains `0`). A mean difference within floating-point rounding counts as zero, so `1000 x 0.70` vs `999 x 0.70` is "equal", not a one-ulp effect. Real variance, however small, is kept: a million users paying 9.99 with a hundred paying 10.00 is tested normally.
- **Units:** ARPU, ratio and CUPED results do not depend on the unit of the values. Rescaling revenue from dollars to cents or micro-dollars (every sum by `c`, every sum of squares by `c^2`) leaves `p_value`, `significant` and the e-value unchanged, and scales absolute lifts and intervals by `c`. No standard error or variance has an absolute floor: "zero variance" means zero to within floating-point rounding of the sums, relative to their size, and the sequential test falls back to the rounding error of the difference in means only then, so a billion-user test with a tiny real spread keeps its real standard error. For ARPU and ratios the default `sequential_tau` is 10% of the average absolute mean of the two arms, with no absolute floor, so it rescales with the data, and a control mean of `0` and one of `1e-6` give nearly the same test. Only when both means are exactly `0` does it fall back to 10% of the standard error, so it still jumps when both means are near `0`. The default depends on the data, so its anytime-valid guarantee holds in practice rather than exactly; set `--sequential-tau` before the experiment for the exact guarantee. `ablift duration` and `ablift power` apply the same rule to the planned means, so plans do not depend on the unit either. An explicit `sequential_tau` is in the metric's unit, so rescale it by `c` too or the verdict changes. Conversion rates use the same rule, 10% of the average of the two arms' rates, so a zero-control error-rate guardrail can still detect a regression. Rates have no unit, so their default keeps an absolute floor of `1e-6`, which only matters when both rates are (nearly) `0`. Bayesian ARPU is the exception: its Normal-Inverse-Gamma prior (`beta0 = 1`) is stated in the data's unit.
- **Multiple variants:** sequential and fixed-horizon modes adjust each treatment-vs-control p-value for the number of treatments with the chosen `correction` (Bonferroni by default; see [Multiple comparisons](#multiple-comparisons)). Bayesian mode applies no alpha correction and reports joint multi-arm probabilities (`probability_best`, summing to `1.0` across control and all treatments) and `multi_arm_expected_loss = E[max_j(theta_j) - theta_i]`. Both are reported in `analysis_settings.multiple_comparisons`.
- **SRM:** chi-square goodness-of-fit of the visitor counts against the configured expected traffic proportions (defaults to an equal `1/k` split; configurable via `expected_split`, per-variant `expected_share`, or `--expected-split`). Failure when `p < 0.001`.

## Multiple comparisons

With `m` treatments, `--correction` (JSON `correction`, or `correction` in `[tool.ablift]`) picks how sequential and fixed-horizon analyses control errors across the `m` treatment-vs-control comparisons. `raw_p_value` is always the unadjusted p-value and `p_value` the adjusted one. A fixed-horizon comparison is `significant` when `p_value <= alpha`, a sequential one when `e_value >= e_threshold`.

| `correction` | Controls at `alpha` | Adjusted `p_value` |
|---|---|---|
| `bonferroni` (default) | family-wise error rate (FWER) | `min(1, m * p)` |
| `holm` | FWER | Holm step-down: for the `k`-th smallest p-value, the running maximum of `(m - k + 1) * p` (capped at 1). Rejects everything Bonferroni does, and sometimes more. |
| `bh` | false discovery rate (FDR) | Benjamini-Hochberg step-up: for the `k`-th smallest, the running minimum from the largest down of `m * p / k` (capped at 1). Never larger than Holm's. |
| `ebh` | FDR | e-BH (Wang & Ramdas 2022) on the mSPRT e-values: rejects the `k*` largest, `k* = max{k : e_(k) >= m / (alpha k)}`; `p_value` is Benjamini-Hochberg on `min(1, 1/e)`. Sequential only. |
| `none` | per-comparison error rate only | `p_value == raw_p_value` |

`analysis_settings.multiple_comparisons` records the `correction`, the `error_rate` it controls (`fwer`, `fdr` or `none`), `n_comparisons` and `alpha_per_comparison`.

- **Fixed-horizon:** Holm and Benjamini-Hochberg are applied to the single-look p-values and match statsmodels `multipletests(method="holm" / "fdr_bh")`. Benjamini-Hochberg assumes the p-values are independent or positively dependent (PRDS); comparisons that share a control are positively correlated, the usual case where it is valid. `ebh` is rejected (exit `2` for the flag, `1` from an input file): there are no e-values, and `bh` is the FDR choice.
- **Sequential:** Holm and Benjamini-Hochberg take the always-valid p-values `min(1, 1/e)`. Since these p-values are `1/e`, `bh` and `ebh` give identical results here, and the e-BH theorem gives both FDR control under any dependence between comparisons. The procedure runs on the e-values themselves: `e_threshold` is the cut-off it applied, and `significant` is exactly `e_value >= e_threshold`. With `r` rejections the cut-off is `1/alpha` (`none`), `m/alpha` (`bonferroni`), `max(m - r, 1)/alpha` (`holm`) or `m / (alpha * max(r, 1))` (`bh`, `ebh`). At an exact tie such as `e_value == m/alpha`, the comparison is significant even if the adjusted `p_value`, computed from the rounded `1/e`, lands one floating-point step above `alpha`.
- **What "look as often as you like" covers:** every correction holds at a single stopping time, however you chose it: re-run on cumulative data, stop the first time something is significant, and act on the comparisons significant *at that run*. Acting on rejections collected *across* runs (ship `v1` at the third look, keep testing the rest, ship `v2` later) is a stronger claim. `bonferroni` covers it, because each mSPRT crosses its `m/alpha` cut-off at any look with probability at most `alpha/m` (Ville's inequality), and so does `holm`, which is closed testing with time-uniform tests. `bh` and `ebh` do not: their FDR guarantee is for the rejections of one run. To accumulate decisions across looks, use `bonferroni` or `holm`.
- **Asymptotic validity:** the mSPRT e-values plug in the estimated variance of the difference, so all of these guarantees are approximate until each arm has enough data for that estimate to be stable (the same large-sample assumption as the fixed-horizon z-test).
- **Confidence intervals:** Holm and the FDR procedures have no per-comparison interval that matches their decisions, so `ci_low`/`ci_high` stay simultaneous Bonferroni intervals at `alpha_per_comparison = alpha / m` (`alpha` with `none`). They remain valid, but a comparison Holm or BH calls significant can have an interval that touches zero.
- **Secondary metrics:** each secondary metric is its own family. The correction runs over that metric's `m` treatments, as Bonferroni always has. Metrics are not pooled into one family.
- **Statistical guardrails always use Bonferroni** across that guardrail's `m` treatments (or no correction when `correction` is `none`), whatever `correction` is. A guardrail with `max_relative_change > 0` fails when the confidence interval lies beyond the margin, and only Bonferroni has simultaneous intervals that match its tests. A guardrail with `max_relative_change: 0` fails on a significant regression; it uses Bonferroni too, so its verdict agrees with a guardrail whose margin is a hair above 0 rather than jumping with the correction. The guardrail's `comparison` therefore carries Bonferroni `p_value`s. Its `reason` quotes the p-value when the margin is 0 and the deciding interval bound otherwise, since that p-value tests a zero difference, not the margin.
- **Bayesian:** corrections do not apply. Bayesian mode reports joint posterior probabilities instead, so it accepts only `none`: any other `--correction` with `--method bayesian` exits `2`, and any other `correction` in a Bayesian input file exits `1`. A `[tool.ablift]` `correction` is ignored for Bayesian runs, and a config `ebh` is ignored for fixed runs.
- **Planning:** `ablift duration` and `ablift power` size A/B/n tests with Bonferroni, which is conservative for `holm`, `bh` and `ebh`.

```bash
ablift analyze examples/conversion_multivariant.csv --method fixed --correction holm
ablift analyze examples/conversion_multivariant.csv --method sequential --correction ebh
```

## Sequential looks (`--state`)

The mSPRT's always-valid guarantee assumes every look re-analyzes the **cumulative** data of one experiment with one fixed test. Without help, nothing stops a pipeline from feeding one day's data instead of the running total, or from changing `alpha` or `sequential_tau` halfway through. `--state PATH` (sequential only) records each look in a JSON file so ablift can check this between runs:

- **First look:** the file is created with the experiment's configuration (`experiment_name`, `primary_metric`, `alpha`, `correction`, `control_variant`, the `treatments`, and the `sequential_tau` each treatment used) and the look.
- **Every look** appends its `look_number`, a UTC `timestamp`, the cumulative counts per arm (`visitors`, plus `conversions`, `revenue_sum`, or `numerator_sum` and `denominator_sum`), and per treatment its `e_value`, `running_max_e_value`, `p_value`, `significant` and `absolute_lift`, plus `recommendation_action` (`null` without `--recommend`).
- **Later looks are checked.** A look exits `1`, writes nothing, and names the field when any per-arm count is below its largest value at any earlier look, forced looks included (a look must use the totals so far, not one period's data; comparing with the maximum keeps a forced look with lower counts from lowering the bar for the looks after it) or when `experiment_name`, `primary_metric`, `alpha`, `correction`, the control, the set of treatments or `sequential_tau` changed. CSV and XLSX inputs take their experiment name from the file name, so pass `--experiment-name` when each day's file has its own name.
- **`--force`** records such a look anyway. The look keeps its `mismatches`, is marked `forced`, and `state_mismatch` is added to `risk_flags` (and `recommendation.risk_flags`) of that look and every later one: the error guarantee no longer holds for this experiment. The stored configuration is not changed. A forced look is decided on its own data, but its e-value never enters a later look's running max (nor sets the direction a later look's sign check uses), so wrong data cannot keep a verdict significant after it.
- **tau is fixed at the first look.** The default `sequential_tau` depends on the observed rates, so without a state file it drifts from look to look. With `--state` the first look's tau is stored and reused, so the default becomes a fixed test from the second look on; an explicit `--sequential-tau` must match the stored one. One exception: a default from data with no signal (both means 0, or a conversion tau at its `1e-6` floor, as when neither arm has converted yet) is not stored. It is `null` in the state file, `sequential_tau_pinned` is `false` in the output, and each look recomputes the default until the data has a scale to set it from. Pinning the floor would make the test blind to any realistic lift. An explicit `--sequential-tau` is always stored.
- **A corrupt state file** (not JSON, a missing or wrong-typed field, an unknown `state_schema_version`) exits `1` without being changed. A directory, or the same path as `--output` or `--report`, exits `2`. The file is replaced atomically, together with `--output` and `--report`, so a failed run leaves it as it was. `ablift schema sequential-state` prints its JSON Schema.

**Stopping rule.** Under the null each treatment's mSPRT e-value is a nonnegative martingale, so by Ville's inequality its running maximum `max_{s <= t} E_s` crosses `1/alpha` at any look with probability at most `alpha`. A threshold crossed at an earlier look may therefore stay crossed. With `--state` and a correction that covers rejections accumulated across looks (`none`, `bonferroni`, `holm`; see [Multiple comparisons](#multiple-comparisons)), `significant`, `raw_p_value`, `p_value` and `e_threshold` are decided on each treatment's running maximum e-value. `raw_p_value = min(1, 1/max_s E_s)` is the running minimum of the always-valid p-value (Johari et al. 2017). `e_value` stays this look's own statistic, so a significant comparison can show an `e_value` below `e_threshold`; the recommendation's rationale quotes both. Two exceptions decide on this look's e-values instead: `bh` and `ebh`, whose FDR guarantee is for one look's rejections, and a treatment whose `absolute_lift` has changed sign since its first significant look. `analysis_settings.sequential_state.stopping_rule` says which rule applied (`running_max` or `current_look`).

A worked example: three daily exports of cumulative totals, in [`examples/sequential_looks/`](../examples/sequential_looks/) (`make demo` runs it).

```bash
ablift analyze examples/sequential_looks/day1.csv --method sequential --experiment-name checkout --state checkout.state.json --recommend
```

<!-- docs-test: skip -->
```bash
for day in 1 2 3; do
  ablift analyze examples/sequential_looks/day$day.csv --method sequential \
    --experiment-name checkout --state checkout.state.json --recommend
done
```

| Look | Cumulative visitors per arm | This look's `e_value` | Running max | `significant` | `recommendation.action` |
|---|---|---|---|---|---|
| 1 | 12,000 | 3.52 | 3.52 | `false` | `continue_collecting_data` |
| 2 | 24,000 | 47.5 | 47.5 | `true` | `ship_new_checkout` |
| 3 | 36,000 | 10.4 | 47.5 | `true` | `ship_new_checkout` |

Re-running day 1's file after day 3 exits `1` (`visitors for control decreased from 36000 to 12000`), unless `--force`.

## Expected-loss thresholds

A Bayesian `ship_<variant>` needs `expected_loss <= cutoff`, where `expected_loss = E[max(theta_control - theta_treatment, 0)]` is in the metric's unit. The cutoff is set one of two ways:

- **Absolute** `max_expected_loss` (default `0.001`): the cutoff in metric units. `0.001` suits conversion rates of a few percent, but it is a tenth of a cent for a $120 ARPU, and more than three times the rate of a 0.03% funnel, so it must be rescaled with the metric.
- **Relative** `max_relative_expected_loss`: a fraction of `|control value|`, the observed control rate, ARPU mean or ratio before any CUPED adjustment (the baseline `relative_lift` uses). `0.01` allows an expected loss of up to 1% of the control value, so the same setting fits a 0.03% funnel and a $120 ARPU. Rescaling the data to a larger unit (dollars to cents) leaves the decision unchanged. Bayesian ARPU's Normal-Inverse-Gamma prior (`beta0 = 1`) is stated in the data's unit, so this holds only while each arm's sum of squared deviations, about `(n - 1) * sd^2`, is well above 1 in the units you use; in very small units (thousands of dollars for a dollar-scale metric) the prior dominates and the decision can change. When the control's interval includes 0, the observed control value is mostly noise, so prefer an absolute threshold.

Set one or neither. Both at once is an error: exit `2` for both CLI flags or both in a `duration` input file, exit `1` for both in an `analyze` JSON input. Both in `[tool.ablift.decision_policy]` is always an error (exit `1`), even when a CLI flag would override it or the method is not Bayesian; fix the config or pass `--no-config`. Across layers, the higher one wins whichever kind it is: a CLI flag replaces either threshold from the input file or config, and an input file's `decision_policy` threshold replaces config's. The legacy `decision_thresholds` block in an input file does not override config.

- **Why scale the cutoff, not each draw:** ablift compares the usual expected loss with `max_relative_expected_loss * |control value|`. The alternative, averaging `max(theta_c - theta_t, 0) / theta_c` over posterior draws, explodes when draws of `theta_c` come near 0 (a Normal-Inverse-Gamma ARPU posterior can cross 0) and would no longer be the `expected_loss` that `comparisons` reports. A fixed, observed baseline keeps the ship rule an exact rescaling of the absolute rule, so `expected_loss` and `multi_arm_expected_loss` stay comparable to the cutoff.
- **Multiple variants:** every treatment is compared with the single control, so all arms share one cutoff.
- **Control value of 0:** a loss relative to 0 is undefined. No treatment can then meet the relative cutoff: the recommendation is `continue_collecting_data` with risk flag `relative_expected_loss_undefined`, and the reported cutoff is `null`. The rest of the analysis still runs, and `do_not_ship` can still be reached, since it does not use expected loss. A rare-event test whose control has no conversions yet is the usual case; collect more data or set an absolute `max_expected_loss`. ARPU and ratio means within floating-point rounding of 0 count as 0, as for `relative_lift`.
- **Reported settings:** `analysis_settings.decision_policy.thresholds` records `expected_loss_threshold` (`absolute` or `relative`), `max_relative_expected_loss` (`null` when absolute) and `max_expected_loss`, the absolute cutoff actually applied.
- **Planning:** `ablift duration --method bayesian --max-relative-expected-loss` applies the fraction to the planned baseline (`|baseline_rate|` or `|baseline_mean|`), which is the cutoff `analyze` uses when the control comes in at that baseline. The plan's `assumptions` report the same three fields.

## Standalone SRM check

`ablift srm` runs the same SRM check from visitor counts alone, so you don't need conversions or a full analysis input to ask "is a 50,000 vs 48,500 split a mismatch?":

```bash
ablift srm --visitors 50000,48500
ablift srm --visitors 90400,9600 --expected-split 90,10
ablift srm --visitors control=50000,treatment=48500 --expected-split control=1,treatment=1
echo '{"visitors": [50000, 48500], "expected_split": [1, 1]}' | ablift srm --input -
```

- `--visitors` takes counts in assignment order (`50000,48500`) or `name=count` pairs. `--expected-split` is parsed like `analyze --expected-split`; `name=weight` pairs need named counts. Omit it for an equal split.
- `--input FILE` (or `-` for stdin) reads a JSON object with `visitors` (a list of counts or an object of `name: count`) and an optional `expected_split`. A `--expected-split` flag overrides the file's. Pass either `--visitors` or `--input`, not both.
- The output is the `srm` object from `analyze` (`passed`, `p_value`, `observed`, `expected`, `expected_proportions`, `reason`) plus `schema_version`, and is identical to it for the same counts and split. Its schema is `ablift schema srm-output`. `--output FILE` writes it to a file.
- `passed` is `false` when `p < 0.001`; the command still exits `0`, so check `passed`. Fewer than 2 arms, counts that are not integers `>= 0`, all-zero counts, or a split that doesn't match the arms exit `2` when they come from flags, and `1` when they come from an input file.

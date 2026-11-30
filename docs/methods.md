# Statistical methods

What `ablift` computes under each `--method`, and how it handles multiple variants and data-quality checks.

- **Conversion rate (Bayesian):** Beta-Binomial posterior with a `Beta(1, 1)` prior. Pairwise (`probability_beats_control`, `expected_loss`) and joint multi-arm (`probability_best`, `multi_arm_expected_loss`) metrics come from the same joint posterior draw matrix across all arms; `ci_low`/`ci_high` are 95% credible intervals.
- **ARPU (Bayesian):** Normal-Inverse-Gamma posterior for the mean revenue per visitor, built from `visitors`, `revenue_sum` and `revenue_sum_squares`, with the same pairwise and joint multi-arm summaries.
- **Sequential (mSPRT):** mixture sequential probability ratio test (Johari et al. 2017) on the difference in means, giving an e-value, an always-valid p-value `raw_p_value = min(1, 1/e_value)` and an always-valid confidence interval. `p_value` is `raw_p_value` adjusted by the `correction` (see [Multiple comparisons](#multiple-comparisons)). A comparison is significant exactly when `e_value >= e_threshold`, which matches `p_value <= alpha` except at an exact tie (see below). The mixing parameter is `sequential_tau`.
- **Fixed-horizon frequentist (`--method fixed`):** two-proportion z-test (Fisher's exact test when any expected cell count is below 5, flagged `sparse_conversions`) with Newcombe hybrid score confidence intervals for `conversion_rate`, and Welch's two-sample t-test (Welch-Satterthwaite degrees of freedom) with t-based confidence intervals for `arpu`. Only valid when evaluated **once** at the planned experiment end; do not peek repeatedly.
- **Zero-variance ARPU arms:** when both arms have zero variance (every user in an arm spent the same amount, to within a few ulps of floating-point rounding in the sum of squares), the difference in means is known exactly. Fixed-horizon then reports `p_value` `0` and an interval collapsed to the difference (`test_statistic` is `null`), or `p_value` `1` when the means are equal. Sequential gives an e-value that is decisive for any real difference and no evidence for equal means (`p_value` `1`, with an interval that contains `0`). A mean difference within floating-point rounding counts as zero, so `1000 x 0.70` vs `999 x 0.70` is "equal", not a one-ulp effect. Real variance, however small, is kept: a million users paying 9.99 with a hundred paying 10.00 is tested normally.
- **Units:** ARPU, ratio and CUPED results do not depend on the unit of the values. Rescaling revenue from dollars to cents or micro-dollars (every sum by `c`, every sum of squares by `c^2`) leaves `p_value`, `significant` and the e-value unchanged, and scales absolute lifts and intervals by `c`. No standard error or variance has an absolute floor: "zero variance" means zero to within floating-point rounding of the sums, relative to their size, and the sequential test falls back to the rounding error of the difference in means only then, so a billion-user test with a tiny real spread keeps its real standard error. The default `sequential_tau` is 10% of the control mean, so it rescales with the data; an explicit `sequential_tau` is in the metric's unit, so rescale it by `c` too or the verdict changes. When the control mean is `0`, ARPU and ratios fall back to 10% of the treatment mean (or of the standard error, if both means are `0`), while conversion rates keep an absolute floor of `1e-6`. Bayesian ARPU is the exception: its Normal-Inverse-Gamma prior (`beta0 = 1`) is stated in the data's unit.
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

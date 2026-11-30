# Statistical methods

What `ablift` computes under each `--method`, and how it handles multiple variants and data-quality checks.

- **Conversion rate (Bayesian):** Beta-Binomial posterior with a `Beta(1, 1)` prior. Pairwise (`probability_beats_control`, `expected_loss`) and joint multi-arm (`probability_best`, `multi_arm_expected_loss`) metrics come from the same joint posterior draw matrix across all arms; `ci_low`/`ci_high` are 95% credible intervals.
- **ARPU (Bayesian):** Normal-Inverse-Gamma posterior for the mean revenue per visitor, built from `visitors`, `revenue_sum` and `revenue_sum_squares`, with the same pairwise and joint multi-arm summaries.
- **Sequential (mSPRT):** mixture sequential probability ratio test (Johari et al. 2017) on the difference in means, giving an e-value and a Bonferroni-adjusted always-valid p-value `min(1, n_comparisons/e_value)` (so `p_value <= alpha` exactly when `significant`), plus an always-valid confidence interval. A comparison is significant when `e_value >= e_threshold`. The mixing parameter is `sequential_tau`.
- **Fixed-horizon frequentist (`--method fixed`):** two-proportion z-test (Fisher's exact test when any expected cell count is below 5, flagged `sparse_conversions`) with Newcombe hybrid score confidence intervals for `conversion_rate`, and Welch's two-sample t-test (Welch-Satterthwaite degrees of freedom) with t-based confidence intervals for `arpu`. Only valid when evaluated **once** at the planned experiment end; do not peek repeatedly.
- **Zero-variance ARPU arms:** when both arms have zero variance (every user in an arm spent the same amount, to within a few ulps of floating-point rounding in the sum of squares), the difference in means is known exactly. Fixed-horizon then reports `p_value` `0` and an interval collapsed to the difference (`test_statistic` is `null`), or `p_value` `1` when the means are equal. Sequential gives an e-value that is decisive for any real difference and no evidence for equal means (`p_value` `1`, with an interval that contains `0`). A mean difference within floating-point rounding counts as zero, so `1000 x 0.70` vs `999 x 0.70` is "equal", not a one-ulp effect. Real variance, however small, is kept: a million users paying 9.99 with a hundred paying 10.00 is tested normally.
- **Units:** ARPU, ratio and CUPED results do not depend on the unit of the values. Rescaling revenue from dollars to cents or micro-dollars (every sum by `c`, every sum of squares by `c^2`) leaves `p_value`, `significant` and the e-value unchanged, and scales lifts and intervals by `c`. No standard error or variance has an absolute floor: "zero variance" means zero to within floating-point rounding of the sums, relative to their size. The default `sequential_tau` is 10% of the control mean; when that mean is `0`, ARPU and ratios fall back to 10% of the treatment mean (or of the standard error, if both means are `0`), while conversion rates keep an absolute floor of `1e-6`. Bayesian ARPU is the exception: its Normal-Inverse-Gamma prior (`beta0 = 1`) is stated in the data's unit.
- **Multiple variants:** in both sequential and fixed-horizon modes, alpha is Bonferroni-corrected: `alpha_per_comparison = alpha / number_of_treatments` (with `e_threshold = 1 / alpha_per_comparison` for sequential, and `p_value = min(1, raw_p_value * number_of_treatments)` plus simultaneous Bonferroni-adjusted CIs for fixed-horizon). Bayesian mode applies no alpha correction and reports joint multi-arm probabilities (`probability_best`, summing to `1.0` across control and all treatments) and `multi_arm_expected_loss = E[max_j(theta_j) - theta_i]`. Both are reported in `analysis_settings.multiple_comparisons`.
- **SRM:** chi-square goodness-of-fit of the visitor counts against the configured expected traffic proportions (defaults to an equal `1/k` split; configurable via `expected_split`, per-variant `expected_share`, or `--expected-split`). Failure when `p < 0.001`.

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

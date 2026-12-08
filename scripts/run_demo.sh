#!/usr/bin/env bash
# Run every bundled example end to end. Outputs go to examples/out/ (git-ignored).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
EX="$ROOT_DIR/examples"
OUT_DIR="$EX/out"
mkdir -p "$OUT_DIR"

run() { echo "+ ablift $*" >&2; uv run --project "$ROOT_DIR" ablift "$@"; }

run analyze --input "$EX/conversion_multivariant.csv" --method bayesian --random-seed 7 \
  --recommend --prob-threshold 0.95 --max-expected-loss 0.001 \
  --output "$OUT_DIR/conversion_bayes_output.json" --report "$OUT_DIR/conversion_bayes_report.md"

run analyze --input "$EX/conversion_multivariant.csv" --method sequential \
  --output "$OUT_DIR/conversion_seq_output.json" --report "$OUT_DIR/conversion_seq_report.md"

run analyze --input "$EX/arpu_bayesian.csv" --method bayesian --random-seed 7 \
  --output "$OUT_DIR/arpu_bayes_output.json" --report "$OUT_DIR/arpu_bayes_report.md"

run analyze --input "$EX/arpu_bayesian.xlsx" --sheet Sheet1 --method bayesian --random-seed 7 \
  --output "$OUT_DIR/arpu_bayes_xlsx_output.json" --report "$OUT_DIR/arpu_bayes_xlsx_report.md"

run analyze --input "$EX/arpu_sequential.csv" --method sequential \
  --output "$OUT_DIR/arpu_seq_output.json" --report "$OUT_DIR/arpu_seq_report.md"

# Three daily looks at one sequential test, tracked in a state file. Each day's CSV holds the
# cumulative totals so far. Day 2 crosses the threshold, and day 3 stays significant on the
# running max e-value even though its own e-value dips. See docs/methods.md.
rm -f "$OUT_DIR/checkout.state.json"
for day in 1 2 3; do
  run analyze "$EX/sequential_looks/day$day.csv" --method sequential --recommend \
    --experiment-name checkout --state "$OUT_DIR/checkout.state.json" \
    --output "$OUT_DIR/sequential_look${day}_output.json" \
    --report "$OUT_DIR/sequential_look${day}_report.md"
done

run analyze "$EX/latency_rows.csv" --method fixed --primary-metric quantile --quantile 0.95 \
  --output "$OUT_DIR/latency_p95_output.json" --report "$OUT_DIR/latency_p95_report.md"

run analyze "$EX/latency_guardrail.json" \
  --output "$OUT_DIR/latency_guardrail_output.json" --report "$OUT_DIR/latency_guardrail_report.md"

run analyze --input "$EX/warehouse_export.csv" --method sequential \
  --columns variant=variant_name,visitors=exposed_users,conversions=converters,is_control=is_control \
  --output "$OUT_DIR/warehouse_export_output.json" --report "$OUT_DIR/warehouse_export_report.md"

# Cluster-randomized: one row per account, analysed as a ratio of cluster totals.
run analyze "$EX/cluster_accounts.csv" --method fixed \
  --columns variant=arm,numerator=converted_users,denominator=users,unit=account_id \
  --output "$OUT_DIR/cluster_accounts_output.json" --report "$OUT_DIR/cluster_accounts_report.md"

run duration --input "$EX/duration_inputs.csv" --output "$OUT_DIR/duration_csv_output.json"

run duration --input "$EX/duration_inputs.xlsx" --sheet Sheet1 \
  --output "$OUT_DIR/duration_xlsx_output.json"

run duration --input "$EX/duration_arpu.csv" --output "$OUT_DIR/duration_arpu_output.json"

echo "Demo outputs written to $OUT_DIR" >&2

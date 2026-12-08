# End-to-end pipeline example: dbt → S3 → LangGraph → ablift

A worked example for teams whose stack is dbt, a warehouse, and S3 — with no commercial A/B testing platform computing the statistics. `ablift` acts as the statistical engine (SRM checks, always-valid sequential inference, optional CUPED and guardrails, and Markdown audit trails), while dbt builds the cumulative per-arm aggregates and LangGraph orchestrates validation, analysis, reporting, and a human approval gate.

> **Scope: analysis only.** This pipeline computes statistics, surfaces data-quality flags, publishes audit reports, and pauses for a human decision. It does not allocate traffic, toggle feature flags, or auto-ship winners.

## Architecture

```text
Warehouse (exposures, orders, errors)
  │
  ▼  daily dbt run (cumulative since experiment start)
s3://experiments/<experiment_id>/<date>.csv
  │
  ▼  S3 event notification or scheduled trigger
LangGraph workflow
  ├─ 1. ingest          Download CSV from S3, validate schema & control arm
  ├─ 2. validate        Run `ablift srm` on visitor counts; halt lift readout on SRM
  ├─ 3. analyze         Download state from S3; run `ablift analyze --method sequential --state ... --recommend --output ... --report ...`
  ├─ 4. interpret       Read structured JSON (not Markdown), check risk_flags & intervals
  ├─ 5. report          Write JSON, Markdown report & updated `--state` file to S3; post summary
  └─ 6. human_approval  If action is ship_* or stop_and_rollback, interrupt() for human sign-off
```

Why this split works well:

- **dbt stays focused on clean SQL aggregation** — deduplicating exposures, excluding mixed-variant users, and rolling up per-unit sums of squares without trying to express mSPRT or CUPED in SQL.
- **`ablift` runs as a fast, standalone CLI** via `subprocess` inside a small container or Lambda — JSON in, JSON and Markdown out, with built-in `--state` JSON persistence across looks and no extra service to host.
- **LangGraph handles orchestration** — checkpointing state between nodes, retrying transient S3 or webhook errors, and pausing cleanly with `interrupt()` when human approval is required.

## 1. dbt model and S3 export

The dbt model follows the rules in [Reference SQL](sql.md): deduplicate exposures to one row per randomization unit, drop units exposed to multiple variants (`HAVING COUNT(DISTINCT variant) = 1`), `LEFT JOIN` outcomes so zero-order users remain in the denominator, and roll up to one row per unit **before** squaring.

Each daily run must aggregate **cumulative data since experiment start** (not single-day deltas) so sequential mSPRT guarantees hold.

```sql
-- models/marts/exp_checkout_daily_summary.sql
{{
    config(
        materialized='table',
        post_hook=[
            "COPY (SELECT * FROM {{ this }}) "
            "TO 's3://experiments/{{ var('experiment_id') }}/{{ run_started_at.strftime('%Y-%m-%d') }}.csv' "
            "(HEADER, FORMAT CSV)"
        ]
    )
}}

WITH clean_units AS (
    -- One row per randomization unit; drop users exposed to more than one variant.
    SELECT
        user_id,
        MIN(variant) AS variant_name,
        MIN(exposed_at) AS first_exposed_at
    FROM {{ ref('stg_experiment_exposures') }}
    WHERE experiment_id = '{{ var("experiment_id") }}'
    GROUP BY user_id
    HAVING COUNT(DISTINCT variant) = 1
),

unit_orders AS (
    -- Split orders strictly at first_exposed_at in one LEFT JOIN to avoid fan-out:
    --   ordered_at <  first_exposed_at -> pre-experiment covariate X (for CUPED)
    --   ordered_at >= first_exposed_at -> post-exposure outcome Y
    SELECT
        u.user_id,
        u.variant_name,
        CASE
            WHEN SUM(CASE WHEN o.ordered_at >= u.first_exposed_at THEN 1 ELSE 0 END) > 0
            THEN 1 ELSE 0
        END AS converted,
        COALESCE(
            SUM(CASE WHEN o.ordered_at >= u.first_exposed_at THEN o.revenue ELSE 0.0 END),
            0.0
        ) AS unit_revenue,
        COALESCE(
            SUM(CASE WHEN o.ordered_at < u.first_exposed_at THEN o.revenue ELSE 0.0 END),
            0.0
        ) AS pre_revenue
    FROM clean_units u
    LEFT JOIN {{ ref('stg_orders') }} o
        ON o.user_id = u.user_id
    GROUP BY u.user_id, u.variant_name
),

unit_guardrails AS (
    -- Per-unit guardrail indicator (e.g. checkout error or bounce after exposure).
    SELECT
        u.user_id,
        CASE WHEN COUNT(e.user_id) > 0 THEN 1 ELSE 0 END AS had_checkout_error
    FROM clean_units u
    LEFT JOIN {{ ref('stg_checkout_errors') }} e
        ON e.user_id = u.user_id
        AND e.occurred_at >= u.first_exposed_at
    GROUP BY u.user_id
),

unit_metrics AS (
    SELECT
        o.user_id,
        o.variant_name,
        o.converted,
        o.unit_revenue,
        o.pre_revenue,
        g.had_checkout_error
    FROM unit_orders o
    JOIN unit_guardrails g
        ON g.user_id = o.user_id
)

SELECT
    '{{ var("experiment_id") }}' AS experiment_id,
    CURRENT_DATE AS snapshot_date,
    variant_name,
    CASE WHEN variant_name = 'control' THEN 1 ELSE 0 END AS is_control,
    COUNT(*) AS exposed_users,
    SUM(converted) AS converters,
    SUM(unit_revenue) AS revenue_sum,
    SUM(unit_revenue * unit_revenue) AS revenue_sum_squares,
    -- Pre-experiment covariate sums for optional aggregated CUPED (JSON input)
    SUM(pre_revenue) AS covariate_sum,
    SUM(pre_revenue * pre_revenue) AS covariate_sum_squares,
    SUM(unit_revenue * pre_revenue) AS revenue_covariate_sum,
    SUM(converted * pre_revenue) AS conversion_covariate_sum,
    -- Per-variant guardrail counts (JSON input)
    SUM(had_checkout_error) AS checkout_error_users
FROM unit_metrics
GROUP BY variant_name
ORDER BY
    CASE WHEN variant_name = 'control' THEN 0 ELSE 1 END,
    variant_name
```

> **Warehouse syntax note:** The `post_hook` above uses DuckDB/Postgres-style `COPY ... TO 's3://...'`. On Snowflake use `COPY INTO 's3://...' FROM {{ this }} FILE_FORMAT = (TYPE = CSV HEADER = TRUE) OVERWRITE = TRUE`, on Redshift use `UNLOAD`, or export the built table from your orchestrator with `aws s3 cp`. See [Common traps](sql.md#common-traps) before adapting the joins.

Notice that this single wide CSV supports two ways of invoking `ablift`:

1. **Direct wide-CSV mode (`--columns`)** — pass the S3 CSV straight to `ablift analyze` using [named columns](inputs.md#named-columns-for-wide-exports) to evaluate `arpu` or `conversion_rate`; `ablift` ignores the extra metadata, covariate, and guardrail columns.
2. **Full JSON mode (CUPED + statistical guardrails)** — when you want aggregated CUPED variance reduction and per-variant statistical guardrails evaluated in the same run, convert the rows into `ablift`'s [JSON input](inputs.md#json-input) contract (see the helper in step 2 below) and pipe it to `ablift analyze -`.

## 2. LangGraph workflow

Install the orchestration dependencies alongside `ablift` (`langgraph`, `boto3`; use a durable checkpointer such as `langgraph-checkpoint-postgres` in production instead of `MemorySaver`).

```python
from __future__ import annotations

import csv
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal, TypedDict

import boto3
from botocore.exceptions import ClientError
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

REQUIRED_COLUMNS = {
    "variant_name",
    "is_control",
    "exposed_users",
    "converters",
    "revenue_sum",
    "revenue_sum_squares",
}


class PipelineState(TypedDict, total=False):
    experiment_id: str
    snapshot_date: str
    s3_bucket: str
    s3_key: str
    expected_split: str | None  # e.g. "control=0.5,treatment=0.5" or None for equal split
    use_cuped_and_guardrails: bool
    local_csv: str
    local_state: str
    rows: list[dict[str, str]]
    srm_result: dict[str, Any]
    result_json: dict[str, Any]
    report_md: str
    recommendation: str
    summary: str
    human_decision: dict[str, Any]


def _run_ablift(args: list[str], *, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run an ablift CLI command and raise on non-zero exit (1 = value, data or state error, 2 = CLI invocation)."""
    proc = subprocess.run(
        ["ablift", *args],
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ablift {' '.join(args)} exited {proc.returncode}: {proc.stderr.strip()}")
    return proc


def _is_truthy(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def _build_cuped_json(experiment_id: str, rows: list[dict[str, str]], primary_metric: str = "arpu") -> dict[str, Any]:
    """Convert the wide dbt CSV into ablift JSON to include aggregated CUPED and statistical guardrails."""
    cross_col = "revenue_covariate_sum" if primary_metric == "arpu" else "conversion_covariate_sum"
    variants = []
    guardrail_variants = []
    for row in rows:
        variants.append(
            {
                "name": row["variant_name"],
                "is_control": _is_truthy(row["is_control"]),
                "visitors": int(row["exposed_users"]),
                "conversions": int(row["converters"]),
                "revenue_sum": float(row["revenue_sum"]),
                "revenue_sum_squares": float(row["revenue_sum_squares"]),
                "covariate_sum": float(row["covariate_sum"]),
                "covariate_sum_squares": float(row["covariate_sum_squares"]),
                "outcome_covariate_sum": float(row[cross_col]),
            }
        )
        if "checkout_error_users" in row:
            guardrail_variants.append(
                {
                    "name": row["variant_name"],
                    "conversions": int(row["checkout_error_users"]),
                }
            )

    payload: dict[str, Any] = {
        "experiment_name": experiment_id,
        "method": "sequential",
        "primary_metric": primary_metric,
        "decision_policy": {"enabled": True},
        "variants": variants,
    }
    if guardrail_variants:
        payload["guardrails"] = [
            {
                "name": "checkout_error_rate",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.05,
                "variants": guardrail_variants,
            }
        ]
    return payload


# --- Node 1: ingest ---
def ingest(state: PipelineState) -> PipelineState:
    """Download the daily cumulative CSV from S3 and run fast structural checks."""
    s3 = boto3.client("s3")
    work_dir = Path(tempfile.mkdtemp(prefix=f"ablift-{state['experiment_id']}-"))
    local_csv = work_dir / Path(state["s3_key"]).name
    s3.download_file(state["s3_bucket"], state["s3_key"], str(local_csv))

    with local_csv.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        headers = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - headers
        if missing:
            raise ValueError(f"S3 export {state['s3_key']} is missing columns: {sorted(missing)}")
        rows = list(reader)

    if len(rows) < 2:
        raise ValueError(f"Expected at least 2 variants, found {len(rows)}")

    controls = [r["variant_name"] for r in rows if _is_truthy(r["is_control"])]
    if len(controls) != 1:
        raise ValueError(f"Expected exactly one control variant, found {controls}")

    for row in rows:
        visitors = int(row["exposed_users"])
        conversions = int(row["converters"])
        if visitors <= 0 or conversions < 0 or conversions > visitors:
            raise ValueError(
                f"Invalid counts for {row['variant_name']}: visitors={visitors}, conversions={conversions}"
            )

    return {"local_csv": str(local_csv), "rows": rows}


# --- Node 2: validate ---
def validate(state: PipelineState) -> PipelineState:
    """Run standalone SRM check before trusting any lift estimate."""
    visitors_arg = ",".join(f"{r['variant_name']}={r['exposed_users']}" for r in state["rows"])
    args = ["srm", "--visitors", visitors_arg]
    if state.get("expected_split"):
        args.extend(["--expected-split", state["expected_split"]])

    proc = _run_ablift(args)
    srm_result = json.loads(proc.stdout)

    if not srm_result["passed"]:
        summary = (
            f"[{state['experiment_id']} | {state['snapshot_date']}] "
            f"DATA QUALITY ALERT: SRM failed (p={srm_result['p_value']:.4g}). "
            f"{srm_result['reason']} Do not act on lift estimates until assignment logging is fixed."
        )
        return {
            "srm_result": srm_result,
            "recommendation": "investigate_data_quality",
            "summary": summary,
        }

    return {"srm_result": srm_result}


def route_after_validate(state: PipelineState) -> Literal["analyze", "report"]:
    return "analyze" if state["srm_result"]["passed"] else "report"


# --- Node 3: analyze ---
def analyze(state: PipelineState) -> PipelineState:
    """Download sequential state from S3, run ablift analyze --state, and capture JSON + Markdown."""
    s3 = boto3.client("s3")
    work_dir = Path(state["local_csv"]).parent
    state_key = f"state/{state['experiment_id']}.state.json"
    state_path = work_dir / f"{state['experiment_id']}.state.json"
    result_path = work_dir / "result.json"
    report_path = work_dir / "report.md"

    # Fetch the existing state file from prior looks (404 / NoSuchKey is expected on look 1).
    try:
        s3.download_file(state["s3_bucket"], state_key, str(state_path))
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey"}:
            raise

    common_flags = [
        "--method",
        "sequential",
        "--experiment-name",
        state["experiment_id"],
        "--state",
        str(state_path),
        "--recommend",
        "--no-config",
        "--output",
        str(result_path),
        "--report",
        str(report_path),
    ]
    if state.get("expected_split"):
        common_flags.extend(["--expected-split", state["expected_split"]])

    if state.get("use_cuped_and_guardrails"):
        payload = _build_cuped_json(state["experiment_id"], state["rows"], primary_metric="arpu")
        _run_ablift(["analyze", "-", *common_flags], stdin_text=json.dumps(payload))
    else:
        col_map = (
            "variant=variant_name,visitors=exposed_users,conversions=converters,"
            "revenue_sum=revenue_sum,revenue_sum_squares=revenue_sum_squares,is_control=is_control"
        )
        _run_ablift(["analyze", state["local_csv"], "--columns", col_map, *common_flags])

    result_json = json.loads(result_path.read_text(encoding="utf-8"))
    report_md = report_path.read_text(encoding="utf-8")
    rec_action = (result_json.get("recommendation") or {}).get("action", "continue_collecting_data")

    return {
        "local_state": str(state_path),
        "result_json": result_json,
        "report_md": report_md,
        "recommendation": rec_action,
    }


# --- Node 4: interpret ---
def _evidence(ev: dict) -> str:
    """Label the decision statistic by its kind. A p-value is not a chance the effect is real,
    so never print it (or 1 - p) as a "confidence" percentage."""
    if ev["kind"] == "rule":
        return "decided by a rule"
    if ev["kind"] == "probability_beats_control":
        return f"P(beats control)={ev['value']:.1%}"
    return f"{ev['kind']}={ev['value']:.3g}"


def interpret(state: PipelineState) -> PipelineState:
    """Read the structured JSON output (never scrape the Markdown) and build a concise summary."""
    res = state["result_json"]
    rec = res["recommendation"]
    flags = res.get("risk_flags", [])

    lines = [
        f"Experiment `{res['experiment_name']}` ({state['snapshot_date']}, method={res['method']})",
        f"Recommendation: `{rec['action']}` ({_evidence(rec['evidence'])})",
        f"Rationale: {rec['rationale']}",
        f"Guardrails passed: {res['guardrails_passed']} | Risk flags: {', '.join(flags) or 'none'}",
    ]
    for comp in res["comparisons"]:
        rel = f"{comp['relative_lift']:+.2%}" if comp["relative_lift"] is not None else "n/a"
        lines.append(
            f"- {comp['treatment']} vs {comp['control']}: "
            f"abs_lift={comp['absolute_lift']:+.4f} ({rel}), "
            f"CI=[{comp['ci_low']:+.4f}, {comp['ci_high']:+.4f}], "
            f"e={comp['e_value']:.2f}/{comp['e_threshold']:.1f}, "
            f"p={comp['p_value']:.4f}, significant={comp['significant']}"
        )

    # Optional: pass `res` to an LLM to tailor stakeholder commentary while keeping
    # all numbers grounded in the JSON contract (`ablift schema analyze-output`).
    return {"summary": "\n".join(lines)}


# --- Node 5: report ---
def report(state: PipelineState) -> PipelineState:
    """Persist JSON, Markdown report, and updated --state file to S3, then notify Slack/tickets."""
    s3 = boto3.client("s3")
    bucket = state["s3_bucket"]
    prefix = f"reports/{state['experiment_id']}/{state['snapshot_date']}"

    if state.get("local_state"):
        # Persist the updated sequential state file for the next scheduled look.
        # SRM-halted runs skip `analyze`, so they never modify the stored state file.
        s3.put_object(
            Bucket=bucket,
            Key=f"state/{state['experiment_id']}.state.json",
            Body=Path(state["local_state"]).read_bytes(),
            ContentType="application/json",
        )
    if state.get("result_json"):
        s3.put_object(
            Bucket=bucket,
            Key=f"{prefix}/result.json",
            Body=json.dumps(state["result_json"], indent=2).encode("utf-8"),
            ContentType="application/json",
        )
    if state.get("report_md"):
        s3.put_object(
            Bucket=bucket,
            Key=f"{prefix}/report.md",
            Body=state["report_md"].encode("utf-8"),
            ContentType="text/markdown",
        )

    # Optional per-date index for dashboards and SRM-halted runs alongside the canonical `--state` file.
    history_entry = {
        "experiment_id": state["experiment_id"],
        "snapshot_date": state["snapshot_date"],
        "total_visitors": sum(int(r["exposed_users"]) for r in state["rows"]),
        "srm_passed": state["srm_result"]["passed"],
        "recommendation": state["recommendation"],
        "risk_flags": (state.get("result_json") or {}).get("risk_flags", ["srm_detected"]),
        "comparisons": (state.get("result_json") or {}).get("comparisons", []),
        "report_s3_uri": f"s3://{bucket}/{prefix}/report.md",
    }
    s3.put_object(
        Bucket=bucket,
        Key=f"history/{state['experiment_id']}/{state['snapshot_date']}.json",
        Body=json.dumps(history_entry, indent=2).encode("utf-8"),
        ContentType="application/json",
    )

    # Post state["summary"] + link to report.md to Slack, Linear/Jira, or your internal UI.
    print(state["summary"])
    return {}


def route_after_report(state: PipelineState) -> Literal["human_approval", "__end__"]:
    action = state.get("recommendation", "")
    if action.startswith("ship_") or action == "stop_and_rollback":
        return "human_approval"
    return "__end__"


# --- Node 6: human_approval ---
def human_approval(state: PipelineState) -> PipelineState:
    """Pause the graph for explicit human sign-off before any rollout or rollback."""
    decision = interrupt(
        {
            "experiment_id": state["experiment_id"],
            "snapshot_date": state["snapshot_date"],
            "proposed_action": state["recommendation"],
            "summary": state["summary"],
            "prompt": "Approve or reject this experiment decision. No rollout happens automatically.",
        }
    )
    # Record the approval outcome (e.g. create a deployment PR or close the experiment ticket).
    return {"human_decision": decision}


def build_graph():
    builder = StateGraph(PipelineState)
    builder.add_node("ingest", ingest)
    builder.add_node("validate", validate)
    builder.add_node("analyze", analyze)
    builder.add_node("interpret", interpret)
    builder.add_node("report", report)
    builder.add_node("human_approval", human_approval)

    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "validate")
    builder.add_conditional_edges("validate", route_after_validate)
    builder.add_edge("analyze", "interpret")
    builder.add_edge("interpret", "report")
    builder.add_conditional_edges("report", route_after_report)
    builder.add_edge("human_approval", END)

    # Swap MemorySaver() for a persistent checkpointer (e.g. PostgresSaver) in production
    # so interrupted runs survive container restarts while waiting for human approval.
    return builder.compile(checkpointer=MemorySaver())
```

### Reading the JSON in `interpret`

- Always parse the JSON output (contract available via `ablift schema analyze-output`), not the rendered Markdown report.
- Inspect `srm.passed`, `guardrails_passed`, and top-level `risk_flags` before presenting lifts. For example, `heavy_tailed_revenue` means aggregated ARPU has CV $> 3.0$ and may need row-level winsorization (`--winsorize 0.99`; see [Choosing the metric model](inputs.md#choosing-the-metric-model)), `stale_sequential_tau` means the pinned default tau is more than 10x off the current data, and `state_mismatch` means this look, or with `--method sequential` an earlier one, was forced past a count or config mismatch.
- When `--state` is used, `analysis_settings.sequential_state` carries `look_number`, `stopping_rule`, `decision_e_values`, `running_max_look_numbers`, and `running_intervals` alongside this look's own `e_value` and `ci_low`/`ci_high`.
- When running in `--method bayesian` instead of `--method sequential`, `interpret` reads `probability_best`, `probability_beats_control`, `expected_loss`, and `multi_arm_expected_loss` from `comparisons` and `bayesian_arms` (see [Agent output contract](agents.md#agent-output-contract)).
- Passing `--no-config` ensures a `pyproject.toml` in the container working directory cannot silently alter inference settings or column mappings.

## 3. Run the CLI steps locally

You can test the exact `ablift srm` and `ablift analyze` steps from the workflow right now against the bundled wide warehouse export [`examples/warehouse_export.csv`](../examples/warehouse_export.csv):

```bash
# 1. Standalone SRM check on the exposed user counts
ablift srm --visitors control=24000,new_checkout=24150,express_pay=23890

# 2. Sequential ARPU analysis on the wide export with named columns, state file, JSON output, and Markdown audit report
ablift analyze examples/warehouse_export.csv \
  --columns variant=variant_name,visitors=exposed_users,conversions=converters,revenue_sum=revenue_sum,revenue_sum_squares=revenue_sum_squares,is_control=is_control \
  --method sequential \
  --experiment-name exp_checkout_42 \
  --state exp_checkout_42.state.json \
  --recommend \
  --no-config \
  --output pipeline-result.json \
  --report pipeline-report.md
```

To run the same export for `conversion_rate` instead of `arpu`, drop the two revenue roles from `--columns` (or pass `--primary-metric conversion_rate`).

## 4. Tracking look history across scheduled runs

Use `ablift analyze --method sequential --state <experiment_id>.state.json` and persist that state file in S3 (as in `s3://<bucket>/state/<experiment_id>.state.json` above) between daily scheduled runs: download it before calling `ablift analyze` (ignoring `404`/`NoSuchKey` on look 1) and upload the updated file back in `report` after a successful run. ablift's overlap check and `.<name>.lock` file only cover runs sharing one filesystem, so let the scheduler allow one run per experiment at a time (the lock file itself need not be uploaded).

Keep these rules in mind when scheduling daily sequential runs:

1. **Always pass cumulative data from experiment start.** mSPRT always-valid confidence intervals and e-values hold under repeated daily peeking only on cumulative counts and sums since launch. `--state` enforces this automatically: if any arm's count decreases relative to any earlier look, or if `experiment_name`, `primary_metric`, `alpha`, `correction`, CUPED usage, arms, or `sequential_tau` change, `ablift` exits `1` without modifying the state file.
2. **Keep `--experiment-name` stable across daily exports.** CSV and XLSX inputs default their experiment name to the filename, so date-stamped files like `2026-05-01.csv` and `2026-05-02.csv` must pass `--experiment-name <experiment_id>` to match the stored state.
3. **First-look `sequential_tau` pinning and running stopping rules.** Look 1 pins the default `sequential_tau` (once counts are non-sparse) so subsequent looks run a fixed test, and under stopping rules that support repeated looks (`bonferroni`, `holm`, `none`, or 1-treatment `bh`/`ebh`), `significant`, `p_value`, and the running confidence interval carry forward via the running maximum e-value.
4. **Never pass `--force` by default in automated pipelines.** `--force` records a mismatched look anyway and adds `state_mismatch` to `risk_flags` for that look and, in a sequential state file, every later look. Treat a non-zero exit from `--state` as a data-pipeline alert for a human to inspect.
5. **Pair with orchestrator state for lifecycle control.** Keep a lightweight per-date record (such as `history/<experiment_id>/<date>.json` or a warehouse table) if you also want to log SRM-halted runs and prevent the scheduler from re-opening an experiment after a human has already approved a ship or stop decision.

See [Sequential looks (`--state`)](methods.md#sequential-looks---state) for full semantics and `ablift schema sequential-state` for the state file's JSON Schema.

## Related docs

- [Reference SQL](sql.md) — ANSI SQL patterns and common aggregation traps
- [Inputs](inputs.md) — JSON contract, `--columns` for wide exports, CUPED, and statistical guardrails
- [Agents and automation](agents.md) — JSON Schemas, exit codes, and full output field reference
- [Statistical methods](methods.md) — sequential mSPRT, `--state` look tracking, multiple-comparison corrections, and standalone SRM checks

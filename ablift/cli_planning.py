"""The planning commands: ``ablift duration`` and ``ablift power``."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

import click

from .cli_config import (
    _OUT_OF_MEMORY,
    ASSUMPTIONS,
    BAYES,
    FIXED_SEQ,
    GROUP_SEQ,
    IO,
    METHOD,
    SEQ,
    HintedCommand,
    SectionedCommand,
    _load_duration_request,
    _load_project_config,
    _option,
    _parse_expected_split_option,
    _resolve_input,
    _validate_sheet_option,
)
from .models import SCHEMA_VERSION

if TYPE_CHECKING:
    from .planning import ClusterDesign


def _write_text(path: str, content: str) -> None:
    # Delegate to ablift.cli so every command shares its atomic file writes.
    from .cli import _write_text as write_text

    write_text(path, content)


def _reject_path_clashes(paths: list[tuple[str, str | None]], *, reads_config: bool) -> None:
    from .cli import _reject_path_clashes as reject

    reject(paths, reads_config=reads_config)


def _parse_positional_expected_split(raw: str) -> list[float]:
    """Parse --expected-split for duration/power, requiring positional weights (control first)."""
    try:
        parsed = _parse_expected_split_option(raw)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if isinstance(parsed, dict):
        raise click.ClickException(
            "--expected-split takes positional comma-separated positive weights in variant order "
            "(control first), e.g. '0.9,0.1', not name=weight pairs."
        )
    return parsed


_METHOD_HINTS = {
    "sequential": "'sequential' if you'll check results as they come in",
    "fixed": "'fixed' for a single planned look",
    "bayesian": "'bayesian' to plan a Bayesian analysis",
    "group-sequential": "'group-sequential' for a few planned looks",
}


def _missing_method_error(
    choices: tuple[str, ...], *, from_input: bool = False, exit_one: bool = False
) -> click.ClickException:
    """Planning commands have no default method, so a plan never silently switches framework."""
    where = " (as a flag or a 'method' input field)" if from_input else ""
    hint = "Use " + ", ".join(_METHOD_HINTS[c] for c in choices) + "."
    msg = f"Missing --method{where}. Choose one of: {', '.join(repr(c) for c in choices)}. {hint}"
    return click.ClickException(msg) if exit_one else click.UsageError(msg)


_CLUSTER_HELP = {
    "icc": (
        "Intraclass correlation of the outcome within a randomized cluster, in [0, 1]. With "
        "--cluster-size, plans a cluster-randomized test analyzed as a ratio metric on one row "
        "per cluster; variance is multiplied by the design effect 1 + (m - 1) * icc."
    ),
    "cluster_size": "Mean members (users) per cluster, at least 1 (with --icc).",
    "cluster_size_cv": (
        "Coefficient of variation of cluster sizes, sd / mean, at least 0 (with --icc and "
        "--cluster-size); unequal sizes raise the design effect to "
        "1 + ((1 + cv^2) * m - 1) * icc. [default: 0.0]"
    ),
}


def _cluster_design(
    icc: float | None,
    cluster_size: float | None,
    cluster_size_cv: float | None,
    *,
    from_input_only: bool = False,
) -> ClusterDesign | None:
    """``ClusterDesign`` for the clustering settings, or None when none are given."""
    error_cls = click.ClickException if from_input_only else click.UsageError
    if icc is None and cluster_size is None:
        if cluster_size_cv is not None:
            raise error_cls("--cluster-size-cv needs --icc and --cluster-size.")
        return None
    if icc is None or cluster_size is None:
        given, missing = (
            ("--icc", "--cluster-size") if icc is not None else ("--cluster-size", "--icc")
        )
        raise error_cls(
            f"{given} needs {missing}: a cluster-randomized plan takes both the intraclass "
            "correlation and the mean cluster size."
        )
    from .planning import ClusterDesign

    try:
        return ClusterDesign(icc, cluster_size, 0.0 if cluster_size_cv is None else cluster_size_cv)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc


DURATION_EPILOG = """\b
Examples:
  ablift duration --method sequential --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000
  ablift duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --n-variants 3
  ablift duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --expected-split 0.9,0.1
  ablift duration --method bayesian --baseline-rate 0.04 --relative-mde 0.08 --daily-traffic 60000
  ablift duration --method group-sequential --looks 4 --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000
  ablift duration --method sequential --metric arpu --baseline-mean 12.5 --baseline-sd 25.0 --relative-mde 0.05 --daily-traffic 50000
  ablift duration --method fixed --metric arpu --baseline-mean 12.5 --baseline-cv 2.0 --relative-mde 0.05 --daily-traffic 50000
  ablift duration --method fixed --metric arpu --baseline-mean 0 --baseline-sd 5 --absolute-mde 0.25 --daily-traffic 1000
  ablift duration --method fixed --baseline-rate 0.04 --relative-mde 0.1 --daily-traffic 50000 --icc 0.02 --cluster-size 25
  ablift duration assumptions.csv   # needs a method column (or pass --method)
  echo '{"method": "sequential", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}' | ablift duration -
  cat assumptions.csv | ablift duration - --input-format csv
"""


_BAYESIAN_ONLY = (
    "prob_threshold",
    "max_expected_loss",
    "max_relative_expected_loss",
    "assurance_target",
    "max_days",
)
_GROUP_SEQUENTIAL_ONLY = ("looks", "spending")
# A group-sequential ratio analysis counts clusters, not members, toward --max-n-total, so a
# member-count plan would not fit it.
_CLUSTER_SETTINGS = ("icc", "cluster_size", "cluster_size_cv")
_METHOD_SCOPED = ("alpha", "power", "sequential_tau", *_GROUP_SEQUENTIAL_ONLY, *_BAYESIAN_ONLY)
_CONVERSION_ONLY = ("baseline_rate",)
_ARPU_ONLY = ("baseline_mean", "baseline_sd", "baseline_cv")
# absolute_mde is in the metric's units, so a file's value does not carry to another metric.
_METRIC_SCOPED = (*_CONVERSION_ONLY, *_ARPU_ONLY, "absolute_mde")


@click.command(cls=SectionedCommand, epilog=DURATION_EPILOG)
@click.argument(
    "input_arg",
    metavar="[INPUT]",
    required=False,
    type=click.Path(exists=True, dir_okay=False, allow_dash=True),
)
@_option(
    METHOD,
    "--metric",
    type=click.Choice(["conversion_rate", "arpu"]),
    default=None,
    help="Primary metric to plan for. [default: conversion_rate]",
)
@_option(
    METHOD,
    "--method",
    type=click.Choice(["sequential", "fixed", "bayesian", "group-sequential"]),
    default=None,
    help="Planning model; required here or as a 'method' input field. 'sequential' "
    "matches 'analyze --method sequential' (mSPRT), 'fixed' a single planned look, "
    "'bayesian' 'analyze --method bayesian', 'group-sequential' a few planned looks "
    "(the maximum sample size).",
)
@_option(
    ASSUMPTIONS,
    "--baseline-rate",
    type=float,
    default=None,
    help="Baseline conversion rate, decimal (e.g. 0.04; for --metric conversion_rate).",
)
@_option(
    ASSUMPTIONS,
    "--baseline-mean",
    type=float,
    default=None,
    help="Baseline ARPU mean (for --metric arpu).",
)
@_option(
    ASSUMPTIONS,
    "--baseline-sd",
    type=float,
    default=None,
    help="Baseline ARPU standard deviation (for --metric arpu; mutually exclusive with --baseline-cv).",
)
@_option(
    ASSUMPTIONS,
    "--baseline-cv",
    type=float,
    default=None,
    help="Baseline ARPU coefficient of variation, sd / |mean| (for --metric arpu; mutually exclusive with --baseline-sd).",
)
@_option(
    ASSUMPTIONS,
    "--relative-mde",
    type=float,
    default=None,
    help="Relative MDE, decimal (e.g. 0.05 for +5%). Give this or --absolute-mde.",
)
@_option(
    ASSUMPTIONS,
    "--absolute-mde",
    type=float,
    default=None,
    help=(
        "Absolute MDE in metric units: a rate difference for conversion_rate (0.002 = +0.2 "
        "pp), a difference in means for arpu. Not with --relative-mde; allows "
        "--baseline-mean 0."
    ),
)
@_option(
    ASSUMPTIONS,
    "--daily-traffic",
    type=int,
    default=None,
    help="Total daily traffic across all variants.",
)
@_option(
    ASSUMPTIONS,
    "--n-variants",
    type=int,
    default=None,
    help="Variants including control. [default: 2]",
)
@_option(
    ASSUMPTIONS,
    "--expected-split",
    type=str,
    default=None,
    help=(
        "Expected traffic split weights in variant order (control first), as comma-separated "
        "positive numbers (e.g. '0.9,0.1' or '80,10,10'). Normalized to sum to 1."
    ),
)
@_option(
    ASSUMPTIONS,
    "--cuped-r-squared",
    type=float,
    default=None,
    help=(
        "Expected CUPED variance-reduction R^2 in [0, 1) (e.g. 0.3 for 30% variance reduction); "
        "scales variance by (1 - R^2) when estimating duration. [default: 0.0]"
    ),
)
@_option(ASSUMPTIONS, "--icc", type=float, default=None, help=_CLUSTER_HELP["icc"])
@_option(
    ASSUMPTIONS, "--cluster-size", type=float, default=None, help=_CLUSTER_HELP["cluster_size"]
)
@_option(
    ASSUMPTIONS,
    "--cluster-size-cv",
    type=float,
    default=None,
    help=_CLUSTER_HELP["cluster_size_cv"],
)
@_option(FIXED_SEQ, "--alpha", type=float, default=None, help="Family-wise alpha. [default: 0.05]")
@_option(FIXED_SEQ, "--power", type=float, default=None, help="Target power. [default: 0.8]")
@_option(
    SEQ,
    "--sequential-tau",
    type=float,
    default=None,
    help=(
        "mSPRT mixing parameter. Defaults to 10% of the average planned rate or mean (the "
        "baseline and the baseline with the MDE applied)."
    ),
)
@_option(
    GROUP_SEQ,
    "--looks",
    type=int,
    default=None,
    help="Planned looks at equal fractions of the maximum sample size. [default: 5]",
)
@_option(
    GROUP_SEQ,
    "--spending",
    type=click.Choice(["obrien-fleming", "pocock"]),
    default=None,
    help=(
        "Lan-DeMets alpha-spending function: 'obrien-fleming' spends almost nothing early, "
        "'pocock' evenly. [default: obrien-fleming]"
    ),
)
@_option(
    BAYES,
    "--prob-threshold",
    type=float,
    default=None,
    help="Bayesian P(win) threshold. [default: 0.95]",
)
@_option(
    BAYES,
    "--max-expected-loss",
    type=float,
    default=None,
    help=(
        "Bayesian expected-loss threshold, in metric units. Defaults to 0.001 for "
        "conversion_rate (without --icc/--cluster-size) when neither loss flag is set."
    ),
)
@_option(
    BAYES,
    "--max-relative-expected-loss",
    type=float,
    default=None,
    help=(
        "Bayesian expected-loss threshold as a fraction of the baseline rate or mean "
        "(not with --max-expected-loss). Defaults to 0.01 (1% of |baseline|) for arpu and "
        "clustered ratio plans when neither loss flag is set."
    ),
)
@_option(
    BAYES,
    "--assurance-target",
    type=float,
    default=None,
    help="Bayesian probability of reaching a decision. [default: 0.8]",
)
@_option(
    BAYES,
    "--max-days",
    type=int,
    default=None,
    help="Bayesian search horizon in days, from 1 to 36500. [default: 60]",
)
@_option(
    IO,
    "--input",
    "input_opt",
    required=False,
    type=click.Path(exists=True, dir_okay=False, allow_dash=True),
    help="CSV/XLSX/JSON file or '-' for stdin, alias for INPUT (metric, baseline_rate / "
    "baseline_mean + baseline_sd|cv, relative_mde, daily_traffic, ...). CLI flags override "
    "input values.",
)
@_option(
    IO,
    "--input-format",
    type=click.Choice(["json", "csv"]),
    default=None,
    help="Input format for stdin (auto-detected if omitted) or to override file extension.",
)
@_option(
    IO,
    "--sheet",
    required=False,
    default=None,
    help="Excel sheet name for duration input; required when more than one sheet has data.",
)
@_option(
    IO,
    "--no-config",
    "no_config",
    is_flag=True,
    help="Ignore [tool.ablift] in ./pyproject.toml (its cuped_r_squared planning default).",
)
@_option(
    IO,
    "--output",
    "output_path",
    required=False,
    type=click.Path(allow_dash=True),
    help="Path to output JSON. If omitted or '-', writes to stdout.",
)
def duration(
    input_arg: str | None,
    metric: str | None,
    method: str | None,
    baseline_rate: float | None,
    baseline_mean: float | None,
    baseline_sd: float | None,
    baseline_cv: float | None,
    relative_mde: float | None,
    absolute_mde: float | None,
    daily_traffic: int | None,
    n_variants: int | None,
    expected_split: str | None,
    cuped_r_squared: float | None,
    icc: float | None,
    cluster_size: float | None,
    cluster_size_cv: float | None,
    alpha: float | None,
    power: float | None,
    sequential_tau: float | None,
    looks: int | None,
    spending: str | None,
    prob_threshold: float | None,
    max_expected_loss: float | None,
    max_relative_expected_loss: float | None,
    assurance_target: float | None,
    max_days: int | None,
    output_path: str | None,
    input_opt: str | None,
    input_format: str | None,
    sheet: str | None,
    no_config: bool,
) -> None:
    """Estimate how long an experiment needs to run."""
    from .connectors import UsageOptionError
    from .group_sequential import group_sequential_duration
    from .planning import (
        _resolve_split,
        _validate_cuped_r_squared,
        bayesian_duration_arpu,
        bayesian_duration_conversion,
        fixed_horizon_duration_arpu,
        fixed_horizon_duration_conversion,
        sequential_duration_arpu,
        sequential_duration_conversion,
    )

    input_path = _resolve_input(input_arg, input_opt)
    if input_format is not None and input_path is None:
        raise click.UsageError("--input-format requires INPUT or --input.")
    _reject_path_clashes(
        [("INPUT", input_path), ("--output", output_path)], reads_config=not no_config
    )
    _validate_sheet_option(input_path, input_format, sheet)
    config, config_source = _load_project_config(use_config=not no_config)
    parsed_expected_split = (
        _parse_positional_expected_split(expected_split) if expected_split is not None else None
    )
    flags = {
        "metric": metric,
        "method": method,
        "baseline_rate": baseline_rate,
        "baseline_mean": baseline_mean,
        "baseline_sd": baseline_sd,
        "baseline_cv": baseline_cv,
        "relative_mde": relative_mde,
        "absolute_mde": absolute_mde,
        "daily_traffic": daily_traffic,
        "n_variants": n_variants,
        "expected_split": parsed_expected_split,
        "cuped_r_squared": cuped_r_squared,
        "icc": icc,
        "cluster_size": cluster_size,
        "cluster_size_cv": cluster_size_cv,
        "alpha": alpha,
        "power": power,
        "sequential_tau": sequential_tau,
        "looks": looks,
        "spending": spending,
        "prob_threshold": prob_threshold,
        "max_expected_loss": max_expected_loss,
        "max_relative_expected_loss": max_relative_expected_loss,
        "assurance_target": assurance_target,
        "max_days": max_days,
    }
    if max_expected_loss is not None and max_relative_expected_loss is not None:
        raise click.UsageError(
            "Specify either --max-expected-loss or --max-relative-expected-loss, not both."
        )
    if relative_mde is not None and absolute_mde is not None:
        raise click.UsageError("Specify either --relative-mde or --absolute-mde, not both.")
    req: dict[str, Any] = {
        "metric": "conversion_rate",
        "n_variants": 2,
        "cuped_r_squared": 0.0,
        "alpha": 0.05,
        "power": 0.8,
        "prob_threshold": 0.95,
        "assurance_target": 0.8,
        "max_days": 60,
        "looks": 5,
        "spending": "obrien-fleming",
    }
    try:
        file_keys: set[str] = set()
        file_has_both_sd_cv = False
        if input_path:
            file_req = _load_duration_request(
                input_path=input_path,
                input_format=input_format,
                sheet=sheet,
            )
            # When --method or --metric overrides the input's value, settings scoped to the
            # overridden method/metric were written for a different mode, so ignore them.
            method_overridden = method is not None and file_req.get("method", method) != method
            metric_overridden = metric is not None and file_req.get("metric", metric) != metric
            file_keys = set(file_req)
            if method_overridden:
                file_keys -= set(_METHOD_SCOPED)
            if metric_overridden:
                file_keys -= set(_METRIC_SCOPED)
            else:
                file_has_both_sd_cv = "baseline_sd" in file_req and "baseline_cv" in file_req
            req.update(
                {
                    k: v
                    for k, v in file_req.items()
                    if not (method_overridden and k in _METHOD_SCOPED)
                    and not (metric_overridden and k in _METRIC_SCOPED)
                }
            )
        file_has_both_losses = all(
            k in file_keys for k in ("max_expected_loss", "max_relative_expected_loss")
        )
        file_has_both_mdes = all(k in file_keys for k in ("relative_mde", "absolute_mde"))
        req.update({k: v for k, v in flags.items() if v is not None})
        configured_r2 = config.get("cuped_r_squared")
        if (
            cuped_r_squared is None
            and "cuped_r_squared" not in file_keys
            and configured_r2 is not None
        ):
            req["cuped_r_squared"] = float(configured_r2)
        if baseline_sd is not None and baseline_cv is None:
            req.pop("baseline_cv", None)
        elif baseline_cv is not None and baseline_sd is None:
            req.pop("baseline_sd", None)
        if max_expected_loss is not None:
            req.pop("max_relative_expected_loss", None)
            file_has_both_losses = False
        elif max_relative_expected_loss is not None:
            req.pop("max_expected_loss", None)
            file_has_both_losses = False
        if file_has_both_losses:
            raise ValueError(
                "Specify either max_expected_loss or max_relative_expected_loss, not both."
            )
        if relative_mde is not None:
            req.pop("absolute_mde", None)
        elif absolute_mde is not None:
            req.pop("relative_mde", None)
        elif file_has_both_mdes:
            raise ValueError("Specify either relative_mde or absolute_mde, not both.")

        if req["metric"] not in {"conversion_rate", "arpu"}:
            raise ValueError(f"Unknown metric '{req['metric']}'. Use conversion_rate or arpu.")
        if req.get("method") not in {None, "sequential", "fixed", "bayesian", "group-sequential"}:
            raise ValueError(
                f"Unknown method '{req['method']}'. Use sequential, fixed, bayesian, or "
                "group-sequential."
            )

        # Reject settings the chosen metric or planner would silently ignore.
        explicit_flags = {k for k, v in flags.items() if v is not None}
        explicit = explicit_flags | file_keys
        not_applicable_metric = {
            "conversion_rate": _ARPU_ONLY,
            "arpu": _CONVERSION_ONLY,
        }[req["metric"]]
        ignored_metric_keys = [k for k in not_applicable_metric if k in explicit]
        if ignored_metric_keys:
            ignored_metric = [f"--{k.replace('_', '-')}" for k in ignored_metric_keys]
            msg = (
                f"Not used by --metric {req['metric']}: {', '.join(ignored_metric)} "
                "(set as a flag or input-file column). Remove them or choose a metric that "
                "uses them."
            )
            if any(k in explicit_flags for k in ignored_metric_keys):
                raise click.UsageError(msg)
            raise ValueError(msg)

        missing_error = ValueError if input_path is not None else click.UsageError
        mde_missing = req.get("relative_mde") is None and req.get("absolute_mde") is None
        if req["metric"] == "conversion_rate":
            missing = []
            if req.get("baseline_rate") is None:
                missing.append("--baseline-rate")
            if mde_missing:
                missing.append("--relative-mde (or --absolute-mde)")
            if req.get("daily_traffic") is None:
                missing.append("--daily-traffic")
            if missing:
                raise missing_error(f"Missing required assumptions: {', '.join(missing)}.")
        else:
            if baseline_sd is not None and baseline_cv is not None:
                raise click.UsageError("Specify either --baseline-sd or --baseline-cv, not both.")
            if file_has_both_sd_cv:
                raise ValueError("Specify either --baseline-sd or --baseline-cv, not both.")
            missing = []
            if req.get("baseline_mean") is None:
                missing.append("--baseline-mean")
            if req.get("baseline_sd") is None and req.get("baseline_cv") is None:
                missing.append("--baseline-sd (or --baseline-cv)")
            if mde_missing:
                missing.append("--relative-mde (or --absolute-mde)")
            if req.get("daily_traffic") is None:
                missing.append("--daily-traffic")
            if missing:
                raise missing_error(f"Missing required assumptions: {', '.join(missing)}.")

        if req.get("method") is None:
            raise _missing_method_error(
                ("sequential", "fixed", "bayesian", "group-sequential"),
                from_input=True,
                exit_one=input_path is not None,
            )
        not_applicable_method = {
            "bayesian": ("alpha", "power", "sequential_tau", *_GROUP_SEQUENTIAL_ONLY),
            "fixed": ("sequential_tau", *_GROUP_SEQUENTIAL_ONLY, *_BAYESIAN_ONLY),
            "sequential": (*_GROUP_SEQUENTIAL_ONLY, *_BAYESIAN_ONLY),
            "group-sequential": ("sequential_tau", *_BAYESIAN_ONLY, *_CLUSTER_SETTINGS),
        }[req["method"]]
        ignored_method_keys = [k for k in not_applicable_method if k in explicit]
        if ignored_method_keys:
            ignored_method = [f"--{k.replace('_', '-')}" for k in ignored_method_keys]
            msg = (
                f"Not used by --method {req['method']}: {', '.join(ignored_method)} "
                "(set as a flag or input-file column). Remove them or choose a method that "
                "uses them."
            )
            if any(k in explicit_flags for k in ignored_method_keys):
                raise click.UsageError(msg)
            raise ValueError(msg)

        if req.get("expected_split") is not None:
            if req["n_variants"] < 2:
                raise ValueError("n_variants must be at least 2 (control plus one treatment).")
            _resolve_split(req["expected_split"], req["n_variants"])

        resolved_cuped_r2 = _validate_cuped_r_squared(req["cuped_r_squared"])
        cluster_from_input_only = input_path is not None and not any(
            k in explicit_flags for k in _CLUSTER_SETTINGS
        )
        cluster_design = _cluster_design(
            req.get("icc"),
            req.get("cluster_size"),
            req.get("cluster_size_cv"),
            from_input_only=cluster_from_input_only,
        )

        if req["metric"] == "conversion_rate":
            common: dict[str, Any] = {
                "baseline_rate": req["baseline_rate"],
                "relative_mde": req.get("relative_mde"),
                "absolute_mde": req.get("absolute_mde"),
                "daily_total_traffic": req["daily_traffic"],
                "n_variants": req["n_variants"],
                "expected_split": req.get("expected_split"),
                "cuped_r_squared": resolved_cuped_r2,
                "cluster_design": cluster_design,
            }
            if req["method"] == "sequential":
                plan = sequential_duration_conversion(
                    **common,
                    alpha=req["alpha"],
                    power=req["power"],
                    sequential_tau=req.get("sequential_tau"),
                )
            elif req["method"] in {"fixed", "group-sequential"}:
                plan = fixed_horizon_duration_conversion(
                    **common, alpha=req["alpha"], power=req["power"]
                )
            else:
                plan = bayesian_duration_conversion(
                    **common,
                    prob_threshold=req["prob_threshold"],
                    max_expected_loss=req.get("max_expected_loss"),
                    max_relative_expected_loss=req.get("max_relative_expected_loss"),
                    assurance_target=req["assurance_target"],
                    max_days=req["max_days"],
                )
        else:
            arpu_common = {
                "baseline_mean": req["baseline_mean"],
                "baseline_sd": req.get("baseline_sd"),
                "baseline_cv": req.get("baseline_cv"),
                "relative_mde": req.get("relative_mde"),
                "absolute_mde": req.get("absolute_mde"),
                "daily_total_traffic": req["daily_traffic"],
                "n_variants": req["n_variants"],
                "expected_split": req.get("expected_split"),
                "cuped_r_squared": resolved_cuped_r2,
                "cluster_design": cluster_design,
            }
            if req["method"] == "sequential":
                plan = sequential_duration_arpu(
                    **arpu_common,
                    alpha=req["alpha"],
                    power=req["power"],
                    sequential_tau=req.get("sequential_tau"),
                )
            elif req["method"] in {"fixed", "group-sequential"}:
                plan = fixed_horizon_duration_arpu(
                    **arpu_common, alpha=req["alpha"], power=req["power"]
                )
            else:
                plan = bayesian_duration_arpu(
                    **arpu_common,
                    prob_threshold=req["prob_threshold"],
                    max_expected_loss=req.get("max_expected_loss"),
                    max_relative_expected_loss=req.get("max_relative_expected_loss"),
                    assurance_target=req["assurance_target"],
                    max_days=req["max_days"],
                )
        if req["method"] == "group-sequential":
            plan = group_sequential_duration(
                plan,
                looks=req["looks"],
                spending=req["spending"],
                daily_total_traffic=req["daily_traffic"],
            )
    except UsageOptionError as exc:
        raise click.UsageError(str(exc)) from exc
    except (ValueError, json.JSONDecodeError) as exc:
        raise click.ClickException(str(exc)) from exc
    except MemoryError as exc:
        raise click.ClickException(_OUT_OF_MEMORY) from exc

    plan_json = json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "method": plan.method,
            "estimated_days": plan.estimated_days,
            "recommended_weeks": plan.recommended_weeks,
            "recommended_days": plan.recommended_days,
            "n_per_variant": plan.n_per_variant,
            "n_by_variant": plan.n_by_variant,
            "n_total": plan.n_total,
            "assumptions": plan.assumptions,
            "diagnostics": plan.diagnostics,
            "clustering": plan.clustering,
            "config_source": config_source,
        },
        indent=2,
    )
    if output_path:
        _write_text(output_path, plan_json + "\n")
    else:
        click.echo(plan_json)


POWER_EPILOG = """\b
Examples:
  ablift power --method fixed --baseline-rate 0.08 --n-per-variant 10000 --relative-mde 0.1
  ablift power --method fixed --baseline-rate 0.08 --n-per-variant 10000
  ablift power --method fixed --baseline-rate 0.08 --n-total 20000 --expected-split 0.9,0.1 --relative-mde 0.1
  ablift power --method fixed --metric arpu --baseline-mean 12.5 --baseline-sd 25 --n-per-variant 20000
  ablift power --method fixed --metric arpu --baseline-mean 0 --baseline-sd 5 --n-per-variant 20000 --absolute-mde 0.2
  ablift power --method sequential --baseline-rate 0.04 --n-per-variant 50000 --relative-mde 0.1
  ablift power --method fixed --baseline-rate 0.04 --n-per-variant 3000 --icc 0.02 --cluster-size 25
"""


@click.command(cls=HintedCommand, epilog=POWER_EPILOG)
@click.option(
    "--metric",
    type=click.Choice(["conversion_rate", "arpu"]),
    default="conversion_rate",
    show_default=True,
)
@click.option(
    "--method",
    type=click.Choice(["fixed", "sequential"]),
    default=None,
    help="Required. 'fixed' is the classic single-look test; 'sequential' matches mSPRT analysis. "
    "For 'bayesian' or 'group-sequential' plans, use 'ablift duration'.",
)
@click.option(
    "--n-per-variant",
    type=int,
    default=None,
    help="Users per variant (equal split; mutually exclusive with --n-total).",
)
@click.option(
    "--n-total",
    type=int,
    default=None,
    help="Total users across all variants (required with --expected-split; mutually exclusive with --n-per-variant).",
)
@click.option(
    "--expected-split",
    type=str,
    default=None,
    help=(
        "Expected traffic split weights in variant order (control first), as comma-separated "
        "positive numbers (e.g. '0.9,0.1' or '80,10,10'). Use with --n-total."
    ),
)
@click.option(
    "--relative-mde",
    type=float,
    default=None,
    help="Relative lift to detect (e.g. 0.1 for +10%). Give it to get the power.",
)
@click.option(
    "--absolute-mde",
    type=float,
    default=None,
    help=(
        "Difference to detect in metric units (a rate difference, or a difference in means); "
        "instead of --relative-mde, and defined at --baseline-mean 0. Give it to get the power."
    ),
)
@click.option(
    "--power",
    "target_power",
    type=float,
    default=None,
    help="Target power. Give it (or neither) to get the minimum detectable lift. [default: 0.8]",
)
@click.option("--baseline-rate", type=float, default=None, help="Baseline conversion rate.")
@click.option("--baseline-mean", type=float, default=None, help="Baseline ARPU mean.")
@click.option("--baseline-sd", type=float, default=None, help="Baseline ARPU standard deviation.")
@click.option("--baseline-cv", type=float, default=None, help="Baseline ARPU sd / mean.")
@click.option("--n-variants", type=int, default=2, show_default=True, help="Including control.")
@click.option("--alpha", type=float, default=0.05, show_default=True, help="Family-wise alpha.")
@click.option(
    "--sequential-tau",
    type=float,
    default=None,
    help=(
        "mSPRT mixing parameter (sequential only). Defaults to 10% of the average planned "
        "rate or mean (the baseline and the baseline with the MDE applied)."
    ),
)
@click.option(
    "--cuped-r-squared",
    type=float,
    default=None,
    help=(
        "Expected CUPED variance-reduction R^2 in [0, 1) (e.g. 0.3 for 30% variance reduction); "
        "scales variance by (1 - R^2). [default: 0.0]"
    ),
)
@click.option("--icc", type=float, default=None, help=_CLUSTER_HELP["icc"])
@click.option("--cluster-size", type=float, default=None, help=_CLUSTER_HELP["cluster_size"])
@click.option("--cluster-size-cv", type=float, default=None, help=_CLUSTER_HELP["cluster_size_cv"])
@click.option(
    "--output",
    "output_path",
    type=click.Path(allow_dash=True),
    default=None,
    help="Path to output JSON. If omitted or '-', writes to stdout.",
)
@click.option(
    "--no-config",
    "no_config",
    is_flag=True,
    help="Ignore [tool.ablift] in ./pyproject.toml (its cuped_r_squared planning default).",
)
def power(
    metric: str,
    method: str | None,
    n_per_variant: int | None,
    n_total: int | None,
    expected_split: str | None,
    relative_mde: float | None,
    absolute_mde: float | None,
    target_power: float | None,
    baseline_rate: float | None,
    baseline_mean: float | None,
    baseline_sd: float | None,
    baseline_cv: float | None,
    n_variants: int,
    alpha: float,
    sequential_tau: float | None,
    cuped_r_squared: float | None,
    icc: float | None,
    cluster_size: float | None,
    cluster_size_cv: float | None,
    output_path: str | None,
    no_config: bool,
) -> None:
    """Power for a sample size, or the smallest lift it detects."""
    from .planning import _resolve_split
    from .power import power_analysis

    config, config_source = _load_project_config(use_config=not no_config)

    if method is None:
        raise _missing_method_error(("sequential", "fixed"))
    if (n_per_variant is None) == (n_total is None):
        raise click.UsageError("Give exactly one of --n-per-variant or --n-total.")
    _reject_path_clashes([("--output", output_path)], reads_config=not no_config)
    parsed_expected_split = (
        _parse_positional_expected_split(expected_split) if expected_split is not None else None
    )
    if parsed_expected_split is not None:
        if n_per_variant is not None:
            raise click.UsageError("Use --n-total (not --n-per-variant) with --expected-split.")
        if n_variants < 2:
            raise click.ClickException(
                "n_variants must be at least 2 (control plus one treatment)."
            )
        try:
            _resolve_split(parsed_expected_split, n_variants)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    if relative_mde is not None and absolute_mde is not None:
        raise click.UsageError("Specify either --relative-mde or --absolute-mde, not both.")
    if target_power is not None and (relative_mde is not None or absolute_mde is not None):
        flag = "--relative-mde" if relative_mde is not None else "--absolute-mde"
        raise click.UsageError(
            f"Give {flag} to get the power, or --power to get the detectable lift, not both."
        )
    if sequential_tau is not None and method != "sequential":
        raise click.UsageError("--sequential-tau only applies to --method sequential.")
    wrong = (
        [
            ("--baseline-mean", baseline_mean),
            ("--baseline-sd", baseline_sd),
            ("--baseline-cv", baseline_cv),
        ]
        if metric == "conversion_rate"
        else [("--baseline-rate", baseline_rate)]
    )
    unused = [flag for flag, value in wrong if value is not None]
    if unused:
        raise click.UsageError(f"Not used by --metric {metric}: {', '.join(unused)}.")
    if metric == "conversion_rate" and baseline_rate is None:
        raise click.UsageError("Missing --baseline-rate.")
    if metric == "arpu" and (
        baseline_mean is None or (baseline_sd is None) == (baseline_cv is None)
    ):
        raise click.UsageError(
            "--metric arpu needs --baseline-mean and one of --baseline-sd or --baseline-cv."
        )

    cluster_design = _cluster_design(icc, cluster_size, cluster_size_cv)
    resolved_cuped_r2 = cuped_r_squared
    if resolved_cuped_r2 is None:
        resolved_cuped_r2 = float(config.get("cuped_r_squared") or 0.0)

    try:
        result = power_analysis(
            metric=metric,
            method=method,
            n_per_variant=n_per_variant,
            n_total=n_total,
            expected_split=parsed_expected_split,
            relative_mde=relative_mde,
            absolute_mde=absolute_mde,
            power=None
            if relative_mde is not None or absolute_mde is not None
            else (0.8 if target_power is None else target_power),
            baseline_rate=baseline_rate,
            baseline_mean=baseline_mean,
            baseline_sd=baseline_sd,
            baseline_cv=baseline_cv,
            n_variants=n_variants,
            alpha=alpha,
            sequential_tau=sequential_tau,
            cuped_r_squared=resolved_cuped_r2,
            cluster_design=cluster_design,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    rendered = json.dumps(
        {"schema_version": SCHEMA_VERSION, **asdict(result), "config_source": config_source},
        indent=2,
    )
    if output_path:
        _write_text(output_path, rendered + "\n")
    else:
        click.echo(rendered)

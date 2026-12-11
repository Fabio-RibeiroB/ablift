"""CLI inputs: help sections, option parsers, ``[tool.ablift]`` config, and payload loading.

Kept free of numpy, openpyxl, and engine imports so ``ablift --help`` starts fast.
"""

from __future__ import annotations

import json
import math
import sys
import tomllib
from collections.abc import Callable, Sequence
from difflib import get_close_matches
from pathlib import Path
from typing import Any

import click

from .jsonio import decode_utf8, loads_json
from .models import BAYESIAN_POLICY_KEYS

# A tabular input's rows, and how to build the analysis payload from them (or from the same
# rows reassigned to arms, for --aa-resamples).
Rows = Sequence[dict[str, Any]]
TableSource = tuple[Rows, Callable[[Rows], dict[str, Any]]]

# `--help` sections for commands with many options. Order here is the order in --help.
IO = "Input/Output"
METHOD = "Method"
ASSUMPTIONS = "Planning assumptions"
FIXED_SEQ = "Fixed and sequential"
BAYES = "Bayesian"
SEQ = "Sequential"
GROUP_SEQ = "Group-sequential"
VR = "Variance reduction"
ROBUST = "Robustness"
RECS = "Recommendations"
HELP_SECTIONS: tuple[str, ...] = (
    IO,
    METHOD,
    ASSUMPTIONS,
    FIXED_SEQ,
    SEQ,
    GROUP_SEQ,
    BAYES,
    VR,
    ROBUST,
    RECS,
)


class SectionedOption(click.Option):
    """A Click option that names the ``--help`` section it is listed under."""

    def __init__(self, *args: Any, help_section: str, **kwargs: Any) -> None:
        if help_section not in HELP_SECTIONS:
            raise ValueError(f"Unknown help section {help_section!r}; add it to HELP_SECTIONS.")
        super().__init__(*args, **kwargs)
        self.help_section = help_section


def _option(section: str, *param_decls: str, **attrs: Any):
    """``click.option`` for a ``SectionedCommand``: ``section`` picks its ``--help`` heading."""
    return click.option(*param_decls, cls=SectionedOption, help_section=section, **attrs)


# Each command keeps one name for its metric flag; the other commands' name gets a pointer.
_METRIC_FLAG_HINTS = {
    ("analyze", "--metric"): "--primary-metric",
    ("duration", "--primary-metric"): "--metric",
    ("power", "--primary-metric"): "--metric",
}


def _metric_flag_hint(command: str, flag: str) -> str | None:
    """The message for ``flag`` on ``command`` when it is another command's metric flag."""
    canonical = _METRIC_FLAG_HINTS.get((command, flag))
    if canonical is None:
        return None
    owners = " and ".join(f"'{name}'" for (name, _), k in _METRIC_FLAG_HINTS.items() if k == flag)
    return (
        f"No such option: {flag}. 'ablift {command}' sets its metric with {canonical}; "
        f"{flag} is the flag for {owners}."
    )


class HintedCommand(click.Command):
    """A command that points at the right metric flag when given another command's."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        try:
            return super().parse_args(ctx, args)
        except click.NoSuchOption as exc:
            message = _metric_flag_hint(self.name or "", exc.option_name)
            if message is None:
                raise
            raise click.NoSuchOption(exc.option_name, message=message, ctx=ctx) from None


class SectionedCommand(HintedCommand):
    """A command whose ``--help`` lists options under ``HELP_SECTIONS`` headings.

    Declare options with ``_option(SECTION, "--flag", ...)``; anything else, such as
    ``--help``, is listed last under "Options".
    """

    def format_options(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        rows: dict[str, list[tuple[str, str]]] = {}
        for param in self.get_params(ctx):
            record = param.get_help_record(ctx)
            if record is not None:
                section = getattr(param, "help_section", "Options")
                rows.setdefault(section, []).append(record)
        for title in (*HELP_SECTIONS, "Options"):
            if title in rows:
                with formatter.section(title):
                    formatter.write_dl(rows[title])


_ATOMIC_MERGE_KEYS = {"expected_split", "priors", "rope", "relative_rope"}

# Mutually exclusive settings: one given at a higher-precedence layer (CLI over input over
# config) replaces the other from lower layers. Both given in one layer stays an error.
_EXCLUSIVE_PAIRS = {
    "max_expected_loss": "max_relative_expected_loss",
    "max_relative_expected_loss": "max_expected_loss",
    "rope": "relative_rope",
    "relative_rope": "rope",
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if (
            key not in _ATOMIC_MERGE_KEYS
            and isinstance(value, dict)
            and isinstance(merged.get(key), dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        elif value is not None:
            merged[key] = value
            other = _EXCLUSIVE_PAIRS.get(key)
            if other is not None and override.get(other) is None:
                merged.pop(other, None)
    return merged


def _parse_finite_cli_float(raw: str, label: str, *, positive: bool = False) -> float:
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"Invalid {label} {raw!r}: must be numeric.") from None
    if not math.isfinite(value) or (positive and value <= 0.0):
        qual = "positive finite" if positive else "finite"
        raise ValueError(f"Invalid {label} {raw!r}: must be a {qual} number.")
    return value


def _parse_prior_beta_option(raw: str) -> dict[str, dict[str, float]]:
    """Parse --prior-beta 'ALPHA,BETA' into {'beta': {'alpha_prior': ..., 'beta_prior': ...}}."""
    text = raw.strip()
    if not text:
        raise ValueError("--prior-beta cannot be empty; expected 'ALPHA,BETA' (e.g. '2,18').")
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 2 or any(not part for part in parts):
        raise ValueError(
            f"Malformed --prior-beta {raw!r}: expected 'ALPHA,BETA' with 2 positive numbers."
        )
    alpha_prior = _parse_finite_cli_float(parts[0], "alpha_prior in --prior-beta", positive=True)
    beta_prior = _parse_finite_cli_float(parts[1], "beta_prior in --prior-beta", positive=True)
    return {"beta": {"alpha_prior": alpha_prior, "beta_prior": beta_prior}}


def _parse_prior_nig_option(raw: str) -> dict[str, dict[str, float]]:
    """Parse --prior-nig 'MU0,KAPPA0,ALPHA0,BETA0' into {'nig': {...}}."""
    text = raw.strip()
    if not text:
        raise ValueError(
            "--prior-nig cannot be empty; expected 'MU0,KAPPA0,ALPHA0,BETA0' (e.g. '10,1,2,50')."
        )
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != 4 or any(not part for part in parts):
        raise ValueError(
            f"Malformed --prior-nig {raw!r}: expected 'MU0,KAPPA0,ALPHA0,BETA0' with 4 numbers."
        )
    mu0 = _parse_finite_cli_float(parts[0], "mu0 in --prior-nig")
    kappa0 = _parse_finite_cli_float(parts[1], "kappa0 in --prior-nig", positive=True)
    alpha0 = _parse_finite_cli_float(parts[2], "alpha0 in --prior-nig", positive=True)
    beta0 = _parse_finite_cli_float(parts[3], "beta0 in --prior-nig", positive=True)
    return {"nig": {"mu0": mu0, "kappa0": kappa0, "alpha0": alpha0, "beta0": beta0}}


def _parse_rope_option(raw: str, *, flag: str = "--rope") -> list[float]:
    """Parse --rope / --relative-rope 'HALF' -> [-HALF, HALF] or 'LOW,HIGH' -> [LOW, HIGH]."""
    text = raw.strip()
    example = "0.02" if flag == "--relative-rope" else "0.005"
    if not text:
        raise ValueError(
            f"{flag} cannot be empty; expected 'HALF' (e.g. '{example}') or "
            f"'LOW,HIGH' (e.g. '-{example},{example}')."
        )
    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise ValueError(
            f"Malformed {flag} {raw!r}: expected 'HALF' or 'LOW,HIGH' with finite numbers."
        )
    if len(parts) == 1:
        half = _parse_finite_cli_float(parts[0], f"{flag} half-width", positive=True)
        return [-half, half]
    if len(parts) == 2:
        low = _parse_finite_cli_float(parts[0], f"low bound in {flag}")
        high = _parse_finite_cli_float(parts[1], f"high bound in {flag}")
        if not (low <= 0.0 < high):
            raise ValueError(
                f"{flag} requires LOW <= 0 < HIGH (practical equivalence around 0 with a positive "
                f"minimum meaningful lift), got [{low}, {high}]."
            )
        return [low, high]
    raise ValueError(f"Malformed {flag} {raw!r}: expected 'HALF' or 'LOW,HIGH'.")


def _parse_expected_split_option(raw: str) -> list[float] | dict[str, float]:
    """Parse --expected-split into a list of weights or a variant-name mapping."""
    text = raw.strip()
    if not text:
        raise ValueError("--expected-split cannot be empty.")

    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise ValueError(f"Malformed --expected-split {raw!r}: empty entry between commas.")

    has_eq = ["=" in part for part in parts]
    if any(has_eq) and not all(has_eq):
        raise ValueError(
            f"Malformed --expected-split {raw!r}: cannot mix positional weights and name=weight pairs."
        )

    if all(has_eq):
        mapping: dict[str, float] = {}
        for part in parts:
            pieces = part.split("=")
            if len(pieces) != 2:
                raise ValueError(
                    f"Malformed --expected-split entry {part!r}: expected 'name=weight'."
                )
            name, weight_str = pieces[0].strip(), pieces[1].strip()
            if not name or not weight_str:
                raise ValueError(
                    f"Malformed --expected-split entry {part!r}: expected 'name=weight'."
                )
            if name in mapping:
                raise ValueError(f"Duplicate variant name {name!r} in --expected-split.")
            try:
                weight = float(weight_str)
            except ValueError:
                raise ValueError(
                    f"Invalid weight {weight_str!r} for variant {name!r} in --expected-split: "
                    "must be numeric."
                ) from None
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError(
                    f"Invalid weight {weight_str!r} for variant {name!r} in --expected-split: "
                    "must be a finite positive number."
                )
            mapping[name] = weight
        return mapping

    weights: list[float] = []
    for part in parts:
        try:
            weight = float(part)
        except ValueError:
            raise ValueError(
                f"Invalid weight {part!r} in --expected-split: must be numeric."
            ) from None
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError(
                f"Invalid weight {part!r} in --expected-split: must be a finite positive number."
            )
        weights.append(weight)
    return weights


# Every `[tool.ablift]` key and the TOML value types it takes. Deeper checks (ranges,
# nested fields) happen where each value is used, as for the same value in JSON input.
_NUMBER = ("int", "float")
_CONFIG_KEY_TYPES: dict[str, tuple[str, ...]] = {
    "experiment_name": ("str",),
    "method": ("str",),
    "primary_metric": ("str",),
    "quantile": _NUMBER,
    "alpha": _NUMBER,
    "correction": ("str",),
    "secondary_correction": ("str",),
    "sequential_tau": _NUMBER,
    "samples": ("int",),
    "random_seed": ("int",),
    "priors": ("table",),
    "rope": ("array", "table"),
    "relative_rope": ("array",),
    "non_inferiority_margin": _NUMBER,
    "expected_split": ("array", "table"),
    "guardrails": ("array",),
    "secondary_metrics": ("array",),
    "decision_policy": ("table",),
    "columns": ("str", "table"),
    "cuped_r_squared": _NUMBER,
    "cuped_folds": ("int",),
    "cuped_missing": ("str",),
    "winsorize": _NUMBER,
    "winsorize_covariates": ("bool",),
    "bootstrap_samples": ("int",),
    "covariate_column": ("str",),
    "stratum_column": ("str",),
}


def _toml_type(value: Any) -> str:
    """The TOML type name of a value ``tomllib`` parsed."""
    if isinstance(value, bool):
        return "bool"
    for py_type, name in ((int, "int"), (float, "float"), (str, "str"), (list, "array")):
        if isinstance(value, py_type):
            return name
    return "table" if isinstance(value, dict) else "datetime"


def _load_project_config(use_config: bool = True) -> tuple[dict[str, Any], str | None]:
    """Return the validated ``[tool.ablift]`` from ``./pyproject.toml`` and the file's path.

    The path is ``None`` when config is disabled, the file is missing, or it has no
    ``[tool.ablift]`` table, so callers can report exactly where settings came from. A file
    that does not parse, or a ``[tool.ablift]`` with an unknown key or a wrongly typed value,
    exits 1 naming the file and the key.
    """
    if not use_config:
        return {}, None
    pyproject_path = Path.cwd() / "pyproject.toml"
    if not pyproject_path.is_file():
        return {}, None

    def fail(problem: str) -> click.ClickException:
        return click.ClickException(f"{pyproject_path}: {problem}. Fix it or pass --no-config.")

    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise fail(f"could not parse it: {exc}") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise fail(f"could not read it: {exc}") from exc
    tool = data.get("tool", {})
    if not isinstance(tool, dict):
        raise fail(f"'tool' must be a table, got {_toml_type(tool)}")
    if "ablift" not in tool:
        return {}, None
    config = tool["ablift"]
    if not isinstance(config, dict):
        raise fail(f"'tool.ablift' must be a table, got {_toml_type(config)}")
    if "decision_thresholds" in config:
        raise fail(
            "[tool.ablift.decision_thresholds] was removed: use [tool.ablift.decision_policy], "
            "which takes the same threshold fields and turns recommendations on"
        )
    unknown = sorted(set(config) - set(_CONFIG_KEY_TYPES))
    if unknown:
        named = []
        for key in unknown:
            close = get_close_matches(key, _CONFIG_KEY_TYPES, n=1)
            named.append(f"{key!r} (did you mean {close[0]!r}?)" if close else repr(key))
        raise fail(
            f"[tool.ablift] has unknown key(s) {', '.join(named)} "
            f"(expected any of: {', '.join(_CONFIG_KEY_TYPES)})"
        )
    for key, value in config.items():
        allowed = _CONFIG_KEY_TYPES[key]
        if _toml_type(value) not in allowed:
            raise fail(
                f"[tool.ablift] {key} must be {' or '.join(allowed)}, "
                f"got {_toml_type(value)} {value!r}"
            )
        if isinstance(value, int) and abs(value) > sys.float_info.max:
            raise fail(f"[tool.ablift] {key} is too large a number")
    block = config.get("decision_policy")
    if block is not None and all(
        block.get(k) is not None for k in ("max_expected_loss", "max_relative_expected_loss")
    ):
        raise fail(
            "[tool.ablift.decision_policy] sets both max_expected_loss and "
            "max_relative_expected_loss; specify one, not both"
        )
    return config, str(pyproject_path.resolve())


def _read_stdin() -> str:
    raw = decode_utf8(click.get_binary_stream("stdin").read()).lstrip("\ufeff")
    if not raw.strip():
        raise ValueError("Stdin input is empty.")
    return raw


def _read_csv_file(path: str) -> str:
    return decode_utf8(Path(path).read_bytes())


def loads_json_input(raw: str) -> Any:
    """``loads_json`` for an input table, naming CSV that was read as JSON as such."""
    try:
        return loads_json(raw)
    except json.JSONDecodeError as exc:
        head = raw.lstrip()
        first_line = head[: head.find("\n")] if "\n" in head else head
        if exc.pos == len(raw) - len(head) and "," in first_line:
            raise ValueError(
                f"Input is not JSON: it starts with {first_line[:60]!r}, which looks like CSV. "
                "Pass --input-format csv, or give the file a .csv extension."
            ) from exc
        raise


def _validate_sheet_option(
    input_path: str | None, input_format: str | None, sheet: str | None
) -> None:
    if sheet is None:
        return
    if input_path is None:
        raise click.UsageError("--sheet requires --input with an .xlsx/.xlsm file.")
    if input_path == "-":
        raise click.UsageError("--sheet cannot be used when reading from stdin.")
    if input_format is not None or Path(input_path).suffix.lower() not in {".xlsx", ".xlsm"}:
        raise click.UsageError("--sheet is only supported for .xlsx/.xlsm input.")


def _merge_json_payload(
    input_payload: Any, config_payload: dict[str, Any], defaults: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(input_payload, dict):
        raise ValueError("JSON input must be an object with a 'variants' or 'strata' list.")
    input_variants = input_payload.get("variants")
    input_strata = input_payload.get("strata")
    input_has_shares = (
        isinstance(input_variants, list)
        and any(
            isinstance(row, dict) and row.get("expected_share") is not None
            for row in input_variants
        )
    ) or (
        isinstance(input_strata, list)
        and any(
            isinstance(st, dict)
            and isinstance(st.get("variants"), list)
            and any(
                isinstance(row, dict) and row.get("expected_share") is not None
                for row in st["variants"]
            )
            for st in input_strata
        )
    )
    effective_config = config_payload
    if (
        input_has_shares
        and input_payload.get("expected_split") is None
        and "expected_split" in config_payload
    ):
        effective_config = {k: v for k, v in config_payload.items() if k != "expected_split"}

    payload = _deep_merge(effective_config, _deep_merge(input_payload, defaults))
    if defaults.get("expected_split") is not None:
        if isinstance(payload.get("variants"), list):
            payload["variants"] = [
                {k: v for k, v in row.items() if k != "expected_share"}
                if isinstance(row, dict)
                else row
                for row in payload["variants"]
            ]
        if isinstance(payload.get("strata"), list):
            payload["strata"] = [
                {
                    **st,
                    "variants": [
                        {k: v for k, v in row.items() if k != "expected_share"}
                        if isinstance(row, dict)
                        else row
                        for row in st["variants"]
                    ],
                }
                if isinstance(st, dict) and isinstance(st.get("variants"), list)
                else st
                for st in payload["strata"]
            ]
    payload.setdefault("input_interpretation", {"source_type": "json"})
    return payload


def _reject_row_only_options_for_json(merged_defaults: dict[str, Any]) -> None:
    from .connectors import UsageOptionError

    if merged_defaults.get("winsorize") is not None:
        raise UsageOptionError(
            "--winsorize requires row-level ARPU CSV/XLSX input; aggregated JSON inputs have no rows to cap."
        )
    if merged_defaults.get("winsorize_covariates") is not None and (
        merged_defaults.get("winsorize_covariates") is not False
    ):
        raise UsageOptionError(
            "--winsorize-covariates requires row-level ARPU CSV/XLSX input with --covariate-column."
        )
    if merged_defaults.get("bootstrap_samples") is not None:
        raise UsageOptionError(
            "--bootstrap-samples requires row-level ARPU CSV/XLSX input; aggregated JSON inputs have no rows to resample."
        )
    if merged_defaults.get("columns") is not None:
        raise UsageOptionError(
            "--columns only applies to CSV/XLSX input; JSON input names its fields already."
        )
    if merged_defaults.get("covariate_column") is not None:
        raise UsageOptionError(
            "--covariate-column requires row-level CSV/XLSX input; for JSON inputs, supply "
            "covariate_sum, covariate_sum_squares, and outcome_covariate_sum (or covariate_sums, "
            "covariate_gram, and outcome_covariate_sums for multiple covariates) per variant."
        )
    if merged_defaults.get("cuped_folds") is not None:
        raise UsageOptionError(
            "--cuped-folds requires row-level CSV/XLSX input with --covariate-column; "
            "aggregated JSON inputs have no rows to cross-fit."
        )
    if merged_defaults.get("cuped_missing") not in (None, "error"):
        raise UsageOptionError(
            "--cuped-missing applies only to row-level CSV/XLSX input with --covariate-column."
        )
    if merged_defaults.get("stratum_column") is not None:
        raise UsageOptionError(
            "--stratum-column applies to CSV/XLSX input; for JSON inputs, supply top-level 'strata'."
        )


def _drop_unused_method_settings(
    settings: dict[str, Any], method: str, *, bootstrap: bool, cuped_cross_fit: bool = False
) -> dict[str, Any]:
    """Drop method-scoped settings the effective method would not use.

    Applied to ``[tool.ablift]`` project defaults (e.g. ``samples`` for Bayesian runs) and
    to an input file whose method ``--method`` overrides: neither is an explicit request
    for this run, so neither may trip the engine's method-scoped rejections.
    """
    unused: set[str] = set()
    if method != "bayesian":
        unused.update({"samples", "priors"})
        if not bootstrap and not cuped_cross_fit:
            unused.add("random_seed")
    if method != "sequential":
        unused.add("sequential_tau")
        # Only sequential mode has the e-values e-BH needs; Bayesian mode takes no correction.
        if method == "bayesian" or settings.get("correction") == "ebh":
            unused.add("correction")
        if method == "bayesian":
            unused.add("secondary_correction")
        # Group-sequential boundaries take a per-comparison alpha: Bonferroni or none.
        if method == "group-sequential" and settings.get("correction") in {"holm", "bh"}:
            unused.add("correction")
    kept = {k: v for k, v in settings.items() if k not in unused}
    policy = kept.get("decision_policy")
    if method != "bayesian" and isinstance(policy, dict):
        # The thresholds only Bayesian recommendations read; whether one is on stays.
        kept["decision_policy"] = {k: v for k, v in policy.items() if k not in BAYESIAN_POLICY_KEYS}
    if method != "sequential":
        # Statistical guardrails and secondary metrics carry their own sequential_tau. A
        # threshold guardrail keeps it, so the engine still rejects it as malformed.
        for key in ("guardrails", "secondary_metrics"):
            if isinstance(kept.get(key), list):
                kept[key] = [_drop_submetric_tau(entry) for entry in kept[key]]
    return kept


def _payload_has_cuped(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    variants = payload.get("variants")
    if not isinstance(variants, list):
        return False
    return any(
        isinstance(v, dict)
        and (
            v.get("covariate_sum") is not None
            or v.get("covariate_sum_squares") is not None
            or v.get("outcome_covariate_sum") is not None
            or v.get("covariate_sums") is not None
            or v.get("covariate_gram") is not None
            or v.get("outcome_covariate_sums") is not None
        )
        for v in variants
    )


_VALID_METRICS = frozenset({"conversion_rate", "arpu", "ratio"})


def _filter_config_priors(priors: Any, *, primary_metric: str, has_cuped: bool) -> Any:
    """Narrow ``[tool.ablift.priors]`` to the family used by this run.

    Allows a project's ``pyproject.toml`` to declare both ``[tool.ablift.priors.beta]``
    and ``[tool.ablift.priors.nig]`` without breaking runs of the other metric family or
    ratio metrics. ``priors.nig`` from project config only auto-applies to ``arpu``
    (raw or CUPED ARPU) and never to CUPED ``conversion_rate``, because currency-scale
    ARPU priors do not match 0-1 proportions; use explicit JSON ``priors.nig`` or
    ``--prior-nig`` for CUPED conversion rate. Malformed values (non-dict, empty, or
    unknown keys) are returned unchanged so engine validation reports them clearly.
    """
    if not isinstance(priors, dict) or not priors or not set(priors).issubset({"beta", "nig"}):
        return priors
    if primary_metric == "arpu":
        key = "nig"
    elif primary_metric == "conversion_rate" and not has_cuped:
        key = "beta"
    else:
        return None
    return {key: priors[key]} if key in priors else None


def _filter_config_rope(
    rope: Any, *, effective_metric: str, config_primary_metric: str | None
) -> Any:
    """Scope ``[tool.ablift]`` ``rope`` to the active metric's unit.

    Supports either a per-metric ``[tool.ablift.rope]`` table (keys subset of
    ``{"conversion_rate", "arpu", "ratio"}``) or a flat ``[low, high]`` list.
    A flat list only applies when ``effective_metric`` matches the config's
    ``primary_metric`` (defaulting to ``"conversion_rate"``), so a conversion-rate
    ROPE never leaks into ARPU or ratio runs. Malformed table shapes (empty dict or
    unknown metric keys) raise a clear ``ValueError`` rather than being silently dropped.
    """
    if isinstance(rope, dict):
        if not rope:
            raise ValueError(
                "[tool.ablift.rope] cannot be empty; specify at least one metric "
                "('conversion_rate', 'arpu', or 'ratio')."
            )
        unknown = sorted(str(k) for k in set(rope) - _VALID_METRICS)
        if unknown:
            raise ValueError(
                f"[tool.ablift.rope] contains unknown metric key(s): {', '.join(unknown)}. "
                "Expected 'conversion_rate', 'arpu', or 'ratio'."
            )
        return rope.get(effective_metric)
    if isinstance(rope, (list, tuple)):
        target_metric = config_primary_metric or "conversion_rate"
        return rope if effective_metric == target_metric else None
    return rope


def _drop_submetric_tau(entry: Any) -> Any:
    if isinstance(entry, dict) and entry.get("variants") is not None:
        return {k: v for k, v in entry.items() if k != "sequential_tau"}
    return entry


def _resolve_input(input_arg: str | None, input_opt: str | None) -> str | None:
    """Return the positional INPUT or its ``--input`` alias; both given is a usage error."""
    if input_arg is not None and input_opt is not None:
        raise click.UsageError("Specify input as a positional INPUT or --input, not both.")
    return input_arg if input_arg is not None else input_opt


# analyze runs no method by default: the method decides what every number means (AGENTS.md).
MISSING_METHOD_ERROR = (
    "analyze needs a method: pass --method bayesian, sequential, group-sequential or fixed, "
    'or set "method" in the input JSON or method in [tool.ablift] (pyproject.toml). When '
    "unsure, use sequential, which stays valid at any look cadence."
)


def _require_method(*sources: Any) -> str:
    """The first method given, in order of precedence; exit 2 when no source gave one."""
    method = next((m for m in sources if m is not None), None)
    if method is None:
        raise click.UsageError(MISSING_METHOD_ERROR)
    return str(method)


def _resolve_analyze_input(input_arg: str | None, input_opt: str | None) -> str:
    """Return the input path for ``ablift analyze``; ``'-'`` means stdin.

    Stdin is read only when asked for with ``-``. Reading it implicitly would hang
    callers such as agents and CI jobs whose stdin is an open pipe that never closes.
    """
    path = _resolve_input(input_arg, input_opt)
    if path is None:
        raise click.UsageError(
            "Missing input. Pass an INPUT path or --input FILE, "
            "or '-' to read stdin (e.g. cat data.csv | ablift analyze -)."
        )
    return path


def _stdin_format(raw: str, input_format: str | None) -> str:
    """``--input-format`` if given, else JSON when stdin starts with ``{`` or ``[``."""
    return input_format or ("json" if raw.lstrip().startswith(("{", "[")) else "csv")


def _load_analysis_payload(
    *,
    input_path: str,
    input_format: str | None,
    sheet: str | None,
    defaults: dict[str, Any],
    config_payload: dict[str, Any],
    config_source: str | None = None,
) -> tuple[dict[str, Any], TableSource | None]:
    """The analysis payload, and for CSV/XLSX/stdin tables the rows it was built from."""
    from .connectors import (
        ColumnMapping,
        UsageOptionError,
        build_payload_from_rows,
        read_csv_text,
        read_table,
        resolve_column_mapping,
    )

    bootstrap = defaults.get("bootstrap_samples") is not None
    cuped_cross_fit = (
        defaults.get("cuped_folds") is not None or config_payload.get("cuped_folds") is not None
    )
    # A [tool.ablift] column mapping is a default for tables only: --columns replaces it
    # whole, and JSON input ignores it, as it names its fields already. cuped_r_squared is
    # a planning default for duration/power only.
    config_columns = config_payload.get("columns")
    config_payload = {
        k: v for k, v in config_payload.items() if k not in {"columns", "cuped_r_squared"}
    }
    config_method = config_payload.get("method")
    config_primary_metric = (
        str(config_payload["primary_metric"])
        if config_payload.get("primary_metric") is not None
        else None
    )

    def reject_config_recommendation(method: str, input_policy: Any = None) -> None:
        """Name the config when only its decision_policy turns on what the method lacks."""
        if (
            method != "group-sequential"
            or defaults.get("decision_policy") is not None
            or input_policy is not None
        ):
            return
        policy = config_payload.get("decision_policy")
        if isinstance(policy, dict) and policy.get("enabled", True) is True:
            raise click.ClickException(
                f"{config_source or 'pyproject.toml'}: [tool.ablift.decision_policy] turns on "
                "recommendations, which method 'group-sequential' does not support yet. Pass "
                "--no-recommend to run without one, or --no-config to skip the project config."
            )

    def load_json(raw: str) -> dict[str, Any]:
        _reject_row_only_options_for_json(_deep_merge(config_payload, defaults))
        input_payload = loads_json_input(raw)
        if not isinstance(input_payload, dict):
            raise ValueError("Input must be a JSON object.")
        input_method = input_payload.get("method")
        method = _require_method(defaults.get("method"), input_method, config_method)
        reject_config_recommendation(method, input_payload.get("decision_policy"))
        if defaults.get("method") is not None and input_method not in {None, method}:
            # Like `duration`: --method overrides the file's method, so the file's settings
            # scoped to its own method were written for a different run.
            input_payload = _drop_unused_method_settings(
                input_payload, method, bootstrap=bootstrap, cuped_cross_fit=cuped_cross_fit
            )
        scoped = _drop_unused_method_settings(
            config_payload, method, bootstrap=bootstrap, cuped_cross_fit=cuped_cross_fit
        )
        input_metric = input_payload.get("primary_metric")
        effective_metric = str(
            defaults.get("primary_metric")
            or input_metric
            or config_primary_metric
            or "conversion_rate"
        )
        if method == "bayesian" and "priors" in scoped:
            filtered_priors = _filter_config_priors(
                scoped["priors"],
                primary_metric=effective_metric,
                has_cuped=_payload_has_cuped(input_payload),
            )
            if filtered_priors is None:
                scoped = {k: v for k, v in scoped.items() if k != "priors"}
            else:
                scoped = {**scoped, "priors": filtered_priors}
        if "rope" in scoped:
            filtered_rope = _filter_config_rope(
                scoped["rope"],
                effective_metric=effective_metric,
                config_primary_metric=config_primary_metric,
            )
            if filtered_rope is None:
                scoped = {k: v for k, v in scoped.items() if k != "rope"}
            else:
                scoped = {**scoped, "rope": filtered_rope}
        return _merge_json_payload(input_payload, scoped, defaults)

    suffix = "" if input_path == "-" else Path(input_path).suffix.lower()
    raw: str | None = None
    if input_path == "-":
        raw = _read_stdin()
        if _stdin_format(raw, input_format) == "json":
            return load_json(raw), None
    elif input_format == "json" or (input_format is None and suffix == ".json"):
        return load_json(Path(input_path).read_text(encoding="utf-8-sig")), None

    # A table has no method field, so --method or [tool.ablift] must give one, checked before
    # the rows are read.
    method = _require_method(defaults.get("method"), config_method)
    reject_config_recommendation(method)
    merged_defaults = _deep_merge(
        _drop_unused_method_settings(
            config_payload, method, bootstrap=bootstrap, cuped_cross_fit=cuped_cross_fit
        ),
        defaults,
    )

    def _scope_tabular_config_settings(payload: dict[str, Any]) -> dict[str, Any]:
        effective_metric = str(payload.get("primary_metric") or "conversion_rate")
        if (
            method == "bayesian"
            and defaults.get("priors") is None
            and payload.get("priors") is not None
        ):
            filtered_priors = _filter_config_priors(
                payload["priors"],
                primary_metric=effective_metric,
                has_cuped=_payload_has_cuped(payload),
            )
            if filtered_priors is None:
                payload.pop("priors", None)
            else:
                payload["priors"] = filtered_priors
        if defaults.get("rope") is None and payload.get("rope") is not None:
            filtered_rope = _filter_config_rope(
                payload["rope"],
                effective_metric=effective_metric,
                config_primary_metric=config_primary_metric,
            )
            if filtered_rope is None:
                payload.pop("rope", None)
            else:
                payload["rope"] = filtered_rope
        return payload

    def column_mapping() -> ColumnMapping | None:
        """The table's column mapping: --columns, else the [tool.ablift] one, if any."""
        if defaults.get("columns") is None and config_columns is not None:
            config = {**merged_defaults, "columns": config_columns}
            return resolve_column_mapping(config, source="[tool.ablift] columns")
        return resolve_column_mapping(merged_defaults)

    def tabular(
        rows: Rows, mapping: ColumnMapping | None, default_name: str
    ) -> tuple[dict[str, Any], TableSource]:
        def build(table: Rows) -> dict[str, Any]:
            payload = _scope_tabular_config_settings(
                build_payload_from_rows(table, defaults=merged_defaults, mapping=mapping)
            )
            if payload.get("experiment_name") in {None, "", "table_input_experiment"}:
                payload["experiment_name"] = default_name
            return payload

        return build(rows), (rows, build)

    def _validate_tabular_cuped_folds(mapping: ColumnMapping | None) -> None:
        folds = merged_defaults.get("cuped_folds")
        if folds is None:
            return
        if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
            raise ValueError(f"--cuped-folds must be an integer >= 2, got {folds!r}.")
        has_cov_in_mapping = mapping is not None and any(
            role == "covariate" or role.startswith("covariate_") for role in mapping.roles
        )
        if merged_defaults.get("covariate_column") is None and not has_cov_in_mapping:
            raise UsageOptionError(
                "--cuped-folds requires --covariate-column (or covariate= in --columns)."
            )

    mapping = column_mapping()
    _validate_tabular_cuped_folds(mapping)
    check_variants = mapping is not None or merged_defaults.get("stratum_column") is None
    if raw is not None:
        rows = read_csv_text(raw, mapping, variants=check_variants)
        return tabular(rows, mapping, "stdin")
    if input_format == "csv":
        rows = read_csv_text(_read_csv_file(input_path), mapping, variants=check_variants)
    elif suffix in {".csv", ".xlsx", ".xlsm"}:
        rows = read_table(input_path, sheet=sheet, mapping=mapping, variants=check_variants)
    else:
        raise click.ClickException("Unsupported analysis input. Use .json, .csv, .xlsx, or .xlsm.")
    return tabular(rows, mapping, Path(input_path).stem)


def _load_duration_request(
    *,
    input_path: str,
    input_format: str | None,
    sheet: str | None,
) -> dict[str, Any]:
    from .connectors import (
        build_duration_request_from_dict,
        build_duration_request_from_rows,
        read_csv_text,
        read_table,
    )

    if input_path == "-":
        raw = _read_stdin()
        if _stdin_format(raw, input_format) == "json":
            return build_duration_request_from_dict(loads_json_input(raw))
        return build_duration_request_from_rows(read_csv_text(raw))

    suffix = Path(input_path).suffix.lower()
    if input_format == "json" or (input_format is None and suffix == ".json"):
        raw = Path(input_path).read_text(encoding="utf-8-sig")
        if not raw.strip():
            raise ValueError("Duration input file is empty.")
        return build_duration_request_from_dict(loads_json_input(raw))
    if input_format == "csv":
        return build_duration_request_from_rows(read_csv_text(_read_csv_file(input_path)))
    return build_duration_request_from_rows(read_table(input_path, sheet=sheet))


def example_payload() -> dict:
    return {
        "experiment_name": "checkout_button_color",
        "method": "sequential",
        "primary_metric": "conversion_rate",
        "alpha": 0.05,
        "variants": [
            {
                "name": "control",
                "visitors": 100000,
                "conversions": 4000,
                "is_control": True,
            },
            {
                "name": "treatment_a",
                "visitors": 100000,
                "conversions": 4200,
                "is_control": False,
            },
        ],
        "guardrails": [
            {
                "name": "bounce_rate",
                "metric": "conversion_rate",
                "direction": "decrease",
                "max_relative_change": 0.03,
                "variants": [
                    {"name": "control", "visitors": 100000, "conversions": 36000},
                    {"name": "treatment_a", "visitors": 100000, "conversions": 36500},
                ],
            },
            {
                "name": "p95_latency_ms",
                "control": 420.0,
                "treatment": 430.0,
                "direction": "decrease",
                "max_relative_change": 0.05,
            },
        ],
        "secondary_metrics": [
            {
                "name": "revenue_per_visitor",
                "metric": "arpu",
                "variants": [
                    {
                        "name": "control",
                        "visitors": 100000,
                        "revenue_sum": 480000.0,
                        "revenue_sum_squares": 28800000.0,
                    },
                    {
                        "name": "treatment_a",
                        "visitors": 100000,
                        "revenue_sum": 505000.0,
                        "revenue_sum_squares": 30500000.0,
                    },
                ],
            }
        ],
    }


_DID_EXAMPLE_PANEL = "\n".join(
    ["unit,period,outcome,treated"]
    + [
        f"{unit},{period},{outcome},{int(treated and period >= 4)}"
        for unit, treated, outcomes in (
            ("leeds", True, (165.86, 155.97, 160.41, 168.70, 170.55, 169.58)),
            ("bristol", True, (129.14, 128.40, 131.43, 136.38, 138.45, 135.04)),
            ("york", True, (120.70, 117.38, 118.95, 131.13, 130.91, 132.07)),
            ("bath", True, (128.29, 123.83, 128.48, 131.11, 134.87, 134.13)),
            ("derby", True, (144.54, 140.00, 144.03, 151.94, 154.09, 154.80)),
            ("crewe", False, (92.36, 81.18, 87.34, 82.23, 93.25, 88.06)),
            ("dover", False, (111.42, 115.72, 118.17, 116.66, 113.38, 113.34)),
            ("exeter", False, (120.21, 113.99, 116.48, 117.43, 121.64, 117.00)),
            ("luton", False, (102.44, 98.29, 102.58, 101.75, 104.91, 101.08)),
            ("poole", False, (165.44, 157.90, 160.75, 159.59, 166.18, 162.44)),
        )
        for period, outcome in enumerate(outcomes, 1)
    ]
)

# What ``ablift example-input TARGET`` prints: JSON for analyze, duration and srm, and a
# balanced CSV panel for did, each ready to pipe into its command.
EXAMPLE_INPUTS: dict[str, str] = {
    "analyze": json.dumps(example_payload(), indent=2),
    "duration": json.dumps(
        {
            "method": "sequential",
            "metric": "conversion_rate",
            "baseline_rate": 0.04,
            "relative_mde": 0.05,
            "daily_traffic": 50000,
            "n_variants": 2,
            "alpha": 0.05,
            "power": 0.8,
        },
        indent=2,
    ),
    "srm": json.dumps(
        {
            "visitors": {"control": 50120, "treatment_a": 49880},
            "expected_split": {"control": 0.5, "treatment_a": 0.5},
        },
        indent=2,
    ),
    "did": _DID_EXAMPLE_PANEL,
}


def _cli_stratum_flag(stratum_column: str | None, columns: str | None) -> str | None:
    """The analyze flag that asked for a stratified analysis, or None."""
    if stratum_column is not None:
        return "--stratum-column"
    for part in (columns or "").split(","):
        role, _, header = part.partition("=")
        if role.strip() == "stratum":
            return f"--columns stratum={header.strip()}"
    return None


def _validate_analyze_method_flags(
    *,
    effective_method: str,
    sequential_tau: float | None,
    prob_threshold: float | None,
    max_expected_loss: float | None,
    samples: int | None,
    random_seed: int | None,
    bootstrap_samples: int | None = None,
    cuped_folds: int | None = None,
    max_relative_expected_loss: float | None = None,
    correction: str | None = None,
    state_path: str | None = None,
    prior_beta: str | None = None,
    prior_nig: str | None = None,
    aa_resamples: int | None = None,
    max_n_total: int | None = None,
    spending: str | None = None,
    validate_only: bool = False,
    force: bool = False,
    recommend: bool | None = None,
    relative_rope: str | None = None,
    primary_metric: str | None = None,
    stratum_flag: str | None = None,
) -> None:
    if sequential_tau is not None and effective_method != "sequential":
        raise click.UsageError(
            f"--sequential-tau only applies to --method sequential, not --method {effective_method}."
        )
    if state_path is not None and effective_method == "fixed":
        raise click.UsageError(
            "--state records the looks of one experiment, so it only applies to --method "
            "sequential, group-sequential or bayesian, not --method fixed (valid for a single "
            "planned look)."
        )
    if effective_method == "group-sequential":
        if state_path is None and not validate_only:
            raise click.UsageError(
                "--method group-sequential needs --state PATH: each look's boundary depends on "
                "the looks before it."
            )
        if force:
            raise click.UsageError(
                "--force does not apply to --method group-sequential: its boundaries assume "
                "every look continues the same test."
            )
        if correction not in (None, "none", "bonferroni"):
            raise click.UsageError(
                f"--correction {correction} does not apply to --method group-sequential, whose "
                "boundaries take a per-comparison alpha; use bonferroni or none."
            )
        if recommend:
            raise click.UsageError(
                "--recommend does not apply to --method group-sequential, which has no "
                "recommendation yet; use --method sequential for one, whose always-valid tests "
                "allow any number of looks."
            )
        if relative_rope is not None:
            raise click.UsageError(
                "--relative-rope does not apply to --method group-sequential, which computes no "
                "relative confidence intervals yet; use --rope (absolute lift)."
            )
    else:
        plan_flags = [
            flag
            for flag, value in (("--max-n-total", max_n_total), ("--spending", spending))
            if value is not None
        ]
        if plan_flags:
            raise click.UsageError(
                f"{', '.join(plan_flags)} only apply to --method group-sequential, not --method "
                f"{effective_method}."
            )
    if (
        relative_rope is not None
        and stratum_flag is not None
        and effective_method not in {"bayesian", "group-sequential"}
    ):
        raise click.UsageError(
            f"--relative-rope with {stratum_flag} needs --method bayesian: stratified --method "
            f"{effective_method} analysis computes no relative confidence intervals yet; use "
            "--rope (absolute lift)."
        )
    if primary_metric == "quantile" and effective_method != "fixed":
        raise click.UsageError(
            f"--primary-metric quantile only applies to --method fixed, not --method "
            f"{effective_method}: analyze the data once, at the planned end."
        )
    if correction not in (None, "none") and effective_method == "bayesian":
        raise click.UsageError(
            f"--correction {correction} only applies to --method sequential or fixed, not "
            "--method bayesian (which reports joint probability_best instead); only "
            "--correction none is accepted there."
        )
    if correction == "ebh" and effective_method != "sequential":
        raise click.UsageError(
            "--correction ebh needs mSPRT e-values, so it only applies to --method sequential; "
            "use --correction bh for false discovery rate control with --method fixed."
        )
    if effective_method != "bayesian":
        bayesian_flags: list[str] = []
        if prob_threshold is not None:
            bayesian_flags.append("--prob-threshold")
        if max_expected_loss is not None:
            bayesian_flags.append("--max-expected-loss")
        if max_relative_expected_loss is not None:
            bayesian_flags.append("--max-relative-expected-loss")
        if samples is not None:
            bayesian_flags.append("--samples")
        seed_used = any(opt is not None for opt in (bootstrap_samples, cuped_folds, aa_resamples))
        if random_seed is not None and not seed_used:
            bayesian_flags.append("--random-seed")
        if prior_beta is not None:
            bayesian_flags.append("--prior-beta")
        if prior_nig is not None:
            bayesian_flags.append("--prior-nig")
        if bayesian_flags:
            joined = ", ".join(bayesian_flags)
            raise click.UsageError(
                f"{joined} only apply to --method bayesian, not --method {effective_method}."
            )


_OUT_OF_MEMORY = (
    "Ran out of memory. Lower --samples or --bootstrap-samples, or pass aggregated "
    "per-variant sums instead of row-level data."
)

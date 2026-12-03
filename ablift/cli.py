from __future__ import annotations

import json
import math
import os
import re
import stat
import sys
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import click

from .models import SCHEMA_VERSION, VariantInput
from .schemas import SCHEMA_NAMES, get_all_schemas, get_schema

ANALYZE_EPILOG = """\b
Examples:
  ablift analyze experiment.csv
  ablift analyze --input experiment.csv
  ablift analyze experiment.csv --method fixed
  ablift analyze experiment.csv --method fixed --correction holm
  ablift analyze day3.csv --method sequential --state checkout.state.json --experiment-name checkout
  ablift analyze experiment.csv --expected-split 0.9,0.1
  ablift analyze experiment.xlsx --sheet Results
  ablift analyze export.csv --columns variant=arm,visitors=users,conversions=orders
  ablift analyze experiment.csv --recommend --prob-threshold 0.9 --max-expected-loss 0.005
  ablift analyze experiment.json --report report.md
  ablift example-input | ablift analyze -
  cat experiment.csv | ablift analyze -
"""


def _utc_now_iso() -> str:
    """Return the current UTC timestamp formatted as YYYY-MM-DDTHH:MM:SSZ."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_text(path: str, content: str) -> None:
    """Write ``content`` to ``path``, or to stdout when ``path`` is ``'-'``."""
    _write_outputs([(path, content)])


def _write_outputs(writes: list[tuple[str, str]]) -> None:
    """Write each ``(path, content)`` pair, where ``'-'`` means stdout.

    Regular files are replaced atomically: each is written in full to a temporary file beside
    its target, and only when all of them are ready are they moved into place. A failed write
    (a full disk, a bad path) therefore leaves every existing file unchanged. Targets that are
    not regular files, such as ``/dev/null``, are written in place: renaming over them would
    replace the device instead of writing to it. Stdout is written last.
    """
    staged: list[tuple[str, Path, Path]] = []  # (path as given, temp file, target)
    in_place: list[tuple[str, Path, str]] = []
    to_stdout: list[str] = []
    try:
        for path, content in writes:
            if path == "-":
                to_stdout.append(content)
                continue
            out = Path(path)
            target = Path(os.path.realpath(out)) if out.is_symlink() else out
            tmp = (
                None if target.exists() and not target.is_file() else _stage(path, target, content)
            )
            if tmp is None:
                in_place.append((path, target, content))
            else:
                staged.append((path, tmp, target))
        for path, target, content in in_place:
            with _write_errors(path):
                target.write_text(content, encoding="utf-8")
        for path, tmp, target in staged:
            with _write_errors(path):
                os.replace(tmp, target)
    finally:
        for _, tmp, _ in staged:
            tmp.unlink(missing_ok=True)
    for content in to_stdout:
        click.echo(content, nl=False)


def _stage(path: str, target: Path, content: str) -> Path | None:
    """Write ``content`` to a new temp file beside ``target`` and return it.

    Returns None when the directory refuses a temp file but ``target`` is an existing file,
    which is then written in place as before. The temp file takes ``target``'s permissions, or
    the umask default of a plain ``open()`` for a new file.
    """
    with _write_errors(path):
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            mode = stat.S_IMODE(target.stat().st_mode)
        except FileNotFoundError:
            mode = None
        tmp = target.with_name(f".{target.name[:100]}.{os.urandom(4).hex()}.tmp")
        try:
            with open(tmp, "x", encoding="utf-8") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            if mode is not None:
                os.chmod(tmp, mode)
        except PermissionError:
            tmp.unlink(missing_ok=True)
            if mode is not None and os.access(target, os.W_OK):
                return None
            raise
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return tmp


@contextmanager
def _write_errors(path: str) -> Iterator[None]:
    """Turn an OSError while writing ``path`` into the CLI's clean ``Could not write`` error."""
    try:
        yield
    except FileExistsError as exc:
        # mkdir(exist_ok=True) raises this only when a parent on the path is a file.
        reason = f"{exc.filename} is not a directory"
        raise click.ClickException(f"Could not write {path}: {reason}") from exc
    except OSError as exc:
        raise click.ClickException(f"Could not write {path}: {exc.strerror or exc}") from exc


def _emit_analysis(
    result,
    output_path: str | None,
    report_path: str | None,
    state: tuple[str, str] | None = None,
) -> None:
    """Write the JSON, the report and the new ``(path, content)`` state, all or none."""
    from .reporting import build_markdown_report

    result_json = json.dumps(result.to_dict(), indent=2)
    writes = [(output_path or "-", result_json + "\n")]
    if report_path:
        writes.append((report_path, build_markdown_report(result)))
    if state is not None:
        writes.append(state)
    _write_outputs(writes)


def _reject_report_on_json_stdout(output_path: str | None, report_path: str | None) -> None:
    if report_path == "-" and (not output_path or output_path == "-"):
        raise click.UsageError(
            "--report '-' writes Markdown to stdout, which would collide with JSON output. "
            "Pass --output FILE to write the JSON to a file."
        )


# `--help` sections for commands with many options. Order here is the order in --help.
IO = "Input/Output"
METHOD = "Method"
ASSUMPTIONS = "Planning assumptions"
FIXED_SEQ = "Fixed and sequential"
BAYES = "Bayesian"
SEQ = "Sequential"
VR = "Variance reduction"
ROBUST = "Robustness"
RECS = "Recommendations"
HELP_SECTIONS: tuple[str, ...] = (IO, METHOD, ASSUMPTIONS, FIXED_SEQ, SEQ, BAYES, VR, ROBUST, RECS)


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


class SectionedCommand(click.Command):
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


_ATOMIC_MERGE_KEYS = {"expected_split", "priors", "rope"}

# Mutually exclusive settings: one given at a higher-precedence layer (CLI over input over
# config) replaces the other from lower layers. Both given in one layer stays an error.
_EXCLUSIVE_PAIRS = {
    "max_expected_loss": "max_relative_expected_loss",
    "max_relative_expected_loss": "max_expected_loss",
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


def _parse_rope_option(raw: str) -> list[float]:
    """Parse --rope 'HALF' -> [-HALF, HALF] or 'LOW,HIGH' -> [LOW, HIGH]."""
    text = raw.strip()
    if not text:
        raise ValueError(
            "--rope cannot be empty; expected 'HALF' (e.g. '0.005') or 'LOW,HIGH' (e.g. '-0.005,0.005')."
        )
    parts = [part.strip() for part in text.split(",")]
    if any(not part for part in parts):
        raise ValueError(
            f"Malformed --rope {raw!r}: expected 'HALF' or 'LOW,HIGH' with finite numbers."
        )
    if len(parts) == 1:
        half = _parse_finite_cli_float(parts[0], "--rope half-width", positive=True)
        return [-half, half]
    if len(parts) == 2:
        low = _parse_finite_cli_float(parts[0], "low bound in --rope")
        high = _parse_finite_cli_float(parts[1], "high bound in --rope")
        if low >= high:
            raise ValueError(f"--rope requires LOW < HIGH, got [{low}, {high}].")
        return [low, high]
    raise ValueError(f"Malformed --rope {raw!r}: expected 'HALF' or 'LOW,HIGH'.")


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


def _load_project_config(use_config: bool = True) -> tuple[dict[str, Any], str | None]:
    """Return ``[tool.ablift]`` from ``./pyproject.toml`` and the file's absolute path.

    The path is ``None`` when config is disabled, the file is missing, or it has no
    ``[tool.ablift]`` table, so callers can report exactly where settings came from.
    """
    if not use_config:
        return {}, None
    pyproject_path = Path.cwd() / "pyproject.toml"
    if not pyproject_path.is_file():
        return {}, None
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise click.ClickException(
            f"Could not parse {pyproject_path}: {exc}. Fix it or pass --no-config."
        ) from exc
    config = data.get("tool", {}).get("ablift")
    if not isinstance(config, dict):
        return {}, None
    for section in ("decision_policy", "decision_thresholds"):
        block = config.get(section)
        if isinstance(block, dict) and all(
            block.get(k) is not None for k in ("max_expected_loss", "max_relative_expected_loss")
        ):
            raise click.ClickException(
                f"[tool.ablift.{section}] in {pyproject_path} sets both max_expected_loss and "
                "max_relative_expected_loss; specify one, not both. Fix it or pass --no-config."
            )
    return config, str(pyproject_path.resolve())


def _load_cuped_r_squared_from_config() -> float | None:
    """Return ``[tool.ablift].cuped_r_squared`` from ``./pyproject.toml``, or ``None``.

    Reads only ``cuped_r_squared`` and ignores unrelated ``[tool.ablift]`` sections (such as
    ``analyze`` decision policies) so ``duration`` and ``power`` never fail on or mention
    ``analyze``-only config options like ``--no-config``.
    """
    pyproject_path = Path.cwd() / "pyproject.toml"
    if not pyproject_path.is_file():
        return None
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError:
        return None
    config = data.get("tool", {}).get("ablift")
    if not isinstance(config, dict) or config.get("cuped_r_squared") is None:
        return None
    raw = config["cuped_r_squared"]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise click.ClickException(
            f"[tool.ablift].cuped_r_squared in {pyproject_path} must be a number in [0, 1), "
            f"got {raw!r}."
        )
    return float(raw)


def _read_stdin() -> str:
    raw = click.get_text_stream("stdin").read().lstrip("\ufeff")
    if not raw.strip():
        raise ValueError("Stdin input is empty.")
    return raw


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
    input_payload: Any,
    config_payload: dict[str, Any],
    defaults: dict[str, Any],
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
        unused.update({"samples", "priors", "rope"})
        if not bootstrap and not cuped_cross_fit:
            unused.add("random_seed")
    if method != "sequential":
        unused.add("sequential_tau")
        # Only sequential mode has the e-values e-BH needs; Bayesian mode takes no correction.
        if method == "bayesian" or settings.get("correction") == "ebh":
            unused.add("correction")
    kept = {k: v for k, v in settings.items() if k not in unused}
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


def _resolve_analyze_input(input_arg: str | None, input_opt: str | None) -> str:
    """Return the input path for ``ablift analyze``; ``'-'`` means stdin.

    Stdin is read only when asked for with ``-``. Reading it implicitly would hang
    callers such as agents and CI jobs whose stdin is an open pipe that never closes.
    """
    if input_arg is not None and input_opt is not None:
        raise click.UsageError("Specify input as a positional INPUT or --input, not both.")
    path = input_arg if input_arg is not None else input_opt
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
) -> dict[str, Any]:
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
    config_primary_metric = (
        str(config_payload["primary_metric"])
        if config_payload.get("primary_metric") is not None
        else None
    )

    def load_json(raw: str) -> dict[str, Any]:
        _reject_row_only_options_for_json(_deep_merge(config_payload, defaults))
        input_payload = json.loads(raw)
        input_method = input_payload.get("method") if isinstance(input_payload, dict) else None
        method = str(
            defaults.get("method") or input_method or config_payload.get("method") or "bayesian"
        )
        if defaults.get("method") is not None and input_method not in {None, method}:
            # Like `duration`: --method overrides the file's method, so the file's settings
            # scoped to its own method were written for a different run.
            input_payload = _drop_unused_method_settings(
                input_payload, method, bootstrap=bootstrap, cuped_cross_fit=cuped_cross_fit
            )
        scoped = _drop_unused_method_settings(
            config_payload, method, bootstrap=bootstrap, cuped_cross_fit=cuped_cross_fit
        )
        if method == "bayesian":
            input_metric = (
                input_payload.get("primary_metric") if isinstance(input_payload, dict) else None
            )
            effective_metric = str(
                defaults.get("primary_metric")
                or input_metric
                or config_primary_metric
                or "conversion_rate"
            )
            if "priors" in scoped:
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

    method = defaults.get("method") or config_payload.get("method") or "bayesian"
    merged_defaults = _deep_merge(
        _drop_unused_method_settings(
            config_payload, str(method), bootstrap=bootstrap, cuped_cross_fit=cuped_cross_fit
        ),
        defaults,
    )

    def _scope_tabular_config_settings(payload: dict[str, Any]) -> dict[str, Any]:
        if str(method) != "bayesian":
            return payload
        effective_metric = str(payload.get("primary_metric") or "conversion_rate")
        if defaults.get("priors") is None and payload.get("priors") is not None:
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

    def _validate_tabular_cuped_folds(mapping: ColumnMapping | None) -> None:
        folds = merged_defaults.get("cuped_folds")
        if folds is None:
            return
        if isinstance(folds, bool) or not isinstance(folds, int) or folds < 2:
            raise UsageOptionError(f"--cuped-folds must be an integer >= 2, got {folds!r}.")
        has_cov_in_mapping = mapping is not None and any(
            role == "covariate" or role.startswith("covariate_") for role in mapping.roles
        )
        if merged_defaults.get("covariate_column") is None and not has_cov_in_mapping:
            raise UsageOptionError(
                "--cuped-folds requires --covariate-column (or covariate= in --columns)."
            )

    if input_path == "-":
        raw = _read_stdin()
        if _stdin_format(raw, input_format) == "json":
            return load_json(raw)
        mapping = column_mapping()
        _validate_tabular_cuped_folds(mapping)
        check_variants = mapping is not None or merged_defaults.get("stratum_column") is None
        rows = read_csv_text(raw, mapping, variants=check_variants)
        payload = _scope_tabular_config_settings(
            build_payload_from_rows(rows, defaults=merged_defaults, mapping=mapping)
        )
        if payload.get("experiment_name") in {None, "", "table_input_experiment"}:
            payload["experiment_name"] = "stdin"
        return payload

    suffix = Path(input_path).suffix.lower()
    if input_format == "json" or (input_format is None and suffix == ".json"):
        return load_json(Path(input_path).read_text(encoding="utf-8-sig"))

    mapping = column_mapping()
    _validate_tabular_cuped_folds(mapping)
    check_variants = mapping is not None or merged_defaults.get("stratum_column") is None
    if input_format == "csv":
        text = Path(input_path).read_text(encoding="utf-8-sig")
        rows = read_csv_text(text, mapping, variants=check_variants)
    elif suffix in {".csv", ".xlsx", ".xlsm"}:
        rows = read_table(input_path, sheet=sheet, mapping=mapping, variants=check_variants)
    else:
        raise click.ClickException("Unsupported analysis input. Use .json, .csv, .xlsx, or .xlsm.")

    payload = _scope_tabular_config_settings(
        build_payload_from_rows(rows, defaults=merged_defaults, mapping=mapping)
    )
    if payload.get("experiment_name") in {None, "", "table_input_experiment"}:
        payload["experiment_name"] = Path(input_path).stem
    return payload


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
            return build_duration_request_from_dict(json.loads(raw))
        return build_duration_request_from_rows(read_csv_text(raw))

    suffix = Path(input_path).suffix.lower()
    if input_format == "json" or (input_format is None and suffix == ".json"):
        raw = Path(input_path).read_text(encoding="utf-8-sig")
        if not raw.strip():
            raise ValueError("Duration input file is empty.")
        return build_duration_request_from_dict(json.loads(raw))
    if input_format == "csv":
        return build_duration_request_from_rows(
            read_csv_text(Path(input_path).read_text(encoding="utf-8-sig"))
        )
    return build_duration_request_from_rows(read_table(input_path, sheet=sheet))


def example_payload() -> dict:
    return {
        "experiment_name": "checkout_button_color",
        "method": "bayesian",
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
        "samples": 50000,
        "random_seed": 7,
    }


_MIN_DEPENDENCIES: tuple[tuple[str, str], ...] = (
    ("click", ">=8.0"),
    ("numpy", ">=1.22"),
    ("openpyxl", ">=3.1.0"),
)


def _version_meets_minimum(installed: str, minimum: str) -> bool:
    """Return True if PEP 440 version ``installed`` satisfies ``>= minimum``."""
    min_clean = minimum.removeprefix(">=").strip()
    inst_match = re.match(r"^\s*(\d+(?:\.\d+)*)(.*)$", installed)
    min_match = re.match(r"^\s*(\d+(?:\.\d+)*)", min_clean)
    if not inst_match or not min_match:
        return False
    inst_parts = [int(p) for p in inst_match.group(1).split(".")]
    min_parts = [int(p) for p in min_match.group(1).split(".")]
    width = max(len(inst_parts), len(min_parts))
    inst_tuple = tuple(inst_parts + [0] * (width - len(inst_parts)))
    min_tuple = tuple(min_parts + [0] * (width - len(min_parts)))
    if inst_tuple != min_tuple:
        return inst_tuple > min_tuple
    suffix = inst_match.group(2).strip().lower()
    # A pre-release (e.g. 1.22.0a1 / 1.22.0rc1 / 1.22.0.dev0) sorts below the final release.
    return not bool(re.match(r"^(?:\.?(?:a|b|rc|dev)\d*)", suffix))


def run_doctor() -> dict:
    import importlib.metadata

    checks = []

    py_ok = sys.version_info >= (3, 11)
    checks.append(
        {
            "name": "python_version",
            "passed": py_ok,
            "detail": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "required": ">=3.11",
        }
    )

    for dep, required in _MIN_DEPENDENCIES:
        try:
            version = importlib.metadata.version(dep)
            checks.append(
                {
                    "name": f"dependency_{dep}",
                    "passed": _version_meets_minimum(version, required),
                    "detail": version,
                    "required": required,
                }
            )
        except importlib.metadata.PackageNotFoundError:
            checks.append(
                {
                    "name": f"dependency_{dep}",
                    "passed": False,
                    "detail": "not installed",
                    "required": required,
                }
            )

    all_passed = all(c["passed"] for c in checks)
    return {"ok": all_passed, "checks": checks}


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
    rope: str | None = None,
) -> None:
    if sequential_tau is not None and effective_method != "sequential":
        raise click.UsageError(
            f"--sequential-tau only applies to --method sequential, not --method {effective_method}."
        )
    if state_path is not None and effective_method != "sequential":
        raise click.UsageError(
            f"--state tracks the looks of a sequential test, so it only applies to --method "
            f"sequential, not --method {effective_method}."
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
        if random_seed is not None and bootstrap_samples is None and cuped_folds is None:
            bayesian_flags.append("--random-seed")
        if prior_beta is not None:
            bayesian_flags.append("--prior-beta")
        if prior_nig is not None:
            bayesian_flags.append("--prior-nig")
        if rope is not None:
            bayesian_flags.append("--rope")
        if bayesian_flags:
            joined = ", ".join(bayesian_flags)
            raise click.UsageError(
                f"{joined} only apply to --method bayesian, not --method {effective_method}."
            )


@click.group()
@click.version_option(package_name="ablift", prog_name="ablift")
def cli() -> None:
    """The A/B testing maths toolkit for agents: analysis, power, sample size and data-quality checks.

    Bayesian, sequential (mSPRT) and fixed-horizon methods, with JSON in and JSON out.
    """


@cli.command(cls=SectionedCommand, epilog=ANALYZE_EPILOG)
@click.argument(
    "input_arg",
    metavar="[INPUT]",
    required=False,
    type=click.Path(exists=True, allow_dash=True),
)
@_option(
    IO,
    "--input",
    "input_opt",
    required=False,
    default=None,
    type=click.Path(exists=True, allow_dash=True),
    help=(
        "Path to input .json, .csv, .xlsx, or .xlsm, or '-' to read from stdin "
        "(alias for positional INPUT)."
    ),
)
@_option(
    IO,
    "--input-format",
    type=click.Choice(["json", "csv"]),
    default=None,
    help="Input format for stdin (auto-detected if omitted) or to override file extension.",
)
@_option(
    IO, "--sheet", required=False, default=None, help="Excel sheet name for .xlsx/.xlsm input."
)
@_option(
    IO,
    "--columns",
    "columns",
    default=None,
    help=(
        "Map CSV/XLSX headers to roles, e.g. 'variant=arm,visitors=users,conversions=orders' "
        "or 'variant=arm,outcome=revenue'. Other columns are ignored."
    ),
)
@_option(
    IO,
    "--experiment-name",
    required=False,
    default=None,
    help="Optional experiment name override (applies to JSON, CSV/XLSX, and stdin inputs).",
)
@_option(
    IO,
    "--look-id",
    type=str,
    default=None,
    help=(
        "Optional caller-supplied identifier for this analysis look (e.g. 'day-2'); echoed in "
        "analysis_settings.look_id and excluded from input_hash. With --method fixed, adds "
        "'fixed_horizon_peeking' to risk_flags."
    ),
)
@_option(
    METHOD,
    "--method",
    type=click.Choice(["bayesian", "sequential", "fixed"]),
    default=None,
    help=(
        "Statistical method: 'bayesian', 'sequential' (always-valid mSPRT), or "
        "'fixed' (fixed-horizon frequentist, valid only for a single planned look). "
        "[default: bayesian]"
    ),
)
@_option(
    METHOD,
    "--primary-metric",
    type=click.Choice(["conversion_rate", "arpu", "ratio"]),
    default=None,
    help=(
        "Primary metric override (applies to JSON, CSV/XLSX, and stdin inputs). "
        "[default: conversion_rate]"
    ),
)
@_option(
    METHOD,
    "--validate-only",
    "validate_only",
    is_flag=True,
    help=(
        "Validate input and run data-quality checks (SRM, CUPED, ARPU tail diagnostics) without "
        "running statistical inference or writing --state."
    ),
)
@_option(
    METHOD,
    "--aa",
    "aa",
    is_flag=True,
    help=(
        "Run A/A pre-period validation (checks SRM, CUPED covariate balance, and null preservation "
        "across arms; disables recommendations)."
    ),
)
@_option(
    ROBUST,
    "--winsorize",
    type=float,
    default=None,
    help=(
        "Upper quantile cap in (0.5, 1.0) for pooled row-level ARPU winsorization (e.g. 0.99). "
        "Rejected on aggregated or non-ARPU inputs."
    ),
)
@_option(
    ROBUST,
    "--bootstrap-samples",
    type=int,
    default=None,
    help=(
        "Optional percentile bootstrap resample count (>= 100) for row-level ARPU CI cross-check."
    ),
)
@_option(
    VR,
    "--covariate-column",
    type=str,
    default=None,
    help=(
        "Pre-experiment covariate column name(s) or 1-based column index(es) for CUPED "
        "variance reduction on row-level conversion_rate or arpu CSV/XLSX input. Pass a "
        "comma-separated list (e.g. 'pre_spend,pre_sessions') for multivariate CUPED. "
        "With --columns, pass header name(s); a single covariate is the same as covariate=NAME."
    ),
)
@_option(
    VR,
    "--cuped-folds",
    type=int,
    default=None,
    help=(
        "Optional K-fold cross-fitting folds (>= 2) for row-level CUPED: fits theta "
        "out-of-fold (using --random-seed) to prevent overfitting with multiple covariates. "
        "Requires --covariate-column."
    ),
)
@_option(
    RECS,
    "--recommend/--no-recommend",
    "recommend",
    default=None,
    help=(
        "Opt in to (or disable) automated ship/wait/rollback recommendation output "
        "(off by default across all methods; overrides input and config)."
    ),
)
@_option(
    RECS,
    "--prob-threshold",
    type=float,
    default=None,
    help="Bayesian probability-to-win threshold for recommendations (implies --recommend). [default: 0.95]",
)
@_option(
    RECS,
    "--max-expected-loss",
    type=float,
    default=None,
    help=(
        "Bayesian expected-loss threshold for recommendations, in metric units (implies "
        "--recommend). [default: 0.001]"
    ),
)
@_option(
    RECS,
    "--max-relative-expected-loss",
    type=float,
    default=None,
    help=(
        "Bayesian expected-loss threshold as a fraction of |control value|, e.g. 0.01 for 1% "
        "(implies --recommend; not with --max-expected-loss)."
    ),
)
@_option(
    METHOD,
    "--alpha",
    type=float,
    default=None,
    help="Family-wise alpha override (overrides input and config). [default: 0.05]",
)
@_option(
    FIXED_SEQ,
    "--correction",
    type=click.Choice(["none", "bonferroni", "holm", "bh", "ebh"]),
    default=None,
    help=(
        "Multiple-comparison correction across treatments: 'bonferroni' or 'holm' (family-wise "
        "error rate; Holm is never less powerful), 'bh' (Benjamini-Hochberg false discovery "
        "rate), 'ebh' (e-BH on mSPRT e-values; sequential only), or 'none'. Not used by "
        "--method bayesian, which accepts only 'none'. [default: bonferroni]"
    ),
)
@_option(
    SEQ,
    "--sequential-tau",
    type=float,
    default=None,
    help=(
        "mSPRT mixing parameter (prior std on effect size; sequential only). Defaults to 10% of "
        "the average of the two arms' rates or means."
    ),
)
@_option(
    SEQ,
    "--state",
    "state_path",
    default=None,
    type=click.Path(dir_okay=False, allow_dash=False),
    help=(
        "JSON file that records every look of this sequential test (created on the first "
        "look). Rejects a look whose counts went down or whose settings changed, keeps tau "
        "fixed, and keeps a crossed threshold significant. See docs/methods.md."
    ),
)
@_option(
    SEQ,
    "--force",
    "force",
    is_flag=True,
    help=(
        "Record a look that --state would reject (decreasing counts, changed settings); it is "
        "flagged state_mismatch. Requires --state."
    ),
)
@_option(
    BAYES,
    "--samples",
    type=int,
    default=None,
    help="Bayesian posterior sample count override. [default: 50000]",
)
@_option(
    BAYES,
    "--random-seed",
    type=int,
    default=None,
    help=(
        "Random seed override for Bayesian sampling, ARPU bootstrap, or cross-fitted CUPED. "
        "[default: 7]"
    ),
)
@_option(
    BAYES,
    "--prior-beta",
    type=str,
    default=None,
    help=(
        "Custom Beta(alpha, beta) prior for Bayesian conversion_rate as 'ALPHA,BETA' "
        "(e.g. '2,18'; default: '1,1')."
    ),
)
@_option(
    BAYES,
    "--prior-nig",
    type=str,
    default=None,
    help=(
        "Custom Normal-Inverse-Gamma prior for Bayesian ARPU or CUPED as "
        "'MU0,KAPPA0,ALPHA0,BETA0' (e.g. '10,1,2,50')."
    ),
)
@_option(
    BAYES,
    "--rope",
    type=str,
    default=None,
    help=(
        "Region of Practical Equivalence (ROPE) on absolute lift: a single positive half-width "
        "'HALF' for [-HALF, HALF] (e.g. '0.005') or explicit 'LOW,HIGH' with LOW < HIGH "
        "(e.g. '--rope=-0.005,0.005')."
    ),
)
@_option(
    METHOD,
    "--expected-split",
    type=str,
    default=None,
    help=(
        "Expected traffic split weights for SRM check, as comma-separated numbers "
        "(e.g. '0.9,0.1' or '90,10') or name=weight pairs (e.g. 'control=0.8,v1=0.2')."
    ),
)
@_option(
    METHOD,
    "--stratum-column",
    type=str,
    default=None,
    help=(
        "Stratum (subgroup) column name or 1-based column index for stratified analysis and "
        "interaction tests on CSV/XLSX input. With --columns, a header name, the same as "
        "stratum=NAME."
    ),
)
@_option(
    IO,
    "--no-config",
    "no_config",
    is_flag=True,
    help=(
        "Ignore [tool.ablift] in ./pyproject.toml. Without it, analysis_settings.config_source "
        "reports the config file that was applied."
    ),
)
@_option(
    IO,
    "--output",
    "output_path",
    required=False,
    type=click.Path(allow_dash=True),
    help="Path to output JSON. If omitted or '-', writes to stdout.",
)
@_option(
    IO,
    "--report",
    "report_path",
    required=False,
    type=click.Path(allow_dash=True),
    help=(
        "Optional path to markdown report output, or '-' to print to stdout "
        "(requires --output FILE for the JSON)."
    ),
)
def analyze(
    input_arg: str | None,
    input_opt: str | None,
    input_format: str | None,
    sheet: str | None,
    columns: str | None,
    experiment_name: str | None,
    look_id: str | None,
    method: str | None,
    primary_metric: str | None,
    validate_only: bool,
    aa: bool,
    winsorize: float | None,
    bootstrap_samples: int | None,
    covariate_column: str | None,
    cuped_folds: int | None,
    recommend: bool | None,
    prob_threshold: float | None,
    max_expected_loss: float | None,
    max_relative_expected_loss: float | None,
    alpha: float | None,
    correction: str | None,
    sequential_tau: float | None,
    state_path: str | None,
    force: bool,
    samples: int | None,
    random_seed: int | None,
    prior_beta: str | None,
    prior_nig: str | None,
    rope: str | None,
    expected_split: str | None,
    stratum_column: str | None,
    no_config: bool,
    output_path: str | None,
    report_path: str | None,
) -> None:
    """Analyze JSON, CSV, XLSX, or stdin experiment input."""
    from .connectors import UsageOptionError
    from .engine import analyze as run_analysis
    from .engine import parse_payload

    if look_id is not None:
        stripped_look_id = look_id.strip()
        if not stripped_look_id:
            raise click.UsageError("--look-id must be a non-empty string.")
        look_id = stripped_look_id

    if validate_only and aa:
        raise click.UsageError("--validate-only cannot be combined with --aa.")
    if validate_only and report_path is not None:
        raise click.UsageError("--validate-only cannot be combined with --report.")
    if aa:
        aa_conflicts: list[str] = []
        if state_path is not None:
            aa_conflicts.append("--state")
        if force:
            aa_conflicts.append("--force")
        if recommend is not None:
            aa_conflicts.append("--recommend" if recommend else "--no-recommend")
        if prob_threshold is not None:
            aa_conflicts.append("--prob-threshold")
        if max_expected_loss is not None:
            aa_conflicts.append("--max-expected-loss")
        if max_relative_expected_loss is not None:
            aa_conflicts.append("--max-relative-expected-loss")
        if aa_conflicts:
            raise click.UsageError(f"--aa cannot be combined with {', '.join(aa_conflicts)}.")

    if stratum_column is not None:
        strat_conflicts: list[str] = []
        if state_path is not None:
            strat_conflicts.append("--state")
        if covariate_column is not None:
            strat_conflicts.append("--covariate-column")
        if cuped_folds is not None:
            strat_conflicts.append("--cuped-folds")
        if winsorize is not None:
            strat_conflicts.append("--winsorize")
        if bootstrap_samples is not None:
            strat_conflicts.append("--bootstrap-samples")
        if strat_conflicts:
            raise click.UsageError(
                f"--stratum-column cannot be combined with {', '.join(strat_conflicts)}."
            )

    _reject_report_on_json_stdout(output_path, report_path)
    if force and state_path is None:
        raise click.UsageError("--force overrides --state checks, so it requires --state PATH.")
    if state_path is not None:
        for flag, other in (("--output", output_path), ("--report", report_path)):
            if other and other != "-" and os.path.realpath(other) == os.path.realpath(state_path):
                raise click.UsageError(f"--state and {flag} must be different files.")
    input_path = _resolve_analyze_input(input_arg, input_opt)
    _validate_sheet_option(input_path, input_format, sheet)

    if winsorize is not None and (not math.isfinite(winsorize) or not (0.5 < winsorize < 1.0)):
        raise click.UsageError(
            "--winsorize must be a finite quantile strictly between 0.5 and 1.0 (e.g. 0.99)."
        )
    if bootstrap_samples is not None and bootstrap_samples < 100:
        raise click.UsageError("--bootstrap-samples must be an integer >= 100.")
    if cuped_folds is not None and cuped_folds < 2:
        raise click.UsageError("--cuped-folds must be an integer >= 2.")

    if max_expected_loss is not None and max_relative_expected_loss is not None:
        raise click.UsageError(
            "Specify either --max-expected-loss or --max-relative-expected-loss, not both."
        )
    if prior_beta is not None and prior_nig is not None:
        raise click.UsageError("Specify either --prior-beta or --prior-nig, not both.")

    parsed_priors = None
    if prior_beta is not None:
        try:
            parsed_priors = _parse_prior_beta_option(prior_beta)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
    elif prior_nig is not None:
        try:
            parsed_priors = _parse_prior_nig_option(prior_nig)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc

    parsed_rope = None
    if rope is not None:
        try:
            parsed_rope = _parse_rope_option(rope)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc

    decision_policy = None
    if (
        recommend is not None
        or prob_threshold is not None
        or max_expected_loss is not None
        or max_relative_expected_loss is not None
    ):
        decision_policy = {
            "enabled": True if recommend is None else recommend,
            "bayes_prob_beats_control": prob_threshold,
            "max_expected_loss": max_expected_loss,
            "max_relative_expected_loss": max_relative_expected_loss,
        }

    parsed_expected_split = None
    if expected_split is not None:
        try:
            parsed_expected_split = _parse_expected_split_option(expected_split)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc

    defaults = {
        "experiment_name": experiment_name,
        "look_id": look_id,
        "method": method,
        "primary_metric": primary_metric,
        "winsorize": winsorize,
        "bootstrap_samples": bootstrap_samples,
        "covariate_column": covariate_column,
        "cuped_folds": cuped_folds,
        "stratum_column": stratum_column,
        "columns": columns,
        "decision_policy": decision_policy,
        "alpha": alpha,
        "correction": correction,
        "sequential_tau": sequential_tau,
        "samples": samples,
        "random_seed": random_seed,
        "priors": parsed_priors,
        "rope": parsed_rope,
        "expected_split": parsed_expected_split,
    }
    config_payload, config_source = _load_project_config(use_config=not no_config)
    try:
        input_payload = _load_analysis_payload(
            input_path=input_path,
            input_format=input_format,
            sheet=sheet,
            defaults=defaults,
            config_payload=config_payload,
        )
    except UsageOptionError as exc:
        raise click.UsageError(str(exc)) from exc
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        source = "stdin" if input_path == "-" else input_path
        raise click.ClickException(f"Could not read {source}: {exc}") from exc
    except MemoryError as exc:
        raise click.ClickException(_OUT_OF_MEMORY) from exc

    if state_path is not None and input_payload.get("strata"):
        raise click.UsageError("Stratified analysis cannot be combined with --state.")

    effective_method = str(input_payload.get("method") or "bayesian")
    _validate_analyze_method_flags(
        effective_method=effective_method,
        sequential_tau=sequential_tau,
        prob_threshold=prob_threshold,
        max_expected_loss=max_expected_loss,
        max_relative_expected_loss=max_relative_expected_loss,
        samples=samples,
        random_seed=random_seed,
        bootstrap_samples=bootstrap_samples,
        cuped_folds=cuped_folds,
        correction=correction,
        state_path=state_path,
        prior_beta=prior_beta,
        prior_nig=prior_nig,
        rope=rope,
    )

    try:
        inp = parse_payload(input_payload)
        if validate_only:
            from .engine import validate_analysis_input, validate_input

            validate_input(inp)
            history = None
            if state_path is not None:
                from .engine import effective_correction
                from .state import LookHistory

                history = LookHistory.load(state_path)
                history.check(inp, correction=effective_correction(inp), force=force)
            validation = validate_analysis_input(inp, history=history)
            validation["config_source"] = config_source
            validation["run_at"] = _utc_now_iso()
            _write_text(output_path or "-", json.dumps(validation, indent=2) + "\n")
            return
        if state_path is None:
            result = run_analysis(inp, aa_mode=aa)
            state_write = None
        else:
            from .engine import effective_correction
            from .state import LookHistory

            history = LookHistory.load(state_path)
            history.check(inp, correction=effective_correction(inp), force=force)
            result = run_analysis(inp, history=history)
            state_json = history.record(inp, result, correction=effective_correction(inp))
            state_write = (state_path, state_json)
        result.analysis_settings.config_source = config_source
        result.analysis_settings.run_at = _utc_now_iso()
        _emit_analysis(result, output_path, report_path, state_write)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    except MemoryError as exc:
        raise click.ClickException(_OUT_OF_MEMORY) from exc


_OUT_OF_MEMORY = (
    "Ran out of memory. Lower --samples or --bootstrap-samples, or pass aggregated "
    "per-variant sums instead of row-level data."
)


def _parse_positional_expected_split(raw: str) -> list[float]:
    """Parse --expected-split for duration/power, requiring positional weights (control first)."""
    try:
        parsed = _parse_expected_split_option(raw)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    if isinstance(parsed, dict):
        raise click.UsageError(
            "--expected-split takes positional comma-separated positive weights in variant order "
            "(control first), e.g. '0.9,0.1', not name=weight pairs."
        )
    return parsed


_METHOD_HINT = (
    "Use 'sequential' if you'll check results as they come in, 'fixed' for a single planned look"
)


def _missing_method_error(
    choices: tuple[str, ...], *, from_input: bool = False
) -> click.UsageError:
    """Planning commands have no default method, so a plan never silently switches framework."""
    where = " (as a flag or a 'method' input field)" if from_input else ""
    hint = _METHOD_HINT + (
        ", 'bayesian' to plan a Bayesian analysis." if "bayesian" in choices else "."
    )
    return click.UsageError(
        f"Missing --method{where}. Choose one of: {', '.join(repr(c) for c in choices)}. {hint}"
    )


DURATION_EPILOG = """\b
Examples:
  ablift duration --method sequential --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000
  ablift duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --n-variants 3
  ablift duration --method fixed --baseline-rate 0.04 --relative-mde 0.05 --daily-traffic 50000 --expected-split 0.9,0.1
  ablift duration --method bayesian --baseline-rate 0.04 --relative-mde 0.08 --daily-traffic 60000
  ablift duration --method sequential --metric arpu --baseline-mean 12.5 --baseline-sd 25.0 --relative-mde 0.05 --daily-traffic 50000
  ablift duration --method fixed --metric arpu --baseline-mean 12.5 --baseline-cv 2.0 --relative-mde 0.05 --daily-traffic 50000
  ablift duration --input assumptions.csv   # needs a method column (or pass --method)
  echo '{"method": "sequential", "baseline_rate": 0.04, "relative_mde": 0.05, "daily_traffic": 50000}' | ablift duration --input -
  cat assumptions.csv | ablift duration --input - --input-format csv
"""


_BAYESIAN_ONLY = (
    "prob_threshold",
    "max_expected_loss",
    "max_relative_expected_loss",
    "assurance_target",
    "max_days",
)
_METHOD_SCOPED = ("alpha", "power", "sequential_tau", *_BAYESIAN_ONLY)
_CONVERSION_ONLY = ("baseline_rate",)
_ARPU_ONLY = ("baseline_mean", "baseline_sd", "baseline_cv")
_METRIC_SCOPED = (*_CONVERSION_ONLY, *_ARPU_ONLY)


@cli.command(cls=SectionedCommand, epilog=DURATION_EPILOG)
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
    type=click.Choice(["sequential", "fixed", "bayesian"]),
    default=None,
    help="Planning model; required here or as a 'method' input field. 'sequential' "
    "matches 'analyze --method sequential' (mSPRT), 'fixed' a single planned look, "
    "'bayesian' 'analyze --method bayesian'.",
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
    help="Relative MDE, decimal (e.g. 0.05 for +5%).",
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
    help="Bayesian expected-loss threshold, in metric units. [default: 0.001]",
)
@_option(
    BAYES,
    "--max-relative-expected-loss",
    type=float,
    default=None,
    help=(
        "Bayesian expected-loss threshold as a fraction of the baseline rate or mean, e.g. "
        "0.01 for 1% (not with --max-expected-loss)."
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
    help="Bayesian search horizon in days. [default: 60]",
)
@_option(
    IO,
    "--input",
    "input_path",
    required=False,
    type=click.Path(exists=True, allow_dash=True),
    help="CSV/XLSX/JSON file or '-' for stdin (metric, baseline_rate / baseline_mean + "
    "baseline_sd|cv, relative_mde, daily_traffic, ...). CLI flags override input values.",
)
@_option(
    IO,
    "--input-format",
    type=click.Choice(["json", "csv"]),
    default=None,
    help="Input format for stdin (auto-detected if omitted) or to override file extension.",
)
@_option(IO, "--sheet", required=False, default=None, help="Excel sheet name for duration input.")
@_option(
    IO,
    "--output",
    "output_path",
    required=False,
    type=click.Path(allow_dash=True),
    help="Path to output JSON. If omitted or '-', writes to stdout.",
)
def duration(
    metric: str | None,
    method: str | None,
    baseline_rate: float | None,
    baseline_mean: float | None,
    baseline_sd: float | None,
    baseline_cv: float | None,
    relative_mde: float | None,
    daily_traffic: int | None,
    n_variants: int | None,
    expected_split: str | None,
    cuped_r_squared: float | None,
    alpha: float | None,
    power: float | None,
    sequential_tau: float | None,
    prob_threshold: float | None,
    max_expected_loss: float | None,
    max_relative_expected_loss: float | None,
    assurance_target: float | None,
    max_days: int | None,
    output_path: str | None,
    input_path: str | None,
    input_format: str | None,
    sheet: str | None,
) -> None:
    """Estimate how long an experiment needs to run."""
    from .connectors import UsageOptionError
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

    if input_format is not None and input_path is None:
        raise click.UsageError("--input-format requires --input.")
    _validate_sheet_option(input_path, input_format, sheet)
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
        "daily_traffic": daily_traffic,
        "n_variants": n_variants,
        "expected_split": parsed_expected_split,
        "cuped_r_squared": cuped_r_squared,
        "alpha": alpha,
        "power": power,
        "sequential_tau": sequential_tau,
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
    req: dict[str, Any] = {
        "metric": "conversion_rate",
        "n_variants": 2,
        "cuped_r_squared": 0.0,
        "alpha": 0.05,
        "power": 0.8,
        "prob_threshold": 0.95,
        "assurance_target": 0.8,
        "max_days": 60,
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
        req.update({k: v for k, v in flags.items() if v is not None})
        if cuped_r_squared is None and "cuped_r_squared" not in file_keys:
            configured_r2 = _load_cuped_r_squared_from_config()
            if configured_r2 is not None:
                req["cuped_r_squared"] = configured_r2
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
            raise click.UsageError(
                "Specify either max_expected_loss or max_relative_expected_loss, not both."
            )

        if req["metric"] not in {"conversion_rate", "arpu"}:
            raise click.UsageError(
                f"Unknown metric '{req['metric']}'. Use conversion_rate or arpu."
            )
        if req.get("method") not in {None, "sequential", "fixed", "bayesian"}:
            raise click.UsageError(
                f"Unknown method '{req['method']}'. Use sequential, fixed, or bayesian."
            )

        # Reject settings the chosen metric or planner would silently ignore.
        explicit = {k for k, v in flags.items() if v is not None} | file_keys
        not_applicable_metric = {
            "conversion_rate": _ARPU_ONLY,
            "arpu": _CONVERSION_ONLY,
        }[req["metric"]]
        ignored_metric = [
            f"--{k.replace('_', '-')}" for k in not_applicable_metric if k in explicit
        ]
        if ignored_metric:
            raise click.UsageError(
                f"Not used by --metric {req['metric']}: {', '.join(ignored_metric)} "
                "(set as a flag or input-file column). Remove them or choose a metric that "
                "uses them."
            )

        if req["metric"] == "conversion_rate":
            missing = [
                f"--{k.replace('_', '-')}"
                for k in ("baseline_rate", "relative_mde", "daily_traffic")
                if req.get(k) is None
            ]
            if missing:
                raise click.UsageError(f"Missing required assumptions: {', '.join(missing)}.")
        else:
            if (baseline_sd is not None and baseline_cv is not None) or file_has_both_sd_cv:
                raise click.UsageError("Specify either --baseline-sd or --baseline-cv, not both.")
            missing = []
            if req.get("baseline_mean") is None:
                missing.append("--baseline-mean")
            if req.get("baseline_sd") is None and req.get("baseline_cv") is None:
                missing.append("--baseline-sd (or --baseline-cv)")
            if req.get("relative_mde") is None:
                missing.append("--relative-mde")
            if req.get("daily_traffic") is None:
                missing.append("--daily-traffic")
            if missing:
                raise click.UsageError(f"Missing required assumptions: {', '.join(missing)}.")

        if req.get("method") is None:
            raise _missing_method_error(("sequential", "fixed", "bayesian"), from_input=True)
        not_applicable_method = {
            "bayesian": ("alpha", "power", "sequential_tau"),
            "fixed": ("sequential_tau", *_BAYESIAN_ONLY),
            "sequential": _BAYESIAN_ONLY,
        }[req["method"]]
        ignored_method = [
            f"--{k.replace('_', '-')}" for k in not_applicable_method if k in explicit
        ]
        if ignored_method:
            raise click.UsageError(
                f"Not used by --method {req['method']}: {', '.join(ignored_method)} "
                "(set as a flag or input-file column). Remove them or choose a method that "
                "uses them."
            )

        if req.get("expected_split") is not None:
            if req["n_variants"] < 2:
                raise click.UsageError(
                    "n_variants must be at least 2 (control plus one treatment)."
                )
            try:
                _resolve_split(req["expected_split"], req["n_variants"])
            except ValueError as exc:
                raise click.UsageError(str(exc)) from exc

        resolved_cuped_r2 = _validate_cuped_r_squared(req["cuped_r_squared"])

        if req["metric"] == "conversion_rate":
            common: dict[str, Any] = {
                "baseline_rate": req["baseline_rate"],
                "relative_mde": req["relative_mde"],
                "daily_total_traffic": req["daily_traffic"],
                "n_variants": req["n_variants"],
                "expected_split": req.get("expected_split"),
                "cuped_r_squared": resolved_cuped_r2,
            }
            if req["method"] == "sequential":
                plan = sequential_duration_conversion(
                    **common,
                    alpha=req["alpha"],
                    power=req["power"],
                    sequential_tau=req.get("sequential_tau"),
                )
            elif req["method"] == "fixed":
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
                "relative_mde": req["relative_mde"],
                "daily_total_traffic": req["daily_traffic"],
                "n_variants": req["n_variants"],
                "expected_split": req.get("expected_split"),
                "cuped_r_squared": resolved_cuped_r2,
            }
            if req["method"] == "sequential":
                plan = sequential_duration_arpu(
                    **arpu_common,
                    alpha=req["alpha"],
                    power=req["power"],
                    sequential_tau=req.get("sequential_tau"),
                )
            elif req["method"] == "fixed":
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
            "n_per_variant": plan.n_per_variant,
            "n_by_variant": plan.n_by_variant,
            "n_total": plan.n_total,
            "assumptions": plan.assumptions,
            "diagnostics": plan.diagnostics,
        },
        indent=2,
    )
    if output_path:
        _write_text(output_path, plan_json + "\n")
    else:
        click.echo(plan_json)


@cli.command()
@click.option("--strict", is_flag=True, help="Exit non-zero if any check fails.")
@click.option("--text", is_flag=True, help="Print human-readable text instead of JSON.")
@click.option(
    "--json-output", "json_output", is_flag=True, hidden=True
)  # deprecated no-op; remove next release
def doctor(strict: bool, text: bool, json_output: bool) -> None:
    """Run environment and dependency checks for agents/CI (JSON by default)."""
    if json_output:
        if text:
            raise click.UsageError("--json-output and --text conflict; drop --json-output.")
        click.echo(
            "Warning: --json-output is deprecated and will be removed; doctor prints JSON "
            "by default.",
            err=True,
        )
    result = run_doctor()
    if text:
        status = "OK" if result["ok"] else "FAIL"
        click.echo(f"Doctor status: {status}")
        for check in result["checks"]:
            icon = "PASS" if check["passed"] else "FAIL"
            click.echo(
                f"- {icon} {check['name']}: {check['detail']} (required {check['required']})"
            )
    else:
        click.echo(json.dumps({"schema_version": SCHEMA_VERSION, **result}, indent=2))
    if strict and not result["ok"]:
        raise SystemExit(1)


POWER_EPILOG = """\b
Examples:
  ablift power --method fixed --baseline-rate 0.08 --n-per-variant 10000 --relative-mde 0.1
  ablift power --method fixed --baseline-rate 0.08 --n-per-variant 10000
  ablift power --method fixed --baseline-rate 0.08 --n-total 20000 --expected-split 0.9,0.1 --relative-mde 0.1
  ablift power --method fixed --metric arpu --baseline-mean 12.5 --baseline-sd 25 --n-per-variant 20000
  ablift power --method sequential --baseline-rate 0.04 --n-per-variant 50000 --relative-mde 0.1
"""


@cli.command(epilog=POWER_EPILOG)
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
    help="Required. 'fixed' is the classic single-look test; 'sequential' matches mSPRT analysis.",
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
@click.option(
    "--output",
    "output_path",
    type=click.Path(allow_dash=True),
    default=None,
    help="Path to output JSON. If omitted or '-', writes to stdout.",
)
def power(
    metric: str,
    method: str | None,
    n_per_variant: int | None,
    n_total: int | None,
    expected_split: str | None,
    relative_mde: float | None,
    target_power: float | None,
    baseline_rate: float | None,
    baseline_mean: float | None,
    baseline_sd: float | None,
    baseline_cv: float | None,
    n_variants: int,
    alpha: float,
    sequential_tau: float | None,
    cuped_r_squared: float | None,
    output_path: str | None,
) -> None:
    """Power for a given sample size, or the smallest lift it can detect."""
    from .planning import _resolve_split
    from .power import power_analysis

    if method is None:
        raise _missing_method_error(("sequential", "fixed"))
    if (n_per_variant is None) == (n_total is None):
        raise click.UsageError("Give exactly one of --n-per-variant or --n-total.")
    parsed_expected_split = (
        _parse_positional_expected_split(expected_split) if expected_split is not None else None
    )
    if parsed_expected_split is not None:
        if n_per_variant is not None:
            raise click.UsageError("Use --n-total (not --n-per-variant) with --expected-split.")
        if n_variants < 2:
            raise click.UsageError("n_variants must be at least 2 (control plus one treatment).")
        try:
            _resolve_split(parsed_expected_split, n_variants)
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc
    if relative_mde is not None and target_power is not None:
        raise click.UsageError(
            "Give --relative-mde to get the power, or --power to get the detectable lift, not both."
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

    resolved_cuped_r2 = cuped_r_squared
    if resolved_cuped_r2 is None:
        resolved_cuped_r2 = _load_cuped_r_squared_from_config() or 0.0

    try:
        result = power_analysis(
            metric=metric,
            method=method,
            n_per_variant=n_per_variant,
            n_total=n_total,
            expected_split=parsed_expected_split,
            relative_mde=relative_mde,
            power=None if relative_mde is not None else (target_power or 0.8),
            baseline_rate=baseline_rate,
            baseline_mean=baseline_mean,
            baseline_sd=baseline_sd,
            baseline_cv=baseline_cv,
            n_variants=n_variants,
            alpha=alpha,
            sequential_tau=sequential_tau,
            cuped_r_squared=resolved_cuped_r2,
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    rendered = json.dumps({"schema_version": SCHEMA_VERSION, **asdict(result)}, indent=2)
    if output_path:
        _write_text(output_path, rendered + "\n")
    else:
        click.echo(rendered)


SRM_EPILOG = """\b
Examples:
  ablift srm --visitors 50000,48500
  ablift srm --visitors 90400,9600 --expected-split 90,10
  ablift srm --visitors control=50000,treatment=48500
  echo '{"visitors": [50000, 48500]}' | ablift srm --input -
"""


@cli.command(epilog=SRM_EPILOG)
@click.option(
    "--visitors",
    type=str,
    default=None,
    help=(
        "Visitors per arm, as comma-separated counts in assignment order (e.g. '50000,48500') "
        "or name=count pairs (e.g. 'control=50000,treatment=48500')."
    ),
)
@click.option(
    "--expected-split",
    type=str,
    default=None,
    help=(
        "Expected traffic split weights, parsed like 'analyze --expected-split' (e.g. '90,10' "
        "or 'control=0.9,treatment=0.1'). [default: equal split]"
    ),
)
@click.option(
    "--input",
    "input_path",
    type=click.Path(exists=True, allow_dash=True),
    default=None,
    help="JSON file or '-' for stdin with 'visitors' and optional 'expected_split' fields.",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(allow_dash=True),
    default=None,
    help="Path to output JSON. If omitted or '-', writes to stdout.",
)
def srm(
    visitors: str | None,
    expected_split: str | None,
    input_path: str | None,
    output_path: str | None,
) -> None:
    """Check visitor counts for a sample ratio mismatch (the SRM check in analyze)."""
    from .connectors import build_srm_request_from_dict, parse_visitor_counts
    from .engine import evaluate_srm

    if (visitors is None) == (input_path is None):
        raise click.UsageError("Give exactly one of --visitors or --input.")
    try:
        split = _parse_expected_split_option(expected_split) if expected_split is not None else None
        if visitors is not None:
            counts = parse_visitor_counts(visitors)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    if input_path is not None:
        try:
            raw = _read_stdin() if input_path == "-" else Path(input_path).read_text("utf-8-sig")
            request = build_srm_request_from_dict(json.loads(raw))
        except ValueError as exc:  # includes json.JSONDecodeError
            source = "stdin" if input_path == "-" else input_path
            raise click.ClickException(f"Could not read {source}: {exc}") from exc
        counts = request["visitors"]
        if split is None:
            split = request["expected_split"]

    # A bad split/count combination is a usage error (exit 2) when a flag supplied either part.
    error = (
        click.UsageError
        if input_path is None or expected_split is not None
        else click.ClickException
    )
    try:
        if isinstance(split, dict) and isinstance(counts, list):
            raise ValueError(
                "A name=weight expected split needs named visitor counts (name=count)."
            )
        named = counts.items() if isinstance(counts, dict) else enumerate(counts, 1)
        arms = [VariantInput(name=str(name), visitors=n) for name, n in named]
        result = evaluate_srm(arms, expected_split=split)
    except ValueError as exc:
        raise error(str(exc)) from exc
    rendered = json.dumps({"schema_version": SCHEMA_VERSION, **asdict(result)}, indent=2)
    _write_text(output_path or "-", rendered + "\n")


DID_EPILOG = """\b
Examples:
  ablift did examples/geo_panel.csv --columns unit=region,period=week,outcome=sales,treated=live
  ablift did panel.xlsx --sheet Panel --output result.json
  ablift did panel.csv --validate-only
  ablift did panel.csv --output did.json --report did.md
  cat panel.csv | ablift did -
"""


@cli.command(epilog=DID_EPILOG)
@click.argument("input_arg", metavar="[INPUT]", required=False)
@click.option(
    "--input",
    "input_opt",
    default=None,
    help="Panel CSV/XLSX file, or '-' for CSV on stdin (alias for INPUT).",
)
@click.option(
    "--columns",
    type=str,
    default=None,
    help=(
        "Map headers to the roles unit, period, outcome and treated, as role=header,... "
        "[default: columns with those names]"
    ),
)
@click.option("--sheet", default=None, help="Excel sheet name.")
@click.option("--alpha", type=float, default=0.05, show_default=True, help="Significance level.")
@click.option(
    "--validate-only",
    is_flag=True,
    help="Check the panel and run pre-flight diagnostics without estimating the effect.",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(allow_dash=True),
    default=None,
    help="Path to output JSON. If omitted or '-', writes to stdout.",
)
@click.option(
    "--report",
    "report_path",
    type=click.Path(allow_dash=True),
    default=None,
    help="Optional path to output Markdown report ('-' for stdout).",
)
def did(
    input_arg: str | None,
    input_opt: str | None,
    columns: str | None,
    sheet: str | None,
    alpha: float,
    validate_only: bool,
    output_path: str | None,
    report_path: str | None,
) -> None:
    """Difference-in-differences for geo and switchback panels (one row per unit and period)."""
    from .connectors import ColumnMapping, parse_column_mapping, read_csv_text, read_table
    from .did import PANEL_ROLES, analyze_panel, build_panel, validate_panel
    from .reporting import render_did_report
    from .table import UsageOptionError

    if validate_only and report_path is not None:
        raise click.UsageError("--validate-only cannot be combined with --report.")
    _reject_report_on_json_stdout(output_path, report_path)
    input_path = _resolve_analyze_input(input_arg, input_opt)
    _validate_sheet_option(input_path, None, sheet)
    if not 0.0 < alpha < 1.0:
        raise click.UsageError(f"--alpha must be between 0 and 1, got {alpha}.")
    try:
        given = {} if columns is None else parse_column_mapping(columns, valid_roles=PANEL_ROLES)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from exc
    headers = {role: given.get(role, role) for role in PANEL_ROLES}
    if len(set(headers.values())) != len(headers):
        raise click.UsageError("--columns maps two roles to the same header.")
    mapping = ColumnMapping(roles=headers, shape="panel", primary_metric=None)

    try:
        if input_path == "-":
            rows = read_csv_text(_read_stdin(), mapping)
        else:
            rows = read_table(input_path, sheet, mapping)
        run = validate_panel if validate_only else analyze_panel
        result = run(build_panel(rows, headers), alpha=alpha)
    except UsageOptionError as exc:
        raise click.UsageError(str(exc)) from exc
    except (OSError, ValueError) as exc:
        source = "stdin" if input_path == "-" else input_path
        raise click.ClickException(f"Could not analyse {source}: {exc}") from exc
    writes = [(output_path or "-", json.dumps(result, indent=2, allow_nan=False) + "\n")]
    if report_path:
        writes.append((report_path, render_did_report(result)))
    _write_outputs(writes)


@cli.command("example-input")
def example_input() -> None:
    """Print an example input JSON to stdout."""
    click.echo(json.dumps(example_payload(), indent=2))


SCHEMA_EPILOG = """\b
Examples:
  ablift schema analyze-input
  ablift schema analyze-output
  ablift schema duration-input
  ablift schema duration-output
  ablift schema power-output
  ablift schema srm-output
  ablift schema did-output
  ablift schema did-validate-output
  ablift schema sequential-state
  ablift schema --all
  ablift schema analyze-input --output analyze-input.schema.json
"""


@cli.command(epilog=SCHEMA_EPILOG)
@click.argument("target", required=False, type=click.Choice(list(SCHEMA_NAMES)))
@click.option(
    "--all",
    "show_all",
    is_flag=True,
    help="Emit all input and output JSON Schemas in a single object.",
)
@click.option(
    "--output",
    "output_path",
    required=False,
    type=click.Path(allow_dash=True),
    help="Path to write JSON Schema output. If omitted or '-', writes to stdout.",
)
def schema(target: str | None, show_all: bool, output_path: str | None) -> None:
    """Print JSON Schema (Draft 2020-12) for ablift input and output contracts."""
    if show_all and target is not None:
        raise click.UsageError("Specify either a schema target or --all, not both.")
    if not show_all and target is None:
        names = ", ".join(SCHEMA_NAMES)
        raise click.UsageError(f"Specify a schema target ({names}) or pass --all.")

    payload = get_all_schemas() if show_all else get_schema(target or "")
    rendered = json.dumps(payload, indent=2)
    if output_path:
        _write_text(output_path, rendered + "\n")
    else:
        click.echo(rendered)


if __name__ == "__main__":
    cli()

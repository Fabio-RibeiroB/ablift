"""Look ledger for Bayesian analyses: ``ablift analyze --method bayesian --state PATH``.

A Bayesian posterior is a correct summary at every look, but the decision thresholds carry no
error rate across looks (see "Repeated Bayesian looks" in docs/methods.md). One run cannot tell
whether it is the experiment's only look, so the ledger makes it checkable between runs: each
look's ``input_hash`` is recorded, and a run is flagged ``bayesian_repeated_looks`` once the
experiment has been analyzed on more than one statistical payload. A re-run of a recorded
payload (the same hash) is not a new look.

The flag is a diagnostic: it never changes an estimate or a recommendation's action.

A look with fewer visitors than an earlier one is rejected unless forced: restated counts
(deduplication, bot filtering) are legitimate, so ``--force`` records the look with its
``mismatches`` and flags it ``state_mismatch``. Unlike a sequential history, the ledger carries no
statistical state forward, so only the forced look is flagged, and later looks are compared with
its counts. A changed metric, control or set of arms is a different decision and cannot be forced.

The module is light (standard library only) so ``ablift schema`` can import it.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from .state import (
    STATE_SCHEMA_VERSION,
    LookHistory,
    StateError,
    _is_int,
    _is_str_list,
    treatments_mismatch,
)

if TYPE_CHECKING:
    from .models import AnalysisInput, AnalysisResult

BAYESIAN = "bayesian"

_REQUIRED = ("state_schema_version", "method", "experiment_name", "created_at", "looks")
# Recorded since #307; a ledger written before records neither, and is not checked on them.
_OPTIONAL = ("primary_metric", "control_variant")
_LOOK_FIELDS = (
    "look_number",
    "timestamp",
    "look_id",
    "input_hash",
    "visitors",
    "recommendation_action",
)
# Recorded since #354, always together; a look written before records neither and was not forced.
_FORCE_FIELDS = ("forced", "mismatches")
_INPUT_HASH = re.compile(r"sha256:[0-9a-f]{64}")


class BayesianLookHistory(LookHistory):
    """The recorded looks of one Bayesian experiment, read from (and written to) ``path``.

    Use: ``load`` the file, ``check`` this look against it, pass the history to
    ``engine.analyze`` (which asks ``repeated``), then ``record`` the result and write the
    returned JSON to ``path``.
    """

    def __init__(self, path: str, data: dict[str, Any] | None) -> None:
        # Not LookHistory.__init__: a Bayesian look has no mSPRT tau to pin.
        self.path = path
        self._data = data
        self.mismatches: list[str] = []
        self.forced = False
        # The recorded look this run re-runs (same input_hash), set by ``check``.
        self._rerun: dict[str, Any] | None = None

    @staticmethod
    def _validate_data(data: Any, path: str) -> None:
        _validate(data, path)

    @property
    def compromised(self) -> bool:
        """Whether this look was forced past a visitor decrease, or re-runs one that was.

        Only the forced look: the ledger carries no statistical state to later looks.
        """
        return self.forced or (self._rerun is not None and self._rerun.get("forced", False))

    def check(self, inp: AnalysisInput, *, correction: str = "none", force: bool = False) -> None:
        """Raise ``StateError`` unless this look continues the experiment in the ledger.

        With ``force`` a visitor decrease is kept (``mismatches``, ``forced``) instead, to be
        recorded with the look and flagged ``state_mismatch``. Every other mismatch still raises.
        """
        if self._data is None:
            return
        from .parsing import compute_input_hash

        current = compute_input_hash(inp)
        self._rerun = next((look for look in self.looks if look["input_hash"] == current), None)
        before = self._data["experiment_name"]
        if inp.experiment_name != before:
            raise StateError(
                f"This look does not belong to the experiment in {self.path}: experiment_name "
                f"is {before!r} in the state file, {inp.experiment_name!r} now (CSV and XLSX "
                "inputs are named after the file; pass --experiment-name). Use one state file "
                "per experiment."
            )
        changed = self._arm_changes(inp)
        if changed:
            raise StateError(
                f"This look does not continue the Bayesian experiment in {self.path}: "
                f"{changed}. Use one state file per experiment."
            )
        header = self._header_changes(inp)
        decreases = [] if self._rerun is not None else self._visitor_decreases(inp)
        if header or (decreases and not force):
            listed = "\n".join(f"  - {c}" for c in [*header.values(), *decreases])
            advice = [
                "Every look must analyze the cumulative data of the same experiment, metric and "
                "control."
            ]
            if header:
                if force:
                    advice.append("--force cannot record a look with another metric or control.")
                advice.append(
                    "Use one state file per experiment and primary metric."
                    if "primary_metric" in header
                    else "Use one state file per experiment."
                )
            else:
                advice.append(
                    "If the data was restated (deduplication, bot filtering), pass --force to "
                    "record the look anyway (flagged state_mismatch); later looks are compared "
                    "with its counts."
                )
            raise StateError(
                f"This look does not continue the Bayesian experiment in {self.path}:\n{listed}\n"
                + "\n".join(advice)
            )
        self.mismatches = decreases
        self.forced = bool(decreases)

    def _header_changes(self, inp: AnalysisInput) -> dict[str, str]:
        """How this look's metric and control differ from the ledger's, where it records them."""
        assert self._data is not None
        now = {
            "primary_metric": inp.primary_metric,
            "control_variant": next(v.name for v in inp.variants if v.is_control),
        }
        return {
            field: f"{field}: {self._data[field]!r} in the state file, {now[field]!r} now"
            for field in _OPTIONAL
            if field in self._data and self._data[field] != now[field]
        }

    def _visitor_decreases(self, inp: AnalysisInput) -> list[str]:
        """Arms with fewer visitors than at a look since the last forced one (that look
        included): a forced look restated the counts, so later looks continue from it."""
        start = max((i for i, look in enumerate(self.looks) if look.get("forced")), default=0)
        out = []
        for variant in inp.variants:
            old = max(look["visitors"].get(variant.name, 0) for look in self.looks[start:])
            if variant.visitors < old:
                out.append(
                    f"visitors for {variant.name} decreased from {old} to {variant.visitors} "
                    "(looks must use cumulative totals, not one period's data)"
                )
        return out

    def _arm_changes(self, inp: AnalysisInput) -> str | None:
        """How this look's arms differ from the first recorded look's, or None."""
        recorded = set(self.looks[0]["visitors"])
        control = next(v.name for v in inp.variants if v.is_control)
        if control in recorded:
            return treatments_mismatch(recorded - {control}, inp)
        # The ledger does not say which arm was the control, so list every arm.
        now = sorted(v.name for v in inp.variants)
        return f"arms: {sorted(recorded)} in the state file, {now} now"

    def repeated(self, input_hash: str) -> bool:
        """Whether a recorded look analyzed another payload than ``input_hash``'s."""
        return any(look["input_hash"] != input_hash for look in self.looks)

    def record(
        self,
        inp: AnalysisInput,
        result: AnalysisResult,
        *,
        correction: str = "none",
        now: datetime | None = None,
    ) -> str:
        """The state file's new content: the ledger with this look appended.

        Unchanged when the look's ``input_hash`` is already recorded (a re-run, not a new look).
        """
        settings = result.analysis_settings
        stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        data: dict[str, Any]
        if self._data is None:
            data = {
                "state_schema_version": STATE_SCHEMA_VERSION,
                "method": BAYESIAN,
                "experiment_name": inp.experiment_name,
                "primary_metric": inp.primary_metric,
                "control_variant": next(v.name for v in inp.variants if v.is_control),
                "created_at": stamp,
                "looks": [],
            }
        else:
            data = {**self._data, "looks": list(self.looks)}
        if all(look["input_hash"] != settings.input_hash for look in data["looks"]):
            data["looks"].append(
                {
                    "look_number": self.look_number,
                    "timestamp": stamp,
                    "look_id": settings.look_id,
                    "input_hash": settings.input_hash,
                    "visitors": {v.name: int(v.visitors) for v in inp.variants},
                    "recommendation_action": (
                        result.recommendation.action if result.recommendation is not None else None
                    ),
                    "forced": self.forced,
                    "mismatches": list(self.mismatches),
                }
            )
        # Never write a file the loader (and the schema) would reject at the next look.
        _validate(data, self.path)
        return json.dumps(data, indent=2) + "\n"


def _validate(data: Any, path: str) -> None:
    """Raise ``StateError`` unless ``data`` is a Bayesian state file this module reads."""

    def fail(msg: str) -> StateError:
        return StateError(f"State file {path} is not a usable Bayesian state file: {msg}")

    if not isinstance(data, dict):
        raise fail("it must hold a JSON object.")
    method = data.get("method")
    if method != BAYESIAN:
        if method is None and "treatments" in data:
            method = "sequential"  # sequential state files carry no method field
        if method in ("sequential", "group-sequential"):
            raise fail(
                f"it records a {method} test; analyze it with --method {method}, or start a "
                "new state file."
            )
        if "method" not in data:
            raise fail(
                'it has no "method" field. A Bayesian state file records "method": '
                '"bayesian"; restore that field, or start a new state file.'
            )
        raise fail(f'"method" is {method!r}, not "bayesian"; start a new state file.')
    version = data.get("state_schema_version")
    if version != STATE_SCHEMA_VERSION:
        raise fail(
            f"unsupported state_schema_version {version!r} (this ablift reads "
            f"{STATE_SCHEMA_VERSION!r})."
        )
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise fail(f"missing field(s) {', '.join(missing)}.")
    extra = sorted(set(data) - set(_REQUIRED) - set(_OPTIONAL))
    if extra:
        raise fail(f"unknown field(s) {', '.join(extra)}.")
    for key in ("experiment_name", "created_at", *(k for k in _OPTIONAL if k in data)):
        if not isinstance(data[key], str):
            raise fail(f"{key} must be a string.")
    looks: Any = data["looks"]
    if not isinstance(looks, list) or not looks:
        raise fail("looks must be a non-empty list.")
    for i, look in enumerate(looks):
        problem = _look_problem(look, i + 1)
        if problem:
            raise fail(f"looks[{i}]{problem}")
    hashes = [look["input_hash"] for look in looks]
    if len(set(hashes)) != len(hashes):
        raise fail("two looks share an input_hash (a re-run is not recorded as a new look).")


def _look_problem(look: Any, number: int) -> str | None:
    """What is wrong with one recorded look, or None."""
    if not isinstance(look, dict):
        return " must be an object."
    if set(look) not in (set(_LOOK_FIELDS), {*_LOOK_FIELDS, *_FORCE_FIELDS}):
        return (
            f" must have exactly the fields {', '.join(_LOOK_FIELDS)}, optionally with "
            f"{' and '.join(_FORCE_FIELDS)} together."
        )
    if "forced" in look:
        if not isinstance(look["forced"], bool):
            return ".forced must be true or false."
        if not _is_str_list(look["mismatches"]):
            return ".mismatches must be a list of strings."
        if look["forced"] != bool(look["mismatches"]):
            return ".forced must be true exactly when mismatches is non-empty."
    if not _is_int(look["look_number"]) or look["look_number"] != number:
        return f".look_number must be {number}."
    if not isinstance(look["timestamp"], str):
        return ".timestamp must be a string."
    look_id = look["look_id"]
    if look_id is not None and (not isinstance(look_id, str) or not look_id):
        return ".look_id must be a non-empty string or null."
    if not isinstance(look["input_hash"], str) or not _INPUT_HASH.fullmatch(look["input_hash"]):
        return ".input_hash must be 'sha256:' followed by 64 hex digits."
    visitors: Any = look["visitors"]
    if (
        not isinstance(visitors, dict)
        or not _is_str_list(list(visitors))
        or not all(_is_int(v) and v >= 0 for v in visitors.values())
    ):
        return ".visitors must map variant names to whole numbers >= 0."
    action = look["recommendation_action"]
    if action is not None and not isinstance(action, str):
        return ".recommendation_action must be a string or null."
    return None

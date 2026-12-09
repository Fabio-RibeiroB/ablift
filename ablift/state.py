"""Look-by-look state for sequential (mSPRT) analyses: ``ablift analyze --state PATH``.

The mSPRT's always-valid guarantee assumes every look re-analyzes the *cumulative* data of one
experiment with one fixed test. A state file makes that checkable between runs: the first look
records the experiment's configuration, and every look is appended to its history. A later look
that drops data (a count goes down) or changes the test (tau, alpha, correction, metric, the
variant set) is rejected unless forced, and a forced look is recorded with what it broke.

The history also carries each treatment's running maximum e-value, ``max_{s <= t} E_s``, over
the looks not recorded with ``--force``. By
Ville's inequality the mSPRT crosses ``1/alpha`` at *any* look with probability at most
``alpha`` under the null, so a rejection may stand from the look it first happened: for the
corrections that keep that guarantee across looks (``none``, ``bonferroni``, ``holm``) the
verdict is decided on the running maximum (see docs/methods.md).

The module is light (standard library only) so ``ablift schema`` can import it.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from .jsonio import loads_json

if TYPE_CHECKING:
    from .models import AnalysisInput, AnalysisResult, ComparisonResult

STATE_SCHEMA_VERSION = "1"

# Corrections whose error guarantee covers rejections accumulated across looks, so a crossed
# threshold may stay crossed. bh and ebh control the FDR of one look's rejections only, unless
# there is one treatment: they then reject exactly when bonferroni does (see stopping_rule).
STICKY_CORRECTIONS = frozenset({"none", "bonferroni", "holm"})

# The cumulative counts per arm that may never go down between looks, by primary metric.
COUNT_FIELDS: dict[str, tuple[str, ...]] = {
    "conversion_rate": ("visitors", "conversions"),
    "arpu": ("visitors", "revenue_sum"),
    "ratio": ("visitors", "numerator_sum", "denominator_sum"),
}

_CONFIG_FIELDS = (
    "experiment_name",
    "primary_metric",
    "alpha",
    "correction",
    "control_variant",
    "cuped",
)
_REQUIRED = (
    "state_schema_version",
    *_CONFIG_FIELDS,
    "treatments",
    "sequential_tau",
    "sequential_tau_explicit",
    "created_at",
    "looks",
)
_CUPED_SETTINGS_FIELDS = ("covariates", "n_covariates", "folds", "seed")
_LOOK_FIELDS = (
    "look_number",
    "timestamp",
    "forced",
    "mismatches",
    "arms",
    "comparisons",
    "recommendation_action",
)

_ARM_FIELDS = {"visitors", "conversions", "revenue_sum", "numerator_sum", "denominator_sum"}
_COUNT_ARM_FIELDS = {"visitors", "conversions"}  # whole numbers of units
_CORRECTIONS = ("none", "bonferroni", "holm", "bh", "ebh")  # stats.CORRECTIONS, kept light
_COMPARISON_NUMBERS = {
    "e_value",
    "running_max_e_value",
    "absolute_lift",
    "sequential_tau",
}
_COMPARISON_INTERVAL = {"ci_low", "ci_high", "running_ci_low", "running_ci_high"}  # or null
# p_value and significant are both null for an ARPU arm with fewer than 2 visitors (#243).
_COMPARISON_FIELDS = {*_COMPARISON_NUMBERS, *_COMPARISON_INTERVAL, "p_value", "significant"}

# A pinned default tau more than this factor away from the current look's default, either way,
# is flagged stale_sequential_tau.
STALE_TAU_RATIO = 10.0


@contextmanager
def _locked(path: str) -> Iterator[None]:
    """Hold an exclusive advisory lock on ``.<name>.lock`` beside the file ``path`` names.

    A symlinked ``path`` is followed, as the write follows it, so every route to one state file
    takes the same lock. The lock file stays: deleting it would let a run waiting on the old
    file race a new one. A lock file that cannot be opened (another user's, say) means no lock,
    and the unchanged check alone guards the write. A read-only directory never gets this far:
    the write cannot stage its temporary file there.
    """
    real = os.path.realpath(path)
    lock_path = os.path.join(os.path.dirname(real), f".{os.path.basename(real)[:100]}.lock")
    try:
        fh = open(lock_path, "a+b")  # noqa: SIM115 -- closed below, after the lock is released
    except OSError:
        fh = None
    if fh is None:
        yield
        return
    with fh:
        if sys.platform == "win32":
            import msvcrt

            fh.seek(0)
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
            except OSError as exc:  # LK_LOCK gives up after about 10 s of retries
                raise StateError(
                    f"State file {path} is locked by another run; nothing was written. "
                    "Re-run this look."
                ) from exc
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh, fcntl.LOCK_EX)
            yield  # closing the file releases the lock


class StateError(ValueError):
    """A state file that cannot be used, or a look that breaks it (exit code 1)."""


class TauPins:
    """Each treatment's mSPRT tau: pinned at earlier looks, and the one this look used.

    A treatment's tau is pinned at its first look, unless that look's default came from data
    with no signal (both means 0, a conversion tau at its floor, or sparse conversions with an
    expected 2x2 cell below 5; see ``engine._default_tau_is_pinnable``). That default is
    recomputed at each look until it can be pinned. An explicit ``--sequential-tau`` is always
    pinned, and remembered as explicit.

    A default pinned early can drift far from the default the data gives later, when the rates
    turn out much higher or lower than at the first look. ``stale`` names the treatments whose
    pinned default is more than ``STALE_TAU_RATIO`` times off this look's, either way.
    """

    def __init__(self, pinned: dict[str, float | None], explicit: list[str]) -> None:
        self._pinned = dict(pinned)
        self._explicit = set(explicit)
        self.used: dict[str, float] = {}
        self.pin: dict[str, bool] = {}
        self.explicit_now: dict[str, bool] = {}
        self.defaults: dict[str, float | None] = {}

    def pinned(self, treatment: str) -> float | None:
        return self._pinned.get(treatment)

    def use(
        self, treatment: str, tau: float, *, pin: bool, explicit: bool, default: float | None
    ) -> None:
        """Record the tau this look used for ``treatment``.

        ``pin``: whether it is fixed for later looks. ``explicit``: whether this look passed
        ``--sequential-tau``. ``default``: this look's own default tau, or None when the data is
        too sparse to set one from.
        """
        self.used[treatment] = tau
        self.pin[treatment] = pin
        self.explicit_now[treatment] = explicit
        self.defaults[treatment] = default

    def pinned_explicitly(self, treatment: str) -> bool:
        """Whether the tau pinned after this look was chosen: some look passed it as ``--sequential-tau``.

        A look that passes the pinned value marks it chosen. One that passes a different value
        (only possible with ``--force``) leaves the pin as it was, chosen or not.
        """
        if treatment in self._explicit:
            return True
        pinned = self._pinned.get(treatment)
        passed = self.explicit_now.get(treatment, False)
        return passed and (pinned is None or self.used.get(treatment) == pinned)

    def stale(self) -> list[str]:
        """Treatments whose pinned *default* tau is far from this look's default."""
        out = []
        for treatment in self.used:
            pinned, default = self._pinned.get(treatment), self.defaults.get(treatment)
            if (
                pinned is None
                or default is None
                or default <= 0
                or treatment in self._explicit
                or self.explicit_now[treatment]
            ):
                continue
            if max(pinned / default, default / pinned) > STALE_TAU_RATIO:
                out.append(treatment)
        return out


def treatments_mismatch(recorded: Iterable[str], inp: AnalysisInput) -> str | None:
    """How this look's treatment arms differ from the ``recorded`` ones, or None."""
    before = set(recorded)
    now = {v.name for v in inp.variants if not v.is_control}
    if now == before:
        return None
    return f"treatments: {sorted(before)} in the state file, {sorted(now)} now"


class LookHistory:
    """The recorded looks of one sequential experiment, read from (and written to) ``path``.

    Use: ``load`` the file, ``check`` this look against it, pass the history to
    ``engine.analyze`` (which asks for ``sequential_taus``, ``decision_e_values`` and
    ``settings``), then ``record`` the result and write the returned JSON to ``path`` inside
    ``unchanged()``.
    """

    # The file's text as ``load`` read it; None when it did not exist (the first look).
    _read_text: str | None = None

    def __init__(self, path: str, data: dict[str, Any] | None) -> None:
        self.path = path
        self._data = data
        self.mismatches: list[str] = []
        self.forced = False
        self._taus = (
            TauPins({}, [])
            if data is None
            else TauPins(data["sequential_tau"], data["sequential_tau_explicit"])
        )

    @classmethod
    def load(cls, path: str) -> LookHistory:
        """Read ``path``; a missing file is an empty history (the first look)."""
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except FileNotFoundError:
            return cls(path, None)
        except (OSError, UnicodeDecodeError) as exc:
            reason = exc.strerror if isinstance(exc, OSError) and exc.strerror else exc
            raise StateError(f"Could not read state file {path}: {reason}") from exc
        try:
            data = loads_json(text)
        except json.JSONDecodeError as exc:
            raise StateError(f"Could not read state file {path}: not valid JSON ({exc}).") from exc
        except ValueError as exc:
            raise StateError(f"Could not read state file {path}: {exc}") from exc
        cls._validate_data(data, path)
        history = cls(path, _with_stripped_names(data))
        history._read_text = text
        return history

    @contextmanager
    def unchanged(self) -> Iterator[None]:
        """Hold the state file's lock while the body writes, once ``path`` is checked unchanged.

        Raises ``StateError`` if ``path`` no longer holds what ``load`` read: another run
        recorded a look in the meantime, and writing this look's state would drop that one. The
        lock makes the check and the write one step, so two runs cannot both pass the check.
        """
        with _locked(self.path):
            self._check_unchanged()
            yield

    def _check_unchanged(self) -> None:
        try:
            with open(self.path, encoding="utf-8") as fh:
                now: str | None = fh.read()
        except FileNotFoundError:
            now = None
        except (OSError, UnicodeDecodeError):
            now = ""  # unreadable now: it changed, since load could read it (or it was missing)
        if now != self._read_text:
            raise StateError(
                f"State file {self.path} changed during this run (another run wrote to it), so "
                "nothing was written. Re-run this look."
            )

    @staticmethod
    def _validate_data(data: Any, path: str) -> None:
        _validate(data, path)

    @property
    def looks(self) -> list[dict[str, Any]]:
        return [] if self._data is None else self._data["looks"]

    @property
    def look_number(self) -> int:
        return len(self.looks) + 1

    @property
    def compromised(self) -> bool:
        """Whether this look or an earlier one was forced past a mismatch."""
        return self.forced or any(look["forced"] for look in self.looks)

    def check(self, inp: AnalysisInput, *, correction: str, force: bool) -> None:
        """Compare this look with the recorded ones; raise ``StateError`` on a mismatch.

        With ``force`` the mismatches are kept (``mismatches``, ``forced``) instead, to be
        recorded with the look and flagged ``state_mismatch``.
        """
        if self._data is None:
            return
        mismatches = self._config_mismatches(inp, correction) + self._count_mismatches(inp)
        if mismatches and not force:
            listed = "\n".join(f"  - {m}" for m in mismatches)
            raise StateError(
                f"This look does not continue the sequential experiment in {self.path} "
                f"(look {self.look_number}):\n{listed}\n"
                "Every look must re-analyze the cumulative data of the same experiment with "
                "the same settings, or the always-valid error guarantee no longer holds. Pass "
                "--force to record the look anyway (flagged state_mismatch)."
            )
        self.mismatches = mismatches
        self.forced = bool(mismatches)

    def _config_mismatches(self, inp: AnalysisInput, correction: str) -> list[str]:
        assert self._data is not None
        control = next(v.name for v in inp.variants if v.is_control)
        now = {
            "experiment_name": inp.experiment_name,
            "primary_metric": inp.primary_metric,
            "alpha": inp.alpha,
            "correction": correction,
            "control_variant": control,
            "cuped": _uses_cuped(inp),
        }
        out = []
        for field in _CONFIG_FIELDS:
            before = self._data[field]
            if now[field] != before:
                hint = (
                    " (CSV and XLSX inputs are named after the file; pass --experiment-name)"
                    if field == "experiment_name"
                    else ""
                )
                out.append(f"{field}: {before!r} in the state file, {now[field]!r} now{hint}")
        # Absent in files written without CUPED, or before these settings were recorded.
        before, current = self._data.get("cuped_settings"), _cuped_settings(inp)
        if before is not None and current is not None:
            added = _new_missing_indicators(before, current, inp)
            if _cuped_changed(before, _without_covariates(current, added)):
                out.append(f"cuped_settings: {before!r} in the state file, {current!r} now")
        treatments = [v.name for v in inp.variants if not v.is_control]
        changed = treatments_mismatch(self._data["treatments"], inp)
        if changed:
            out.append(changed)
        if inp.sequential_tau is not None:
            for name, pinned in self._data["sequential_tau"].items():
                if name in treatments and pinned is not None and pinned != inp.sequential_tau:
                    out.append(
                        f"sequential_tau: {pinned!r} for {name} at earlier looks, "
                        f"{inp.sequential_tau!r} now"
                    )
        return out

    def _count_mismatches(self, inp: AnalysisInput) -> list[str]:
        """Counts below their maximum over all earlier looks, forced ones included.

        Against the maximum rather than the last look, so a forced look with lower counts
        (one day's export, say) does not lower the bar for the looks after it.
        """
        out = []
        for variant in inp.variants:
            for field in COUNT_FIELDS.get(inp.primary_metric, ("visitors",)):
                earlier = [
                    look["arms"][variant.name][field]
                    for look in self.looks
                    if field in look["arms"].get(variant.name, {})
                ]
                old, new = max(earlier, default=None), _count(variant, field)
                if old is not None and new < old:
                    out.append(
                        f"{field} for {variant.name} decreased from {old!r} to {new!r} "
                        "(looks must use cumulative totals, not one period's data)"
                    )
        return out

    def sequential_taus(self) -> TauPins:
        """Each treatment's tau from earlier looks, so a data-dependent default stays fixed.

        The engine records in the returned ``TauPins`` the tau it uses for each treatment.
        """
        return self._taus

    def stopping_rule(self, correction: str, treatments: int) -> str:
        """``running_max`` when a threshold crossed at an earlier look may stay crossed.

        Under a sticky correction, and under bh or ebh with one treatment: with ``m = 1`` both
        reject when ``e >= 1/alpha`` (``p <= alpha``), the same test as bonferroni, and their
        FDR is its family-wise error rate.
        """
        sticky = correction in STICKY_CORRECTIONS or treatments == 1
        return "running_max" if sticky else "current_look"

    def _counted_looks(self, treatment: str) -> list[tuple[int, dict[str, Any]]]:
        """``(look_number, record)`` of the earlier looks of ``treatment`` this look builds on.

        Those that ran the same test as this look: not forced (their data broke the test's
        assumptions, so their evidence must not keep a later verdict significant) and with the
        tau this look uses. Once tau is pinned that is every unforced look; looks from before a
        default tau could be pinned (see ``TauPins``) ran another test and are left out.
        """
        tau = self._taus.used.get(treatment)
        return [
            (look["look_number"], look["comparisons"][treatment])
            for look in self.looks
            if not look["forced"]
            and treatment in look["comparisons"]
            and look["comparisons"][treatment]["sequential_tau"] == tau
        ]

    def _running_max(self, comp: ComparisonResult) -> tuple[float, int, int]:
        """The running max e-value of ``comp``'s treatment, the look it was reached at, and
        the sign of that look's ``absolute_lift``."""
        best, at = float(comp.e_value or 0.0), self.look_number
        sign = _sign(comp.absolute_lift)
        for number, record in self._counted_looks(comp.treatment):
            if record["e_value"] > best:
                best, at, sign = record["e_value"], number, _sign(record["absolute_lift"])
        return best, at, sign

    def running_max_e_values(self, comparisons: list[ComparisonResult]) -> dict[str, float]:
        """``max_{s <= t} E_s`` per treatment over the counted earlier looks and this one."""
        return {comp.treatment: self._running_max(comp)[0] for comp in comparisons}

    def running_intervals(
        self, comparisons: list[ComparisonResult]
    ) -> dict[str, dict[str, float | None]]:
        """Per treatment, the intersection of the always-valid intervals of the counted looks.

        With tau and alpha fixed, the looks' intervals form one confidence sequence, which
        covers the true difference at every look at once, so its running intersection has
        the same coverage. An unbounded interval adds nothing. The bounds are null when no
        look has an interval, or when the intervals do not overlap (data that breaks the
        test's assumptions, or a miss with probability at most alpha).
        """
        out: dict[str, dict[str, float | None]] = {}
        for comp in comparisons:
            intervals = [
                (r["ci_low"], r["ci_high"])
                for _, r in self._counted_looks(comp.treatment)
                if r["ci_low"] is not None and r["ci_high"] is not None
            ]
            if comp.ci_low is not None and comp.ci_high is not None:
                intervals.append((comp.ci_low, comp.ci_high))
            low = max((lo for lo, _ in intervals), default=None)
            high = min((hi for _, hi in intervals), default=None)
            if low is None or high is None or low > high:
                low = high = None
            out[comp.treatment] = {"ci_low": low, "ci_high": high}
        return out

    def decision_e_values(
        self, comparisons: list[ComparisonResult], correction: str
    ) -> dict[str, float] | None:
        """The e-values to decide this look on, or None to decide on this look's own.

        Under a sticky stopping rule, each treatment's running maximum: a threshold crossed at
        an earlier look stays crossed. Not once the estimate has changed sign since the first
        significant look, or since the look the running max came from (which may not have been
        significant: under holm a threshold can fall at a later look when another treatment
        crosses), where this look's e-value is used instead (never less conservative).
        """
        if self.stopping_rule(correction, len(comparisons)) != "running_max":
            return None
        out = {}
        for comp in comparisons:
            best, _, best_sign = self._running_max(comp)
            sign = _sign(comp.absolute_lift)
            direction = self._first_significant_direction(comp.treatment)
            flipped = sign != best_sign or (direction is not None and sign != direction)
            out[comp.treatment] = float(comp.e_value or 0.0) if flipped else best
        return out

    def _first_significant_direction(self, treatment: str) -> int | None:
        for _, comp in self._counted_looks(treatment):
            if comp["significant"]:
                return _sign(comp["absolute_lift"])
        return None

    def settings(
        self,
        comparisons: list[ComparisonResult],
        *,
        correction: str,
        decision_e_values: dict[str, float] | None,
    ) -> dict[str, Any]:
        """The ``analysis_settings.sequential_state`` object for this look.

        ``decision_e_values`` as ``decision_e_values`` returned it (None: this look's own).
        """
        sequential_taus = self._taus
        decided = decision_e_values or {c.treatment: float(c.e_value or 0.0) for c in comparisons}
        return {
            "look_number": self.look_number,
            "previous_looks": [dict(look) for look in self.looks],
            "stopping_rule": self.stopping_rule(correction, len(comparisons)),
            "sequential_tau": {c.treatment: sequential_taus.used[c.treatment] for c in comparisons},
            "sequential_tau_pinned": {
                c.treatment: sequential_taus.pin[c.treatment] for c in comparisons
            },
            "default_sequential_tau": {
                c.treatment: sequential_taus.defaults[c.treatment] for c in comparisons
            },
            "stale_sequential_tau": sequential_taus.stale(),
            "running_max_e_values": self.running_max_e_values(comparisons),
            "running_max_look_numbers": {c.treatment: self._running_max(c)[1] for c in comparisons},
            "decision_e_values": {c.treatment: decided[c.treatment] for c in comparisons},
            "running_intervals": self.running_intervals(comparisons),
            "forced": self.forced,
            "mismatches": list(self.mismatches),
        }

    def record(
        self,
        inp: AnalysisInput,
        result: AnalysisResult,
        *,
        correction: str,
        now: datetime | None = None,
    ) -> str:
        """The state file's new content: the history with ``result`` appended as a look."""
        seq = result.analysis_settings.sequential_state
        if seq is None:
            raise ValueError("record() needs a result analyzed with this history.")
        stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        data: dict[str, Any]
        if self._data is None:
            data = {
                "state_schema_version": STATE_SCHEMA_VERSION,
                "experiment_name": inp.experiment_name,
                "primary_metric": inp.primary_metric,
                "alpha": inp.alpha,
                "correction": correction,
                "control_variant": result.control_variant,
                "cuped": _uses_cuped(inp),
                "treatments": [c.treatment for c in result.comparisons],
                "sequential_tau": {},
                "sequential_tau_explicit": [],
                "created_at": stamp,
                "looks": [],
            }
            settings = _cuped_settings(inp)
            if settings is not None:
                data["cuped_settings"] = settings
        else:
            data = {**self._data, "looks": list(self.looks)}
            # A look that added a missing indicator records it, so a later look without it
            # is a mismatch.
            before, settings = data.get("cuped_settings"), _cuped_settings(inp)
            if (
                not self.forced
                and before is not None
                and settings is not None
                and _new_missing_indicators(before, settings, inp)
            ):
                data["cuped_settings"] = settings
        # A pinned tau is kept; one still unpinned (null) takes this look's when it is pinnable.
        # A treatment added by a forced look gets its own.
        taus = dict(data["sequential_tau"])
        for name, tau in seq["sequential_tau"].items():
            if taus.get(name) is None:
                taus[name] = tau if seq["sequential_tau_pinned"][name] else None
        data["sequential_tau"] = taus
        data["sequential_tau_explicit"] = sorted(
            name for name in taus if taus[name] is not None and self._taus.pinned_explicitly(name)
        )
        fields = COUNT_FIELDS.get(inp.primary_metric, ("visitors",))
        running = seq["running_max_e_values"]
        intervals = seq["running_intervals"]
        data["looks"].append(
            {
                "look_number": self.look_number,
                "timestamp": stamp,
                "forced": self.forced,
                "mismatches": list(self.mismatches),
                "arms": {v.name: {f: _count(v, f) for f in fields} for v in inp.variants},
                "comparisons": {
                    c.treatment: {
                        "e_value": c.e_value,
                        "running_max_e_value": running[c.treatment],
                        "p_value": c.p_value,
                        "significant": c.significant,
                        "absolute_lift": c.absolute_lift,
                        "sequential_tau": seq["sequential_tau"][c.treatment],
                        "ci_low": c.ci_low,
                        "ci_high": c.ci_high,
                        "running_ci_low": intervals[c.treatment]["ci_low"],
                        "running_ci_high": intervals[c.treatment]["ci_high"],
                    }
                    for c in result.comparisons
                },
                "recommendation_action": (
                    result.recommendation.action if result.recommendation is not None else None
                ),
            }
        )
        # Never write a file the loader (and the schema) would reject at the next look.
        _validate(data, self.path)
        return json.dumps(data, indent=2) + "\n"


def _with_stripped_names(data: dict[str, Any]) -> dict[str, Any]:
    """A validated ledger with its variant names read as the parser now reads input names.

    0.8.0 recorded names with their surrounding whitespace; input names are now stripped
    (``table.variant_name``, which would import numpy here). A ledger in which two names would
    merge keeps them as recorded.
    """
    clashed = False

    def keyed(names: dict[str, Any]) -> dict[str, Any]:
        nonlocal clashed
        out = {name.strip(): value for name, value in names.items()}
        clashed = clashed or len(out) != len(names)
        return out

    out = dict(data)
    if "control_variant" in out:
        out["control_variant"] = out["control_variant"].strip()
    if "treatments" in out:
        out["treatments"] = list(keyed(dict.fromkeys(out["treatments"])))
    if "sequential_tau" in out:
        out["sequential_tau"] = keyed(out["sequential_tau"])
        out["sequential_tau_explicit"] = [n.strip() for n in out["sequential_tau_explicit"]]
    out["looks"] = [
        {k: keyed(v) if k in ("arms", "comparisons", "visitors") else v for k, v in look.items()}
        for look in out["looks"]
    ]
    return data if clashed else out


def _count(variant: Any, field: str) -> int | float:
    value = getattr(variant, field)
    if field in ("visitors", "conversions"):
        return int(value)
    return float(value or 0.0)


def _uses_cuped(inp: AnalysisInput) -> bool:
    """Whether the look carries CUPED covariates (``engine._has_cuped``, kept light)."""
    return any(
        v.covariate_sum is not None
        or v.covariate_sum_squares is not None
        or v.outcome_covariate_sum is not None
        or v.covariate_sums is not None
        or v.covariate_gram is not None
        or v.outcome_covariate_sums is not None
        for v in inp.variants
    )


def _cuped_settings(inp: AnalysisInput) -> dict[str, Any] | None:
    """What defines the CUPED adjustment: the covariates and any cross-fitting; None without CUPED."""
    if not _uses_cuped(inp):
        return None
    count = max(len(v.covariate_sums or [None]) for v in inp.variants)
    cross_fit = inp.cross_fit_cuped
    names = inp.covariate_names
    if cross_fit is not None:
        covariates = cross_fit.diagnostics["covariates"]
        names = [c["name"] for c in covariates]
        count = len(covariates)
    elif names is None:
        header = inp.input_interpretation.get("column_roles", {}).get("covariate")
        names = None if header is None else [header]
    return {
        "covariates": None if names is None else list(names),
        "n_covariates": count,
        "folds": None if cross_fit is None else cross_fit.folds,
        "seed": None if cross_fit is None else cross_fit.seed,
    }


def _cuped_changed(before: dict[str, Any], current: dict[str, Any]) -> bool:
    """Whether two looks' CUPED settings differ; unnamed covariates (JSON input) match any name."""
    unnamed = before["covariates"] is None or current["covariates"] is None
    keys = [k for k in _CUPED_SETTINGS_FIELDS if not (unnamed and k == "covariates")]
    return any(before[k] != current[k] for k in keys)


def _new_missing_indicators(
    before: dict[str, Any], current: dict[str, Any], inp: AnalysisInput
) -> set[str]:
    """The ``--cuped-missing`` indicators this look adds to the covariates the state file lists.

    A covariate gets its ``<column>_missing`` indicator at the first look with a blank in it.
    Earlier looks had none (a blank fails without the option and adds the indicator with
    it), so there the indicator would have been a constant 0, which CUPED gives no weight:
    theta and the adjusted means are the ones the earlier looks would have had with it. Only
    the variance's small-sample factor (N - K) / (N - K - rank) moves, by about 1 / (N - K).
    """
    missing = inp.input_interpretation.get("cuped_missing")
    if missing is None or before["covariates"] is None or current["covariates"] is None:
        return set()
    generated = {c["indicator"] for c in missing["covariates"].values()} - {None}
    return generated - set(before["covariates"])


def _without_covariates(settings: dict[str, Any], names: set[str]) -> dict[str, Any]:
    if not names:
        return settings
    kept = [c for c in settings["covariates"] if c not in names]
    return {**settings, "covariates": kept, "n_covariates": settings["n_covariates"] - len(names)}


def _sign(value: float) -> int:
    return (value > 0) - (value < 0)


def _validate(data: Any, path: str) -> None:
    """Raise ``StateError`` unless ``data`` has the shape this module reads and echoes."""

    def fail(msg: str) -> StateError:
        return StateError(f"State file {path} is not a usable ablift state file: {msg}")

    if not isinstance(data, dict):
        raise fail("it must hold a JSON object.")
    version = data.get("state_schema_version")
    if version != STATE_SCHEMA_VERSION:
        raise fail(
            f"unsupported state_schema_version {version!r} (this ablift reads "
            f"{STATE_SCHEMA_VERSION!r})."
        )
    if data.get("method") in ("group-sequential", "bayesian"):
        method = data["method"]
        raise fail(f"it records a {method} test; analyze it with --method {method}.")
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise fail(f"missing field(s) {', '.join(missing)}.")
    for key in ("experiment_name", "control_variant"):
        if not isinstance(data[key], str):
            raise fail(f"{key} must be a string.")
    if data["primary_metric"] not in COUNT_FIELDS:
        raise fail(f"primary_metric must be one of {', '.join(COUNT_FIELDS)}.")
    if data["correction"] not in _CORRECTIONS:
        raise fail(f"correction must be one of {', '.join(_CORRECTIONS)}.")
    if not _is_number(data["alpha"]) or not 0 < data["alpha"] < 1:
        raise fail("alpha must be a number between 0 and 1.")
    if not isinstance(data["cuped"], bool):
        raise fail("cuped must be true or false.")
    settings = data.get("cuped_settings")
    if settings is not None and (
        not isinstance(settings, dict) or set(settings) != set(_CUPED_SETTINGS_FIELDS)
    ):
        raise fail(f"cuped_settings must have exactly {', '.join(_CUPED_SETTINGS_FIELDS)}.")
    if not _is_str_list(data["treatments"]) or not data["treatments"]:
        raise fail("treatments must be a non-empty list of variant names.")
    taus: Any = data["sequential_tau"]
    if not isinstance(taus, dict) or not all(
        t is None or (_is_number(t) and t > 0) for t in taus.values()
    ):
        raise fail(
            "sequential_tau must map treatments to positive numbers (or null while unpinned)."
        )
    explicit: Any = data["sequential_tau_explicit"]
    if not _is_str_list(explicit) or any(taus.get(name) is None for name in explicit):
        raise fail(
            "sequential_tau_explicit must list treatments whose sequential_tau is pinned "
            "(a number)."
        )
    looks: Any = data["looks"]
    if not isinstance(looks, list) or not looks:
        raise fail("looks must be a non-empty list.")
    for i, look in enumerate(looks):
        problem = _look_problem(look, i + 1)
        if problem:
            raise fail(f"looks[{i}]{problem}")
    # Every treatment has a tau entry (null while unpinned), and no other variant does: the
    # treatments of the first look, plus any a forced look added.
    compared = set(data["treatments"]).union(*(look["comparisons"] for look in looks))
    if set(taus) != compared:
        raise fail(
            f"sequential_tau must have an entry for exactly the treatments compared at any "
            f"look ({', '.join(sorted(compared))}), not {', '.join(sorted(taus)) or 'none'}."
        )
    # A pinned tau came from a look that ran with it, and every unforced look after that one
    # reused it: only a forced look may change tau.
    for name, pinned in taus.items():
        if pinned is None:
            continue
        ran: list[tuple[int, float, bool]] = [
            (i, look["comparisons"][name]["sequential_tau"], look["forced"])
            for i, look in enumerate(data["looks"])
            if name in look["comparisons"]
        ]
        matching = [i for i, tau, _ in ran if tau == pinned]
        if not matching:
            raise fail(f"sequential_tau {pinned!r} for {name} is not the tau of any look.")
        # The default follows the rates alone, so a look too sparse to pin it can share the
        # value a later look pinned. Only an explicit tau pins at a sparse look.
        first = next((i for i in matching if not _is_sparse(data["looks"][i], name)), matching[0])
        for i, tau, forced in ran:
            if i > first and not forced and tau != pinned:
                raise fail(
                    f"looks[{i}].comparisons.{name}.sequential_tau is {tau!r}, but the look is "
                    f"not forced and {name}'s tau was pinned at {pinned!r} by looks[{first}]."
                )


def _is_sparse(look: dict[str, Any], treatment: str) -> bool:
    """``frequentist._is_sparse_table`` on a recorded look's counts (kept light)."""
    [control] = set(look["arms"]) - set(look["comparisons"])
    c, t = look["arms"][control], look["arms"][treatment]
    if "conversions" not in c or "conversions" not in t:
        return False
    n1, n2 = c["visitors"], t["visitors"]
    pooled = (c["conversions"] + t["conversions"]) / max(n1 + n2, 1)
    return min(n1, n2) * min(pooled, 1.0 - pooled) < 5.0


def _look_problem(look: Any, number: int) -> str | None:
    """What is wrong with one recorded look, or None."""
    if not isinstance(look, dict):
        return " must be an object."
    fields = set(look)
    if fields != set(_LOOK_FIELDS):
        return f" must have exactly the fields {', '.join(_LOOK_FIELDS)}."
    if not _is_int(look["look_number"]) or look["look_number"] != number:
        return f".look_number must be {number}."
    if not isinstance(look["timestamp"], str):
        return ".timestamp must be a string."
    if not isinstance(look["forced"], bool):
        return ".forced must be true or false."
    if not _is_str_list(look["mismatches"]):
        return ".mismatches must be a list of strings."
    action = look["recommendation_action"]
    if action is not None and not isinstance(action, str):
        return ".recommendation_action must be a string or null."
    arms: Any = look["arms"]
    if not isinstance(arms, dict):
        return ".arms must be an object."
    for arm, counts in arms.items():
        if (
            not isinstance(counts, dict)
            or "visitors" not in counts
            or not set(counts) <= _ARM_FIELDS
            or not all(
                _is_int(v) and v >= 0 if k in _COUNT_ARM_FIELDS else _is_number(v)
                for k, v in counts.items()
            )
        ):
            return (
                f".arms.{arm} must map visitors (and conversions) to whole numbers >= 0, "
                "and revenue_sum, numerator_sum or denominator_sum to numbers."
            )
    comparisons: Any = look["comparisons"]
    if not isinstance(comparisons, dict):
        return ".comparisons must be an object."
    if not set(comparisons) <= set(arms) or len(comparisons) != len(arms) - 1:
        return ".comparisons must have an entry for every arm in .arms but the control."
    for name, comp in comparisons.items():
        if (
            not isinstance(comp, dict)
            or set(comp) != _COMPARISON_FIELDS
            or not (
                (comp["p_value"] is None and comp["significant"] is None)
                or (
                    _is_number(comp["p_value"])
                    and 0 <= comp["p_value"] <= 1
                    and isinstance(comp["significant"], bool)
                )
            )
            or not all(_is_number(comp[k]) for k in _COMPARISON_NUMBERS)
            or not all(comp[k] is None or _is_number(comp[k]) for k in _COMPARISON_INTERVAL)
            or comp["sequential_tau"] < 0
            or comp["e_value"] < 0
            or comp["running_max_e_value"] < 0
        ):
            return (
                f".comparisons.{name} must hold numeric {', '.join(sorted(_COMPARISON_NUMBERS))} "
                "(e-values and sequential_tau >= 0), "
                f"{', '.join(sorted(_COMPARISON_INTERVAL))} as numbers or null, and p_value in "
                "[0, 1] with significant true or false, or both null."
            )
        if comp["running_max_e_value"] < comp["e_value"]:
            return f".comparisons.{name}.running_max_e_value must be at least its e_value."
    return None


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)

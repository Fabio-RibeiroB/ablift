"""#213: ``bayesian_repeated_looks`` fires on a recorded second look, not on ``--look-id``.

The evidence is the ``--method bayesian --state`` ledger: one entry per distinct ``input_hash``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner, Result
from test_schema import validate_json_schema

from ablift.bayesian_looks import BayesianLookHistory
from ablift.cli import cli
from ablift.engine import analyze, parse_payload, validate_analysis_input
from ablift.schemas import get_schema
from ablift.state import StateError

FLAG = "bayesian_repeated_looks"


def _payload(visitors: int = 20000, conversions: int = 900, **overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "experiment_name": "checkout_exp",
        "method": "bayesian",
        "primary_metric": "conversion_rate",
        "samples": 2000,
        "random_seed": 7,
        "variants": [
            {"name": "control", "visitors": visitors, "conversions": 800, "is_control": True},
            {
                "name": "treatment",
                "visitors": visitors,
                "conversions": conversions,
                "is_control": False,
            },
        ],
    }
    payload.update(overrides)
    return payload


def _write(tmp_path: Path, name: str, payload: dict[str, Any]) -> str:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def _run(*args: str) -> Result:
    return CliRunner().invoke(cli, ["analyze", *args, "--no-config"])


def _flags(result: Result) -> list[str]:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)["risk_flags"]


class TestFlagNeedsASecondLook:
    def test_single_tagged_look_is_not_flagged_with_or_without_state(self, tmp_path: Path):
        src = _write(tmp_path, "final.json", _payload())
        state = str(tmp_path / "exp.bayes.json")

        assert FLAG not in _flags(_run(src, "--look-id", "final"))
        tagged = _run(src, "--look-id", "final", "--state", state, "--recommend")
        assert FLAG not in _flags(tagged)
        data = json.loads(tagged.stdout)
        assert data["recommendation"]["action"] == "ship_treatment"
        assert data["recommendation"]["risk_flags"] == []

        ledger = json.loads(Path(state).read_text(encoding="utf-8"))
        assert validate_json_schema(ledger, get_schema("bayesian-state")) == []
        assert [look["look_id"] for look in ledger["looks"]] == ["final"]
        assert ledger["looks"][0]["input_hash"] == data["analysis_settings"]["input_hash"]
        assert ledger["looks"][0]["visitors"] == {"control": 20000, "treatment": 20000}
        assert ledger["looks"][0]["recommendation_action"] == "ship_treatment"

    def test_second_look_at_new_data_is_flagged_and_stays_flagged(self, tmp_path: Path):
        state = str(tmp_path / "exp.bayes.json")
        day1 = _write(tmp_path, "day1.json", _payload(visitors=10000, conversions=830))
        day2 = _write(tmp_path, "day2.json", _payload(visitors=20000, conversions=900))
        day3 = _write(tmp_path, "day3.json", _payload(visitors=30000, conversions=960))

        assert FLAG not in _flags(_run(day1, "--state", state))
        second = _run(day2, "--state", state, "--recommend")
        assert FLAG in _flags(second)
        # A diagnostic: the action is the one the same data gets with no state file.
        alone = json.loads(_run(day2, "--recommend").output)
        rec = json.loads(second.stdout)["recommendation"]
        assert rec["action"] == alone["recommendation"]["action"] == "ship_treatment"
        assert rec["risk_flags"] == [FLAG]
        assert FLAG in _flags(_run(day3, "--state", state))
        # Going back to the first payload is still a look at an experiment looked at before.
        assert FLAG in _flags(_run(day1, "--state", state))

        ledger = json.loads(Path(state).read_text(encoding="utf-8"))
        assert validate_json_schema(ledger, get_schema("bayesian-state")) == []
        assert [look["look_number"] for look in ledger["looks"]] == [1, 2, 3]

    def test_rerun_of_the_same_payload_is_not_a_new_look(self, tmp_path: Path):
        state = tmp_path / "exp.bayes.json"
        src = _write(tmp_path, "final.json", _payload())

        assert FLAG not in _flags(_run(src, "--state", str(state), "--look-id", "run-1"))
        before = state.read_text(encoding="utf-8")
        assert FLAG not in _flags(_run(src, "--state", str(state), "--look-id", "retry"))
        assert state.read_text(encoding="utf-8") == before

    def test_repeated_looks_without_state_are_not_seen(self, tmp_path: Path):
        day1 = _write(tmp_path, "day1.json", _payload(visitors=10000))
        day2 = _write(tmp_path, "day2.json", _payload(visitors=20000))
        assert _flags(_run(day1, "--look-id", "day-1")) == []
        assert _flags(_run(day2, "--look-id", "day-2")) == []

    def test_validate_only_reports_the_flag_without_writing(self, tmp_path: Path):
        state = tmp_path / "exp.bayes.json"
        day1 = _write(tmp_path, "day1.json", _payload(visitors=10000))
        day2 = _write(tmp_path, "day2.json", _payload(visitors=20000))

        assert _flags(_run(day1, "--state", str(state), "--validate-only")) == []
        assert not state.exists()
        _flags(_run(day1, "--state", str(state)))
        before = state.read_text(encoding="utf-8")
        preflight = _run(day2, "--state", str(state), "--validate-only")
        assert _flags(preflight) == [FLAG]
        assert (
            validate_json_schema(json.loads(preflight.stdout), get_schema("validate-output")) == []
        )
        assert state.read_text(encoding="utf-8") == before

    def test_python_api_flags_from_the_history(self, tmp_path: Path):
        path = str(tmp_path / "exp.bayes.json")
        first, second = parse_payload(_payload(visitors=10000)), parse_payload(_payload())

        history = BayesianLookHistory.load(path)
        result = analyze(first, history=history)
        assert FLAG not in result.risk_flags
        Path(path).write_text(history.record(first, result, correction="none"), encoding="utf-8")

        history = BayesianLookHistory.load(path)
        history.check(second, correction="none", force=False)
        assert FLAG in analyze(second, history=history).risk_flags
        assert FLAG in validate_analysis_input(second, history=history)["risk_flags"]
        assert FLAG not in analyze(first, history=BayesianLookHistory.load(path)).risk_flags


class TestStateNeedsAChosenMethod:
    def test_state_with_the_silent_bayesian_fallback_exits_2(self, tmp_path: Path):
        state = tmp_path / "exp.state.json"
        payload = _payload()
        del payload["method"], payload["samples"], payload["random_seed"]
        src = _write(tmp_path, "exp.json", payload)
        csv = tmp_path / "exp.csv"
        csv.write_text(
            "variant,visitors,conversions\ncontrol,1000,50\ntreatment,1000,60\n", encoding="utf-8"
        )

        for source in (src, str(csv)):
            result = _run(source, "--state", str(state))
            assert result.exit_code == 2, result.output
            assert "--state needs an explicit method" in result.output
        assert not state.exists()

    @pytest.mark.parametrize("where", ["flag", "json", "config"])
    def test_an_explicit_bayesian_method_is_accepted(
        self, where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.chdir(tmp_path)
        payload = _payload()
        args = ["exp.json", "--state", "exp.bayes.json"]
        if where != "json":
            del payload["method"]
        if where == "flag":
            args += ["--method", "bayesian"]
        if where == "config":
            Path("pyproject.toml").write_text(
                '[tool.ablift]\nmethod = "bayesian"\n', encoding="utf-8"
            )
        else:
            args.append("--no-config")
        _write(tmp_path, "exp.json", payload)

        result = CliRunner().invoke(cli, ["analyze", *args])
        assert result.exit_code == 0, result.output
        assert Path("exp.bayes.json").exists()

    def test_fixed_and_force_are_rejected(self, tmp_path: Path):
        state = str(tmp_path / "exp.state.json")
        fixed = _write(tmp_path, "fixed.json", {**_payload(), "method": "fixed"})
        del_keys = json.loads(Path(fixed).read_text(encoding="utf-8"))
        del del_keys["samples"], del_keys["random_seed"]
        Path(fixed).write_text(json.dumps(del_keys), encoding="utf-8")
        result = _run(fixed, "--state", state)
        assert result.exit_code == 2, result.output
        assert "not --method fixed" in result.output

        result = _run(_write(tmp_path, "exp.json", _payload()), "--state", state, "--force")
        assert result.exit_code == 2, result.output
        assert "--force does not apply to --method bayesian" in result.output
        assert "checks cannot be overridden" in result.output


class TestStateFilesDoNotCross:
    def test_methods_reject_each_others_state_files(self, tmp_path: Path):
        bayes_state = str(tmp_path / "exp.bayes.json")
        seq_state = str(tmp_path / "exp.seq.json")
        bayes = _write(tmp_path, "bayes.json", _payload())
        sequential = {**_payload(), "method": "sequential"}
        del sequential["samples"], sequential["random_seed"]
        seq = _write(tmp_path, "seq.json", sequential)
        assert _run(bayes, "--state", bayes_state).exit_code == 0
        assert _run(seq, "--state", seq_state).exit_code == 0

        result = _run(seq, "--state", bayes_state)
        assert result.exit_code == 1, result.output
        assert "analyze it with --method bayesian" in result.output
        result = _run(seq, "--method", "group-sequential", "--state", bayes_state)
        assert result.exit_code == 1, result.output
        assert "analyze it with --method bayesian" in result.output
        result = _run(bayes, "--state", seq_state)
        assert result.exit_code == 1, result.output
        assert "not a usable Bayesian state file" in result.output

    def test_another_experiment_is_rejected(self, tmp_path: Path):
        state = tmp_path / "exp.bayes.json"
        assert _run(_write(tmp_path, "a.json", _payload()), "--state", str(state)).exit_code == 0
        before = state.read_text(encoding="utf-8")

        other = _write(tmp_path, "b.json", _payload(experiment_name="pricing_exp"))
        result = _run(other, "--state", str(state))
        assert result.exit_code == 1, result.output
        assert "'checkout_exp' in the state file, 'pricing_exp' now" in result.output
        assert state.read_text(encoding="utf-8") == before

    @pytest.mark.parametrize(
        ("first", "second", "expected"),
        [
            (["treatment"], ["variant_b"], "['treatment'] in the state file, ['variant_b'] now"),
            (
                ["treatment"],
                ["treatment", "variant_b"],
                "['treatment'] in the state file, ['treatment', 'variant_b'] now",
            ),
            (
                ["treatment", "variant_b"],
                ["treatment"],
                "['treatment', 'variant_b'] in the state file, ['treatment'] now",
            ),
        ],
        ids=["renamed", "added", "removed"],
    )
    def test_changed_arms_are_rejected(
        self, first: list[str], second: list[str], expected: str, tmp_path: Path
    ):
        def arms(names: list[str], visitors: int) -> dict[str, Any]:
            variants = [{"name": "control", "visitors": visitors, "conversions": 800}]
            variants[0]["is_control"] = True
            for n in names:
                variants.append(
                    {"name": n, "visitors": visitors, "conversions": 850, "is_control": False}
                )
            return _payload(variants=variants)

        state = tmp_path / "exp.bayes.json"
        src = _write(tmp_path, "a.json", arms(first, 20000))
        assert _run(src, "--state", str(state)).exit_code == 0
        before = state.read_text(encoding="utf-8")

        result = _run(_write(tmp_path, "b.json", arms(second, 21000)), "--state", str(state))
        assert result.exit_code == 1, result.output
        assert f"treatments: {expected}" in result.output
        assert state.read_text(encoding="utf-8") == before

    def test_a_renamed_control_is_not_reported_as_a_treatment(self, tmp_path: Path):
        state = tmp_path / "exp.bayes.json"
        assert _run(_write(tmp_path, "a.json", _payload()), "--state", str(state)).exit_code == 0
        before = state.read_text(encoding="utf-8")

        renamed = _payload(21000)
        renamed["variants"][0]["name"] = "baseline"
        result = _run(_write(tmp_path, "b.json", renamed), "--state", str(state))
        assert result.exit_code == 1, result.output
        expected = "['control', 'treatment'] in the state file, ['baseline', 'treatment'] now"
        assert f"arms: {expected}" in result.output
        assert state.read_text(encoding="utf-8") == before

    def test_unstripped_names_in_an_older_ledger_are_the_same_arms(self, tmp_path: Path):
        state = tmp_path / "exp.bayes.json"
        assert _run(_write(tmp_path, "a.json", _payload()), "--state", str(state)).exit_code == 0
        # ablift 0.8.0 recorded JSON variant names as written, padding included.
        ledger = json.loads(state.read_text(encoding="utf-8"))
        ledger["looks"][0]["visitors"] = {" control": 20000, "treatment ": 20000}
        state.write_text(json.dumps(ledger), encoding="utf-8")

        later = _run(_write(tmp_path, "b.json", _payload(21000)), "--state", str(state))
        assert FLAG in _flags(later)

    def test_engine_rejects_a_bayesian_history_for_another_method(self, tmp_path: Path):
        history = BayesianLookHistory.load(str(tmp_path / "missing.json"))
        sequential = {**_payload(), "method": "sequential"}
        del sequential["samples"], sequential["random_seed"]
        with pytest.raises(ValueError, match="Bayesian state file only applies"):
            analyze(parse_payload(sequential), history=history)

    @pytest.mark.parametrize(
        "mutate, message",
        [
            (lambda d: d.update(state_schema_version="9"), "unsupported state_schema_version"),
            (lambda d: d.pop("created_at"), "missing field(s) created_at"),
            (
                lambda d: d["looks"].append(dict(d["looks"][0], look_number=2)),
                "share an input_hash",
            ),
        ],
    )
    def test_corrupt_state_file_is_rejected(self, mutate: Any, message: str, tmp_path: Path):
        state = tmp_path / "exp.bayes.json"
        src = _write(tmp_path, "exp.json", _payload())
        assert _run(src, "--state", str(state)).exit_code == 0
        data = json.loads(state.read_text(encoding="utf-8"))
        mutate(data)
        state.write_text(json.dumps(data), encoding="utf-8")

        with pytest.raises(StateError, match=message.replace("(", r"\(").replace(")", r"\)")):
            BayesianLookHistory.load(str(state))
        result = _run(src, "--state", str(state))
        assert result.exit_code == 1, result.output
        assert message in result.output


class TestContinuity:
    """#307: a look must continue the recorded experiment's metric, control and counts."""

    def _first_look(self, tmp_path: Path) -> tuple[Path, str]:
        state = tmp_path / "exp.bayes.json"
        assert _run(_write(tmp_path, "a.json", _payload()), "--state", str(state)).exit_code == 0
        return state, state.read_text(encoding="utf-8")

    def _rejected(self, tmp_path: Path, payload: dict[str, Any], *needles: str) -> None:
        state, before = self._first_look(tmp_path)
        result = _run(_write(tmp_path, "b.json", payload), "--state", str(state))
        assert result.exit_code == 1, result.output
        for needle in needles:
            assert needle in result.output
        assert state.read_text(encoding="utf-8") == before

    def test_the_header_records_the_metric_and_control(self, tmp_path: Path):
        state, _ = self._first_look(tmp_path)
        ledger = json.loads(state.read_text(encoding="utf-8"))
        assert ledger["primary_metric"] == "conversion_rate"
        assert ledger["control_variant"] == "control"
        assert validate_json_schema(ledger, get_schema("bayesian-state")) == []

    def test_a_swapped_control_is_rejected(self, tmp_path: Path):
        swapped = _payload(21000)
        swapped["variants"][0]["is_control"] = False
        swapped["variants"][1]["is_control"] = True
        self._rejected(
            tmp_path, swapped, "control_variant: 'control' in the state file, 'treatment' now"
        )

    def test_a_changed_metric_is_rejected(self, tmp_path: Path):
        arpu = _payload(21000, primary_metric="arpu")
        for v in arpu["variants"]:
            v.update(revenue_sum=float(v["visitors"]), revenue_sum_squares=3.0 * v["visitors"])
        self._rejected(
            tmp_path,
            arpu,
            "primary_metric: 'conversion_rate' in the state file, 'arpu' now",
            "Use one state file per experiment and primary metric.",
        )

    def test_decreasing_visitors_are_rejected(self, tmp_path: Path):
        self._rejected(
            tmp_path,
            _payload(19000),
            "visitors for control decreased from 20000 to 19000",
            "cumulative",
            "If the data was restated (deduplication, bot filtering), this file cannot record "
            "the look: analyze it with a new state file and report the 1 look already recorded "
            "in ",
        )

    def test_validate_only_rejects_a_discontinuous_look(self, tmp_path: Path):
        state, before = self._first_look(tmp_path)
        src = _write(tmp_path, "b.json", _payload(19000))
        result = _run(src, "--state", str(state), "--validate-only")
        assert result.exit_code == 1, result.output
        assert "decreased from 20000 to 19000" in result.output
        assert state.read_text(encoding="utf-8") == before

    def test_a_ledger_without_the_header_fields_still_continues(self, tmp_path: Path):
        state, _ = self._first_look(tmp_path)
        # A ledger written before #307 records neither field, so neither can be checked.
        ledger = json.loads(state.read_text(encoding="utf-8"))
        del ledger["primary_metric"], ledger["control_variant"]
        state.write_text(json.dumps(ledger), encoding="utf-8")
        assert validate_json_schema(ledger, get_schema("bayesian-state")) == []

        swapped = _payload(21000)
        swapped["variants"][0]["is_control"] = False
        swapped["variants"][1]["is_control"] = True
        assert FLAG in _flags(_run(_write(tmp_path, "b.json", swapped), "--state", str(state)))
        later = json.loads(state.read_text(encoding="utf-8"))
        assert "control_variant" not in later and "primary_metric" not in later
        # The counts are recorded in every look, so a decrease is still caught.
        result = _run(_write(tmp_path, "c.json", _payload(19000)), "--state", str(state))
        assert result.exit_code == 1, result.output
        assert "decreased from 21000 to 19000" in result.output

    @pytest.mark.parametrize("field", ["primary_metric", "control_variant"])
    def test_a_non_string_header_field_is_corrupt(self, field: str, tmp_path: Path):
        state, _ = self._first_look(tmp_path)
        ledger = json.loads(state.read_text(encoding="utf-8"))
        ledger[field] = 3
        state.write_text(json.dumps(ledger), encoding="utf-8")
        with pytest.raises(StateError, match=f"{field} must be a string"):
            BayesianLookHistory.load(str(state))

    @pytest.mark.parametrize(
        ("method", "extra"),
        [
            ("bayesian", []),
            ("sequential", []),
            ("group-sequential", ["--max-n-total", "100000"]),
        ],
    )
    def test_invalid_input_without_control_exits_cleanly_with_state(
        self, method: str, extra: list[str], tmp_path: Path
    ):
        state = tmp_path / f"{method}.state.json"
        first = _write(tmp_path, "first.json", _payload(20000))
        res1 = CliRunner().invoke(
            cli, ["analyze", str(first), "--method", method, "--state", str(state), *extra]
        )
        assert res1.exit_code == 0, res1.output
        before = state.read_text(encoding="utf-8")

        bad = _payload(25000)
        for variant in bad["variants"]:
            variant["is_control"] = False
        second = _write(tmp_path, "bad.json", bad)
        res2 = CliRunner().invoke(
            cli, ["analyze", str(second), "--method", method, "--state", str(state), *extra]
        )
        assert res2.exit_code == 1, res2.output
        assert "Exactly one variant must have is_control=true." in res2.output
        assert res2.exception is None or isinstance(res2.exception, SystemExit)
        assert state.read_text(encoding="utf-8") == before

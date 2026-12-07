"""`ablift analyze --method sequential --state PATH`: look-by-look state for the mSPRT.

The always-valid guarantee assumes every look re-analyzes the cumulative data of one
experiment with one fixed test. The state file records the experiment's configuration on the
first look and every look after it, rejects looks that break those assumptions (unless
`--force`), and keeps a rejection sticky through the running maximum e-value.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner, Result
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.schemas import get_schema

# (visitors, conversions) per arm, cumulative across looks.
LOOK_1 = {"control": (10000, 400), "B": (10000, 520)}  # e-value ~118: crosses 1/alpha = 20
LOOK_2 = {"control": (20000, 800), "B": (20000, 900)}  # e-value ~5: below 20 on its own
LOOK_3 = {"control": (30000, 1200), "B": (30000, 1290)}
TAU = "0.004"


def write_input(path: Path, arms: dict[str, tuple[int, int]], **fields: object) -> str:
    variants = [
        {"name": name, "visitors": n, "conversions": x, "is_control": i == 0}
        for i, (name, (n, x)) in enumerate(arms.items())
    ]
    payload: dict[str, object] = {
        "experiment_name": "checkout",
        "method": "sequential",
        "variants": variants,
        **fields,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def run_look(
    tmp_path: Path, arms: dict[str, tuple[int, int]], *extra: str, **fields: object
) -> Result:
    data = write_input(tmp_path / "look.json", arms, **fields)
    args = ["analyze", data, "--no-config", "--state", str(tmp_path / "exp.state.json")]
    return CliRunner().invoke(cli, [*args, *extra])


def ok(result: Result) -> dict:
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def assert_clean_failure(result: Result, code: int, *needles: str) -> None:
    assert result.exit_code == code, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert "Traceback" not in result.output
    for needle in needles:
        assert needle in result.output, result.output


def read_state(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "exp.state.json").read_text(encoding="utf-8"))


class TestFirstLook:
    def test_creates_a_versioned_state_file_with_the_config_and_the_look(self, tmp_path):
        out = ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))

        state = read_state(tmp_path)
        assert state["state_schema_version"] == "1"
        assert state["experiment_name"] == "checkout"
        assert state["primary_metric"] == "conversion_rate"
        assert state["alpha"] == 0.05
        assert state["correction"] == "bonferroni"
        assert state["control_variant"] == "control"
        assert state["treatments"] == ["B"]
        assert state["sequential_tau"] == {"B": 0.004}
        [look] = state["looks"]
        assert look["look_number"] == 1
        assert look["timestamp"].endswith("Z")
        assert look["forced"] is False
        assert look["mismatches"] == []
        assert look["arms"] == {
            "control": {"visitors": 10000, "conversions": 400},
            "B": {"visitors": 10000, "conversions": 520},
        }
        comp = out["comparisons"][0]
        assert look["comparisons"]["B"] == {
            "e_value": comp["e_value"],
            "running_max_e_value": comp["e_value"],
            "p_value": comp["p_value"],
            "significant": True,
            "absolute_lift": comp["absolute_lift"],
            "sequential_tau": 0.004,
            "ci_low": comp["ci_low"],
            "ci_high": comp["ci_high"],
            "running_ci_low": comp["ci_low"],
            "running_ci_high": comp["ci_high"],
        }
        assert look["recommendation_action"] is None

    def test_reports_the_look_in_analysis_settings(self, tmp_path):
        out = ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["look_number"] == 1
        assert seq["previous_looks"] == []
        assert seq["stopping_rule"] == "running_max"
        assert seq["sequential_tau"] == {"B": 0.004}
        assert seq["running_max_e_values"] == {"B": out["comparisons"][0]["e_value"]}
        assert seq["forced"] is False
        assert seq["mismatches"] == []
        assert "state_mismatch" not in out["risk_flags"]

    def test_records_the_recommendation_action_when_opted_in(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--recommend"))
        assert read_state(tmp_path)["looks"][0]["recommendation_action"] == "ship_B"

    def test_pins_the_default_tau_so_later_looks_reuse_it(self, tmp_path):
        first = ok(run_look(tmp_path, LOOK_1))
        pinned = first["analysis_settings"]["sequential_state"]["sequential_tau"]["B"]
        assert read_state(tmp_path)["sequential_tau"] == {"B": pinned}

        second = ok(run_look(tmp_path, LOOK_2))
        assert second["analysis_settings"]["sequential_state"]["sequential_tau"] == {"B": pinned}
        # The same e-value as an explicit --sequential-tau set to the pinned value, not the
        # data-dependent default the second look's rates would give.
        data = write_input(tmp_path / "plain.json", LOOK_2)
        plain = CliRunner().invoke(
            cli, ["analyze", data, "--no-config", "--sequential-tau", repr(pinned)]
        )
        assert second["comparisons"][0]["e_value"] == ok(plain)["comparisons"][0]["e_value"]

    def test_non_sequential_output_reports_no_sequential_state(self, tmp_path):
        data = write_input(tmp_path / "look.json", LOOK_1)
        out = ok(CliRunner().invoke(cli, ["analyze", data, "--no-config"]))
        assert out["analysis_settings"]["sequential_state"] is None


class TestLaterLooks:
    def test_monotonic_looks_append(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        ok(run_look(tmp_path, LOOK_2))
        out = ok(run_look(tmp_path, LOOK_3, "--sequential-tau", TAU))

        state = read_state(tmp_path)
        assert [look["look_number"] for look in state["looks"]] == [1, 2, 3]
        assert state["looks"][2]["arms"]["B"] == {"visitors": 30000, "conversions": 1290}
        e_values = [look["comparisons"]["B"]["e_value"] for look in state["looks"]]
        running = [look["comparisons"]["B"]["running_max_e_value"] for look in state["looks"]]
        assert running == [e_values[0], max(e_values[:2]), max(e_values)]

        seq = out["analysis_settings"]["sequential_state"]
        assert seq["look_number"] == 3
        assert seq["previous_looks"] == state["looks"][:2]
        assert seq["running_max_e_values"] == {"B": max(e_values)}

    def test_unchanged_counts_are_allowed(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        ok(run_look(tmp_path, LOOK_1))
        assert len(read_state(tmp_path)["looks"]) == 2

    @pytest.mark.parametrize(
        ("later", "needles"),
        [
            (
                {"control": (9000, 400), "B": (20000, 900)},
                ("visitors", "control", "10000", "9000"),
            ),
            (
                {"control": (20000, 800), "B": (20000, 500)},
                ("conversions", "B", "520", "500"),
            ),
        ],
    )
    def test_a_decreasing_count_is_rejected_and_nothing_is_written(self, tmp_path, later, needles):
        ok(run_look(tmp_path, LOOK_1))
        before = (tmp_path / "exp.state.json").read_bytes()
        output = tmp_path / "out.json"

        result = run_look(tmp_path, later, "--output", str(output))

        assert_clean_failure(result, 1, *needles, "cumulative", "--force")
        assert (tmp_path / "exp.state.json").read_bytes() == before
        assert not output.exists()

    def test_a_decreasing_revenue_sum_is_rejected(self, tmp_path):
        def arpu(revenue_b: float) -> dict:
            return {
                "experiment_name": "rev",
                "method": "sequential",
                "primary_metric": "arpu",
                "variants": [
                    {"name": "control", "visitors": 1000, "revenue_sum": 5000.0,
                     "revenue_sum_squares": 90000.0, "is_control": True},
                    {"name": "B", "visitors": 1000, "revenue_sum": revenue_b,
                     "revenue_sum_squares": 95000.0},
                ],
            }  # fmt: skip

        data = tmp_path / "rev.json"
        state = str(tmp_path / "rev.state.json")
        data.write_text(json.dumps(arpu(5200.0)))
        ok(CliRunner().invoke(cli, ["analyze", str(data), "--no-config", "--state", state]))
        assert json.loads(Path(state).read_text())["looks"][0]["arms"]["B"] == {
            "visitors": 1000,
            "revenue_sum": 5200.0,
        }
        data.write_text(json.dumps(arpu(5100.0)))
        result = CliRunner().invoke(cli, ["analyze", str(data), "--no-config", "--state", state])
        assert_clean_failure(result, 1, "revenue_sum", "B", "--force")

    def test_a_changed_tau_is_rejected(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        result = run_look(tmp_path, LOOK_2, "--sequential-tau", "0.01")
        assert_clean_failure(result, 1, "sequential_tau", "0.004", "0.01")
        assert len(read_state(tmp_path)["looks"]) == 1

    def test_an_explicit_tau_must_match_a_pinned_default(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        result = run_look(tmp_path, LOOK_2, "--sequential-tau", TAU)
        assert_clean_failure(result, 1, "sequential_tau")

    @pytest.mark.parametrize(
        ("change", "field"),
        [
            ({"alpha": 0.1}, "alpha"),
            ({"correction": "holm"}, "correction"),
            ({"experiment_name": "other"}, "experiment_name"),
        ],
    )
    def test_a_changed_setting_is_rejected(self, tmp_path, change, field):
        ok(run_look(tmp_path, LOOK_1))
        assert_clean_failure(run_look(tmp_path, LOOK_2, **change), 1, field)

    def test_a_changed_metric_is_rejected(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        arms = {"control": (20000, 800), "B": (20000, 900)}
        data = write_input(tmp_path / "look.json", arms)
        payload = json.loads(Path(data).read_text())
        payload["primary_metric"] = "arpu"
        for v in payload["variants"]:
            v.update(revenue_sum=float(v["visitors"]), revenue_sum_squares=float(v["visitors"]) * 3)
        Path(data).write_text(json.dumps(payload))
        result = CliRunner().invoke(
            cli, ["analyze", data, "--no-config", "--state", str(tmp_path / "exp.state.json")]
        )
        assert_clean_failure(result, 1, "primary_metric")

    @pytest.mark.parametrize(
        ("arms", "field"),
        [
            ({"control": (20000, 800), "B": (20000, 900), "C": (20000, 850)}, "treatments"),
            ({"control": (20000, 800), "C": (20000, 900)}, "treatments"),
            ({"base": (20000, 800), "B": (20000, 900)}, "control_variant"),
        ],
    )
    def test_a_changed_variant_set_is_rejected(self, tmp_path, arms, field):
        ok(run_look(tmp_path, LOOK_1))
        assert_clean_failure(run_look(tmp_path, arms), 1, field)

    def test_csv_name_mismatch_hints_at_experiment_name(self, tmp_path):
        state = str(tmp_path / "s.json")
        for day, rows in (("day1", LOOK_1), ("day2", LOOK_2)):
            csv = tmp_path / f"{day}.csv"
            body = "\n".join(f"{name},{n},{x}" for name, (n, x) in rows.items())
            csv.write_text("variant,visitors,conversions\n" + body + "\n")
            result = CliRunner().invoke(
                cli,
                ["analyze", str(csv), "--method", "sequential", "--no-config", "--state", state],
            )
        assert_clean_failure(result, 1, "experiment_name", "--experiment-name")


class TestForce:
    def test_forced_look_is_recorded_with_its_mismatches_and_flagged(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        shrunk = {"control": (9000, 400), "B": (20000, 900)}

        out = ok(run_look(tmp_path, shrunk, "--sequential-tau", "0.01", "--force", "--recommend"))

        look = read_state(tmp_path)["looks"][1]
        assert look["forced"] is True
        assert len(look["mismatches"]) == 2
        assert any("visitors" in m and "control" in m for m in look["mismatches"])
        assert any("sequential_tau" in m for m in look["mismatches"])
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["forced"] is True
        assert seq["mismatches"] == look["mismatches"]
        assert "state_mismatch" in out["risk_flags"]
        assert "state_mismatch" in out["recommendation"]["risk_flags"]

    def test_later_looks_stay_flagged_after_a_forced_look(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        ok(run_look(tmp_path, LOOK_2, "--force", alpha=0.1))
        out = ok(run_look(tmp_path, LOOK_3))  # matches the recorded config again
        assert out["analysis_settings"]["sequential_state"]["forced"] is False
        assert "state_mismatch" in out["risk_flags"]
        assert read_state(tmp_path)["alpha"] == 0.05

    def test_after_a_forced_lower_look_counts_are_checked_against_the_earlier_maximum(
        self, tmp_path
    ):
        ok(run_look(tmp_path, {"control": (24000, 960), "B": (24000, 1080)}))
        ok(run_look(tmp_path, {"control": (12000, 480), "B": (12000, 540)}, "--force"))
        # Another per-day export, above the forced look but below the cumulative maximum.
        result = run_look(tmp_path, {"control": (13000, 520), "B": (13000, 585)})
        assert_clean_failure(result, 1, "visitors for control decreased from 24000 to 13000")
        assert len(read_state(tmp_path)["looks"]) == 2

    def test_force_without_a_mismatch_records_an_ordinary_look(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--force"))
        out = ok(run_look(tmp_path, LOOK_2, "--force"))
        assert read_state(tmp_path)["looks"][1]["forced"] is False
        assert "state_mismatch" not in out["risk_flags"]


class TestStickyStopping:
    def test_a_crossed_threshold_stays_significant(self, tmp_path):
        first = ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        assert first["comparisons"][0]["significant"] is True

        out = ok(run_look(tmp_path, LOOK_2, "--sequential-tau", TAU, "--recommend"))

        comp = out["comparisons"][0]
        assert comp["e_value"] < comp["e_threshold"]  # this look alone would not reject
        assert comp["significant"] is True
        running = first["comparisons"][0]["e_value"]
        assert out["analysis_settings"]["sequential_state"]["running_max_e_values"] == {
            "B": running
        }
        # The always-valid p-value is the running minimum of 1/e (Johari et al. 2017).
        assert comp["raw_p_value"] == pytest.approx(1.0 / running)
        assert comp["p_value"] <= 0.05
        assert out["recommendation"]["action"] == "ship_B"
        assert "running max e-value" in out["recommendation"]["rationale"]

    def test_a_forced_look_does_not_count_toward_later_running_maxima(self, tmp_path):
        first = ok(
            run_look(
                tmp_path, {"control": (10000, 400), "B": (10000, 410)}, "--sequential-tau", TAU
            )
        )
        # Wrong data (one period's export, with a spurious lift), recorded with --force.
        forced = ok(
            run_look(
                tmp_path,
                {"control": (5000, 100), "B": (5000, 400)},
                "--sequential-tau",
                TAU,
                "--force",
            )
        )
        # Decided on the largest of its own e-value and the earlier unforced looks'.
        assert forced["comparisons"][0]["significant"] is True

        out = ok(
            run_look(
                tmp_path, {"control": (20000, 800), "B": (20000, 830)}, "--sequential-tau", TAU
            )
        )

        comp = out["comparisons"][0]
        e_first = first["comparisons"][0]["e_value"]
        assert out["analysis_settings"]["sequential_state"]["running_max_e_values"] == {
            "B": max(e_first, comp["e_value"])
        }
        assert comp["significant"] is False
        assert read_state(tmp_path)["looks"][2]["comparisons"]["B"]["running_max_e_value"] == max(
            e_first, comp["e_value"]
        )

    def test_a_forced_look_keeps_an_earlier_crossed_threshold(self, tmp_path):
        first = ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        # One period's export: lower counts, a lift far too small to cross on its own.
        forced = ok(
            run_look(
                tmp_path,
                {"control": (5000, 200), "B": (5000, 205)},
                "--sequential-tau",
                TAU,
                "--force",
            )
        )
        comp = forced["comparisons"][0]
        seq = forced["analysis_settings"]["sequential_state"]
        assert comp["e_value"] < comp["e_threshold"]
        assert seq["decision_e_values"] == {"B": first["comparisons"][0]["e_value"]}
        assert comp["significant"] is True
        assert seq["running_intervals"]["B"] == {
            "ci_low": max(first["comparisons"][0]["ci_low"], comp["ci_low"]),
            "ci_high": min(first["comparisons"][0]["ci_high"], comp["ci_high"]),
        }

    def test_without_state_the_same_look_is_not_significant(self, tmp_path):
        data = write_input(tmp_path / "plain.json", LOOK_2)
        plain = ok(
            CliRunner().invoke(cli, ["analyze", data, "--no-config", "--sequential-tau", TAU])
        )
        assert plain["comparisons"][0]["significant"] is False

    def test_not_sticky_once_the_estimate_changes_sign(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        reversed_ = {"control": (20000, 900), "B": (20000, 880)}
        out = ok(run_look(tmp_path, reversed_, "--sequential-tau", TAU))
        comp = out["comparisons"][0]
        assert comp["absolute_lift"] < 0
        assert comp["significant"] is False
        assert comp["raw_p_value"] == pytest.approx(min(1.0, 1.0 / comp["e_value"]))

    @pytest.mark.parametrize("correction", ["bh", "ebh"])
    def test_fdr_corrections_decide_on_the_current_look(self, tmp_path, correction):
        args = ("--sequential-tau", TAU, "--correction", correction)
        ok(run_look(tmp_path, {**LOOK_1, "C": (10000, 400)}, *args))
        out = ok(run_look(tmp_path, {**LOOK_2, "C": (20000, 800)}, *args))
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["stopping_rule"] == "current_look"
        comp = next(c for c in out["comparisons"] if c["treatment"] == "B")
        assert comp["significant"] is False
        # The running maximum is still tracked for the audit trail.
        assert seq["running_max_e_values"]["B"] > comp["e_value"]

    @pytest.mark.parametrize("correction", ["bh", "ebh"])
    def test_with_one_treatment_fdr_corrections_are_sticky(self, tmp_path, correction):
        # With one treatment bh and ebh reject exactly when bonferroni does.
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU, "--correction", correction))
        out = ok(run_look(tmp_path, LOOK_2, "--sequential-tau", TAU, "--correction", correction))
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["stopping_rule"] == "running_max"
        assert out["comparisons"][0]["significant"] is True
        assert seq["decision_e_values"] == seq["running_max_e_values"]

    def test_holm_is_sticky(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU, "--correction", "holm"))
        out = ok(run_look(tmp_path, LOOK_2, "--sequential-tau", TAU, "--correction", "holm"))
        assert out["analysis_settings"]["sequential_state"]["stopping_rule"] == "running_max"
        assert out["comparisons"][0]["significant"] is True


class TestUsageAndCorruptState:
    def test_state_does_not_apply_to_the_fixed_method(self, tmp_path):
        # An explicit bayesian method keeps a look ledger (tests/test_bayesian_looks.py).
        result = run_look(tmp_path, LOOK_1, method="fixed")
        assert_clean_failure(result, 2, "--state", "sequential")
        assert not (tmp_path / "exp.state.json").exists()

    def test_force_needs_state(self, tmp_path):
        data = write_input(tmp_path / "look.json", LOOK_1)
        result = CliRunner().invoke(cli, ["analyze", data, "--no-config", "--force"])
        assert_clean_failure(result, 2, "--force", "--state")

    def test_state_cannot_be_the_output_file(self, tmp_path):
        state = str(tmp_path / "exp.state.json")
        result = run_look(tmp_path, LOOK_1, "--output", state)
        assert_clean_failure(result, 2, "--state", "--output")

    @pytest.mark.parametrize(
        ("content", "needle"),
        [
            ("{not json", "not valid JSON"),
            ("", "not valid JSON"),
            ("[]", "JSON object"),
            ('{"state_schema_version": "99"}', "state_schema_version"),
            ('{"experiment_name": "checkout"}', "state_schema_version"),
            (
                '{"state_schema_version": "1", "experiment_name": "checkout"}',
                "missing",
            ),
        ],
    )
    def test_a_corrupt_state_file_is_a_clean_exit_1(self, tmp_path, content, needle):
        (tmp_path / "exp.state.json").write_text(content, encoding="utf-8")
        result = run_look(tmp_path, LOOK_1)
        assert_clean_failure(result, 1, "exp.state.json", needle)
        assert (tmp_path / "exp.state.json").read_text(encoding="utf-8") == content

    def test_a_state_file_with_bad_looks_is_a_clean_exit_1(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        state = read_state(tmp_path)
        state["looks"][0]["arms"]["control"]["visitors"] = "many"
        (tmp_path / "exp.state.json").write_text(json.dumps(state), encoding="utf-8")
        assert_clean_failure(run_look(tmp_path, LOOK_2), 1, "visitors")

    @pytest.mark.parametrize(
        ("tamper", "needle"),
        [
            (lambda s: s.update(primary_metric="clicks"), "primary_metric"),
            (lambda s: s.update(correction="sidak"), "correction"),
            (lambda s: s.update(alpha=1.5), "alpha"),
            (lambda s: s.update(treatments=[]), "treatments"),
            (lambda s: s["looks"][0].update(look_number=1.5), "look_number"),
            (lambda s: s["looks"][0]["arms"]["B"].update(visitors=10000.5), "arms.B"),
            (lambda s: s["looks"][0]["arms"]["B"].update(conversions=-1), "arms.B"),
            (lambda s: s["looks"][0]["comparisons"]["B"].update(p_value=1.5), "comparisons.B"),
            (lambda s: s["looks"][0]["comparisons"]["B"].update(e_value=-1.0), "comparisons.B"),
        ],
    )
    def test_state_the_schema_rejects_is_a_clean_exit_1(self, tmp_path, tamper, needle):
        # Looks are echoed into analysis_settings.sequential_state.previous_looks, so anything
        # the loader accepts must also satisfy the published schemas.
        ok(run_look(tmp_path, LOOK_1))
        state = read_state(tmp_path)
        tamper(state)
        assert validate_json_schema(state, get_schema("sequential-state")) != []
        (tmp_path / "exp.state.json").write_text(json.dumps(state), encoding="utf-8")
        assert_clean_failure(run_look(tmp_path, LOOK_2), 1, needle)

    def test_known_corrections_match_the_engine(self):
        from ablift import state, stats

        assert state._CORRECTIONS == stats.CORRECTIONS
        enum = get_schema("sequential-state")["properties"]["correction"]["enum"]
        assert tuple(enum) == stats.CORRECTIONS

    def test_a_directory_as_state_is_a_usage_error(self, tmp_path):
        (tmp_path / "exp.state.json").mkdir()
        assert_clean_failure(run_look(tmp_path, LOOK_1), 2, "exp.state.json", "directory")

    def test_an_unreadable_state_file_is_a_clean_exit_1(self, tmp_path):
        (tmp_path / "exp.state.json").write_bytes(b"\xff\xfe not utf-8")
        assert_clean_failure(run_look(tmp_path, LOOK_1), 1, "exp.state.json")


class TestReport:
    def test_report_shows_the_look_and_the_stopping_rule(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        report = tmp_path / "report.md"
        ok(run_look(tmp_path, LOOK_2, "--report", str(report)))
        text = report.read_text(encoding="utf-8")
        assert "- Look: 2 (1 earlier look(s) in the state file)" in text
        assert "running max e-value" in text
        assert "`B` 0.004" in text

    def test_report_lists_forced_mismatches(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        report = tmp_path / "report.md"
        ok(run_look(tmp_path, LOOK_2, "--force", "--report", str(report), alpha=0.1))
        assert "Forced past state mismatches: alpha: 0.05" in report.read_text(encoding="utf-8")


class TestSchemas:
    def test_state_file_and_output_validate_against_their_schemas(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--recommend"))
        ok(run_look(tmp_path, LOOK_2, "--force", alpha=0.1))
        out = ok(run_look(tmp_path, LOOK_3, "--force", alpha=0.1))

        state_schema = get_schema("sequential-state")
        assert validate_json_schema(read_state(tmp_path), state_schema) == []
        assert validate_json_schema(out, get_schema("analyze-output")) == []

    def test_schema_command_prints_the_state_schema(self):
        result = CliRunner().invoke(cli, ["schema", "sequential-state"])
        schema = ok(result)
        assert schema["properties"]["state_schema_version"]["const"] == "1"


def arpu_input(path: Path, revenue: dict[str, tuple[int, float, float]]) -> str:
    """Write an ARPU look: (visitors, revenue_sum, revenue_sum_squares) per arm."""
    variants = [
        {"name": name, "visitors": n, "revenue_sum": s, "revenue_sum_squares": ss,
         "is_control": i == 0}
        for i, (name, (n, s, ss)) in enumerate(revenue.items())
    ]  # fmt: skip
    payload = {
        "experiment_name": "rev",
        "method": "sequential",
        "primary_metric": "arpu",
        "variants": variants,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def plain_e_value(data: str, *extra: str) -> float:
    """This look's e-value without --state (the default tau from this look's data)."""
    out = ok(CliRunner().invoke(cli, ["analyze", data, "--no-config", *extra]))
    return out["comparisons"][0]["e_value"]


class TestDegenerateFirstLook:
    """A default tau from data with no signal (both means 0, or sparse conversions) is not
    pinned (review of #116)."""

    def test_zero_conversion_first_look_does_not_pin_the_floor_tau(self, tmp_path):
        ok(run_look(tmp_path, {"control": (1000, 0), "B": (1000, 0)}))
        assert read_state(tmp_path)["sequential_tau"] == {"B": None}

        later = {"control": (50000, 2000), "B": (50000, 3000)}  # 4% vs 6%
        out = ok(run_look(tmp_path, later))

        expected = plain_e_value(write_input(tmp_path / "plain.json", later))
        assert expected > 1e40
        assert out["comparisons"][0]["e_value"] == expected
        assert out["comparisons"][0]["significant"] is True
        tau = out["analysis_settings"]["sequential_state"]["sequential_tau"]["B"]
        assert tau == pytest.approx(0.05 * (0.04 + 0.06))
        assert read_state(tmp_path)["sequential_tau"] == {"B": tau}

    def test_a_pinned_tau_is_reused_once_the_data_is_non_degenerate(self, tmp_path):
        ok(run_look(tmp_path, {"control": (1000, 0), "B": (1000, 0)}))
        ok(run_look(tmp_path, LOOK_1))
        pinned = read_state(tmp_path)["sequential_tau"]["B"]
        out = ok(run_look(tmp_path, LOOK_2))
        assert out["analysis_settings"]["sequential_state"]["sequential_tau"]["B"] == pinned

    def test_the_output_says_whether_tau_is_pinned(self, tmp_path):
        first = ok(run_look(tmp_path, {"control": (1000, 0), "B": (1000, 0)}))
        seq = first["analysis_settings"]["sequential_state"]
        assert seq["sequential_tau"] == {"B": 1e-6}
        assert seq["sequential_tau_pinned"] == {"B": False}
        second = ok(run_look(tmp_path, LOOK_1))
        assert second["analysis_settings"]["sequential_state"]["sequential_tau_pinned"] == {
            "B": True
        }

    def test_a_sparse_first_look_does_not_pin_its_tau(self, tmp_path):
        # 1 conversion in 2,000 visitors: an expected cell count of 0.5, far below 5.
        first = ok(run_look(tmp_path, {"control": (1000, 1), "B": (1000, 0)}))
        assert first["analysis_settings"]["sequential_state"]["sequential_tau_pinned"] == {
            "B": False
        }
        assert read_state(tmp_path)["sequential_tau"] == {"B": None}

        later = {"control": (50000, 2000), "B": (50000, 3000)}  # 4% vs 6%
        out = ok(run_look(tmp_path, later))

        assert out["comparisons"][0]["e_value"] == plain_e_value(
            write_input(tmp_path / "plain.json", later)
        )
        assert out["comparisons"][0]["significant"] is True
        assert read_state(tmp_path)["sequential_tau"] == {"B": pytest.approx(0.005)}

    def test_a_look_with_expected_counts_of_five_pins_its_tau(self, tmp_path):
        # 10 conversions in 2,000 visitors: the smallest expected cell count is exactly 5.
        ok(run_look(tmp_path, {"control": (1000, 5), "B": (1000, 5)}))
        assert read_state(tmp_path)["sequential_tau"] == {"B": pytest.approx(0.0005)}

    def test_an_explicit_tau_is_pinned_even_on_degenerate_data(self, tmp_path):
        ok(run_look(tmp_path, {"control": (1000, 0), "B": (1000, 0)}, "--sequential-tau", TAU))
        assert read_state(tmp_path)["sequential_tau"] == {"B": 0.004}

    def test_an_explicit_tau_after_a_degenerate_look_is_not_a_mismatch(self, tmp_path):
        ok(run_look(tmp_path, {"control": (1000, 0), "B": (1000, 0)}))
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        assert read_state(tmp_path)["sequential_tau"] == {"B": 0.004}

    def test_zero_revenue_first_look_writes_a_valid_state_and_later_looks_run(self, tmp_path):
        state = str(tmp_path / "rev.state.json")
        zero = arpu_input(tmp_path / "d1.json", {"control": (500, 0.0, 0.0), "B": (500, 0.0, 0.0)})
        first = ok(CliRunner().invoke(cli, ["analyze", zero, "--no-config", "--state", state]))
        assert validate_json_schema(first, get_schema("analyze-output")) == []
        written = json.loads(Path(state).read_text(encoding="utf-8"))
        assert validate_json_schema(written, get_schema("sequential-state")) == []
        assert written["sequential_tau"] == {"B": None}

        later = arpu_input(
            tmp_path / "d2.json",
            {"control": (2000, 10000.0, 200000.0), "B": (2000, 12000.0, 260000.0)},
        )
        out = ok(CliRunner().invoke(cli, ["analyze", later, "--no-config", "--state", state]))
        assert out["comparisons"][0]["e_value"] == plain_e_value(later)
        written = json.loads(Path(state).read_text(encoding="utf-8"))
        assert written["sequential_tau"]["B"] > 0
        assert validate_json_schema(written, get_schema("sequential-state")) == []

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan")])
    def test_a_tau_the_loader_would_reject_is_never_written(self, tmp_path, bad):
        from ablift.engine import analyze, parse_payload
        from ablift.state import LookHistory, StateError

        data = write_input(tmp_path / "look.json", LOOK_1)
        inp = parse_payload(json.loads(Path(data).read_text(encoding="utf-8")))
        history = LookHistory.load(str(tmp_path / "exp.state.json"))
        result = analyze(inp, history=history)
        seq = result.analysis_settings.sequential_state
        assert seq is not None
        seq["sequential_tau"]["B"] = bad
        with pytest.raises(StateError, match="sequential_tau"):
            history.record(inp, result, correction="bonferroni")


# A first look whose default tau is pinned at 0.0005 (0.5% in both arms, expected cells 10).
SMALL_FIRST_LOOK = {"control": (2000, 10), "B": (2000, 10)}


class TestStaleTau:
    """A pinned default tau far from the current look's default is flagged (review of #116)."""

    @pytest.mark.parametrize(
        ("first", "later", "default"),
        [
            # 5% vs 7% later: the default is 0.006, 12x the pinned 0.0005.
            (SMALL_FIRST_LOOK, {"control": (50000, 2500), "B": (50000, 3500)}, 0.006),
            # 50% first (pinned 0.05), 2.5% later: the default is 0.0025, 1/20 of the pin.
            (
                {"control": (1000, 500), "B": (1000, 500)},
                {"control": (100000, 2500), "B": (100000, 2500)},
                0.0025,
            ),
        ],
    )
    def test_a_pinned_default_more_than_10x_off_is_flagged(self, tmp_path, first, later, default):
        ok(run_look(tmp_path, first))
        out = ok(run_look(tmp_path, later, "--recommend"))
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["default_sequential_tau"] == {"B": pytest.approx(default)}
        assert seq["stale_sequential_tau"] == ["B"]
        assert "stale_sequential_tau" in out["risk_flags"]
        assert "stale_sequential_tau" in out["recommendation"]["risk_flags"]
        assert validate_json_schema(out, get_schema("analyze-output")) == []

    def test_a_pinned_default_within_10x_is_not_flagged(self, tmp_path):
        ok(run_look(tmp_path, SMALL_FIRST_LOOK))
        out = ok(run_look(tmp_path, {"control": (50000, 2000), "B": (50000, 2400)}))  # 4%, 4.8%
        seq = out["analysis_settings"]["sequential_state"]
        assert seq["default_sequential_tau"] == {"B": pytest.approx(0.0044)}
        assert seq["stale_sequential_tau"] == []
        assert "stale_sequential_tau" not in out["risk_flags"]

    def test_a_tau_pinned_from_an_explicit_sequential_tau_is_not_flagged(self, tmp_path):
        ok(run_look(tmp_path, SMALL_FIRST_LOOK, "--sequential-tau", "0.0005"))
        assert read_state(tmp_path)["sequential_tau_explicit"] == ["B"]
        out = ok(run_look(tmp_path, {"control": (50000, 2500), "B": (50000, 3500)}))
        assert out["analysis_settings"]["sequential_state"]["stale_sequential_tau"] == []
        assert "stale_sequential_tau" not in out["risk_flags"]

    def test_a_look_that_passes_sequential_tau_is_not_flagged(self, tmp_path):
        ok(run_look(tmp_path, SMALL_FIRST_LOOK))
        assert read_state(tmp_path)["sequential_tau_explicit"] == []
        out = ok(
            run_look(
                tmp_path, {"control": (50000, 2500), "B": (50000, 3500)}, "--sequential-tau", "5e-4"
            )
        )
        assert "stale_sequential_tau" not in out["risk_flags"]

    def test_passing_the_already_pinned_tau_marks_it_as_chosen(self, tmp_path):
        # Issue #251: an explicit --sequential-tau equal to the pinned default still counts.
        ok(run_look(tmp_path, SMALL_FIRST_LOOK))
        pinned = read_state(tmp_path)["sequential_tau"]["B"]
        ok(run_look(tmp_path, SMALL_FIRST_LOOK, "--sequential-tau", repr(pinned)))
        assert read_state(tmp_path)["sequential_tau_explicit"] == ["B"]
        out = ok(run_look(tmp_path, {"control": (50000, 2500), "B": (50000, 3500)}))
        assert "stale_sequential_tau" not in out["risk_flags"]

    def test_forcing_a_different_tau_does_not_mark_the_pinned_default_as_chosen(self, tmp_path):
        # A forced tau other than the pin leaves the pin a default, so it can still go stale.
        ok(run_look(tmp_path, SMALL_FIRST_LOOK))
        pinned = read_state(tmp_path)["sequential_tau"]["B"]
        ok(run_look(tmp_path, SMALL_FIRST_LOOK, "--sequential-tau", repr(pinned * 3), "--force"))
        assert read_state(tmp_path)["sequential_tau_explicit"] == []
        out = ok(run_look(tmp_path, {"control": (50000, 2500), "B": (50000, 3500)}))
        assert "stale_sequential_tau" in out["risk_flags"]

    def test_the_report_says_how_to_fix_a_stale_tau(self, tmp_path):
        ok(run_look(tmp_path, SMALL_FIRST_LOOK))
        report = tmp_path / "look2.md"
        ok(
            run_look(
                tmp_path,
                {"control": (50000, 2500), "B": (50000, 3500)},
                "--report",
                str(report),
            )
        )
        text = report.read_text(encoding="utf-8")
        line = next(ln for ln in text.splitlines() if ln.startswith("- Stale mSPRT tau"))
        assert "`B` pinned 0.0005, this look's default 0.006 (12x)" in line
        assert "new state file" in line
        assert "--sequential-tau" in line

    def test_the_loader_rejects_an_explicit_entry_without_a_pinned_tau(self, tmp_path):
        ok(run_look(tmp_path, {"control": (1000, 0), "B": (1000, 0)}))
        state = read_state(tmp_path)
        state["sequential_tau_explicit"] = ["B"]
        (tmp_path / "exp.state.json").write_text(json.dumps(state), encoding="utf-8")
        assert_clean_failure(run_look(tmp_path, LOOK_1), 1, "sequential_tau_explicit")


def run_demo_look(tmp_path: Path, day: int, *extra: str) -> dict:
    """One look of examples/sequential_looks (checkout, cumulative daily exports)."""
    root = Path(__file__).resolve().parents[1]
    args = [
        "analyze",
        str(root / "examples" / "sequential_looks" / f"day{day}.csv"),
        "--method",
        "sequential",
        "--no-config",
        "--experiment-name",
        "checkout",
        "--state",
        str(tmp_path / "checkout.state.json"),
        "--recommend",
    ]
    return ok(CliRunner().invoke(cli, [*args, *extra]))


class TestRunningInterval:
    """Day 3 of the demo is significant through day 2's e-value (review of #116)."""

    def test_the_running_interval_is_the_intersection_of_the_looks_intervals(self, tmp_path):
        looks = [run_demo_look(tmp_path, day) for day in (1, 2, 3)]
        own = [(o["comparisons"][0]["ci_low"], o["comparisons"][0]["ci_high"]) for o in looks]
        assert own[2][0] < 0 < own[2][1]  # day 3's own interval contains 0

        seq = looks[2]["analysis_settings"]["sequential_state"]
        running = seq["running_intervals"]["new_checkout"]
        assert running == {
            "ci_low": max(lo for lo, _ in own),
            "ci_high": min(hi for _, hi in own),
        }
        assert running["ci_low"] > 0  # agrees with the significant verdict
        assert seq["running_max_look_numbers"] == {"new_checkout": 2}
        assert seq["decision_e_values"] == {"new_checkout": looks[1]["comparisons"][0]["e_value"]}

        recorded = read_demo_state(tmp_path)["looks"][2]["comparisons"]["new_checkout"]
        assert recorded["ci_low"] == own[2][0]
        assert recorded["ci_high"] == own[2][1]
        assert recorded["running_ci_low"] == running["ci_low"]
        assert recorded["running_ci_high"] == running["ci_high"]
        assert recorded["sequential_tau"] == seq["sequential_tau"]["new_checkout"]

    def test_the_report_quotes_the_running_max_and_the_running_interval(self, tmp_path):
        run_demo_look(tmp_path, 1)
        run_demo_look(tmp_path, 2)
        report = tmp_path / "day3.md"
        out = run_demo_look(tmp_path, 3, "--report", str(report))
        text = report.read_text(encoding="utf-8")
        seq = out["analysis_settings"]["sequential_state"]
        running = seq["running_intervals"]["new_checkout"]

        evidence = next(line for line in text.splitlines() if line.startswith("- **Evidence**"))
        assert "crossed the significance boundary at look 2" in evidence
        assert "running max e-value 47.47 vs threshold 20.00" in evidence
        assert "this look's e-value 10.41" in evidence
        assert "e-value 10.41 vs threshold" not in evidence

        lift = next(line for line in text.splitlines() if line.startswith("- **Lift**"))
        assert "always-valid interval across looks: +0.06 pp to +0.87 pp" in lift
        assert running["ci_low"] == pytest.approx(0.000592, abs=1e-6)

        assert "  - Running max e-value: 47.4670 (look 2)" in text
        assert (
            "  - Always-valid interval across looks (absolute lift): "
            f"[{running['ci_low']:.6f}, {running['ci_high']:.6f}]"
        ) in text

    def test_a_forced_look_does_not_narrow_the_running_interval(self, tmp_path):
        run_demo_look(tmp_path, 1)
        own_1 = read_demo_state(tmp_path)["looks"][0]["comparisons"]["new_checkout"]
        # One period's export with a huge spurious lift, forced past the count check.
        bad = write_input(
            tmp_path / "bad.json",
            {"control": (5000, 100), "new_checkout": (5000, 400)},
            experiment_name="checkout",
        )
        args = ["analyze", bad, "--no-config", "--state", str(tmp_path / "checkout.state.json")]
        ok(CliRunner().invoke(cli, [*args, "--recommend", "--force"]))
        out = run_demo_look(tmp_path, 3)
        running = out["analysis_settings"]["sequential_state"]["running_intervals"]
        comp = out["comparisons"][0]
        assert running["new_checkout"] == {
            "ci_low": max(own_1["ci_low"], comp["ci_low"]),
            "ci_high": min(own_1["ci_high"], comp["ci_high"]),
        }


class TestFdrReportAgreesWithTheVerdict:
    """Under bh/ebh the report must not contradict its verdict (review of #116)."""

    @pytest.mark.parametrize("correction", ["bh", "ebh"])
    def test_demo_day_3_with_one_treatment_is_decided_on_the_running_max(
        self, tmp_path, correction
    ):
        run_demo_look(tmp_path, 1, "--correction", correction)
        run_demo_look(tmp_path, 2, "--correction", correction)
        report = tmp_path / "day3.md"
        out = run_demo_look(tmp_path, 3, "--correction", correction, "--report", str(report))
        assert out["comparisons"][0]["significant"] is True
        assert out["recommendation"]["action"] == "ship_new_checkout"
        text = report.read_text(encoding="utf-8")
        assert "Keep running" not in text
        assert "crossed the significance boundary at look 2" in text

    def test_with_several_treatments_the_running_interval_is_labelled_and_kept_out_of_the_summary(
        self, tmp_path
    ):
        args = ("--sequential-tau", TAU, "--correction", "bh")
        ok(run_look(tmp_path, {**LOOK_1, "C": (10000, 400)}, *args))
        report = tmp_path / "look2.md"
        out = ok(run_look(tmp_path, {**LOOK_2, "C": (20000, 800)}, *args, "--report", str(report)))
        assert out["analysis_settings"]["sequential_state"]["stopping_rule"] == "current_look"
        text = report.read_text(encoding="utf-8")
        lift = next(line for line in text.splitlines() if line.startswith("- **Lift**"))
        assert "across looks" not in lift
        line = next(
            ln
            for ln in text.splitlines()
            if ln.startswith("  - Always-valid interval across looks")
        )
        assert "Bonferroni level" in line
        assert "not what the bh verdict is decided on" in line


def read_demo_state(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "checkout.state.json").read_text(encoding="utf-8"))


def _drop_comparison(state: dict) -> None:
    del state["looks"][0]["comparisons"]["B"]


class TestContradictoryTau:
    """A look's tau that contradicts the pinned tau is a corrupt state file (#252)."""

    def _edited(self, tmp_path: Path, days: tuple[int, ...], look: int) -> bytes:
        for day in days:
            run_demo_look(tmp_path, day)
        state = read_demo_state(tmp_path)
        state["looks"][look]["comparisons"]["new_checkout"]["sequential_tau"] = 0.5
        path = tmp_path / "checkout.state.json"
        path.write_text(json.dumps(state), encoding="utf-8")
        return path.read_bytes()

    @pytest.mark.parametrize("extra", [(), ("--validate-only",)])
    def test_a_later_look_with_another_tau_is_rejected(self, tmp_path, extra):
        before = self._edited(tmp_path, (1, 2), look=1)
        root = Path(__file__).resolve().parents[1]
        result = CliRunner().invoke(
            cli,
            [
                "analyze",
                str(root / "examples" / "sequential_looks" / "day3.csv"),
                "--method",
                "sequential",
                "--no-config",
                "--experiment-name",
                "checkout",
                "--state",
                str(tmp_path / "checkout.state.json"),
                *extra,
            ],
        )
        assert_clean_failure(
            result, 1, "not a usable ablift state file", "looks[1]", "sequential_tau"
        )
        assert (tmp_path / "checkout.state.json").read_bytes() == before

    def test_a_pinned_tau_no_look_ran_with_is_rejected(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        state = read_state(tmp_path)
        state["looks"][0]["comparisons"]["B"]["sequential_tau"] = 0.5
        (tmp_path / "exp.state.json").write_text(json.dumps(state), encoding="utf-8")
        assert_clean_failure(
            run_look(tmp_path, LOOK_2), 1, "not a usable ablift state file", "sequential_tau"
        )

    def test_a_sparse_look_that_shared_the_later_pinned_tau_did_not_pin_it(self, tmp_path):
        # The default tau follows the rates alone, so the sparse look 1 and the first pinnable
        # look 3 (both 2%) get the same one; look 2 rightly ran with another.
        for arms in (
            {"control": (100, 2), "B": (100, 2)},
            {"control": (150, 5), "B": (150, 4)},
            {"control": (1000, 20), "B": (1000, 20)},
            {"control": (2000, 41), "B": (2000, 45)},
        ):
            ok(run_look(tmp_path, arms))
        state = read_state(tmp_path)
        assert [look["comparisons"]["B"]["sequential_tau"] for look in state["looks"]] == [
            0.002,
            0.003,
            0.002,
            0.002,
        ]

    def test_a_forced_look_may_change_tau(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1, "--sequential-tau", TAU))
        ok(run_look(tmp_path, LOOK_2, "--sequential-tau", "0.01", "--force"))
        ok(run_look(tmp_path, LOOK_3))
        assert [
            look["comparisons"]["B"]["sequential_tau"] for look in read_state(tmp_path)["looks"]
        ] == [0.004, 0.01, 0.004]


class TestLoaderHardening:
    @pytest.mark.parametrize(
        ("tamper", "needle"),
        [
            (lambda s: s.update(sequential_tau={}), "sequential_tau"),
            (lambda s: s["sequential_tau"].update(Z=0.01), "sequential_tau"),
            (
                lambda s: s["looks"][0]["comparisons"]["B"].update(running_max_e_value=0.5),
                "running_max_e_value",
            ),
            (_drop_comparison, "comparisons"),
            (lambda s: s.update(cuped="yes"), "cuped"),
        ],
    )
    def test_an_inconsistent_state_file_is_a_clean_exit_1(self, tmp_path, tamper, needle):
        ok(run_look(tmp_path, LOOK_1))
        state = read_state(tmp_path)
        tamper(state)
        (tmp_path / "exp.state.json").write_text(json.dumps(state), encoding="utf-8")
        before = (tmp_path / "exp.state.json").read_bytes()
        assert_clean_failure(run_look(tmp_path, LOOK_2), 1, "exp.state.json", needle)
        assert (tmp_path / "exp.state.json").read_bytes() == before


def with_covariate(arms: dict[str, tuple[int, int]]) -> list[dict]:
    """Variants with CUPED pre-period covariate sums (about 1 per visitor)."""
    return [
        {"name": name, "visitors": n, "conversions": x, "is_control": i == 0,
         "covariate_sum": float(n), "covariate_sum_squares": 2.0 * n,
         "outcome_covariate_sum": 1.5 * x}
        for i, (name, (n, x)) in enumerate(arms.items())
    ]  # fmt: skip


class TestCupedIsPinned:
    def test_the_first_look_records_whether_cuped_was_used(self, tmp_path):
        ok(run_look(tmp_path, LOOK_1))
        assert read_state(tmp_path)["cuped"] is False

    @pytest.mark.parametrize("cuped_first", [False, True])
    def test_switching_cuped_mid_test_is_a_mismatch(self, tmp_path, cuped_first):
        def look(arms: dict[str, tuple[int, int]], cuped: bool, *extra: str) -> Result:
            fields = {"variants": with_covariate(arms)} if cuped else {}
            return run_look(tmp_path, arms, *extra, **fields)

        ok(look(LOOK_1, cuped_first))
        assert read_state(tmp_path)["cuped"] is cuped_first
        assert_clean_failure(look(LOOK_2, not cuped_first), 1, "cuped", "--force")
        ok(look(LOOK_2, cuped_first))

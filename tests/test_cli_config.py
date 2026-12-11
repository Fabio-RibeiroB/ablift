"""`[tool.ablift]` project config: --no-config and analysis_settings.config_source."""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.schemas import get_schema

CSV_BASIC = "variant,visitors,conversions\ncontrol,1000,40\nv1,1000,52\n"
JSON_BASIC = {
    "experiment_name": "cfg",
    "variants": [
        {"name": "control", "visitors": 1000, "conversions": 40, "is_control": True},
        {"name": "v1", "visitors": 1000, "conversions": 52, "is_control": False},
    ],
}


@contextmanager
def chdir(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


class ProjectConfigTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name).resolve()
        (self.dir / "in.csv").write_text(CSV_BASIC, encoding="utf-8")
        (self.dir / "in.json").write_text(json.dumps(JSON_BASIC), encoding="utf-8")

    def pyproject(self, body):
        path = self.dir / "pyproject.toml"
        path.write_text(body, encoding="utf-8")
        return path

    def analyze(self, *args):
        with chdir(self.dir):
            result = CliRunner().invoke(cli, ["analyze", *map(str, args)])
        self.assertEqual(result.exit_code, 0, result.output)
        return json.loads(result.stdout)

    def test_config_source_reports_applied_pyproject_path(self):
        path = self.pyproject("[tool.ablift]\nalpha = 0.1\nsamples = 2000\n")
        for src in ("in.csv", "in.json"):
            with self.subTest(src=src):
                settings = self.analyze("--input", src, "--method", "bayesian")["analysis_settings"]
                self.assertEqual(settings["config_source"], str(path))
                self.assertEqual(settings["alpha"], 0.1)
                self.assertEqual(settings["samples"], 2000)

    def test_config_expected_split_error_names_pyproject(self):
        path = self.pyproject("[tool.ablift]\nexpected_split = [0.5, 0.3, 0.2]\n")
        for src in ("in.csv", "in.json"):
            with self.subTest(src=src), chdir(self.dir):
                result = CliRunner().invoke(cli, ["analyze", src, "--method", "fixed"])
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn(
                    "expected_split length (3) must match number of variants (2). This "
                    f"expected_split is set in [tool.ablift] in {path}: fix it there, override "
                    "it with --expected-split, or pass --no-config.",
                    result.stderr,
                )

    def test_expected_split_from_the_command_line_does_not_blame_pyproject(self):
        self.pyproject("[tool.ablift]\nexpected_split = [0.5, 0.5]\n")
        with chdir(self.dir):
            result = CliRunner().invoke(
                cli, ["analyze", "in.csv", "--method", "fixed", "--expected-split", "1,1,1"]
            )
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("expected_split length (3)", result.stderr)
        self.assertNotIn("pyproject", result.stderr)

    def test_no_config_ignores_pyproject_completely(self):
        self.pyproject('[tool.ablift]\nalpha = 0.1\nsamples = 2000\nmethod = "fixed"\n')
        for src in ("in.csv", "in.json"):
            with self.subTest(src=src):
                # The config's method is ignored too, so no method is left.
                with chdir(self.dir):
                    unset = CliRunner().invoke(cli, ["analyze", "--input", src, "--no-config"])
                self.assertEqual(unset.exit_code, 2, unset.output)
                self.assertIn("analyze needs a method", unset.output)
                data = self.analyze("--input", src, "--no-config", "--method", "bayesian")
                settings = data["analysis_settings"]
                self.assertIsNone(settings["config_source"])
                self.assertEqual(settings["alpha"], 0.05)
                self.assertEqual(settings["samples"], 50000)

    def test_no_config_skips_malformed_pyproject(self):
        self.pyproject("[tool.ablift\nthis is not toml")
        settings = self.analyze("--input", "in.csv", "--no-config", "--method", "bayesian")[
            "analysis_settings"
        ]
        self.assertIsNone(settings["config_source"])


class DecisionPolicyLayerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name).resolve()

    def write_json(self, **extra):
        payload = {**JSON_BASIC, "method": "bayesian", **extra}
        (self.dir / "in.json").write_text(json.dumps(payload), encoding="utf-8")

    def invoke(self, *args):
        with chdir(self.dir):
            return CliRunner().invoke(cli, ["analyze", *args])

    def policy(self, *args):
        result = self.invoke(*args)
        self.assertEqual(result.exit_code, 0, result.output)
        return json.loads(result.stdout)["analysis_settings"]["decision_policy"]

    def test_cli_flag_keeps_the_input_files_other_thresholds(self):
        self.write_json(
            decision_policy={"bayes_prob_beats_control": 0.99, "max_expected_loss": 1e-5}
        )
        thresholds = self.policy("in.json", "--prob-threshold", "0.9")["thresholds"]
        self.assertEqual(thresholds["bayes_prob_beats_control"], 0.9)
        self.assertEqual(thresholds["max_expected_loss"], 1e-5)

    def test_input_files_policy_overrides_config_policy_field_by_field(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.ablift.decision_policy]\nbayes_prob_beats_control = 0.5\n"
            "max_expected_loss = 0.01\n",
            encoding="utf-8",
        )
        self.write_json(decision_policy={"bayes_prob_beats_control": 0.99})
        thresholds = self.policy("in.json")["thresholds"]
        self.assertEqual(thresholds["bayes_prob_beats_control"], 0.99)
        self.assertEqual(thresholds["max_expected_loss"], 0.01)

    def test_cli_flag_keeps_config_thresholds_for_tables(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.ablift.decision_policy]\nmax_expected_loss = 1e-5\n", encoding="utf-8"
        )
        (self.dir / "in.csv").write_text(CSV_BASIC, encoding="utf-8")
        thresholds = self.policy("in.csv", "--method", "bayesian", "--prob-threshold", "0.9")[
            "thresholds"
        ]
        self.assertEqual(thresholds["bayes_prob_beats_control"], 0.9)
        self.assertEqual(thresholds["max_expected_loss"], 1e-5)

    def assert_points_to_decision_policy(self, result):
        # Exit 1: a setting that parses but is invalid (docs/agents.md, Exit codes).
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertEqual(result.stdout, "")
        self.assertIn("decision_thresholds", result.stderr)
        self.assertIn("decision_policy", result.stderr)
        self.assertNotIn("Traceback", result.output)

    def test_decision_thresholds_in_json_input_is_rejected(self):
        for method in ("bayesian", "sequential", "fixed"):
            with self.subTest(method=method):
                self.write_json(method=method, decision_thresholds={"max_expected_loss": 1e-5})
                self.assert_points_to_decision_policy(self.invoke("in.json"))

    def test_decision_thresholds_in_config_is_rejected(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.ablift.decision_thresholds]\nmax_expected_loss = 1e-5\n", encoding="utf-8"
        )
        (self.dir / "in.csv").write_text(CSV_BASIC, encoding="utf-8")
        self.write_json()
        for args in (("in.csv", "--method", "bayesian"), ("in.json",)):
            with self.subTest(args=args):
                self.assert_points_to_decision_policy(self.invoke(*args))


PLANNING_COMMANDS = {
    "duration": [
        "duration",
        "--metric",
        "conversion_rate",
        "--method",
        "fixed",
        "--baseline-rate",
        "0.05",
        "--relative-mde",
        "0.1",
        "--daily-traffic",
        "10000",
    ],
    "power": [
        "power",
        "--metric",
        "conversion_rate",
        "--method",
        "fixed",
        "--baseline-rate",
        "0.05",
        "--relative-mde",
        "0.1",
        "--n-per-variant",
        "20000",
    ],
}


class PlanningConfigSourceTests(unittest.TestCase):
    """duration and power say which pyproject.toml shaped the plan, like analyze does."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name).resolve()

    def plan(self, command, *extra):
        with chdir(self.dir):
            result = CliRunner().invoke(cli, [*PLANNING_COMMANDS[command], *extra])
        self.assertEqual(result.exit_code, 0, result.output)
        out = json.loads(result.stdout)
        errors = validate_json_schema(out, get_schema(f"{command}-output"))
        self.assertEqual(errors, [], f"{command}-output: {errors}")
        return out

    def test_config_source_names_the_pyproject_that_set_cuped_r_squared(self):
        path = self.dir / "pyproject.toml"
        path.write_text("[tool.ablift]\ncuped_r_squared = 0.3\n", encoding="utf-8")
        for command in PLANNING_COMMANDS:
            with self.subTest(command=command):
                out = self.plan(command)
                self.assertEqual(out["config_source"], str(path))
                self.assertEqual(out["assumptions"]["cuped_r_squared"], 0.3)

    def test_config_source_is_null_with_no_config(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.ablift]\ncuped_r_squared = 0.3\n", encoding="utf-8"
        )
        for command in PLANNING_COMMANDS:
            with self.subTest(command=command):
                out = self.plan(command, "--no-config")
                self.assertIsNone(out["config_source"])
                self.assertNotIn("cuped_r_squared", out["assumptions"])

    def test_config_source_is_null_without_a_tool_ablift_table(self):
        for body in (None, '[project]\nname = "x"\n'):
            if body is not None:
                (self.dir / "pyproject.toml").write_text(body, encoding="utf-8")
            for command in PLANNING_COMMANDS:
                with self.subTest(command=command, pyproject=body):
                    self.assertIsNone(self.plan(command)["config_source"])


if __name__ == "__main__":
    unittest.main()

"""`[tool.ablift]` project config: --no-config and analysis_settings.config_source."""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from click.testing import CliRunner

from ablift.cli import cli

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


class DecisionThresholdLayerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name).resolve()

    def write_json(self, **extra):
        payload = {**JSON_BASIC, "method": "bayesian", **extra}
        (self.dir / "in.json").write_text(json.dumps(payload), encoding="utf-8")

    def policy(self, *args):
        with chdir(self.dir):
            result = CliRunner().invoke(cli, ["analyze", *args])
        self.assertEqual(result.exit_code, 0, result.output)
        return json.loads(result.stdout)["analysis_settings"]["decision_policy"]

    def test_cli_flag_keeps_the_input_files_other_thresholds(self):
        self.write_json(
            decision_thresholds={"bayes_prob_beats_control": 0.99, "max_expected_loss": 1e-5}
        )
        thresholds = self.policy("in.json", "--prob-threshold", "0.9")["thresholds"]
        self.assertEqual(thresholds["bayes_prob_beats_control"], 0.9)
        self.assertEqual(thresholds["max_expected_loss"], 1e-5)

    def test_input_files_thresholds_override_config_policy(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.ablift.decision_policy]\nbayes_prob_beats_control = 0.5\n"
            "max_expected_loss = 0.01\n",
            encoding="utf-8",
        )
        self.write_json(decision_thresholds={"bayes_prob_beats_control": 0.99})
        thresholds = self.policy("in.json")["thresholds"]
        self.assertEqual(thresholds["bayes_prob_beats_control"], 0.99)
        self.assertEqual(thresholds["max_expected_loss"], 0.01)

    def test_cli_flag_keeps_config_thresholds_for_tables(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.ablift.decision_thresholds]\nmax_expected_loss = 1e-5\n", encoding="utf-8"
        )
        (self.dir / "in.csv").write_text(CSV_BASIC, encoding="utf-8")
        thresholds = self.policy("in.csv", "--method", "bayesian", "--prob-threshold", "0.9")[
            "thresholds"
        ]
        self.assertEqual(thresholds["bayes_prob_beats_control"], 0.9)
        self.assertEqual(thresholds["max_expected_loss"], 1e-5)

    def test_thresholds_alone_keep_their_source(self):
        self.write_json(decision_thresholds={"max_expected_loss": 1e-5})
        self.assertEqual(self.policy("in.json")["source"], "decision_thresholds")

    def test_thresholds_do_not_enable_recommendations_for_other_methods(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.ablift.decision_policy]\nenabled = false\n", encoding="utf-8"
        )
        self.write_json(decision_thresholds={"max_expected_loss": 1e-5})
        self.assertFalse(self.policy("in.json", "--method", "fixed")["enabled"])

    def test_unknown_threshold_field_is_an_error_when_a_policy_is_set(self):
        (self.dir / "pyproject.toml").write_text(
            "[tool.ablift.decision_policy]\nbayes_prob_beats_control = 0.9\n", encoding="utf-8"
        )
        self.write_json(decision_thresholds={"enabled": False, "max_expected_loss": 1e-5})
        with chdir(self.dir):
            result = CliRunner().invoke(cli, ["analyze", "in.json"])
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("Unknown decision_thresholds field(s): enabled", result.output)


if __name__ == "__main__":
    unittest.main()

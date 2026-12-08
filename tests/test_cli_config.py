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
                settings = self.analyze("--input", src)["analysis_settings"]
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
                data = self.analyze("--input", src, "--no-config")
                settings = data["analysis_settings"]
                self.assertIsNone(settings["config_source"])
                self.assertEqual(data["method"], "bayesian")
                self.assertEqual(settings["alpha"], 0.05)
                self.assertEqual(settings["samples"], 50000)

    def test_no_config_skips_malformed_pyproject(self):
        self.pyproject("[tool.ablift\nthis is not toml")
        settings = self.analyze("--input", "in.csv", "--no-config", "--samples", 2000)[
            "analysis_settings"
        ]
        self.assertIsNone(settings["config_source"])


if __name__ == "__main__":
    unittest.main()

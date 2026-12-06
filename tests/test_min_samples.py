"""Bayesian draw counts below the documented minimum are rejected wherever they enter (#253)."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from ablift.cli import cli

CSV = "variant,visitors,conversions\ncontrol,100000,5000\ntreatment,100000,5000\n"
PAYLOAD = {
    "method": "bayesian",
    "variants": [
        {"name": "control", "visitors": 100000, "conversions": 5000, "is_control": True},
        {"name": "treatment", "visitors": 100000, "conversions": 5000},
    ],
}


class MinimumSamplesTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "in.csv").write_text(CSV, encoding="utf-8")
        self._cwd = os.getcwd()
        os.chdir(self.dir)
        self.addCleanup(os.chdir, self._cwd)

    def invoke(self, *args):
        return CliRunner().invoke(cli, ["analyze", *args])

    def assert_rejected(self, result):
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("1,000", result.output)

    def test_flag_below_minimum_exits_2(self):
        for n in ("1", "999"):
            with self.subTest(n=n):
                self.assert_rejected(
                    self.invoke("in.csv", "--method", "bayesian", "--samples", n, "--recommend")
                )

    def test_flag_at_minimum_runs(self):
        result = self.invoke("in.csv", "--method", "bayesian", "--samples", "1000")
        self.assertEqual(result.exit_code, 0, result.output)

    def test_json_payload_below_minimum_exits_2(self):
        (self.dir / "in.json").write_text(json.dumps(PAYLOAD | {"samples": 2}), encoding="utf-8")
        self.assert_rejected(self.invoke("--input", "in.json"))

    def test_pyproject_below_minimum_exits_2(self):
        (self.dir / "pyproject.toml").write_text("[tool.ablift]\nsamples = 10\n", encoding="utf-8")
        self.assert_rejected(self.invoke("in.csv", "--method", "bayesian"))

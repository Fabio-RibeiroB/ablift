import json
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner

from ablift.cli import cli

JSON_PAYLOAD = {
    "experiment_name": "stdin_json_exp",
    "method": "bayesian",
    "samples": 2000,
    "random_seed": 7,
    "variants": [
        {"name": "control", "visitors": 1000, "conversions": 40, "is_control": True},
        {"name": "v1", "visitors": 1000, "conversions": 52, "is_control": False},
    ],
}

CSV_AGGREGATED = "variant,visitors,conversions\ncontrol,1000,40\nv1,1000,52\n"

CSV_ROW_LEVEL_CONVERSION = (
    "variant,converted\ncontrol,1\ncontrol,0\ncontrol,0\ncontrol,1\nv1,1\nv1,1\nv1,0\nv1,1\n"
)

DURATION_CSV = (
    "method,baseline_rate,relative_mde,daily_traffic,n_variants\nsequential,0.04,0.05,50000,3\n"
)

DURATION_JSON = {
    "method": "sequential",
    "baseline_rate": 0.04,
    "relative_mde": 0.05,
    "daily_traffic": 50000,
    "n_variants": 3,
}


class StdinCliTests(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()

    def assert_clean_error(self, result, code=1):
        self.assertEqual(result.exit_code, code, result.output)
        self.assertIn("Error", result.output)
        self.assertNotIn("Traceback", result.output)
        self.assertIsInstance(result.exception, SystemExit, repr(result.exception))

    @staticmethod
    def _without_run_at(raw: str) -> dict:
        data = json.loads(raw)
        if isinstance(data.get("analysis_settings"), dict):
            data["analysis_settings"].pop("run_at", None)
        return data

    def test_analyze_stdin_json_matches_file(self):
        raw = json.dumps(JSON_PAYLOAD)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "in.json"
            path.write_text(raw, encoding="utf-8")
            from_file = self.runner.invoke(cli, ["analyze", "--input", str(path)])
        from_stdin = self.runner.invoke(cli, ["analyze", "--input", "-"], input=raw)

        self.assertEqual(from_file.exit_code, 0, from_file.output)
        self.assertEqual(from_stdin.exit_code, 0, from_stdin.output)
        self.assertEqual(
            self._without_run_at(from_stdin.output), self._without_run_at(from_file.output)
        )

    def test_analyze_dash_auto_detects_json_and_csv(self):
        json_raw = "\n  " + json.dumps(JSON_PAYLOAD) + "\n"
        res_json = self.runner.invoke(cli, ["analyze", "-"], input=json_raw)
        self.assertEqual(res_json.exit_code, 0, res_json.output)
        self.assertEqual(json.loads(res_json.stdout)["experiment_name"], "stdin_json_exp")

        # A UTF-8 BOM must not hide the leading "{" from auto-detection.
        res_bom_json = self.runner.invoke(cli, ["analyze", "-"], input="﻿" + json_raw)
        self.assertEqual(res_bom_json.exit_code, 0, res_bom_json.output)
        self.assertEqual(json.loads(res_bom_json.stdout)["experiment_name"], "stdin_json_exp")

        res_csv = self.runner.invoke(
            cli,
            ["analyze", "-", "--method", "bayesian", "--samples", "2000"],
            input="\ufeff" + CSV_AGGREGATED,
        )
        self.assertEqual(res_csv.exit_code, 0, res_csv.output)
        csv_data = self._without_run_at(res_csv.stdout)
        self.assertEqual(csv_data["experiment_name"], "stdin")
        self.assertEqual(csv_data["analysis_settings"]["primary_metric"], "conversion_rate")

        res_dash_csv = self.runner.invoke(
            cli,
            ["analyze", "-", "--method", "bayesian", "--samples", "2000"],
            input=CSV_ROW_LEVEL_CONVERSION,
        )
        self.assertEqual(res_dash_csv.exit_code, 0, res_dash_csv.output)
        self.assertEqual(
            json.loads(res_dash_csv.stdout)["analysis_settings"]["input_interpretation"][
                "source_type"
            ],
            "row_level",
        )

        res_opt_dash_csv = self.runner.invoke(
            cli,
            ["analyze", "--input", "-", "--method", "bayesian", "--samples", "2000"],
            input=CSV_AGGREGATED,
        )
        self.assertEqual(res_opt_dash_csv.exit_code, 0, res_opt_dash_csv.output)
        self.assertEqual(self._without_run_at(res_opt_dash_csv.stdout), csv_data)

    def test_duration_stdin_csv_and_json_match_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dur.csv"
            path.write_text(DURATION_CSV, encoding="utf-8")
            from_file = self.runner.invoke(cli, ["duration", "--input", str(path)])

        from_csv_auto = self.runner.invoke(cli, ["duration", "--input", "-"], input=DURATION_CSV)
        from_csv_explicit = self.runner.invoke(
            cli, ["duration", "--input", "-", "--input-format", "csv"], input=DURATION_CSV
        )
        from_json_auto = self.runner.invoke(
            cli,
            ["duration", "--input", "-"],
            input="\n  " + json.dumps(DURATION_JSON) + "\n",
        )
        from_json_explicit = self.runner.invoke(
            cli,
            ["duration", "--input", "-", "--input-format", "json"],
            input=json.dumps(DURATION_JSON),
        )

        expected = json.loads(from_file.stdout)
        for label, res in (
            ("csv_auto", from_csv_auto),
            ("csv_explicit", from_csv_explicit),
            ("json_auto", from_json_auto),
            ("json_explicit", from_json_explicit),
        ):
            with self.subTest(case=label):
                self.assertEqual(res.exit_code, 0, res.output)
                self.assertEqual(json.loads(res.stdout), expected)

    def test_duration_positional_input_matches_input_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dur.csv"
            path.write_text(DURATION_CSV, encoding="utf-8")
            via_option = self.runner.invoke(cli, ["duration", "--input", str(path)])
            via_arg = self.runner.invoke(cli, ["duration", str(path)])
            both = self.runner.invoke(cli, ["duration", str(path), "--input", str(path)])
        via_stdin = self.runner.invoke(cli, ["duration", "-"], input=DURATION_CSV)
        no_input = self.runner.invoke(cli, ["duration", "--input-format", "csv"])

        self.assertEqual(via_option.exit_code, 0, via_option.output)
        for res in (via_arg, via_stdin):
            self.assertEqual(res.exit_code, 0, res.output)
            self.assertEqual(json.loads(res.stdout), json.loads(via_option.stdout))
        self.assert_clean_error(both, code=2)
        self.assertIn("not both", both.output)
        self.assert_clean_error(no_input, code=2)
        self.assertIn("--input-format requires INPUT or --input", no_input.output)

    def test_duration_stdin_json_flag_override_and_unused_setting_validation(self):
        raw = json.dumps({**DURATION_JSON, "method": "fixed"})
        overridden = self.runner.invoke(
            cli,
            ["duration", "--input", "-", "--method", "sequential", "--baseline-rate", "0.1"],
            input=raw,
        )
        self.assertEqual(overridden.exit_code, 0, overridden.output)
        data = json.loads(overridden.stdout)
        self.assertEqual(data["method"], "sequential")
        self.assertEqual(data["assumptions"]["baseline_rate"], 0.1)

        bad_combo = json.dumps(
            {
                "method": "bayesian",
                "baseline_rate": 0.04,
                "relative_mde": 0.08,
                "daily_traffic": 60000,
                "alpha": 0.05,
            }
        )
        rejected = self.runner.invoke(cli, ["duration", "--input", "-"], input=bad_combo)
        self.assertEqual(rejected.exit_code, 1, rejected.output)
        self.assertIn("--alpha", rejected.output)

    def test_empty_and_whitespace_stdin_clean_error(self):
        cases = [
            ["analyze", "--input", "-"],
            ["analyze", "--input", "-", "--input-format", "csv"],
            ["duration", "--input", "-"],
            ["duration", "--input", "-", "--input-format", "json"],
            ["duration", "--input", "-", "--input-format", "csv"],
        ]
        for args in cases:
            for stdin_text in ("", "   \n\t  "):
                with self.subTest(args=args, stdin=repr(stdin_text)):
                    res = self.runner.invoke(cli, args, input=stdin_text)
                    self.assert_clean_error(res, code=1)
                    self.assertIn("empty", res.output.lower())

    def test_malformed_stdin_clean_errors(self):
        cases = [
            (["analyze", "--input", "-"], "{not valid json"),
            (
                ["analyze", "--input", "-", "--input-format", "csv", "--method", "bayesian"],
                "a,b,c\n",
            ),
            (["duration", "--input", "-"], "{not valid json"),
            (["duration", "--input", "-", "--input-format", "json"], "[1, 2]"),
            (["duration", "--input", "-"], '{"baseline_rate": 0.04, "bogus": 1}'),
            (
                ["duration", "--input", "-"],
                '{"baseline_rate": true, "relative_mde": 0.05, "daily_traffic": 1000}',
            ),
            (
                ["duration", "--input", "-", "--input-format", "csv"],
                "baseline_rate,bogus\n0.04,1\n",
            ),
        ]
        for args, stdin_text in cases:
            with self.subTest(args=args, stdin=stdin_text):
                res = self.runner.invoke(cli, args, input=stdin_text)
                self.assert_clean_error(res, code=1)

    def test_sheet_rejected_with_stdin_and_non_excel(self):
        res_analyze_stdin = self.runner.invoke(
            cli, ["analyze", "--input", "-", "--sheet", "Sheet1"], input=json.dumps(JSON_PAYLOAD)
        )
        self.assert_clean_error(res_analyze_stdin, code=2)
        self.assertIn("--sheet", res_analyze_stdin.output)

        res_duration_stdin = self.runner.invoke(
            cli, ["duration", "--input", "-", "--sheet", "Sheet1"], input=DURATION_CSV
        )
        self.assert_clean_error(res_duration_stdin, code=2)
        self.assertIn("--sheet", res_duration_stdin.output)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "in.csv"
            csv_path.write_text(CSV_AGGREGATED, encoding="utf-8")
            res_csv_sheet = self.runner.invoke(
                cli, ["analyze", "--input", str(csv_path), "--sheet", "Sheet1"]
            )
        self.assert_clean_error(res_csv_sheet, code=2)
        self.assertIn("--sheet", res_csv_sheet.output)

        res_duration_no_input = self.runner.invoke(cli, ["duration", "--sheet", "Sheet1"])
        self.assert_clean_error(res_duration_no_input, code=2)

        res_format_no_input = self.runner.invoke(cli, ["duration", "--input-format", "json"])
        self.assert_clean_error(res_format_no_input, code=2)

    def test_missing_file_path_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "does_not_exist.json")
            res_analyze = self.runner.invoke(cli, ["analyze", "--input", missing])
            res_duration = self.runner.invoke(cli, ["duration", "--input", missing])
        self.assertEqual(res_analyze.exit_code, 2, res_analyze.output)
        self.assertNotIn("Traceback", res_analyze.output)
        self.assertEqual(res_duration.exit_code, 2, res_duration.output)
        self.assertNotIn("Traceback", res_duration.output)

    def test_analyze_without_input_exits_promptly_when_stdin_is_held_open(self):
        import subprocess
        import sys

        proc = subprocess.Popen(
            [sys.executable, "-m", "ablift.cli", "analyze"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            self.fail("ablift analyze with no input hung on an open stdin pipe")
        finally:
            assert proc.stdin is not None
            proc.stdin.close()
        assert proc.stderr is not None
        stderr = proc.stderr.read()
        proc.stdout and proc.stdout.close()
        proc.stderr.close()
        self.assertEqual(code, 2, stderr)
        self.assertIn("Missing input", stderr)


if __name__ == "__main__":
    unittest.main()

"""`ablift srm`: the standalone sample ratio mismatch check from visitor counts."""

import json
import tempfile
import unittest
from pathlib import Path

from click.testing import CliRunner
from scipy.stats import chisquare

from ablift.cli import cli

# (visitors, expected weights or None for an equal split)
CASES = [
    ([50000, 48500], None),
    ([1000, 1000], None),
    ([90400, 9600], [90, 10]),
    ([800, 105, 95], [0.8, 0.1, 0.1]),
    ([10000, 10100, 9800, 10050], None),
    ([5000, 5600, 4900], [1, 1, 1]),
]


def _fmt(values) -> str:
    return ",".join(str(v) for v in values)


class SrmCommandTests(unittest.TestCase):
    def setUp(self):
        self.runner = CliRunner()

    def run_srm(self, *args, **kwargs):
        return self.runner.invoke(cli, ["srm", *[str(a) for a in args]], **kwargs)

    def srm_json(self, *args, **kwargs) -> dict:
        res = self.run_srm(*args, **kwargs)
        self.assertEqual(res.exit_code, 0, res.output)
        return json.loads(res.stdout)

    def assert_usage_error(self, res, *fragments: str, code: int = 2):
        self.assertEqual(res.exit_code, code, res.output)
        self.assertIn("Error", res.output)
        self.assertNotIn("Traceback", res.output)
        for fragment in fragments:
            self.assertIn(fragment, res.output)

    def test_p_values_match_scipy_chisquare(self):
        for visitors, weights in CASES:
            with self.subTest(visitors=visitors, weights=weights):
                args = ["--visitors", _fmt(visitors)]
                if weights is not None:
                    args += ["--expected-split", _fmt(weights)]
                out = self.srm_json(*args)
                total = sum(visitors)
                w = weights or [1] * len(visitors)
                f_exp = [total * x / sum(w) for x in w]
                ref = chisquare(visitors, f_exp=f_exp)
                self.assertAlmostEqual(out["p_value"], float(ref.pvalue), delta=1e-12)
                self.assertEqual(out["passed"], float(ref.pvalue) >= 0.001)
                self.assertEqual(out["observed"], visitors)
                for got, want in zip(out["expected"], f_exp, strict=True):
                    self.assertAlmostEqual(got, want, places=6)

    def test_matches_the_srm_block_of_analyze(self):
        for visitors, weights in CASES:
            with self.subTest(visitors=visitors, weights=weights):
                rows = "\n".join(f"arm{i},{n},{n // 20}" for i, n in enumerate(visitors, 1))
                split = [] if weights is None else ["--expected-split", _fmt(weights)]
                analyzed = self.runner.invoke(
                    cli,
                    ["analyze", "-", "--method", "fixed", "--no-config", *split],
                    input=f"variant,visitors,conversions\n{rows}\n",
                )
                self.assertEqual(analyzed.exit_code, 0, analyzed.output)
                srm_block = json.loads(analyzed.stdout)["srm"]
                out = self.srm_json("--visitors", _fmt(visitors), *split)
                self.assertEqual(out.pop("schema_version"), "1")
                self.assertEqual(out, srm_block)

    def test_named_counts_and_name_weight_split(self):
        named = self.srm_json("--visitors", "control=90400,treatment=9600")
        plain = self.srm_json("--visitors", "90400,9600")
        self.assertEqual(named, plain)
        by_name = self.srm_json(
            "--visitors",
            "control=90400,treatment=9600",
            "--expected-split",
            "treatment=10,control=90",
        )
        by_position = self.srm_json("--visitors", "90400,9600", "--expected-split", "90,10")
        self.assertEqual(by_name, by_position)
        self.assertEqual(by_name["expected_proportions"], [0.9, 0.1])

    def test_json_input_from_stdin_and_file(self):
        flags = self.srm_json(
            "--visitors", "control=90400,treatment=9600", "--expected-split", "90,10"
        )
        piped = self.srm_json(
            "--input",
            "-",
            input='{"visitors": {"control": 90400, "treatment": 9600}, "expected_split": [90, 10]}',
        )
        self.assertEqual(piped, flags)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "counts.json"
            src.write_text('{"visitors": [90400, 9600]}', encoding="utf-8")
            from_file = self.srm_json("--input", src, "--expected-split", "90,10")
            out = Path(tmp) / "out" / "srm.json"
            written = self.run_srm("--input", src, "--expected-split", "90,10", "--output", out)
            self.assertEqual(written.exit_code, 0, written.output)
            self.assertEqual(written.stdout, "")
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), from_file)
        self.assertEqual(from_file, flags)

    def test_expected_split_flag_overrides_the_input_files_split(self):
        payload = '{"visitors": [90000, 10000], "expected_split": [50, 50]}'
        overridden = self.srm_json("--input", "-", "--expected-split", "90,10", input=payload)
        by_flags = self.srm_json("--visitors", "90000,10000", "--expected-split", "90,10")
        self.assertEqual(overridden, by_flags)
        self.assertTrue(overridden["passed"])
        self.assertFalse(self.srm_json("--input", "-", input=payload)["passed"])

    def test_bad_flag_values_exit_2(self):
        cases = {
            "50000": "at least 2 arms",
            "50000,": "empty entry",
            "50000,1.5": "'1.5'",
            "50000,abc": "'abc'",
            "50000,-5": "'-5'",
            "0,0": "every count is 0",
            "a=1,2": "cannot mix",
            "a=1,a=2": "Duplicate arm name",
        }
        for visitors, fragment in cases.items():
            with self.subTest(visitors=visitors):
                self.assert_usage_error(self.run_srm("--visitors", visitors), fragment)
        self.assert_usage_error(
            self.run_srm("--visitors", "100,100,100", "--expected-split", "90,10"), "length"
        )
        self.assert_usage_error(
            self.run_srm("--visitors", "100,100", "--expected-split", "a=1,b=1"), "named visitor"
        )
        self.assert_usage_error(
            self.run_srm("--visitors", "a=1,b=2", "--expected-split", "a=1,c=1"), "c"
        )
        self.assert_usage_error(self.run_srm("--visitors", "1,2", "--expected-split", "0,1"))
        self.assert_usage_error(self.run_srm(), "exactly one of --visitors or --input")
        self.assert_usage_error(
            self.run_srm("--visitors", "1,2", "--input", "-", input='{"visitors": [1, 2]}'),
            "exactly one",
        )

    def test_bad_json_input_exits_1(self):
        cases = {
            "": "empty",
            "not json": "Could not read stdin",
            "[1, 2]": "must be an object",
            '{"visitors": [1]}': "at least 2 arms",
            '{"visitors": [1, 2.5]}': "2.5",
            '{"visitors": [1, true]}': "True",
            '{"visitors": [1, -2]}': "-2",
            '{"visitors": "1,2"}': "'visitors' must be",
            '{"visitors": [1, 2], "split": [1, 1]}': "Unknown SRM field(s): split",
            '{"visitors": [1, 2], "expected_split": [1, 1, 1]}': "length",
        }
        for raw, fragment in cases.items():
            with self.subTest(raw=raw):
                self.assert_usage_error(self.run_srm("--input", "-", input=raw), fragment, code=1)


if __name__ == "__main__":
    unittest.main()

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

    def test_bad_flag_values_exit_1_and_invocation_errors_exit_2(self):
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
                self.assert_usage_error(self.run_srm("--visitors", visitors), fragment, code=1)
        self.assert_usage_error(
            self.run_srm("--visitors", "100,100,100", "--expected-split", "90,10"),
            "length",
            code=1,
        )
        self.assert_usage_error(
            self.run_srm("--visitors", "100,100", "--expected-split", "a=1,b=1"),
            "named visitor",
            code=1,
        )
        self.assert_usage_error(
            self.run_srm("--visitors", "a=1,b=2", "--expected-split", "a=1,c=1"), "c", code=1
        )
        self.assert_usage_error(
            self.run_srm("--visitors", "1,2", "--expected-split", "0,1"), code=1
        )
        self.assert_usage_error(self.run_srm(), "exactly one of --visitors or INPUT", code=2)
        self.assert_usage_error(
            self.run_srm("--visitors", "1,2", "--input", "-", input='{"visitors": [1, 2]}'),
            "exactly one",
            code=2,
        )

    def test_positional_input_reads_stdin_and_files(self):
        payload = {"visitors": [50000, 48500]}
        expected = self.srm_json("--visitors", "50000,48500")
        self.assertEqual(self.srm_json("-", input=json.dumps(payload)), expected)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "visits.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(self.srm_json(path), expected)
            self.assertEqual(self.srm_json("--input", path), expected)
            self.assert_usage_error(
                self.run_srm(path, "--visitors", "1,2"), "exactly one of --visitors or INPUT"
            )
            self.assert_usage_error(self.run_srm(path, "--input", path), "not both")

    def test_bad_json_input_exits_1(self):
        cases = {
            "": "empty",
            "not json": "Could not read stdin",
            "[1, 2]": "must be an object",
            '{"visitors": [1]}': "at least 2 arms",
            '{"visitors": [1, -2]}': "-2",
            '{"visitors": [1, 2], "expected_split": [1, 1, 1]}': "length",
        }
        for raw, fragment in cases.items():
            with self.subTest(raw=raw):
                self.assert_usage_error(self.run_srm("--input", "-", input=raw), fragment, code=1)


if __name__ == "__main__":
    unittest.main()

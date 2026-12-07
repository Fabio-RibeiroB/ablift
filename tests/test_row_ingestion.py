"""Columnar row-level ingestion: parity with csv.DictReader and float(), and speed at scale."""

import csv
import io
import random
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from ablift.connectors import (
    build_payload_from_rows,
    detect_input_shape,
    read_csv_text,
    read_table,
)
from ablift.table import Numbers, Table, read_plain_csv


def dict_reader_rows(text: str) -> list[dict]:
    """What read_csv_text returned when it built one csv.DictReader dict per row."""
    cleaned = text.lstrip("﻿")
    rows = csv.DictReader(io.StringIO(cleaned, newline=""))
    return [r for r in rows if not all(v is None or str(v).strip() == "" for v in r.values())]


def random_plain_csv(rng: random.Random, n_rows: int) -> str:
    def decimal() -> str:
        return rng.choice(
            ["0", "1", "-0", "-0.0", ".5", "5.", "007", "12.75", "-3.25", "", "100", "0.10"]
        )

    lines = ["variant,outcome,pre,is_control"]
    for _ in range(n_rows):
        name = rng.choice(["control", "treatment", " control ", "", "variant_with_long_name"])
        lines.append(f"{name},{decimal()},{decimal()},{rng.choice(['true', 'false', ''])}")
    return "\n".join(lines) + rng.choice(["", "\n", "\n\n"])


class PlainCsvMatchesDictReader(unittest.TestCase):
    def test_random_quote_free_tables(self):
        rng = random.Random(0)
        for _ in range(200):
            text = random_plain_csv(rng, rng.choice([1, 3, 20, 200]))
            with self.subTest(text=text[:80]):
                plain = read_plain_csv(text.encode())
                self.assertIsNotNone(plain)  # parsed without csv.reader
                self.assertEqual(plain, dict_reader_rows(text))
                self.assertEqual(read_csv_text(text), dict_reader_rows(text))
                self.assertEqual(read_csv_text(text.replace("\n", "\r\n")), dict_reader_rows(text))

    def test_inputs_the_fast_reader_hands_to_csv_reader(self):
        texts = [
            'variant,outcome\na,"1"\na,"2,5"\n',  # quoted cells
            "variant,outcome\r\na,1\ra,2\r\n",  # lone carriage return
            "variant,outcome\na,1\n\na,2\n",  # blank line between rows
            "﻿variant,outcome\na,1\na,2\n",  # byte-order mark
            "",
            "variant,outcome\n",
        ]
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(read_csv_text(text), dict_reader_rows(text))

    def test_inputs_a_positional_read_rejects(self):
        texts = [
            "variant,outcome\na,1,9\na,2\n",  # surplus cell
            "variant,outcome\na\na,2\n",  # missing cell
            "variant,variant\na,1\na,2\n",  # repeated header
            "\nvariant,outcome\na,1\n",  # blank header line
        ]
        for text in texts:
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_csv_text(text)

    def test_plain_decimals_parse_to_the_floats_float_gives(self):
        cells = ["0", "-0", "-0.0", ".5", "-.5", "5.", "007", "0.1", "12.75", "999999999999999"]
        cells += [f"{random.Random(i).uniform(-1e6, 1e6):.{i % 7}f}" for i in range(500)]
        text = "variant,x\n" + "".join(f"v,{cell}\n" for cell in cells)
        table = read_plain_csv(text.encode())
        assert isinstance(table, Table)
        column = table.columns["x"]
        self.assertIsInstance(column, Numbers)
        values = column.finite_floats(np.arange(len(cells)))
        assert values is not None
        # repr tells -0.0 from 0.0.
        self.assertEqual([repr(v) for v in values.tolist()], [repr(float(c)) for c in cells])

    def test_cells_outside_the_plain_decimal_form_keep_their_text(self):
        cells = ["+1", "1e3", " 4", "1_000", "nan", "inf", "-", ".", "1.2.3", "1234567890123456"]
        text = "variant,x\n" + "".join(f"v,{cell}\n" for cell in cells)
        self.assertEqual(read_csv_text(text), dict_reader_rows(text))


class SameResultsAsPerRowReading(unittest.TestCase):
    def test_quoted_and_plain_input_give_identical_payloads(self):
        rng = np.random.default_rng(1)
        lines = ["variant,revenue,pre_revenue"]
        for i in range(3000):
            rev = round(float(rng.exponential(10)) * (rng.random() < 0.3), 2)
            lines.append(f"{'ab'[i % 2]},{rev},{round(float(rng.exponential(5)), 2)}")
        plain = "\n".join(lines) + "\n"
        quoted = plain.replace("a,", '"a",', 1)  # forces the csv.reader path
        for defaults in (
            {"covariate_column": "pre_revenue"},
            {"covariate_column": "3", "winsorize": 0.95, "method": "fixed"},
        ):
            with self.subTest(defaults=defaults):
                self.assertEqual(
                    build_payload_from_rows(read_csv_text(plain), dict(defaults)),
                    build_payload_from_rows(read_csv_text(quoted), dict(defaults)),
                )

    def test_first_bad_value_is_reported_in_variant_order(self):
        # Variants are checked in order of first appearance, so "a"'s bad cell wins.
        text = "variant,revenue\na,1.5\nb,oops\na,bad\nb,2\n"
        with self.assertRaisesRegex(ValueError, "got 'bad'"):
            build_payload_from_rows(read_csv_text(text))

    def test_ratio_sums_add_rows_in_order(self):
        # Large and small values make pairwise and sequential sums differ.
        nums = [1e16, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1e16, 3.0]
        rows = [{"v": "a", "num": n, "den": 1.0} for n in nums]
        rows += [{"v": "b", "num": 1.0, "den": 1.0}] * 2
        payload = build_payload_from_rows(rows, {"primary_metric": "ratio"})
        total = 0.0
        for n in nums:
            total += n
        self.assertEqual(payload["variants"][0]["numerator_sum"], total)

    def test_typed_cells_keep_negative_zero(self):
        rows = [{"a": 0.0, "b": True}, {"a": -0.0, "b": 1}, {"a": -0.0, "b": 1.0}]
        self.assertEqual(repr(list(Table.from_rows(rows))), repr(rows))

    def test_invalid_utf8_error_names_the_same_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            path.write_bytes(b"a,b\n" + b"x,1\n" * 5000 + b"\xff,1\n")
            with (
                path.open(encoding="utf-8-sig", newline="") as f,
                self.assertRaises(UnicodeDecodeError) as expected,
            ):
                list(csv.DictReader(f))
            with self.assertRaises(UnicodeDecodeError) as actual:
                read_table(str(path))
            self.assertEqual(str(actual.exception), str(expected.exception))


class LargeInputErrorPath(unittest.TestCase):
    def test_repeated_names_with_too_many_columns_fail_fast(self):
        # Listing the repeated names used names.count() per name: O(n^2), about a minute at
        # 40k rows, so roughly 25 minutes at 200k. The fixed path takes about 1 s; 60 s keeps a
        # 25x margin against the quadratic bug without flaking on a loaded machine (9.6 s seen
        # under `pytest -n auto`).
        n = 200_000
        rows = [{"name": f"v{i % (n // 2)}", "a": "1", "b": "2", "c": "3"} for i in range(n)]
        start = time.perf_counter()
        with self.assertRaisesRegex(ValueError, "appear in more than one row"):
            detect_input_shape(rows)
        self.assertLess(time.perf_counter() - start, 60.0)


if __name__ == "__main__":
    unittest.main()


def test_overflowing_ratio_sums_fail_validation_without_numpy_warnings(tmp_path):
    # Regression: numpy squares warned on stderr where Python floats overflowed silently.
    import subprocess
    import sys

    path = tmp_path / "r.csv"
    path.write_text("variant,num,den\nA,1e200,1e200\nA,2,1\nB,3,2\nB,4,3\n")
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "ablift.cli",
            "analyze",
            str(path),
            "--no-config",
            "--primary-metric",
            "ratio",
            "--method",
            "fixed",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 1
    assert "RuntimeWarning" not in res.stderr
    assert "numerator_sum_squares must be a finite number" in res.stderr

"""Columnar row-level ingestion: parity with csv.DictReader and float()."""

import csv
import io
import random
import subprocess
import sys
import tracemalloc
import unittest
from unittest.mock import patch

import numpy as np

from ablift import table as table_module
from ablift.connectors import (
    build_payload_from_rows,
    detect_input_shape,
    read_csv_text,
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

    def test_one_long_cell_costs_memory_in_proportion_to_the_input(self):
        # Fixed-width factoring once padded every row to the longest cell (issue #405).
        text = "variant,x\n" + "A,1\n" * 999 + "B" * 80_000 + ",0\n" + "A,2\n"
        tracemalloc.start()
        try:
            table = read_plain_csv(text.encode())
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertIsNotNone(table)
        self.assertEqual(table, dict_reader_rows(text))
        self.assertLess(peak, 20 * len(text))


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


def test_overflowing_ratio_sums_fail_validation_without_numpy_warnings(tmp_path):
    # Regression: numpy squares warned on stderr where Python floats overflowed silently.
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


class LargeInputErrorPath(unittest.TestCase):
    def test_listing_repeated_names_compares_each_name_a_bounded_number_of_times(self):
        # Listing the repeated names used names.count() per name: O(n^2), about 25 minutes at
        # 200k rows. Names that count their comparisons catch that without a timer: a linear
        # pass hashes each name, while a per-name scan compares every pair.
        comparisons = 0

        class CountingName(str):
            __hash__ = str.__hash__

            def __eq__(self, other):
                nonlocal comparisons
                comparisons += 1
                return str.__eq__(self, other)

        real_variant_name = table_module.variant_name
        n = 2_000
        rows = [{"name": f"v{i % (n // 2)}", "a": "1", "b": "2", "c": "3"} for i in range(n)]
        counting = patch.object(
            table_module, "variant_name", lambda v: CountingName(real_variant_name(v))
        )
        with counting, self.assertRaisesRegex(ValueError, "appear in more than one row"):
            detect_input_shape(rows)
        self.assertLess(comparisons, n)


if __name__ == "__main__":
    unittest.main()

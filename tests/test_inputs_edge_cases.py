"""Edge-case tests for CSV/XLSX parsing and payload building in ablift.connectors."""

import datetime
import tempfile
import unittest
import zipfile
from pathlib import Path

from openpyxl import Workbook

from ablift.connectors import (
    UsageOptionError,
    build_duration_request_from_rows,
    build_payload_from_rows,
    read_table,
)
from ablift.engine import analyze, parse_payload


def agg(name, visitors, conversions, **extra):
    return {"name": name, "visitors": visitors, "conversions": conversions, **extra}


def by_name(payload):
    return {v["name"]: v for v in payload["variants"]}


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write_csv(self, text, name="in.csv", encoding="utf-8"):
        path = self.dir / name
        path.write_text(text, encoding=encoding, newline="")
        return str(path)

    def write_xlsx(self, sheets, name="in.xlsx", active=None):
        wb = Workbook()
        wb.remove(wb.active)
        for title, rows in sheets.items():
            ws = wb.create_sheet(title)
            for row in rows:
                ws.append(row)
        if active is not None:
            wb.active = wb.sheetnames.index(active)
        path = self.dir / name
        wb.save(path)
        return str(path)


class ReadTableCsv(TempDirCase):
    def test_header_only_csv_is_empty_and_rejected_downstream(self):
        rows = read_table(self.write_csv("variant,visitors,conversions\n"))
        self.assertEqual(rows, [])
        with self.assertRaisesRegex(ValueError, "empty"):
            build_payload_from_rows(rows)

    def test_bom_header_still_builds_correct_variants(self):
        path = self.write_csv(
            "variant,visitors,conversions\ncontrol,1000,40\nv1,1000,50\n", encoding="utf-8-sig"
        )
        payload = build_payload_from_rows(read_table(path))
        self.assertEqual([v["name"] for v in payload["variants"]], ["control", "v1"])
        self.assertTrue(payload["variants"][0]["is_control"])
        self.assertEqual(payload["variants"][1]["conversions"], 50)


class ReadTableXlsx(TempDirCase):
    def test_several_sheets_with_data_need_a_sheet_name(self):
        # Regression (was a bug): read_table read the sheet active at save, so the result
        # depended on which tab the file's author last had open.
        path = self.write_xlsx(
            {"first": [["a", "b"], [1, 2]], "second": [["x", "y"], [3, 4]]}, active="second"
        )
        with self.assertRaisesRegex(ValueError, "first, second"):
            read_table(path)

    def test_the_only_sheet_with_data_is_read(self):
        path = self.write_xlsx({"notes": [], "data": [["x", "y"], [3, 4]]}, active="notes")
        self.assertEqual(read_table(path), [{"x": 3, "y": 4}])

    def test_a_sheet_of_blank_text_has_no_data(self):
        path = self.write_xlsx({"notes": [["  ", "\t"]], "data": [["x", "y"], [3, 4]]})
        self.assertEqual(read_table(path), [{"x": 3, "y": 4}])

    def test_named_sheet(self):
        path = self.write_xlsx({"first": [["a", "b"], [1, 2]], "second": [["x", "y"], [3, 4]]})
        self.assertEqual(read_table(path, sheet="second"), [{"x": 3, "y": 4}])
        self.assertEqual(read_table(path, sheet="first"), [{"a": 1, "b": 2}])

    def test_unknown_sheet_raises_clean_value_error(self):
        # Regression (was a bug): connectors.py read_table does wb[sheet] and leaks a raw KeyError
        # ("Worksheet nope does not exist.") instead of a ValueError listing the sheets.
        path = self.write_xlsx({"first": [["a"], [1]]})
        with self.assertRaises(ValueError):
            read_table(path, sheet="nope")

    def test_trailing_none_rows_are_ignored_downstream(self):
        # Regression (was a bug): Excel sheets often carry trailing formatted-but-empty rows. read_table keeps
        # them as all-None dicts and build_payload_from_rows then fails with
        # "Missing required integer field 'visitors'" instead of skipping them.
        path = self.write_xlsx(
            {
                "Sheet": [
                    ["variant", "visitors", "conversions"],
                    ["c", 10, 1],
                    ["v", 10, 2],
                    [None, None, None],
                    [None, None, None],
                ]
            }
        )
        payload = build_payload_from_rows(read_table(path))
        self.assertEqual([v["name"] for v in payload["variants"]], ["c", "v"])


class XlsxCellKinds(TempDirCase):
    """Formulas, dates and merged headers as openpyxl hands them to the connector."""

    def _with_cached_values(self, path: str, cached: dict[str, str]) -> str:
        # openpyxl writes formulas with an empty cached value; Excel stores the last result.
        # Patch the cached results in, as a workbook saved by Excel would carry them.
        src = Path(path)
        out = src.with_name("cached_" + src.name)
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(out, "w") as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "xl/worksheets/sheet1.xml":
                    xml = data.decode()
                    for formula, value in cached.items():
                        xml = xml.replace(
                            f"<f>{formula}</f><v />", f"<f>{formula}</f><v>{value}</v>"
                        )
                    data = xml.encode()
                zout.writestr(item, data)
        return str(out)

    def formula_sheet(self) -> str:
        return self.write_xlsx(
            {
                "Sheet1": [
                    ["variant", "visitors", "conversions"],
                    ["c", 1000, "=B2*0.04"],
                    ["v", 1000, "=40+5"],
                ]
            }
        )

    def test_formula_cells_read_their_cached_result(self):
        path = self._with_cached_values(self.formula_sheet(), {"B2*0.04": "40", "40+5": "45"})
        payload = build_payload_from_rows(read_table(path))
        self.assertEqual(by_name(payload)["c"]["conversions"], 40)
        self.assertEqual(by_name(payload)["v"]["conversions"], 45)

    def test_formula_without_cached_result_is_a_clean_error(self):
        # A script-written workbook never recalculated: the value is unknown, not zero.
        rows = read_table(self.formula_sheet())
        self.assertIsNone(rows[0]["conversions"])
        with self.assertRaisesRegex(ValueError, "conversions"):
            build_payload_from_rows(rows)

    def test_date_in_count_column_is_rejected(self):
        path = self.write_xlsx(
            {
                "Sheet": [
                    ["variant", "visitors", "conversions"],
                    ["c", datetime.datetime(2024, 1, 1), 40],
                    ["v", 1000, 50],
                ]
            }
        )
        with self.assertRaisesRegex(ValueError, "'visitors' must be numeric"):
            build_payload_from_rows(read_table(path))

    def test_huge_counts_survive_parsing_and_analysis(self):
        path = self.write_xlsx(
            {
                "Sheet": [
                    ["variant", "visitors", "conversions"],
                    ["c", 10**12, 4 * 10**10],
                    ["v", 10**12, 4 * 10**10 + 10**7],
                ]
            }
        )
        payload = build_payload_from_rows(read_table(path))
        self.assertEqual(by_name(payload)["c"]["visitors"], 10**12)
        for method in ("fixed", "sequential", "bayesian"):
            with self.subTest(method=method):
                res = analyze(parse_payload({**payload, "method": method}))
                comp = res.comparisons[0]
                self.assertAlmostEqual(comp.absolute_lift, 1e-5, places=15)
                self.assertTrue(res.srm.passed)


class AggregatedInput(unittest.TestCase):
    def test_control_column_truthy_spellings(self):
        for yes, no in (("yes", "no"), ("TRUE", "FALSE"), ("1", "0"), ("Y", "N"), (True, False)):
            with self.subTest(yes=yes):
                rows = [
                    agg("a", "100", "5", is_control=no),
                    agg("b", "100", "6", is_control=yes),
                ]
                payload = build_payload_from_rows(rows)
                self.assertEqual(
                    [v["is_control"] for v in payload["variants"]], [False, True], (yes, no)
                )
                self.assertEqual(
                    payload["input_interpretation"]["column_roles"]["is_control"], "is_control"
                )

    def test_no_control_column_first_row_is_control(self):
        payload = build_payload_from_rows(
            [agg("x", "10", "1"), agg("y", "10", "2"), agg("z", "10", "3")]
        )
        self.assertEqual([v["is_control"] for v in payload["variants"]], [True, False, False])
        self.assertNotIn("is_control", payload["input_interpretation"]["column_roles"])

    def test_two_controls_rejected_at_analysis_time(self):
        rows = [
            agg("a", "100", "1", c="yes"),
            agg("b", "100", "1", c="yes"),
            agg("c", "100", "1", c="no"),
        ]
        payload = build_payload_from_rows(rows)
        self.assertEqual(sum(v["is_control"] for v in payload["variants"]), 2)
        with self.assertRaisesRegex(ValueError, "Exactly one variant"):
            analyze(parse_payload(payload))

    def test_non_numeric_visitors_message_names_the_column(self):
        # Regression (was a bug): connectors.py _to_int: int(float("lots")) leaks Python's
        # "could not convert string to float: 'lots'" with no column or row context
        # (the missing-value branch does name the column).
        with self.assertRaisesRegex(ValueError, "visitors"):
            build_payload_from_rows([agg("a", "lots", "1"), agg("b", "10", "1")])

    def test_thousands_separator_is_rejected_not_misparsed(self):
        with self.assertRaises(ValueError):
            build_payload_from_rows([agg("a", "1,000", "1"), agg("b", "1000", "1")])

    def test_missing_visitors_or_conversions(self):
        with self.assertRaisesRegex(ValueError, "Row 2 has a blank 'conversions' cell"):
            build_payload_from_rows([agg("a", "10", ""), agg("b", "10", "1")])
        with self.assertRaisesRegex(ValueError, "Row 2 has a blank 'visitors' cell"):
            build_payload_from_rows([agg("a", None, "1"), agg("b", "10", "1")])

    def test_fractional_conversions_looks_like_revenue(self):
        with self.assertRaisesRegex(ValueError, "'12.5', but conversions are whole counts"):
            build_payload_from_rows([agg("a", "100", "12.5"), agg("b", "100", "13.5")])

    def test_conversions_above_visitors_flagged_at_build_time(self):
        with self.assertRaisesRegex(ValueError, "conversions cannot exceed visitors"):
            build_payload_from_rows([agg("a", "100", "500"), agg("b", "100", "5")])

    def test_all_false_control_column_is_not_misdetected_silently(self):
        # A control column with only "no" values is not recognised (it needs at least one
        # true and one false), so it is mistaken for a metric column and the user gets an
        # error instead of a silent mis-analysis.
        rows = [agg("a", "10", "1", c="no"), agg("b", "10", "1", c="no")]
        with self.assertRaises(ValueError):
            build_payload_from_rows(rows)

    def test_end_to_end_realistic_aggregated_table(self):
        rows = [
            agg("control", "200000", "8000"),
            agg("one_page", "200000", "8100"),
            agg("express_pay", "200000", "8800"),
        ]
        payload = build_payload_from_rows(
            rows, {"method": "sequential", "decision_policy": {"enabled": True}}
        )
        res = analyze(parse_payload(payload))
        assert res.recommendation is not None
        self.assertEqual(res.recommendation.action, "ship_express_pay")


class RowLevelInput(unittest.TestCase):
    @staticmethod
    def rows(*pairs):
        return [{"variant": a, "outcome": b} for a, b in pairs]

    def test_blank_outcome_cells_are_skipped(self):
        payload = build_payload_from_rows(
            self.rows(("c", "1"), ("c", ""), ("c", "0"), ("v", "1"), ("v", None), ("v", "1"))
        )
        v = by_name(payload)
        self.assertEqual((v["c"]["visitors"], v["c"]["conversions"]), (2, 1))
        self.assertEqual((v["v"]["visitors"], v["v"]["conversions"]), (2, 2))
        self.assertEqual(payload["input_interpretation"]["blank_outcomes"], {"c": 1, "v": 1})

    def test_blank_revenue_cells_are_dropped_from_visitors(self):
        payload = build_payload_from_rows(
            self.rows(("c", "0"), ("c", "12.5"), ("c", "0"), ("v", "0"), ("v", "3"), ("v", ""))
        )
        v = by_name(payload)
        self.assertEqual(payload["primary_metric"], "arpu")
        self.assertEqual(v["c"]["visitors"], 3)
        self.assertEqual(v["v"]["visitors"], 2)
        self.assertEqual(v["c"]["conversions"], 1)
        self.assertAlmostEqual(v["c"]["revenue_sum"], 12.5)
        self.assertAlmostEqual(v["c"]["revenue_sum_squares"], 156.25)

    def test_boolean_string_outcomes(self):
        payload = build_payload_from_rows(
            self.rows(
                ("c", "true"),
                ("c", "FALSE"),
                ("c", "False"),
                ("v", "True"),
                ("v", "yes"),
                ("v", "no"),
            )  # fmt: skip
        )
        v = by_name(payload)
        self.assertEqual(payload["primary_metric"], "conversion_rate")
        self.assertEqual(v["c"]["conversions"], 1)
        self.assertEqual(v["v"]["conversions"], 2)

    def test_override_conversion_on_continuous_outcomes_errors(self):
        with self.assertRaisesRegex(UsageOptionError, "continuous; conversion_rate needs 0/1"):
            build_payload_from_rows(
                self.rows(("c", "1.5"), ("c", "0"), ("v", "7")),
                {"primary_metric": "conversion_rate"},
            )

    def test_whitespace_in_variant_names_merges_groups(self):
        payload = build_payload_from_rows(
            self.rows((" c", "1"), ("c ", "0"), ("v", "1"), ("v", "0"))
        )
        self.assertEqual([v["name"] for v in payload["variants"]], ["c", "v"])
        self.assertEqual(by_name(payload)["c"]["visitors"], 2)

    def test_zero_one_revenue_is_treated_as_conversion(self):
        payload = build_payload_from_rows(self.rows(("c", "0"), ("c", "1"), ("v", "1"), ("v", "1")))
        self.assertEqual(payload["primary_metric"], "conversion_rate")

    def test_row_level_revenue_end_to_end(self):
        rows = [{"variant": "c", "revenue": str(x)} for x in (0, 0, 10, 20, 0, 30)]
        rows += [{"variant": "v", "revenue": str(x)} for x in (0, 15, 25, 35, 0, 45)]
        payload = build_payload_from_rows(rows, {"method": "sequential"})
        v = by_name(payload)
        self.assertEqual(v["c"]["revenue_sum"], 60.0)
        self.assertEqual(v["v"]["revenue_sum_squares"], 15**2 + 25**2 + 35**2 + 45**2)
        res = analyze(parse_payload(payload))
        self.assertEqual(res.comparisons[0].control_rate, 10.0)


class DurationRequests(unittest.TestCase):
    def test_case_insensitive_headers_and_types(self):
        out = build_duration_request_from_rows(
            [
                {
                    " Method ": " Sequential ",
                    "BASELINE_RATE": "0.04",
                    "Relative_MDE": "0.1",
                    "Daily_Traffic": "20000.0",
                    "N_VARIANTS": "3",
                    "max_days": "30",
                }
            ]
        )
        self.assertEqual(
            out,
            {
                "method": "sequential",
                "baseline_rate": 0.04,
                "relative_mde": 0.1,
                "daily_traffic": 20000,
                "n_variants": 3,
                "max_days": 30,
            },
        )
        self.assertIsInstance(out["daily_traffic"], int)

    def test_unknown_columns_error_lists_them_sorted(self):
        with self.assertRaises(ValueError) as ctx:
            build_duration_request_from_rows([{"zeta": 1, "alpha": "0.1", "beta": 2}])
        msg = str(ctx.exception)
        self.assertIn("beta, zeta", msg)
        self.assertIn("Expected any of", msg)

    def test_multiple_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "one scenario per run.*2 data rows"):
            build_duration_request_from_rows([{"alpha": "0.1"}, {"alpha": "0.9"}])


if __name__ == "__main__":
    unittest.main()

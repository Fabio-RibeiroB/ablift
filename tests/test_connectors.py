import unittest

from ablift.connectors import (
    build_duration_request_from_rows,
    build_payload_from_rows,
    read_csv_text,
)


class ConnectorTests(unittest.TestCase):
    def test_row_level_conversion(self):
        rows = [
            {"variant": "control", "converted": "1"},
            {"variant": "control", "converted": "0"},
            {"variant": "control", "converted": "1"},
            {"variant": "v1", "converted": "1"},
            {"variant": "v1", "converted": "1"},
            {"variant": "v1", "converted": "0"},
        ]
        payload = build_payload_from_rows(rows)
        self.assertEqual(payload["primary_metric"], "conversion_rate")
        variants = {v["name"]: v for v in payload["variants"]}
        self.assertTrue(variants["control"]["is_control"])
        self.assertFalse(variants["v1"]["is_control"])
        self.assertEqual(variants["control"]["visitors"], 3)
        self.assertEqual(variants["control"]["conversions"], 2)
        self.assertEqual(variants["v1"]["conversions"], 2)

    def test_row_level_arpu(self):
        rows = [
            {"variant": "control", "revenue": "10.5"},
            {"variant": "control", "revenue": "20.0"},
            {"variant": "v1", "revenue": "15.0"},
            {"variant": "v1", "revenue": "25.0"},
        ]
        payload = build_payload_from_rows(rows)
        self.assertEqual(payload["primary_metric"], "arpu")
        variants = {v["name"]: v for v in payload["variants"]}
        self.assertAlmostEqual(variants["control"]["revenue_sum"], 30.5)
        self.assertAlmostEqual(variants["control"]["revenue_sum_squares"], 10.5**2 + 20.0**2)
        self.assertTrue(variants["control"]["is_control"])

    def test_row_level_control_column(self):
        rows = [
            {"variant": "a", "converted": "1", "is_control": "false"},
            {"variant": "a", "converted": "0", "is_control": "false"},
            {"variant": "b", "converted": "1", "is_control": "true"},
            {"variant": "b", "converted": "1", "is_control": "true"},
        ]
        payload = build_payload_from_rows(rows)
        variants = {v["name"]: v for v in payload["variants"]}
        self.assertFalse(variants["a"]["is_control"])
        self.assertTrue(variants["b"]["is_control"])

    def test_aggregated_revenue_without_squares_is_rejected(self):
        rows = [
            {"variant": "control", "visitors": "1000", "revenue": "5000.50"},
            {"variant": "v1", "visitors": "1000", "revenue": "5400.00"},
        ]
        with self.assertRaisesRegex(ValueError, "revenue_sum_squares"):
            build_payload_from_rows(rows)

    def test_aggregated_arpu_two_metric_columns(self):
        rows = [
            {"v": "control", "n": "1000", "rev": "5000", "rev2": "90000"},
            {"v": "v1", "n": "1000", "rev": "5400", "rev2": "99000"},
        ]
        payload = build_payload_from_rows(rows)
        self.assertEqual(payload["primary_metric"], "arpu")
        self.assertEqual(payload["variants"][1]["revenue_sum_squares"], 99000)
        roles = payload["input_interpretation"]["column_roles"]
        self.assertEqual(roles["revenue_sum"], "rev")

    def test_aggregated_arpu_with_conversions_and_control(self):
        rows = [
            {"v": "a", "n": "1000", "orders": "50", "rev": "5000", "rev2": "90000", "ctl": "no"},
            {"v": "b", "n": "1000", "orders": "55", "rev": "5400", "rev2": "99000", "ctl": "yes"},
        ]
        payload = build_payload_from_rows(rows)
        self.assertEqual(payload["primary_metric"], "arpu")
        variants = {v["name"]: v for v in payload["variants"]}
        self.assertTrue(variants["b"]["is_control"])
        self.assertEqual(variants["a"]["conversions"], 50)

        override = build_payload_from_rows(rows, defaults={"primary_metric": "conversion_rate"})
        self.assertEqual(override["primary_metric"], "conversion_rate")

    def test_build_duration_request_from_rows(self):
        rows = [
            {
                "method": "Bayesian",
                "baseline_rate": "0.04",
                "relative_mde": "0.05",
                "daily_traffic": "50000",
                "n_variants": "3",
                "max_days": "30",
                "alpha": "",
            }
        ]
        req = build_duration_request_from_rows(rows)
        self.assertEqual(req["method"], "bayesian")
        self.assertEqual(req["n_variants"], 3)
        self.assertEqual(req["max_days"], 30)
        self.assertNotIn("alpha", req)

    def test_read_csv_text_converts_csv_error_to_value_error(self):
        import csv

        previous = csv.field_size_limit(4)
        try:
            with self.assertRaisesRegex(ValueError, "Malformed CSV"):
                read_csv_text("variant,visitors,conversions\ncontrol,1000,40\n")
        finally:
            csv.field_size_limit(previous)

    def test_build_duration_request_from_dict_rejects_unknown_and_invalid_types(self):
        from ablift.connectors import build_duration_request_from_dict

        with self.assertRaisesRegex(ValueError, "JSON object"):
            build_duration_request_from_dict([{"baseline_rate": 0.04}])

        with self.assertRaisesRegex(ValueError, "bogus"):
            build_duration_request_from_dict({"baseline_rate": 0.04, "bogus": 1})

        for bad in (
            {"baseline_rate": True},
            {"daily_traffic": False},
            {"daily_traffic": 100.5},
            {"baseline_rate": [0.04]},
            {"baseline_rate": "not_a_number"},
            {"baseline_rate": float("nan")},
            {"baseline_rate": float("inf")},
            {"method": 123},
            {"method": True},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                build_duration_request_from_dict(bad)


if __name__ == "__main__":
    unittest.main()

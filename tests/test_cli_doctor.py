import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from ablift.cli import _version_meets_minimum, run_doctor


class DoctorTests(unittest.TestCase):
    def test_doctor_has_expected_checks(self):
        result = run_doctor()
        names = {item["name"] for item in result["checks"]}
        self.assertIn("python_version", names)
        self.assertIn("dependency_click", names)
        self.assertIn("dependency_numpy", names)
        self.assertIn("dependency_openpyxl", names)
        self.assertTrue(result["ok"])

    def test_version_meets_minimum(self):
        self.assertTrue(_version_meets_minimum("1.22", ">=1.22"))
        self.assertTrue(_version_meets_minimum("1.22.0", ">=1.22"))
        self.assertTrue(_version_meets_minimum("2.4.3", ">=1.22"))
        self.assertTrue(_version_meets_minimum("3.1.0.post1", ">=3.1.0"))
        self.assertFalse(_version_meets_minimum("1.21.9", ">=1.22"))
        self.assertFalse(_version_meets_minimum("3.0.10", ">=3.1.0"))
        self.assertFalse(_version_meets_minimum("1.22.0a1", ">=1.22"))
        self.assertFalse(_version_meets_minimum("3.1.0rc1", ">=3.1.0"))
        self.assertFalse(_version_meets_minimum("not-a-version", ">=1.0"))

    def test_doctor_fails_when_dependency_is_below_minimum(self):
        fake_versions = {"click": "8.1.7", "numpy": "1.21.5", "openpyxl": "3.1.5"}
        with patch("importlib.metadata.version", side_effect=fake_versions.__getitem__):
            result = run_doctor()
        self.assertFalse(result["ok"])
        by_name = {c["name"]: c for c in result["checks"]}
        self.assertFalse(by_name["dependency_numpy"]["passed"])
        self.assertFalse(by_name["dependency_click"]["passed"])
        self.assertTrue(by_name["dependency_openpyxl"]["passed"])

    def test_doctor_floors_match_pyproject(self):
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
        checked = [
            c["name"].removeprefix("dependency_") + c["required"]
            for c in run_doctor()["checks"][1:]
        ]
        self.assertEqual(checked, declared)


if __name__ == "__main__":
    unittest.main()

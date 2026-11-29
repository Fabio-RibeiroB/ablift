"""Startup guard: light commands must not import heavy dependencies.

numpy and openpyxl together cost about 0.2 s per call, which dominates agent loops that
call ``ablift --help`` or ``ablift schema`` many times.
"""

import subprocess
import sys

import pytest

HEAVY = ("numpy", "openpyxl", "importlib.metadata")


def _loaded_after(code: str) -> set[str]:
    probe = f"{code}\nimport sys\nprint(' '.join(sorted(sys.modules)))"
    out = subprocess.run(
        [sys.executable, "-c", probe], check=True, capture_output=True, text=True
    ).stdout
    return set(out.split())


@pytest.mark.parametrize("module", HEAVY)
def test_importing_the_cli_skips_heavy_modules(module):
    assert module not in _loaded_after("import ablift.cli")


def test_xlsx_support_loads_openpyxl_only_when_reading_a_workbook():
    loaded = _loaded_after("import ablift.connectors")
    assert "openpyxl" not in loaded

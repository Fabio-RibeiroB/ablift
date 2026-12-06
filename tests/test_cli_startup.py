"""Startup guard: light commands must not import heavy dependencies.

numpy and openpyxl together cost about 0.2 s per call, which dominates agent loops that
call ``ablift --help`` or ``ablift schema`` many times.
"""

import json
import os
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


THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _blas_threads_seen(**user: str) -> dict[str, str | None]:
    """The thread settings NumPy's BLAS reads when the CLI imports it, given the user's env."""
    env = {k: v for k, v in os.environ.items() if k not in THREAD_VARIABLES} | user
    probe = (
        "import json, os, ablift.cli, numpy\n"
        f"print(json.dumps({{k: os.environ.get(k) for k in {THREAD_VARIABLES!r}}}))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], check=True, capture_output=True, text=True, env=env
    ).stdout
    return json.loads(out)


def test_the_cli_runs_blas_on_one_thread_by_default():
    # A threaded BLAS spins every core on ablift's small matrices for no speedup (issue #260).
    assert _blas_threads_seen() == dict.fromkeys(THREAD_VARIABLES, "1")


@pytest.mark.parametrize("name", THREAD_VARIABLES)
def test_a_thread_count_the_user_set_wins(name):
    seen = _blas_threads_seen(**{name: "8"})
    assert seen == {k: "8" if k == name else None for k in THREAD_VARIABLES}

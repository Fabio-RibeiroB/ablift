"""Startup guard: light commands must not import heavy dependencies.

numpy and openpyxl together cost about 0.2 s per call, which dominates agent loops that
call ``ablift --help`` or ``ablift schema`` many times.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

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


EXAMPLES = Path(__file__).parents[1] / "examples"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _blas_threads_at_numpy_import(*args: str, **user: str) -> dict[str, str | None]:
    """The thread settings NumPy's BLAS reads when ``ablift ARGS`` loads it."""
    env = {k: v for k, v in os.environ.items() if k not in THREAD_VARIABLES} | user
    probe = f"""
import json, os, sys
from ablift.cli import cli

class Probe:
    def find_spec(self, name, path=None, target=None):
        if name == "numpy":
            seen = {{k: os.environ.get(k) for k in {THREAD_VARIABLES!r}}}
            print(json.dumps(seen), file=sys.stderr)

sys.meta_path.insert(0, Probe())
cli({list(args)!r})
"""
    err = subprocess.run(
        [sys.executable, "-c", probe], check=True, capture_output=True, text=True, env=env
    ).stderr
    return json.loads(err.splitlines()[0])


DID = (
    "did",
    str(EXAMPLES / "geo_panel.csv"),
    "--columns",
    "unit=region,period=week,outcome=sales,treated=live",
)


def test_did_runs_blas_on_one_thread_by_default():
    # A threaded BLAS spins every core on ablift's small matrices for no speedup (issue #260).
    assert _blas_threads_at_numpy_import(*DID) == dict.fromkeys(THREAD_VARIABLES, "1")


def test_other_commands_keep_the_default_blas_threads():
    seen = _blas_threads_at_numpy_import(
        "analyze", str(EXAMPLES / "latency_rows.csv"), "--method", "bayesian"
    )
    assert seen == dict.fromkeys(THREAD_VARIABLES)


@pytest.mark.parametrize("name", THREAD_VARIABLES)
def test_a_thread_count_the_user_set_wins(name):
    seen = _blas_threads_at_numpy_import(*DID, **{name: "8"})
    assert seen == {k: "8" if k == name else None for k in THREAD_VARIABLES}

"""Render docs/demo.svg, the README's terminal screenshot, from real ablift runs.

Run `make docs` after changing CLI output. tests/test_docs.py fails if the committed
image no longer matches what this script renders.

The image shows `jq` filters applied to ablift's JSON. CI has no jq, so each filter has
a Python equivalent below; check them against real jq by hand when you change one.
"""

from __future__ import annotations

import io
import json
import os
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from click.testing import CliRunner
from rich.console import Console
from rich.highlighter import JSONHighlighter
from rich.text import Text

from ablift.cli import cli

JSON_HIGHLIGHTER = JSONHighlighter()

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "demo.svg"
INPUT = "examples/checkout_test.csv"

ANALYZE_ARGS = ["analyze", INPUT]
ANALYZE_JQ = (
    "def r: .*1000 | round / 1000; .comparisons[] | {treatment,",
    "lift: (.relative_lift | r), ci95: ([.relative_ci_low, .relative_ci_high] | map(r)),",
    "p_beats_control: (.probability_beats_control | r)}",
)

POWER_ARGS = ["power", "--method", "fixed", "--baseline-rate", "0.04", "--n-per-variant", "30000"]
POWER_JQ = ("{relative_mde, absolute_mde} | map_values(.*10000 | round / 10000)",)


@contextmanager
def _cwd(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _round(value: float, places: int) -> float | int:
    """jq's `.*10^k | round / 10^k`: round half away from zero, and 1.0 prints as 1."""
    scaled = value * 10**places
    rounded = float(int(scaled + (0.5 if scaled >= 0 else -0.5))) / 10**places
    return int(rounded) if rounded.is_integer() else rounded


def _analyze_jq(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Python equivalent of ANALYZE_JQ."""
    return [
        {
            "treatment": comp["treatment"],
            "lift": _round(comp["relative_lift"], 3),
            "ci95": [_round(comp["relative_ci_low"], 3), _round(comp["relative_ci_high"], 3)],
            "p_beats_control": _round(comp["probability_beats_control"], 3),
        }
        for comp in result["comparisons"]
    ]


def _power_jq(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Python equivalent of POWER_JQ."""
    return [{k: _round(result[k], 4) for k in ("relative_mde", "absolute_mde")}]


def _run(args: list[str]) -> dict[str, Any]:
    with _cwd(ROOT):
        run = CliRunner().invoke(cli, args, catch_exceptions=False)
    if run.exit_code != 0:
        raise RuntimeError(f"ablift {' '.join(args)} failed:\n{run.output}")
    return json.loads(run.output)


def _prompt(command: str, pipe: tuple[str, ...] = ()) -> Text:
    """A shell prompt; `pipe` is a jq program shown on the following lines, one per line."""
    line = Text("$ ", style="bold green")
    line.append(command, style="bold")
    if pipe:
        # Newlines inside the single-quoted jq program need no backslash.
        line.append(" \\\n  | jq -c '" + "\n      ".join(pipe) + "'", style="bold")
    return line


def _comment(text: str) -> Text:
    return Text(f"# {text}", style="dim")


def _jq_step(
    console: Console,
    comment: str,
    args: list[str],
    jq_lines: tuple[str, ...],
    transform: Callable[[dict[str, Any]], list[dict[str, Any]]],
) -> None:
    console.print(_comment(comment))
    console.print(_prompt(f"ablift {' '.join(args)}", jq_lines))
    for row in transform(_run(args)):
        # Exactly what `jq -c` prints: no spaces after separators.
        console.print(JSON_HIGHLIGHTER(Text(json.dumps(row, separators=(",", ":")))))


def render_svg() -> str:
    # legacy_windows=False: rich would otherwise drop a column on Windows consoles (#230).
    console = Console(
        record=True,
        width=96,
        height=21,
        file=io.StringIO(),
        force_terminal=True,
        legacy_windows=False,
    )
    console.print(_prompt(f"cat {INPUT}"))
    console.print((ROOT / INPUT).read_text(encoding="utf-8").rstrip(), highlight=False)
    console.print()
    _jq_step(
        console,
        "Lift, 95% interval and chance of beating control, per variant (Bayesian by default)",
        ANALYZE_ARGS,
        ANALYZE_JQ,
        _analyze_jq,
    )
    console.print()
    _jq_step(
        console,
        "Smallest lift a 30,000-users-per-arm test can detect at 80% power",
        POWER_ARGS,
        POWER_JQ,
        _power_jq,
    )
    console.print()  # rich's SVG clips descenders (e.g. underscores) on the last line
    return console.export_svg(title="ablift")


def main() -> None:
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(render_svg(), encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

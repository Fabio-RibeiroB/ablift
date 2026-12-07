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

ANALYZE_ARGS = ["analyze", INPUT, "--method", "sequential"]
ANALYZE_JQ = (
    "{srm_passed: .srm.passed, risk_flags},",
    "(.comparisons[] | {treatment, relative_lift, relative_ci_low, relative_ci_high, significant})",
)

DURATION_ARGS = [
    "duration",
    "--method",
    "sequential",
    "--baseline-rate",
    "0.04",
    "--relative-mde",
    "0.05",
    "--daily-traffic",
    "50000",
]
DURATION_JQ = ("{n_per_variant, n_total, recommended_days, recommended_weeks}",)


@contextmanager
def _cwd(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _analyze_jq(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Python equivalent of ANALYZE_JQ."""
    rows: list[dict[str, Any]] = [
        {"srm_passed": result["srm"]["passed"], "risk_flags": result["risk_flags"]}
    ]
    for comp in result["comparisons"]:
        rows.append(
            {
                "treatment": comp["treatment"],
                "relative_lift": comp["relative_lift"],
                "relative_ci_low": comp["relative_ci_low"],
                "relative_ci_high": comp["relative_ci_high"],
                "significant": comp["significant"],
            }
        )
    return rows


def _duration_jq(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Python equivalent of DURATION_JQ."""
    return [
        {
            k: result[k]
            for k in ("n_per_variant", "n_total", "recommended_days", "recommended_weeks")
        }
    ]


def _run(args: list[str]) -> dict[str, Any]:
    with _cwd(ROOT):
        run = CliRunner().invoke(cli, args, catch_exceptions=False)
    if run.exit_code != 0:
        raise RuntimeError(f"ablift {' '.join(args)} failed:\n{run.output}")
    return json.loads(run.output)


def _prompt(
    command: str,
    pipe: tuple[str, ...] = (),
    *,
    compact: bool = False,
) -> Text:
    """A shell prompt; `pipe` is a jq program shown on the following lines."""
    line = Text("$ ", style="bold green")
    line.append(command, style="bold")
    if pipe:
        jq_flag = "jq -c" if compact else "jq"
        # Newlines inside the single-quoted jq program need no backslash.
        line.append(f" \\\n  | {jq_flag} '" + "\n    ".join(pipe) + "'", style="bold")
    return line


def _comment(text: str) -> Text:
    return Text(f"# {text}", style="dim")


def _jq_step(
    console: Console,
    comment: str,
    args: list[str],
    jq_lines: tuple[str, ...],
    transform: Callable[[dict[str, Any]], list[dict[str, Any]]],
    *,
    compact: bool = False,
    command_display: str | None = None,
) -> None:
    console.print(_comment(comment))
    command = command_display or f"ablift {' '.join(args)}"
    console.print(_prompt(command, jq_lines, compact=compact))
    for row in transform(_run(args)):
        rendered = json.dumps(row, separators=(",", ":")) if compact else json.dumps(row, indent=2)
        console.print(JSON_HIGHLIGHTER(Text(rendered)))


def render_svg() -> str:
    # legacy_windows=False: rich would otherwise drop a column on Windows consoles (#230).
    console = Console(
        record=True,
        width=100,
        height=35,
        file=io.StringIO(),
        force_terminal=True,
        legacy_windows=False,
    )
    console.print(_prompt(f"cat {INPUT}"))
    console.print((ROOT / INPUT).read_text(encoding="utf-8").rstrip(), highlight=False)
    console.print()
    _jq_step(
        console,
        "Always-valid sequential test (safe to peek daily) with automatic SRM check",
        ANALYZE_ARGS,
        ANALYZE_JQ,
        _analyze_jq,
    )
    console.print()
    _jq_step(
        console,
        "Sample size and whole-week schedule for a sequential test",
        DURATION_ARGS,
        DURATION_JQ,
        _duration_jq,
        compact=True,
        command_display=(
            "ablift duration --method sequential --baseline-rate 0.04 \\\n"
            "  --relative-mde 0.05 --daily-traffic 50000"
        ),
    )
    console.print()  # rich's SVG clips descenders (e.g. underscores) on the last line
    return console.export_svg(title="ablift")


def main() -> None:
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(render_svg(), encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

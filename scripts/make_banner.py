"""Draw docs/banner.svg, the README banner, from real ``ablift analyze`` output.

The banner plots each treatment's relative lift and its interval from
``ablift analyze examples/checkout_test.csv --method sequential``. Text is drawn as pixel
squares because GitHub serves SVGs as images, without web fonts. ``tests/test_docs.py``
redraws it from the current CLI output and fails when the checked-in file differs.

Usage: uv run python scripts/make_banner.py   (rewrites docs/banner.svg)
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANNER = ROOT / "docs" / "banner.svg"
COMMAND = ["analyze", "examples/checkout_test.csv", "--method", "sequential"]

W = 640  # viewBox width: shown at ~400px on a phone, so 1 unit is ~0.6px there
PAD = 32
BG, INK, MUTED, ACCENT, AXIS, POINT = "#0b1020", "#e8e9ff", "#b9bbe0", "#fcae33", "#8e90ff", "#fff"

_GLYPHS = """
A 01110 10001 10001 11111 10001 10001 10001
B 11110 10001 11110 10001 10001 10001 11110
C 01111 10000 10000 10000 10000 10000 01111
D 11110 10001 10001 10001 10001 10001 11110
E 11111 10000 11110 10000 10000 10000 11111
F 11111 10000 11110 10000 10000 10000 10000
G 01111 10000 10000 10111 10001 10001 01111
H 10001 10001 11111 10001 10001 10001 10001
I 11111 00100 00100 00100 00100 00100 11111
J 00111 00010 00010 00010 00010 10010 01100
K 10001 10010 10100 11000 10100 10010 10001
L 10000 10000 10000 10000 10000 10000 11111
M 10001 11011 10101 10101 10001 10001 10001
N 10001 11001 10101 10011 10001 10001 10001
O 01110 10001 10001 10001 10001 10001 01110
P 11110 10001 10001 11110 10000 10000 10000
Q 01110 10001 10001 10001 10101 10010 01101
R 11110 10001 10001 11110 10100 10010 10001
S 01111 10000 10000 01110 00001 00001 11110
T 11111 00100 00100 00100 00100 00100 00100
U 10001 10001 10001 10001 10001 10001 01110
V 10001 10001 10001 10001 10001 01010 00100
W 10001 10001 10001 10101 10101 10101 01010
X 10001 10001 01010 00100 01010 10001 10001
Y 10001 10001 01010 00100 00100 00100 00100
Z 11111 00001 00010 00100 01000 10000 11111
0 01110 10001 10011 10101 11001 10001 01110
1 00100 01100 00100 00100 00100 00100 01110
2 01110 10001 00001 00110 01000 10000 11111
3 11110 00001 00001 01110 00001 00001 11110
4 00010 00110 01010 10010 11111 00010 00010
5 11111 10000 11110 00001 00001 10001 01110
6 00110 01000 10000 11110 10001 10001 01110
7 11111 00001 00010 00100 01000 01000 01000
8 01110 10001 10001 01110 10001 10001 01110
9 01110 10001 10001 01111 00001 00010 01100
. 00000 00000 00000 00000 00000 01100 01100
, 00000 00000 00000 00000 01100 00100 01000
- 00000 00000 00000 11111 00000 00000 00000
+ 00000 00100 00100 11111 00100 00100 00000
% 11001 11010 00010 00100 01000 01011 10011
/ 00001 00010 00010 00100 01000 01000 10000
_ 00000 00000 00000 00000 00000 00000 11111
"""
FONT: dict[str, Sequence[str]] = {" ": ["00000"] * 7}
for _line in _GLYPHS.strip().splitlines():
    FONT[_line[0]] = _line[2:].split()


def text(s: str, x: float, y: float, px: float, fill: str) -> str:
    """Pixel text, 5x7 glyphs on a 6-pixel pitch, top-left at (x, y)."""
    d = "".join(
        f"M{_n(x + (i * 6 + c) * px)} {_n(y + r * px)}h{_n(px)}v{_n(px)}h-{_n(px)}z"
        for i, ch in enumerate(s.upper())
        for r, row in enumerate(FONT[ch])
        for c, bit in enumerate(row)
        if bit == "1"
    )
    return f'<path d="{d}" fill="{fill}"/>'


def width(s: str, px: float) -> float:
    return (len(s) * 6 - 1) * px


def rect(x: float, y: float, w: float, h: float, fill: str) -> str:
    return f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}" fill="{fill}"/>'


def _n(v: float) -> str:
    return f"{round(v, 2):g}"


def pct(v: float) -> str:
    return f"{v * 100:+.1f}%"


def level(report: dict) -> str:
    """Interval level: 1 - alpha_per_comparison, so Bonferroni-adjusted with several arms."""
    alpha = report["analysis_settings"]["multiple_comparisons"]["alpha_per_comparison"]
    return f"{(1 - alpha) * 100:.2f}".rstrip("0").rstrip(".") + "%"


def rows(report: dict) -> list[tuple[str, float, float, float]]:
    return [
        (c["treatment"], c["relative_lift"], c["relative_ci_low"], c["relative_ci_high"])
        for c in report["comparisons"]
    ]


def alt_text(report: dict) -> str:
    """Alt text for the README image and the SVG's own label; tests check both."""
    arms = "; ".join(
        f"{name} {pct(lift)} ({pct(lo)} to {pct(hi)})" for name, lift, lo, hi in rows(report)
    )
    return (
        "ablift: A/B test statistics in one CLI, built for agents and pipelines. "
        f"Relative lift vs control with {level(report)} anytime-valid intervals "
        f"from the sequential checkout example: {arms}"
    )


def logo(x: float, y: float, size: float) -> str:
    src = (ROOT / "docs" / "logo.svg").read_text(encoding="utf-8")
    inner = src[src.index("<rect") : src.rindex("</svg>")]
    return f'<g transform="translate({_n(x)} {_n(y)}) scale({_n(size / 64)})">{inner}</g>'


def forest(report: dict, y: float) -> tuple[str, float]:
    """Interval plot of every treatment; returns the drawing and the y below it."""
    data = rows(report)
    lo_all = min(0.0, *(lo for _, _, lo, _ in data))
    hi_all = max(0.0, *(hi for _, _, _, hi in data))
    span = hi_all - lo_all or 1.0
    x0, x1 = PAD + 40, W - PAD - 40  # room for end labels centred on the whiskers

    def at(v: float) -> float:
        return x0 + (v - lo_all) / span * (x1 - x0)

    out, row = "", 88
    for i, (name, lift, lo, hi) in enumerate(data):
        yy = y + i * row
        out += text(name.replace("_", " "), PAD, yy, 3, INK)
        out += text(pct(lift), W - PAD - width(pct(lift), 3.5), yy - 1, 3.5, ACCENT)
        bar = yy + 40
        out += rect(at(0) - 1, bar - 14, 2, 28, AXIS)
        out += rect(at(lo), bar - 3, at(hi) - at(lo), 6, ACCENT)
        out += rect(at(lo), bar - 10, 4, 20, ACCENT) + rect(at(hi) - 4, bar - 10, 4, 20, ACCENT)
        out += rect(at(lift) - 7, bar - 7, 14, 14, POINT)
        for v in (lo, hi):
            out += text(pct(v), at(v) - width(pct(v), 2.5) / 2, bar + 18, 2.5, MUTED)
    end = y + len(data) * row
    out += text("0%", at(0) - width("0%", 2.5) / 2, end - 6, 2.5, AXIS)
    return out, end + 20


def render(report: dict) -> str:
    """The banner SVG for one ``analyze`` JSON report."""
    body = logo(PAD, PAD, 72) + text("ablift", PAD + 92, PAD + 15, 7, POINT)
    body += text("A/B test statistics in one CLI", PAD, 124, 3, MUTED)
    body += text("built for agents and pipelines", PAD, 150, 3, MUTED)
    body += rect(PAD, 186, W - 2 * PAD, 2, "#232a4a")
    body += text("Relative lift vs control", PAD, 206, 3, INK)
    body += text(f"{level(report)} anytime-valid intervals", PAD, 232, 2.5, AXIS)
    plot, h = forest(report, 270)
    label = escape(alt_text(report), quote=True)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {_n(h)}" '
        f'role="img" aria-label="{label}" shape-rendering="crispEdges">'
        f"<title>{escape(alt_text(report))}</title>"
        f'<rect width="{W}" height="{_n(h)}" rx="16" fill="{BG}"/>{body}{plot}</svg>\n'
    )


def analyze() -> dict:
    """Real CLI output, from the ``ablift`` installed next to this Python."""
    run = subprocess.run(
        [sys.executable, "-c", "from ablift.cli import cli; cli()", *COMMAND],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(run.stdout)


if __name__ == "__main__":
    BANNER.write_text(render(analyze()), encoding="utf-8")
    print(BANNER.relative_to(ROOT))

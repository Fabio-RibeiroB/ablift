"""Draw the README banner: the ablift logo, wordmark, headline and install command.

Writes a dark and a light version, which the README serves with ``<picture>`` so the banner
matches the reader's GitHub theme. Text is drawn as pixel squares because GitHub serves SVGs as
images, without web fonts. ``tests/test_docs.py`` fails when a checked-in file differs from
what this script draws.

Usage: uv run python scripts/make_banner.py   (rewrites docs/banner-dark.svg, docs/banner-light.svg)
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANNERS = {theme: ROOT / "docs" / f"banner-{theme}.svg" for theme in ("dark", "light")}
ALT = (
    "ablift: A/B test statistics in one CLI, built for agents and pipelines. "
    "Install with uv tool install ablift"
)
HEADLINE = ("A/B test statistics in one CLI", "built for agents and pipelines")
INSTALL = "$ uv tool install ablift"
W, H = 560, 230
# theme: (wordmark, headline, install box, install text)
PALETTE = {
    "dark": ("#e8e9ff", "#b9bbe0", "#161b2e", "#fcae33"),
    "light": ("#1f2328", "#59636e", "#0b1020", "#fcae33"),
}
# A blinking cursor after the install command; still for readers who ask for reduced motion.
STYLE = (
    "<style>.cursor{animation:blink 1.1s steps(1) infinite}@keyframes blink{50%{opacity:0}}"
    "@media (prefers-reduced-motion:reduce){.cursor{animation:none}}</style>"
)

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
$ 00100 01111 10100 01110 00101 11110 00100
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


def rect(x: float, y: float, w: float, h: float, fill: str, extra: str = "") -> str:
    return f'<rect x="{_n(x)}" y="{_n(y)}" width="{_n(w)}" height="{_n(h)}" fill="{fill}"{extra}/>'


def _n(v: float) -> str:
    return f"{round(v, 2):g}"


def logo(x: float, y: float, size: float) -> str:
    src = (ROOT / "docs" / "logo.svg").read_text(encoding="utf-8")
    inner = src[src.index("<rect") : src.rindex("</svg>")]
    return f'<g transform="translate({_n(x)} {_n(y)}) scale({_n(size / 64)})">{inner}</g>'


def render(theme: str) -> str:
    """The banner SVG for one GitHub theme, centred, on a transparent background."""
    ink, muted, box, accent = PALETTE[theme]
    left = (W - (84 + 22 + width("ablift", 9))) / 2
    body = logo(left, 0, 84) + text("ablift", left + 106, 11, 9, ink)
    for i, line in enumerate(HEADLINE):
        body += text(line, (W - width(line, 3)) / 2, 112 + i * 28, 3, muted)
    box_w = width(INSTALL + "  ", 3) + 52
    box_x = (W - box_w) / 2
    body += rect(box_x, 176, box_w, 50, box, ' rx="10"')
    body += text(INSTALL, box_x + 26, 190, 3, accent)
    body += rect(box_x + 26 + width(INSTALL + " ", 3) + 3, 190, 15, 21, accent, ' class="cursor"')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" '
        f'role="img" aria-label="{escape(ALT, quote=True)}" shape-rendering="crispEdges">'
        f"{STYLE}<title>{escape(ALT)}</title>{body}</svg>\n"
    )


if __name__ == "__main__":
    for theme, path in BANNERS.items():
        path.write_text(render(theme), encoding="utf-8")
        print(path.relative_to(ROOT))

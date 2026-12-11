"""PROTOTYPE, throwaway: round 2 of the README banner, wordmark + headline + install, no chart.

Run: python docs/prototype-banners/make.py, then open docs/prototype-banners/index.html.
All text is drawn in a 5x7 pixel font, so it renders identically on GitHub (no system fonts).
"""

import re
from pathlib import Path

HERE = Path(__file__).parent
LOGO = re.findall(r"<rect [^>]*/>", (HERE.parent / "logo.svg").read_text())

# 5x7 pixel font: 7 rows of 5 bits each.
F = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "B": "11110 10001 10001 11110 10001 10001 11110",
    "C": "01110 10001 10000 10000 10000 10001 01110",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "F": "11111 10000 10000 11110 10000 10000 10000",
    "G": "01110 10001 10000 10111 10001 10001 01111",
    "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "01110 00100 00100 00100 00100 00100 01110",
    "J": "00111 00010 00010 00010 00010 10010 01100",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001",
    "N": "10001 11001 10101 10011 10001 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110",
    "V": "10001 10001 10001 10001 10001 01010 00100",
    "W": "10001 10001 10001 10101 10101 10101 01010",
    "Z": "11111 00001 00010 00100 01000 10000 11111",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
    "/": "00001 00010 00010 00100 01000 01000 10000",
    "$": "00100 01111 10100 01110 00101 11110 00100",
    ",": "00000 00000 00000 00000 00110 00100 01000",
    ".": "00000 00000 00000 00000 00000 01100 01100",
    "-": "00000 00000 00000 11111 00000 00000 00000",
    " ": "00000 00000 00000 00000 00000 00000 00000",
}
CW = 6  # advance per character, in pixels (5 + 1 gap)


def width(s, px):
    return (len(s) * CW - 1) * px


def text(s, x, y, px, fill, cls=""):
    """Pixel text as one path. x, y = top-left; px = size of one font pixel."""
    d = []
    for i, ch in enumerate(s.upper()):
        for r, row in enumerate(F[ch].split()):
            for c, bit in enumerate(row):
                if bit == "1":
                    d.append(f"M{x + (i * CW + c) * px:g} {y + r * px:g}h{px:g}v{px:g}h-{px:g}z")
    c = f' class="{cls}"' if cls else ""
    return f'<path{c} fill="{fill}" d="{"".join(d)}"/>'


def logo(x, y, size):
    return f'<g transform="translate({x} {y}) scale({size / 64:g})">{"".join(LOGO)}</g>'


def cursor(x, y, px, fill):
    return f'<rect class="blink" x="{x}" y="{y}" width="{5 * px}" height="{7 * px}" fill="{fill}"/>'


STYLE = (
    "<style>.blink{animation:b 1.1s steps(1) infinite}@keyframes b{50%{opacity:0}}"
    "@media (prefers-reduced-motion:reduce){.blink{animation:none}}</style>"
)
BG, INK, SOFT, AMBER, MAG, LINE = "#0b1020", "#f3f4fa", "#b3b8e6", "#fcab34", "#d24f72", "#262c48"
TAG1, TAG2 = "A/B test statistics in one CLI", "built for agents and pipelines"
INSTALL = "$ uv tool install ablift"
ALT = "ablift: A/B test statistics in one CLI, built for agents and pipelines. Install with uv tool install ablift"


def svg(w, h, body, card=True):
    bg = f'<rect width="{w}" height="{h}" rx="14" fill="{BG}"/>' if card else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{ALT}" '
        f'shape-rendering="crispEdges">{STYLE}<title>{ALT}</title>{bg}{body}</svg>'
    )


def write(name, s):
    (HERE / name).write_text(s)


# 1. Wide card: profile banner B without the chart. Brand left, headline + install right.
W, H = 960, 170
lx = 40
body = logo(lx, 49, 72) + text("ablift", lx + 92, 64, 6, INK)
dx = lx + 92 + width("ablift", 6) + 40
body += f'<rect x="{dx}" y="36" width="2" height="98" fill="{LINE}"/>'
tx = dx + 38
body += text(TAG1, tx, 42, 3, SOFT) + text(TAG2, tx, 70, 3, SOFT)
body += text(INSTALL, tx, 108, 3, AMBER) + cursor(tx + width(INSTALL + " ", 3) + 3, 108, 3, AMBER)
write("v1-wide.svg", svg(W, H, body))

# 2. Centered stack, no card, light + dark files (<picture>): FastAPI/Polars layout plus install.
for theme, ink, soft, pill, pill_ink in (
    ("dark", INK, SOFT, "#161b2e", AMBER),
    ("light", "#1f2328", "#59636e", "#0b1020", AMBER),
):
    W, H = 560, 230
    wm = width("ablift", 9)
    total = 84 + 22 + wm
    x0 = (W - total) / 2
    body = logo(x0, 0, 84) + text("ablift", x0 + 106, 11, 9, ink)
    for i, line in enumerate((TAG1, TAG2)):
        body += text(line, (W - width(line, 3)) / 2, 112 + i * 28, 3, soft)
    pw = width(INSTALL, 3) + 64
    px0 = (W - pw) / 2
    body += f'<rect x="{px0}" y="176" width="{pw}" height="50" rx="10" fill="{pill}"/>'
    body += text(INSTALL, px0 + 26, 190, 3, pill_ink) + cursor(
        px0 + 26 + width(INSTALL + " ", 3) + 3, 190, 3, pill_ink
    )
    write(f"v2-stack-{theme}.svg", svg(W, H, body, card=False))

# 3. Slim strip: one row, shortest possible. Headline stays as real README text below.
W, H = 880, 100
body = logo(28, 18, 64) + text("ablift", 112, 29, 6, INK)
dx = 112 + width("ablift", 6) + 36
body += f'<rect x="{dx}" y="24" width="2" height="52" fill="{LINE}"/>'
tx = dx + 36
body += text(INSTALL, tx, 40, 3, AMBER) + cursor(tx + width(INSTALL + " ", 3) + 3, 40, 3, AMBER)
write("v3-strip.svg", svg(W, H, body))

# 4. Terminal card: the banner is a terminal session. Wordmark printed as the tool's splash.
W, H = 1000, 250
body = (
    f'<rect width="{W}" height="34" rx="14" fill="#161b2e"/><rect y="20" width="{W}" height="14" fill="#161b2e"/>'
    '<circle cx="24" cy="17" r="6" fill="#ff5f57"/><circle cx="44" cy="17" r="6" fill="#febc2e"/>'
    '<circle cx="64" cy="17" r="6" fill="#28c840"/>'
)
body += text(INSTALL, 40, 62, 3, AMBER)
body += logo(40, 100, 72) + text("ablift", 136, 111, 7, INK)
tx = 136 + width("ablift", 7) + 40
body += text(TAG1, tx, 112, 3, SOFT) + text(TAG2, tx, 140, 3, SOFT)
body += text("$ ablift analyze data.csv", 40, 204, 3, MAG) + cursor(
    40 + width("$ ablift analyze data.csv ", 3) + 3, 204, 3, MAG
)
write("v4-terminal.svg", svg(W, H, body))

print("wrote", *sorted(p.name for p in HERE.glob("v*.svg")))

"""Pin links to this repo from ``main`` to a release tag, in place, in what PyPI shows.

PyPI shows the README and the project URLs as they were when the release was built, but links
and images that point at ``main`` keep changing, so the page drifted from the version it
describes. The release workflow runs this before building, so each PyPI page points at its own
tag's files.

Usage: python scripts/pin_readme_links.py vX.Y.Z [FILE ...]   (default: README.md pyproject.toml)
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = "Fabio-RibeiroB/ablift"
_MAIN = re.compile(
    rf"(https://github\.com/{REPO}/(?:blob|tree)/|https://raw\.githubusercontent\.com/{REPO}/)main/"
)


def pin(text: str, ref: str) -> str:
    """Point every ``main`` link to this repo at ``ref`` instead."""
    return _MAIN.sub(lambda m: f"{m.group(1)}{ref}/", text)


def main(argv: list[str]) -> int:
    ref = argv[1]
    if not re.fullmatch(r"v\d+\.\d+\.\d+\S*", ref):
        raise SystemExit(f"Expected a release tag such as v0.7.0, got {ref!r}.")
    for name in argv[2:] or ["README.md", "pyproject.toml"]:
        path = Path(name)
        path.write_text(pin(path.read_text(encoding="utf-8"), ref), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

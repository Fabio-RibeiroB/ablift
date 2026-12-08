"""Check that no sentence of the agent skill at a git ref was dropped from the working tree.

Run it when restructuring ``skills/ablift/``. A sentence moved between ``SKILL.md`` and
``references/`` passes. A dropped sentence fails, and so does a reworded one unless ``REWORDED``
maps it to its new text, which must then appear in the tree.

Usage: uv run python scripts/check_skill_rules.py [REF]   (default: origin/main)
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = "skills/ablift"
_DOCS_AT_TAG = "the `docs/` folder of the ablift repository at the tag matching `ablift --version`"

# Sentences the #312 restructure reworded on purpose: remote `main` docs links became local
# references or a pointer to the docs at the installed version's tag.
REWORDED = {
    "Detail: [`docs/methods.md#diagnosing-a-failed-srm-check`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md#diagnosing-a-failed-srm-check).": _DOCS_AT_TAG,
    "**Raw warehouse tables:** follow [`docs/sql.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/sql.md) to deduplicate exposures, `LEFT JOIN` to retain zero-outcome units, and aggregate per unit before squaring `revenue_sum_squares`.": "**Raw warehouse tables:** deduplicate exposures, `LEFT JOIN` to retain zero-outcome units, and aggregate per unit before squaring `revenue_sum_squares`.",
    "Open these only when the branch requires detail beyond CLI `--help` and `ablift schema --all`:": "Open a reference only when the run takes its branch.",
    "[`docs/agents.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/agents.md) — exit codes, full JSON output contract, and opt-in recommendation rules.": _DOCS_AT_TAG,
    "[`docs/inputs.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/inputs.md) — JSON input fields, positional CSV/XLSX layouts, `--columns` role table, CUPED, and `[tool.ablift]` config precedence.": _DOCS_AT_TAG,
    "[`docs/sql.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/sql.md) — portable ANSI SQL for raw exposure/event tables and CUPED aggregates.": _DOCS_AT_TAG,
    "[`docs/methods.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/methods.md) — statistical definitions, `sequential_tau` units, and multiple-comparison corrections.": _DOCS_AT_TAG,
    "[`docs/duration.md`](https://github.com/Fabio-RibeiroB/ablift/blob/main/docs/duration.md) — sample size, runtime, power, and MDE planning details.": _DOCS_AT_TAG,
}

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z`*\[(])")


def _units(text: str) -> list[str]:
    """Prose lines with list markers stripped; headings, fences and blank lines skipped."""
    units = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "```")) or line == "---":
            continue
        units.append(re.sub(r"^(?:[-*]|\d+\.)\s+", "", line))
    return units


def sentences(text: str) -> list[str]:
    return [s for unit in _units(text) for s in _SENTENCE_END.split(unit) if s]


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout


def main(argv: list[str]) -> int:
    ref = argv[1] if len(argv) > 1 else "origin/main"
    old_files = [
        f for f in _git("ls-tree", "-r", "--name-only", ref, SKILL_DIR).split() if f.endswith(".md")
    ]
    old = [s for f in old_files for s in sentences(_git("show", f"{ref}:{f}"))]
    new_text = "\n".join(
        "\n".join(_units(p.read_text(encoding="utf-8")))
        for p in sorted((ROOT / SKILL_DIR).rglob("*.md"))
    )
    missing = []
    for sentence in old:
        if sentence in new_text:
            continue
        replacement = REWORDED.get(sentence)
        if replacement is None or replacement not in new_text:
            missing.append(sentence)
    print(f"{len(old) - len(missing)}/{len(old)} sentences from {ref}:{SKILL_DIR} found")
    for sentence in missing:
        print(f"MISSING: {sentence}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

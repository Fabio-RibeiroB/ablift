"""Guardrails that keep README.md and docs/ in step with the code.

These run in CI and in the pre-commit hook. When one fails, fix the docs rather than
loosening the check.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import click
import pytest
from click.testing import CliRunner

from ablift.cli import cli

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
DOC_FILES = [README, *sorted((ROOT / "docs").glob("*.md"))]
SKILL_DIR = ROOT / "skills" / "ablift"
SKILL = SKILL_DIR / "SKILL.md"
SKILL_FILES = [SKILL, *sorted((SKILL_DIR / "references").glob("*.md"))]
SKILL_CORE_MAX_WORDS = 1_500
SKIP_MARKER = "<!-- docs-test: skip -->"


def _all_docs_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in DOC_FILES)


def _bash_blocks(path: Path) -> list[str]:
    """Fenced ```bash blocks, except those directly preceded by the skip marker."""
    text = path.read_text(encoding="utf-8")
    blocks = []
    for match in re.finditer(r"```bash\n(.*?)```", text, re.S):
        before = text[: match.start()].rstrip().splitlines()
        if before and before[-1].strip() == SKIP_MARKER:
            continue
        blocks.append(match.group(1))
    return blocks


def _commands(block: str) -> list[str]:
    """Shell commands in a block that invoke ablift, with line continuations joined."""
    joined = re.sub(r"\\\n\s*", " ", block)
    commands = []
    for line in joined.splitlines():
        line = line.strip()
        if line and not line.startswith("#") and re.search(r"(^|\|\s*)ablift\b", line):
            commands.append(re.sub(r"\s+#.*$", "", line))
    return commands


DOC_COMMANDS: list[str] = [
    cmd for path in DOC_FILES for block in _bash_blocks(path) for cmd in _commands(block)
]


def _run(command: str, workdir: Path) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
    return subprocess.run(
        ["bash", "-o", "pipefail", "-c", command],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.slow
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="doc snippets are bash pipelines, and `bash` on Windows PATH can be WSL; Linux runs them",
)
def test_every_documented_ablift_command_runs(tmp_path: Path) -> None:
    """Every `ablift ...` example in README.md and docs/ must succeed as written."""
    (tmp_path / "examples").symlink_to(ROOT / "examples")
    commands = DOC_COMMANDS
    assert commands, "no runnable ablift examples found in the docs"
    # Looks that share a --state file are a sequence: run them in document order, since two
    # runs writing one state file at once is an error (#250). Everything else runs in parallel.
    chains: dict[str, list[str]] = {}
    for i, cmd in enumerate(commands):
        state = re.search(r"--state[ =](\S+)", cmd)
        chains.setdefault(state.group(1) if state else f"#{i}", []).append(cmd)
    with ThreadPoolExecutor(max_workers=8) as pool:
        runs = pool.map(lambda chain: [(c, _run(c, tmp_path)) for c in chain], chains.values())
        results = [result for chain in runs for result in chain]
    failures = [
        f"$ {cmd}\n  exit {res.returncode}: {res.stderr.strip()[-400:]}"
        for cmd, res in results
        if res.returncode != 0
    ]
    assert not failures, (
        "Documented commands fail. Fix the example, or put "
        f"'{SKIP_MARKER}' on the line before a block that is not meant to run:\n\n"
        + "\n\n".join(failures)
    )


def _documented_flags(command: click.Command) -> list[str]:
    flags = []
    for param in command.params:
        if isinstance(param, click.Option) and "--help" not in param.opts:
            flags += [o for o in [*param.opts, *param.secondary_opts] if o.startswith("--")]
    return flags


def test_every_command_and_option_is_documented() -> None:
    text = _all_docs_text()
    assert isinstance(cli, click.Group)
    missing = []
    for name, command in sorted(cli.commands.items()):
        if command.hidden:
            continue
        if f"ablift {name}" not in text:
            missing.append(f"command: ablift {name}")
        missing += [
            f"option: ablift {name} {flag}"
            for flag in _documented_flags(command)
            if not re.search(rf"{re.escape(flag)}(?![\w-])", text)
        ]
    assert not missing, "Undocumented CLI surface (add it to README.md or docs/):\n" + "\n".join(
        missing
    )


def test_readme_lists_every_command_and_method() -> None:
    readme = README.read_text(encoding="utf-8")
    assert isinstance(cli, click.Group)
    for name, command in cli.commands.items():
        if not command.hidden:
            assert f"`ablift {name}`" in readme, f"README command table is missing ablift {name}"
    method = next(p for p in cli.commands["analyze"].params if p.name == "method")
    assert isinstance(method.type, click.Choice)
    for choice in method.type.choices:
        assert f"`{choice}`" in readme, f"README feature table is missing --method {choice}"


def test_duration_planning_bounds_are_documented_for_users_and_agents() -> None:
    """The agent skill and docs/duration.md state the Bayesian duration bounds."""
    from ablift.planning import MAX_PLAN_DAYS

    cap = f"{MAX_PLAN_DAYS:,}"
    for name, paths in [
        ("skills/ablift", SKILL_FILES),
        ("docs/duration.md", [ROOT / "docs" / "duration.md"]),
    ]:
        text = "\n".join(p.read_text(encoding="utf-8") for p in paths)
        for fact in ("--prob-threshold", "--assurance-target", "(0, 1)", "2 visitors per arm"):
            assert fact in text, f"{name} does not state {fact!r}"
        assert cap in text or str(MAX_PLAN_DAYS) in text, (
            f"{name} does not state the {cap}-day --max-days cap"
        )


def _slug(heading: str) -> str:
    slug = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return slug.replace(" ", "-")


REPO_URL = re.compile(
    r"https://(?:github\.com/ablift/ablift/blob/main|"
    r"raw\.githubusercontent\.com/ablift/ablift/main)/"
)


def test_readme_links_work_on_pypi() -> None:
    """PyPI shows README.md alone, so its links and images must be absolute URLs."""
    relative = [
        t
        for t in re.findall(r"\]\(([^)\s]+)\)", README.read_text(encoding="utf-8"))
        if not re.match(r"https?://|mailto:|#", t)
    ]
    assert not relative, (
        "README.md has relative links that break on PyPI; use "
        "https://github.com/ablift/ablift/blob/main/<path> (or raw.githubusercontent "
        f"for images): {relative}"
    )


def test_links_and_anchors_resolve() -> None:
    broken = []
    for path in [*DOC_FILES, *SKILL_FILES]:
        for target in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
            local = REPO_URL.match(target)
            if not local and re.match(r"https?://|mailto:", target):
                continue
            # Links to this repo's main branch must point at real files, like relative ones.
            base = ROOT if local else path.parent
            file_part, _, anchor = (
                target[local.end() :].partition("#") if local else target.partition("#")
            )
            dest = (base / file_part).resolve() if file_part else path
            if not dest.exists():
                broken.append(f"{path.relative_to(ROOT)}: {target} (missing file)")
            elif anchor and dest.suffix == ".md":
                headings = re.findall(r"^#+ (.+)$", dest.read_text(encoding="utf-8"), re.M)
                if anchor not in {_slug(h) for h in headings}:
                    broken.append(f"{path.relative_to(ROOT)}: {target} (missing heading)")
    assert not broken, "Broken links:\n" + "\n".join(broken)


def test_skill_is_lean_and_works_offline() -> None:
    """SKILL.md routes to local references, so an installed copy needs no network and no main."""
    core = SKILL.read_text(encoding="utf-8")
    words = len(core.split())
    assert words <= SKILL_CORE_MAX_WORDS, (
        f"SKILL.md is {words} words; move branch-specific guidance into references/ and route to it"
    )
    linked = set(re.findall(r"\]\((references/[^)#\s]+)\)", core))
    unrouted = [p.name for p in SKILL_FILES[1:] if f"references/{p.name}" not in linked]
    assert not unrouted, f"SKILL.md never routes to these references: {unrouted}"
    remote = [
        f"{p.relative_to(ROOT)}: {url}"
        for p in SKILL_FILES
        for url in re.findall(r"https?://\S+", p.read_text(encoding="utf-8"))
    ]
    assert not remote, "The skill must work offline; use a local reference instead:\n" + "\n".join(
        remote
    )


def test_skill_analyze_commands_name_a_method() -> None:
    text = "\n".join(p.read_text(encoding="utf-8") for p in SKILL_FILES).replace("\\\n", " ")
    commands = re.findall(r"ablift analyze [^`\n]+", text)
    assert commands, "found no ablift analyze commands in the skill"
    missing = [c for c in commands if "--method" not in c]
    assert not missing, "These skill commands do not pass --method:\n" + "\n".join(missing)


def test_readme_installs_every_skill_file() -> None:
    install = README.read_text(encoding="utf-8").split("### Give it to your agent", 1)[1]
    install = install.split("\n## ", 1)[0]
    missing = [
        p.relative_to(SKILL_DIR).as_posix()
        for p in SKILL_FILES
        if p.relative_to(SKILL_DIR).as_posix() not in install
    ]
    assert not missing, f"README skill install does not fetch: {missing}"


def test_every_docs_page_is_linked_from_readme() -> None:
    readme = README.read_text(encoding="utf-8")
    orphans = [p.name for p in DOC_FILES[1:] if f"docs/{p.name}" not in readme]
    assert not orphans, f"docs pages not linked from README: {orphans}"


def test_install_instructions_match_release_state() -> None:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    install = README.read_text(encoding="utf-8").split("## Install", 1)[1].split("\n## ", 1)[0]
    is_prerelease = re.search(r"(a|b|rc|\.dev)\d+$", version) is not None
    allows_pre = "--prerelease=allow" in install or "--pre " in install
    if is_prerelease:
        assert allows_pre, f"{version} is a pre-release: README install must pass --pre"
    else:
        assert not allows_pre, f"{version} is stable: drop the pre-release install flags"


def _assert_trimmed_json_matches(shown: Any, actual: Any, path: str = "$") -> None:
    if isinstance(shown, dict):
        assert isinstance(actual, dict), f"{path}: expected object, got {type(actual).__name__}"
        for key, value in shown.items():
            assert key in actual, f"{path}: missing key {key!r} in CLI output"
            _assert_trimmed_json_matches(value, actual[key], f"{path}.{key}")
    elif isinstance(shown, list):
        assert isinstance(actual, list), f"{path}: expected list, got {type(actual).__name__}"
        assert len(shown) == len(actual), f"{path}: expected {len(shown)} items, got {len(actual)}"
        for i, (item_shown, item_actual) in enumerate(zip(shown, actual, strict=True)):
            _assert_trimmed_json_matches(item_shown, item_actual, f"{path}[{i}]")
    elif isinstance(shown, float):
        assert isinstance(actual, (int, float)) and not isinstance(actual, bool), (
            f"{path}: expected number, got {actual!r}"
        )
        assert shown == round(float(actual), 3), (
            f"{path}: README shows {shown}, CLI produced {actual!r} (rounded: {round(float(actual), 3)})"
        )
    else:
        assert shown == actual, f"{path}: README shows {shown!r}, CLI produced {actual!r}"


def test_readme_demo_output_matches_current_cli_output() -> None:
    readme = README.read_text(encoding="utf-8")
    match = re.search(
        r"```bash\n(ablift analyze examples/checkout_test\.csv --method sequential)\n```\s*"
        r"```json\n(.*?)```",
        readme,
        re.S,
    )
    assert match is not None, (
        "README.md is missing the sequential demo command followed by its JSON output block"
    )
    shown = json.loads(match.group(2))
    run = CliRunner().invoke(
        cli,
        ["analyze", str(ROOT / "examples" / "checkout_test.csv"), "--method", "sequential"],
        catch_exceptions=False,
    )
    assert run.exit_code == 0, run.output
    actual = json.loads(run.stdout)
    _assert_trimmed_json_matches(shown, actual)


def test_readme_banner_matches_make_banner() -> None:
    """The README serves docs/banner-{dark,light}.svg; regenerate them with scripts/make_banner.py."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from make_banner import ALT, BANNERS, render

    for theme, path in BANNERS.items():
        assert path.read_text(encoding="utf-8") == render(theme), (
            f"{path.name} is stale: run `uv run python scripts/make_banner.py`"
        )
    readme = README.read_text(encoding="utf-8")
    assert 'media="(prefers-color-scheme: dark)" srcset="' in readme
    assert 'docs/banner-dark.svg">' in readme, "README must serve the dark banner via <source>"
    assert f'docs/banner-light.svg" alt="{ALT}"' in readme, (
        "README banner alt text is stale: copy ALT from scripts/make_banner.py"
    )


def test_no_generated_artifacts_are_tracked() -> None:
    try:
        tracked = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    junk = re.compile(r"(^|/)(\.coverage|__pycache__|\.pytest_cache|.*\.egg-info|dist|build)(/|$)")
    assert not [f for f in tracked if junk.search(f)]


def test_readme_tagline_is_the_short_package_description() -> None:
    """PyPI, GitHub and the README show one description, short enough not to be cut off."""
    description = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "description"
    ]
    assert len(description) <= 100, f"description is {len(description)} chars; keep it <= 100"
    assert f"**{description}**" in README.read_text(encoding="utf-8")


def test_release_pins_readme_links_to_the_tag() -> None:
    """The PyPI page must show the released version's files, not whatever is on main."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from pin_readme_links import pin

    readme = README.read_text(encoding="utf-8")
    pinned = pin(readme, "v9.9.9")
    assert "ablift/ablift/blob/main/" in readme
    assert not re.search(r"ablift/ablift/(?:(?:blob|tree)/)?main/", pinned)
    assert "raw.githubusercontent.com/ablift/ablift/v9.9.9/docs/banner-dark.svg" in pinned
    assert "raw.githubusercontent.com/ablift/ablift/v9.9.9/docs/banner-light.svg" in pinned
    assert "astral-sh/ruff/main/" in pinned  # other repos' links are left alone
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "/tree/main/docs" in project
    assert not re.search(r"ablift/ablift/(?:blob|tree)/main/", pin(project, "v9.9.9"))
    workflow = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
    pin_step = workflow.index("scripts/pin_readme_links.py")
    assert pin_step < workflow.index("uv build"), "pin the README before building"


def test_state_lock_file_is_on_every_agent_surface() -> None:
    """`--state` leaves a hidden file behind, so agents must be told it is expected."""
    from ablift.schemas import (
        build_bayesian_state_schema,
        build_group_sequential_state_schema,
        build_sequential_state_schema,
    )

    for path in [ROOT / "docs" / "agents.md", ROOT / "docs" / "methods.md"]:
        assert ".<name>.lock" in path.read_text(encoding="utf-8"), path.name
    assert any(".<name>.lock" in p.read_text(encoding="utf-8") for p in SKILL_FILES)
    for build in (
        build_sequential_state_schema,
        build_group_sequential_state_schema,
        build_bayesian_state_schema,
    ):
        assert ".<name>.lock" in build()["description"], build.__name__


def test_every_risk_flag_is_documented_for_agents() -> None:
    """A flag an agent has never heard of is one it ignores."""
    flags = {
        flag
        for path in (ROOT / "ablift").glob("*.py")
        for flag in re.findall(r'flags\.append\(\s*"([a-z_]+)"', path.read_text(encoding="utf-8"))
    }
    assert {"srm_detected", "blank_outcomes", "pre_trend_violation"} <= flags
    agents = (ROOT / "docs" / "agents.md").read_text(encoding="utf-8")
    missing = sorted(f for f in flags if f"`{f}`" not in agents)
    assert not missing, f"docs/agents.md does not name these risk flags: {missing}"


def _exit_codes_listed(path: Path) -> set[int]:
    """The codes in the table under the page's "Exit codes" heading."""
    text = path.read_text(encoding="utf-8")
    section = re.split(r"^#+ Exit codes\n", text, maxsplit=1, flags=re.M)[1]
    section = re.split(r"^#+ ", section, maxsplit=1, flags=re.M)[0]
    return {int(code) for code in re.findall(r"^\| `(\d+)` \|", section, flags=re.M)}


def test_stability_note_matches_the_code() -> None:
    """docs/stability.md promises these exit codes and this schema_version for all of 1.x."""
    from ablift.models import SCHEMA_VERSION

    note = ROOT / "docs" / "stability.md"
    promised = _exit_codes_listed(note)
    assert promised == _exit_codes_listed(ROOT / "docs" / "agents.md")
    # Click exits 1 on ClickException and 2 on UsageError; ablift's own exits are literals.
    used = {0, click.ClickException.exit_code, click.UsageError.exit_code}
    for path in (ROOT / "ablift").glob("*.py"):
        source = path.read_text(encoding="utf-8")
        used |= {int(c) for c in re.findall(r"(?:[Ee]xit\(|exit_code\s*=\s*)(\d+)", source)}
    assert used <= promised, f"exit codes missing from docs/stability.md: {sorted(used - promised)}"
    assert f'"schema_version": "{SCHEMA_VERSION}"' in note.read_text(encoding="utf-8")


def test_every_schema_name_is_listed_for_agents() -> None:
    from ablift.cli import SCHEMA_NAMES

    agents = (ROOT / "docs" / "agents.md").read_text(encoding="utf-8")
    missing = [n for n in SCHEMA_NAMES if f"ablift schema {n}\n" not in agents]
    assert not missing, f"docs/agents.md schema list is missing: {missing}"


FRAGMENT_MAX_WORDS = 60


def test_changelog_and_fragments_formatting() -> None:
    """Catch Markdown/towncrier slips: RST double-backticks, duplicated issue links, long fragments."""
    errors: list[str] = []
    changelog = ROOT / "CHANGELOG.md"
    in_fence = False
    for lineno, line in enumerate(changelog.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if "``" in line:
            errors.append(f"CHANGELOG.md:{lineno}: RST double-backticks in Markdown")
        if re.search(r"\(#(\d+)\)\.?\s*\(\[#\1\]", line):
            errors.append(f"CHANGELOG.md:{lineno}: duplicated issue link")

    for frag in sorted((ROOT / "changes").glob("*.md")):
        if frag.name == "README.md":
            continue
        text = frag.read_text(encoding="utf-8")
        in_fence = False
        for lineno, line in enumerate(text.splitlines(), 1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            if "``" in line:
                errors.append(f"changes/{frag.name}:{lineno}: RST double-backticks in Markdown")
        words = len(re.sub(r"```.*?```", "", text, flags=re.S).split())
        if words > FRAGMENT_MAX_WORDS:
            errors.append(
                f"changes/{frag.name}: {words} words; keep fragments to one or two sentences"
                f" ({FRAGMENT_MAX_WORDS} words at most) and leave detail to docs/"
            )
        m = re.match(r"^(\d+)\.", frag.name)
        if m:
            issue = m.group(1)
            if re.search(rf"\(#{issue}\)|\[#{issue}\]", text):
                errors.append(
                    f"changes/{frag.name}: drop (#{issue}) — towncrier appends the issue link"
                )

    assert not errors, "Changelog formatting errors:\n" + "\n".join(errors)

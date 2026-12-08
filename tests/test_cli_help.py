"""`--help` for commands with many options lists them under section headings."""

import re
import unittest

import click
from click.testing import CliRunner

from ablift.cli import ANALYZE_EPILOG, SCHEMA_NAMES, SectionedCommand, SectionedOption, cli

SECTIONED_COMMANDS = ("analyze", "duration")


def _sections(help_text: str) -> dict[str, list[str]]:
    """Map each ``Heading:`` in ``--help`` output to the long flags listed under it."""
    sections: dict[str, list[str]] = {}
    current = None
    for line in help_text.splitlines():
        heading = re.fullmatch(r"(\S.*):", line)
        if heading:
            current = heading.group(1)
            sections[current] = []
        elif current is not None and (flag := re.match(r"\s{2}(--[\w-]+)", line)):
            sections[current].append(flag.group(1))
    return sections


class SectionedHelpTests(unittest.TestCase):
    def help_sections(self, command: str) -> dict[str, list[str]]:
        result = CliRunner().invoke(cli, [command, "--help"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertNotIn("\nOptions:\n  --input", result.output)
        return _sections(result.output.split("Examples:")[0])

    def test_every_option_declares_a_section_and_is_listed_once(self):
        # A new analyze/duration option must use `_option(SECTION, ...)`, not `click.option`.
        for name in SECTIONED_COMMANDS:
            command = cli.commands[name]
            self.assertIsInstance(command, SectionedCommand)
            listed = [f for flags in self.help_sections(name).values() for f in flags]
            with self.subTest(command=name):
                for param in command.params:
                    if not isinstance(param, click.Option):
                        continue
                    self.assertIsInstance(param, SectionedOption, param.opts)
                    self.assertEqual(listed.count(param.opts[0]), 1, param.opts)


class HelpHygieneTests(unittest.TestCase):
    def test_analyze_epilog_examples_pass_explicit_method(self):
        method_param = next(p for p in cli.commands["analyze"].params if p.name == "method")
        assert isinstance(method_param.type, click.Choice)
        valid_methods = set(method_param.type.choices)

        analyze_examples = [
            line.strip()
            for line in ANALYZE_EPILOG.splitlines()
            if re.search(r"(^|\|\s*)ablift analyze\b", line.strip())
        ]
        self.assertTrue(analyze_examples, "expected analyze examples in ANALYZE_EPILOG")
        missing: list[str] = []
        invalid: list[str] = []
        for cmd in analyze_examples:
            match = re.search(r"--method(?:=|\s+)([\w-]+)", cmd)
            if match is None:
                missing.append(cmd)
            elif match.group(1) not in valid_methods:
                invalid.append(cmd)
        self.assertEqual(
            missing,
            [],
            "ANALYZE_EPILOG examples must pass an explicit --method:\n" + "\n".join(missing),
        )
        self.assertEqual(invalid, [], "ANALYZE_EPILOG examples use unknown --method")

    def test_analyze_method_help_marks_implicit_fallback_deprecated(self):
        method_param = next(p for p in cli.commands["analyze"].params if p.name == "method")
        assert isinstance(method_param, click.Option)
        help_text = (method_param.help or "").lower()
        self.assertIn("deprecated", help_text)
        self.assertIn("1.0", help_text)

    def test_did_report_help_states_output_requirement(self):
        result = CliRunner().invoke(cli, ["did", "--help"])
        self.assertEqual(result.exit_code, 0, result.output)
        normalized = " ".join(result.output.split())
        self.assertIn("(requires --output FILE for the JSON)", normalized)

    def test_schema_epilog_matches_schema_names(self):
        result = CliRunner().invoke(cli, ["schema", "--help"])
        self.assertEqual(result.exit_code, 0, result.output)
        examples = result.output.split("Examples:", 1)[1]
        listed = [
            match.group(1)
            for line in examples.splitlines()
            if (match := re.fullmatch(r"\s*ablift schema ([a-z][a-z-]*)\s*", line))
        ]
        self.assertEqual(listed, list(SCHEMA_NAMES))


if __name__ == "__main__":
    unittest.main()


def test_root_help_names_every_method_and_fits_80_columns():
    result = CliRunner().invoke(cli, ["--help"], terminal_width=80)
    assert result.exit_code == 0, result.output
    commands = result.output.split("Commands:")[1]
    assert "..." not in commands, commands
    method = next(p for p in cli.commands["analyze"].params if p.name == "method")
    assert isinstance(method.type, click.Choice)
    flat = " ".join(result.output.split()).lower()
    for choice in method.type.choices:
        name = "fixed-horizon" if choice == "fixed" else str(choice)
        assert name in flat, choice

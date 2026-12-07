"""`--help` for commands with many options lists them under section headings."""

import re
import unittest

import click
from click.testing import CliRunner

from ablift.cli import SectionedCommand, SectionedOption, cli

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


if __name__ == "__main__":
    unittest.main()

"""`--help` for commands with many options lists them under section headings."""

import re
import unittest

import click
from click.testing import CliRunner

from ablift.cli import HELP_SECTIONS, SectionedCommand, SectionedOption, _option, cli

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

    def test_analyze_help_groups_options_under_headings(self):
        sections = self.help_sections("analyze")
        self.assertEqual(
            list(sections),
            [
                "Input/Output",
                "Method",
                "Fixed and sequential",
                "Sequential",
                "Group-sequential",
                "Bayesian",
                "Variance reduction",
                "Robustness",
                "Recommendations",
                "Options",
            ],
        )
        self.assertIn("--input", sections["Input/Output"])
        self.assertIn("--report", sections["Input/Output"])
        self.assertIn("--stratum-column", sections["Method"])
        self.assertEqual(sections["Fixed and sequential"], ["--correction"])
        self.assertEqual(sections["Sequential"], ["--sequential-tau", "--state", "--force"])
        self.assertEqual(sections["Group-sequential"], ["--max-n-total", "--spending"])
        self.assertEqual(
            sections["Bayesian"],
            ["--samples", "--random-seed", "--prior-beta", "--prior-nig", "--rope"],
        )
        self.assertEqual(
            sections["Variance reduction"],
            ["--covariate-column", "--cuped-folds", "--cuped-missing"],
        )
        self.assertEqual(
            sections["Robustness"], ["--winsorize", "--winsorize-covariates", "--bootstrap-samples"]
        )
        self.assertEqual(
            sections["Recommendations"],
            [
                "--recommend",
                "--prob-threshold",
                "--max-expected-loss",
                "--max-relative-expected-loss",
            ],
        )
        self.assertEqual(sections["Options"], ["--help"])

    def test_duration_help_groups_options_under_headings(self):
        sections = self.help_sections("duration")
        self.assertEqual(
            list(sections),
            [
                "Input/Output",
                "Method",
                "Planning assumptions",
                "Fixed and sequential",
                "Sequential",
                "Group-sequential",
                "Bayesian",
                "Options",
            ],
        )
        self.assertEqual(sections["Group-sequential"], ["--looks", "--spending"])
        self.assertEqual(sections["Method"], ["--metric", "--method"])
        self.assertIn("--cuped-r-squared", sections["Planning assumptions"])
        self.assertEqual(sections["Fixed and sequential"], ["--alpha", "--power"])
        self.assertIn("--assurance-target", sections["Bayesian"])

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

    def test_unknown_section_is_rejected_at_definition(self):
        with self.assertRaisesRegex(ValueError, "Unknown help section"):
            _option("Misc", "--x")(click.Command("demo", callback=lambda **_: None))

    def test_sections_have_unique_titles(self):
        self.assertEqual(len(set(HELP_SECTIONS)), len(HELP_SECTIONS))


if __name__ == "__main__":
    unittest.main()

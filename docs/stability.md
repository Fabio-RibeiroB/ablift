# What 1.x keeps stable

From 1.0, ablift uses [semantic versioning](https://semver.org/): a patch release fixes bugs, a minor release adds features, and a breaking change waits for 2.0. This page says what counts as breaking for JSON, flags, exit codes and the statistics. A bug fix is not a breaking change, even when it changes a result or turns a wrong result into an error (see [Statistics](#statistics)).

## JSON

Every JSON result carries `"schema_version": "1"` through 1.x.

- A minor release can add output fields, optional input fields, `risk_flags` values and schemas to `ablift schema`. Read the fields you use and ignore the rest. A new gating `risk_flags` value can change `recommendation` or `--aa` on data that fails the new check.
- Removing or renaming a field or a `risk_flags` value, or changing a field's type or meaning, is breaking.
- `ablift schema` describes the release you run, and its schemas reject fields they do not list. If you validate output against a saved schema, regenerate it when you upgrade.
- JSON input that works in one 1.x release works in every later one and keeps its `input_hash`, and a later release continues a `--state` file that an earlier one wrote. Input that uses a newer field fails on an older release.

## Commands and flags

Every command, flag, accepted value and `[tool.ablift]` key keeps working, with the same default, through 1.x. A minor release can add new ones. Removing or renaming one, or changing what it does or its default, is breaking.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Success, whatever the result: a failed SRM or A/A check, any `risk_flags` value and any `recommendation` still exit `0`. Read the JSON. |
| `1` | Invalid input, settings or `--state` file, or an output that cannot be written. `doctor --strict` also exits `1` when a check fails. |
| `2` | An invalid invocation, such as an unknown option, a missing input path, no method for `analyze`, or flags that conflict or do not apply. |

These codes and their meanings hold through 1.x, and [Exit codes](agents.md#exit-codes) lists which error gets which code. An error that exits with the wrong code for these meanings is a bug, and its fix can ship in a patch release.

## Statistics

The same input and settings give the same numbers in every 1.x release, apart from bug fixes, floating-point rounding and Monte Carlo error.

- Defaults stay as they are, including the [priors](methods.md#bayesian-priors-and-rope) (`Beta(1, 1)` for `conversion_rate`, the Jeffreys reference prior for `arpu` and CUPED), `alpha`, the default correction, the default `sequential_tau` rule, the `--recommend` thresholds and the SRM threshold. Changing a default is breaking, even when the new default would be better.
- Fixing a wrong number is a patch. A number is wrong when it disagrees with the method as [documented](methods.md), or with an independent reference for that method (`scipy`, `statsmodels` or a closed form). The fix can change estimates, intervals, `significant` and `recommendation`, or replace the number with an error, or with `null` and a `null_reason`.
- Each fix that changes results has an entry under Fixed in the [changelog](../CHANGELOG.md) saying which results change and what to do, such as rerunning an analysis. The summary at the top of that release lists it among the changes to act on when upgrading.
- Results can differ in the last digits between releases. Results that use `--random-seed` (`bayesian`, `--bootstrap-samples`, `--cuped-folds`) repeat exactly on one install, but another ablift or NumPy version can move them within sampling error.

## Not covered

- The Python API: `ablift.analyze`, `ablift.parse_payload` and every other name in the package can change in any release. For a stable interface, run the CLI and read its JSON.
- Text for people: the Markdown report (`--report`, `--text`), `--help`, the wording of `Error:` messages, and the sentences in `reason`, `rationale`, `null_reason` and `next_best_action`.

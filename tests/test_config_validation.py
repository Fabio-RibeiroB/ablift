"""Every command loads `[tool.ablift]` from ./pyproject.toml through one validator (#256)."""

import json
import re
from pathlib import Path

import pytest
from click.testing import CliRunner

from ablift.cli import cli
from ablift.cli_config import _CONFIG_KEY_TYPES

CSV = "variant,visitors,conversions\ncontrol,1000,40\nv1,1000,52\n"
JSON = {
    "variants": [
        {"name": "control", "visitors": 1000, "conversions": 40, "is_control": True},
        {"name": "v1", "visitors": 1000, "conversions": 52, "is_control": False},
    ]
}
COMMANDS = {
    "analyze-csv": ["analyze", "in.csv", "--method", "fixed"],
    "analyze-json": ["analyze", "in.json", "--method", "fixed"],
    "duration": [
        "duration",
        "--method",
        "fixed",
        "--baseline-rate",
        "0.04",
        "--relative-mde",
        "0.05",
        "--daily-traffic",
        "50000",
    ],
    "power": [
        "power",
        "--method",
        "fixed",
        "--baseline-rate",
        "0.04",
        "--relative-mde",
        "0.05",
        "--n-per-variant",
        "20000",
    ],
}

# The documented `[tool.ablift]` keys and the TOML types each accepts.
NUMBER = ("int", "float")
DOCUMENTED_KEYS = {
    "experiment_name": ("str",),
    "method": ("str",),
    "primary_metric": ("str",),
    "quantile": NUMBER,
    "alpha": NUMBER,
    "correction": ("str",),
    "secondary_correction": ("str",),
    "sequential_tau": NUMBER,
    "samples": ("int",),
    "random_seed": ("int",),
    "priors": ("table",),
    "rope": ("array", "table"),
    "relative_rope": ("array",),
    "non_inferiority_margin": NUMBER,
    "expected_split": ("array", "table"),
    "guardrails": ("array",),
    "secondary_metrics": ("array",),
    "decision_policy": ("table",),
    "decision_thresholds": ("table",),
    "columns": ("str", "table"),
    "cuped_r_squared": NUMBER,
    "cuped_folds": ("int",),
    "cuped_missing": ("str",),
    "winsorize": NUMBER,
    "winsorize_covariates": ("bool",),
    "bootstrap_samples": ("int",),
    "covariate_column": ("str",),
    "stratum_column": ("str",),
}
TOML_VALUES = {
    "str": '"x"',
    "int": "3",
    "float": "0.5",
    "bool": "true",
    "array": "[1, 2]",
    "table": "{ a = 1 }",
    "datetime": "1979-05-27T07:32:00Z",
}


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "in.csv").write_text(CSV, encoding="utf-8")
    (tmp_path / "in.json").write_text(json.dumps(JSON), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(project: Path, body: str, args: list[str]):
    path = project / "pyproject.toml"
    path.write_text(body, encoding="utf-8")
    result = CliRunner().invoke(cli, args)
    if result.exception is not None and not isinstance(result.exception, SystemExit):
        raise AssertionError(f"traceback for {body!r}: {result.exception!r}")
    return result, str(path)


def assert_config_error(result, path: str, key: str) -> None:
    assert result.exit_code == 1, result.output
    assert path in result.output
    assert key in result.output
    assert "--no-config" in result.output


@pytest.mark.parametrize("command", COMMANDS)
@pytest.mark.parametrize(
    ("body", "key"),
    [
        ("[tool.ablift]\ncuped_r_squared = 0.4\n[tool.ablift.decision_policy\n", "pyproject"),
        ("tool = 5\n", "tool"),
        ('[tool]\nablift = "x"\n', "tool.ablift"),
        ('[tool.ablift]\nmethd = "fixed"\n', "methd"),
        ("[tool.ablift]\nexperiment_name = [1, 2]\n", "experiment_name"),
    ],
)
def test_bad_config_exits_1_naming_file_key_and_no_config(project, command, body, key):
    result, path = run(project, body, COMMANDS[command])
    assert_config_error(result, path, key)
    bypassed = CliRunner().invoke(cli, [*COMMANDS[command], "--no-config"])
    assert bypassed.exit_code == 0, bypassed.output


@pytest.mark.parametrize("command", ["duration", "power"])
def test_planning_still_reads_cuped_r_squared(project, command):
    plain = CliRunner().invoke(cli, COMMANDS[command])
    result, _ = run(project, "[tool.ablift]\ncuped_r_squared = 0.4\n", COMMANDS[command])
    assert result.exit_code == 0, result.output
    assert plain.exit_code == 0, plain.output
    assert json.loads(result.stdout) != json.loads(plain.stdout)


@pytest.mark.parametrize("command", ["analyze-csv", "analyze-json", "duration"])
@pytest.mark.parametrize("key", DOCUMENTED_KEYS)
def test_fuzz_value_types_for_every_documented_key(project, command, key):
    for kind, literal in TOML_VALUES.items():
        result, path = run(project, f"[tool.ablift]\n{key} = {literal}\n", COMMANDS[command])
        if kind in DOCUMENTED_KEYS[key]:
            assert result.exit_code in (0, 1, 2), result.output
            assert "has unknown key" not in result.output, result.output
        else:
            assert_config_error(result, path, key)


@pytest.mark.parametrize("command", COMMANDS)
def test_non_utf8_config_is_a_clean_error(project, command):
    path = project / "pyproject.toml"
    path.write_bytes(b"# caf\xe9\n[tool.ablift]\n")
    result = CliRunner().invoke(cli, COMMANDS[command])
    assert_config_error(result, str(path), "could not read it")


@pytest.mark.parametrize("command", COMMANDS)
def test_integer_too_large_for_a_float_is_a_clean_error(project, command):
    body = f"[tool.ablift]\ncuped_r_squared = 1{'0' * 400}\n"
    result, path = run(project, body, COMMANDS[command])
    assert_config_error(result, path, "cuped_r_squared")


@pytest.mark.parametrize("command", ["duration", "power"])
def test_no_config_lets_output_replace_the_unread_pyproject(project, command):
    args = [*COMMANDS[command], "--no-config", "--output", "pyproject.toml"]
    result, path = run(project, "[tool.ablift]\n", args)
    assert result.exit_code == 0, result.output
    assert json.loads(Path(path).read_text(encoding="utf-8"))["schema_version"]


def test_unknown_key_suggests_the_close_match(project):
    body = '[tool.ablift]\nmethd = "fixed"\nbogus_zzz = 1\n'
    result, path = run(project, body, COMMANDS["analyze-csv"])
    assert_config_error(result, path, "'methd' (did you mean 'method'?)")
    assert "'bogus_zzz'" in result.output
    assert "'bogus_zzz' (did you mean" not in result.output


def test_docs_list_exactly_the_accepted_keys():
    assert DOCUMENTED_KEYS == _CONFIG_KEY_TYPES
    docs = (Path(__file__).parents[1] / "docs" / "inputs.md").read_text(encoding="utf-8")
    paragraph = docs.split("The keys and the value types they take are ")[1].split(". Each value")[
        0
    ]
    assert set(re.findall(r"`(\w+)`", paragraph)) == set(_CONFIG_KEY_TYPES)

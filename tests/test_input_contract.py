"""The analyze JSON input contract: whatever the published schema rejects, ``analyze`` rejects.

``ablift schema analyze-input`` is the contract agents code against. Issue #155 showed the
parser accepting inputs the schema forbids and computing wrong answers from them. This test
mutates schema-valid inputs one field at a time, keeps the mutants the schema itself rejects,
and requires ``analyze`` to reject every one with a clean error (exit 1 or 2, no traceback).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from typing import Any

import pytest
from click.testing import CliRunner
from test_schema import validate_json_schema

from ablift.cli import cli
from ablift.cli_config import example_payload
from ablift.schemas import get_schema

SCHEMA = get_schema("analyze-input")


def _conversion(method: str) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "experiment_name": f"conversion_{method}",
        "method": method,
        "primary_metric": "conversion_rate",
        "alpha": 0.05,
        "variants": [
            {"name": "control", "visitors": 4000, "conversions": 200, "is_control": True},
            {"name": "t", "visitors": 4000, "conversions": 240, "is_control": False},
        ],
        "expected_split": [0.5, 0.5],
        "decision_policy": {"enabled": True},
    }
    if method == "bayesian":
        payload |= {
            "samples": 2000,
            "random_seed": 3,
            "decision_policy": {"enabled": True, "max_relative_expected_loss": 0.01},
            "rope": [-0.005, 0.005],
        }
    else:
        payload["correction"] = "holm"
    if method == "sequential":
        payload["sequential_tau"] = 0.005
    return payload


def _arpu() -> dict[str, Any]:
    return {
        "method": "fixed",
        "primary_metric": "arpu",
        "variants": [
            {
                "name": "control",
                "visitors": 1000,
                "revenue_sum": 5000.0,
                "revenue_sum_squares": 60000.0,
                "is_control": True,
            },
            {"name": "t", "visitors": 1000, "revenue_sum": 5300.0, "revenue_sum_squares": 64000.0},
        ],
    }


def _ratio() -> dict[str, Any]:
    def arm(name: str, num: float, control: bool = False) -> dict[str, Any]:
        return {
            "name": name,
            "visitors": 500,
            "numerator_sum": num,
            "numerator_sum_squares": num * num / 500 * 1.5,
            "denominator_sum": 1500.0,
            "denominator_sum_squares": 1500.0**2 / 500 * 1.2,
            "numerator_denominator_sum": num * 1500.0 / 500 * 1.1,
            "is_control": control,
        }

    return {
        "method": "fixed",
        "primary_metric": "ratio",
        "variants": [arm("control", 300.0, True), arm("t", 330.0)],
    }


def _small_example() -> dict[str, Any]:
    payload = example_payload()
    payload["samples"] = 2000
    return payload


SEEDS = {
    "example-input": _small_example,
    "bayesian": lambda: _conversion("bayesian"),
    "fixed": lambda: _conversion("fixed"),
    "sequential": lambda: _conversion("sequential"),
    "arpu": _arpu,
    "ratio": _ratio,
}

# Replacement values tried at every field; the schema decides which ones are violations.
_PALETTE: tuple[Any, ...] = (None, True, "x", "", -1, 0, 1.5, 1e400, [], {}, [1])
_UNKNOWN_KEY = "zz_unknown_field"


def _paths(node: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    if isinstance(node, dict):
        for key, child in node.items():
            yield (*path, key)
            yield from _paths(child, (*path, key))
    elif isinstance(node, list):
        for idx, child in enumerate(node):
            yield (*path, idx)
            yield from _paths(child, (*path, idx))


def _containers(node: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    if isinstance(node, dict):
        yield path
        for key, child in node.items():
            yield from _containers(child, (*path, key))
    elif isinstance(node, list):
        for idx, child in enumerate(node):
            yield from _containers(child, (*path, idx))


def _get(node: Any, path: tuple[Any, ...]) -> Any:
    for step in path:
        node = node[step]
    return node


def _mutants(seed: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    for path in _paths(seed):
        parent_path, leaf = path[:-1], path[-1]
        for value in _PALETTE:
            mutant = copy.deepcopy(seed)
            _get(mutant, parent_path)[leaf] = value
            yield f"{'.'.join(map(str, path))}={value!r}", mutant
        if isinstance(leaf, str):
            mutant = copy.deepcopy(seed)
            del _get(mutant, parent_path)[leaf]
            yield f"del {'.'.join(map(str, path))}", mutant
    for path in _containers(seed):
        mutant = copy.deepcopy(seed)
        _get(mutant, path)[_UNKNOWN_KEY] = 1
        yield f"{'.'.join(map(str, path)) or '$'}+{_UNKNOWN_KEY}", mutant


def _split_mutants() -> tuple[list[tuple[str, str, Any]], list[tuple[str, str, Any]]]:
    """(schema-invalid, schema-valid) mutants of every seed."""
    invalid, valid = [], []
    for seed_name, build in SEEDS.items():
        for label, mutant in _mutants(build()):
            bucket = invalid if validate_json_schema(mutant, SCHEMA) else valid
            bucket.append((seed_name, label, mutant))
    return invalid, valid


def _analyze(payload: Any):
    # allow_nan keeps 1e400 (inf) in the text, as a careless exporter would write it.
    raw = json.dumps(payload, allow_nan=True)
    return CliRunner().invoke(cli, ["analyze", "-", "--no-config"], input=raw)


@pytest.mark.parametrize("seed_name", SEEDS)
def test_seed_is_schema_valid_and_accepted(seed_name):
    seed = SEEDS[seed_name]()
    assert validate_json_schema(seed, SCHEMA) == []
    result = _analyze(seed)
    assert result.exit_code == 0, result.output


CASES, VALID_CASES = _split_mutants()


def test_mutation_set_is_large_enough_to_mean_something():
    assert len(CASES) > 500
    assert len(VALID_CASES) > 50


@pytest.mark.slow
@pytest.mark.parametrize(
    ("seed_name", "label", "mutant"),
    CASES,
    ids=[f"{seed}:{label}" for seed, label, _ in CASES],
)
def test_analyze_rejects_what_the_schema_rejects(seed_name, label, mutant):
    result = _analyze(mutant)
    assert isinstance(result.exception, SystemExit), (
        f"{seed_name} {label}: traceback {result.exception!r}"
    )
    assert result.exit_code in (1, 2), (
        f"{seed_name} {label}: schema rejects it, analyze accepted it (exit 0). "
        f"Schema says: {validate_json_schema(mutant, SCHEMA)[:2]}"
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("seed_name", "label", "mutant"),
    VALID_CASES,
    ids=[f"{seed}:{label}" for seed, label, _ in VALID_CASES],
)
def test_schema_valid_input_never_crashes(seed_name, label, mutant):
    # The schema cannot express every rule (conversions <= visitors, one control arm), so a
    # schema-valid input may still be rejected, but always as a clean error.
    result = _analyze(mutant)
    assert isinstance(result.exception, SystemExit) or result.exception is None, (
        f"{seed_name} {label}: traceback {result.exception!r}"
    )


@pytest.mark.parametrize(
    "field",
    ["experiment_name", "method", "primary_metric", "alpha", "guardrails", "secondary_metrics"],
)
def test_null_optional_setting_means_the_default(field):
    # The schema allows null for optional settings; analyze must read it as "use the default".
    seed = SEEDS["fixed"]()
    seed.pop("correction")
    without = _analyze({k: v for k, v in seed.items() if k != field})
    with_null = _analyze({**seed, field: None})
    assert validate_json_schema({**seed, field: None}, SCHEMA) == []
    assert with_null.exit_code == 0, with_null.output
    a, b = json.loads(with_null.output), json.loads(without.output)
    for d in (a, b):
        d["analysis_settings"].pop("run_at")
    assert a == b

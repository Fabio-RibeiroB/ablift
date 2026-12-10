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


def _conv_arm(name: str, conversions: int, control: bool = False, **extra: Any) -> dict[str, Any]:
    return {
        "name": name,
        "visitors": 4000,
        "conversions": conversions,
        "is_control": control,
        **extra,
    }


def _strata_fixed() -> dict[str, Any]:
    return {
        "method": "fixed",
        "correction": "holm",
        "strata": [
            {"name": "mobile", "variants": [_conv_arm("control", 200, True), _conv_arm("t", 240)]},
            {"name": "desktop", "variants": [_conv_arm("control", 300, True), _conv_arm("t", 310)]},
        ],
    }


def _strata_arpu_bayesian() -> dict[str, Any]:
    def arm(name: str, total: float, control: bool = False) -> dict[str, Any]:
        return {
            "name": name,
            "visitors": 1000,
            "revenue_sum": total,
            "revenue_sum_squares": total * total / 1000 * 2.0,
            "is_control": control,
        }

    return {
        "method": "bayesian",
        "primary_metric": "arpu",
        "samples": 2000,
        "strata": [
            {"name": "s1", "variants": [arm("control", 5000.0, True), arm("t", 5200.0)]},
            {"name": "s2", "variants": [arm("control", 6000.0, True), arm("t", 6100.0)]},
        ],
    }


def _cuped_single() -> dict[str, Any]:
    def arm(name: str, total: float, control: bool = False) -> dict[str, Any]:
        return {
            "name": name,
            "visitors": 1000,
            "revenue_sum": total,
            "revenue_sum_squares": 60000.0,
            "covariate_sum": 4000.0,
            "covariate_sum_squares": 40000.0,
            "outcome_covariate_sum": 30000.0 + total,
            "is_control": control,
        }

    return {
        "method": "fixed",
        "primary_metric": "arpu",
        "variants": [arm("control", 5000.0, True), arm("t", 5300.0)],
    }


def _cuped_multi() -> dict[str, Any]:
    def arm(name: str, total: float, control: bool = False) -> dict[str, Any]:
        return {
            "name": name,
            "visitors": 1000,
            "revenue_sum": total,
            "revenue_sum_squares": 60000.0,
            "covariate_sums": [4000.0, 2000.0],
            "covariate_gram": [[40000.0, 9000.0], [9000.0, 10000.0]],
            "outcome_covariate_sums": [30000.0 + total, 12000.0],
            "is_control": control,
        }

    return {
        "method": "bayesian",
        "primary_metric": "arpu",
        "samples": 2000,
        "covariate_names": ["pre_spend", "pre_sessions"],
        "variants": [arm("control", 5000.0, True), arm("t", 5300.0)],
    }


def _bayesian_priors_thresholds() -> dict[str, Any]:
    return {
        "method": "bayesian",
        "samples": 2000,
        "random_seed": 1,
        "look_id": "look-1",
        "priors": {"beta": {"alpha_prior": 2.0, "beta_prior": 40.0}},
        "decision_thresholds": {"bayes_prob_beats_control": 0.9, "max_expected_loss": 0.002},
        "rope": [-0.002, 0.002],
        "expected_split": [0.5, 0.5],
        "variants": [_conv_arm("control", 200, True), _conv_arm("t", 240)],
    }


def _arpu_nig_prior() -> dict[str, Any]:
    payload = _arpu()
    payload |= {
        "method": "bayesian",
        "samples": 2000,
        "priors": {"nig": {"mu0": 5.0, "kappa0": 1.0, "alpha0": 2.0, "beta0": 50.0}},
    }
    return payload


def _sequential_guardrails() -> dict[str, Any]:
    return {
        "method": "sequential",
        "sequential_tau": 0.005,
        "look_id": "w3",
        "decision_policy": {"enabled": True},
        "variants": [
            _conv_arm("control", 200, True, expected_share=0.5),
            _conv_arm("t", 240, expected_share=0.5),
            _conv_arm("u", 230, expected_share=0.0001),
        ],
        "guardrails": [
            {
                "name": "g_stat",
                "metric": "arpu",
                "direction": "increase",
                "max_relative_change": 0.02,
                "sequential_tau": 0.1,
                "variants": [
                    {"name": "control", "revenue_sum": 5000.0, "revenue_sum_squares": 60000.0},
                    {
                        "name": "t",
                        "visitors": 4000,
                        "is_control": False,
                        "revenue_sum": 5100.0,
                        "revenue_sum_squares": 61000.0,
                    },
                    {"name": "u", "revenue_sum": 5050.0, "revenue_sum_squares": 60500.0},
                ],
            },
            {
                "name": "g_thr",
                "control": 1.0,
                "treatment": 1.01,
                "direction": "decrease",
                "max_relative_change": 0.05,
            },
        ],
        "secondary_metrics": [
            {
                "name": "s",
                "metric": "conversion_rate",
                "sequential_tau": 0.01,
                "variants": [
                    {"name": "control", "conversions": 50},
                    {"name": "t", "conversions": 55},
                    {"name": "u", "conversions": 52},
                ],
            }
        ],
    }


SEEDS = {
    "example-input": example_payload,
    "bayesian": lambda: _conversion("bayesian"),
    "fixed": lambda: _conversion("fixed"),
    "sequential": lambda: _conversion("sequential"),
    "arpu": _arpu,
    "ratio": _ratio,
    "strata-fixed": _strata_fixed,
    "strata-arpu-bayesian": _strata_arpu_bayesian,
    "cuped-single": _cuped_single,
    "cuped-multi": _cuped_multi,
    "bayesian-priors-thresholds": _bayesian_priors_thresholds,
    "arpu-nig-prior": _arpu_nig_prior,
    "sequential-guardrails": _sequential_guardrails,
}

# Replacement values tried at every field; the schema decides which ones are violations.
_PALETTE: tuple[Any, ...] = (None, True, "x", "", -1, 0, 1.5, 2.0, 1e400, [], {}, [1])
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


def _mutants(seed: dict[str, Any], *, add_top_level: bool) -> Iterator[tuple[str, Any]]:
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
    if not add_top_level:
        return
    # Optional top-level settings the seed leaves out, added with each palette value.
    for key in sorted(set(SCHEMA["properties"]) - set(seed)):
        for value in _PALETTE:
            yield f"+{key}={value!r}", {**copy.deepcopy(seed), key: value}


# Some top-level settings only take effect under one method, so one seed per method also
# tries every optional top-level key it leaves out.
_ADD_TOP_LEVEL = {"bayesian", "fixed", "sequential-guardrails"}


def _split_mutants(seed_name: str) -> tuple[list[tuple[str, Any]], list[tuple[str, Any]]]:
    """(schema-invalid, schema-valid) mutants of one seed."""
    invalid, valid = [], []
    mutants = _mutants(SEEDS[seed_name](), add_top_level=seed_name in _ADD_TOP_LEVEL)
    for label, mutant in mutants:
        bucket = invalid if validate_json_schema(mutant, SCHEMA) else valid
        bucket.append((label, mutant))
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


def test_mutation_set_is_large_enough_to_mean_something():
    split = [_split_mutants(name) for name in MUTATED_SEEDS]
    assert sum(len(invalid) for invalid, _ in split) > 500
    assert sum(len(valid) for _, valid in split) > 50


# Each seed covers a distinct part of the schema; seeds that only repeat another seed's
# fields (plain sequential, the bundled example, plain arpu) are not mutated.
MUTATED_SEEDS = (
    "bayesian",
    "fixed",
    "ratio",
    "strata-fixed",
    "strata-arpu-bayesian",
    "cuped-single",
    "cuped-multi",
    "bayesian-priors-thresholds",
    "arpu-nig-prior",
    "sequential-guardrails",
)


@pytest.mark.parametrize("seed_name", MUTATED_SEEDS)
def test_analyze_rejects_what_the_schema_rejects(seed_name):
    invalid, _ = _split_mutants(seed_name)
    failures = []
    for label, mutant in invalid:
        result = _analyze(mutant)
        if not isinstance(result.exception, SystemExit):
            failures.append(f"{label}: traceback {result.exception!r}")
        elif result.exit_code not in (1, 2):
            failures.append(
                f"{label}: schema rejects it, analyze accepted it (exit 0). "
                f"Schema says: {validate_json_schema(mutant, SCHEMA)[:2]}"
            )
    assert not failures, f"{len(failures)} of {len(invalid)} mutants:\n" + "\n".join(failures)


@pytest.mark.parametrize("seed_name", MUTATED_SEEDS)
def test_schema_valid_input_never_crashes(seed_name):
    # The schema cannot express every rule (conversions <= visitors, one control arm), so a
    # schema-valid input may still be rejected, but always as a clean error.
    _, valid = _split_mutants(seed_name)
    failures = [
        f"{label}: traceback {result.exception!r}"
        for label, mutant in valid
        if not isinstance((result := _analyze(mutant)).exception, SystemExit)
        and result.exception is not None
    ]
    assert not failures, "\n".join(failures)


_NULLABLE_PATHS: tuple[tuple[str, tuple[Any, ...]], ...] = (
    ("fixed", ("experiment_name",)),
    ("fixed", ("method",)),
    ("fixed", ("primary_metric",)),
    ("fixed", ("alpha",)),
    ("bayesian", ("samples",)),
    ("bayesian", ("random_seed",)),
    ("bayesian", ("decision_policy", "max_relative_expected_loss")),
    ("bayesian-priors-thresholds", ("decision_thresholds", "max_expected_loss")),
    ("bayesian-priors-thresholds", ("decision_thresholds", "bayes_prob_beats_control")),
    ("sequential-guardrails", ("guardrails",)),
    ("sequential-guardrails", ("secondary_metrics",)),
    ("sequential-guardrails", ("guardrails", 0, "variants", 1, "visitors")),
    ("sequential-guardrails", ("guardrails", 0, "variants", 1, "is_control")),
)


def _null_and_omitted(seed_name: str, path: tuple[Any, ...]) -> tuple[dict, dict]:
    seed = SEEDS[seed_name]()
    if path == ("method",):
        seed.pop("correction")  # parse_payload's default method, bayesian, takes no correction
    with_null, without = copy.deepcopy(seed), copy.deepcopy(seed)
    _get(with_null, path[:-1])[path[-1]] = None
    del _get(without, path[:-1])[path[-1]]
    return with_null, without


@pytest.mark.parametrize(("seed_name", "path"), _NULLABLE_PATHS, ids=lambda p: str(p))
def test_null_means_the_same_as_leaving_the_field_out(seed_name, path):
    with_null, without = _null_and_omitted(seed_name, path)
    assert validate_json_schema(with_null, SCHEMA) == []
    a, b = _analyze(with_null), _analyze(without)
    if path == ("method",):
        # The CLI has no default method: a null one is as missing as an absent one.
        assert a.exit_code == b.exit_code == 2, a.output
        assert a.stderr == b.stderr and "analyze needs a method" in a.stderr
        return
    assert a.exit_code == 0, a.output
    out_a, out_b = json.loads(a.stdout), json.loads(b.stdout)
    for d in (out_a, out_b):
        d["analysis_settings"].pop("run_at")
        d["analysis_settings"].pop("input_hash")
    assert out_a == out_b


@pytest.mark.parametrize(("seed_name", "path"), _NULLABLE_PATHS, ids=lambda p: str(p))
def test_null_means_omitted_through_the_python_api(seed_name, path):
    # The CLI drops nulls while merging config; parse_payload must not rely on that.
    from dataclasses import asdict

    from ablift.parsing import parse_payload, validate_input

    with_null, without = _null_and_omitted(seed_name, path)
    parsed_null, parsed_without = parse_payload(with_null), parse_payload(without)
    validate_input(parsed_null)
    assert asdict(parsed_null) == asdict(parsed_without)

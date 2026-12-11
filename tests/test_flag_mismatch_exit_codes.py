"""Exit codes for method and metric mismatches, and settings that would do nothing (#438).

A flag that does not apply to the method is an invocation error (exit 2); a setting from
the input file or ``[tool.ablift]`` that does not apply is an input error (exit 1). Either
way the run fails naming what to change, rather than ignoring the request.
"""

import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from click.testing import CliRunner, Result

from ablift.cli import cli

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
VARIANTS = [
    {"name": "control", "visitors": 1000, "conversions": 40, "is_control": True},
    {"name": "v1", "visitors": 1000, "conversions": 60, "is_control": False},
]
BAYESIAN_KEYS = {
    "bayes_prob_beats_control": 0.95,
    "max_expected_loss": 0.001,
    "max_relative_expected_loss": 0.01,
}


@contextmanager
def chdir(path: Path) -> Iterator[None]:
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def analyze(*args: str, cwd: Path | None = None, stdin: str | None = None) -> Result:
    if cwd is None:
        return CliRunner().invoke(cli, ["analyze", *args, "--no-config"], input=stdin)
    with chdir(cwd):
        return CliRunner().invoke(cli, ["analyze", *args], input=stdin)


def fails(result: Result, code: int, *needles: str) -> None:
    assert result.exit_code == code, result.output
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.stdout == ""
    for needle in needles:
        assert needle in result.stderr, result.stderr


def group_sequential(tmp_path: Path, *extra: str) -> Result:
    state = str(tmp_path / "gs.json")
    return analyze(
        str(EXAMPLES / "checkout_test.csv"),
        *("--method", "group-sequential", "--state", state, "--max-n-total", "50000"),
        *extra,
    )


# --- CLI flags that do not apply to the method: exit 2 ----------------------------------------


@pytest.mark.parametrize(
    ("flag", "needle"),
    [
        (("--recommend",), "--recommend"),
        (("--relative-rope", "0.05"), "--relative-rope"),
    ],
)
def test_group_sequential_rejects_flags_it_does_not_support(
    tmp_path: Path, flag: tuple[str, ...], needle: str
) -> None:
    fails(group_sequential(tmp_path, *flag), 2, needle, "group-sequential")
    assert not (tmp_path / "gs.json").exists()


def test_group_sequential_runs_without_those_flags(tmp_path: Path) -> None:
    for extra in ((), ("--no-recommend",), ("--rope", "0.005")):
        (tmp_path / "gs.json").unlink(missing_ok=True)
        result = group_sequential(tmp_path, *extra)
        assert result.exit_code == 0, result.output


@pytest.mark.parametrize("method", ["sequential", "bayesian", "group-sequential"])
def test_quantile_flag_needs_method_fixed(tmp_path: Path, method: str) -> None:
    state = ("--state", str(tmp_path / "s.json")) if method == "group-sequential" else ()
    result = analyze(
        str(EXAMPLES / "latency_rows.csv"),
        *("--method", method, "--primary-metric", "quantile", "--quantile", "0.95"),
        *("--columns", "variant=variant,outcome=latency_ms", *state),
    )
    fails(result, 2, "--primary-metric quantile", "--method fixed")
    assert not (tmp_path / "s.json").exists()


def test_quantile_flag_runs_with_method_fixed() -> None:
    result = analyze(
        str(EXAMPLES / "latency_rows.csv"),
        *("--method", "fixed", "--primary-metric", "quantile", "--quantile", "0.95"),
        *("--columns", "variant=variant,outcome=latency_ms"),
    )
    assert result.exit_code == 0, result.output


def test_quantile_flag_conflict_wins_over_an_aggregated_table() -> None:
    # The flag conflict is in the invocation, so it exits 2 whatever shape the input has.
    result = analyze(
        str(EXAMPLES / "checkout_test.csv"),
        *("--method", "sequential", "--primary-metric", "quantile"),
    )
    fails(result, 2, "--primary-metric quantile", "--method fixed")


def test_method_flag_conflicts_win_over_unreadable_input(tmp_path: Path) -> None:
    broken = tmp_path / "broken.csv"
    broken.write_text("not,a\nvalid\n", encoding="utf-8")
    result = analyze(str(broken), "--method", "fixed", "--sequential-tau", "0.5")
    fails(result, 2, "--sequential-tau", "--method fixed")


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        (("--method", "sequential"), "--method sequential"),
        (("--method", "fixed", "--stratum-column", "plat"), "--stratum-column"),
        (("--method", "fixed", "--correction", "holm"), "--correction holm"),
        (("--method", "fixed", "--rope", "0.01"), "--rope"),
    ],
)
def test_non_inferiority_flag_conflicts_win_over_unreadable_input(
    tmp_path: Path, extra: tuple[str, ...], needle: str
) -> None:
    broken = tmp_path / "broken.csv"
    broken.write_text("not,a\nvalid\n", encoding="utf-8")
    result = analyze(str(broken), *extra, "--non-inferiority-margin", "0.02")
    fails(result, 2, "--non-inferiority-margin", needle)


STRAT_CSV = "variant,plat,visitors,conversions\n" + "".join(
    f"{v},{s},1000,{c}\n" for s in ("ios", "web") for v, c in (("control", 40), ("v1", 60))
)
STRATUM_FLAGS = {
    "--stratum-column": ("--stratum-column", "plat"),
    "--columns": (
        "--columns",
        "variant=variant,visitors=visitors,conversions=conversions,stratum=plat",
    ),
}


@pytest.mark.parametrize("stratum_flag", sorted(STRATUM_FLAGS))
@pytest.mark.parametrize("method", ["fixed", "sequential"])
def test_relative_rope_flag_with_stratum_flag_needs_bayesian(
    tmp_path: Path, method: str, stratum_flag: str
) -> None:
    (tmp_path / "strat.csv").write_text(STRAT_CSV, encoding="utf-8")
    result = analyze(
        str(tmp_path / "strat.csv"),
        *("--method", method, "--relative-rope", "0.02", *STRATUM_FLAGS[stratum_flag]),
    )
    fails(result, 2, "--relative-rope", stratum_flag, "--method bayesian", "--rope")


@pytest.mark.parametrize("stratum_flag", sorted(STRATUM_FLAGS))
def test_relative_rope_flag_with_stratum_flag_runs_under_bayesian(
    tmp_path: Path, stratum_flag: str
) -> None:
    (tmp_path / "strat.csv").write_text(STRAT_CSV, encoding="utf-8")
    result = analyze(
        str(tmp_path / "strat.csv"),
        *("--method", "bayesian", "--relative-rope", "0.02", *STRATUM_FLAGS[stratum_flag]),
    )
    assert result.exit_code == 0, result.output


# --- Input settings that do not apply to the method: exit 1 -----------------------------------


def stdin_payload(**fields: object) -> str:
    return json.dumps({"experiment_name": "t", "variants": VARIANTS, **fields})


@pytest.mark.parametrize("key", sorted(BAYESIAN_KEYS))
@pytest.mark.parametrize("method", ["sequential", "fixed"])
def test_json_bayesian_threshold_under_another_method_fails(key: str, method: str) -> None:
    policy = {"enabled": True, key: BAYESIAN_KEYS[key]}
    result = analyze("-", stdin=stdin_payload(method=method, decision_policy=policy))
    fails(result, 1, f"decision_policy.{key}", "bayesian", method)


def test_json_bayesian_threshold_is_rejected_even_when_disabled() -> None:
    policy = {"enabled": False, "max_expected_loss": 0.001}
    result = analyze("-", stdin=stdin_payload(method="sequential", decision_policy=policy))
    fails(result, 1, "decision_policy.max_expected_loss")


def test_json_null_thresholds_still_mean_unset() -> None:
    policy = {"enabled": True, **dict.fromkeys(BAYESIAN_KEYS)}
    result = analyze("-", stdin=stdin_payload(method="sequential", decision_policy=policy))
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["recommendation"] is not None


def test_json_thresholds_still_apply_under_bayesian() -> None:
    policy = {"enabled": True, "bayes_prob_beats_control": 0.9}
    result = analyze("-", stdin=stdin_payload(method="bayesian", decision_policy=policy))
    assert result.exit_code == 0, result.output
    settings = json.loads(result.stdout)["analysis_settings"]
    assert settings["decision_policy"]["thresholds"]["bayes_prob_beats_control"] == 0.9


def test_method_flag_overriding_a_bayesian_files_method_drops_its_thresholds() -> None:
    # Like samples and priors: the file's settings were written for its own method.
    policy = {"enabled": True, "bayes_prob_beats_control": 0.9}
    payload = stdin_payload(method="bayesian", decision_policy=policy)
    result = analyze("-", "--method", "sequential", stdin=payload)
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["analysis_settings"]["decision_policy"]["thresholds"] is None


# --- [tool.ablift] -----------------------------------------------------------------------------


def project(tmp_path: Path, toml: str) -> Path:
    (tmp_path / "pyproject.toml").write_text(toml, encoding="utf-8")
    (tmp_path / "in.csv").write_text(
        "variant,visitors,conversions\ncontrol,1000,40\nv1,1000,60\n", encoding="utf-8"
    )
    return tmp_path


@pytest.mark.parametrize("key", sorted(BAYESIAN_KEYS))
@pytest.mark.parametrize("method", ["sequential", "fixed"])
def test_config_bayesian_threshold_next_to_another_method_is_dropped_not_rejected(
    tmp_path: Path, key: str, method: str
) -> None:
    # Like samples and priors, config thresholds are method-scoped: the config's own
    # non-Bayesian runs drop them, and an explicit --method bayesian still applies them.
    cwd = project(
        tmp_path,
        f'[tool.ablift]\nmethod = "{method}"\n\n'
        f"[tool.ablift.decision_policy]\nenabled = true\n{key} = {BAYESIAN_KEYS[key]}\n",
    )
    own = analyze("in.csv", cwd=cwd)
    assert own.exit_code == 0, own.output
    assert json.loads(own.stdout)["analysis_settings"]["decision_policy"]["thresholds"] is None
    bayes = analyze("in.csv", "--method", "bayesian", cwd=cwd)
    assert bayes.exit_code == 0, bayes.output
    thresholds = json.loads(bayes.stdout)["analysis_settings"]["decision_policy"]["thresholds"]
    assert thresholds[key] == BAYESIAN_KEYS[key]


def test_config_bayesian_thresholds_do_not_block_other_methods(tmp_path: Path) -> None:
    # docs/inputs.md: a project config tuned for Bayesian runs does not block sequential.
    cwd = project(
        tmp_path,
        '[tool.ablift]\nmethod = "bayesian"\n\n'
        "[tool.ablift.decision_policy]\nenabled = true\nbayes_prob_beats_control = 0.95\n"
        "max_expected_loss = 0.001\n",
    )
    for method in ("sequential", "fixed"):
        result = analyze("in.csv", "--method", method, cwd=cwd)
        assert result.exit_code == 0, result.output
        policy = json.loads(result.stdout)["analysis_settings"]["decision_policy"]
        assert policy["enabled"] is True and policy["thresholds"] is None


def config_recommends(tmp_path: Path, policy: str = "enabled = true\n") -> Path:
    return project(tmp_path, f"[tool.ablift.decision_policy]\n{policy}")


@pytest.mark.parametrize("policy", ["enabled = true\n", "bayes_prob_beats_control = 0.95\n"])
def test_config_recommendation_with_group_sequential_names_the_config(
    tmp_path: Path, policy: str
) -> None:
    cwd = config_recommends(tmp_path, policy)
    state = str(tmp_path / "gs.json")
    result = analyze(
        "in.csv",
        *("--method", "group-sequential", "--state", state, "--max-n-total", "50000"),
        cwd=cwd,
    )
    fails(
        result,
        1,
        str(cwd / "pyproject.toml"),
        "[tool.ablift.decision_policy]",
        "group-sequential",
        "--no-recommend",
        "--no-config",
    )
    assert "analyze them" not in result.stderr
    assert not (tmp_path / "gs.json").exists()


@pytest.mark.parametrize("opt_out", ["--no-recommend", "--no-config"])
def test_config_recommendation_with_group_sequential_opt_outs_run(
    tmp_path: Path, opt_out: str
) -> None:
    cwd = config_recommends(tmp_path)
    state = str(tmp_path / "gs.json")
    result = analyze(
        "in.csv",
        *("--method", "group-sequential", "--state", state, "--max-n-total", "50000"),
        opt_out,
        cwd=cwd,
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["recommendation"] is None


def test_json_recommendation_with_group_sequential_names_the_field(tmp_path: Path) -> None:
    payload = stdin_payload(method="group-sequential", decision_policy={"enabled": True})
    state = str(tmp_path / "gs.json")
    result = analyze("-", "--state", state, "--max-n-total", "50000", stdin=payload)
    fails(result, 1, "decision_policy.enabled", "group-sequential")
    assert "analyze them" not in result.stderr
    assert "pyproject.toml" not in result.stderr


# --- relative_rope with strata from the input or [tool.ablift]: exit 1 --------------------------


def test_json_strata_with_relative_rope_flag_stays_an_input_error() -> None:
    arms = [dict(v) for v in VARIANTS]
    strata = [{"name": s, "variants": arms} for s in ("ios", "web")]
    payload = json.dumps({"experiment_name": "t", "method": "fixed", "strata": strata})
    result = analyze("-", "--relative-rope", "0.02", stdin=payload)
    fails(result, 1, "relative_rope", "stratified")


def test_config_stratum_column_with_relative_rope_flag_stays_an_input_error(
    tmp_path: Path,
) -> None:
    cwd = project(tmp_path, '[tool.ablift]\nstratum_column = "plat"\n')
    (cwd / "in.csv").write_text(STRAT_CSV, encoding="utf-8")
    result = analyze("in.csv", "--method", "fixed", "--relative-rope", "0.02", cwd=cwd)
    fails(result, 1, "relative_rope", "stratified")

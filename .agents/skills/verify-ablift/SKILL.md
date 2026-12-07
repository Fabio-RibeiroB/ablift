---
name: verify-ablift
description: Drive the ablift CLI from a checkout the way a user does and keep proof of each command (stdout, stderr, exit code and written files). Use when proving a CLI fix or behaviour change, including before and after on two checkouts.
disable-model-invocation: true
---

# Verify ablift

Each drive is one `ablift` process, run with a checkout's code from an empty scratch directory, so the repo's `[tool.ablift]` defaults in `pyproject.toml` never apply. One helper does everything. Run it from the repo root. It needs `uv`, `git` and `jq`.

For flags read `ablift <command> --help`. For inputs use `examples/`. For statistical sharp edges read `skills/ablift/SKILL.md`.

## Launch

```bash
VA=.agents/skills/verify-ablift/scripts/verify-ablift
out="$($VA launch)" && eval "$out"
```

`launch` runs `uv sync`, creates a new run under `${TMPDIR:-/tmp}/verify-ablift/<run id>/` and exports:

- `VERIFY_ABLIFT_RUN`: the run directory. Its `work/` is the cwd of every drive.
- `EV`: the evidence directory. Point every `--output`, `--report` and `--state` path here.
- `EX`: the checkout's `examples/`.

It records the checkout's path in `$EV/_repo`, its commit in `$EV/_revision` and product files with uncommitted changes in `$EV/_dirty`.

It also writes the exports to `<run>/env` and prints `source <run>/env` on stderr. Agent tool calls usually start a fresh shell, so begin every later call with `VA=...` and that `source` line. A failed launch prints no exports, and the `&&` stops you from driving an earlier run by mistake.

## Doctor

```bash
$VA doctor
```

It checks that `ablift` imports from the run's checkout, that `ablift doctor --strict` passes, that `jq` is on `PATH` and that the scratch directory has no `pyproject.toml`. Drive once it passes, and run it again after a result that surprises you.

## Drive

```bash
$VA run LABEL -- <ablift args...>     # one ablift command
$VA sh  LABEL -- '<shell pipeline>'   # pipes and stdin
```

```bash
$VA run seq -- analyze "$EX/checkout_test.csv" --method sequential
jq '.comparisons[] | {treatment, e_value, e_threshold, significant}' "$EV/seq.stdout"
$VA sh stdin -- 'ablift example-input | ablift analyze - --method fixed'
```

- Each drive writes `LABEL.cmd`, `LABEL.stdout`, `LABEL.stderr` and `LABEL.exit` to `$EV`. A label works once per run, so evidence is never overwritten.
- The helper exits 0 whenever the drive ran. ablift's own exit code is in `$EV/LABEL.exit`, with the meanings in `docs/agents.md` (Exit codes).
- Give inputs and outputs absolute paths (`"$EX/..."`, `"$EV/..."`). Relative paths resolve inside `work/`, which cleanup deletes.
- Single-quote the `$VA sh` command. Inside it, `ablift` is a function bound to the run's checkout and `$REPO` is that checkout's root.
- For input that `examples/` lacks, write the file to `$EV` or pipe it in with `$VA sh`, so the input is kept as evidence too.
- Assert on JSON fields with `jq`. It prints `null` for a field that does not exist, so confirm the field's name in the output first.

## Proof

- Prove the action and its result: the command, its exit code and the fields that changed.
- Check side effects: the file `--output` wrote (stdout is then empty), the `--report` Markdown, and a `--state` file's `looks` after each look, including that a rejected look added nothing.
- For a fix or a behaviour change, show the same command before and after. Launch one run on a checkout of the base commit, such as a `git worktree`, with `out="$($VA launch /path/to/base/checkout)" && eval "$out"`, and one on the branch. Each run has its own `env` file: `source` the one you mean before each drive. Remove the base worktree when you are done.
- Report the `$EV` paths, the key JSON fields and `$EV/_revision`, and say so when `$EV/_dirty` is non-empty.

## Cleanup

```bash
$VA cleanup
```

This removes the run's `work/` and keeps `$EV`. A cleaned-up run cannot be driven again. Launch a new one, with new `--state` files.

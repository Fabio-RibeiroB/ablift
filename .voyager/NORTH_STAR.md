# North Star — ablift

> **Mission (North Star):** A feature-rich, fast, statistically rigorous A/B testing CLI — backed by a sleek, zero-bloat codebase — that humans, pipelines and AI agents can trust.

## Waypoints (Active Plan)

- [x] **W1:** Bayesian, sequential (mSPRT with `--state`) and fixed-horizon analysis with SRM, guardrails and scale-aware decisions
- [x] **W2:** A hardened agent contract (`--validate-only`, `--aa`, look identity, peeking warnings), a thin skill and pipeline docs
- [x] **W3:** Configurable Bayesian priors and ROPE, and stratified subgroup analysis with interaction tests
- [x] **W4:** CUPED / CUPAC with multiple covariates (#53)
- [x] **W5:** Difference-in-differences reader for geo and switchback panels (#56)
- [x] **W6:** Release v0.7.0 once this statistical wave lands
- [ ] **W7:** Input and numerical hardening — clean CLI errors on malformed workbooks/inputs, exact centered moments on high-offset row-level CUPED covariates, and dogfooding fixes from real messy exports
- [ ] **W8:** Sleek modular codebase — decompose the engine.py and cli.py monoliths into focused internal modules while preserving the 0.13s cold-start guard and schema_version 1
- [ ] **W9:** High-leverage practitioner scale and planning workflows — promote deferred capabilities (such as ratio duration planning #40, warehouse-scale centered moments #35, or streaming ingestion #41) when validated by real experimentation demand and clean design
- [ ] **W10:** Release v1.0.0 contract freeze — remove 0.x deprecation shims (doctor --json-output), lock the schema_version 1 agent contract, and graduate PyPI status to Production/Stable

## Reefs (Non-Goals & Drift Guardrails)

- **R1:** No features that people running A/B tests won't use. A method being interesting or publishable is not enough.
- **R2:** Keep runtime dependencies lean and fast to start (`click`, `numpy`, lazy `openpyxl`). `scipy`, `statsmodels`, and `pandas` stay out of runtime (`scipy` and `statsmodels` remain independent test references).
- **R3:** No web UI, hosted dashboard, warehouse connectors, or experiment assignment / feature flagging.
- **R4:** Automated ship/wait/rollback recommendations stay opt-in.
- **R5:** Deferred issues (#35, #40, #41) stay parked until deliberately promoted for a real workflow — completing a release wave does not auto-promote them.
- **R6:** No speculative library migrations or rewrites unless they preserve `schema_version` 1, cold-start speed, and install weight.
- **R7:** Do not pile new subsystems into `engine.py` or `cli.py`, or add eager top-level imports that slow CLI cold start.
- **R8:** Never silently degrade a requested adjustment or check into a no-op due to float cancellation or scale offsets, and never leak raw Python tracebacks on malformed user inputs.
- **R9:** Do not add parallel public JSON input representations (such as `mean`/`sd` alongside `sum`/`sum_squares`) when internal numerical fixes can solve the problem without doubling validation surface area.
- **R10:** No release treadmill — do not cut releases for isolated paper cuts or internal refactors; let releases bake, batch non-urgent fixes on `main`, and release only for real user blockers or intentional milestones.
- **R11:** No docs drift. A PR that changes what users can do updates `README.md`, `docs/`, `SKILL.md` and the one-line description in the same PR; drift found later is a bug, and each kind of drift gets a `tests/test_docs.py` guard.
- **R12:** The PyPI page describes exactly the released version: nothing on it may change after release. Links and images in the packaged README and project URLs point at the release tag, never `main` (pinned by the release workflow and checked by `tests/test_docs.py`).

## Course Notes

- **Scoring window:** last 10 merged PRs.
- **Adjusting course:** if a deviation turns out to be valuable, promote it to a waypoint here.

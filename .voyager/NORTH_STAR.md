# North Star — ablift

> **Mission (North Star):** A feature-rich, fast, statistically rigorous A/B testing CLI — backed by a sleek, zero-bloat codebase — that humans, pipelines and AI agents can trust.

## Waypoints (Active Plan)

- [x] **W1:** Bayesian, sequential (mSPRT with `--state`) and fixed-horizon analysis with SRM, guardrails and scale-aware decisions
- [x] **W2:** A hardened agent contract (`--validate-only`, `--aa`, look identity, peeking warnings), a thin skill and pipeline docs
- [x] **W3:** Configurable Bayesian priors and ROPE, and stratified subgroup analysis with interaction tests
- [x] **W4:** CUPED / CUPAC with multiple covariates (#53)
- [x] **W5:** Difference-in-differences reader for geo and switchback panels (#56)
- [x] **W6:** Release v0.7.0 once this statistical wave lands
- [x] **W7:** Input and numerical hardening — clean CLI errors on malformed workbooks/inputs, exact centered moments on high-offset row-level CUPED covariates, and dogfooding fixes from real messy exports
- [x] **W8:** Sleek modular codebase — decompose the engine.py and cli.py monoliths into focused internal modules while preserving the 0.13s cold-start guard and schema_version 1
- [x] **W9:** Core statistical hardening & honest agent reporting — per-arm CUPED slopes & missing/winsorized covariates (#201, #207, #217), unified one-sided & non-inferiority guardrails (#210, #216), Fieller relative-lift intervals (#208), `--alpha`-driven Bayesian intervals (#198), labelled `recommendation.evidence` (#199), secondary-metric FDR & ratio components (#195, #200), and aligned data-quality gating (#215)
- [x] **W10:** Practitioner planning, diagnostics & expanded designs — `--absolute-mde` & whole-week duration plans (#202, #214), cluster-randomized analysis & planning (#205), quantile metrics (#206), group-sequential Lan-DeMets alpha spending (#209), repeated A/A resampling (#203), and DiD leave-one-unit-out sensitivity (#204)
- [ ] **W11:** Statistical, input & contract hardening — land the `0.9.0` hardening wave (connector/state/ARPU edge cases, Bayesian ARPU prior #281, exit-code consistency #291, ROPE / minimum-meaningful-lift gating #157) alongside the completed `0.8.0` follow-ups (#212, #213, #156)
- [ ] **W12:** Release `v0.9.0` Beta & real-world soak — graduate PyPI status to Beta, keep `schema_version` 1 and docs/skill parity tight, and let the full feature set bake in real agent and practitioner workflows
- [ ] **W13:** Graduate to `v1.0.0` Stable — earned by quiet real-world soak on `0.9.x` rather than a hard feature freeze; remove the 0.x deprecation shims (`doctor --json-output`, implicit `analyze` default), promote PyPI status to Production/Stable once the `schema_version` 1 CLI/JSON contract has proven steady, and continue additive `1.x` improvements

## Reefs (Non-Goals & Drift Guardrails)

- **R1:** No features that people running A/B tests won't use. A method being interesting or publishable is not enough.
- **R2:** Keep runtime dependencies lean and fast to start (`click`, `numpy`, lazy `openpyxl`). `scipy`, `statsmodels`, and `pandas` stay out of runtime (`scipy` and `statsmodels` remain independent test references).
- **R3:** No web UI, hosted dashboard, warehouse connectors, or experiment assignment / feature flagging.
- **R4:** Automated ship/wait/rollback recommendations stay opt-in.
- **R5:** Deferred issues (#35, #40, #41, #145) stay parked until deliberately promoted for a real workflow — completing a release wave does not auto-promote them.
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

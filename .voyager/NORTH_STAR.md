# North Star — ablift

> **Mission (North Star):** A lean, statistically rigorous A/B testing CLI that humans, pipelines and AI agents can trust.

## Waypoints (Active Plan)

- [x] **W1:** Bayesian, sequential (mSPRT with `--state`) and fixed-horizon analysis with SRM, guardrails and scale-aware decisions
- [x] **W2:** A hardened agent contract (`--validate-only`, `--aa`, look identity, peeking warnings), a thin skill and pipeline docs
- [x] **W3:** Configurable Bayesian priors and ROPE, and stratified subgroup analysis with interaction tests
- [x] **W4:** CUPED / CUPAC with multiple covariates (#53)
- [x] **W5:** Difference-in-differences reader for geo and switchback panels (#56)
- [ ] **W6:** Release v0.7.0 once this statistical wave lands

## Reefs (Non-Goals & Drift Guardrails)

- **R1:** No features that people running A/B tests won't use. A method being interesting or publishable is not enough.
- **R2:** No new runtime dependency unless it earns its size by replacing risky hand-written maths or unblocking a waypoint. `scipy` and `statsmodels` stay the test references.
- **R3:** No web UI, hosted dashboard, warehouse connectors, or experiment assignment / feature flagging.
- **R4:** Automated ship/wait/rollback recommendations stay opt-in.
- **R5:** No deferred issues (#35, #40, #41) until the active waypoints land or one is deliberately promoted.

## Course Notes

- **Scoring window:** last 10 merged PRs.
- **Adjusting course:** if a deviation turns out to be valuable, promote it to a waypoint here.

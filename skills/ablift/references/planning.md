# Planning duration and power

Read this before running `ablift duration` or `ablift power`.

- `duration --input` takes one scenario (one CSV/XLSX data row or one JSON object) and exits 1 on several, so run it once per scenario to compare them.
- When planning a CUPED-adjusted experiment, pass `--cuped-r-squared R2` (estimated from historical pre/post data, in `[0, 1)`) to scale variance by `1 - R2`. A `cuped_r_squared` in `./pyproject.toml` `[tool.ablift]` applies unless the flag or an `--input` file sets it: when `config_source` is not `null` and `assumptions.cuped_r_squared` is set, say the plan assumes that R2, or rerun with `--no-config`.
- State the effect as `--relative-mde` or, for a target in metric units (+0.2 pp) or a baseline of 0, `--absolute-mde`.
- For a non-inferiority test (`analyze --non-inferiority-margin M`), plan with `--method fixed --relative-mde -M`: conservative (slightly more users than needed) until `duration` and `power` plan for a margin directly.
- Schedule `recommended_days` from `duration`, not `estimated_days`: it rounds up to whole weeks so every day of the week is sampled equally.
- When whole clusters are randomized, pass `--icc` and `--cluster-size` (plus `--cluster-size-cv` for unequal sizes) to multiply variance by the design effect, and read `clustering.clusters_by_variant`.
- Bayesian `duration` rejects `--prob-threshold` or `--assurance-target` outside the open interval (0, 1) and `--max-days` above 36,500 with exit 1, and never plans fewer than 2 visitors per arm; `estimated_days: null` can mean `--max-days` is too short for that.

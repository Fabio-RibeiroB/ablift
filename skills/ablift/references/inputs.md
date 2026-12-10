# Preparing inputs

Read this for XLSX workbooks, piped stdin, CSV that will not parse, raw warehouse tables, or aggregated sums that `analyze` rejects.

- **XLSX workbooks:** when more than one sheet has data (hidden sheets and notes tabs included), `analyze`, `did` and `duration --input` exit 1 and list the names. Pass `--sheet` with the one the user means; ask if the names do not settle it.
- **Piped stdin:** pass `-` (`ablift analyze - --method sequential`, `ablift duration -`, `ablift srm -`); stdin is read only when `-` is given, and `analyze` and `duration` auto-detect JSON vs CSV (`srm` reads JSON).
- **CSV must be UTF-8 and comma-separated:** UTF-16 or Windows-1252 files, `;` or tab delimiters and `#` comment lines exit 1 with a message naming the problem; re-save as "CSV UTF-8 (Comma delimited)".
- **Raw warehouse tables:** deduplicate exposures, `LEFT JOIN` to retain zero-outcome units, and aggregate per unit before squaring `revenue_sum_squares`.
- **Rejected ARPU sums:** If `analyze` rejects ARPU sums because `revenue_sum_squares` cannot resolve the variance (revenue far from zero with a small spread, or the same nonzero price for every user in both arms), pass the row-level export instead.
- **Rejected ratio sums:** If `analyze` rejects ratio sums because they cannot resolve the variance (numerators and denominators far from zero with a small spread), pass the row-level export (one row per unit with its numerator and denominator) instead; subtracting a constant changes the ratio.

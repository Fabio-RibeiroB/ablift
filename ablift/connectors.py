from __future__ import annotations

import csv
import io
import json
import re
import shlex
from collections.abc import Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from .frequentist import SRM_THRESHOLD, interval_alpha
from .jsonio import decode_utf8
from .models import (
    CrossFitCupedPayload,
    RowArpuMomentsPayload,
    RowCupedMomentsPayload,
    RowRatioMomentsPayload,
)
from .stats import (
    MAX_BOOTSTRAP_DRAWS,
    bootstrap_mean_diff_ci,
    chi2_contingency_2xk,
    compute_cross_fitted_cuped,
    interval_level,
    row_centred_ss,
    row_level_cuped_moments,
    row_level_tail_diagnostics,
    row_ratio_centred_sums,
    winsorize_pooled,
)
from .table import (
    Column,
    Factor,
    Table,
    UsageOptionError,
    check_arm_name,
    check_distinct_arms,
    drop_blank_rows,
    is_blank,
    not_a_number,
    parse_number,
    read_plain_csv,
    record_row_numbers,
    reject_repeated_headers,
    select_headers,
    strip_name_keys,
    to_bool,
    to_finite_float,
    variant_name,
)


def _group_rows(
    codes: np.ndarray, keep: np.ndarray, n_variants: int
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Group the rows where ``keep`` is true by variant code, keeping file order in each group.

    Returns the kept row indices and, per variant, positions into them, so
    ``values[positions]`` picks one variant's cells from ``column.finite_floats(kept_rows)``.
    """
    kept_rows = np.flatnonzero(keep)
    kept_codes = codes[kept_rows]
    ordered = np.argsort(kept_codes, kind="stable")
    bounds = np.cumsum(np.bincount(kept_codes, minlength=n_variants + 1))[:n_variants]
    return kept_rows, np.split(ordered, bounds)[:n_variants]


def _skip_blank_outcomes(
    table: Table,
    names: list[str],
    codes: np.ndarray,
    outcome_cols: Sequence[str],
    interpretation: dict[str, Any],
) -> np.ndarray:
    """The rows to analyze: named rows with no blank cell in ``outcome_cols``.

    A blank outcome is unmeasured, not 0, so its row is skipped on every metric. When any is,
    ``interpretation["blank_outcomes"]`` gets the count per variant, and when at least two
    arms exist ``interpretation["blank_outcome_check"]`` records the 2xK chi-square test of
    equal blank rates across arms at ``SRM_THRESHOLD`` (p < 0.001).
    """
    named = codes < len(names)
    blank = named & table.blank_rows(outcome_cols)
    if blank.any():
        counts = np.bincount(codes[blank], minlength=len(names)).tolist()
        rows = np.bincount(codes[named], minlength=len(names)).tolist()
        for name, n_blank, n_rows in zip(names, counts, rows, strict=True):
            if n_blank == n_rows:
                raise ValueError(
                    f"Variant {name!r} has a blank outcome in all {n_rows:,} of its rows, so "
                    "none can be analyzed. Fill the blanks with 0 if blank means no outcome."
                )
        blank_counts = dict(zip(names, counts, strict=True))
        interpretation["blank_outcomes"] = blank_counts
        if len(names) >= 2:
            kept_counts = [n_rows - n_blank for n_blank, n_rows in zip(counts, rows, strict=True)]
            chi2_stat, p_value = chi2_contingency_2xk(counts, kept_counts)
            interpretation["blank_outcome_check"] = {
                "passed": bool(p_value >= SRM_THRESHOLD),
                "p_value": float(p_value),
                "chi2_statistic": float(chi2_stat),
                "degrees_of_freedom": len(names) - 1,
                "threshold": float(SRM_THRESHOLD),
                "blank_counts": dict(blank_counts),
                "total_rows": dict(zip(names, rows, strict=True)),
                "blank_rates": {
                    name: float(n_blank / n_rows)
                    for name, n_blank, n_rows in zip(names, counts, rows, strict=True)
                },
            }
    return named & ~blank


def _raise_first_invalid(
    table: Table,
    names: list[str],
    rows_by_variant: list[np.ndarray],
    fields: Sequence[str],
    *,
    nonnegative: str | None = None,
    covariates: Collection[str] = (),
    allow_blank_covariates: bool = False,
) -> NoReturn:
    """Raise the error of the first bad cell, checking rows one at a time in variant order.

    The column-wide conversions only say that some cell is bad; this reproduces the exact
    message and precedence of checking each row's ``fields`` in turn.
    """
    for name, rows in zip(names, rows_by_variant, strict=True):
        for row in rows.tolist():
            for field in fields:
                cell = table.columns[field].cell(row)
                if field in covariates and is_blank(cell):
                    if allow_blank_covariates:
                        continue
                    raise ValueError(
                        f"Missing required numeric field '{field}'. To keep rows with no "
                        "pre-period value (such as new users), pass --cuped-missing indicator."
                    )
                number = to_finite_float(cell, field, int(table.row_numbers[row]))
                if field == nonnegative and number < 0.0:
                    raise ValueError(
                        f"Variant {name!r}: denominator column '{field}' cannot be negative "
                        f"(got {number!r})."
                    )
    raise AssertionError("column-wide float conversion rejected cells the per-row check accepts")


def read_csv_text(
    text: str, mapping: ColumnMapping | None = None, *, variants: bool = False
) -> Sequence[dict[str, Any]]:
    """Read CSV text; with a ``mapping``, only its columns (see ``read_table``)."""
    # Strip a leading UTF-8 BOM if present (e.g. Excel "CSV UTF-8" piped via stdin).
    cleaned = text.lstrip("\ufeff")
    _reject_non_csv(cleaned)
    try:
        data = cleaned.encode("utf-8")
    except UnicodeEncodeError:  # lone surrogates
        data = None
    roles = None if mapping is None else mapping.roles
    rows = None if data is None else read_plain_csv(data, roles, variants=variants)
    if rows is not None:
        return rows
    return _read_csv_lines(io.StringIO(cleaned, newline=""), roles, variants=variants)


def read_table(
    path: str,
    sheet: str | None = None,
    mapping: ColumnMapping | None = None,
    *,
    variants: bool = False,
) -> Sequence[dict[str, Any]]:
    """Read a CSV or XLSX table.

    Rows with no data are dropped. With ``variants`` (implied by a ``mapping``), the first
    column names each row's variant, and a row with data but no name is an error that names
    the row, numbered as in a spreadsheet: one table per sheet, header first.

    Every CSV row must have one cell per header, so a stray comma cannot drop or shift a
    cell. Without a ``mapping``, columns are read by position and a repeated header is an
    error. With a ``mapping``, the table holds only the mapped columns, in role order, keyed
    by header and tagged with their roles; the headers are found on the raw header row, so a
    repeated mapped one is an error rather than a silent pick.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    roles = None if mapping is None else mapping.roles
    variants = variants or roles is not None

    if suffix == ".csv":
        data = p.read_bytes()
        text = decode_utf8(data)  # read_plain_csv needs valid UTF-8
        _reject_non_csv(text)
        rows = read_plain_csv(data.removeprefix(b"\xef\xbb\xbf"), roles, variants=variants)
        if rows is not None:
            return rows
        return _read_csv_lines(io.StringIO(text, newline=""), roles, variants=variants)

    if suffix in {".xlsx", ".xlsm"}:
        rows = _read_sheet_rows(path, sheet)
        _check_header_row(rows, positional=roles is None)
        if len(rows) < 2:
            return []
        if roles is None:
            headers = [str(h).strip() if h is not None else "" for h in rows[0]]
            reject_repeated_headers(headers)
            index = {key: i for i, key in enumerate(headers) if key}
        else:
            headers = ["" if h is None else str(h) for h in rows[0]]
            index = dict(zip(roles.values(), select_headers(headers, roles), strict=True))
        body = rows[1:]
        columns: dict[str, Column] = {
            key: Factor.from_values([row[i] if i < len(row) else None for row in body], typed=True)
            for key, i in index.items()
        }
        # Sheet rows are read from row 1, empty rows included, so body row i is sheet row i + 2.
        return drop_blank_rows(
            Table(columns, len(body), roles), variants=variants, hint=_MERGED_NAME_HINT
        )

    raise ValueError("Unsupported file type. Use .csv or .xlsx/.xlsm")


_DELIMITERS = {";": "semicolons", "\t": "tabs", "|": "pipes"}


def _reject_non_csv(text: str) -> None:
    """Reject text that is not a comma-separated table: JSON, or another delimiter.

    Read as CSV, JSON becomes a header with no rows, and a semicolon- or tab-delimited
    table becomes one column, so the errors that follow blame the table's size or layout.
    """
    if text.lstrip().startswith(("{", "[")):
        try:
            json.loads(text)
        except ValueError:
            pass
        else:
            raise ValueError(
                "Input is JSON, not CSV. Give a JSON file a .json extension, or pass "
                "--input-format json to analyze or duration."
            )
    end = text.find("\n")
    header = text if end < 0 else text[:end]
    if "," not in header:
        for delimiter, name in _DELIMITERS.items():
            if delimiter in header:
                raise ValueError(
                    f"The header line is separated by {name}, not commas, and ablift reads "
                    "comma-separated files only. Re-save the file as 'CSV UTF-8 (Comma "
                    "delimited)', or replace the separators with commas."
                )


def _read_sheet_rows(path: str, sheet: str | None) -> list[tuple[Any, ...]]:
    """Every row of one sheet of an .xlsx/.xlsm workbook, empty rows included.

    A path that cannot be opened raises ``OSError``, as for CSV. A file that opens but cannot
    be parsed as a workbook raises ``ValueError``.
    """
    from openpyxl import load_workbook

    # Opened here so that an OSError from openpyxl can only be about the file's contents, and
    # so that the handle is closed even when the workbook fails to load.
    with open(path, "rb") as f:
        with _workbook_errors(path):
            wb = load_workbook(filename=f, read_only=True, data_only=True)
        try:
            if sheet is not None and sheet not in wb.sheetnames:
                raise ValueError(
                    f"Sheet '{sheet}' not found. Available sheets: {', '.join(wb.sheetnames)}."
                )
            # Read-only sheets are parsed as they are iterated, so damage can surface here.
            with _workbook_errors(path):
                # Not wb.active: which tab is active depends on who saved the file last.
                sheets = (
                    [wb[sheet]] if sheet is not None else list(filter(_has_data, wb.worksheets))
                )
                rows = list(sheets[0].iter_rows(values_only=True)) if len(sheets) == 1 else []
        finally:
            wb.close()
    if len(sheets) > 1:
        raise ValueError(
            f"Workbook has {len(sheets)} sheets with data: "
            f"{', '.join(ws.title for ws in sheets)}. Pass --sheet to choose one."
        )
    # A formula saved without its result reads as an empty cell, so look for one behind gaps.
    if any(None in row and not all(map(is_blank, row)) for row in rows):
        _reject_uncached_formulas(path, sheets[0].title, rows)
    return rows


def _reject_uncached_formulas(path: str, title: str, rows: list[tuple[Any, ...]]) -> None:
    """Raise if an empty cell in a row with data is a formula with no saved result."""
    from openpyxl import load_workbook
    from openpyxl.utils import get_column_letter

    found = None
    with open(path, "rb") as f, _workbook_errors(path):
        wb = load_workbook(filename=f, read_only=True, data_only=False)
        try:
            for r, (values, cells) in enumerate(zip(rows, wb[title].iter_rows(), strict=False)):
                if None not in values or all(map(is_blank, values)):
                    continue
                for c, (value, cell) in enumerate(zip(values, cells, strict=False)):
                    if value is None and cell.data_type == "f":
                        found = f"{get_column_letter(c + 1)}{r + 1}", cell.value
                        break
                if found:
                    break
        finally:
            wb.close()
    if found:
        ref, formula = found
        raise ValueError(
            f"Cell {ref} holds the formula {getattr(formula, 'text', formula)!s} but the workbook "
            "has no saved result for it, so its value cannot be read. The file was probably "
            "written by a script rather than saved from Excel: open it in Excel or LibreOffice "
            "and save it, or paste the formulas as values."
        )


_MERGED_NAME_HINT = (
    " If the name is in a merged cell, unmerge it and fill the name into every row: a merged "
    "cell keeps its value in its first row only."
)


def _check_header_row(rows: list[tuple[Any, ...]], *, positional: bool) -> None:
    """Reject a sheet whose headers are not all on row 1, before columns are matched up.

    Without ``--columns`` (``positional``), a column with data but no header would be dropped
    and the columns after it read in the wrong roles.
    """
    first = next((r for r, row in enumerate(rows) if not all(map(is_blank, row))), 0)
    if first > 0:
        raise ValueError(
            f"Row 1 of the sheet is empty, but the headers must be on row 1 (the first row with "
            f"data is row {first + 1}). Delete the empty rows above the headers."
        )
    if not positional or not rows:
        return
    header = rows[0]
    width = max(map(len, rows))
    unnamed = [c for c in range(width) if c >= len(header) or is_blank(header[c])]
    if not unnamed:
        return
    from openpyxl.utils import get_column_letter

    for r in range(1, len(rows)):
        for c in unnamed:
            if c < len(rows[r]) and not is_blank(rows[r][c]):
                letter = get_column_letter(c + 1)
                raise ValueError(
                    f"Cell {letter}{r + 1} holds {rows[r][c]!r}, but column {letter} has no "
                    "header in row 1. Headers must be on row 1, one per column: delete any title "
                    "rows above them, unmerge a header that spans several columns and name each "
                    "column, or delete the stray cell."
                )


def _has_data(ws: Any) -> bool:
    """Whether any cell is non-blank, as row dropping judges it; stops at the first such row."""
    return any(not all(map(is_blank, row)) for row in ws.iter_rows(values_only=True))


@contextmanager
def _workbook_errors(path: str) -> Iterator[None]:
    """Turn whatever openpyxl raises on a bad workbook into one ``ValueError``."""
    try:
        yield
    except MemoryError:
        raise
    except Exception as exc:
        # openpyxl has no error type of its own for a damaged file: BadZipFile, KeyError (a
        # missing archive member), OSError (no workbook part), zlib.error, EOFError, XML
        # ParseError, TypeError and others all escape it.
        not_workbook = _not_a_workbook(path)
        if not_workbook:
            raise ValueError(not_workbook) from exc
        detail = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        raise ValueError(
            f"Could not read Excel workbook '{path}': {str(detail) or type(exc).__name__}"
        ) from exc


_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def _not_a_workbook(path: str) -> str | None:
    """Why the file at ``path`` cannot be an .xlsx workbook at all, or None if it might be one."""
    import zipfile

    try:
        with open(path, "rb") as f:
            head = f.read(4096)
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                if "[Content_Types].xml" in z.namelist():
                    return None
            return (
                "This file is a zip archive but not an Excel workbook. Save the sheet from Excel "
                "as .xlsx, or export it as CSV."
            )
    except (OSError, zipfile.BadZipFile):
        return None
    if not head:
        return "This file is empty, not an Excel workbook."
    if head.startswith(_OLE2_MAGIC):
        return (
            "This file is a password-protected workbook or an old binary .xls file, which "
            "cannot be read. Remove the password (Excel: File > Info > Protect Workbook) and "
            "save it as .xlsx, or export the sheet as CSV."
        )
    try:
        head.decode("utf-8")
    except UnicodeDecodeError as err:
        if err.start < len(head) - 3:  # not just a character cut off at the end of the sample
            return (
                "This file is not an Excel workbook (an .xlsx file is a zip archive). Save it "
                "from Excel as .xlsx, or export the sheet as CSV."
            )
    return (
        "This file holds text, not an Excel workbook (an .xlsx file is a zip archive). If it "
        "is CSV, rename it to .csv."
    )


def _read_csv_lines(
    lines: Iterable[str], roles: dict[str, str] | None = None, *, variants: bool = False
) -> Sequence[dict[str, Any]]:
    """Read CSV lines, every column by position or, with ``roles``, only the mapped ones.

    Every row needs one cell per header, so a stray comma cannot drop or shift a cell, and
    without ``roles`` a repeated header is an error, so two columns cannot share one key.
    A repeated blank header is left out, and is an error if its column holds data.
    Blank lines are skipped but still count when an error numbers a row.
    """
    try:
        reader = csv.reader(lines)
        header = next(reader, None)
        if header is None:
            return []
        spare: set[int] = set()  # later columns under a repeated blank header
        if roles is None:
            reject_repeated_headers(header)
            first: dict[str, int] = {}
            for j, name in enumerate(header):
                if first.setdefault(name, j) != j:
                    spare.add(j)
            picks = [(j, name) for name, j in first.items()]
        else:
            picks = list(zip(select_headers(header, roles), roles.values(), strict=True))
        width = len(header)
        records: list[list[str]] = []
        skipped: list[int] = []
        for position, record in enumerate(reader):
            if len(record) != width:
                if all(map(is_blank, record)):
                    skipped.append(position)
                    continue
                if any(cells and cells[0].lstrip().startswith("#") for cells in (header, record)):
                    fix = (
                        "Lines starting with '#' look like comments, which CSV has no syntax "
                        "for: delete them."
                    )
                elif len(record) < width:
                    fix = "Fill in the missing cells, or delete the row."
                elif all(map(is_blank, record[width:])):
                    fix = "The extra cells are blank: delete the trailing comma(s) on that line."
                else:
                    fix = "Quote any cell that contains a comma."
                cells = f"{len(record)} cell{'' if len(record) == 1 else 's'}"
                raise ValueError(
                    "Every row needs one cell per header: "
                    f"line {reader.line_num} has {cells} but the header has {width}. " + fix
                )
            for j in spare:
                if not is_blank(record[j]):
                    raise ValueError(
                        f"line {reader.line_num} has data in column {j + 1}, whose header is "
                        "blank like an earlier one: name the column or delete it."
                    )
            records.append(record)
    except csv.Error as exc:
        raise ValueError(f"Malformed CSV input: {exc}") from exc
    if not records:
        return []
    columns: dict[str, Column] = {
        key: Factor.from_values([record[j] for record in records], typed=False) for j, key in picks
    }
    table = Table(columns, len(records), roles, record_row_numbers(len(records), skipped))
    return drop_blank_rows(table, variants=variants or roles is not None, skipped=skipped)


_POSITIONAL_HINT = (
    " Columns without --columns are read by position; for an export with extra or reordered "
    "columns, map them by header with --columns role=header,... (see --help)."
)


class _NotANumberCell(ValueError):
    """A table cell that holds no number, in the column headed ``column``."""

    def __init__(self, column: str, value: Any, row: int | None) -> None:
        super().__init__(not_a_number(column, value, row))
        self.column = column
        self.value = value
        self.row = row


def _is_blank_row(row: dict[str, Any]) -> bool:
    return all(is_blank(v) for v in row.values())


def _to_int(value: Any, field_name: str, row: int | None = None) -> int:
    if value is None or value == "":
        if row is None:
            raise ValueError(f"Missing required integer field '{field_name}'.")
        raise ValueError(
            f"Row {row} has a blank '{field_name}' cell: fill in a whole number, or delete the "
            "row if it is a note or total."
        )
    number = _to_float_or_none(value, field_name, row)
    assert number is not None
    if number != int(number):
        where = "" if row is None else f" in row {row}"
        raise ValueError(f"Column '{field_name}' must be a whole number{where}, got {value!r}.")
    return int(number)


def _to_float_or_none(value: Any, field_name: str, row: int | None = None) -> float | None:
    if value is None or value == "":
        return None
    number = parse_number(value)
    if number is None:
        # A huge JSON integer is a number in the right column, so the layout hint would mislead.
        if type(value) is int:
            raise ValueError(not_a_number(field_name, value, row))
        raise _NotANumberCell(field_name, value, row)
    return number


def _find_control_column(
    table: Table,
    skip_cols: int,
    *,
    exclude_cols: set[str | None] | None = None,
    ordered_cols: list[str] | None = None,
) -> str | None:
    """Return the name of a boolean-valued column beyond the first skip_cols positional columns.

    A boolean-valued column (true/false, yes/no or 1/0) whose header mentions "control" is
    always the control column, so an all-false column is reported as "no control" instead of
    being read as a metric. Without that header hint, the column must hold boolean words
    (true/false, yes/no, y/n) with at least one true and one false value.
    Columns are searched from the right so that numeric metric columns are not mistaken for it.
    A table narrowed by ``--columns`` has exactly the control column it maps, if any.
    """
    if table.roles is not None:
        return table.roles.get("is_control")
    if not table:
        return None
    excluded = exclude_cols or set()
    all_cols = list(table.columns) if ordered_cols is None else ordered_cols
    candidates = [col for col in reversed(all_cols[skip_cols:]) if col not in excluded]
    for col in candidates:
        if "control" in str(col).lower() and table.columns[col].is_binary():
            return col
    for col in candidates:
        column = table.columns[col]
        # Without a header hint, only boolean words count: numeric 0/1 is too easily a real
        # metric (e.g. a tiny revenue_sum_squares) to be silently reinterpreted.
        if not isinstance(column, Factor) or not column.is_boolean_words():
            continue
        values = column.distinct
        has_true = any(to_bool(v) for v in values)
        has_false = any(not to_bool(v) for v in values if v not in (None, ""))
        if has_true and has_false:
            return col
    return None


def _parse_covariate_spec(covariate_column: Any) -> list[str]:
    """Parse ``--covariate-column`` as one or more comma-separated column names or indices."""
    if isinstance(covariate_column, (list, tuple)):
        if not covariate_column:
            raise UsageOptionError("--covariate-column cannot be empty.")
        parts = [str(item).strip() for item in covariate_column]
        if any(not part for part in parts):
            raise UsageOptionError("--covariate-column cannot contain empty column names.")
        return parts
    raw = str(covariate_column).strip()
    if not raw:
        raise UsageOptionError("--covariate-column cannot be empty.")
    parts = [part.strip() for part in raw.split(",")]
    if any(not part for part in parts):
        raise UsageOptionError(
            f"Malformed --covariate-column {covariate_column!r}: empty entry between commas."
        )
    return parts


def _resolve_covariate_columns(
    cols: list[str],
    covariate_column: Any,
    *,
    mapped_roles: dict[str, str] | None = None,
) -> list[str]:
    """Resolve one or more ``--covariate-column`` specs (headers or 1-based indices).

    Mapped ``--columns`` / ``[tool.ablift.columns]`` covariate headers are returned verbatim
    without comma splitting. For positional specs, an exact header match in ``cols`` (raw or
    stripped) takes precedence over comma-splitting so headers containing commas (e.g.
    ``"spend, usd"``) continue to work.
    """
    if mapped_roles is not None:
        mapped_covs = [
            hdr
            for role, hdr in mapped_roles.items()
            if role == "covariate" or role.startswith("covariate_")
        ]
        if mapped_covs:
            return mapped_covs
    if len(cols) < 3:
        raise UsageOptionError(
            "Row-level input with --covariate-column requires at least 3 columns: "
            "variant name, outcome, and covariate."
        )
    if isinstance(covariate_column, (list, tuple)):
        if not covariate_column:
            raise UsageOptionError("--covariate-column cannot be empty.")
        specs: list[str] = []
        for item in covariate_column:
            raw_item = str(item)
            if raw_item in cols:
                specs.append(raw_item)
            else:
                stripped = raw_item.strip()
                if not stripped:
                    raise UsageOptionError("--covariate-column cannot contain empty column names.")
                specs.append(stripped)
    else:
        raw_str = str(covariate_column)
        stripped = raw_str.strip()
        if raw_str in cols:
            specs = [raw_str]
        elif stripped in cols:
            specs = [stripped]
        else:
            specs = _parse_covariate_spec(covariate_column)
    resolved_cols: list[str] = []
    seen: set[str] = set()
    for spec in specs:
        if spec in cols:
            resolved = spec
        elif spec.isdigit():
            idx = int(spec)
            if 1 <= idx <= len(cols):
                resolved = cols[idx - 1]
            else:
                raise UsageOptionError(
                    f"Covariate column index {spec!r} is out of range (1..{len(cols)}). "
                    f"Available columns: {', '.join(cols)}."
                )
        else:
            raise UsageOptionError(
                f"Covariate column {spec!r} not found. Available columns: {', '.join(cols)}."
            )
        if resolved in (cols[0], cols[1]):
            raise UsageOptionError(
                f"Covariate column {resolved!r} cannot be the same as the variant or outcome column."
            )
        if resolved in seen:
            raise UsageOptionError(
                f"Duplicate covariate column {resolved!r} in --covariate-column."
            )
        seen.add(resolved)
        resolved_cols.append(resolved)
    return resolved_cols


def _resolve_covariate_column(cols: list[str], covariate_column: Any) -> str:
    """Resolve a single ``--covariate-column`` (header or 1-based index) for row-level input."""
    resolved = _resolve_covariate_columns(cols, covariate_column)
    if len(resolved) != 1:
        raise UsageOptionError(
            f"Expected a single covariate column, got {len(resolved)}: {', '.join(resolved)}."
        )
    return resolved[0]


def _resolve_stratum_column(
    cols: list[str],
    stratum_column: Any,
    *,
    mapped_roles: dict[str, str] | None = None,
) -> str:
    """Resolve ``--stratum-column`` (header or 1-based index) for row-level or aggregated input."""
    if mapped_roles is not None and "stratum" in mapped_roles:
        return mapped_roles["stratum"]
    if len(cols) < 3:
        raise UsageOptionError(
            "Input with --stratum-column requires at least 3 columns "
            "(variant, metric, and stratum)."
        )
    spec = str(stratum_column).strip()
    if not spec:
        raise UsageOptionError("--stratum-column cannot be empty.")

    if spec in cols:
        return spec
    if spec.isdigit():
        idx = int(spec)
        if 1 <= idx <= len(cols):
            return cols[idx - 1]
        raise UsageOptionError(
            f"Stratum column index {spec!r} is out of range (1..{len(cols)}). "
            f"Available columns: {', '.join(cols)}."
        )
    raise UsageOptionError(
        f"Stratum column {stratum_column!r} not found. Available columns: {', '.join(cols)}."
    )


def _column_codes(table: Table, col_name: str) -> tuple[list[str], np.ndarray]:
    """Distinct non-empty stripped labels of ``col_name`` in first-seen order, plus row codes."""
    if col_name == next(iter(table.columns)):
        return table.variant_codes()
    column = table.columns[col_name]
    if not isinstance(column, Factor):
        column = Factor.from_values(column.cells(), typed=False)
    stripped = list(map(variant_name, column.distinct))
    code_of = {name: i for i, name in enumerate(dict.fromkeys(filter(None, stripped)))}
    lookup = np.fromiter(
        (code_of.get(name, len(code_of)) for name in stripped),
        dtype=np.min_scalar_type(len(code_of)),
        count=len(stripped),
    )
    return list(code_of), lookup[column.codes]


def _reject_blank_column_cells(table: Table, col_name: str, label: str) -> None:
    """Raise if any non-blank row in ``table`` has an empty/blank cell in ``col_name``."""
    blank = table.columns[col_name].blank()
    if blank is None:
        return
    row_blank = blank.copy()
    for name, column in table.columns.items():
        if name == col_name:
            continue
        col_blank = column.blank()
        if col_blank is None:
            row_blank = np.zeros_like(blank)
            break
        row_blank &= col_blank
    if bool((blank & ~row_blank).any()):
        raise ValueError(f"{label} column '{col_name}' contains empty/blank values.")


_CONTROL_FLAG_HEADER = re.compile(r"^(is[ _-]?)?control([ _-]?(group|flag|arm|variant))?$", re.I)


def _reject_misplaced_control_column(
    table: Table,
    value_positions: int,
    *,
    ordered_cols: list[str] | None = None,
) -> None:
    """Raise if a control flag column sits where a value column is expected.

    Inputs are read by position, so ``name, is_control, visitors, conversions`` would read
    the flag as visitor counts. Catch the header-hinted case and say where the column goes.
    Columns mapped by ``--columns`` are where the caller said they are.
    """
    if table.roles is not None:
        return
    cols = list(table.columns) if ordered_cols is None else ordered_cols
    for col in cols[1 : 1 + value_positions]:
        # Only flag-like headers (is_control, control, control_group, ...): a metric such as
        # control_conversions may legitimately hold 0/1 values.
        if _CONTROL_FLAG_HEADER.match(str(col).strip()) and table.columns[col].is_binary():
            raise ValueError(
                f"Column '{col}' looks like the control flag, but columns are read by position "
                "and the control flag must be the last column. Move it to the end, e.g. "
                "name, visitors, conversions, is_control (aggregated) or "
                "name, outcome, is_control (row-level).\n" + AGGREGATED_LAYOUT_HELP
            )


def _repeated_names(table: Table, variant_col: str | None = None) -> list[str]:
    names, codes = (
        table.variant_codes() if variant_col is None else _column_codes(table, variant_col)
    )
    counts = np.bincount(codes, minlength=len(names) + 1)[: len(names)]
    return sorted(name for name, count in zip(names, counts.tolist(), strict=True) if count > 1)


def _reject_trimmed_label_clashes(table: Table, cols: Sequence[str | None]) -> None:
    """Raise when distinct labels in ``cols`` differ only by surrounding whitespace.

    Labels are trimmed, so ``'control'`` and ``'control '`` repeat one label; without this the
    repeat is blamed on the table's layout.
    """
    clashes: list[str] = []
    for col in cols:
        column = None if col is None else table.columns[col]
        if not isinstance(column, Factor):
            continue
        raw_by_label: dict[str, dict[str, None]] = {}
        for value in column.distinct:
            if value is not None:
                raw_by_label.setdefault(variant_name(value), {})[str(value)] = None
        clashes += [
            f"{', '.join(map(repr, raw))} in column {col!r}"
            for label, raw in raw_by_label.items()
            if label and len(raw) > 1
        ]
    if clashes:
        raise ValueError(
            f"Labels {'; '.join(clashes)} differ only by surrounding whitespace, which ablift "
            "trims, so they repeat one variant or stratum. Rename them if they are different "
            "groups, or combine their rows if they are the same."
        )


def _repeated_stratum_variant_pairs(
    table: Table, stratum_col: str, variant_col: str
) -> list[tuple[str, str]]:
    s_names, s_codes = _column_codes(table, stratum_col)
    v_names, v_codes = _column_codes(table, variant_col)
    valid = (s_codes < len(s_names)) & (v_codes < len(v_names))
    if not bool(valid.any()):
        return []
    n_v = len(v_names)
    pair_codes = s_codes[valid].astype(np.int64) * n_v + v_codes[valid].astype(np.int64)
    uniq, counts = np.unique(pair_codes, return_counts=True)
    repeated: list[tuple[str, str]] = []
    for code, count in zip(uniq.tolist(), counts.tolist(), strict=True):
        if count > 1:
            s_idx, v_idx = divmod(code, n_v)
            repeated.append((s_names[s_idx], v_names[v_idx]))
    return repeated


def _numeric_names_hint(names: Sequence[str], variant_col: str) -> str:
    """A lead-in for a layout error when every variant name is a number, as when the columns
    are in another order, so the first column holds counts rather than names."""
    if not all(parse_number(name) is not None for name in names):
        return ""
    return (
        f"The first column, {variant_col!r}, holds only numbers but is read as the variant "
        f"names.{_POSITIONAL_HINT}\n"
    )


def detect_input_shape(
    rows: Sequence[dict[str, Any]],
    primary_metric: str | None = None,
    covariate_column: str | None = None,
    stratum_column: str | None = None,
) -> str:
    """Return 'row_level' or 'aggregated' for a positional table.

    Repeated variant names (or repeated (stratum, variant) pairs when ``stratum_column`` is
    set) mean row-level data, whose layout must be
    ``name, outcome [, covariate] [, is_control]`` (or
    ``name, numerator, denominator [, is_control]`` when ``primary_metric == 'ratio'``),
    plus the stratum column when stratified.
    A table with repeated keys and more columns than that is an aggregated table with
    duplicate rows, which is rejected rather than misread.
    """
    if not rows:
        raise ValueError("Input table is empty.")
    if covariate_column is not None and stratum_column is not None:
        raise UsageOptionError(
            "Stratified analysis (--stratum-column) cannot be combined with CUPED "
            "(--covariate-column)."
        )
    table = Table.from_rows(rows)
    cols = list(table.columns)
    stratum_col = None if stratum_column is None else _resolve_stratum_column(cols, stratum_column)
    other_cols = [c for c in cols if c != stratum_col]
    if not other_cols:
        raise ValueError("Input has no variant data.")
    variant_col = other_cols[0]
    names, codes = _column_codes(table, variant_col)
    if not names:
        raise ValueError(
            f"Input has no variant data: column '{variant_col}' (variant name) is empty."
        )
    if stratum_col is not None:
        all_unique = len(_repeated_stratum_variant_pairs(table, stratum_col, variant_col)) == 0
    else:
        all_unique = len(names) == int(np.count_nonzero(codes < len(names)))

    if primary_metric == "ratio":
        if covariate_column is not None:
            raise UsageOptionError(
                "--covariate-column is only supported for row-level conversion_rate or arpu data, "
                "not ratio."
            )
        _reject_misplaced_control_column(table, value_positions=2, ordered_cols=other_cols)
        if all_unique:
            return "aggregated"
        control_col = _find_control_column(table, skip_cols=3, ordered_cols=other_cols)
        data_cols = [c for c in other_cols if c != control_col]
        if len(data_cols) == 3:
            return "row_level"
        _reject_trimmed_label_clashes(table, [variant_col, stratum_col])
        if stratum_col is not None:
            pairs = _repeated_stratum_variant_pairs(table, stratum_col, variant_col)
            pair_desc = ", ".join(f"({s}, {v})" for s, v in pairs)
            raise ValueError(
                f"Stratum/variant pair(s) {pair_desc} appear in more than one row, "
                f"but the table has {len(data_cols) - 1} value columns. Row-level ratio input "
                "must be: name, numerator, denominator [, is_control] plus stratum column. "
                "For aggregated ratio input, combine rows so each (stratum, variant) appears once.\n"
                + AGGREGATED_LAYOUT_HELP
            )
        raise ValueError(
            _numeric_names_hint(names, variant_col)
            + f"Variant name(s) {', '.join(_repeated_names(table))} appear in more than one row, "
            f"but the table has {len(data_cols) - 1} value columns. Row-level ratio input must "
            "be exactly: name, numerator, denominator [, is_control]. For aggregated ratio input, "
            "combine rows so each variant appears once.\n" + AGGREGATED_LAYOUT_HELP
        )

    _reject_misplaced_control_column(table, value_positions=1, ordered_cols=other_cols)
    if all_unique:
        if covariate_column is not None:
            raise UsageOptionError(
                "--covariate-column requires row-level CSV/XLSX data "
                "(aggregated inputs have no individual rows)."
            )
        return "aggregated"

    cov_cols = (
        [] if covariate_column is None else _resolve_covariate_columns(cols, covariate_column)
    )
    control_col = _find_control_column(
        table, skip_cols=2, exclude_cols=set(cov_cols), ordered_cols=other_cols
    )
    cov_set = set(cov_cols)
    data_cols = [c for c in other_cols if c != control_col and c not in cov_set]
    if len(data_cols) <= 2:
        return "row_level"
    _reject_trimmed_label_clashes(table, [variant_col, stratum_col])
    if stratum_col is not None:
        pairs = _repeated_stratum_variant_pairs(table, stratum_col, variant_col)
        pair_desc = ", ".join(f"({s}, {v})" for s, v in pairs)
        raise ValueError(
            f"Stratum/variant pair(s) {pair_desc} appear in more than one row, but "
            f"the table has {len(data_cols) - 1} value columns. Row-level input must be: "
            "name, outcome [, is_control] plus stratum column. For aggregated input, combine rows "
            "so each (stratum, variant) appears once.\n" + AGGREGATED_LAYOUT_HELP
        )
    hint = _numeric_names_hint(names, variant_col)
    # Numeric names mean the columns are out of order, so a text column is not the stray one.
    stray = [] if hint else _stray_columns(table, data_cols[2:])
    if stray:
        raise ValueError(
            f"Variant name(s) {', '.join(_repeated_names(table))} appear in more than one row, "
            "so this is row-level input (name, outcome [, is_control]), but "
            f"{' and '.join(stray)}, which is neither an outcome nor is_control. Delete the "
            "column." + _mapping_hint(list(table.columns))
        )
    raise ValueError(
        hint
        + f"Variant name(s) {', '.join(_repeated_names(table))} appear in more than one row, but "
        f"the table has {len(data_cols) - 1} value columns. Row-level input must be exactly: "
        "name, outcome [, is_control]. For aggregated input, combine rows so each variant "
        "appears once.\n" + AGGREGATED_LAYOUT_HELP
    )


def _stray_columns(table: Table, cols: Sequence[str]) -> list[str]:
    """Describe each of ``cols`` that has no header or holds text, so no value can be read."""
    order = list(table.columns)
    notes = []
    for col in cols:
        column = table.columns[col]
        values = column.distinct if isinstance(column, Factor) else []
        text = next((v for v in values if not is_blank(v) and parse_number(v) is None), None)
        if text is None and col.strip():
            continue
        where = f"column {order.index(col) + 1} " + (f"('{col}')" if col.strip() else "(no header)")
        notes.append(where + ("" if text is None else f" holds text such as {str(text)!r}"))
    return notes


def default_control(names: Sequence[str]) -> str:
    """The control when no is_control column says: the arm named 'control', else the first.

    Taking the first row alone made the arm named "control" the treatment whenever an export
    happened to list another arm first (sorted by time, say), flipping every lift's sign.
    """
    named = [name for name in names if name.strip().lower() == "control"]
    if len(named) > 1:
        raise ValueError(
            f"Variants {', '.join(map(repr, named))} are all named 'control'; add an is_control "
            "column (or map one with --columns ...,is_control=...) to say which is the control."
        )
    return named[0] if named else names[0]


def _control_flags(
    table: Table, control_col: str | None, names: list[str], rows_by_variant: list[np.ndarray]
) -> dict[str, bool]:
    """Whether each variant is the control: any true flag, else ``default_control``."""
    if not control_col:
        control = default_control(names)
        return {name: name == control for name in names}
    flags = table.columns[control_col].flags()
    return {
        name: bool(flags[rows].any()) for name, rows in zip(names, rows_by_variant, strict=True)
    }


def _build_payload_from_ratio_row_level(table: Table, defaults: dict[str, Any]) -> dict[str, Any]:
    if defaults.get("winsorize") is not None:
        raise UsageOptionError("--winsorize is only supported for row-level ARPU data.")
    if defaults.get("bootstrap_samples") is not None:
        raise UsageOptionError("--bootstrap-samples is only supported for row-level ARPU data.")
    if defaults.get("cuped_folds") is not None:
        raise UsageOptionError(
            "--cuped-folds is only supported for row-level conversion_rate or arpu data with "
            "--covariate-column, not ratio."
        )
    cols = list(table.columns)
    stratum_column = defaults.get("stratum_column")
    stratum_col = (
        None
        if stratum_column is None
        else _resolve_stratum_column(cols, stratum_column, mapped_roles=table.roles)
    )
    other_cols = [c for c in cols if c != stratum_col]
    if len(other_cols) < 3:
        raise ValueError(
            "Row-level ratio input requires at least 3 columns: variant name, numerator, denominator."
        )
    variant_col = other_cols[0]
    num_col = other_cols[1]
    den_col = other_cols[2]
    control_col = _find_control_column(table, skip_cols=3, ordered_cols=other_cols)
    data_cols = [c for c in other_cols if c != control_col]
    if len(data_cols) != 3:
        raise ValueError(
            "Row-level ratio input must have layout: name, numerator, denominator [, is_control]."
        )

    if stratum_col is not None:
        _reject_blank_column_cells(table, stratum_col, "Stratum")
        _reject_blank_column_cells(table, variant_col, "Variant")

    names, codes = _column_codes(table, variant_col)
    if not names:
        raise ValueError("Row-level input has no variant data.")
    named = codes < len(names)
    named_rows, positions_by_variant = _group_rows(codes, named, len(names))
    is_control = _control_flags(
        table, control_col, names, [named_rows[p] for p in positions_by_variant]
    )
    interpretation: dict[str, Any] = {}
    kept = _skip_blank_outcomes(table, names, codes, (num_col, den_col), interpretation)
    named_rows, positions_by_variant = _group_rows(codes, kept, len(names))
    rows_by_variant = [named_rows[positions] for positions in positions_by_variant]

    num_all = table.columns[num_col].finite_floats(named_rows)
    den_all = table.columns[den_col].finite_floats(named_rows)
    if num_all is None or den_all is None or bool((den_all < 0.0).any()):
        _raise_first_invalid(table, names, rows_by_variant, (num_col, den_col), nonnegative=den_col)

    arm_sums: dict[str, tuple[float, float, float]] = {}
    strata_sums: dict[str, dict[str, tuple[float, float, float]]] = {}

    def _ratio_sums(
        positions: np.ndarray, centred: dict[str, tuple[float, float, float]], name: str
    ) -> dict[str, float]:
        num = num_all[positions]
        den = den_all[positions]
        # Overflow to inf is silent here; validation reports it.
        with np.errstate(over="ignore", invalid="ignore"):
            # The raw sums give the means and the checks; the variance comes from sums centred
            # on each arm's mean, which a large offset cannot cancel away (issue #402).
            centred[name] = row_ratio_centred_sums(num, den)
            return {
                "numerator_sum": float(np.sum(num)),
                "numerator_sum_squares": float(num @ num),
                "denominator_sum": float(np.sum(den)),
                "denominator_sum_squares": float(den @ den),
                "numerator_denominator_sum": float(num @ den),
            }

    variants: list[dict[str, Any]] = []
    for name, positions in zip(names, positions_by_variant, strict=True):
        variant_obj: dict[str, Any] = {
            "name": name,
            "is_control": is_control[name],
            "visitors": int(positions.size),
        }
        if positions.size:
            variant_obj.update(_ratio_sums(positions, arm_sums, name))
        else:
            variant_obj.update(dict.fromkeys(_RATIO_SUM_ROLES, 0.0))
        variants.append(variant_obj)

    strata_payload: list[dict[str, Any]] | None = None
    if stratum_col is not None:
        s_names, s_codes = _column_codes(table, stratum_col)
        s_codes_named = s_codes[named_rows]
        if bool((s_codes_named >= len(s_names)).any()):
            raise ValueError(f"Stratum column '{stratum_col}' contains empty/blank values.")
        strata_payload = []
        for s_idx, s_name in enumerate(s_names):
            s_variants: list[dict[str, Any]] = []
            for v_name, positions in zip(names, positions_by_variant, strict=True):
                sel = positions[s_codes_named[positions] == s_idx]
                if sel.size == 0:
                    continue
                s_variants.append(
                    {
                        "name": v_name,
                        "is_control": is_control[v_name],
                        "visitors": int(sel.size),
                        **_ratio_sums(sel, strata_sums.setdefault(s_name, {}), v_name),
                    }
                )
            if s_variants:  # none when every outcome in the stratum is blank
                strata_payload.append({"name": s_name, "variants": s_variants})

    interpretation["_ratio_row_moments"] = RowRatioMomentsPayload(arm_sums, strata_sums)
    column_roles: dict[str, str] = {
        "variant": variant_col,
        "numerator": num_col,
        "denominator": den_col,
    }
    if stratum_col:
        column_roles["stratum"] = stratum_col
    if control_col:
        column_roles["is_control"] = control_col
    return _build_final_payload(
        variants,
        "ratio",
        defaults,
        source_type="row_level",
        column_roles=column_roles,
        extra_interpretation=interpretation,
        strata=strata_payload,
    )


def _populate_covariate_fields(
    variant_obj: dict[str, Any], y_arr: np.ndarray, x_mat: np.ndarray
) -> None:
    """Attach single- or multi-covariate CUPED sufficient statistics to ``variant_obj``."""
    # Sums that overflow are rejected by the engine's magnitude check.
    with np.errstate(over="ignore", invalid="ignore"):
        if x_mat.shape[1] == 1:
            x_arr = x_mat[:, 0]
            variant_obj["covariate_sum"] = float(np.sum(x_arr))
            variant_obj["covariate_sum_squares"] = float(np.sum(x_arr * x_arr))
            variant_obj["outcome_covariate_sum"] = float(np.sum(y_arr * x_arr))
        else:
            gram = x_mat.T @ x_mat
            gram = 0.5 * (gram + gram.T)
            variant_obj["covariate_sums"] = [float(v) for v in np.sum(x_mat, axis=0)]
            variant_obj["covariate_gram"] = [[float(v) for v in row] for row in gram]
            variant_obj["outcome_covariate_sums"] = [float(v) for v in (x_mat.T @ y_arr)]


def _winsorize_covariates(
    cov_mats: dict[str, np.ndarray], cov_cols: Sequence[str], quantile: float
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Cap each covariate at its own pooled ``quantile`` (``--winsorize-covariates``).

    Blank cells (NaN, under ``--cuped-missing indicator``) take no part in the cap and stay
    blank, so the cap and counts describe observed values only and the fill comes after
    (issue #406). A covariate holding only 0 and 1 is left as it is: it has no tail to cap. A cap that
    would make a covariate constant is an error rather than a silent loss: CUPED gives a
    constant covariate no weight, so its variance reduction would drop to 0. Returns the
    capped matrices and each capped covariate's winsorization diagnostics.
    """
    mats = {name: mat.copy() for name, mat in cov_mats.items()}
    diags: dict[str, Any] = {}
    for j, c in enumerate(cov_cols):
        raw = {name: mat[~np.isnan(mat[:, j]), j] for name, mat in cov_mats.items()}
        pooled = np.concatenate(list(raw.values()))
        if np.isin(pooled, (0.0, 1.0)).all():
            continue
        _, diag = winsorize_pooled(raw, quantile)
        cap = diag["cap_value"]
        if cap <= pooled.min() < pooled.max():
            raise ValueError(
                f"--winsorize-covariates would cap covariate '{c}' at {cap:g}, its smallest "
                f"value, which {np.mean(pooled == pooled.min()):.1%} of its non-blank values hold: the capped "
                "covariate is constant, so CUPED would remove no variance with it. Run without "
                "--winsorize-covariates to use it uncapped, or cap the other covariates upstream."
            )
        diag.pop("quantile", None)
        diags[c] = diag
        for mat in mats.values():
            mat[:, j] = np.minimum(mat[:, j], cap)  # NaN stays NaN
    return mats, diags


def _winsorize_covariates_option(defaults: dict[str, Any]) -> bool:
    """Whether ``--winsorize-covariates`` is set, rejecting non-boolean config values."""
    value = defaults.get("winsorize_covariates")
    if value is not None and not isinstance(value, bool):
        raise UsageOptionError(f"--winsorize-covariates must be true or false, got {value!r}.")
    return bool(value)


def _covariate_floats(
    table: Table, cov_cols: Sequence[str], rows: np.ndarray, *, allow_blank: bool
) -> list[np.ndarray] | None:
    """Each covariate's cells at ``rows`` as floats, or None if any cell is invalid.

    With ``allow_blank``, a blank cell is NaN instead of invalid.
    """
    out: list[np.ndarray] = []
    for c in cov_cols:
        column = table.columns[c]
        blank = column.blank() if allow_blank else None
        blank_at = None if blank is None else blank[rows]
        if blank_at is None or not blank_at.any():
            values = column.finite_floats(rows)
        else:
            observed = column.finite_floats(rows[~blank_at])
            values = None if observed is None else np.full(rows.size, np.nan)
            if values is not None and observed is not None:
                values[~blank_at] = observed
        if values is None:
            return None
        out.append(values)
    return out


def _fill_blank_covariates(
    cov_mats: dict[str, np.ndarray], cov_cols: list[str]
) -> tuple[dict[str, np.ndarray], list[str], dict[str, Any]]:
    """Fill blank covariate cells (NaN) with 0 and mark them (``--cuped-missing indicator``).

    Each covariate with at least one blank gets a 0/1 ``<column>_missing`` covariate,
    appended after the covariates; one with no blank gets none. Returns the matrices, the
    covariate names, and the missing-value diagnostics.
    """
    columns = {
        name: [mat[:, j].copy() for j in range(mat.shape[1])] for name, mat in cov_mats.items()
    }
    names = list(cov_cols)
    diag: dict[str, Any] = {"policy": "indicator", "fill_value": 0.0, "covariates": {}}
    for j, c in enumerate(cov_cols):
        masks = {name: np.isnan(cols[j]) for name, cols in columns.items()}
        pooled = np.concatenate(list(masks.values()))
        if pooled.all():
            raise ValueError(
                f"Covariate '{c}' is blank in every row; drop it from --covariate-column."
            )
        indicator = f"{c}_missing" if pooled.any() else None
        if indicator is not None:
            if indicator in names:
                raise ValueError(
                    f"Cannot add the missing-value indicator {indicator!r}: a covariate "
                    "already has that name."
                )
            names.append(indicator)
            for name, cols in columns.items():
                cols[j] = np.where(masks[name], 0.0, cols[j])
                cols.append(masks[name].astype(float))
        diag["covariates"][c] = {
            "missing_count": int(pooled.sum()),
            "missing_rate": float(pooled.mean()) if pooled.size else 0.0,
            "per_variant_missing": {name: int(m.sum()) for name, m in masks.items()},
            "indicator": indicator,
        }
    return {name: np.column_stack(cols) for name, cols in columns.items()}, names, diag


def _covariates_equal_to_outcome(
    outcomes: dict[str, np.ndarray], cov_mats: dict[str, np.ndarray], cov_cols: list[str]
) -> list[str]:
    """Covariates that hold the outcome's own value on every row where they are not blank.

    Read from the raw cells, before capping or filling blanks can hide a copied outcome
    column from the engine's explained-variance check (issue #156). A constant outcome
    matches nothing: two equal constants are not a copy.
    """
    if not cov_mats:
        return []
    y = np.concatenate([outcomes[name] for name in cov_mats])
    x_all = np.vstack(list(cov_mats.values()))
    copies: list[str] = []
    for j, c in enumerate(cov_cols):
        seen = ~np.isnan(x_all[:, j])
        y_seen = y[seen]
        if y_seen.size and y_seen.min() != y_seen.max() and np.array_equal(x_all[seen, j], y_seen):
            copies.append(c)
    return copies


def _cuped_missing_indicator(defaults: dict[str, Any]) -> bool:
    """Whether ``--cuped-missing indicator`` is set, rejecting values other than error/indicator."""
    cuped_missing = defaults.get("cuped_missing")
    if cuped_missing not in (None, "error", "indicator"):
        raise UsageOptionError(
            f"--cuped-missing must be 'error' or 'indicator', got {cuped_missing!r}."
        )
    return cuped_missing == "indicator"


def _attach_row_cuped(
    extra_interpretation: dict[str, Any],
    arms_data: list[tuple[str, bool, np.ndarray, np.ndarray]],
    cuped_folds: int | None,
    raw_seed: Any,
    cov_cols: list[str],
) -> None:
    """Attach what only the raw rows can give: centred moments and any cross-fitting."""
    # An arm with no usable rows has no moments; the engine rejects its zero visitors.
    if all(y.size for _, _, y, _ in arms_data):
        origin, moments = row_level_cuped_moments([(name, y, x) for name, _, y, x in arms_data])
        extra_interpretation["_cuped_row_moments"] = RowCupedMomentsPayload(origin, moments)
    if cuped_folds is None:
        return
    seed = 7 if raw_seed is None else int(raw_seed)
    cf_arms, cf_diag = compute_cross_fitted_cuped(
        arms_data,
        n_folds=cuped_folds,
        seed=seed,
        covariate_names=cov_cols,
    )
    extra_interpretation["_cuped_cross_fit"] = CrossFitCupedPayload(
        folds=int(cuped_folds),
        seed=seed,
        arms={
            arm_name: {
                "mean": arm.mean,
                "var": arm.var,
                "ss": arm.ss,
                "n": arm.n,
                "theta_x_se": arm.theta_x_se,
                "pool_loading": list(arm.pool_loading),
                "control_cov": arm.control_cov,
                "control_spread": arm.control_spread,
            }
            for arm_name, arm in cf_arms.items()
        },
        diagnostics=cf_diag,
    )


def _build_payload_from_row_level(
    rows: Sequence[dict[str, Any]], defaults: dict[str, Any] | None = None
) -> dict[str, Any]:
    defaults = defaults or {}
    table = Table.from_rows(rows)
    stratum_column = defaults.get("stratum_column")
    covariate_column = defaults.get("covariate_column")
    winsorize_covariates = _winsorize_covariates_option(defaults)
    if winsorize_covariates:
        if defaults.get("winsorize") is None:
            raise UsageOptionError("--winsorize-covariates requires --winsorize.")
        if covariate_column is None:
            raise UsageOptionError(
                "--winsorize-covariates requires --covariate-column (or covariate= in --columns)."
            )
    missing_indicator = _cuped_missing_indicator(defaults)
    if missing_indicator and covariate_column is None:
        raise UsageOptionError(
            "--cuped-missing indicator requires --covariate-column (or covariate= in --columns)."
        )
    cuped_folds = defaults.get("cuped_folds")
    if cuped_folds is not None:
        if isinstance(cuped_folds, bool) or not isinstance(cuped_folds, int) or cuped_folds < 2:
            raise ValueError(f"--cuped-folds must be an integer >= 2, got {cuped_folds!r}.")
        if stratum_column is not None:
            raise UsageOptionError(
                "Stratified analysis (--stratum-column) cannot be combined with CUPED "
                "(--cuped-folds)."
            )
        if covariate_column is None:
            raise UsageOptionError(
                "--cuped-folds requires --covariate-column (or covariate= in --columns)."
            )
    if stratum_column is not None:
        if covariate_column is not None:
            raise UsageOptionError(
                "Stratified analysis (--stratum-column) cannot be combined with CUPED "
                "(--covariate-column)."
            )
        if defaults.get("winsorize") is not None:
            raise UsageOptionError(
                "--winsorize cannot be combined with stratified analysis (--stratum-column)."
            )
        if defaults.get("bootstrap_samples") is not None:
            raise UsageOptionError(
                "--bootstrap-samples cannot be combined with stratified analysis (--stratum-column)."
            )
    if covariate_column is not None and defaults.get("bootstrap_samples") is not None:
        raise UsageOptionError(
            "--bootstrap-samples cannot be combined with CUPED (--covariate-column): the "
            "bootstrap resamples the unadjusted outcome, so it does not check the CUPED interval."
        )
    if defaults.get("primary_metric") == "ratio":
        return _build_payload_from_ratio_row_level(table, defaults)
    cols = list(table.columns)
    stratum_col = (
        None
        if stratum_column is None
        else _resolve_stratum_column(cols, stratum_column, mapped_roles=table.roles)
    )
    other_cols = [c for c in cols if c != stratum_col]
    if len(other_cols) < 2:
        raise ValueError("Row-level input requires at least 2 columns: variant name and outcome.")
    variant_col = other_cols[0]
    outcome_col = other_cols[1]
    cov_cols = (
        []
        if covariate_column is None
        else _resolve_covariate_columns(cols, covariate_column, mapped_roles=table.roles)
    )
    cov_names = list(cov_cols)
    control_col = _find_control_column(
        table, skip_cols=2, exclude_cols=set(cov_cols), ordered_cols=other_cols
    )

    names, codes = _column_codes(table, variant_col)
    if not names:
        raise ValueError("Row-level input has no variant data.")
    named = codes < len(names)
    named_rows, positions_by_variant = _group_rows(codes, named, len(names))
    rows_by_variant = [named_rows[positions] for positions in positions_by_variant]

    # The data picks the metric only when none was requested: a requested arpu is a mean of the
    # column even when every value is 0 or 1 (a count such as orders per user on an early look).
    is_binary = table.columns[outcome_col].is_binary()
    primary_metric = defaults.get("primary_metric") or ("conversion_rate" if is_binary else "arpu")
    is_conversion = primary_metric == "conversion_rate"
    if is_conversion and not is_binary:
        raise UsageOptionError(
            f"Row-level outcome column '{outcome_col}' is continuous; conversion_rate needs "
            "0/1 outcomes. Pass --primary-metric arpu, or omit it to choose from the data."
        )

    if primary_metric == "quantile" and (stratum_col is not None or cov_cols):
        raise UsageOptionError(
            "--primary-metric quantile cannot be combined with stratified analysis "
            "(--stratum-column) or CUPED (--covariate-column)."
        )
    winsorize = defaults.get("winsorize")
    bootstrap_samples = defaults.get("bootstrap_samples")
    if primary_metric != "arpu":
        if winsorize is not None:
            raise UsageOptionError("--winsorize is only supported for row-level ARPU data.")
        if bootstrap_samples is not None:
            raise UsageOptionError("--bootstrap-samples is only supported for row-level ARPU data.")

    is_control_by_name = _control_flags(table, control_col, names, rows_by_variant)

    extra_interpretation: dict[str, Any] = {}
    kept = _skip_blank_outcomes(table, names, codes, (outcome_col,), extra_interpretation)
    kept_rows, kept_positions = _group_rows(codes, kept, len(names))
    kept_by_variant = [kept_rows[positions] for positions in kept_positions]
    variants: list[dict[str, Any]] = []
    strata_payload: list[dict[str, Any]] | None = None
    if is_conversion and primary_metric != "quantile":
        outcomes = table.columns[outcome_col].flags().astype(float)
        cov_mats: dict[str, np.ndarray] = {}
        if cov_cols:
            cov_converted = _covariate_floats(
                table, cov_cols, kept_rows, allow_blank=missing_indicator
            )
            if cov_converted is None:
                _raise_first_invalid(
                    table,
                    names,
                    kept_by_variant,
                    tuple(cov_cols),
                    covariates=cov_cols,
                    allow_blank_covariates=missing_indicator,
                )
            for name, positions in zip(names, kept_positions, strict=True):
                cov_mats[name] = np.column_stack([arr[positions] for arr in cov_converted])
            copies = _covariates_equal_to_outcome(
                {n: outcomes[r] for n, r in zip(names, kept_by_variant, strict=True)},
                cov_mats,
                cov_cols,
            )
            if copies:
                extra_interpretation["covariates_equal_to_outcome"] = copies
            if missing_indicator:
                cov_mats, cov_names, extra_interpretation["cuped_missing"] = _fill_blank_covariates(
                    cov_mats, cov_cols
                )
        cuped_data: list[tuple[str, bool, np.ndarray, np.ndarray]] = []
        for name, v_rows in zip(names, kept_by_variant, strict=True):
            y_arr = outcomes[v_rows]
            variant_obj: dict[str, Any] = {
                "name": name,
                "is_control": is_control_by_name[name],
                "visitors": int(v_rows.size),
                "conversions": int(y_arr.sum()),
            }
            if cov_mats:
                x_mat = cov_mats[name]
                _populate_covariate_fields(variant_obj, y_arr, x_mat)
                cuped_data.append((name, is_control_by_name[name], y_arr, x_mat))
            variants.append(variant_obj)
        if cuped_data:
            _attach_row_cuped(
                extra_interpretation,
                cuped_data,
                cuped_folds,
                defaults.get("random_seed"),
                cov_names,
            )

        if stratum_col is not None:
            _reject_blank_column_cells(table, stratum_col, "Stratum")
            _reject_blank_column_cells(table, variant_col, "Variant")
            s_names, s_codes = _column_codes(table, stratum_col)
            strata_payload = []
            for s_idx, s_name in enumerate(s_names):
                s_variants: list[dict[str, Any]] = []
                for v_name, v_rows in zip(names, kept_by_variant, strict=True):
                    sel_rows = v_rows[s_codes[v_rows] == s_idx]
                    if sel_rows.size == 0:
                        continue
                    y_arr = outcomes[sel_rows]
                    s_variants.append(
                        {
                            "name": v_name,
                            "is_control": is_control_by_name[v_name],
                            "visitors": int(sel_rows.size),
                            "conversions": int(y_arr.sum()),
                        }
                    )
                if s_variants:  # none when every outcome in the stratum is blank
                    strata_payload.append({"name": s_name, "variants": s_variants})
    else:
        fields = (outcome_col, *cov_cols)
        y_all = table.columns[outcome_col].finite_floats(kept_rows)
        cov_arrays = _covariate_floats(table, cov_cols, kept_rows, allow_blank=missing_indicator)
        if y_all is None or cov_arrays is None:
            _raise_first_invalid(
                table,
                names,
                [kept_rows[positions] for positions in kept_positions],
                fields,
                covariates=cov_cols,
                allow_blank_covariates=missing_indicator,
            )
        raw_arrays: dict[str, np.ndarray] = {}
        cov_mats: dict[str, np.ndarray] = {}
        for name, positions in zip(names, kept_positions, strict=True):
            raw_arrays[name] = y_all[positions]
            if cov_arrays:
                cov_mats[name] = np.column_stack([arr_c[positions] for arr_c in cov_arrays])

        copies = _covariates_equal_to_outcome(raw_arrays, cov_mats, cov_cols)
        if copies:
            extra_interpretation["covariates_equal_to_outcome"] = copies
        if winsorize is not None:
            arrays, winsor_diag = winsorize_pooled(raw_arrays, winsorize)
            if winsorize_covariates:
                cov_mats, winsor_diag["covariates"] = _winsorize_covariates(
                    cov_mats, cov_cols, winsorize
                )
            extra_interpretation["winsorization"] = winsor_diag
        else:
            arrays = raw_arrays
        if cov_mats and missing_indicator:
            cov_mats, cov_names, extra_interpretation["cuped_missing"] = _fill_blank_covariates(
                cov_mats, cov_cols
            )

        if primary_metric != "quantile":
            extra_interpretation["arpu_tail_diagnostics"] = row_level_tail_diagnostics(arrays)

        cuped_data = []
        arm_ss: dict[str, float] = {}
        strata_ss: dict[str, dict[str, float]] = {}
        for name, arr in arrays.items():
            metric_fields: dict[str, Any] = (
                # The quantile and its standard error need the values themselves.
                {"values": arr.tolist()}
                if primary_metric == "quantile"
                else {
                    "conversions": int(np.sum(arr > 0.0)),
                    "revenue_sum": float(np.sum(arr)),
                    "revenue_sum_squares": float(np.sum(arr * arr)),
                }
            )
            if primary_metric != "quantile" and arr.size:
                arm_ss[name] = row_centred_ss(arr)
            variant_obj = {
                "name": name,
                "is_control": is_control_by_name[name],
                "visitors": int(arr.size),
                **metric_fields,
            }
            if cov_cols:
                x_mat = cov_mats[name]
                _populate_covariate_fields(variant_obj, arr, x_mat)
                cuped_data.append((name, is_control_by_name[name], arr, x_mat))
            variants.append(variant_obj)
        if cuped_data:
            _attach_row_cuped(
                extra_interpretation,
                cuped_data,
                cuped_folds,
                defaults.get("random_seed"),
                cov_names,
            )

        if stratum_col is not None:
            s_names, s_codes = _column_codes(table, stratum_col)
            outcome_present = ~table.blank_rows((outcome_col,))
            if bool((outcome_present & (s_codes >= len(s_names))).any()):
                raise ValueError(f"Stratum column '{stratum_col}' contains empty/blank values.")
            if bool((outcome_present & (~named)).any()):
                raise ValueError(f"Variant column '{variant_col}' contains empty/blank values.")
            s_codes_present = s_codes[kept_rows]
            strata_payload = []
            for s_idx, s_name in enumerate(s_names):
                s_variants = []
                for v_name, positions in zip(names, kept_positions, strict=True):
                    sel = positions[s_codes_present[positions] == s_idx]
                    if sel.size == 0:
                        continue
                    arr = y_all[sel]
                    strata_ss.setdefault(s_name, {})[v_name] = row_centred_ss(arr)
                    s_variants.append(
                        {
                            "name": v_name,
                            "is_control": is_control_by_name[v_name],
                            "visitors": int(arr.size),
                            "conversions": int(np.sum(arr > 0.0)),
                            "revenue_sum": float(np.sum(arr)),
                            "revenue_sum_squares": float(np.sum(arr * arr)),
                        }
                    )
                if s_variants:  # none when every outcome in the stratum is blank
                    strata_payload.append({"name": s_name, "variants": s_variants})
        if arm_ss:
            extra_interpretation["_arpu_row_moments"] = RowArpuMomentsPayload(arm_ss, strata_ss)

        if bootstrap_samples is not None:
            control_names = [n for n, is_c in is_control_by_name.items() if is_c]
            treatment_names = [n for n, is_c in is_control_by_name.items() if not is_c]
            if len(control_names) == 1 and treatment_names:
                method = defaults.get("method") or "bayesian"
                raw_alpha = defaults.get("alpha")
                alpha = 0.05 if raw_alpha is None else float(raw_alpha)
                # Match the comparison intervals: 1 - alpha_per_comparison, or the Bayesian
                # credible level 1 - alpha (Bayesian mode applies no correction).
                if method in {"fixed", "sequential", "group-sequential"}:
                    correction = defaults.get("correction") or "bonferroni"
                    alpha_boot = interval_alpha(alpha, len(treatment_names), correction)
                else:
                    alpha_boot = alpha
                raw_seed = defaults.get("random_seed")
                base_seed = 7 if raw_seed is None else int(raw_seed)
                control_arr = arrays[control_names[0]]
                row_count = sum(control_arr.size + arrays[t].size for t in treatment_names)
                if bootstrap_samples * row_count > MAX_BOOTSTRAP_DRAWS:
                    raise UsageOptionError(
                        f"--bootstrap-samples {bootstrap_samples:,} would resample "
                        f"{bootstrap_samples * row_count:,} rows, over the {MAX_BOOTSTRAP_DRAWS:,} "
                        f"limit (minutes of CPU); use at most {max(100, MAX_BOOTSTRAP_DRAWS // row_count):,}"
                        " for this data. 10,000 resamples is usually enough."
                    )
                boot_ci: dict[str, dict[str, Any]] = {}
                for idx, t_name in enumerate(treatment_names):
                    lo, hi = bootstrap_mean_diff_ci(
                        control_arr,
                        arrays[t_name],
                        n_bootstrap=bootstrap_samples,
                        alpha=alpha_boot,
                        seed=base_seed + idx,
                    )
                    boot_ci[t_name] = {
                        "ci_low": lo,
                        "ci_high": hi,
                        "n_bootstrap": int(bootstrap_samples),
                        "confidence_level": interval_level(alpha_boot),
                    }
                extra_interpretation["bootstrap_ci"] = boot_ci

    column_roles = {"variant": variant_col, "outcome": outcome_col}
    if len(cov_cols) == 1:
        column_roles["covariate"] = cov_cols[0]
    elif len(cov_cols) >= 2:
        for idx, c in enumerate(cov_cols, 1):
            column_roles[f"covariate_{idx}"] = c
    if stratum_col:
        column_roles["stratum"] = stratum_col
    if control_col:
        column_roles["is_control"] = control_col
    return _build_final_payload(
        variants,
        primary_metric,
        defaults,
        source_type="row_level",
        column_roles=column_roles,
        extra_interpretation=extra_interpretation,
        strata=strata_payload,
        covariate_names=cov_names if len(cov_names) >= 2 else None,
    )


AGGREGATED_LAYOUT_HELP = (
    "Aggregated input layouts (one row per variant, columns by position):\n"
    "  name, visitors, conversions [, is_control]\n"
    "  name, visitors, revenue_sum, revenue_sum_squares [, is_control]\n"
    "  name, visitors, conversions, revenue_sum, revenue_sum_squares [, is_control]\n"
    "  name, visitors, numerator_sum, numerator_sum_squares, denominator_sum, "
    "denominator_sum_squares, numerator_denominator_sum [, is_control]"
)


def _pool_aggregated_strata_variants(
    strata_payload: list[dict[str, Any]],
    variant_order: list[str],
    *,
    has_conversions: bool,
    has_revenue: bool,
    has_ratio: bool,
) -> list[dict[str, Any]]:
    pooled: list[dict[str, Any]] = []
    for v_name in variant_order:
        matching = [
            v for stratum in strata_payload for v in stratum["variants"] if v["name"] == v_name
        ]
        obj: dict[str, Any] = {
            "name": v_name,
            "is_control": matching[0]["is_control"],
            "visitors": sum(int(v["visitors"]) for v in matching),
        }
        if has_conversions:
            obj["conversions"] = sum(int(v["conversions"]) for v in matching)
        if has_revenue:
            obj["revenue_sum"] = float(sum(float(v["revenue_sum"] or 0.0) for v in matching))
            obj["revenue_sum_squares"] = float(
                sum(float(v["revenue_sum_squares"] or 0.0) for v in matching)
            )
        if has_ratio:
            for field in (
                "numerator_sum",
                "numerator_sum_squares",
                "denominator_sum",
                "denominator_sum_squares",
                "numerator_denominator_sum",
            ):
                obj[field] = float(sum(float(v[field]) for v in matching))
        pooled.append(obj)
    return pooled


def _reject_blank_revenue_cells(table: Table, revenue_cols: tuple[str, str]) -> None:
    """Name the row of a blank revenue cell, or the column when it is blank in every row."""
    for field, col in zip(("revenue_sum", "revenue_sum_squares"), revenue_cols, strict=True):
        blank = table.blank_rows([col])
        if blank.all():
            fix = (
                " If the table holds conversions, not revenue, delete the empty column so it is "
                "read as name, visitors, conversions."
                if table.roles is None
                else ""
            )
            raise ValueError(
                f"Column '{col}' ({field}) is blank in every row, and ARPU from aggregated data "
                f"needs it.{fix}\n" + AGGREGATED_LAYOUT_HELP
            )
        if blank.any():
            number = int(table.row_numbers[np.flatnonzero(blank)[0]])
            raise ValueError(
                f"Row {number} has a blank '{col}' cell ({field}). ARPU from aggregated data "
                "needs revenue_sum and revenue_sum_squares in every row: fill it in."
            )


def _build_payload_from_aggregated(
    rows: Sequence[dict[str, Any]], defaults: dict[str, Any] | None = None
) -> dict[str, Any]:
    defaults = defaults or {}
    stratum_column = defaults.get("stratum_column")
    if stratum_column is not None and defaults.get("covariate_column") is not None:
        raise UsageOptionError(
            "Stratified analysis (--stratum-column) cannot be combined with CUPED "
            "(--covariate-column)."
        )
    if defaults.get("cuped_folds") is not None:
        raise UsageOptionError(
            "--cuped-folds requires row-level CSV/XLSX data with --covariate-column "
            "(aggregated inputs have no individual rows)."
        )
    if defaults.get("winsorize") is not None:
        raise UsageOptionError(
            "--winsorize requires row-level ARPU data (aggregated inputs have no individual rows to cap)."
        )
    if _winsorize_covariates_option(defaults):
        raise UsageOptionError(
            "--winsorize-covariates requires row-level ARPU data with --covariate-column."
        )
    if _cuped_missing_indicator(defaults):
        raise UsageOptionError(
            "--cuped-missing indicator requires row-level CSV/XLSX data with --covariate-column."
        )
    if defaults.get("bootstrap_samples") is not None:
        raise UsageOptionError(
            "--bootstrap-samples requires row-level ARPU data (aggregated inputs have no individual rows to resample)."
        )
    table = Table.from_rows(rows)
    cols = list(table.columns)
    stratum_col = (
        None
        if stratum_column is None
        else _resolve_stratum_column(cols, stratum_column, mapped_roles=table.roles)
    )
    other_cols = [c for c in cols if c != stratum_col]
    if table.roles is None:
        while (
            other_cols
            and not other_cols[-1].strip()
            and bool(table.blank_rows([other_cols[-1]]).all())
        ):
            other_cols.pop()
    if len(other_cols) < 3:
        raise ValueError(
            "Aggregated input requires at least 3 columns: variant name, visitors, metric.\n"
            + AGGREGATED_LAYOUT_HELP
        )
    _reject_misplaced_control_column(table, value_positions=2, ordered_cols=other_cols)
    variant_col = other_cols[0]
    visitors_col = other_cols[1]
    control_col = _find_control_column(table, skip_cols=3, ordered_cols=other_cols)
    metric_cols = [c for c in other_cols[2:] if c != control_col]

    conversions_col: str | None = None
    revenue_cols: tuple[str, str] | None = None
    ratio_cols: tuple[str, str, str, str, str] | None = None
    if len(metric_cols) == 1:
        conversions_col = metric_cols[0]
        for number, row in zip(table.row_numbers.tolist(), rows, strict=True):
            value = _to_float_or_none(row.get(conversions_col), conversions_col, number)
            visitors = _to_float_or_none(row.get(visitors_col), visitors_col, number)
            if value is None or visitors is None or visitors < 0:
                continue  # parsing names the blank cell or the negative count
            if value != int(value):
                problem = f"holds {row.get(conversions_col)!r}, but conversions are whole counts"
            elif value > visitors:
                problem = (
                    f"holds {int(value)} conversions but column '{visitors_col}' only "
                    f"{int(visitors)} visitors, and conversions cannot exceed visitors. Count "
                    "visitors who converted, not conversion events"
                )
            else:
                continue
            raise ValueError(
                f"Row {number}: column '{conversions_col}' {problem}. If the column is revenue, "
                "ARPU from aggregated data also needs a revenue_sum_squares column to estimate "
                "variance; alternatively provide row-level data.\n" + AGGREGATED_LAYOUT_HELP
            )
    elif len(metric_cols) == 2:
        if table.roles is None:
            _check_positional_arpu_headers(variant_col, visitors_col, metric_cols)
        revenue_cols = (metric_cols[0], metric_cols[1])
    elif len(metric_cols) == 3:
        conversions_col = metric_cols[0]
        revenue_cols = (metric_cols[1], metric_cols[2])
    elif len(metric_cols) == 5:
        ratio_cols = (
            metric_cols[0],
            metric_cols[1],
            metric_cols[2],
            metric_cols[3],
            metric_cols[4],
        )
    else:
        col_list = ", ".join(str(c) for c in metric_cols)
        raise ValueError(
            f"Could not interpret {len(metric_cols)} metric columns ({col_list}).\n"
            + AGGREGATED_LAYOUT_HELP
        )

    inferred_metric = (
        "ratio"
        if ratio_cols is not None
        else ("arpu" if revenue_cols is not None else "conversion_rate")
    )
    primary_metric = defaults.get("primary_metric") or inferred_metric
    if primary_metric == "quantile":
        raise ValueError(
            "primary_metric 'quantile' needs row-level input (name, outcome [, is_control], one "
            "row per unit): an aggregated table has no values to take a quantile of."
        )
    if primary_metric == "arpu" and revenue_cols is None:
        raise ValueError(
            "primary_metric 'arpu' needs revenue_sum and revenue_sum_squares columns.\n"
            + AGGREGATED_LAYOUT_HELP
        )
    if primary_metric == "arpu" and revenue_cols is not None:
        _reject_blank_revenue_cells(table, revenue_cols)
    if primary_metric == "conversion_rate" and conversions_col is None:
        raise ValueError(
            "primary_metric 'conversion_rate' needs a conversions column.\n"
            + AGGREGATED_LAYOUT_HELP
        )
    if primary_metric == "ratio" and ratio_cols is None:
        raise ValueError(
            "primary_metric 'ratio' needs numerator_sum, numerator_sum_squares, denominator_sum, "
            "denominator_sum_squares, and numerator_denominator_sum columns.\n"
            + AGGREGATED_LAYOUT_HELP
        )

    ratio_fields = (
        "numerator_sum",
        "numerator_sum_squares",
        "denominator_sum",
        "denominator_sum_squares",
        "numerator_denominator_sum",
    )

    def _parse_variant_row(
        row: dict[str, Any], number: int, name: str, is_ctrl: bool
    ) -> dict[str, Any]:
        variant_obj: dict[str, Any] = {
            "name": name,
            "is_control": is_ctrl,
            "visitors": _to_int(row.get(visitors_col), visitors_col, number),
        }
        if conversions_col is not None:
            variant_obj["conversions"] = _to_int(row.get(conversions_col), conversions_col, number)
        if revenue_cols is not None:
            for field, col in zip(
                ("revenue_sum", "revenue_sum_squares"), revenue_cols, strict=True
            ):
                variant_obj[field] = _to_float_or_none(row.get(col), col, number)
        if ratio_cols is not None:
            for field, col in zip(ratio_fields, ratio_cols, strict=True):
                variant_obj[field] = to_finite_float(row.get(col), col, number)
        return variant_obj

    strata_payload: list[dict[str, Any]] | None = None
    variants: list[dict[str, Any]] = []
    if stratum_col is None:
        for number, row in zip(table.row_numbers.tolist(), rows, strict=True):
            name = variant_name(row.get(variant_col))
            if not name:
                continue
            is_ctrl = to_bool(row.get(control_col)) if control_col else False
            variants.append(_parse_variant_row(row, number, name, is_ctrl))
        if not control_col and variants:
            control = default_control([v["name"] for v in variants])
            for v in variants:
                v["is_control"] = v["name"] == control
    else:
        _reject_blank_column_cells(table, stratum_col, "Stratum")
        _reject_blank_column_cells(table, variant_col, "Variant")
        strata_order: list[str] = []
        strata_rows: dict[str, list[dict[str, Any]]] = {}
        seen_pairs: set[tuple[str, str]] = set()
        variant_order: list[str] = []
        for number, row in zip(table.row_numbers.tolist(), rows, strict=True):
            if _is_blank_row(row):
                continue
            name = variant_name(row.get(variant_col))
            s_name = variant_name(row.get(stratum_col))
            if not s_name:
                raise ValueError(f"Stratum column '{stratum_col}' contains empty/blank values.")
            if not name:
                raise ValueError(f"Variant column '{variant_col}' contains empty/blank values.")
            if (s_name, name) in seen_pairs:
                raise ValueError(
                    f"Duplicate row for stratum {s_name!r} and variant {name!r} in aggregated input."
                )
            seen_pairs.add((s_name, name))
            if s_name not in strata_rows:
                strata_order.append(s_name)
                strata_rows[s_name] = []
            if name not in variant_order:
                variant_order.append(name)
            is_ctrl = to_bool(row.get(control_col)) if control_col else False
            strata_rows[s_name].append(_parse_variant_row(row, number, name, is_ctrl))
        if not control_col and variant_order:
            control = default_control(variant_order)
            for stratum_variants in strata_rows.values():
                for v in stratum_variants:
                    v["is_control"] = v["name"] == control
        strata_payload = [{"name": s, "variants": strata_rows[s]} for s in strata_order]
        variants = _pool_aggregated_strata_variants(
            strata_payload,
            variant_order,
            has_conversions=conversions_col is not None,
            has_revenue=revenue_cols is not None,
            has_ratio=ratio_cols is not None,
        )

    column_roles: dict[str, str] = {"variant": variant_col, "visitors": visitors_col}
    if conversions_col:
        column_roles["conversions"] = conversions_col
    if revenue_cols:
        column_roles["revenue_sum"] = revenue_cols[0]
        column_roles["revenue_sum_squares"] = revenue_cols[1]
    if ratio_cols:
        column_roles["numerator_sum"] = ratio_cols[0]
        column_roles["numerator_sum_squares"] = ratio_cols[1]
        column_roles["denominator_sum"] = ratio_cols[2]
        column_roles["denominator_sum_squares"] = ratio_cols[3]
        column_roles["numerator_denominator_sum"] = ratio_cols[4]
    if stratum_col:
        column_roles["stratum"] = stratum_col
    if control_col:
        column_roles["is_control"] = control_col

    return _build_final_payload(
        variants,
        primary_metric,
        defaults,
        source_type="aggregated",
        column_roles=column_roles,
        strata=strata_payload,
    )


def _build_final_payload(
    variants: list[dict[str, Any]],
    primary_metric: str,
    defaults: dict[str, Any],
    source_type: str,
    column_roles: dict[str, str],
    extra_interpretation: dict[str, Any] | None = None,
    strata: list[dict[str, Any]] | None = None,
    covariate_names: list[str] | None = None,
) -> dict[str, Any]:
    interpretation: dict[str, Any] = {
        "source_type": source_type,
        "variant_count": len(variants),
        "column_roles": column_roles,
    }
    if strata is not None:
        interpretation["stratum_count"] = len(strata)
        if "stratum" in column_roles:
            interpretation["stratum_column"] = column_roles["stratum"]
    controls = [v["name"] for v in variants if v.get("is_control")]
    if "is_control" in column_roles:
        interpretation["control_source"] = "is_control_column"
    elif controls:
        named = controls[0].strip().lower() == "control"
        interpretation["control_source"] = "variant_name" if named else "first_variant"
    if extra_interpretation:
        interpretation.update(extra_interpretation)
    payload: dict[str, Any] = {
        "experiment_name": defaults.get("experiment_name", "table_input_experiment"),
        "method": defaults.get("method", "bayesian"),
        "primary_metric": primary_metric,
        "alpha": defaults.get("alpha", 0.05),
        "correction": defaults.get("correction"),
        "sequential_tau": defaults.get("sequential_tau"),
        "quantile": defaults.get("quantile"),
        "decision_thresholds": defaults.get("decision_thresholds"),
        "decision_policy": defaults.get("decision_policy"),
        "guardrails": defaults.get("guardrails", []),
        "samples": defaults.get("samples"),
        "random_seed": defaults.get("random_seed"),
        "priors": defaults.get("priors"),
        "rope": defaults.get("rope"),
        "relative_rope": defaults.get("relative_rope"),
        "non_inferiority_margin": defaults.get("non_inferiority_margin"),
        "expected_split": defaults.get("expected_split"),
        "look_id": defaults.get("look_id"),
        "variants": variants,
        "input_interpretation": interpretation,
    }
    if strata is not None:
        payload["strata"] = strata
    if covariate_names is not None:
        payload["covariate_names"] = covariate_names
    return payload


# Named column mapping (``--columns role=header,...``). The roles are the positional layouts'
# column names, listed in positional order: a mapped table is narrowed to its mapped columns
# in this order and read by the positional builders, so every positional check still applies.
_RATIO_SUM_ROLES = (
    "numerator_sum",
    "numerator_sum_squares",
    "denominator_sum",
    "denominator_sum_squares",
    "numerator_denominator_sum",
)
_AGGREGATED_ROLES = ("visitors", "conversions", "revenue_sum", "revenue_sum_squares")
_AGGREGATED_ROLES += _RATIO_SUM_ROLES
_ROW_LEVEL_ROLES = ("outcome", "numerator", "denominator", "covariate")
# ``unit`` comes last: it is read for data checks and dropped before the positional reader.
COLUMN_ROLES = ("variant", *_AGGREGATED_ROLES, *_ROW_LEVEL_ROLES, "stratum", "is_control", "unit")

_POSITIONAL_ROLE_ALIASES: dict[str, str] = {
    **{role: role for role in COLUMN_ROLES},
    "name": "variant",
    "visitor": "visitors",
    "conversion": "conversions",
    "converters": "conversions",
    "converter": "conversions",
}


def _normalize_role_header(header: str) -> str:
    return re.sub(r"[\s\-]+", "_", header.strip().lower())


def _check_positional_arpu_headers(
    variant_col: str, visitors_col: str, metric_cols: Sequence[str]
) -> None:
    """Reject 4-column positional aggregated tables whose headers contradict the ARPU layout.

    Without ``--columns``, a table with two metric columns is read by position as
    ``variant, visitors, revenue_sum, revenue_sum_squares``. If a header names a recognized
    column role belonging to a different slot (such as ``conversions`` in the ``revenue_sum``
    position or swapped ``revenue_sum``/``revenue_sum_squares``), raise ``ValueError`` (exit 1)
    and suggest ``--columns``. Matching headers and unrecognized/generic headers keep working
    by position.
    """
    expected_slots = (
        ("variant", variant_col),
        ("visitors", visitors_col),
        ("revenue_sum", metric_cols[0]),
        ("revenue_sum_squares", metric_cols[1]),
    )
    contradictions: list[str] = []
    for expected_role, raw_header in expected_slots:
        recognized = _POSITIONAL_ROLE_ALIASES.get(_normalize_role_header(raw_header))
        if recognized is not None and recognized != expected_role:
            contradictions.append(f"'{raw_header}' is in the '{expected_role}' position")
    if contradictions:
        details = "; ".join(contradictions)
        raise ValueError(
            "Aggregated 4-column input headers contradict the positional ARPU layout "
            f"(variant, visitors, revenue_sum, revenue_sum_squares): {details}. "
            "Map columns explicitly with --columns role=header,... (for example "
            "--columns variant=...,visitors=...,conversions=...) or remove extra columns.\n"
            + AGGREGATED_LAYOUT_HELP
        )


def parse_column_mapping(
    value: Any, *, source: str = "--columns", valid_roles: Sequence[str] | None = None
) -> dict[str, str]:
    """Parse a column mapping: ``'role=header,...'`` or a ``{role: header}`` table.

    Roles and headers are stripped of surrounding whitespace. Errors name ``source``.
    """
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise UsageOptionError(f"{source} cannot be empty.")
        pairs: list[tuple[str, str]] = []
        for part in text.split(","):
            if not part.strip():
                raise UsageOptionError(f"Malformed {source} {value!r}: empty entry between commas.")
            role, eq, header = part.partition("=")
            if not eq:
                raise UsageOptionError(
                    f"Malformed {source} entry {part.strip()!r}: expected role=header."
                )
            pairs.append((role, header))
    elif isinstance(value, dict):
        pairs = list(value.items())
        if not pairs:
            raise UsageOptionError(f"{source} cannot be empty.")
    else:
        raise UsageOptionError(
            f"{source} must be 'role=header,...' or a table of role = header, got {value!r}."
        )

    mapping: dict[str, str] = {}
    role_of: dict[str, str] = {}
    for raw_role, raw_header in pairs:
        if not isinstance(raw_role, str) or not isinstance(raw_header, str):
            raise UsageOptionError(
                f"{source} must map role names to header strings, got {raw_role!r} = {raw_header!r}."
            )
        role, header = raw_role.strip(), raw_header.strip()
        roles = COLUMN_ROLES if valid_roles is None else valid_roles
        if role not in roles:
            raise UsageOptionError(
                f"Unknown role {role!r} in {source}. Valid roles: {', '.join(roles)}."
            )
        if not header:
            raise UsageOptionError(f"Malformed {source} entry for {role!r}: empty header.")
        if role in mapping:
            raise UsageOptionError(f"Role {role!r} is mapped more than once in {source}.")
        if header in role_of:
            raise UsageOptionError(
                f"Header {header!r} is mapped to more than one role in {source} "
                f"({role_of[header]}, {role})."
            )
        mapping[role] = header
        role_of[header] = role
    return mapping


@dataclass(frozen=True)
class ColumnMapping:
    """A validated column mapping: roles in positional order, and the shape they describe."""

    roles: dict[str, str]
    shape: str  # "aggregated" or "row_level"
    primary_metric: str | None


def resolve_column_mapping(
    defaults: dict[str, Any], *, source: str = "--columns"
) -> ColumnMapping | None:
    """Validate ``defaults['columns']`` against the roles each input shape needs.

    ``--covariate-column NAME`` (or comma-separated ``NAME1,NAME2``) maps CUPED covariate
    columns and ``--stratum-column NAME`` is an alias for ``stratum=NAME``. Returns None
    without a mapping. Raises ``UsageOptionError``: every problem here is with the mapping
    itself. Errors parsing the mapping name ``source``.
    """
    raw = defaults.get("columns")
    if raw is None:
        return None
    roles = parse_column_mapping(raw, source=source)
    extra_cov_roles: dict[str, str] = {}
    covariate = defaults.get("covariate_column")
    if covariate is not None:
        # Repeating the mapped covariate is not a list, even if its header holds a comma.
        mapped = roles.get("covariate")
        if mapped is not None and str(covariate).strip() == mapped:
            cov_headers = [mapped]
        else:
            cov_headers = _parse_covariate_spec(covariate)
        seen_cov: set[str] = set()
        for header in cov_headers:
            if header.isdigit():
                raise UsageOptionError(
                    f"--covariate-column takes a header name with --columns, not an index "
                    f"({header}). Pass the header, or map covariate=HEADER in --columns."
                )
            if header in seen_cov:
                raise UsageOptionError(
                    f"Duplicate covariate column {header!r} in --covariate-column."
                )
            seen_cov.add(header)
        if len(cov_headers) == 1:
            header = cov_headers[0]
            if roles.get("covariate", header) != header:
                raise UsageOptionError(
                    f"--covariate-column {header!r} conflicts with covariate={roles['covariate']} "
                    "in --columns; pass only one of them."
                )
            roles = parse_column_mapping({**roles, "covariate": header})
        else:
            if "covariate" in roles:
                raise UsageOptionError(
                    f"--covariate-column {covariate!r} conflicts with covariate={roles['covariate']} "
                    "in --columns; pass only one of them."
                )
            role_of = {hdr: r for r, hdr in roles.items()}
            for header in cov_headers:
                if header in role_of:
                    raise UsageOptionError(
                        f"Header {header!r} is mapped to more than one role in --columns "
                        f"({role_of[header]}, covariate)."
                    )
            for idx, header in enumerate(cov_headers, 1):
                extra_cov_roles[f"covariate_{idx}"] = header

    stratum = defaults.get("stratum_column")
    if stratum is not None:
        header = str(stratum).strip()
        if not header:
            raise UsageOptionError("--stratum-column cannot be empty.")
        if header.isdigit():
            raise UsageOptionError(
                f"--stratum-column takes a header name with --columns, not an index "
                f"({header}). Pass the header, or map stratum=HEADER in --columns."
            )
        if roles.get("stratum", header) != header:
            raise UsageOptionError(
                f"--stratum-column {header!r} conflicts with stratum={roles['stratum']} "
                "in --columns; pass only one of them."
            )
        roles = parse_column_mapping({**roles, "stratum": header})

    has_covariate = "covariate" in roles or bool(extra_cov_roles)
    if "stratum" in roles and has_covariate:
        raise UsageOptionError(
            "Stratified analysis (--stratum-column / stratum=) cannot be combined with CUPED "
            "covariates (--covariate-column / covariate=)."
        )

    aggregated = [r for r in _AGGREGATED_ROLES if r in roles]
    row_level = [r for r in _ROW_LEVEL_ROLES if r in roles] + list(extra_cov_roles)
    if aggregated and row_level:
        raise UsageOptionError(
            f"--columns mixes aggregated role(s) {', '.join(aggregated)} with row-level role(s) "
            f"{', '.join(row_level)}. Aggregated tables map visitors= and per-variant sums; "
            "row-level tables map outcome= (or numerator= and denominator=), plus an optional "
            "covariate=."
        )
    if not aggregated and not row_level:
        raise UsageOptionError(
            "--columns needs more than variant, stratum, and is_control. Map visitors= for "
            "aggregated data or outcome= for row-level data."
        )

    if "unit" in roles and not row_level:
        raise UsageOptionError(
            "--columns unit= is for row-level data (one row per unit), not aggregated tables."
        )
    metric = defaults.get("primary_metric")
    hint = ""
    if row_level:
        shape = "row_level"
        if "numerator" in roles or "denominator" in roles:
            if "outcome" in roles:
                raise UsageOptionError(
                    "--columns: outcome= cannot be combined with numerator= and denominator=. "
                    "Map outcome= for conversion or ARPU rows, or numerator= and denominator= "
                    "for ratio rows."
                )
            if has_covariate:
                raise UsageOptionError(
                    "A CUPED covariate is only supported for row-level conversion_rate or arpu "
                    "data, not ratio."
                )
            if metric not in (None, "ratio"):
                raise UsageOptionError(
                    "--columns numerator= and denominator= are for --primary-metric ratio, "
                    f"not {metric}."
                )
            metric = "ratio"
            required: tuple[str, ...] = ("variant", "numerator", "denominator")
        else:
            if metric == "ratio":
                raise UsageOptionError(
                    "Row-level ratio input has two value columns: map numerator= and "
                    "denominator= instead of outcome=."
                )
            required = ("variant", "outcome")
    else:
        shape = "aggregated"
        required = ("variant", "visitors")
        has_ratio = any(r in roles for r in _RATIO_SUM_ROLES)
        simple = [r for r in ("conversions", "revenue_sum", "revenue_sum_squares") if r in roles]
        if has_ratio and metric not in (None, "ratio"):
            raise UsageOptionError(
                f"--columns ratio sums are for --primary-metric ratio, not {metric}."
            )
        if has_ratio and simple:
            raise UsageOptionError(
                f"--columns: ratio sums cannot be combined with {', '.join(simple)}. Map one "
                "aggregated layout.\n" + AGGREGATED_LAYOUT_HELP
            )
        if not has_ratio and not simple:
            raise UsageOptionError(
                "--columns maps no metric roles: map conversions, revenue_sum and "
                "revenue_sum_squares, or the five ratio sums.\n" + AGGREGATED_LAYOUT_HELP
            )
        if has_ratio:
            required += _RATIO_SUM_ROLES
        elif "revenue_sum" in roles or "revenue_sum_squares" in roles:
            required += ("revenue_sum", "revenue_sum_squares")
            hint = " Variance needs both revenue_sum and revenue_sum_squares."
    missing = [r for r in required if r not in roles]
    if missing:
        raise UsageOptionError(
            f"--columns is missing required role(s): {', '.join(missing)}.{hint}"
        )
    ordered: dict[str, str] = {}
    for role in COLUMN_ROLES:
        if role in roles:
            ordered[role] = roles[role]
        if role == "covariate" and extra_cov_roles:
            ordered.update(extra_cov_roles)
    return ColumnMapping(ordered, shape, metric)


# Missing ids a warehouse exported as text; never one shared unit.
_NULL_UNIT_IDS = frozenset({"null", "none", "nan"})


def _unit_checks(table: Table, unit_col: str) -> dict[str, Any]:
    """Count rows repeating a (unit, variant) pair and units seen in more than one variant.

    Row-level statistics assume one row per randomized unit in one arm. Raw exposure exports
    break that silently (users logged twice, or exposed to both arms); the counts let
    ``analyze`` flag it. Unit ids are stripped, so a fixed-width ``a `` is the unit ``a``.
    Rows whose id is blank or NULL-like (``NULL``, ``None``, ``nan`` in any case) cannot be
    checked and are counted in ``blank_units`` instead; rows without a variant are not counted.
    """
    column = table.columns[unit_col]
    factor = (
        column if isinstance(column, Factor) else Factor.from_values(column.cells(), typed=False)
    )
    ids = [variant_name(value) for value in factor.distinct]
    ids = ["" if text.lower() in _NULL_UNIT_IDS else text for text in ids]
    code_of = {text: i for i, text in enumerate(dict.fromkeys(ids))}
    codes = np.array([code_of[text] for text in ids], dtype=np.int64)[factor.codes]
    names, variant_codes = table.variant_codes()
    keep = variant_codes < len(names)
    blank = codes == code_of.get("", -1)
    blank_units = int(np.count_nonzero(keep & blank))
    keep &= ~blank
    units = codes[keep]
    arms = variant_codes[keep].astype(np.int64)
    pairs = np.unique(units * (len(names) + 1) + arms)
    arms_per_unit = np.bincount(pairs // (len(names) + 1))
    return {
        "unit_column": unit_col,
        "units": int(np.count_nonzero(arms_per_unit)),
        "duplicate_rows": int(units.size - pairs.size),
        "cross_arm_units": int(np.count_nonzero(arms_per_unit > 1)),
        "blank_units": blank_units,
    }


def _build_payload_from_mapped(
    rows: Sequence[dict[str, Any]], mapping: ColumnMapping, defaults: dict[str, Any]
) -> dict[str, Any]:
    if not rows:
        raise ValueError("Input table is empty.")
    if not isinstance(rows, Table) or rows.roles != mapping.roles:
        raise TypeError("Read a mapped table with read_table or read_csv_text and its mapping.")
    table = rows
    control = mapping.roles.get("is_control")
    if control is not None and not table.columns[control].is_binary():
        raise ValueError(
            f"Column '{control}' (is_control) must hold true/false, yes/no or 1/0 values."
        )
    cov_headers = [
        hdr
        for role, hdr in mapping.roles.items()
        if role == "covariate" or role.startswith("covariate_")
    ]
    cov_default: list[str] | None = cov_headers or None
    defaults = {
        **defaults,
        "primary_metric": mapping.primary_metric,
        "covariate_column": cov_default,
        "stratum_column": mapping.roles.get("stratum"),
    }
    if mapping.shape == "row_level":
        unit_col = mapping.roles.get("unit")
        if unit_col is None:
            return _build_payload_from_row_level(table, defaults)
        checks = _unit_checks(table, unit_col)
        roles = {role: hdr for role, hdr in mapping.roles.items() if role != "unit"}
        columns = {key: col for key, col in table.columns.items() if key != unit_col}
        payload = _build_payload_from_row_level(
            Table(columns, table.n_rows, roles, table.row_numbers), defaults
        )
        payload["input_interpretation"]["unit_checks"] = checks
        return payload
    stratum_col = mapping.roles.get("stratum")
    _reject_trimmed_label_clashes(table, [mapping.roles["variant"], stratum_col])
    if stratum_col is not None:
        repeated_pairs = _repeated_stratum_variant_pairs(
            table, stratum_col, mapping.roles["variant"]
        )
        if repeated_pairs:
            pair_desc = ", ".join(f"({s}, {v})" for s, v in repeated_pairs)
            raise ValueError(
                f"Stratum/variant pair(s) {pair_desc} appear in more than one row, but --columns "
                "maps aggregated roles (one row per stratum and variant). For row-level data map "
                "variant= and outcome= instead; for aggregated data, combine duplicate rows."
            )
    else:
        repeated = _repeated_names(table)
        if repeated:
            raise ValueError(
                f"Variant name(s) {', '.join(repeated)} appear in more than one row, but --columns "
                "maps aggregated roles (one row per variant). For row-level data map variant= and "
                "outcome= instead; for aggregated data, combine rows so each variant appears once."
            )
    return _build_payload_from_aggregated(table, defaults)


def build_payload_from_rows(
    rows: Sequence[dict[str, Any]],
    defaults: dict[str, Any] | None = None,
    mapping: ColumnMapping | None = None,
) -> dict[str, Any]:
    """Build the analysis payload; a ``mapping`` needs ``rows`` read with it (see read_table)."""
    if mapping is not None:
        return _build_payload_from_mapped(rows, mapping, defaults or {})
    primary_metric = (defaults or {}).get("primary_metric")
    covariate_column = (defaults or {}).get("covariate_column")
    stratum_column = (defaults or {}).get("stratum_column")
    # Convert once, so the shape check and the builder share its cached column scans.
    table = Table.from_rows(rows)
    shape = detect_input_shape(
        table,
        primary_metric=primary_metric,
        covariate_column=covariate_column,
        stratum_column=stratum_column,
    )
    try:
        if shape == "row_level":
            return _build_payload_from_row_level(table, defaults)
        return _build_payload_from_aggregated(table, defaults)
    except _NotANumberCell as exc:
        raise ValueError(_positional_number_error(list(table.columns), exc)) from exc


# Common row-level export headers, compared with case, spaces, hyphens and underscores removed.
# (An aggregated export with named headers is caught by _check_positional_arpu_headers.)
_SUGGESTED_ROLES: dict[str, str] = {
    **dict.fromkeys(
        ("unit", "unitid", "user", "userid", "visitorid", "customerid", "accountid", "sessionid"),
        "unit",
    ),
    **dict.fromkeys(("variant", "variation", "arm", "group", "bucket", "name"), "variant"),
    **dict.fromkeys(
        ("outcome", "converted", "conversion", "revenue", "purchased", "clicked", "value"),
        "outcome",
    ),
}
_SUGGESTED_LAYOUTS = ({"variant", "outcome"}, {"unit", "variant", "outcome"})


def _suggested_role(header: str) -> str | None:
    return _SUGGESTED_ROLES.get(re.sub(r"[\s_\-]+", "", header.lower()))


def _suggested_columns(headers: Sequence[str]) -> str | None:
    """A ``--columns`` value mapping ``headers`` by name, if they name one whole layout."""
    pairs = []
    for header in headers:
        role = _suggested_role(header)
        if role is not None:
            pairs.append((role, header))
    roles = [role for role, _ in pairs]
    if len(set(roles)) != len(roles) or set(roles) not in _SUGGESTED_LAYOUTS:
        return None
    return shlex.quote(",".join(f"{role}={header}" for role, header in pairs))


def _mapping_hint(headers: Sequence[str]) -> str:
    """The --columns mapping the header names, else the general positional hint."""
    columns = _suggested_columns(headers)
    if columns is None:
        return _POSITIONAL_HINT
    return f" Or map the columns by header:\n  --columns {columns}"


def _positional_number_error(headers: Sequence[str], exc: _NotANumberCell) -> str:
    """A positional read's not-a-number error, led by the --columns fix when the header says so."""
    if _suggested_role(exc.column) not in {"unit", "variant"}:
        return f"{exc}{_POSITIONAL_HINT}"
    where = "" if exc.row is None else f" and row {exc.row} holds {exc.value!r}"
    lead = (
        f"Columns without --columns are read by position, so column '{exc.column}' was read "
        f"as a number{where}."
    )
    columns = _suggested_columns(headers)
    if columns is None:
        return f"{lead} Map the columns by header with --columns role=header,... (see --help)."
    return f"{lead} Map the columns by header instead:\n  --columns {columns}"


_DURATION_FIELDS: dict[str, type] = {
    "metric": str,
    "method": str,
    "baseline_rate": float,
    "baseline_mean": float,
    "baseline_sd": float,
    "baseline_cv": float,
    "relative_mde": float,
    "absolute_mde": float,
    "daily_traffic": int,
    "n_variants": int,
    "expected_split": list,
    "alpha": float,
    "power": float,
    "sequential_tau": float,
    "looks": int,
    "spending": str,
    "prob_threshold": float,
    "max_expected_loss": float,
    "max_relative_expected_loss": float,
    "assurance_target": float,
    "max_days": int,
    "cuped_r_squared": float,
    "icc": float,
    "cluster_size": float,
    "cluster_size_cv": float,
}


def _parse_duration_expected_split(value: Any) -> list[float] | None:
    """Parse duration input ``expected_split`` from a JSON list or CSV/XLSX string."""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        parts = [part.strip() for part in text.split(",")]
        if any(not part for part in parts):
            raise ValueError(f"Malformed expected_split {value!r}: empty entry between commas.")
        if any("=" in part for part in parts):
            raise ValueError(
                f"Invalid expected_split {value!r}: duration expected_split takes positional "
                "comma-separated positive weights in variant order (control first), "
                "not name=weight pairs."
            )
        weights: list[float] = []
        for part in parts:
            weight = parse_number(part)
            if weight is None or weight <= 0:
                raise ValueError(
                    f"Invalid weight {part!r} in expected_split: must be a finite positive number."
                )
            weights.append(weight)
        return weights

    if isinstance(value, list):
        if not value:
            raise ValueError("Field 'expected_split' cannot be empty.")
        weights = []
        for idx, item in enumerate(value):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(
                    f"Field 'expected_split[{idx}]' must be a positive number, got {item!r}."
                )
            weight = parse_number(item)
            if weight is None or weight <= 0:
                raise ValueError(
                    f"Field 'expected_split[{idx}]' must be a finite positive number, got {item!r}."
                )
            weights.append(weight)
        return weights

    raise ValueError(
        "Field 'expected_split' must be a list of positive weights or comma-separated numbers "
        f"(e.g. [0.9, 0.1] or '0.9,0.1'), got {value!r}."
    )


def _parse_duration_mapping(
    raw: dict[Any, Any],
    *,
    ignore_empty_keys: bool,
    key_label: str,
) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for k, v in raw.items():
        if k is None or (ignore_empty_keys and str(k).strip() == ""):
            continue
        name = str(k).strip().lower()
        if name in row:
            raise ValueError(
                f"Duration input names {key_label} {name!r} more than once (case and "
                "surrounding spaces are ignored): keep one."
            )
        row[name] = v
    unknown = sorted(k for k in row if k not in _DURATION_FIELDS)
    if unknown:
        formatted = ", ".join(k if k else repr(k) for k in unknown)
        raise ValueError(
            f"Unknown duration {key_label}(s): {formatted}. "
            f"Expected any of: {', '.join(_DURATION_FIELDS)}."
        )
    out: dict[str, Any] = {}
    for key, kind in _DURATION_FIELDS.items():
        value = row.get(key)
        if value is None or value == "":
            continue
        if kind is list:
            parsed = _parse_duration_expected_split(value)
            if parsed is not None:
                out[key] = parsed
        elif kind is str:
            if not isinstance(value, str):
                raise ValueError(f"Field '{key}' must be a string, got {value!r}.")
            stripped = value.strip().lower()
            if not stripped:
                continue
            out[key] = stripped
        elif kind is int:
            out[key] = _to_int(value, key)
        else:
            number = parse_number(value)
            if number is None:
                if isinstance(value, int) and not isinstance(value, bool):
                    raise ValueError(f"Field '{key}' is too large to be a number.")
                raise ValueError(f"Field '{key}' must be a finite number, got {value!r}.")
            out[key] = number
    return out


def _several_scenarios(found: str, *, keep: str) -> ValueError:
    return ValueError(
        f"Duration --input takes one scenario per run, but {found}. "
        f"{keep}, or run `ablift duration` once per scenario."
    )


def build_duration_request_from_dict(data: Any) -> dict[str, Any]:
    """Read duration assumptions from a JSON object with named fields."""
    if isinstance(data, list) and len(data) > 1:
        raise _several_scenarios(f"the JSON array has {len(data)} entries", keep="Pass one object")
    if not isinstance(data, dict):
        raise ValueError("Duration JSON input must be a JSON object.")
    return _parse_duration_mapping(data, ignore_empty_keys=False, key_label="field")


def build_duration_request_from_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Read duration assumptions from a table with named columns and one data row.

    Only columns that are present and non-empty are returned; callers supply defaults.
    """
    if not rows:
        raise ValueError("Duration input table is empty.")
    if len(rows) > 1:
        raise _several_scenarios(f"the table has {len(rows)} data rows", keep="Keep one row")
    return _parse_duration_mapping(rows[0], ignore_empty_keys=True, key_label="column")


VisitorCounts = list[int] | dict[str, int]
_SRM_FIELDS = ("visitors", "expected_split")


def _check_visitor_counts(counts: VisitorCounts) -> VisitorCounts:
    if len(counts) < 2:
        raise ValueError("SRM needs visitor counts for at least 2 arms.")
    if isinstance(counts, dict):
        for name in counts:
            if not name:
                raise ValueError("Arm names must be non-empty strings.")
            check_arm_name(name)
        check_distinct_arms(list(counts))
    values = counts.values() if isinstance(counts, dict) else counts
    if sum(values) == 0:
        raise ValueError("SRM needs at least one visitor; every count is 0.")
    return counts


def _visitor_count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Invalid visitor count {value!r} for {label}: must be an integer >= 0.")
    return value


def parse_visitor_counts(raw: str) -> VisitorCounts:
    """Parse ``--visitors``: ``'50000,48500'`` or ``'control=50000,treatment=48500'``."""
    parts = [part.strip() for part in raw.split(",")]
    if any(not part for part in parts):
        raise ValueError(f"Malformed --visitors {raw!r}: empty entry between commas.")
    named = ["=" in part for part in parts]
    if any(named) and not all(named):
        raise ValueError(
            f"Malformed --visitors {raw!r}: cannot mix plain counts and name=count pairs."
        )

    def count(text: str, label: str) -> int:
        text = text.strip()
        if not re.fullmatch(r"\d+", text):
            raise ValueError(
                f"Invalid visitor count {text!r} for {label}: must be an integer >= 0."
            )
        return int(text)

    if not all(named):
        return _check_visitor_counts([count(p, f"arm {i}") for i, p in enumerate(parts, 1)])
    mapping: dict[str, int] = {}
    for part in parts:
        name, _, value = (piece.strip() for piece in part.partition("="))
        if not name or "=" in value:
            raise ValueError(f"Malformed --visitors entry {part!r}: expected 'name=count'.")
        if name in mapping:
            raise ValueError(f"Duplicate arm name {name!r} in --visitors.")
        mapping[name] = count(value, repr(name))
    return _check_visitor_counts(mapping)


def build_srm_request_from_dict(data: Any) -> dict[str, Any]:
    """Read an ``ablift srm`` JSON request: ``visitors`` plus optional ``expected_split``."""
    if not isinstance(data, dict):
        raise ValueError("SRM JSON input must be an object with a 'visitors' field.")
    unknown = sorted(set(data) - set(_SRM_FIELDS))
    if unknown:
        raise ValueError(
            f"Unknown SRM field(s): {', '.join(unknown)}. Expected: {', '.join(_SRM_FIELDS)}."
        )
    visitors = data.get("visitors")
    if isinstance(visitors, list):
        counts: VisitorCounts = [_visitor_count(v, f"arm {i}") for i, v in enumerate(visitors, 1)]
    elif isinstance(visitors, dict):
        counts = {k: _visitor_count(v, repr(k)) for k, v in strip_name_keys(visitors).items()}
    else:
        raise ValueError(
            "'visitors' must be a list of counts or an object mapping arm names to counts."
        )
    split = data.get("expected_split")
    if isinstance(split, dict):
        split = strip_name_keys(split)
    return {"visitors": _check_visitor_counts(counts), "expected_split": split}

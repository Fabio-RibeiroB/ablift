"""Column-major input tables, and what each cell of one means.

A row-level file can hold millions of rows. Building one dict per row and checking each cell in
Python made reading such a file take seconds. A ``Table`` keeps each column whole instead:

* ``Factor``: the column's distinct values in order of first appearance, plus each row's index
  into them. Per-cell checks such as ``to_bool`` run once per distinct value, so their results,
  error messages included, are those of checking every cell in row order.
* ``Numbers``: a CSV column of plain decimals (``-12.50``) and blanks, parsed from the file's bytes
  with numpy to exactly the floats ``parse_number`` gives.

Indexing or iterating a ``Table`` still gives one dict per row, as ``csv.DictReader`` did, for the
few-row aggregated and duration inputs.
"""

from __future__ import annotations

import csv
import math
import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any, overload

import numpy as np

# ---------------------------------------------------------------------------------------------
# What a cell means. Every column-level check below must agree with these per-cell functions.


# A number cell as a spreadsheet writes it. Python's float() also takes "inf", "nan", "1_000"
# and non-ASCII digits, which no spreadsheet reads as numbers.
_DECIMAL = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def parse_number(value: Any) -> float | None:
    """The finite number a cell holds, or None when it holds none.

    A cell holds a number when it is an int or float (as XLSX and JSON give), or text that is a
    decimal with an optional sign and exponent, surrounding whitespace aside. A value that is
    infinite or NaN, or that overflows a float (``1e400``), is not a number.
    """
    if isinstance(value, str):
        text = value.strip()
        if not _DECIMAL.fullmatch(text):
            return None
        number = float(text)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            number = float(value)
        except OverflowError:  # an int beyond float range
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def not_a_number(field_name: str, value: Any, row: int | None) -> str:
    """The error for a cell of ``field_name`` that holds no number; ``row`` as in a spreadsheet."""
    where = "" if row is None else f" in row {row}"
    if isinstance(value, int) and not isinstance(value, bool):
        # parse_number refuses an int only past float range, and its digits would flood stderr.
        return f"Column '{field_name}' is too large to be a number{where}."
    return (
        f"Column '{field_name}' must be numeric{where}, got {value!r}. Numbers are plain "
        "decimals such as 1200, -0.5 or 1.2e3; inf, nan and 1_000 are not."
    )


def to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "control"}:
        return True
    # Numeric tokens such as "1.0" (common in exported CSVs) or 1.0 from XLSX.
    return parse_number(value) == 1.0


_BOOL_STRINGS = {"0", "1", "true", "false", "yes", "no", "y", "n"}


def is_binary_col(values: Iterable[Any]) -> bool:
    """Return True if all non-blank values are 0, 1, boolean, or boolean-string."""
    for v in values:
        if is_blank(v):
            continue
        if isinstance(v, bool):
            continue
        if str(v).strip().lower() in _BOOL_STRINGS:
            continue
        if parse_number(v) not in (0.0, 1.0):
            return False
    return True


_BOOL_WORDS = {"true", "false", "yes", "no", "y", "n"}


def is_boolean_word_col(values: Iterable[Any]) -> bool:
    """True if every non-empty value is a bool or a boolean word (not a number)."""
    seen = False
    for v in values:
        if v is None or v == "":
            continue
        if isinstance(v, bool) or str(v).strip().lower() in _BOOL_WORDS:
            seen = True
            continue
        return False
    return seen


def to_finite_float(value: Any, field_name: str, row: int | None = None) -> float:
    """``parse_number(value)``; an error naming the column and ``row`` when it is None."""
    if value is None or value == "":
        raise ValueError(f"Missing required numeric field '{field_name}'.")
    number = parse_number(value)
    if number is None:
        raise ValueError(not_a_number(field_name, value, row))
    return number


def is_blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def variant_name(value: Any) -> str:
    """The variant a name cell holds; "" (none) for an empty cell, such as None from XLSX."""
    return "" if value is None else str(value).strip()


def check_arm_name(name: str, label: str = "") -> None:
    if any(unicodedata.category(ch) == "Cc" for ch in name):
        raise ValueError(f"{label}variant name {name!r} contains a control character; remove it.")


def check_distinct_arms(names: Sequence[str]) -> None:
    """Reject names that repeat, or that differ only by case or Unicode form."""
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(
            f"Duplicate variant name(s): {', '.join(map(repr, duplicates))}. "
            "Each variant needs a unique name; aggregate repeated rows first."
        )
    by_key: dict[str, list[str]] = {}
    for name in names:
        by_key.setdefault(unicodedata.normalize("NFC", name).casefold(), []).append(name)
    clashes = [group for group in by_key.values() if len(group) > 1]
    if clashes:
        raise ValueError(
            "Variant names differ only by case or Unicode form: "
            + "; ".join(" vs ".join(map(repr, group)) for group in clashes)
            + ". These read as the same arm: rename them so they differ in more than case "
            "or accents, or merge them if they are one arm."
        )


def strip_name_keys(mapping: Mapping[Any, Any]) -> dict[str, Any]:
    """A mapping keyed by variant name, with each key read as ``variant_name`` reads it."""
    names = [variant_name(key) for key in mapping]
    check_distinct_arms(names)
    return dict(zip(names, mapping.values(), strict=True))


def _finite_float_or_nan(value: Any) -> float:
    """``to_finite_float(value)``, or NaN where that would raise."""
    number = parse_number(value)
    return math.nan if number is None else number


# ---------------------------------------------------------------------------------------------
# Columns


def _typed_key(value: Any) -> tuple[Any, ...]:
    """A key equal only for interchangeable cells: True, 1 and 1.0 differ, and so do 0.0, -0.0."""
    if isinstance(value, float):
        return (type(value), value, repr(value))
    return (type(value), value)


class Factor:
    """A column as its distinct values, in order of first appearance, and each row's index."""

    def __init__(self, distinct: list[Any], codes: np.ndarray) -> None:
        self.distinct = distinct
        self.codes = codes

    @classmethod
    def from_values(cls, values: Sequence[Any], *, typed: bool) -> Factor:
        """Factor Python cell values; ``typed`` keeps equal values of different types apart."""
        keys: Sequence[Any] = list(map(_typed_key, values)) if typed else values
        try:
            first = dict.fromkeys(keys)
        except TypeError:  # unhashable cells (lists from a library caller): keep each
            return cls(list(values), np.arange(len(values)))
        code_of = {key: i for i, key in enumerate(first)}
        codes = np.fromiter(map(code_of.__getitem__, keys), dtype=np.intp, count=len(values))
        return cls([key[1] for key in first] if typed else list(first), codes)

    def __len__(self) -> int:
        return int(self.codes.size)

    def cell(self, row: int) -> Any:
        return self.distinct[int(self.codes[row])]

    def cells(self) -> list[Any]:
        distinct = self.distinct
        return [distinct[code] for code in self.codes.tolist()]

    def map(self, fn: Any, dtype: Any) -> np.ndarray:
        """``fn`` of every cell, calling ``fn`` once per distinct value in order."""
        lookup = np.fromiter(map(fn, self.distinct), dtype=dtype, count=len(self.distinct))
        return lookup[self.codes]

    def is_binary(self) -> bool:
        return is_binary_col(self.distinct)

    def is_boolean_words(self) -> bool:
        return is_boolean_word_col(self.distinct)

    def flags(self) -> np.ndarray:
        return self.map(to_bool, bool)

    def blank(self) -> np.ndarray | None:
        """Which cells are blank, or None when none is."""
        lookup = np.fromiter(map(is_blank, self.distinct), dtype=bool, count=len(self.distinct))
        return lookup[self.codes] if lookup.any() else None

    def finite_floats(self, rows: np.ndarray) -> np.ndarray | None:
        """The cells of ``rows`` as floats, or None if any would fail ``to_finite_float``."""
        lookup = np.fromiter(
            map(_finite_float_or_nan, self.distinct), dtype=float, count=len(self.distinct)
        )
        numbers = lookup[self.codes[rows]]
        return numbers if np.isfinite(numbers).all() else None

    def subset(self, rows: np.ndarray) -> Factor:
        codes = self.codes[rows]
        used, first, inverse = np.unique(codes, return_index=True, return_inverse=True)
        order = np.argsort(first)
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        return Factor([self.distinct[int(used[i])] for i in order], rank[inverse])


class Numbers:
    """A CSV column of plain decimals and blanks, kept as floats (NaN for a blank cell)."""

    def __init__(self, data: bytes, starts: np.ndarray, ends: np.ndarray, values: np.ndarray):
        self.data = data
        self.starts = starts
        self.ends = ends
        self.values = values
        self.blanks = starts == ends

    def __len__(self) -> int:
        return int(self.values.size)

    def cell(self, row: int) -> str:
        return self.data[int(self.starts[row]) : int(self.ends[row])].decode("ascii")

    def cells(self) -> list[str]:
        return [
            self.data[s:e].decode("ascii")
            for s, e in zip(self.starts.tolist(), self.ends.tolist(), strict=True)
        ]

    # Every non-blank cell is a decimal string, which the per-cell functions judge by its value:
    # binary iff 0 or 1, true iff 1, never a boolean word, never blank, always a finite float.

    def is_binary(self) -> bool:
        return bool(np.isin(self.values[~self.blanks], (0.0, 1.0)).all())

    def is_boolean_words(self) -> bool:
        return False

    def flags(self) -> np.ndarray:
        return self.values == 1.0

    def blank(self) -> np.ndarray | None:
        return self.blanks if self.blanks.any() else None

    def finite_floats(self, rows: np.ndarray) -> np.ndarray | None:
        return None if self.blanks[rows].any() else self.values[rows]

    def subset(self, rows: np.ndarray) -> Numbers:
        return Numbers(self.data, self.starts[rows], self.ends[rows], self.values[rows])


Column = Factor | Numbers


class Table(Sequence[dict[str, Any]]):
    """An input table stored column by column."""

    def __init__(
        self,
        columns: Mapping[str, Column],
        n_rows: int,
        roles: dict[str, str] | None = None,
        row_numbers: np.ndarray | None = None,
    ) -> None:
        self.columns = dict(columns)
        self.n_rows = n_rows
        # Column roles fixed by ``--columns`` (role -> column key); None for a positional table.
        self.roles = roles
        # Each row's number in the file as a spreadsheet counts it, the header being row 1.
        self.row_numbers = np.arange(2, n_rows + 2) if row_numbers is None else row_numbers
        self._variant_codes: tuple[list[str], np.ndarray] | None = None

    @classmethod
    def from_rows(cls, rows: Sequence[dict[str, Any]]) -> Table:
        """Columns of ``rows``, keyed like ``rows[0]``; a missing cell reads as ``row.get(key)``."""
        if isinstance(rows, Table):
            return rows
        if not rows:
            return cls({}, 0)
        columns: dict[str, Column] = {}
        for i, key in enumerate(rows[0].keys()):
            # The variant column is read as row.get(name_col, ""), every other one as row.get(col).
            missing = "" if i == 0 else None
            columns[key] = Factor.from_values([row.get(key, missing) for row in rows], typed=True)
        return cls(columns, len(rows))

    def __len__(self) -> int:
        return self.n_rows

    @overload
    def __getitem__(self, index: int) -> dict[str, Any]: ...

    @overload
    def __getitem__(self, index: slice) -> list[dict[str, Any]]: ...

    def __getitem__(self, index: int | slice) -> dict[str, Any] | list[dict[str, Any]]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.n_rows))]
        if not -self.n_rows <= index < self.n_rows:
            raise IndexError("Table index out of range")
        row = index % self.n_rows
        return {key: column.cell(row) for key, column in self.columns.items()}

    def __iter__(self) -> Iterator[dict[str, Any]]:
        keys = list(self.columns)
        if not keys:
            yield from ({} for _ in range(self.n_rows))
            return
        for cells in zip(*(column.cells() for column in self.columns.values()), strict=True):
            yield dict(zip(keys, cells, strict=True))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Sequence) and not isinstance(other, (str, bytes)):
            return list(self) == list(other)
        return NotImplemented

    def __repr__(self) -> str:
        return f"Table({list(self)!r})"

    def variant_codes(self) -> tuple[list[str], np.ndarray]:
        """Variant names in order of first appearance, and each row's index into them.

        A name is the first column's ``variant_name``; rows with an empty name get
        ``len(names)``.
        """
        if self._variant_codes is None:
            column = self.columns[list(self.columns)[0]]
            if not isinstance(column, Factor):
                column = Factor.from_values(column.cells(), typed=False)
            stripped = list(map(variant_name, column.distinct))
            code_of = {name: i for i, name in enumerate(dict.fromkeys(filter(None, stripped)))}
            lookup = np.fromiter(
                (code_of.get(name, len(code_of)) for name in stripped),
                # Small codes let numpy's stable argsort use radix sort.
                dtype=np.min_scalar_type(len(code_of)),
                count=len(stripped),
            )
            codes = lookup[column.codes]
            self._variant_codes = (list(code_of), codes)
        return self._variant_codes

    def blank_rows(self, keys: Iterable[str]) -> np.ndarray:
        """Which rows have a blank cell in any of the columns ``keys``."""
        blank = np.zeros(self.n_rows, dtype=bool)
        for key in keys:
            column_blank = self.columns[key].blank()
            if column_blank is not None:
                blank |= column_blank
        return blank

    def subset(self, rows: np.ndarray) -> Table:
        columns = {key: col.subset(rows) for key, col in self.columns.items()}
        return Table(columns, int(rows.size), self.roles, self.row_numbers[rows])


class UsageOptionError(ValueError):
    """Raised when a CLI/analysis option is incompatible with the input shape or metric."""


def select_headers(header: Sequence[str], roles: Mapping[str, str]) -> list[int]:
    """Where each header named in ``roles`` (role -> header) sits in ``header``, in role order.

    ``header`` is a file's raw header row, matched after stripping whitespace. A header that
    matches no column, or several, is an error: a dict row would silently keep the last one.
    """
    positions: dict[str, list[int]] = {}
    for i, name in enumerate(header):
        positions.setdefault(name.strip(), []).append(i)
    missing = [f"{name!r} ({role})" for role, name in roles.items() if name not in positions]
    if missing:
        available = ", ".join(name for name in positions if name)
        raise UsageOptionError(
            f"--columns: Header(s) not found: {', '.join(missing)}. Available headers: "
            f"{available}. Headers match exactly after stripping surrounding whitespace."
        )
    for name in roles.values():
        if len(positions[name]) > 1:
            found = ", ".join(repr(header[i]) for i in positions[name])
            raise UsageOptionError(
                f"--columns: Header {name!r} matches more than one column ({found}); "
                "rename one of them."
            )
    return [positions[name][0] for name in roles.values()]


def record_row_numbers(n_rows: int, skipped: Sequence[int]) -> np.ndarray:
    """The spreadsheet row of each of ``n_rows`` records, past the ``skipped`` positions.

    ``skipped`` is as for ``drop_blank_rows``.
    """
    kept = np.ones(n_rows + len(skipped), dtype=bool)
    kept[list(skipped)] = False
    return np.flatnonzero(kept) + 2


def reject_repeated_headers(header: Sequence[str]) -> None:
    """Reject a header row that names a column twice, which a positional read cannot key.

    Blank header cells name no column, so spreadsheet exports may leave several of them.
    """
    seen: set[str] = set()
    for name in header:
        if name.strip() and name in seen:
            raise ValueError(f"The header repeats {name!r}: rename one of the two columns.")
        seen.add(name)


def drop_blank_rows(
    table: Table, *, variants: bool = False, skipped: Sequence[int] = (), hint: str = ""
) -> Sequence[dict[str, Any]]:
    """Drop rows whose cells are all blank; return [] when no row is left.

    With ``variants``, the first column names each row's variant, and a row with data but no
    name is an error naming the row. ``skipped`` lists, in ascending order, the 0-based
    positions of the file's records that ``table`` leaves out (such as empty CSV lines), so that
    the error numbers rows as a spreadsheet does. ``hint`` ends that error.
    """
    columns = list(table.columns.values())
    if not columns:
        return []
    unnamed = columns[0].blank()
    if unnamed is None:
        return table  # every row has a non-blank cell in the first column
    blank = unnamed
    for column in columns[1:]:
        column_blank = column.blank()
        if column_blank is None:  # every row has a non-blank cell in this column
            blank = np.zeros_like(unnamed)
            break
        blank = blank & column_blank
    if variants:
        rows = np.flatnonzero(unnamed & ~blank)
        reject_unnamed_rows(next(iter(table.columns)), rows, skipped, hint)
    if blank.all():
        return []
    return table if not blank.any() else table.subset(np.flatnonzero(~blank))


def reject_unnamed_rows(
    column: str, rows: Sequence[int] | np.ndarray, skipped: Sequence[int], hint: str = ""
) -> None:
    """Raise if any of ``rows``, the table rows that hold data but no variant name, exists.

    ``column`` is the variant column's key; see ``drop_blank_rows`` for ``skipped``.
    """
    if not len(rows):
        return
    record = int(rows[0])
    for position in skipped:  # the first offending row's position among all the records
        if position > record:
            break
        record += 1
    others = len(rows) - 1
    more = f" ({others} more row{'s' if others > 1 else ''} like it)" if others else ""
    raise ValueError(
        f"Row {record + 2} has data but its variant cell (column {column!r}) is empty{more}. "
        "Fill in the variant name, or delete the row. Rows are numbered as in a spreadsheet, "
        "with the header as row 1." + hint
    )


# ---------------------------------------------------------------------------------------------
# Reading plain CSV bytes


_MAX_DIGITS = 15  # 10**15 < 2**53, so up to 15 digits form an exact float
_POW10 = np.array([float(10**i) for i in range(_MAX_DIGITS + 3)])
_POW10_INT = np.array([10**i for i in range(9)], dtype=np.int64)


def read_plain_csv(
    data: bytes, roles: dict[str, str] | None = None, *, variants: bool = False
) -> Sequence[dict[str, Any]] | None:
    """Read valid UTF-8 CSV bytes that need no quote handling, with numpy, not ``csv.reader``.

    ``roles`` (role -> header, variant first) names the only columns to read, so a wide export
    does not pay to parse columns nobody uses; the table keeps them in role order, keyed by
    header. See ``select_headers`` for how they are matched. With ``variants`` or ``roles``, a
    row with data but no variant name is an error (see ``drop_blank_rows``).

    Without quote characters, ``csv.reader`` splits records at newlines and cells at commas,
    so finding those bytes gives the same cells. Return None, for ``csv.reader`` to handle,
    when the data has quotes, NULs, lone carriage returns, an empty or repeated header, an
    over-long cell, or a row whose cell count differs from the header's (which includes an
    empty line in a table of more than one column).
    """
    if b'"' in data or b"\0" in data:
        return None
    if b"\r" in data:
        data = data.replace(b"\r\n", b"\n")
        if b"\r" in data:
            return None
    stop = len(data)
    while stop and data[stop - 1] == ord("\n"):  # csv.DictReader skips trailing empty lines
        stop -= 1
    header_end = data.find(b"\n", 0, stop)
    if header_end < 0:
        # A header line alone, or nothing at all; csv.reader handles the latter.
        return [] if stop else None
    header = data[:header_end].decode("utf-8").split(",")
    limit = csv.field_size_limit()
    if header_end == 0 or max(map(len, header)) > limit:
        return None
    if roles is None:
        if len(set(header)) != len(header):
            return None
        picks = list(enumerate(header))
    else:
        picks = list(zip(select_headers(header, roles), roles.values(), strict=True))
    width = len(header)

    # One newline ends the last row; zeros let _cell_words read 8 bytes past any cell.
    buf = np.frombuffer(data[:stop] + b"\n" + bytes(8), dtype=np.uint8)
    newline = buf == ord("\n")
    ends = np.flatnonzero(newline | (buf == ord(",")))[width:]  # past the header's cells
    n_rows = ends.size // width
    # Every row must be width-1 commas and then a newline.
    if (
        ends.size % width
        or int(np.count_nonzero(newline)) != n_rows + 1
        or not newline[ends[width - 1 :: width]].all()
    ):
        return None
    starts = np.empty_like(ends)
    starts[0] = header_end + 1
    starts[1:] = ends[:-1] + 1
    if int((ends - starts).max()) > limit:
        return None

    columns: dict[str, Column] = {}
    for i, (j, key) in enumerate(picks):
        col_starts = np.ascontiguousarray(starts[j::width])
        lengths = np.ascontiguousarray(ends[j::width]) - col_starts
        # The variant column is grouped by its text ("1" and "1.0" are different variants).
        numbers = None if i == 0 else _parse_decimals(data, buf, col_starts, lengths)
        columns[key] = numbers or _factor_cells(data, buf, col_starts, lengths)
    table = Table(columns, n_rows, roles)
    return drop_blank_rows(table, variants=variants or roles is not None)


_LOW_BYTES = np.array([(1 << (8 * k)) - 1 for k in range(8)] + [2**64 - 1], dtype=np.uint64)


def _cell_words(buf: np.ndarray, starts: np.ndarray, lengths: np.ndarray) -> list[np.ndarray]:
    """Each cell's bytes as little-endian 8-byte words, zero past the cell's end.

    Word w of a cell holds its bytes 8w to 8w+7. ``buf`` must have 8 bytes after the last cell.
    """
    # Unaligned 8-byte reads: element i of this view is buf[i : i + 8].
    windows = np.ndarray((buf.size - 7,), dtype="<u8", buffer=buf, strides=(1,))
    words = []
    for word in range((int(lengths.max(initial=0)) + 7) // 8):
        offset = 8 * word
        # Cells shorter than this word read nothing; the minimum keeps their reads in range.
        values = windows[np.minimum(starts + offset, windows.size - 1)]
        values &= _LOW_BYTES[np.clip(lengths - offset, 0, 8)]
        words.append(values)
    return words


def _parse_decimals(
    data: bytes, buf: np.ndarray, starts: np.ndarray, lengths: np.ndarray
) -> Numbers | None:
    """Parse cells like ``12``, ``-0.50``, ``.5`` or blank; None if any cell is anything else.

    A cell's digits form an integer m below 10**15, and the cell's value is m / 10**k for its
    k digits after the point. Both are exact floats, so the one rounding in the division gives
    the correctly rounded value, which is what ``float(cell)`` returns.
    """
    longest = int(lengths.max(initial=0))
    if longest > _MAX_DIGITS + 2:  # digits, a sign and a point
        return None
    n = starts.size
    mantissa = np.zeros(n, dtype=np.int64)
    decimals = np.zeros(n, dtype=np.uint8)
    has_digit = np.zeros(n, dtype=bool)
    seen_point = np.zeros(n, dtype=bool)
    minus = np.zeros(n, dtype=bool)
    for word_index, word in enumerate(_cell_words(buf, starts, lengths)):
        # One row per byte position, 0 past a cell's end.
        n_bytes = min(8, longest - 8 * word_index)
        chars = np.ascontiguousarray(word.view(np.uint8).reshape(n, 8)[:, :n_bytes].T)
        # Up to 8 digits fit a uint32, which is quicker than accumulating int64 per byte.
        part = np.zeros(n, dtype=np.uint32)
        part_digits = np.zeros(n, dtype=np.uint8)
        for byte, char in enumerate(chars):
            digit_value = char - np.uint8(ord("0"))  # wraps below "0": digits are exactly < 10
            digit = digit_value < 10
            point = char == ord(".")
            allowed = digit | point | (char == 0)
            if word_index == 0 and byte == 0:
                minus = char == ord("-")
                allowed |= minus
            if not allowed.all() or (point & seen_point).any():
                return None
            # part = part * 10 + digit where digit, without slow masked ufuncs.
            shift = digit * np.uint8(9)
            shift += 1
            part *= shift
            part += digit_value * digit
            part_digits += digit
            decimals += digit & seen_point
            seen_point |= point
        mantissa *= _POW10_INT[part_digits]
        mantissa += part
        has_digit |= part_digits > 0
    if (mantissa >= 10**_MAX_DIGITS).any() or (~has_digit & (lengths > 0)).any():
        # No digit means "-", "." or "-.".
        return None
    values = mantissa.astype(float) / _POW10[decimals]
    np.negative(values, out=values, where=minus)
    values[lengths == 0] = np.nan
    return Numbers(data, starts, starts + lengths, values)


# Fixed-width factoring pads every cell to the longest one. It runs while that padding stays
# within a few words per row or a few times the column's own size; otherwise one long cell
# would cost rows x its length in memory (#405).
_PADDED_WORDS_PER_ROW = 4
_PADDED_TO_NEEDED_WORDS = 4


def _factor_cells(data: bytes, buf: np.ndarray, starts: np.ndarray, lengths: np.ndarray) -> Factor:
    """Factor cells by their bytes, keeping first-appearance order."""
    n_words = (int(lengths.max(initial=0)) + 7) // 8
    needed_words = starts.size + int(lengths.sum()) // 8
    if n_words > _PADDED_WORDS_PER_ROW and (
        n_words * starts.size > _PADDED_TO_NEEDED_WORDS * needed_words
    ):
        return _factor_slices(data, starts, starts + lengths)
    # Cells hold no NUL, so equal words mean equal cells.
    words = _cell_words(buf, starts, lengths) or [np.zeros(starts.size, dtype=np.uint64)]
    codes = np.full(starts.size, -1, dtype=np.intp)
    first_rows: list[int] = []
    unassigned = codes < 0
    # Few distinct values (variant names, flags): peel them off in order, without sorting.
    while len(first_rows) < 16:
        row = int(np.argmax(unassigned))
        if not unassigned[row]:
            break
        match = unassigned.copy()
        for word in words:
            match &= word == word[row]
        codes[match] = len(first_rows)
        first_rows.append(row)
        unassigned &= ~match
    if unassigned.any():
        keys = np.ascontiguousarray(np.stack(words, axis=1)).view(f"V{8 * len(words)}").ravel()
        _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
        order = np.argsort(first)
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        codes = rank[inverse.ravel()]
        first_rows = first[order].tolist()
    ends = starts + lengths
    distinct = [data[int(starts[r]) : int(ends[r])].decode("utf-8") for r in first_rows]
    return Factor(distinct, codes)


def _factor_slices(data: bytes, starts: np.ndarray, ends: np.ndarray) -> Factor:
    """Factor cells by their bytes one at a time, in memory proportional to the cells."""
    index: dict[bytes, int] = {}
    codes = np.fromiter(
        (
            index.setdefault(data[s:e], len(index))
            for s, e in zip(starts.tolist(), ends.tolist(), strict=True)
        ),
        dtype=np.intp,
        count=starts.size,
    )
    return Factor([cell.decode("utf-8") for cell in index], codes)

"""JSON loading that fails cleanly on pathological nesting and repeated keys.

Standard library only, so the CLI modules and ``state`` can import it without numpy.
"""

from __future__ import annotations

import json
from typing import Any

# Far deeper than any ablift input or state file (the deepest, a CUPED covariate gram inside
# a stratum, is under 10 levels), and far below the recursion limit that dataclasses.asdict,
# json.dumps and the parser itself hit.
MAX_JSON_DEPTH = 64


def _depth_exceeds(value: Any, limit: int) -> bool:
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            children = node.values()
        elif isinstance(node, list):
            children = node
        else:
            continue
        if depth > limit:
            return True
        stack.extend((child, depth + 1) for child in children)
    return False


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(
                f"Duplicate JSON key {key!r}: each key may appear only once per object."
            )
        result[key] = value
    return result


def loads_json(raw: str) -> Any:
    """``json.loads`` that rejects nesting deeper than ``MAX_JSON_DEPTH`` and repeated keys.

    Both raise ``ValueError``. ``json.loads`` alone keeps the last value of a repeated key,
    so a concatenated payload was analysed with its second copy and no warning.

    Input past the interpreter's recursion limit used to crash the parser, and input just
    under it parsed, then crashed later in ``dataclasses.asdict`` with a traceback.
    """
    try:
        value = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    except RecursionError:
        value = None
        too_deep = True
    else:
        too_deep = _depth_exceeds(value, MAX_JSON_DEPTH)
    if too_deep:
        raise ValueError(f"JSON is nested too deeply (more than {MAX_JSON_DEPTH} levels).")
    return value

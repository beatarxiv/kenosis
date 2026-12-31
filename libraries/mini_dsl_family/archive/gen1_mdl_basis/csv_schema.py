"""csv_schema implemented over shared basis."""

from __future__ import annotations

from typing import Any

from basis import SpecError, check, coerce_scalar, is_ident, parse_pair, split_nonempty, split_quoted

_TYPES = frozenset(("str", "int", "float", "bool", "list"))


def _chk(d: str, e: str) -> None:
    check(isinstance(d, str) and isinstance(e, str) and len(d) == len(e) == 1 and d != e and d not in '"\n\r' and e not in '"\n\r')


def parse_schema(header: str, delim: str = ",") -> list[dict]:
    _chk(delim, "\\" if delim != "\\" else "!")
    cols: list[dict] = []
    seen: set[str] = set()
    for raw in split_nonempty(header, delim):
        nm, rest = parse_pair(raw, ":")
        nm = nm.strip()
        check(is_ident(nm, False) and nm not in seen)
        seen.add(nm)
        tp, dr = parse_pair(rest, "=") if "=" in rest else (rest, None)
        tp = tp.strip()
        nul = tp.endswith("?")
        tp = tp[:-1].strip() if nul else tp
        check(tp in _TYPES)
        dv = coerce_scalar(tp, dr.strip()) if dr is not None else None
        cols.append({"name": nm, "type": tp, "nullable": nul, "has_default": dr is not None, "default": dv})
    return cols


def parse_table(text: str, delim: str = ",", escape: str = "\\") -> list[dict]:
    _chk(delim, escape)
    check(isinstance(text, str))
    schema: list[dict] | None = None
    rows: list[dict] = []
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        if schema is None:
            schema = parse_schema(raw, delim)
            continue
        cells = split_quoted(raw, delim, escape, True)
        check(len(cells) == len(schema))
        row: dict[str, Any] = {}
        for col, (v, q) in zip(schema, cells):
            if not q and v == "":
                if col["has_default"]:
                    dv = col["default"]
                    row[col["name"]] = list(dv) if isinstance(dv, list) else dv
                elif col["nullable"]:
                    row[col["name"]] = None
                elif col["type"] == "list":
                    row[col["name"]] = []
                else:
                    raise SpecError()
            elif not q and v == "NULL" and col["nullable"]:
                row[col["name"]] = None
            else:
                row[col["name"]] = coerce_scalar(col["type"], v)
        rows.append(row)
    check(schema is not None)
    return rows

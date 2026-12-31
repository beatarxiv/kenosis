"""Standalone unfactored implementation of csv_schema."""

from __future__ import annotations

import math
import re
from typing import Any

_COL_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_INT_RE = re.compile(r"^[+-]?[0-9]+(?:_[0-9]+)*$")
_TYPES = {"str", "int", "float", "bool", "list"}


class SpecError(ValueError):
    pass


def _validate_delims(delim: str, escape: str) -> None:
    if not isinstance(delim, str) or len(delim) != 1 or delim in ('"', "\n", "\r"):
        raise SpecError("invalid delim")
    if not isinstance(escape, str) or len(escape) != 1 or escape in ('"', "\n", "\r"):
        raise SpecError("invalid escape")
    if delim == escape:
        raise SpecError("delim and escape must differ")


def _coerce_value(typ: str, raw: str) -> Any:
    if typ == "str":
        return raw
    if typ == "int":
        s = raw.strip()
        if not _INT_RE.match(s):
            raise SpecError("invalid int")
        return int(s.replace("_", ""))
    if typ == "float":
        s = raw.strip()
        try:
            v = float(s)
        except ValueError as exc:
            raise SpecError("invalid float") from exc
        if not math.isfinite(v):
            raise SpecError("non-finite float")
        return v
    if typ == "bool":
        s = raw.strip().lower()
        if s in ("true", "yes", "on", "1"):
            return True
        if s in ("false", "no", "off", "0"):
            return False
        raise SpecError("invalid bool")
    if typ == "list":
        if not raw:
            return []
        return [p.strip() for p in raw.split("|") if p.strip()]
    raise SpecError("unknown type")


def parse_schema(header: str, delim: str = ",") -> list[dict]:
    _validate_delims(delim, "\\" if delim != "\\" else "!")
    if not isinstance(header, str) or not header.strip():
        raise SpecError("empty header")
    cols: list[dict] = []
    seen: set[str] = set()
    for raw_col in header.split(delim):
        spec = raw_col.strip()
        if ":" not in spec:
            raise SpecError("missing colon in column spec")
        name, rest = spec.split(":", 1)
        if not _COL_NAME_RE.fullmatch(name) or name in seen:
            raise SpecError("invalid or duplicate column name")
        seen.add(name)
        has_default = False
        default_raw = ""
        if "=" in rest:
            type_part, default_raw = rest.split("=", 1)
            has_default = True
        else:
            type_part = rest
        nullable = False
        if type_part.endswith("?"):
            nullable = True
            type_part = type_part[:-1]
        if type_part not in _TYPES:
            raise SpecError("unknown column type")
        default_val = _coerce_value(type_part, default_raw) if has_default else None
        cols.append({
            "name": name,
            "type": type_part,
            "nullable": nullable,
            "has_default": has_default,
            "default": default_val,
        })
    return cols


def _split_row(line: str, delim: str, escape: str) -> list[tuple[str, bool]]:
    fields: list[tuple[str, bool]] = []
    pos = 0
    n = len(line)
    esc_map = {"n": "\n", "t": "\t", '"': '"', escape: escape, delim: delim}
    while True:
        while pos < n and line[pos].isspace() and line[pos] != delim:
            pos += 1
        if pos < n and line[pos] == '"':
            pos += 1
            buf: list[str] = []
            closed = False
            while pos < n:
                ch = line[pos]
                if ch == escape:
                    pos += 1
                    if pos >= n or line[pos] not in esc_map:
                        raise SpecError("invalid escape")
                    buf.append(esc_map[line[pos]])
                    pos += 1
                elif ch == '"':
                    pos += 1
                    closed = True
                    break
                else:
                    buf.append(ch)
                    pos += 1
            if not closed:
                raise SpecError("unclosed quote")
            while pos < n and line[pos].isspace() and line[pos] != delim:
                pos += 1
            if pos < n and line[pos] != delim:
                raise SpecError("trailing chars after quoted field")
            fields.append(("".join(buf), True))
            if pos == n:
                break
            pos += 1  # skip delim
        else:
            start = pos
            while pos < n and line[pos] != delim:
                if line[pos] == '"' and line[pos - 1] != escape:
                    raise SpecError("unescaped quote in unquoted field")
                pos += 1
            fields.append((line[start:pos].strip(), False))
            if pos == n:
                break
            pos += 1
    return fields


def parse_table(text: str, delim: str = ",", escape: str = "\\") -> list[dict]:
    _validate_delims(delim, escape)
    if not isinstance(text, str):
        raise SpecError("text must be str")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    schema: list[dict] | None = None
    rows: list[dict] = []
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if schema is None:
            schema = parse_schema(raw, delim=delim)
            continue
        cells = _split_row(raw, delim, escape)
        if len(cells) != len(schema):
            raise SpecError("row field count mismatch")
        row: dict[str, Any] = {}
        for col, (val_str, quoted) in zip(schema, cells):
            if not quoted and val_str == "":
                if col["has_default"]:
                    dv = col["default"]
                    row[col["name"]] = list(dv) if isinstance(dv, list) else dv
                elif col["nullable"]:
                    row[col["name"]] = None
                elif col["type"] == "list":
                    row[col["name"]] = []
                else:
                    raise SpecError("missing required field")
            elif not quoted and val_str == "NULL" and col["nullable"]:
                row[col["name"]] = None
            else:
                row[col["name"]] = _coerce_value(col["type"], val_str)
        rows.append(row)
    if schema is None:
        raise SpecError("missing header")
    return rows

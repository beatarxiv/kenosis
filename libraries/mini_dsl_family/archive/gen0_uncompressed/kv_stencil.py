"""Standalone unfactored implementation of kv_stencil."""

from __future__ import annotations

import math
import re

_MISSING = object()
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_INT_RE = re.compile(r"^[+-]?(?:0|[1-9](?:_?[0-9])*|0(?:_?[0-9])+)$")


class SpecError(ValueError):
    pass


def _strip_comment(line: str) -> str:
    in_quote = False
    esc = False
    for idx, ch in enumerate(line):
        if in_quote:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_quote = False
        else:
            if ch == '"':
                in_quote = True
            elif ch == "#":
                return line[:idx]
    return line


def _parse_quoted(s: str, pos: int) -> tuple[str, int]:
    if pos >= len(s) or s[pos] != '"':
        raise SpecError("expected quote")
    pos += 1
    out: list[str] = []
    esc_map = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
    while pos < len(s):
        ch = s[pos]
        if ch == "\\":
            pos += 1
            if pos >= len(s) or s[pos] not in esc_map:
                raise SpecError("bad escape")
            out.append(esc_map[s[pos]])
            pos += 1
        elif ch == '"':
            return "".join(out), pos + 1
        else:
            out.append(ch)
            pos += 1
    raise SpecError("unclosed quote")


def _parse_int(raw: str) -> int:
    s = raw.strip()
    if not s or not re.match(r"^[+-]?[0-9]+(?:_[0-9]+)*$", s):
        raise SpecError("invalid int")
    return int(s.replace("_", ""))


def _parse_float(raw: str) -> float:
    s = raw.strip()
    if not s:
        raise SpecError("empty float")
    try:
        v = float(s)
    except ValueError as exc:
        raise SpecError("invalid float") from exc
    if not math.isfinite(v):
        raise SpecError("non-finite float")
    return v


def _parse_bool(raw: str) -> bool:
    s = raw.strip().lower()
    if s in ("true", "yes", "on", "1"):
        return True
    if s in ("false", "no", "off", "0"):
        return False
    raise SpecError("invalid bool")


def _parse_list(raw: str) -> list[str]:
    s = raw.strip()
    if not (s.startswith("[") and s.endswith("]")):
        raise SpecError("list must be bracketed")
    inner = s[1:-1].strip()
    if not inner:
        return []
    items: list[str] = []
    pos = 0
    n = len(inner)
    while True:
        while pos < n and inner[pos].isspace():
            pos += 1
        if pos >= n:
            raise SpecError("trailing comma")
        if inner[pos] == '"':
            val, pos = _parse_quoted(inner, pos)
            while pos < n and inner[pos].isspace():
                pos += 1
            if pos < n and inner[pos] != ",":
                raise SpecError("unexpected char after quoted item")
            items.append(val)
        else:
            start = pos
            while pos < n and inner[pos] != ",":
                if inner[pos] == '"':
                    raise SpecError("quote in bare list item")
                pos += 1
            tok = inner[start:pos].strip()
            if not tok:
                raise SpecError("empty list item")
            items.append(tok)
        if pos == n:
            break
        pos += 1  # skip comma
    return items


def _ensure_dict_path(root: dict, parts: list[str]) -> dict:
    cur = root
    for p in parts:
        if p in cur:
            if not isinstance(cur[p], dict):
                raise SpecError("path conflicts with scalar")
            cur = cur[p]
        else:
            nxt: dict = {}
            cur[p] = nxt
            cur = nxt
    return cur


def parse_stencil(text: str) -> dict:
    if not isinstance(text, str):
        raise SpecError("text must be str")
    root: dict = {}
    section: list[str] = []
    stack: list[tuple[int, dict]] = [(0, root)]
    pending_block: tuple[int, dict] | None = None

    for raw_line in text.split("\n"):
        if not raw_line.strip():
            continue
        idx = 0
        while idx < len(raw_line) and raw_line[idx] in (" ", "\t"):
            if raw_line[idx] == "\t":
                raise SpecError("tab indentation forbidden")
            idx += 1
        content = _strip_comment(raw_line[idx:]).strip()
        if not content:
            continue

        if pending_block is not None:
            parent_indent, block_dict = pending_block
            pending_block = None
            if idx > parent_indent:
                stack.append((idx, block_dict))

        if content.startswith("["):
            if idx != 0 or not content.endswith("]"):
                raise SpecError("invalid section header")
            parts = content[1:-1].split(".")
            if not parts or any(not _IDENT_RE.match(p) for p in parts):
                raise SpecError("invalid section path")
            section = parts
            target = _ensure_dict_path(root, section)
            stack = [(0, target)]
            continue

        while len(stack) > 1 and idx < stack[-1][0]:
            stack.pop()
        if idx != stack[-1][0]:
            raise SpecError("indentation mismatch")
        cur_dict = stack[-1][1]

        if content.endswith(":") and "=" not in content:
            key = content[:-1]
            if ":" in key or not _IDENT_RE.match(key):
                raise SpecError("invalid block key")
            if key in cur_dict:
                raise SpecError("duplicate key")
            child: dict = {}
            cur_dict[key] = child
            pending_block = (idx, child)
            continue

        if "=" not in content:
            raise SpecError("expected assignment")
        lhs, rhs = content.split("=", 1)
        lhs = lhs.strip()
        rhs = rhs.strip()
        if ":" in lhs:
            key, suffix = lhs.split(":", 1)
        else:
            key, suffix = lhs, None

        if not _IDENT_RE.match(key):
            raise SpecError("invalid key")
        if key in cur_dict:
            raise SpecError("duplicate key")

        if suffix is None:
            if rhs.startswith('"'):
                val, end_pos = _parse_quoted(rhs, 0)
                if rhs[end_pos:].strip():
                    raise SpecError("trailing chars after quoted string")
            else:
                val = rhs
        elif suffix == "i":
            val = _parse_int(rhs)
        elif suffix == "f":
            val = _parse_float(rhs)
        elif suffix == "b":
            val = _parse_bool(rhs)
        elif suffix == "l":
            val = _parse_list(rhs)
        else:
            raise SpecError("unknown type suffix")

        cur_dict[key] = val

    return root


def get_path(doc: dict, dotted_key: str, default=_MISSING):
    if not isinstance(doc, dict) or not isinstance(dotted_key, str) or not dotted_key:
        raise SpecError("invalid arguments")
    parts = dotted_key.split(".")
    if any(not p for p in parts):
        raise SpecError("empty path segment")
    cur = doc
    for p in parts:
        if not isinstance(cur, dict) or p not in cur:
            if default is not _MISSING:
                return default
            raise SpecError("missing key")
        cur = cur[p]
    return cur

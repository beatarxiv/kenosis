"""Standalone unfactored implementation of tag_filter."""

from __future__ import annotations

import math
import re
from typing import Any, Callable

_FIELD_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*$")
_KEYWORDS = {"AND", "OR", "NOT"}
_OPS = ("!=", "!~", "<=", ">=", "=", "~", "<", ">")
_NUM_OPS = {"<", "<=", ">", ">="}
_MISSING = object()


class SpecError(ValueError):
    pass


def _glob_match(pat: str, text: str) -> bool:
    p_i = 0
    t_i = 0
    star_p = -1
    star_t = 0
    pn = len(pat)
    tn = len(text)
    while t_i < tn:
        if p_i < pn and pat[p_i] == "*":
            star_p = p_i
            star_t = t_i
            p_i += 1
        elif p_i < pn and (pat[p_i] == "?" or pat[p_i] == text[t_i]):
            p_i += 1
            t_i += 1
        elif star_p != -1:
            p_i = star_p + 1
            star_t += 1
            t_i = star_t
        else:
            return False
    while p_i < pn and pat[p_i] == "*":
        p_i += 1
    return p_i == pn


def _tokenize(expr: str) -> list[tuple[str, str]]:
    if not isinstance(expr, str):
        raise SpecError("expr must be str")
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(expr)
    esc_map = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
    while pos < n:
        ch = expr[pos]
        if ch.isspace():
            pos += 1
            continue
        if ch == "(":
            tokens.append(("LP", "("))
            pos += 1
            continue
        if ch == ")":
            tokens.append(("RP", ")"))
            pos += 1
            continue
        if ch == '"':
            pos += 1
            buf: list[str] = []
            closed = False
            while pos < n:
                c = expr[pos]
                if c == "\\":
                    pos += 1
                    if pos >= n or expr[pos] not in esc_map:
                        raise SpecError("bad escape")
                    buf.append(esc_map[expr[pos]])
                    pos += 1
                elif c == '"':
                    pos += 1
                    closed = True
                    break
                else:
                    buf.append(c)
                    pos += 1
            if not closed:
                raise SpecError("unclosed string")
            tokens.append(("QSTR", "".join(buf)))
            continue
        matched_op = None
        for op in _OPS:
            if expr.startswith(op, pos):
                matched_op = op
                break
        if matched_op is not None:
            tokens.append(("OP", matched_op))
            pos += len(matched_op)
            continue
        start = pos
        while pos < n and not expr[pos].isspace() and expr[pos] not in '()"=!<>~':
            pos += 1
        if pos == start:
            raise SpecError("unexpected char")
        word = expr[start:pos]
        if word in _KEYWORDS:
            tokens.append((word, word))
        else:
            tokens.append(("WORD", word))
    return tokens


def _try_float(s: str) -> float | None:
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _get_field(rec: dict, parts: tuple[str, ...]) -> Any:
    cur: Any = rec
    for p in parts:
        if not isinstance(cur, dict) or p not in cur:
            return _MISSING
        cur = cur[p]
    return cur


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def next(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self) -> Callable[[dict], bool]:
        if not self.tokens:
            raise SpecError("empty expression")
        fn = self.parse_or()
        if self.peek() is not None:
            raise SpecError("trailing tokens")
        return fn

    def parse_or(self) -> Callable[[dict], bool]:
        left = self.parse_and()
        while self.peek() is not None and self.peek()[0] == "OR":
            self.next()
            right = self.parse_and()
            a, b = left, right
            left = lambda rec, _a=a, _b=b: _a(rec) or _b(rec)
        return left

    def parse_and(self) -> Callable[[dict], bool]:
        left = self.parse_not()
        while self.peek() is not None and self.peek()[0] == "AND":
            self.next()
            right = self.parse_not()
            a, b = left, right
            left = lambda rec, _a=a, _b=b: _a(rec) and _b(rec)
        return left

    def parse_not(self) -> Callable[[dict], bool]:
        if self.peek() is not None and self.peek()[0] == "NOT":
            self.next()
            inner = self.parse_not()
            return lambda rec, _i=inner: not _i(rec)
        return self.parse_primary()

    def parse_primary(self) -> Callable[[dict], bool]:
        tok = self.peek()
        if tok is None:
            raise SpecError("unexpected end")
        if tok[0] == "LP":
            self.next()
            inner = self.parse_or()
            nxt = self.peek()
            if nxt is None or nxt[0] != "RP":
                raise SpecError("expected closing paren")
            self.next()
            return inner
        if tok[0] != "WORD":
            raise SpecError("expected field name")
        field_name = self.next()[1]
        if not _FIELD_RE.match(field_name):
            raise SpecError("invalid field name")
        op_tok = self.peek()
        if op_tok is None or op_tok[0] != "OP":
            raise SpecError("expected operator")
        op = self.next()[1]
        val_tok = self.peek()
        if val_tok is None or val_tok[0] in ("LP", "RP", "OP"):
            raise SpecError("expected value")
        val_kind, val_str = self.next()
        parts = tuple(field_name.split("."))
        is_quoted = val_kind == "QSTR"
        num_val = _try_float(val_str)

        if op in _NUM_OPS:
            if num_val is None:
                raise SpecError("numeric comparison requires finite number")
            return self._make_num_pred(parts, op, num_val)
        if op in ("~", "!~"):
            neg = op == "!~"
            return lambda rec, _p=parts, _pat=val_str, _neg=neg: (
                _neg if (v := _get_field(rec, _p)) is _MISSING or v is None else (_glob_match(_pat, str(v)) ^ _neg)
            )
        neg = op == "!="
        return self._make_eq_pred(parts, val_str, is_quoted, num_val, neg)

    @staticmethod
    def _make_num_pred(parts: tuple[str, ...], op: str, target: float) -> Callable[[dict], bool]:
        def _eval(rec: dict) -> bool:
            v = _get_field(rec, parts)
            if v is _MISSING or isinstance(v, bool) or not isinstance(v, (int, float)):
                return False
            if op == "<":
                return v < target
            if op == "<=":
                return v <= target
            if op == ">":
                return v > target
            return v >= target

        return _eval

    @staticmethod
    def _make_eq_pred(
        parts: tuple[str, ...], val_str: str, is_quoted: bool, num_val: float | None, neg: bool
    ) -> Callable[[dict], bool]:
        low = val_str.lower()

        def _eval(rec: dict) -> bool:
            v = _get_field(rec, parts)
            if v is _MISSING or v is None:
                return neg
            if isinstance(v, bool):
                eq = ("true" if v else "false") == low
            elif isinstance(v, (int, float)) and not is_quoted and num_val is not None:
                eq = v == num_val
            else:
                eq = str(v) == val_str
            return (not eq) if neg else eq

        return _eval


def compile_filter(expr: str) -> Callable[[dict], bool]:
    return _Parser(_tokenize(expr)).parse()


def match_filter(expr: str, record: dict) -> bool:
    return compile_filter(expr)(record)


def filter_records(expr: str, records: list[dict]) -> list[dict]:
    fn = compile_filter(expr)
    if not isinstance(records, list):
        raise SpecError("records must be a list")
    return [r for r in records if fn(r)]

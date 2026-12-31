"""Shared MDL-compressed basis: cursor/lexer, token stream, Pratt/boolean exprs, typed scalars, path/glob matcher."""

from __future__ import annotations

import math
import re
from typing import Any, Callable

MISSING = object()
_ID_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_-]*$")
_ID_ND_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_INT_RE = re.compile(r"^[+-]?[0-9]+(?:_[0-9]+)*$")
_UINT_RE = re.compile(r"^(?:0|[1-9][0-9]*)$")
_STATIC_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_PTYPE_RE = {
    "str": re.compile(r"^.+$"),
    "int": re.compile(r"^-?[0-9]+$"),
    "slug": re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$"),
    "hex": re.compile(r"^[0-9a-fA-F]+$"),
}
_OPS = ("!=", "!~", "<=", ">=", "=", "~", "<", ">")
_BOOL_T = frozenset(("true", "yes", "on", "1"))
_BOOL_F = frozenset(("false", "no", "off", "0"))
_BOOL_BP = {"OR": (1, 2), "AND": (3, 4)}
_BOOL_KW = frozenset(("AND", "OR", "NOT"))


def _bool_inf(op: str, a: Callable[[dict], bool], b: Callable[[dict], bool]) -> Callable[[dict], bool]:
    return (lambda r: a(r) or b(r)) if op == "OR" else (lambda r: a(r) and b(r))


def _bool_atom(s: TokenStream) -> Callable[[dict], bool]:
    f, op = s.expect("WORD")[1], s.expect("OP")[1]
    vk, vv = s.take()
    check(vk in ("WORD", "QSTR"))
    return make_predicate(f, op, vv, vk == "QSTR")


class SpecError(ValueError):
    """Raised on specification syntax, type, or contract violations."""


def check(cond: Any) -> None:
    """Raise SpecError if `cond` is falsy."""
    if not cond:
        raise SpecError()


def eval_cmp(op: str, a: Any, b: Any) -> bool:
    """Apply comparison operator `op` (`=`, `!=`, `<`, `<=`, `>`, `>=`) to `(a, b)`."""
    if op == "<":
        return a < b
    if op == "<=":
        return a <= b
    if op == ">":
        return a > b
    if op == ">=":
        return a >= b
    return a == b if op == "=" else a != b


def parse_pair(text: str, sep: str) -> tuple[str, str]:
    """Split `text` once on `sep`, raising SpecError if absent."""
    i = text.find(sep)
    check(i >= 0)
    return text[:i], text[i + len(sep):]


def split_nonempty(text: str, sep: str, strip: bool = True) -> list[str]:
    """Split `text` by `sep`, requiring every part to be non-empty."""
    check(isinstance(text, str) and (text.strip() if strip else text))
    parts = [p.strip() if strip else p for p in text.split(sep)]
    check(all(parts))
    return parts


def is_ident(name: str, dash: bool = True) -> bool:
    """Check identifier syntax (`[A-Za-z_][A-Za-z0-9_-]*` or without `-`)."""
    return bool((_ID_RE if dash else _ID_ND_RE).match(name))


def split_dotted(path: str, dash: bool = True) -> list[str]:
    """Split and validate a non-empty dotted identifier path."""
    parts = split_nonempty(path, ".", False)
    check(all(is_ident(p, dash) for p in parts))
    return parts


def get_dotted(obj: Any, parts: list[str] | tuple[str, ...], default: Any = MISSING) -> Any:
    """Traverse nested dicts along `parts`; return `default` if missing."""
    cur = obj
    for p in parts:
        if not isinstance(cur, dict) or p not in cur:
            return default
        cur = cur[p]
    return cur


def ensure_dotted(root: dict, parts: list[str]) -> dict:
    """Create or traverse nested dicts along `parts`; reject scalar collisions."""
    cur = root
    for p in parts:
        if p in cur:
            check(isinstance(cur[p], dict))
            cur = cur[p]
        else:
            cur[p] = cur = {}
    return cur


def parse_int(raw: str, strict_uint: bool = False) -> int:
    """Parse strict base-10 integer (or unsigned without leading zeros if `strict_uint`)."""
    s = raw.strip()
    check((_UINT_RE if strict_uint else _INT_RE).match(s))
    return int(s.replace("_", ""))


def try_float(raw: str) -> float | None:
    """Parse finite float or return None."""
    try:
        v = float(raw.strip())
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def parse_float(raw: str) -> float:
    """Parse strict finite float or raise SpecError."""
    v = try_float(raw)
    check(v is not None)
    return v  # type: ignore[return-value]


def parse_bool(raw: str) -> bool:
    """Parse strict boolean (`true/yes/on/1` vs `false/no/off/0`)."""
    s = raw.strip().lower()
    if s in _BOOL_T:
        return True
    check(s in _BOOL_F)
    return False


def coerce_scalar(typ: str, raw: str) -> Any:
    """Coerce raw string to typed scalar (`str`, `int`, `float`, `bool`, `list`)."""
    if typ == "str":
        return raw
    if typ == "int":
        return parse_int(raw)
    if typ == "float":
        return parse_float(raw)
    if typ == "bool":
        return parse_bool(raw)
    if typ == "list":
        return [p.strip() for p in raw.split("|") if p.strip()] if raw else []
    raise SpecError()


class Cursor:
    """Character-level scanning cursor with quote/escape support."""

    def __init__(self, text: str) -> None:
        check(isinstance(text, str))
        self.text = text
        self.pos = 0

    def eof(self) -> bool:
        return self.pos >= len(self.text)

    def peek(self) -> str:
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def adv(self, k: int = 1) -> str:
        p = self.pos
        self.pos = p + k
        return self.text[p:p + k]

    def skip_ws(self, chars: str = " \t") -> None:
        s, n, p = self.text, len(self.text), self.pos
        while p < n and s[p] in chars:
            p += 1
        self.pos = p

    def read_while(self, pred: Callable[[str], bool]) -> str:
        s, n, p = self.text, len(self.text), self.pos
        q = p
        while q < n and pred(s[q]):
            q += 1
        self.pos = q
        return s[p:q]

    def read_quoted(self, escape: str = "\\", extra: str = "") -> str:
        """Read a double-quoted string with escapes `\"`, `<esc>`, `n`, `t`, and `extra`."""
        s, n, p = self.text, len(self.text), self.pos
        check(p < n and s[p] == '"')
        p += 1
        buf: list[str] = []
        emap = {'"': '"', escape: escape, "n": "\n", "t": "\t", **{c: c for c in extra}}
        while p < n:
            ch = s[p]
            p += 1
            if ch == escape:
                check(p < n and s[p] in emap)
                buf.append(emap[s[p]])
                p += 1
            elif ch == '"':
                self.pos = p
                return "".join(buf)
            else:
                buf.append(ch)
        raise SpecError()


def strip_comment(line: str, mark: str = "#") -> str:
    """Strip unquoted trailing comment starting at `mark`."""
    if mark not in line:
        return line
    q = esc = False
    for i, ch in enumerate(line):
        if q:
            esc, q = (False, True) if esc else (ch == "\\", ch != '"')
        elif ch == '"':
            q = True
        elif ch == mark:
            return line[:i]
    return line


def split_quoted(
    text: str, delim: str = ",", escape: str = "\\", allow_empty: bool = True
) -> list[tuple[str, bool]]:
    """Split `text` on unquoted `delim`, returning `(value, was_quoted)` tuples."""
    cur = Cursor(text)
    s, n = text, len(text)
    out: list[tuple[str, bool]] = []
    while True:
        p = cur.pos
        while p < n and s[p] == " ":
            p += 1
        cur.pos = p
        if p < n and s[p] == '"':
            val = cur.read_quoted(escape, delim)
            p = cur.pos
            while p < n and s[p] == " ":
                p += 1
            check(p == n or s[p] == delim)
            out.append((val, True))
        else:
            q = s.find(delim, p)
            if q < 0:
                q = n
            raw = s[p:q]
            check('"' not in raw)
            tok = raw.strip()
            check(allow_empty or tok)
            out.append((tok, False))
            p = q
        if p == n:
            return out
        cur.pos = p + 1
        check(allow_empty or cur.pos < n)


def glob_match(pat: str, text: str) -> bool:
    """Iterative `*` / `?` glob matcher."""
    pi = ti = st = 0
    sp = -1
    pn, tn = len(pat), len(text)
    while ti < tn:
        if pi < pn and (pat[pi] == "?" or pat[pi] == text[ti]):
            pi += 1
            ti += 1
        elif pi < pn and pat[pi] == "*":
            sp, st = pi, ti
            pi += 1
        elif sp >= 0:
            pi, st = sp + 1, st + 1
            ti = st
        else:
            return False
    while pi < pn and pat[pi] == "*":
        pi += 1
    return pi == pn


class TokenStream:
    """Lookahead token stream."""

    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self) -> tuple[str, str]:
        check(self.pos < len(self.tokens))
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def accept(self, kind: str) -> tuple[str, str] | None:
        tok = self.peek()
        if tok is not None and tok[0] == kind:
            self.pos += 1
            return tok
        return None

    def expect(self, kind: str) -> tuple[str, str]:
        tok = self.take()
        check(tok[0] == kind)
        return tok

    def eof(self) -> bool:
        return self.pos >= len(self.tokens)


def scan_expr_tokens(
    text: str,
    ops: tuple[str, ...] = _OPS,
    keywords: frozenset[str] = _BOOL_KW,
    stop: str = '()"=!<>&~',
) -> TokenStream:
    """Tokenize boolean or operator expressions into a TokenStream."""
    check(isinstance(text, str))
    s, n, p = text, len(text), 0
    toks: list[tuple[str, str]] = []
    while p < n:
        ch = s[p]
        if ch.isspace():
            p += 1
        elif ch == "(" or ch == ")":
            toks.append(("LP" if ch == "(" else "RP", ch))
            p += 1
        elif ch == '"':
            cur = Cursor(s)
            cur.pos = p
            toks.append(("QSTR", cur.read_quoted()))
            p = cur.pos
        elif (m := next((op for op in ops if s.startswith(op, p)), "")):
            toks.append(("OP", m))
            p += len(m)
        else:
            q = p
            while q < n and not s[q].isspace() and s[q] not in stop:
                q += 1
            check(q > p)
            w = s[p:q]
            p = q
            toks.append((w if w in keywords else "WORD", w))
    return TokenStream(toks)


def parse_pratt(
    stream: TokenStream,
    prefix_fn: Callable[[TokenStream], Any],
    infix_bp: dict[str, tuple[int, int]],
    infix_fn: Callable[[str, Any, Any], Any],
    min_bp: int = 0,
) -> Any:
    """General Pratt precedence-climbing parser."""
    lhs = prefix_fn(stream)
    while (tok := stream.peek()) is not None and tok[0] in infix_bp:
        lbp, rbp = infix_bp[tok[0]]
        if lbp < min_bp:
            break
        lhs = infix_fn(stream.take()[0], lhs, parse_pratt(stream, prefix_fn, infix_bp, infix_fn, rbp))
    return lhs


def make_predicate(field: str, op: str, val_str: str, quoted: bool) -> Callable[[dict], bool]:
    """Compile a single `<field> <op> <value>` predicate into a record matcher."""
    parts = tuple(split_dotted(field))
    num = try_float(val_str)
    if op in ("<", "<=", ">", ">="):
        check(num is not None)
        return lambda rec: (
            (v := get_dotted(rec, parts)) is not MISSING
            and not isinstance(v, bool)
            and isinstance(v, (int, float))
            and eval_cmp(op, v, num)
        )
    if op in ("~", "!~"):
        neg = op == "!~"
        return lambda rec: neg if (v := get_dotted(rec, parts)) is MISSING or v is None else (glob_match(val_str, str(v)) ^ neg)
    neg, low = op == "!=", val_str.lower()

    def _eq(rec: dict) -> bool:
        v = get_dotted(rec, parts)
        if v is MISSING or v is None:
            return neg
        if isinstance(v, bool):
            eq = ("true" if v else "false") == low
        elif isinstance(v, (int, float)) and not quoted and num is not None:
            eq = float(v) == num
        else:
            eq = str(v) == val_str
        return eq ^ neg

    return _eq


def parse_bool_expr(
    text: str,
    atom_fn: Callable[[TokenStream], Callable[[dict], bool]] | None = None,
    keywords: frozenset[str] = _BOOL_KW,
) -> Callable[[dict], bool]:
    """Parse boolean expression (`OR` < `AND` < `NOT` < parens < predicate)."""
    st = scan_expr_tokens(text, keywords=keywords)
    check(not st.eof())
    leaf = atom_fn or _bool_atom

    def _pre(s: TokenStream) -> Callable[[dict], bool]:
        if s.accept("NOT"):
            sub = parse_pratt(s, _pre, _BOOL_BP, _bool_inf, 5)
            return lambda r: not sub(r)
        if s.accept("LP"):
            inner = parse_pratt(s, _pre, _BOOL_BP, _bool_inf, 0)
            s.expect("RP")
            return inner
        return leaf(s)

    fn = parse_pratt(st, _pre, _BOOL_BP, _bool_inf, 0)
    check(st.eof())
    return fn


def split_url_path(path: str) -> list[str]:
    """Validate and split a `/`-rooted path without `//` or whitespace."""
    check(isinstance(path, str) and path.startswith("/") and "//" not in path and len(path.split()) == 1)
    return [] if path == "/" else path.rstrip("/")[1:].split("/")


def compile_path_tmpl(
    path_pat: str, allowed_types: frozenset[str] = frozenset(("str", "int", "slug", "hex"))
) -> tuple[str, list[tuple[str, str, str]], bool, tuple[int, int, int, int]]:
    """Compile `/static/{param:type}/{*rest}` into `(canon_path, segs, has_wild, rank4)`."""
    raw = split_url_path(path_pat)
    segs: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    wild = False
    for i, seg in enumerate(raw):
        if seg.startswith("{"):
            check(seg.endswith("}"))
            inner = seg[1:-1]
            if inner.startswith("*"):
                check(i == len(raw) - 1)
                nm, k, pt, wild = inner[1:], "w", "str", True
            else:
                nm, pt = parse_pair(inner, ":") if ":" in inner else (inner, "str")
                check(pt in allowed_types)
                k = "p"
            check(is_ident(nm, False) and nm not in seen)
            seen.add(nm)
            segs.append((k, nm, pt))
        else:
            check(_STATIC_RE.match(seg))
            segs.append(("s", seg, ""))
    lead = next((i for i, (k, _, _) in enumerate(segs) if k != "s"), len(segs))
    rk4 = (lead, sum(k == "s" for k, _, _ in segs), 0 if wild else 1, sum(k == "p" and t != "str" for k, _, t in segs))
    return "/" + "/".join(raw), segs, wild, rk4


def match_path_tmpl(
    segs: list[tuple[str, str, str]], has_wild: bool, t_segs: list[str]
) -> dict[str, Any] | None:
    """Match target path segments against compiled `(segs, has_wild)`."""
    if len(t_segs) < len(segs) - 1 if has_wild else len(t_segs) != len(segs):
        return None
    params: dict[str, Any] = {}
    for i, (k, nm, pt) in enumerate(segs):
        if k == "w":
            params[nm] = "/".join(t_segs[i:])
            break
        v = t_segs[i]
        if k == "s":
            if v != nm:
                return None
        elif not _PTYPE_RE[pt].match(v):
            return None
        else:
            params[nm] = int(v) if pt == "int" else v
    return params


def next_grid_hit(start: int, end: int, step: int, lo: int) -> int | None:
    """Return earliest `t = start + k*step` in `[max(start, lo), end]`, or None."""
    if end < lo:
        return None
    c = start if lo <= start else lo + (-((lo - start) % -step))
    return c if c <= end else None

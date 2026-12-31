"""kv_stencil implemented over shared basis."""

from __future__ import annotations

from basis import (
    Cursor,
    MISSING,
    SpecError,
    check,
    coerce_scalar,
    ensure_dotted,
    get_dotted,
    is_ident,
    parse_pair,
    split_dotted,
    split_nonempty,
    split_quoted,
    strip_comment,
)

_SMAP = {"i": "int", "f": "float", "b": "bool"}


def parse_stencil(text: str) -> dict:
    check(isinstance(text, str))
    root: dict = {}
    stack: list[tuple[int, dict]] = [(0, root)]
    pend: tuple[int, dict] | None = None

    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not raw.strip():
            continue
        ind = 0
        while ind < len(raw) and raw[ind] in " \t":
            check(raw[ind] != "\t")
            ind += 1
        line = strip_comment(raw[ind:]).strip()
        if not line:
            continue
        if pend is not None:
            pi, bd = pend
            pend = None
            if ind > pi:
                stack.append((ind, bd))
        if line.startswith("["):
            check(ind == 0 and line.endswith("]"))
            stack = [(0, ensure_dotted(root, split_dotted(line[1:-1].strip())))]
            continue
        while len(stack) > 1 and ind < stack[-1][0]:
            stack.pop()
        check(ind == stack[-1][0])
        cur = stack[-1][1]
        if line.endswith(":") and "=" not in line:
            k = line[:-1].strip()
            check(":" not in k and is_ident(k) and k not in cur)
            cur[k] = child = {}
            pend = (ind, child)
            continue
        lhs, rhs = (p.strip() for p in parse_pair(line, "="))
        k, suf = (p.strip() for p in parse_pair(lhs, ":")) if ":" in lhs else (lhs, "")
        check(is_ident(k) and k not in cur)
        if suf == "":
            if rhs.startswith('"'):
                c = Cursor(rhs)
                val = c.read_quoted()
                c.skip_ws()
                check(c.eof())
            else:
                val = rhs
        elif suf == "l":
            check(rhs.startswith("[") and rhs.endswith("]"))
            inner = rhs[1:-1].strip()
            val = [it for it, _ in split_quoted(inner, ",", "\\", False)] if inner else []
        else:
            check(suf in _SMAP)
            val = coerce_scalar(_SMAP[suf], rhs)
        cur[k] = val
    return root


def get_path(doc: dict, dotted_key: str, default=MISSING):
    check(isinstance(doc, dict))
    v = get_dotted(doc, split_nonempty(dotted_key, ".", False), MISSING)
    if v is MISSING:
        check(default is not MISSING)
        return default
    return v

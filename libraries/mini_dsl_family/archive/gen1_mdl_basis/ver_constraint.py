"""ver_constraint implemented over shared basis."""

from __future__ import annotations

import re

from basis import SpecError, check, eval_cmp, parse_int, parse_pair, split_nonempty

_CHAN_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_OPS = ("!=", "<=", ">=", "=", "<", ">", "^", "~")


def _pre(s: str) -> tuple[int | str, ...]:
    out: list[int | str] = []
    for p in split_nonempty(s, ".", False):
        check(p.isascii() and p.isalnum())
        out.append(parse_int(p, True) if p.isdigit() else p)
    return tuple(out)


def _vkey(m: int, mi: int, p: int, pre: tuple[int | str, ...]) -> tuple:
    if not pre:
        return (m, mi, p, 1, ())
    return (m, mi, p, 0, tuple((0, x) if isinstance(x, int) else (1, x) for x in pre))


def _core(s: str, exact3: bool) -> tuple[int, int, int, int, tuple, bool]:
    s, ps = parse_pair(s, "-") if "-" in s else (s, None)
    pre, hp = (_pre(ps), True) if ps is not None else ((), False)
    pts = s.split(".")
    ar = len(pts)
    check((ar == 3) if exact3 else (1 <= ar <= 3 and (not hp or ar == 3)))
    ns = [parse_int(x, True) for x in pts]
    return ar, ns[0], ns[1] if ar > 1 else 0, ns[2] if ar > 2 else 0, pre, hp


def parse_version(text: str) -> dict:
    check(isinstance(text, str) and text and text.strip() == text)
    s, ch = parse_pair(text, "+") if "+" in text else (text, None)
    check(ch is None or _CHAN_RE.match(ch))
    _, m, mi, p, pre, _ = _core(s, True)
    return {"major": m, "minor": mi, "patch": p, "pre": pre, "channel": ch}


def _atom(tok: str) -> tuple:
    op = next((c for c in _OPS if tok.startswith(c)), "=")
    if tok.startswith(op):
        tok = tok[len(op):]
    check(tok)
    cm, cv = 0, None
    if "+" in tok:
        tok, cp = parse_pair(tok, "+")
        if cp == "!":
            cm = 1
        else:
            check(_CHAN_RE.match(cp))
            cm, cv = 2, cp
    ar, m, mi, p, pre, hp = _core(tok, False)
    ak = _vkey(m, mi, p, pre)
    if op == "~":
        hi = (m + 1, 0, 0, 1, ()) if ar == 1 else (m, mi + 1, 0, 1, ())
    elif op == "^":
        hi = (m + 1, 0, 0, 1, ()) if (ar == 1 or m > 0) else ((0, mi + 1, 0, 1, ()) if mi > 0 else (0, 0, p + 1, 1, ()))
    elif op in ("=", "!=") and ar < 3:
        hi = (m, mi + 1, 0, 1, ()) if ar == 2 else (m + 1, 0, 0, 1, ())
    else:
        hi = ()
    return (op, ar, m, mi, p, hp, cm, cv, ak, hi)


def parse_constraint(expr: str) -> list:
    return [[_atom(t) for t in cl.split()] for cl in split_nonempty(expr, "||")]


def _match_atom(vk: tuple, ch: str | None, a: tuple) -> bool:
    op, ar, m, mi, _, _, cm, cv, ak, hi = a
    if (cm == 1 and ch is not None) or (cm == 2 and ch != cv):
        return False
    if op in ("<", "<=", ">", ">="):
        return eval_cmp(op, vk, ak)
    if op in ("=", "!="):
        eq = (vk == ak) if ar == 3 else ((m, mi, 0, 1, ()) <= vk < hi)
        return eq ^ (op == "!=")
    return ak <= vk < hi


def _match_clause(v: dict, vk: tuple, cl: list) -> bool:
    if v["pre"] and not any(a[5] and (a[2], a[3], a[4]) == (v["major"], v["minor"], v["patch"]) for a in cl):
        return False
    ch = v["channel"]
    return all(_match_atom(vk, ch, a) for a in cl)


def satisfies(version: str, constraint: str) -> bool:
    v, cls = parse_version(version), parse_constraint(constraint)
    vk = _vkey(v["major"], v["minor"], v["patch"], v["pre"])
    return any(_match_clause(v, vk, c) for c in cls)


def select_best(versions: list[str], constraint: str) -> str | None:
    cls = parse_constraint(constraint)
    best_s: str | None = None
    best_k: tuple | None = None
    for s in versions:
        v = parse_version(s)
        vk = _vkey(v["major"], v["minor"], v["patch"], v["pre"])
        if any(_match_clause(v, vk, c) for c in cls):
            ch = v["channel"]
            k = (vk, 1 if ch is None else 0, () if ch is None else tuple(-ord(c) for c in ch))
            if best_k is None or k > best_k:
                best_k, best_s = k, s
    return best_s

"""route_tmpl implemented over shared basis."""

from __future__ import annotations

import re
from typing import Any

from basis import (
    SpecError,
    check,
    compile_path_tmpl,
    glob_match,
    match_path_tmpl,
    parse_pair,
    split_nonempty,
    split_url_path,
)

_QKEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")


def _qcons(qs: str) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    for it in split_nonempty(qs, "&", False):
        if it.startswith("!"):
            m, k, v = 1, it[1:], ""
        elif "=" in it and ("~" not in it or it.index("=") < it.index("~")):
            m, (k, v) = 2, parse_pair(it, "=")
        elif "~" in it:
            m, (k, v) = 3, parse_pair(it, "~")
        else:
            m, k, v = 0, it, ""
        check(_QKEY_RE.match(k))
        out.append((m, k, v))
    return out


def compile_route(pattern: str) -> dict:
    check(isinstance(pattern, str) and pattern)
    pp, qp = parse_pair(pattern, "?") if "?" in pattern else (pattern, None)
    cp, segs, wild, rk4 = compile_path_tmpl(pp)
    qc = _qcons(qp) if qp is not None else []
    return {"p": f"{cp}?{qp}" if qp is not None else cp, "s": segs, "w": wild, "q": qc, "r": rk4 + (len(qc),)}


def _target(target: str) -> tuple[list[str], dict[str, str]]:
    check(isinstance(target, str) and target)
    if "?" not in target:
        return split_url_path(target), {}
    pp, qp = parse_pair(target, "?")
    qd: dict[str, str] = {}
    for it in qp.split("&"):
        if it:
            k, v = parse_pair(it, "=") if "=" in it else (it, "")
            qd[k] = v
    return split_url_path(pp), qd


def _match(r: dict, t_segs: list[str], qd: dict[str, str]) -> dict | None:
    params = match_path_tmpl(r["s"], r["w"], t_segs)
    if params is None:
        return None
    for m, k, v in r["q"]:
        if (m == 0 and k not in qd) or (m == 1 and k in qd) or (m == 2 and qd.get(k) != v) or (m == 3 and (k not in qd or not glob_match(v, qd[k]))):
            return None
    return {"params": params, "query": dict(qd)}


def match_route(pattern: str, target: str) -> dict | None:
    return _match(compile_route(pattern), *_target(target))


class Router:
    def __init__(self) -> None:
        self._rs: list[tuple[dict, Any]] = []
        self._seen: set[str] = set()

    def add(self, pattern: str, handler: Any) -> None:
        r = compile_route(pattern)
        check(r["p"] not in self._seen)
        self._seen.add(r["p"])
        self._rs.append((r, handler))

    def resolve(self, target: str) -> tuple[Any, dict] | None:
        ts, qd = _target(target)
        best: tuple[tuple, str, Any, dict] | None = None
        for r, h in self._rs:
            m = _match(r, ts, qd)
            if m is not None:
                rk, pat = r["r"], r["p"]
                if best is None or rk > best[0] or (rk == best[0] and pat < best[1]):
                    best = (rk, pat, h, m)
        return (best[2], best[3]) if best is not None else None

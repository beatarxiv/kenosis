"""Standalone unfactored implementation of route_tmpl."""

from __future__ import annotations

import re
from typing import Any

_STATIC_RE = re.compile(r"[A-Za-z0-9._-]+")
_PARAM_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_QKEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_INT_RE = re.compile(r"-?[0-9]+")
_SLUG_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_HEX_RE = re.compile(r"[0-9a-fA-F]+")
_PARAM_TYPES = {"str", "int", "slug", "hex"}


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


def _split_path(path: str) -> list[str]:
    if not path.startswith("/"):
        raise SpecError("invalid path")
    if "//" in path:
        raise SpecError("double slash forbidden")
    if path == "/":
        return []
    norm = path[:-1] if path.endswith("/") else path
    return norm[1:].split("/")


def _parse_query_constraints(qstr: str) -> list[tuple[str, str, str]]:
    if not qstr:
        raise SpecError("empty query constraint")
    out: list[tuple[str, str, str]] = []
    for item in qstr.split("&"):
        if not item:
            raise SpecError("empty query clause")
        if item.startswith("!"):
            k = item[1:]
            if not _QKEY_RE.fullmatch(k):
                raise SpecError("invalid query key")
            out.append(("absent", k, ""))
        elif "=" in item and ("~" not in item or item.index("=") < item.index("~")):
            k, v = item.split("=", 1)
            if not _QKEY_RE.fullmatch(k):
                raise SpecError("invalid query key")
            out.append(("eq", k, v))
        elif "~" in item:
            k, v = item.split("~", 1)
            if not _QKEY_RE.fullmatch(k):
                raise SpecError("invalid query key")
            out.append(("glob", k, v))
        else:
            if not _QKEY_RE.fullmatch(item):
                raise SpecError("invalid query key")
            out.append(("present", item, ""))
    return out


def _compile_route(pattern: str) -> dict:
    if not isinstance(pattern, str) or not pattern:
        raise SpecError("empty route pattern")
    if "?" in pattern:
        path_part, q_part = pattern.split("?", 1)
        q_cons = _parse_query_constraints(q_part)
    else:
        path_part, q_part = pattern, ""
        q_cons = []

    raw_segs = _split_path(path_part)
    segs: list[tuple[str, str, str]] = []
    seen_params: set[str] = set()
    has_wild = False

    for idx, seg in enumerate(raw_segs):
        if seg.startswith("{"):
            if not seg.endswith("}"):
                raise SpecError("unclosed brace")
            inner = seg[1:-1]
            if inner.startswith("*"):
                if idx != len(raw_segs) - 1:
                    raise SpecError("wildcard must be last")
                name = inner[1:]
                if not _PARAM_NAME_RE.fullmatch(name) or name in seen_params:
                    raise SpecError("invalid or duplicate param")
                seen_params.add(name)
                segs.append(("wild", name, "str"))
                has_wild = True
            else:
                if ":" in inner:
                    name, ptype = inner.split(":", 1)
                else:
                    name, ptype = inner, "str"
                if not _PARAM_NAME_RE.fullmatch(name) or ptype not in _PARAM_TYPES or name in seen_params:
                    raise SpecError("invalid param")
                seen_params.add(name)
                segs.append(("param", name, ptype))
        else:
            if not _STATIC_RE.fullmatch(seg):
                raise SpecError("invalid static segment")
            segs.append(("static", seg, ""))

    leading_static = 0
    for kind, _, _ in segs:
        if kind == "static":
            leading_static += 1
        else:
            break
    total_static = sum(1 for k, _, _ in segs if k == "static")
    typed_params = sum(1 for k, _, t in segs if k == "param" and t != "str")
    canon_path = "/" + "/".join(raw_segs)
    canonical = f"{canon_path}?{q_part}" if q_part else canon_path
    return {
        "pattern": canonical,
        "segments": segs,
        "has_wild": has_wild,
        "query": q_cons,
        "rank": (leading_static, total_static, 0 if has_wild else 1, typed_params, len(q_cons)),
    }


def _parse_target(target: str) -> tuple[list[str], dict[str, str]]:
    if not isinstance(target, str) or not target:
        raise SpecError("invalid target")
    if "?" in target:
        path_part, q_part = target.split("?", 1)
    else:
        path_part, q_part = target, ""
    segs = _split_path(path_part)
    qdict: dict[str, str] = {}
    if q_part:
        for item in q_part.split("&"):
            if not item:
                continue
            if "=" in item:
                k, v = item.split("=", 1)
                qdict[k] = v
            else:
                qdict[item] = ""
    return segs, qdict


def _match_compiled(route: dict, t_segs: list[str], qdict: dict[str, str]) -> dict | None:
    r_segs = route["segments"]
    if route["has_wild"]:
        if len(t_segs) < len(r_segs) - 1:
            return None
    elif len(t_segs) != len(r_segs):
        return None

    params: dict[str, Any] = {}
    for idx, (kind, name, ptype) in enumerate(r_segs):
        if kind == "wild":
            params[name] = "/".join(t_segs[idx:])
            break
        val = t_segs[idx]
        if kind == "static":
            if val != name:
                return None
        elif ptype == "str":
            params[name] = val
        elif ptype == "int":
            if not _INT_RE.fullmatch(val):
                return None
            params[name] = int(val)
        elif ptype == "slug":
            if not _SLUG_RE.fullmatch(val):
                return None
            params[name] = val
        elif ptype == "hex":
            if not _HEX_RE.fullmatch(val):
                return None
            params[name] = val

    for mode, k, v in route["query"]:
        if mode == "present" and k not in qdict:
            return None
        if mode == "absent" and k in qdict:
            return None
        if mode == "eq" and qdict.get(k) != v:
            return None
        if mode == "glob" and (k not in qdict or not _glob_match(v, qdict[k])):
            return None

    return {"params": params, "query": dict(qdict)}


def match_route(pattern: str, target: str) -> dict | None:
    route = _compile_route(pattern)
    t_segs, qdict = _parse_target(target)
    return _match_compiled(route, t_segs, qdict)


class Router:
    def __init__(self) -> None:
        self._routes: list[tuple[dict, Any]] = []
        self._seen: set[str] = set()

    def add(self, pattern: str, handler: Any) -> None:
        compiled = _compile_route(pattern)
        if compiled["pattern"] in self._seen:
            raise SpecError("duplicate route")
        self._seen.add(compiled["pattern"])
        self._routes.append((compiled, handler))

    def resolve(self, target: str) -> tuple[Any, dict] | None:
        t_segs, qdict = _parse_target(target)
        best: tuple[tuple, str, Any, dict] | None = None
        for compiled, handler in self._routes:
            m = _match_compiled(compiled, t_segs, qdict)
            if m is None:
                continue
            rank = compiled["rank"]
            pat = compiled["pattern"]
            if best is None or rank > best[0] or (rank == best[0] and pat < best[1]):
                best = (rank, pat, handler, m)
        return (best[2], best[3]) if best is not None else None

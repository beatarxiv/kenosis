"""Standalone unfactored implementation of ver_constraint."""

from __future__ import annotations

import re

_NUM_SEG_RE = re.compile(r"0|[1-9][0-9]*")
_PRE_SEG_RE = re.compile(r"[A-Za-z0-9]+")
_CHAN_RE = re.compile(r"[a-z][a-z0-9_-]*")
_OPS = ("!=", "<=", ">=", "=", "<", ">", "^", "~")


class SpecError(ValueError):
    pass


def _parse_uint(s: str) -> int:
    if not _NUM_SEG_RE.fullmatch(s):
        raise SpecError("invalid numeric version segment")
    return int(s)


def _parse_pre(s: str) -> tuple[int | str, ...]:
    if not s:
        raise SpecError("empty prerelease")
    out: list[int | str] = []
    for seg in s.split("."):
        if not seg or not _PRE_SEG_RE.fullmatch(seg):
            raise SpecError("invalid prerelease segment")
        if seg.isdigit():
            out.append(_parse_uint(seg))
        else:
            out.append(seg)
    return tuple(out)


def parse_version(text: str) -> dict:
    if not isinstance(text, str) or not text or text.strip() != text:
        raise SpecError("invalid version string")
    s = text
    channel: str | None = None
    if "+" in s:
        s, chan = s.split("+", 1)
        if not _CHAN_RE.fullmatch(chan):
            raise SpecError("invalid channel")
        channel = chan
    pre: tuple[int | str, ...] = ()
    if "-" in s:
        s, pre_str = s.split("-", 1)
        pre = _parse_pre(pre_str)
    parts = s.split(".")
    if len(parts) != 3:
        raise SpecError("version must have 3 numeric parts")
    return {
        "major": _parse_uint(parts[0]),
        "minor": _parse_uint(parts[1]),
        "patch": _parse_uint(parts[2]),
        "pre": pre,
        "channel": channel,
    }


def _cmp_pre(a: tuple[int | str, ...], b: tuple[int | str, ...]) -> int:
    if not a and not b:
        return 0
    if not a:
        return 1
    if not b:
        return -1
    for x, y in zip(a, b):
        if x == y:
            continue
        if isinstance(x, int) and isinstance(y, int):
            return -1 if x < y else 1
        if isinstance(x, int):
            return -1
        if isinstance(y, int):
            return 1
        return -1 if x < y else 1
    return -1 if len(a) < len(b) else (1 if len(a) > len(b) else 0)


def _cmp_ver(a: tuple[int, int, int, tuple], b: tuple[int, int, int, tuple]) -> int:
    if a[:3] != b[:3]:
        return -1 if a[:3] < b[:3] else 1
    return _cmp_pre(a[3], b[3])


def _parse_atom(tok: str) -> dict:
    op = "="
    rest = tok
    for cand in _OPS:
        if rest.startswith(cand):
            op = cand
            rest = rest[len(cand):]
            break
    if not rest:
        raise SpecError("missing version in atom")
    chan_mode = "any"
    chan_val: str | None = None
    if "+" in rest:
        rest, cpart = rest.split("+", 1)
        if cpart == "!":
            chan_mode = "none"
        elif _CHAN_RE.fullmatch(cpart):
            chan_mode = "exact"
            chan_val = cpart
        else:
            raise SpecError("invalid channel filter")
    pre: tuple[int | str, ...] = ()
    has_pre = False
    if "-" in rest:
        rest, ppart = rest.split("-", 1)
        pre = _parse_pre(ppart)
        has_pre = True
    parts = rest.split(".")
    if not (1 <= len(parts) <= 3):
        raise SpecError("invalid partial version")
    if has_pre and len(parts) != 3:
        raise SpecError("prerelease requires 3-part version")
    nums = [_parse_uint(p) for p in parts]
    return {
        "op": op,
        "arity": len(nums),
        "major": nums[0],
        "minor": nums[1] if len(nums) > 1 else 0,
        "patch": nums[2] if len(nums) > 2 else 0,
        "pre": pre,
        "has_pre": has_pre,
        "chan_mode": chan_mode,
        "chan_val": chan_val,
    }


def _parse_constraint(expr: str) -> list:
    if not isinstance(expr, str) or not expr.strip():
        raise SpecError("empty constraint")
    clauses: list[list[dict]] = []
    for raw_clause in expr.split("||"):
        clause_str = raw_clause.strip()
        if not clause_str:
            raise SpecError("empty OR clause")
        atoms = [_parse_atom(tok) for tok in clause_str.split()]
        clauses.append(atoms)
    return clauses


def _match_atom(ver: dict, atom: dict) -> bool:
    cm = atom["chan_mode"]
    if cm == "none" and ver["channel"] is not None:
        return False
    if cm == "exact" and ver["channel"] != atom["chan_val"]:
        return False

    v_key = (ver["major"], ver["minor"], ver["patch"], ver["pre"])
    a_key = (atom["major"], atom["minor"], atom["patch"], atom["pre"])
    op = atom["op"]
    ar = atom["arity"]

    if op in ("=", "!="):
        if ar == 3:
            eq = _cmp_ver(v_key, a_key) == 0
        elif ar == 2:
            lo = (atom["major"], atom["minor"], 0, ())
            hi = (atom["major"], atom["minor"] + 1, 0, ())
            eq = _cmp_ver(v_key, lo) >= 0 and _cmp_ver(v_key, hi) < 0
        else:
            lo = (atom["major"], 0, 0, ())
            hi = (atom["major"] + 1, 0, 0, ())
            eq = _cmp_ver(v_key, lo) >= 0 and _cmp_ver(v_key, hi) < 0
        return (not eq) if op == "!=" else eq

    if op == "<":
        return _cmp_ver(v_key, a_key) < 0
    if op == "<=":
        return _cmp_ver(v_key, a_key) <= 0
    if op == ">":
        return _cmp_ver(v_key, a_key) > 0
    if op == ">=":
        return _cmp_ver(v_key, a_key) >= 0
    if op == "~":
        lo = a_key
        if ar == 1:
            hi = (atom["major"] + 1, 0, 0, ())
        else:
            hi = (atom["major"], atom["minor"] + 1, 0, ())
        return _cmp_ver(v_key, lo) >= 0 and _cmp_ver(v_key, hi) < 0
    # caret ^
    lo = a_key
    if ar == 1 or atom["major"] > 0:
        hi = (atom["major"] + 1, 0, 0, ())
    elif atom["minor"] > 0:
        hi = (0, atom["minor"] + 1, 0, ())
    else:
        hi = (0, 0, atom["patch"] + 1, ())
    return _cmp_ver(v_key, lo) >= 0 and _cmp_ver(v_key, hi) < 0


def _match_clause(ver: dict, clause: list[dict]) -> bool:
    if ver["pre"]:
        mmp = (ver["major"], ver["minor"], ver["patch"])
        if not any(a["has_pre"] and (a["major"], a["minor"], a["patch"]) == mmp for a in clause):
            return False
    return all(_match_atom(ver, a) for a in clause)


def satisfies(version: str, constraint: str) -> bool:
    ver = parse_version(version)
    clauses = _parse_constraint(constraint)
    return any(_match_clause(ver, c) for c in clauses)


def select_best(versions: list[str], constraint: str) -> str | None:
    clauses = _parse_constraint(constraint)
    if not isinstance(versions, list):
        raise SpecError("versions must be a list")
    parsed = [(v_str, parse_version(v_str)) for v_str in versions]
    best_str: str | None = None
    best_ver: dict | None = None
    for v_str, ver in parsed:
        if not any(_match_clause(ver, c) for c in clauses):
            continue
        if best_ver is None:
            best_str, best_ver = v_str, ver
            continue
        c = _cmp_ver(
            (ver["major"], ver["minor"], ver["patch"], ver["pre"]),
            (best_ver["major"], best_ver["minor"], best_ver["patch"], best_ver["pre"]),
        )
        if c > 0:
            best_str, best_ver = v_str, ver
        elif c == 0:
            c1 = ver["channel"]
            c2 = best_ver["channel"]
            if c1 is None and c2 is not None:
                best_str, best_ver = v_str, ver
            elif c1 is not None and c2 is not None and c1 < c2:
                best_str, best_ver = v_str, ver
    return best_str

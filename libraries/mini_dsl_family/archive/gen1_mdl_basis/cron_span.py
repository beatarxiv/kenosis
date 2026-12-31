"""cron_span implemented over shared basis."""

from __future__ import annotations

from basis import SpecError, check, next_grid_hit, parse_pair, split_nonempty

_DAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_DMAP = {d: i for i, d in enumerate(_DAYS)}
_UMAP = {"s": 1, "m": 1, "h": 60}


def _day(tok: str) -> int:
    lo = tok.lower()
    check(lo in _DMAP)
    return _DMAP[lo]


def _days(spec: str) -> tuple[int, ...]:
    out: set[int] = set()
    for p in split_nonempty(spec, "+", False):
        if p == "*":
            out.update((0, 1, 2, 3, 4, 5, 6))
        elif "-" in p:
            a, b = parse_pair(p, "-")
            d1, d2 = _day(a), _day(b)
            for i in range((d2 - d1) % 7 + 1):
                out.add((d1 + i) % 7)
        else:
            out.add(_day(p))
    return tuple(sorted(out))


def _time(tok: str) -> int:
    hs, ms = parse_pair(tok, ":")
    check(len(hs) == len(ms) == 2 and hs.isdigit() and ms.isdigit())
    hh, mm = int(hs), int(ms)
    check(hh <= 23 and mm <= 59)
    return hh * 60 + mm


def _step(tok: str) -> int:
    check(len(tok) >= 2 and tok[-1] in _UMAP and tok[:-1].isdigit())
    n, u = int(tok[:-1]), tok[-1]
    check(n > 0 and (u != "s" or n % 60 == 0))
    return n // 60 if u == "s" else n * _UMAP[u]


def parse_schedule(spec: str) -> list[dict]:
    rules: list[dict] = []
    for s in split_nonempty(spec, ","):
        check(len(s.split()) == 1)
        dp, rest = parse_pair(s, "@")
        span, ss = parse_pair(rest, "/") if "/" in rest else (rest, None)
        t1, t2 = parse_pair(span, "..")
        st, en = _time(t1), _time(t2)
        check(st <= en)
        rules.append({"days": _days(dp), "start": st, "end": en, "step": _step(ss) if ss is not None else 1})
    return rules


def _vq(day: str, m: int) -> tuple[int, int]:
    check(isinstance(day, str) and not isinstance(m, bool) and isinstance(m, int) and 0 <= m < 1440)
    return _day(day), m


def matches(spec: str, day: str, minute_of_day: int) -> bool:
    rs, (d, m) = parse_schedule(spec), _vq(day, minute_of_day)
    return any(d in r["days"] and next_grid_hit(r["start"], min(r["end"], m), r["step"], m) == m for r in rs)


def next_match(spec: str, day: str, minute_of_day: int) -> tuple[str, int] | None:
    rs, (d0, m0) = parse_schedule(spec), _vq(day, minute_of_day)
    for dd in range(8):
        d = (d0 + dd) % 7
        lo = m0 if dd == 0 else 0
        best: int | None = None
        for r in rs:
            if d in r["days"]:
                h = next_grid_hit(r["start"], r["end"], r["step"], lo)
                if h is not None and (best is None or h < best):
                    best = h
        if best is not None:
            return _DAYS[d], best
    return None


def overlaps(spec_a: str, spec_b: str) -> bool:
    ra_l, rb_l = parse_schedule(spec_a), parse_schedule(spec_b)
    for ra in ra_l:
        da = set(ra["days"])
        for rb in rb_l:
            if not da.isdisjoint(rb["days"]):
                hi = min(ra["end"], rb["end"])
                f = next_grid_hit(ra["start"], hi, ra["step"], max(ra["start"], rb["start"]))
                if f is not None:
                    sb, stb = rb["start"], rb["step"]
                    for t in range(f, hi + 1, ra["step"]):
                        if (t - sb) % stb == 0:
                            return True
    return False

"""Standalone unfactored implementation of cron_span."""

from __future__ import annotations

import re

_DAY_NAMES = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")
_DAY_MAP = {name: idx for idx, name in enumerate(_DAY_NAMES)}
_TIME_RE = re.compile(r"^([0-9]{2}):([0-9]{2})$")
_STEP_RE = re.compile(r"^([0-9]+)([smh])$")


class SpecError(ValueError):
    pass


def _parse_day_name(tok: str) -> int:
    low = tok.lower()
    if low not in _DAY_MAP:
        raise SpecError("invalid day name")
    return _DAY_MAP[low]


def _parse_day_spec(spec: str) -> tuple[int, ...]:
    if not spec:
        raise SpecError("empty day spec")
    days: set[int] = set()
    for part in spec.split("+"):
        if not part:
            raise SpecError("empty day part")
        if part == "*":
            days.update(range(7))
        elif "-" in part:
            pieces = part.split("-")
            if len(pieces) != 2:
                raise SpecError("invalid day range")
            d1 = _parse_day_name(pieces[0])
            d2 = _parse_day_name(pieces[1])
            cur = d1
            while True:
                days.add(cur)
                if cur == d2:
                    break
                cur = (cur + 1) % 7
        else:
            days.add(_parse_day_name(part))
    return tuple(sorted(days))


def _parse_time(tok: str) -> int:
    m = _TIME_RE.match(tok)
    if not m:
        raise SpecError("invalid time")
    hh = int(m.group(1))
    mm = int(m.group(2))
    if not (0 <= hh <= 23 and 0 <= mm <= 59):
        raise SpecError("time out of range")
    return hh * 60 + mm


def _parse_step(tok: str) -> int:
    m = _STEP_RE.match(tok)
    if not m:
        raise SpecError("invalid step")
    val = int(m.group(1))
    unit = m.group(2)
    if val <= 0:
        raise SpecError("step must be positive")
    if unit == "s":
        if val % 60 != 0:
            raise SpecError("seconds step must be multiple of 60")
        return val // 60
    if unit == "m":
        return val
    return val * 60


def parse_schedule(spec: str) -> list[dict]:
    if not isinstance(spec, str) or not spec.strip():
        raise SpecError("empty schedule")
    rules: list[dict] = []
    for raw in spec.split(","):
        rule_str = raw.strip()
        if not rule_str or any(ch.isspace() for ch in rule_str):
            raise SpecError("invalid rule")
        if "@" not in rule_str:
            raise SpecError("missing @")
        day_part, rest = rule_str.split("@", 1)
        if "/" in rest:
            span_part, step_part = rest.split("/", 1)
            step = _parse_step(step_part)
        else:
            span_part = rest
            step = 1
        if ".." not in span_part:
            raise SpecError("missing ..")
        t1, t2 = span_part.split("..", 1)
        start = _parse_time(t1)
        end = _parse_time(t2)
        if end < start:
            raise SpecError("end before start")
        days = _parse_day_spec(day_part)
        rules.append({"days": days, "start": start, "end": end, "step": step})
    return rules


def _validate_query(day: str, minute_of_day: int) -> tuple[int, int]:
    if not isinstance(day, str):
        raise SpecError("day must be str")
    day_idx = _parse_day_name(day)
    if isinstance(minute_of_day, bool) or not isinstance(minute_of_day, int) or not (0 <= minute_of_day < 1440):
        raise SpecError("invalid minute_of_day")
    return day_idx, minute_of_day


def _rule_matches(rule: dict, day_idx: int, minute: int) -> bool:
    if day_idx not in rule["days"]:
        return False
    if not (rule["start"] <= minute <= rule["end"]):
        return False
    return (minute - rule["start"]) % rule["step"] == 0


def matches(spec: str, day: str, minute_of_day: int) -> bool:
    rules = parse_schedule(spec)
    day_idx, minute = _validate_query(day, minute_of_day)
    return any(_rule_matches(r, day_idx, minute) for r in rules)


def next_match(spec: str, day: str, minute_of_day: int) -> tuple[str, int] | None:
    rules = parse_schedule(spec)
    day_idx, start_min = _validate_query(day, minute_of_day)
    best_offset: int | None = None
    best_res: tuple[str, int] | None = None
    for delta_days in range(8):
        d = (day_idx + delta_days) % 7
        min_lo = start_min if delta_days == 0 else 0
        for r in rules:
            if d not in r["days"]:
                continue
            if r["end"] < min_lo:
                continue
            if min_lo <= r["start"]:
                cand_min = r["start"]
            else:
                rem = (min_lo - r["start"]) % r["step"]
                cand_min = min_lo if rem == 0 else min_lo + (r["step"] - rem)
            if cand_min <= r["end"]:
                offset = delta_days * 1440 + (cand_min - start_min)
                if offset >= 0 and (best_offset is None or offset < best_offset):
                    best_offset = offset
                    best_res = (_DAY_NAMES[d], cand_min)
        if best_res is not None:
            return best_res
    return None


def overlaps(spec_a: str, spec_b: str) -> bool:
    rules_a = parse_schedule(spec_a)
    rules_b = parse_schedule(spec_b)
    for ra in rules_a:
        days_a = set(ra["days"])
        for rb in rules_b:
            if not (days_a & set(rb["days"])):
                continue
            lo = max(ra["start"], rb["start"])
            hi = min(ra["end"], rb["end"])
            if lo > hi:
                continue
            rem = (lo - ra["start"]) % ra["step"]
            first = lo if rem == 0 else lo + (ra["step"] - rem)
            for t in range(first, hi + 1, ra["step"]):
                if (t - rb["start"]) % rb["step"] == 0:
                    return True
    return False

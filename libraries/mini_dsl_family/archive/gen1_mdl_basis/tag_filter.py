"""tag_filter implemented over shared basis."""

from __future__ import annotations

from typing import Callable

from basis import SpecError, parse_bool_expr


def compile_filter(expr: str) -> Callable[[dict], bool]:
    return parse_bool_expr(expr)


def match_filter(expr: str, record: dict) -> bool:
    return parse_bool_expr(expr)(record)


def filter_records(expr: str, records: list[dict]) -> list[dict]:
    fn = parse_bool_expr(expr)
    return [r for r in records if fn(r)]

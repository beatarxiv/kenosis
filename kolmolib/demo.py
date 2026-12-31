"""A self-contained scoring example shared by the CLI and the static site.

These functions ship with the scorer. Nothing from a submission is imported or run here.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from kolmolib.scorer import score_source


def _original(x: int) -> int:
    if x < 0:
        return 0
    if x > 100:
        return 100
    return x


def _shorter(x: int) -> int:
    return max(0, min(x, 100))


def _too_short(x: int) -> int:
    return min(x, 100)


class Version(StrEnum):
    ORIGINAL = "Original"
    SHORTER = "Shorter"
    TOO_SHORT = "Too short"


@dataclass(frozen=True)
class Example:
    version: Version
    source: str
    bits: int
    outputs: tuple[int, ...]


# Interior, both endpoints and both sides of the interval. The negative case
# distinguishes two implementations that agree on every nonnegative input.
INPUTS = (-5, 0, 42, 100, 125)


def _measure(version: Version, function: Callable[[int], int]) -> Example:
    # Give all three the same public signature. inspect also reads source in score.pyz.
    definition = ast.parse(inspect.getsource(function)).body[0]
    assert isinstance(definition, ast.FunctionDef)
    definition.name = "clamp"
    definition.returns = None
    definition.args.args[0].annotation = None
    source = ast.unparse(definition)
    report = score_source(source, public_api={"clamp"})
    if report.smuggling_flags:
        raise ValueError(f"Demo failed the static check: {report.smuggling_flags}")
    return Example(version, source, report.ast_bigram_pcfg_mdl_bits_errnorm, tuple(map(function, INPUTS)))


def examples() -> tuple[Example, Example, Example]:
    return (
        _measure(Version.ORIGINAL, _original),
        _measure(Version.SHORTER, _shorter),
        _measure(Version.TOO_SHORT, _too_short),
    )

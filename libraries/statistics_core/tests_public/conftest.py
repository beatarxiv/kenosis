"""Pytest fixture loading the target statistics_core module from KOLMOLIB_CANDIDATE_DIR.

An answer can be right and still differ from CPython's, for example by rounding. `tie_break_policy` in
`metadata.json` says which answers count as right. A test sees CPython's answer in place of any right
one, so it may compare exactly, and it cannot tell which right answer the library gave. It sees a wrong
answer as it is.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import pathlib
import statistics
import sys
import types
from collections.abc import Callable, Iterator
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CANDIDATE_DIR = ROOT / "archive" / "gen0_stdlib"
ROUNDING = {  # how far a right float may be from CPython's, relative to its size
    "mean": 0.0, "fmean": 0.0, "geometric_mean": 1e-12, "harmonic_mean": 0.0,
    "median": 0.0, "median_low": 0.0, "median_high": 0.0, "median_grouped": 0.0,
    "mode": 0.0, "multimode": 0.0,
    "pvariance": 0.0, "variance": 0.0, "pstdev": 0.0, "stdev": 0.0,
}

del sys.modules["statistics"]  # the library may not use it, and must not find it loaded


def load_statistics_module(target: pathlib.Path, mod_name: str = "_statistics_target") -> types.ModuleType:
    """Dynamically load a candidate `statistics_core.py` module."""
    target = target.resolve()
    mod_file = target / "statistics_core.py" if target.is_dir() else target
    if not mod_file.exists():
        raise FileNotFoundError(f"Missing statistics_core.py at {mod_file}")
    sys.modules.pop(mod_name, None)
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {mod_file}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------- Right Answers
class Recorder:
    """Passes on the items of an iterator, one at a time, and remembers them for CPython."""

    def __init__(self, source: Iterator[Any]) -> None:
        self.source = source
        self.taken: list[Any] = []

    def __iter__(self) -> Recorder:
        return self

    def __next__(self) -> Any:
        self.taken.append(next(self.source))
        return self.taken[-1]


def is_right(got: Any, want: Any, rounding: float) -> bool:
    """Whether `got` is a right answer where CPython gives `want`."""
    if type(got) is not type(want):
        return False
    if isinstance(want, list):
        return len(got) == len(want) and all(is_right(a, b, rounding) for a, b in zip(got, want))
    if got == want:
        return want != 0 or math.copysign(1, got) == math.copysign(1, want)
    if isinstance(want, float) and math.isclose(got, want, rel_tol=rounding):
        return True
    return got != got and want != want  # NaN


def as_tests_see(function: Callable[..., Any], name: str) -> Callable[..., Any]:
    """A function of the library, with CPython's answer in place of any right one."""

    def for_library(value: Any) -> Any:
        return Recorder(value) if isinstance(value, Iterator) else value

    def for_cpython(value: Any) -> Any:
        return value.taken if isinstance(value, Recorder) else value

    def shown(*args: Any, **kwargs: Any) -> Any:
        args = tuple(map(for_library, args))
        kwargs = {key: for_library(value) for key, value in kwargs.items()}
        got = function(*args, **kwargs)
        try:
            want = getattr(statistics, name)(
                *map(for_cpython, args), **{key: for_cpython(value) for key, value in kwargs.items()}
            )
        except Exception as error:  # noqa: BLE001 - the library had to raise too
            # Do not say what the library answers, or a test could read it here.
            pytest.fail(f"{name} gives an answer where CPython raises {error!r}")
        with contextlib.suppress(Exception):  # an answer that cannot be compared is wrong
            if is_right(got, want, ROUNDING[name]):
                return want
        return got

    shown.__name__ = name
    return shown


@pytest.fixture(scope="session")
def mod() -> types.ModuleType:
    env_dir = os.environ.get("KOLMOLIB_CANDIDATE_DIR")
    target = pathlib.Path(env_dir) if env_dir else DEFAULT_CANDIDATE_DIR
    library = load_statistics_module(target, mod_name="_statistics_public_target")
    shown = types.ModuleType(library.__name__)  # a copy, so the library still calls its own functions
    for name, value in vars(library).items():
        setattr(shown, name, as_tests_see(value, name) if name in ROUNDING else value)
    return shown

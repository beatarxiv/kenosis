"""The process that runs submitted code.

`kolmolib.isolation` starts it with the text of this file, `wire.py` and `confinement.py`, and with
nothing else: no path, no environment, no open file but one pipe each way. Before the first line of
a submission reaches it, it has given up files, sockets and child processes for good. Code that
breaks out of every other guard finds here the submission itself, the standard library modules that
it may import, and the values the grader passed to it.

Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import gc
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import io
import marshal
import os
import pickle
import sys
import tracemalloc
import types
from collections.abc import Callable, Iterable, Mapping
from typing import Any, BinaryIO

from kolmolib import confinement
from kolmolib.wire import End, Lost, Op

_NOBODY = 65534

# What the importable modules import only when one of their functions is called, and text codecs.
_IMPORTED_LATE = (
    "contextlib", "copy", "copyreg", "decimal", "functools", "heapq", "inspect", "re", "types",
    "typing", "unicodedata", "warnings", "weakref",
    *(
        f"encodings.{codec}"
        for codec in (
            "ascii", "latin_1", "raw_unicode_escape", "unicode_escape", "utf_16", "utf_16_be",
            "utf_16_le", "utf_32", "utf_32_be", "utf_32_le", "utf_8_sig",
        )
    ),
)


# ----------------------------------------- The Submission
class _Sources(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports modules from text, since there is no file to read them from."""

    def __init__(self, sources: Mapping[str, tuple[bool, str]]) -> None:
        self._sources = sources

    def find_spec(
        self, fullname: str, path: Any = None, target: Any = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname not in self._sources:
            return None
        is_package, _ = self._sources[fullname]
        return importlib.util.spec_from_loader(fullname, self, is_package=is_package)

    def exec_module(self, module: types.ModuleType) -> None:
        _, text = self._sources[module.__name__]
        exec(compile(text, f"<{module.__name__}>", "exec"), module.__dict__)


# ----------------------------------------- Timing and Memory
class Workload:
    """A function to time and to measure, with its own copies of the inputs.

    Whoever calls `run` keeps the clock. Inputs come pickled, so that no two workloads share an
    object and each input still shares inside itself what the original did.
    """

    def __init__(self, function: Callable[[Any], Any]) -> None:
        self._function = function
        self._inputs: dict[int, tuple[list[Any], bytes]] = {}
        self._outputs: dict[int, list[Any]] = {}

    def prepare(self, key: int, pickled: bytes) -> None:
        inputs = pickle.loads(pickled)
        self._inputs[key] = inputs, pickle.dumps(inputs, pickle.HIGHEST_PROTOCOL)

    def run(self, key: int) -> None:
        function = self._function
        self._outputs[key] = [function(x) for x in self._inputs[key][0]]

    def finish(self, key: int) -> tuple[list[Any], list[Any] | None]:
        """The results of a run, and its inputs if it changed them."""
        inputs, before = self._inputs.pop(key)
        changed = pickle.dumps(inputs, pickle.HIGHEST_PROTOCOL) != before
        return self._outputs.pop(key), inputs if changed else None

    def trace_memory(self, on: bool) -> None:
        if on:
            tracemalloc.start()
        else:
            tracemalloc.stop()

    def memory(self, pickled: bytes) -> tuple[int, int]:
        """Bytes at the peak on top of the inputs, and bytes still held when all is let go."""
        function = self._function
        gc.collect()
        before, _ = tracemalloc.get_traced_memory()
        inputs = pickle.loads(pickled)
        with_inputs, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        outputs = [function(x) for x in inputs]
        _, peak = tracemalloc.get_traced_memory()
        del outputs, inputs
        gc.collect()
        after, _ = tracemalloc.get_traced_memory()
        return max(0, peak - with_inputs), max(0, after - before)


def new_function(code: bytes, name: str) -> types.FunctionType:
    """An empty copy of a function of the grader, for `fill_function` to complete."""
    unpacked = marshal.loads(code)
    cells = tuple(types.CellType() for _ in unpacked.co_freevars)
    return types.FunctionType(unpacked, {}, name, None, cells)


def fill_function(
    function: types.FunctionType,
    state: tuple[dict[str, Any], tuple[Any, ...] | None, dict[str, Any] | None, tuple[Any, ...]],
) -> None:
    globals_used, function.__defaults__, function.__kwdefaults__, enclosed = state
    function.__globals__.update(globals_used)
    for cell, value in zip(function.__closure__ or (), enclosed):
        cell.cell_contents = value


# ----------------------------------------- What the Grader Can Ask For
class Session:
    """The grader holds a stand-in for one of these and calls its methods."""

    def __init__(self, end: End) -> None:
        self._end = end

    def confine(self, modules: Iterable[str], absent: str | None) -> None:
        """Load `modules`, then give up everything else. No submitted code may come before this.

        `absent` names a module that must not be here, because it is the reference."""
        for name in (*modules, *_IMPORTED_LATE):
            importlib.import_module(name)
        if absent in sys.modules:
            raise confinement.ConfinementError(f"{absent} is the reference, and it is loaded")
        _give_up_everything()

    def load(self, sources: Mapping[str, tuple[bool, str]], name: str) -> types.ModuleType:
        """Import module `name` from `sources`, which map a name to (is a package, source text)."""
        sys.meta_path[:] = [_Sources(dict(sources))]
        return importlib.import_module(name)

    def workload(self, pickled: bytes) -> Workload:
        """The grader pickles a function of its own, or names one that is already here."""
        return Workload(_Unpickler(pickled, self._end).load())


class _Unpickler(pickle.Unpickler):
    def __init__(self, pickled: bytes, end: End) -> None:
        super().__init__(io.BytesIO(pickled))
        self._end = end

    def persistent_load(self, number: int) -> Any:
        return self._end.lent(number)


def _give_up_everything() -> None:
    import _socket
    import resource

    if os.geteuid() == 0:  # the kernel does not hold root to a limit on processes
        os.setgroups([])
        os.setresgid(_NOBODY, _NOBODY, _NOBODY)
        os.setresuid(_NOBODY, _NOBODY, _NOBODY)
    confinement.end_with_parent()
    confinement.restrict()
    _must_fail("open a file", lambda: os.open(os.devnull, os.O_RDONLY))
    _must_fail("list a folder", lambda: os.listdir("/"))
    _must_fail("open a socket", lambda: _socket.socket(_socket.AF_UNIX))
    confinement.limit()
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, 0))
    _must_fail("open a pipe", os.pipe)
    _must_fail("start a process", _fork)


def _fork() -> None:
    if os.fork() == 0:
        os._exit(0)


def _must_fail(what: str, attempt: Callable[[], object]) -> None:
    """Being told that a limit is set is not enough: see that it holds."""
    try:
        attempt()
    except OSError:
        return
    raise confinement.ConfinementError(f"a confined process could still {what}")


# ----------------------------------------- The Conversation
class _WorkerEnd(End):
    def __init__(self, reader: BinaryIO, writer: BinaryIO) -> None:
        super().__init__(
            reader, writer, first_number=1, passed_back=("__call__", "__iter__", "__next__")
        )

    def serve(self, op: Op, target: Any, *operands: Any) -> Any:
        if op is Op.GET:
            return getattr(target, *operands)
        if op is Op.SET:
            return setattr(target, *operands)
        if op is Op.DELETE:
            return delattr(target, *operands)
        method, args, kwargs = operands
        if method == "__call__":
            return target(*args, **dict(kwargs))
        return getattr(type(target), method)(target, *args, **dict(kwargs))


def main(reader: BinaryIO, writer: BinaryIO) -> None:
    end = _WorkerEnd(reader, writer)
    try:
        end.listen(Session(end))
    except Lost:
        os._exit(0)

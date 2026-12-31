"""Keeps submitted code away from everything private, by running it in a process of its own.

Two processes take part in grading:

- The grader holds the oracle, the reference and the expected answers. It never runs a line of the
  submission. What it hands to an oracle as "the candidate" is a stand-in (see `kolmolib.wire`).
- The other process (see `kolmolib.worker`) runs the submission. It is confined before it receives
  any, and all it ever hears of the grading is the arguments of the calls that the oracle makes.

So the audit in `kolmolib.audit` may miss a trick without giving anything away. A submission that
takes over its own process finds no answers there, cannot open a file or a socket to look for them
or to pass on what it saw, and has no part in how the verdict is reached or reported. It can still
answer the calls it is asked to make, which is all it could do anyway.

For the speed gate the reference gets a process like the submission's, and each workload of the
oracle is sent to the process it calls into. The grader keeps the clock.

What the submission's process does still see: the arguments of every call, and the code and inputs of
the speed workloads. It reports its own memory use.

Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import contextlib
import dis
import functools
import importlib
import io
import json
import marshal
import os
import pathlib
import pickle
import pkgutil
import random
import subprocess
import sys
import tempfile
import time
import types
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, BinaryIO

from kolmolib import confinement, worker
from kolmolib.audit import DUNDER_METHODS, path_to_mod_key
from kolmolib.board import TargetMetadata
from kolmolib.confinement import ConfinementError
from kolmolib.wire import PLAIN_DATA, End, Lost, Op, whereabouts

# Reads the modules named in `_SENT` as text from the pipe, so the process needs no path to them.
_BOOT = """
import json, sys, types
reader, writer = open(int(sys.argv[1]), "rb"), open(int(sys.argv[2]), "wb")
package = sys.modules["kolmolib"] = types.ModuleType("kolmolib")
for name, text in json.loads(reader.readline()):
    module = sys.modules["kolmolib." + name] = types.ModuleType("kolmolib." + name)
    setattr(package, name, module)
    exec(compile(text, f"<kolmolib.{name}>", "exec"), module.__dict__)
module.main(reader, writer)
"""
_SENT = ("confinement", "wire", "worker")
_PACKAGE = "_kolmolib_cand"


# ----------------------------------------- What a Process Loads
@dataclass(frozen=True)
class Code:
    """A library to load in a process of its own."""

    name: str
    imports: tuple[str, ...]  # standard library modules that it needs
    sources: Mapping[str, tuple[bool, str]] = field(default_factory=dict)  # (is a package, text)
    absent: str | None = None  # a module that must not be in the process


def submission(files: Mapping[str, str], meta: TargetMetadata) -> Code:
    return Code(_PACKAGE, meta.allowed_imports, _modules(files, meta), absent=meta.oracle_module)


def reference(files: Mapping[str, str], meta: TargetMetadata) -> Code:
    """`files` is the local reference, and empty when the reference is a standard library module."""
    if meta.oracle_module:
        return Code(meta.oracle_module, (*meta.allowed_imports, meta.oracle_module))
    return Code(_PACKAGE, meta.allowed_imports, _modules(files, meta))


def _modules(files: Mapping[str, str], meta: TargetMetadata) -> dict[str, tuple[bool, str]]:
    if meta.layout == "module":
        [text] = files.values()
        return {_PACKAGE: (False, text)}
    modules: dict[str, tuple[bool, str]] = {}
    for path, text in files.items():
        key, is_package = path_to_mod_key(path)
        modules[f"{_PACKAGE}.{key}".rstrip(".")] = is_package, text
    if meta.layout == "family":
        basis, _ = path_to_mod_key(meta.basis_file)
        modules[basis] = modules.pop(f"{_PACKAGE}.{basis}")
        members = [path_to_mod_key(path)[0] for path in meta.member_modules]
        modules[_PACKAGE] = True, "\n".join((
            f"import {basis}",
            f"from {_PACKAGE} import {', '.join(members)}",
            f"members = dict({', '.join(f'{name}={name}' for name in members)})",
            f"modules = dict({basis}={basis}, **members)",
        ))
    return modules


# ----------------------------------------- The Process
@dataclass(frozen=True)
class _Running:
    session: Any  # stands in for a `worker.Session`
    clock: Callable[[], float]


_running: dict[End, _Running] = {}


@contextlib.contextmanager
def loaded(code: Code) -> Iterator[Any]:
    """The library as a module whose code runs elsewhere.

    Raises `ConfinementError` if the process cannot be confined, before it has received any of the
    library. Raises `Lost` at the end if the process died or broke the rules of the conversation,
    whatever the oracle made of that.
    """
    process, end = _start()
    try:
        try:
            end.begin([(name, _text_of(name)) for name in _SENT])
            _, session = end.receive()
            session.confine(code.imports, code.absent)
        except Exception as error:  # noqa: BLE001 - the other end has classes of its own
            raise ConfinementError(f"cannot confine a process: {error}") from None
        _running[end] = _Running(session, _processor_time_of(process.pid))
        yield session.load(dict(code.sources), code.name)
        if end.lost:
            raise Lost("the submission's process did not last until the end")
    finally:
        _running.pop(end, None)
        process.kill()
        process.wait()
        end.close()


def grader_environment() -> dict[str, str]:
    """The environment for a grader. It fixes a hash seed, which the other process then shares:
    two processes iterate over equal sets of strings in the same order only if they hash alike."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    if not env.get("PYTHONHASHSEED", "").isdecimal():
        env["PYTHONHASHSEED"] = str(random.randrange(1, 1 << 32))
    return env


def stay_on_one_processor() -> None:
    """Keep this process, and every process it starts from now on, on the processor it is using.

    The two sides of a speed test take turns. On one processor they also share whatever slows it
    down, such as a busy neighbour on the same core, as they would inside a single process.
    """
    _, _, fields = pathlib.Path("/proc/self/stat").read_text().rpartition(")")
    os.sched_setaffinity(0, {int(fields.split()[36])})  # `processor` in proc_pid_stat(5)


def _start() -> tuple[subprocess.Popen[bytes], _GraderEnd]:
    env = {name: os.environ[name] for name in ("LD_LIBRARY_PATH", "PYTHONHASHSEED") if name in os.environ}
    its_reader, writer = os.pipe()
    reader, its_writer = os.pipe()
    try:
        process = subprocess.Popen(
            [sys.executable, "-S", "-s", "-B", "-c", _BOOT, str(its_reader), str(its_writer)],
            env={**env, "PYTHONSAFEPATH": "1"}, cwd="/", pass_fds=(its_reader, its_writer),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    finally:
        os.close(its_reader)
        os.close(its_writer)
    return process, _GraderEnd(open(reader, "rb"), open(writer, "wb"))


def _processor_time_of(pid: int) -> Callable[[], float]:
    return functools.partial(time.clock_gettime, ~pid << 3 | 2)  # see clock_getcpuclockid(3)


def _text_of(module: str) -> str:
    source = pkgutil.get_data("kolmolib", f"{module}.py")  # also reads from `score.pyz`
    if source is None:
        raise FileNotFoundError(f"kolmolib/{module}.py")
    return source.decode("utf-8")


class _GraderEnd(End):
    """The grader's end. The other process may call what an oracle passed to it, and nothing more."""

    def __init__(self, reader: BinaryIO, writer: BinaryIO) -> None:
        super().__init__(
            reader, writer, first_number=2,
            passed_back=DUNDER_METHODS - {"__init__", "__init_subclass__", "__new__"},
        )

    def begin(self, sources: list[tuple[str, str]]) -> None:
        self._writer.write(json.dumps(sources).encode("ascii") + b"\n")
        self._writer.flush()

    def close(self) -> None:
        self.lost = True
        with contextlib.suppress(OSError):
            self._writer.close()
        self._reader.close()

    def check_lendable(self, value: Any) -> None:
        if isinstance(value, PLAIN_DATA):  # a named tuple, say: only its data crosses
            return
        if isinstance(value, type) or not (callable(value) or isinstance(value, Iterator)):
            raise TypeError(f"the grader does not lend a {type(value).__name__} to a submission")

    def serve(self, op: Op, target: Any, *operands: Any) -> Any:
        if op is Op.CALL and not isinstance(target, type):
            method, args, kwargs = operands
            if method == "__call__" and callable(target):
                return target(*args, **dict(kwargs))
            if method == "__iter__" and isinstance(target, Iterator):
                return target
            if method == "__next__" and isinstance(target, Iterator):
                return next(target)
            if method == "send" and isinstance(target, types.GeneratorType):
                return target.send(*args)
        raise AttributeError("the grader lets a submission call this and nothing else")


# ----------------------------------------- Workloads
def workload(function: Callable[[Any], Any]) -> tuple[worker.Workload, Callable[[], float]]:
    """`function` ready to run in the process that it calls into, or here if there is none, and a
    clock for that process.

    The clock shows the processor time that the process has used. Waiting for a message, or for a
    processor on a busy machine, does not count. The kernel keeps it, out of a submission's reach.
    """
    if not _running:
        return worker.Workload(function), time.process_time
    buffer = io.BytesIO()
    pickler = _WorkloadPickler(buffer)
    pickler.dump(function)
    if len(pickler.ends) != 1:
        raise ValueError(f"a workload calls into {len(pickler.ends)} processes, and it must be one")
    place = _running[pickler.ends.pop()]
    return place.session.workload(buffer.getvalue()), place.clock


class _WorkloadPickler(pickle.Pickler):
    """Pickles a function of the oracle in full, with only the globals that it uses."""

    def __init__(self, file: BinaryIO) -> None:
        super().__init__(file, pickle.HIGHEST_PROTOCOL)
        self.ends: set[End] = set()

    def persistent_id(self, value: Any) -> int | None:
        place = whereabouts(value)
        if place is None:
            return None
        end, number = place
        self.ends.add(end)
        return number

    def reducer_override(self, value: Any) -> Any:
        if isinstance(value, types.ModuleType):
            return importlib.import_module, (value.__name__,)
        if not isinstance(value, types.FunctionType) or _is_there_already(value):
            return NotImplemented
        code = _without_path(value.__code__)
        known = value.__globals__
        used = {name: known[name] for name in _globals_used(code) if name in known}
        enclosed = tuple(cell.cell_contents for cell in value.__closure__ or ())
        state = used, value.__defaults__, value.__kwdefaults__, enclosed
        made_from = marshal.dumps(code), value.__name__
        return worker.new_function, made_from, state, None, None, worker.fill_function


def _is_there_already(function: types.FunctionType) -> bool:
    top = (function.__module__ or "").partition(".")[0]
    return top in sys.stdlib_module_names or function.__module__ == worker.__name__


def _globals_used(code: types.CodeType) -> Iterator[str]:
    for instruction in dis.get_instructions(code):
        if instruction.opname in ("LOAD_GLOBAL", "LOAD_NAME"):
            yield instruction.argval
    for inner in code.co_consts:
        if isinstance(inner, types.CodeType):
            yield from _globals_used(inner)


def _without_path(code: types.CodeType) -> types.CodeType:
    return code.replace(
        co_filename="<workload>",
        co_consts=tuple(
            _without_path(value) if isinstance(value, types.CodeType) else value
            for value in code.co_consts
        ),
    )


# ----------------------------------------- Test Runs
# pytest loads a submission into its own process, so nothing learned there can be more than a count of
# public tests. All that has to be kept from that process is what is private.
_SYSTEM_FILES = (
    "/usr", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/localtime", "/dev/null", "/dev/urandom",
)
_VARIABLES_PASSED_ON = (
    "LANG", "LC_ALL", "LC_CTYPE", "LD_LIBRARY_PATH", "PATH", "PYTHONHASHSEED", "TZ",
)
_TEST_FILE_BYTES = 16 << 20


def run_pytest(
    tests: pathlib.Path,
    *options: str,
    submission: pathlib.Path,
    lib_dir: pathlib.Path,
    meta: TargetMetadata,
    variables: Mapping[str, str],
    plugin: tuple[str, str] | None = None,
    timeout_s: float,
) -> subprocess.CompletedProcess[str]:
    """Run `tests`, a file or folder, for the library at `lib_dir` against `submission`.

    `variables` are added to the environment. `plugin` is the name and text of a pytest plugin, which
    may import this package. If the repository holds private files, the process can read Python, the
    library and the submission and nothing else, can write only to a scratch folder and can open no
    socket. Even in a public checkout, keep credentials, local plugins and test filters out.

    Its memory, processor time and file size are limited everywhere. Its output goes to a file, so
    that this limits the output too. `stdout` has all of it, also what went to stderr.
    """
    package = pathlib.Path(__file__).resolve().parent  # inside `score.pyz` when run from there
    own_tests = tests if tests.is_dir() else tests.parent
    env = {name: os.environ[name] for name in _VARIABLES_PASSED_ON if name in os.environ}
    with tempfile.TemporaryDirectory(
        prefix="kolmo_pytest_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None,
        ignore_cleanup_errors=True,
    ) as folder:
        scratch = pathlib.Path(folder)
        config, importable = scratch / "pytest.ini", scratch / "importable"
        config.write_text("[pytest]\n", encoding="utf-8")
        importable.mkdir()
        python_path = [str(importable), str(package.parent)]
        if plugin is not None:
            name, plugin_source = plugin
            (importable / f"{name}.py").write_text(plugin_source, encoding="utf-8")
            options = "-p", name, *options
        confine: Callable[[], None] = lambda: None
        if any(_private(lib_dir).glob("*/oracle.py")):
            confinement.check_available()
            if package.is_dir():  # Python skips a folder on its path that it cannot list
                (importable / package.name).symlink_to(package)
            else:
                package = package.parent
            readable = _readable(lib_dir, own_tests, submission, package)
            confine = functools.partial(confinement.restrict, readable, (str(scratch), os.devnull))
        # Every library's `conftest.py` reads the first of these. The others are older names for it.
        for name in filter(None, ("KOLMOLIB_CANDIDATE_DIR", meta.public_test_env_var, "GRAPH_PKG_DIR")):
            env[name] = str(submission.resolve())
        env |= {
            "HOME": str(scratch), "TMPDIR": str(scratch), "PYTHONDONTWRITEBYTECODE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONPATH": os.pathsep.join(python_path), **variables,
        }
        command = [
            sys.executable, "-m", "pytest", "-q", "--tb=short", "-c", str(config),
            "-o", f"cache_dir={scratch / 'cache'}", f"--rootdir={own_tests}",
            f"--confcutdir={own_tests}", *options, str(tests),
        ]

        def prepare() -> None:
            confine()
            confinement.limit(_TEST_FILE_BYTES)

        with open(scratch / "output", "w+b") as output:

            def text() -> str:
                output.seek(0)
                return output.read().decode("utf-8", "replace")

            try:
                status = subprocess.run(
                    command, env=env, cwd=scratch, preexec_fn=prepare, stdin=subprocess.DEVNULL,
                    stdout=output, stderr=subprocess.STDOUT, timeout=timeout_s,
                ).returncode
            except subprocess.TimeoutExpired:
                raise subprocess.TimeoutExpired(command, timeout_s, text()) from None
            return subprocess.CompletedProcess(command, status, text(), "")


def confine_this_process(lib_dir: pathlib.Path, *paths: pathlib.Path) -> None:
    """From now on this process can read Python, the library and `paths`, can write nothing, and is
    limited in memory and processor time."""
    confinement.restrict(_readable(lib_dir, *paths))
    confinement.limit()


def _private(lib_dir: pathlib.Path) -> pathlib.Path:
    return lib_dir.resolve().parent.parent / "heldout"


def _readable(lib_dir: pathlib.Path, *paths: pathlib.Path) -> list[str]:
    """Python, the library and `paths`, with links resolved. The private files must not be in there."""
    packages = (path for path in sys.path if path.endswith(("site-packages", "dist-packages")))
    python = map(pathlib.Path, (*_SYSTEM_FILES, sys.prefix, sys.base_prefix, *packages))
    readable = [path.resolve() for path in (*python, lib_dir, *paths)]
    for private in (_private(lib_dir), *_private(lib_dir).iterdir()):
        for path in readable:
            if private.resolve().is_relative_to(path):
                raise ConfinementError(f"submitted code needs to read {path}, which holds {private}")
    return [str(path) for path in readable]

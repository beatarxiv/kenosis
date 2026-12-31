"""Library orchestration: exact erased-text read-only staging, grading in processes that keep a
submission apart from the oracle (see `kolmolib.isolation`), public/preview vs verified gating,
frozen-base conditional transfer evaluation, helper ablation, status, and library posing.

Two older guards run inside a process that a submission shares with other code: an audit hook with an
import blocker, in public tests, and the same with scrubbed `sys.modules`, in transfer grading.

Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import builtins
import contextlib
import importlib
import importlib.abc
import importlib.util
import inspect
import json
import math
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import types
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple, NoReturn

from kolmolib import confinement, isolation
from kolmolib.audit import LISTED_NAMES
from kolmolib.confinement import ConfinementError
from kolmolib.scorer import (
    ConditionalExtensionReport,
    ablate_helpers,
    PreparedSource,
    prepare_source,
    audit_entry,
    find_redundancies_multi,
    prepare_extension,
    score_family_extension,
)

from kolmolib.bench import (
    run_mutation_blast_radius,
    skipped_mutation_report,
    thresholds_from_metadata,
)
from kolmolib.board import (
    CandidateRecord,
    OneLine,
    PathSegment,
    SourceFile,
    TargetMetadata,
    UnsafeText,
    Verdict,
    append_history_and_rebuild,
    compute_dir_commitment,
    compute_files_sha256,
    load_metadata,
    load_status,
    sanitize_oracle_summary,
    sanitize_speed_mem,
    save_metadata,
    scrub_local_paths,
    utc_now_iso,
)
_UNCONDITIONAL_BLOCKED_PREFIXES: frozenset[str] = frozenset({
    "heldout",
    "kolmolib",
})

_DANGEROUS_MODULES: frozenset[str] = frozenset({
    "subprocess",
    "socket",
    "ctypes",
    "_ctypes",
    "cffi",
    "os",
    "posix",
    "nt",
    "shutil",
    "importlib",
    "runpy",
    "code",
    "codeop",
    "marshal",
    "pickle",
    "_pickle",
    "shelve",
    "zlib",
    "bz2",
    "lzma",
    "gzip",
    "zipfile",
    "tarfile",
    "base64",
    "binascii",
    "urllib",
    "http",
    "ftplib",
    "smtplib",
    "ssl",
    "multiprocessing",
    "pty",
    "fcntl",
    "resource",
    "signal",
    "webbrowser",
    "gc",
    "inspect",
    "dis",
    "ast",
    "builtins",
    "pathlib",
    "tempfile",
})

_DANGEROUS_AUDIT_PREFIXES: tuple[str, ...] = (
    "subprocess.",
    "socket.",
    "ctypes.",
    "shutil.",
    "webbrowser.",
    "urllib.",
    "http.",
    "ftplib.",
    "smtplib.",
)

_BLOCKED_OS_AUDIT_EVENTS: frozenset[str] = frozenset({
    "os.system",
    "os.popen",
    "os.remove",
    "os.unlink",
    "os.rmdir",
    "os.mkdir",
    "os.rename",
    "os.replace",
    "os.putenv",
    "os.unsetenv",
    "os.chmod",
    "os.chown",
    "os.link",
    "os.symlink",
    "os.truncate",
    "os.exec",
    "os.spawn",
    "os.fork",
    "os.forkpty",
    "os.kill",
    "os.killpg",
    "os.chdir",
    "os.chroot",
    "os.startfile",
})

_BLOCKED_INTROSPECTION_AUDIT_EVENTS: frozenset[str] = frozenset({
    "sys._current_frames",
    "sys.settrace",
    "sys.setprofile",
    "sys.addaudithook",
    "gc.get_objects",
    "gc.get_referrers",
    "gc.get_referents",
})

_RESTRICTED_BUILTINS_REMOVE: frozenset[str] = frozenset({
    "exec",
    "eval",
    "compile",
    "open",
    "input",
    "breakpoint",
    "help",
})


def _shm_base() -> pathlib.Path:
    return (
        pathlib.Path("/dev/shm")
        if pathlib.Path("/dev/shm").is_dir()
        else pathlib.Path(tempfile.gettempdir())
    )


def _stdlib_prefixes() -> tuple[str, ...]:
    paths: list[str] = []
    for attr in ("base_prefix", "prefix", "base_exec_prefix", "exec_prefix"):
        val = getattr(sys, attr, None)
        if val:
            paths.append(str(pathlib.Path(val).resolve()))
    os_file = getattr(os, "__file__", None)
    if os_file:
        paths.append(str(pathlib.Path(os_file).resolve().parent))
    return tuple(dict.fromkeys(paths))


class _SandboxImportBlocker(importlib.abc.MetaPathFinder):
    """`sys.meta_path` import-boundary guard active for frames inside the staged candidate."""

    def __init__(
        self,
        stage_prefixes: tuple[str, ...],
        allowed_top: frozenset[str],
        unconditional_blocked: frozenset[str],
        transitive_blocked: frozenset[str],
        candidate_pkg_names: frozenset[str],
        extra_cand_filenames: frozenset[str] = frozenset(),
    ) -> None:
        self._stage_prefixes = stage_prefixes
        self._allowed_top = allowed_top
        self._unconditional_blocked = unconditional_blocked
        self._transitive_blocked = transitive_blocked
        self._candidate_pkg_names = candidate_pkg_names
        self._extra_cand_filenames = extra_cand_filenames

    def _classify_stack(self) -> tuple[bool, bool]:
        """Return `(immediate_is_cand, any_is_cand)` by inspecting Python frames."""
        frame: types.FrameType | None = sys._getframe(1)
        immediate_cand = False
        any_cand = False
        seen_non_internal = False
        this_file = __file__
        while frame is not None:
            fn = frame.f_code.co_filename
            is_internal = (
                fn == this_file
                or fn.startswith("<frozen importlib")
                or fn.startswith("<frozen ")
            )
            is_cand = (fn in self._extra_cand_filenames) or any(
                fn.startswith(p) for p in self._stage_prefixes
            )
            if is_cand:
                any_cand = True
                if not seen_non_internal:
                    immediate_cand = True
                    seen_non_internal = True
            elif not is_internal and not seen_non_internal:
                seen_non_internal = True
            frame = frame.f_back
        return immediate_cand, any_cand

    def _is_candidate_submod(self, fullname: str) -> bool:
        for pkg in self._candidate_pkg_names:
            if fullname == pkg or fullname.startswith(pkg + "."):
                return True
        return False

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        immediate_cand, any_cand = self._classify_stack()
        if not any_cand:
            return None
        top = fullname.split(".")[0]
        if top in self._unconditional_blocked or fullname in self._unconditional_blocked:
            raise PermissionError(f"Sandbox blocked forbidden import {fullname!r}")
        if immediate_cand:
            if top in self._allowed_top or self._is_candidate_submod(fullname):
                return None
            raise PermissionError(f"Sandbox blocked disallowed candidate import {fullname!r}")
        if top in self._transitive_blocked:
            raise PermissionError(f"Sandbox blocked transitive forbidden import {fullname!r}")
        return None


def install_candidate_sandbox(
    stage_dirs: list[pathlib.Path] | pathlib.Path,
    *,
    allowed_imports: set[str] | frozenset[str],
    oracle_module: str | None = None,
    candidate_pkg_names: set[str] | frozenset[str] = frozenset(),
    extra_cand_filenames: set[str] | frozenset[str] = frozenset(),
) -> None:
    """Install permanent PEP 578 `sys.addaudithook` + `sys.meta_path` guard for candidate dirs.

    NOTE: Only invoke inside isolated child grading subprocesses (audit hooks are permanent).
    """
    dirs = [stage_dirs] if isinstance(stage_dirs, pathlib.Path) else list(stage_dirs)
    stage_prefixes = tuple(str(d.resolve()) + os.sep for d in dirs)
    stdlib_prefs = _stdlib_prefixes()

    listed_top = {module.partition(".")[0] for module in LISTED_NAMES}
    allowed_top = frozenset(
        {m for m in allowed_imports if m in listed_top or m not in sys.stdlib_module_names}
        | {"__future__"}
    )
    uncond_set = set(_UNCONDITIONAL_BLOCKED_PREFIXES)
    if oracle_module:
        uncond_set.add(oracle_module.split(".")[0])
        uncond_set.add(oracle_module)
    unconditional_blocked = frozenset(uncond_set)
    transitive_blocked = frozenset((_DANGEROUS_MODULES - allowed_top) | unconditional_blocked)
    cand_pkgs = frozenset(candidate_pkg_names)
    extra_fns = frozenset(extra_cand_filenames)

    # 1. Prepend strict import-boundary MetaPathFinder
    blocker = _SandboxImportBlocker(
        stage_prefixes=stage_prefixes,
        allowed_top=allowed_top,
        unconditional_blocked=unconditional_blocked,
        transitive_blocked=transitive_blocked,
        candidate_pkg_names=cand_pkgs,
        extra_cand_filenames=extra_fns,
    )
    sys.meta_path.insert(0, blocker)

    # 2. Install permanent irremovable PEP 578 audit hook
    in_hook = False

    def _is_cand_file(fn: str) -> bool:
        return (fn in extra_fns) or any(fn.startswith(p) for p in stage_prefixes)

    def _is_cand_pkg(mod_name: str) -> bool:
        for pkg in cand_pkgs:
            if mod_name == pkg or mod_name.startswith(pkg + "."):
                return True
        return False

    def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
        nonlocal in_hook
        if in_hook:
            return
        in_hook = True
        try:
            # Fast-path ignore events unrelated to sandbox boundaries
            if not (
                event in (
                    "import",
                    "compile",
                    "exec",
                    "code.__new__",
                    "open",
                    "sys._getframe",
                    "os.listdir",
                    "os.scandir",
                )
                or event in _BLOCKED_OS_AUDIT_EVENTS
                or event in _BLOCKED_INTROSPECTION_AUDIT_EVENTS
                or event.startswith(_DANGEROUS_AUDIT_PREFIXES)
            ):
                return

            frame: types.FrameType | None = sys._getframe(1)
            immediate_fn = frame.f_code.co_filename if frame is not None else ""
            immediate_cand = _is_cand_file(immediate_fn)
            any_cand = immediate_cand
            cur = frame.f_back if frame is not None else None
            while cur is not None and not any_cand:
                if _is_cand_file(cur.f_code.co_filename):
                    any_cand = True
                    break
                cur = cur.f_back

            if not any_cand:
                return

            def _is_trusted_exec_caller(fn: str) -> bool:
                return (
                    fn.startswith("<frozen importlib")
                    or fn.endswith("/collections/__init__.py")
                    or fn.endswith("\\collections\\__init__.py")
                )

            # Block dynamic code compilation/execution anywhere while candidate is on stack
            # (allows ONLY importlib module loading and stdlib collections.namedtuple)
            if event in ("compile", "exec", "code.__new__"):
                if not _is_trusted_exec_caller(immediate_fn):
                    raise PermissionError(f"Sandbox blocked dynamic {event} in candidate code")
                return

            # Block frame inspection anywhere while candidate is on stack
            # (allows ONLY importlib, stdlib collections.namedtuple, and our own sandbox blocker)
            if event == "sys._getframe":
                if not (_is_trusted_exec_caller(immediate_fn) or immediate_fn == __file__):
                    raise PermissionError("Sandbox blocked sys._getframe in candidate code")
                return

            # Block introspection / GC object graph walks anywhere while candidate is on stack
            if event in _BLOCKED_INTROSPECTION_AUDIT_EVENTS:
                raise PermissionError(f"Sandbox blocked {event} during candidate execution")

            # Block OS process/filesystem mutation, network, ctypes, subprocess
            if event in _BLOCKED_OS_AUDIT_EVENTS or event.startswith(_DANGEROUS_AUDIT_PREFIXES):
                raise PermissionError(f"Sandbox blocked {event} during candidate execution")

            if event in ("os.listdir", "os.scandir"):
                if not immediate_fn.startswith("<frozen importlib"):
                    raise PermissionError(f"Sandbox blocked {event} during candidate execution")
                return

            if event == "open":
                if immediate_cand:
                    raise PermissionError("Sandbox blocked open() in candidate code")
                mode_arg = str(args[1]) if len(args) > 1 and args[1] is not None else "r"
                if any(ch in mode_arg for ch in ("w", "a", "x", "+")):
                    raise PermissionError("Sandbox blocked file write during candidate execution")
                path_arg = args[0] if args else None
                if isinstance(path_arg, (str, bytes, os.PathLike)):
                    p_str = os.fsdecode(path_arg)
                    resolved_p = str(pathlib.Path(p_str).resolve()) if p_str else ""
                    if not (
                        any(resolved_p.startswith(sp) for sp in stage_prefixes)
                        or any(resolved_p.startswith(stdp) for stdp in stdlib_prefs)
                    ):
                        raise PermissionError(f"Sandbox blocked file read outside stdlib/stage: {p_str!r}")
                return

            if event == "import":
                mod_name = str(args[0]) if args and args[0] is not None else ""
                if not mod_name:
                    return
                top = mod_name.split(".")[0]
                if top in unconditional_blocked or mod_name in unconditional_blocked:
                    raise PermissionError(f"Sandbox blocked forbidden import {mod_name!r}")
                if immediate_cand:
                    if not (top in allowed_top or _is_cand_pkg(mod_name)):
                        raise PermissionError(f"Sandbox blocked disallowed candidate import {mod_name!r}")
                elif top in transitive_blocked:
                    raise PermissionError(f"Sandbox blocked transitive forbidden import {mod_name!r}")
        finally:
            in_hook = False

    sys.addaudithook(_audit_hook)


def _make_restricted_builtins() -> dict[str, Any]:
    """Return a copy of builtins stripped of `exec`/`eval`/`compile`/`open`/`input`/`breakpoint`."""
    raw = builtins.__dict__
    return {k: v for k, v in raw.items() if k not in _RESTRICTED_BUILTINS_REMOVE}


def _scrub_sys_modules_for_candidate(
    *,
    oracle_module: str | None = None,
    extra_prefixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Remove reference/oracle/kolmolib modules from `sys.modules` so `collections._sys.modules`
    cannot reach them; returns removed entries for trusted restoration if needed."""
    prefixes = ["_kolmolib_heldout_oracle", "_kolmolib_ref", "heldout"]
    if oracle_module:
        prefixes.append(oracle_module)
    prefixes.extend(extra_prefixes)

    removed: dict[str, Any] = {}
    for key in list(sys.modules):
        if any(key == p or key.startswith(p + ".") for p in prefixes):
            removed[key] = sys.modules.pop(key)
    return removed


# ----------------------------------------- Read-Only Erased Staging Snapshot
def _chmod_tree_readonly(root: pathlib.Path) -> None:
    """Lock down staged files (`0o444`) and directories (`0o555`) read-only."""
    dirs: list[pathlib.Path] = []
    for p in root.rglob("*"):
        if p.is_dir():
            dirs.append(p)
        else:
            os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    for d in sorted(dirs, key=lambda x: len(x.parts), reverse=True):
        os.chmod(d, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    os.chmod(root, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)


def _rmtree_readonly(root: pathlib.Path) -> None:
    if not root.exists():
        return
    try:
        os.chmod(root, 0o700)
    except OSError:
        pass
    for dirpath, dirnames, filenames in os.walk(root):
        dp = pathlib.Path(dirpath)
        try:
            os.chmod(dp, 0o700)
        except OSError:
            pass
        for dn in dirnames:
            try:
                os.chmod(dp / dn, 0o700)
            except OSError:
                pass
        for fn in filenames:
            try:
                os.chmod(dp / fn, 0o600)
            except OSError:
                pass
    shutil.rmtree(root, ignore_errors=True)


@contextlib.contextmanager
def materialize_erased_stage(
    erased_files: dict[str, str],
) -> Iterator[pathlib.Path]:
    """Materialize ONE read-only `/dev/shm` snapshot containing ONLY the exact erased `.py` files."""
    stage_dir = pathlib.Path(tempfile.mkdtemp(prefix="kolmo_stage_", dir=str(_shm_base())))
    try:
        for rel, src in sorted(erased_files.items()):
            rel_path = pathlib.PurePosixPath(rel)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise ValueError(f"Unsafe relative path in candidate manifest: {rel!r}")
            dst = stage_dir / pathlib.Path(*rel_path.parts)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(src, encoding="utf-8")
        _chmod_tree_readonly(stage_dir)
        yield stage_dir
    finally:
        _rmtree_readonly(stage_dir)


def _read_stage(stage_dir: pathlib.Path) -> dict[str, str]:
    """What `materialize_erased_stage` wrote."""
    return {
        path.relative_to(stage_dir).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(stage_dir.rglob("*.py"))
    }


# ----------------------------------------- Repo Root & Path Discovery
def find_repo_root(
    hint: pathlib.Path | str | None = None,
    *,
    lib_id: PathSegment | None = None,
    candidate_hint: pathlib.Path | str | None = None,
) -> pathlib.Path:
    """Locate the kolmolib workspace root containing `libraries/` (works in zipapp `score.pyz` too)."""
    if hint is not None:
        return pathlib.Path(hint).resolve()

    def _matches(base: pathlib.Path) -> bool:
        libs = base / "libraries"
        if not libs.is_dir():
            return False
        if lib_id is not None:
            return (libs / lib_id / "metadata.json").is_file() or (libs / lib_id).is_dir()
        return True

    if candidate_hint is not None:
        p = pathlib.Path(candidate_hint).resolve()
        for anc in (p, *p.parents):
            if _matches(anc):
                return anc

    cwd = pathlib.Path.cwd().resolve()
    for anc in (cwd, *cwd.parents):
        if _matches(anc):
            return anc

    pkg_file = pathlib.Path(__file__).resolve()
    for anc in pkg_file.parents:
        if _matches(anc):
            return anc

    return cwd


@dataclass(frozen=True)
class Entry:
    """An entry on disk. It goes by the name of its folder, or of its file without `.py`."""

    name: PathSegment
    path: pathlib.Path


def find_entry(
    lib_dir: pathlib.Path, given: pathlib.Path | str, *, archive_first: bool = False
) -> Entry:
    """The entry that `given` stands for: a path, or a name in the library's archive."""
    places = [pathlib.Path(given)]
    with contextlib.suppress(UnsafeText):  # then it can only be a path
        places.append(lib_dir / "archive" / PathSegment(str(given)))
    for path in reversed(places) if archive_first else places:
        if path.exists() or path.is_symlink():
            full = pathlib.Path(os.path.abspath(path))  # `.` has no name of its own
            return Entry(PathSegment(full.stem if path.is_file() else full.name), path)
    raise FileNotFoundError(
        f"Cannot find entry {str(given)!r}. Give its path or a name under libraries/{lib_dir.name}/archive/."
    )


# ----------------------------------------- Dynamic Module / Package Loading
def _clear_synthetic_module(name: str) -> None:
    for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
        del sys.modules[key]


def _load_single_file_module(
    mod_name: str,
    mod_file: pathlib.Path,
    *,
    restrict_builtins: bool = False,
) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {mod_file}")
    mod = importlib.util.module_from_spec(spec)
    if restrict_builtins:
        mod.__dict__["__builtins__"] = _make_restricted_builtins()
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_candidate(
    cand_path: pathlib.Path | str,
    meta: TargetMetadata,
    *,
    synthetic_name: str = "_kolmolib_cand",
    restrict_builtins: bool = False,
) -> types.ModuleType:
    """Dynamically load a `"package"` (directory), `"family"` (shared-basis dir), or `"module"` candidate."""
    p = pathlib.Path(cand_path).resolve()
    _clear_synthetic_module(synthetic_name)

    if meta.layout == "family":
        if not p.is_dir():
            raise FileNotFoundError(f"Expected family directory for {meta.library_id}, got {p}")
        basis_path = p / meta.basis_file
        if not basis_path.is_file():
            raise FileNotFoundError(f"Missing basis file {meta.basis_file!r} in family candidate {p}")
        basis_stem = pathlib.Path(meta.basis_file).stem
        member_files: list[str] = list(meta.member_modules)
        if not member_files:
            member_files = sorted(
                f.name for f in p.glob("*.py")
                if f.name != meta.basis_file and f.name != "__init__.py"
            )
        for mf in member_files:
            if not (p / mf).is_file():
                raise FileNotFoundError(f"Missing member module {mf!r} in family candidate {p}")

        keep_basis_global = synthetic_name == "_kolmolib_cand"
        prev_basis_mod = sys.modules.pop(basis_stem, None)
        try:
            ns_mod = types.ModuleType(synthetic_name)
            ns_mod.__file__ = str(basis_path)
            ns_mod.__path__ = [str(p)]  # type: ignore[attr-defined]
            ns_mod._kolmolib_family_dir = p  # type: ignore[attr-defined]
            ns_mod._basis_file = meta.basis_file  # type: ignore[attr-defined]
            ns_mod._member_modules = tuple(member_files)  # type: ignore[attr-defined]
            sys.modules[synthetic_name] = ns_mod

            basis_mod = _load_single_file_module(
                basis_stem,
                basis_path,
                restrict_builtins=restrict_builtins,
            )
            setattr(ns_mod, basis_stem, basis_mod)

            members_dict: dict[str, types.ModuleType] = {}
            modules_dict: dict[str, types.ModuleType] = {basis_stem: basis_mod}
            for mf in member_files:
                m_stem = pathlib.Path(mf).stem
                m_mod = _load_single_file_module(
                    f"{synthetic_name}.{m_stem}",
                    p / mf,
                    restrict_builtins=restrict_builtins,
                )
                setattr(ns_mod, m_stem, m_mod)
                members_dict[m_stem] = m_mod
                modules_dict[m_stem] = m_mod

            ns_mod.members = members_dict  # type: ignore[attr-defined]
            ns_mod.modules = modules_dict  # type: ignore[attr-defined]
            return ns_mod
        finally:
            if not keep_basis_global:
                sys.modules.pop(basis_stem, None)
                if prev_basis_mod is not None:
                    sys.modules[basis_stem] = prev_basis_mod

    if meta.layout == "package":
        if not p.is_dir():
            raise FileNotFoundError(f"Expected package directory for {meta.library_id}, got {p}")
        init_file = p / "__init__.py"
        if not init_file.is_file():
            raise FileNotFoundError(f"Missing __init__.py in package candidate {p}")
        spec = importlib.util.spec_from_file_location(
            synthetic_name,
            str(init_file),
            submodule_search_locations=[str(p)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot create package spec for {p}")
        mod = importlib.util.module_from_spec(spec)
        if restrict_builtins:
            mod.__dict__["__builtins__"] = _make_restricted_builtins()
        sys.modules[synthetic_name] = mod
        spec.loader.exec_module(mod)
        return mod

    # "module" layout
    if p.is_file():
        mod_file = p
    elif p.is_dir():
        if meta.entry_module and (p / meta.entry_module).is_file():
            mod_file = p / meta.entry_module
        else:
            py_files = sorted(f for f in p.glob("*.py") if f.name != "__init__.py")
            if len(py_files) == 1:
                mod_file = py_files[0]
            else:
                raise FileNotFoundError(
                    f"Cannot uniquely locate module entry file in {p} (entry_module={meta.entry_module!r})"
                )
    else:
        raise FileNotFoundError(f"Candidate path not found: {p}")

    return _load_single_file_module(
        synthetic_name, mod_file, restrict_builtins=restrict_builtins
    )


def load_reference(
    lib_dir: pathlib.Path,
    meta: TargetMetadata,
    *,
    synthetic_name: str = "_kolmolib_ref",
) -> types.ModuleType:
    """Load the library's reference implementation (`local_reference` or `stdlib`)."""
    if meta.oracle_kind == "stdlib":
        if not meta.oracle_module:
            raise ValueError(f"stdlib library {meta.library_id} is missing oracle_module in metadata.json")
        return importlib.import_module(meta.oracle_module)
    ref_dir = lib_dir / "reference"
    if not ref_dir.exists():
        raise FileNotFoundError(f"Missing local reference directory: {ref_dir}")
    return load_candidate(ref_dir, meta, synthetic_name=synthetic_name)


def load_oracle_module(repo_root: pathlib.Path, lib_id: PathSegment) -> types.ModuleType | None:
    """Load private `heldout/<lib_id>/oracle.py` if present locally; return `None` if absent."""
    oracle_py = repo_root / "heldout" / lib_id / "oracle.py"
    if not oracle_py.is_file():
        return None
    mod_name = f"_kolmolib_heldout_oracle_{lib_id}"
    _clear_synthetic_module(mod_name)
    spec = importlib.util.spec_from_file_location(mod_name, str(oracle_py))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load oracle module from {oracle_py}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _invoke_oracle_fn(
    fn: Any,
    cand_mod: types.ModuleType,
    ref_mod: types.ModuleType | None,
    *,
    meta: TargetMetadata | None = None,
) -> Any:
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    kwargs: dict[str, Any] = {}
    if meta is not None:
        th = thresholds_from_metadata(meta)
        for pname, p in sig.parameters.items():
            if pname in ("meta", "metadata") and p.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                kwargs[pname] = meta
            elif pname in th and p.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                kwargs[pname] = th[pname]
    if len(positional) >= 2 and ref_mod is not None:
        # Don't pass positional arg 2 if it's actually `meta`/`metadata`
        if positional[1].name not in ("meta", "metadata"):
            return fn(cand_mod, ref_mod, **kwargs)
    return fn(cand_mod, **kwargs)


# ----------------------------------------- Source Collection & Strict Manifest Validation
MAX_SOURCE_BYTES = 256 * 1024
MAX_SOURCE_FILES = 100


def read_sources(
    paths: Mapping[str, pathlib.Path], *, most_bytes: int = MAX_SOURCE_BYTES
) -> tuple[dict[str, str], list[str]]:
    """The text of a contributor's files, by the names given here, and what is wrong with them.

    It looks at the kind and size of every file before it opens one. So it never reads a huge file,
    follows a link or waits for a pipe.
    """
    found = {name: path.lstat() for name, path in paths.items()}
    issues = [f"not_a_regular_file:{name}" for name, each in found.items() if not stat.S_ISREG(each.st_mode)]
    if (size := sum(each.st_size for each in found.values())) > most_bytes:
        issues.append(f"too_large:{size}_bytes_of_{most_bytes}_allowed")
    if len(paths) > MAX_SOURCE_FILES:
        issues.append(f"too_many_files:{len(paths)}_of_{MAX_SOURCE_FILES}_allowed")
    if issues:
        return {}, issues
    sources: dict[str, str] = {}
    for name, path in paths.items():
        try:
            sources[name] = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            issues.append(f"unreadable_source:{name}:{type(exc).__name__}")
    return sources, issues


def collect_candidate_files(
    cand_path: pathlib.Path, meta: TargetMetadata
) -> tuple[dict[str, str], list[str]]:
    """Collect `{rel_path: src}` strictly matching the declared library layout & manifest.

    - Rejects symlinks.
    - Rejects single-file input on `"package"` libraries.
    - For `"module"` single-file input, stages ONLY that file under the declared `entry_module`
      name (closing sibling-file bypasses like `candidate/empty.py`).
    - Ignores `__pycache__`, `.pyc`, and non-`.py` sibling files (they are never copied to stage).
    - Reads nothing if the files are too large or too many (`read_sources`).
    """
    issues: list[str] = []
    files: dict[str, str] = {}

    if cand_path.is_symlink():
        return files, ["symlink_not_allowed"]

    resolved = cand_path.resolve()
    entry_name = meta.entry_module or (
        "__init__.py" if meta.layout == "package" else f"{meta.library_id}.py"
    )

    if resolved.is_file():
        if meta.layout in ("package", "family"):
            return files, [f"{meta.layout}_requires_directory"]
        if resolved.suffix != ".py":
            return files, [f"invalid_file_extension:{resolved.suffix}"]
        return read_sources({entry_name: resolved})

    if not resolved.is_dir():
        return files, ["candidate_not_found"]

    for entry in resolved.rglob("*"):
        if "__pycache__" in entry.parts:
            continue
        if entry.is_symlink():
            issues.append(f"symlink_not_allowed:{entry.relative_to(resolved).as_posix()}")

    py_files = sorted(
        p for p in resolved.rglob("*.py")
        if "__pycache__" not in p.parts and not p.is_symlink()
    )
    if not py_files:
        issues.append("no_python_files")
        return files, issues

    files, unreadable = read_sources({pyf.relative_to(resolved).as_posix(): pyf for pyf in py_files})
    issues += unreadable
    if not files:
        return files, issues

    if meta.required_files:
        missing = [rf for rf in meta.required_files if rf not in files]
        if missing:
            issues.append(f"missing_required_files:{','.join(missing)}")

    if meta.layout == "family":
        expected_family = [meta.basis_file, *meta.member_modules]
        missing_fam = [ef for ef in expected_family if ef not in files]
        if missing_fam:
            issues.append(f"missing_family_files:{','.join(missing_fam)}")
        allowed_fam_py = set(expected_family) | set(meta.required_files)
        extras_fam = sorted(f for f in files if f not in allowed_fam_py)
        if extras_fam:
            issues.append(f"unexpected_extra_files:{','.join(extras_fam)}")
    elif meta.layout == "module":
        allowed_py = set(meta.required_files) if meta.required_files else {entry_name}
        extras = sorted(f for f in files if f not in allowed_py)
        if extras:
            issues.append(f"unexpected_extra_files:{','.join(extras)}")

    return files, issues


# ----------------------------------------- Static Check
@dataclass(frozen=True)
class Checked:
    """Submitted source after the static check.

    `files` is what was written, and is what gets measured. `erased` is the text that runs, and it is
    the text that was audited. None of it may run if there are `refusals`.
    """

    files: dict[str, str]
    prepared: PreparedSource | None
    refusals: list[str]

    @property
    def erased(self) -> dict[str, str]:
        return self.prepared.erased.text_by_path if self.prepared else {}


@contextlib.contextmanager
def _refusing_odd_source(refusals: list[str]) -> Iterator[None]:
    """Source that Python cannot parse or the scorer cannot handle is refused, not an error here."""
    try:
        yield
    except SyntaxError as exc:
        refusals.append(f"syntax_error:line_{exc.lineno}")
    except (MemoryError, RecursionError, ValueError) as exc:  # nested too deep, or an odd literal
        refusals.append(f"cannot_score_source:{type(exc).__name__}")


def check_entry(path: pathlib.Path, meta: TargetMetadata) -> Checked:
    """Read an entry once, then audit the same transformation used for scoring and execution."""
    files, refusals = collect_candidate_files(path, meta)
    prepared = None
    if files and not refusals:
        with _refusing_odd_source(refusals):
            prepared = prepare_source(
                files, public_api=set(meta.public_api) or None,
                basis=meta.basis_file if meta.layout == "family" else None,
                allowed_imports=set(meta.allowed_imports),
            )
            refusals.extend(f"{name}:{flag}" for name, flags in prepared.flags.items() for flag in flags)
    return Checked(files, prepared, refusals)


def _read_extensions(path: pathlib.Path, entry: Checked, meta: TargetMetadata) -> tuple[dict[str, str], list[str]]:
    """Read regular files within the intake limits. Family extensions keep their names."""
    if path.is_symlink():
        return {}, ["symlink_not_allowed"]
    if meta.layout != "family":
        return read_sources({"extension.py": path})
    paths = sorted(path.glob("*.py")) if path.is_dir() else [path]
    files, refusals = read_sources({SourceFile(each.name): each for each in paths})
    for name in sorted(files.keys() & entry.files.keys()):
        refusals.append(f"replaces_library_file:{name}")
    return files, refusals


class EntryRefused(ValueError):
    """An entry that `score` would refuse before running any of it."""


def erased_entry(path: pathlib.Path, meta: TargetMetadata) -> dict[str, str]:
    """The files of an entry as every check runs them. Raises `EntryRefused` if `check_entry` finds
    something wrong with it."""
    checked = check_entry(path, meta)
    if checked.refusals:
        raise EntryRefused(f"`score` refuses to run {path.name}: {', '.join(checked.refusals)}")
    return checked.erased


# ----------------------------------------- Sandboxed Public Pytest Runner
_PYTEST_SANDBOX_PLUGIN_SRC = '''"""Ephemeral pytest plugin enforcing kolmolib's candidate sandbox inside public test runs."""
from __future__ import annotations

import json
import os
import pathlib


def pytest_configure(config):
    raw = os.environ.get("KOLMOLIB_SANDBOX_CFG")
    if not raw:
        return
    cfg = json.loads(raw)
    from kolmolib.runner import install_candidate_sandbox

    stage_dirs = [pathlib.Path(p) for p in cfg["stage_dirs"]]
    install_candidate_sandbox(
        stage_dirs,
        allowed_imports=set(cfg.get("allowed_imports", [])),
        oracle_module=cfg.get("oracle_module"),
        candidate_pkg_names=set(cfg.get("candidate_pkg_names", [])),
    )


# A green pytest exit can include skipped tests, expected failures or a filtered suite.
passed = 0
incomplete = False


def pytest_deselected(items):
    global incomplete
    incomplete |= bool(items)


def pytest_collectreport(report):
    global incomplete
    incomplete |= report.skipped


def pytest_runtest_logreport(report):
    global passed, incomplete
    incomplete |= report.skipped or hasattr(report, 'wasxfail')
    if report.when == 'call' and report.passed:
        passed += 1


def pytest_sessionfinish(session, exitstatus):
    if exitstatus == 0 and (incomplete or not passed or passed != session.testscollected):
        session.exitstatus = 1
'''


class PytestCounts(NamedTuple):
    passed: int
    failed: int
    errors: int
    skipped: int


# Anchored, so that a million digits in an error message take no longer than any other text.
_LAST_LINE = re.compile(r"(?m)^(?:=+ )?(\d{1,9} [a-z]+(?:, \d{1,9} [a-z]+)*) in \d{1,9}\.\d+s\b")


def pytest_counts(output: str) -> PytestCounts:
    """What pytest counted, from its last line, such as `1 failed, 12 passed in 0.31s`."""
    *_, last = "", *_LAST_LINE.findall(output)
    counts = {word: int(number) for number, word in (each.split() for each in last.split(", ") if each)}
    errors = counts.get("error", 0) + counts.get("errors", 0)
    return PytestCounts(counts.get("passed", 0), counts.get("failed", 0), errors, counts.get("skipped", 0))


def first_pytest_error(output: str) -> str:
    """In one line, which test failed first and why, or why no test ran.

    pytest puts each failure under the name of its test, `___ test_name ___`, and starts the lines
    that explain it with `E`. Where one exception led to another, the last one is what ended the
    test. A syntax error quotes the code first, further to the right.
    """
    if "No module named pytest" in output:
        return ("The test process cannot find pytest. Activate a virtual environment and run "
                "python3 -m pip install pytest there. A user-only install may be invisible to the grader.")
    _, *failures = re.split(r"(?m)^_+ (.+) _+$", output)
    title, details = failures[:2] if failures else ("", output)
    details = re.split(r"(?m)^[-=]{3,} ", details)[0]
    explanations = re.findall(r"(?m)(?:^E\b.*\n?)+", details)
    if explanations:
        lines = [line[1:] for line in explanations[-1].splitlines()]
    elif failures:
        lines = details.splitlines()
    else:  # a wrong option, or a last line such as "no tests ran in 0.01s"
        lines = re.findall(r"(?m)^(?:TIMEOUT|(?:INTERNAL)?ERROR).*|^.* in \d+\.\d+s.*", output)
    lines = [line for line in lines if line.strip()] or ["pytest ended without a result"]
    reason = min(lines, key=lambda line: len(line) - len(line.lstrip())).strip()
    if title and not title.startswith("ERROR collecting"):
        test = re.sub(r"^ERROR at \w+ of ", "", title)
        reason = f"{test[:100]}: {reason}"
    return scrub_local_paths(reason)[:300]


def run_public_pytest(
    lib_dir: pathlib.Path,
    staged_dir: pathlib.Path,
    meta: TargetMetadata,
    *,
    timeout_s: float = 60.0,
    tests_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run the public suite, optionally from a preview copy. The real library determines confinement."""
    if tests_dir is None:
        tests_dir = lib_dir / "tests_public"
    if not tests_dir.is_dir():
        return {
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "exit_code": 1,
            "all_passed": False,
            "skipped_reason": "no_tests_public_dir",
            "tail": "",
            "first_error": "the library has no tests_public folder",
        }

    resolved_stage = str(staged_dir.resolve())
    allowed_imports_list = list(meta.allowed_imports)
    cand_pkgs = [
        "_kolmolib_cand",
        "_kolmolib_target",
        "_graph_public_target",
        "_graph_target",
        "_statistics_public_target",
        "_statistics_target",
        "_ipaddress_core_target",
        "_difflib_core_target",
        meta.library_id,
    ]
    if meta.layout == "family":
        basis_stem = pathlib.Path(meta.basis_file).stem
        if basis_stem:
            if basis_stem not in allowed_imports_list:
                allowed_imports_list.append(basis_stem)
            cand_pkgs.append(basis_stem)
        for mf in meta.member_modules:
            m_stem = pathlib.Path(mf).stem
            if m_stem:
                cand_pkgs.append(m_stem)

    sandbox_cfg = {
        "stage_dirs": [resolved_stage],
        "allowed_imports": allowed_imports_list,
        "oracle_module": meta.oracle_module,
        "candidate_pkg_names": cand_pkgs,
    }
    try:
        proc = isolation.run_pytest(
            tests_dir,
            submission=staged_dir,
            lib_dir=lib_dir,
            meta=meta,
            variables={"KOLMOLIB_SANDBOX_CFG": json.dumps(sandbox_cfg)},
            plugin=("_kolmolib_sandbox_plugin", _PYTEST_SANDBOX_PLUGIN_SRC),
            timeout_s=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return {
            "passed": 0,
            "failed": 0,
            "errors": 1,
            "exit_code": 124,
            "all_passed": False,
            "timeout": True,
            "tail": f"TIMEOUT: public pytest exceeded {timeout_s}s",
            "first_error": f"the public tests took longer than {timeout_s:g} s",
        }

    out = proc.stdout
    if proc.returncode != 0 and "No module named pytest" in out:
        return {
            "passed": 0,
            "failed": 0,
            "errors": 1,
            "exit_code": proc.returncode,
            "all_passed": False,
            "skipped_reason": "pytest_not_installed",
            "tail": "",
            "first_error": first_pytest_error(out),
        }

    counts = pytest_counts(out)
    all_ok = proc.returncode == 0 and counts.passed > 0 and not (counts.failed or counts.errors or counts.skipped)
    report: dict[str, Any] = {
        **counts._asdict(),
        "exit_code": proc.returncode,
        "all_passed": all_ok,
        "tail": scrub_local_paths("\n".join(out.strip().splitlines()[-12:]))[-4000:],
    }
    if not all_ok:
        report["first_error"] = first_pytest_error(out)
    return report


# ----------------------------------------- The Grader's Process (Oracle / Speed / Transfer)
EXIT_CANNOT_CONFINE = 3


def _cli_base_cmd() -> list[str]:
    argv0 = pathlib.Path(sys.argv[0]).resolve() if sys.argv else None
    if argv0 is not None and argv0.is_file() and zipfile.is_zipfile(argv0):
        return [sys.executable, str(argv0)]
    return [sys.executable, "-m", "kolmolib"]


def _oracle_worker_cmd(repo_root: pathlib.Path, lib_id: PathSegment) -> list[str]:
    """Build subprocess argv to invoke `_oracle_worker` cleanly from source OR zipapp `.pyz`."""
    return [
        *_cli_base_cmd(),
        "_oracle_worker",
        "--root",
        str(repo_root),
        lib_id,
        "{candidate_dir}",
    ]


def _run_grade_subprocess(
    repo_root: pathlib.Path,
    lib_id: PathSegment,
    staged_dir: pathlib.Path,
    *,
    mode: str,
    timeout_s: float,
    extension_path: pathlib.Path | None = None,
) -> tuple[dict[str, Any], int]:
    """Grade in a process of its own, with a clean HOME and a hard timeout.

    Raises `ConfinementError` if that process could not confine the submission: this says nothing
    about the submission, so it must not count as a failure of it.
    """
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="kolmo_home_", dir=str(_shm_base())))
    try:
        home_dir = scratch / "home"
        home_dir.mkdir(parents=True, exist_ok=True)
        env = isolation.grader_environment()
        env["HOME"] = str(home_dir)
        env["TMPDIR"] = str(scratch)
        cmd = [
            *_cli_base_cmd(),
            "_grade_worker",
            "--root",
            str(repo_root),
            "--mode",
            mode,
            lib_id,
            str(staged_dir.resolve()),
        ]
        if extension_path is not None:
            cmd.extend(["--extension", str(extension_path.resolve())])

        try:
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {"timeout": True, "all_passed": False, "pass_all_gates": False}, 124
        if proc.returncode == EXIT_CANNOT_CONFINE:
            raise ConfinementError(proc.stderr.strip())

        stdout = proc.stdout.strip()
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    return json.loads(line), proc.returncode
                except json.JSONDecodeError:
                    break
        return {
            "all_passed": False,
            "pass_all_gates": False,
            "failed_import_or_runtime": True,
        }, (proc.returncode or 1)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def run_oracle_worker(repo_root: pathlib.Path, lib_id: PathSegment, cand_dir: pathlib.Path) -> int:
    """Internal sandboxed subprocess entrypoint used by `run_mutation_blast_radius`."""
    return run_grade_worker(repo_root, lib_id, cand_dir, mode="oracle")


def _strip_transfer_private_diagnostics(grade: dict[str, Any]) -> dict[str, Any]:
    """Strip private failure samples, tracebacks, and per-case details from transfer receipts."""
    if not isinstance(grade, dict):
        return {"skipped": True, "all_passed": False}

    drop_keys = {
        "failures",
        "failure_samples",
        "_debug_failure_samples",
        "debug_failures",
        "error",
        "traceback",
        "detail",
        "details",
    }

    def _clean(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {
                k: _clean(v)
                for k, v in obj.items()
                if k not in drop_keys and not k.startswith("_debug")
            }
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        return scrub_local_paths(obj)

    return _clean(grade)


def _enforce_metadata_speed_mem_thresholds(
    speed_mem: dict[str, Any], meta: TargetMetadata
) -> dict[str, Any]:
    """Ensure `metadata.json` thresholds are ALWAYS enforced even if an oracle hard-coded looser ones."""
    res = dict(speed_mem)
    spd = res.get("speed_ratio")
    mem = res.get("peak_mem_ratio")
    ret_round = res.get("cand_median_retained_bytes_per_round")
    ret_key = res.get("cand_retained_bytes_per_key")

    pass_speed = bool(res.get("pass_speed_gate", False))
    if spd is not None and float(spd) > meta.speed_max_ratio:
        pass_speed = False

    pass_mem = bool(res.get("pass_mem_gate", False))
    if mem is not None and float(mem) > meta.peak_mem_max_ratio:
        pass_mem = False
    if ret_round is not None and int(ret_round) > meta.retained_bytes_max_per_round:
        pass_mem = False
    if ret_key is not None and float(ret_key) > meta.retained_bytes_max_per_key:
        pass_mem = False

    res["pass_speed_gate"] = pass_speed
    res["pass_mem_gate"] = pass_mem
    res["pass_all_gates"] = pass_speed and pass_mem
    res.setdefault("thresholds", {})
    if isinstance(res["thresholds"], dict):
        res["thresholds"] = {
            **res["thresholds"],
            "max_speed_ratio": meta.speed_max_ratio,
            "max_peak_mem_ratio": meta.peak_mem_max_ratio,
            "max_retained_bytes_per_round": meta.retained_bytes_max_per_round,
            "max_retained_bytes_per_key": meta.retained_bytes_max_per_key,
        }
    return res


def run_grade_worker(
    repo_root: pathlib.Path,
    lib_id: PathSegment,
    staged_dir: pathlib.Path,
    *,
    mode: str = "oracle",
    extension_path: pathlib.Path | None = None,
) -> int:
    """The grader's process. It prints the grade as its last line and returns its exit status.

    It holds the oracle and the reference. For `oracle` and `speed_mem` the submission runs in a
    process of its own; `transfer` is the exception, see `_grade_transfer`.
    """
    lib_dir = repo_root / "libraries" / lib_id
    meta = load_metadata(lib_dir)
    oracle_mod = load_oracle_module(repo_root, lib_id)
    if oracle_mod is None:
        print(json.dumps({"skipped": True, "skipped_reason": "heldout_absent", "all_passed": False}))
        return 2
    if mode == "transfer":
        if extension_path is None or not hasattr(oracle_mod, "run_transfer"):
            print(json.dumps({"skipped": True, "skipped_reason": "no_transfer_oracle", "all_passed": False}))
            return 2
        _grade_transfer(lib_dir, meta, oracle_mod, staged_dir, extension_path)
    grade = {"oracle": _grade_by_oracle, "speed_mem": _grade_speed_mem}[mode]
    report, status = grade(lib_dir, meta, oracle_mod, staged_dir)
    print(json.dumps(report))
    return status


def _grade_by_oracle(
    lib_dir: pathlib.Path, meta: TargetMetadata, oracle_mod: types.ModuleType, staged_dir: pathlib.Path
) -> tuple[dict[str, Any], int]:
    if not hasattr(oracle_mod, "run_oracle"):
        return {"skipped": True, "skipped_reason": "oracle_missing", "all_passed": False}, 2
    ref_mod = load_reference(lib_dir, meta)
    try:
        with isolation.loaded(isolation.submission(_read_stage(staged_dir), meta)) as cand_mod:
            raw = _invoke_oracle_fn(oracle_mod.run_oracle, cand_mod, ref_mod, meta=meta)
        report = sanitize_oracle_summary(raw)
    except ConfinementError:
        raise
    except Exception:  # noqa: BLE001 - whatever a submission makes of the oracle, it has failed
        return {
            "skipped": False,
            "passed": 0,
            "total": 0,
            "all_passed": False,
            "failed_import_or_runtime": True,
        }, 1
    return report, 0 if report["all_passed"] and report["total"] > 0 else 1


def _grade_speed_mem(
    lib_dir: pathlib.Path, meta: TargetMetadata, oracle_mod: types.ModuleType, staged_dir: pathlib.Path
) -> tuple[dict[str, Any], int]:
    failed = {"pass_speed_gate": False, "pass_mem_gate": False, "pass_all_gates": False}
    if not hasattr(oracle_mod, "run_speed_mem"):
        return {"skipped": True, "skipped_reason": "no_speed_gate", **failed}, 1
    ref_files, _ = collect_candidate_files(lib_dir / "reference", meta)
    isolation.stay_on_one_processor()
    try:
        with (
            isolation.loaded(isolation.submission(_read_stage(staged_dir), meta)) as cand_mod,
            isolation.loaded(isolation.reference(ref_files, meta)) as ref_mod,
        ):
            raw = _invoke_oracle_fn(oracle_mod.run_speed_mem, cand_mod, ref_mod, meta=meta)
        report = sanitize_speed_mem(_enforce_metadata_speed_mem_thresholds(raw, meta))
    except ConfinementError:
        raise
    except Exception:  # noqa: BLE001 - whatever a submission makes of the workloads, it has failed
        return {"skipped": False, **failed, "runtime_error": True}, 1
    return report, 0 if report.get("pass_all_gates", False) else 1


def _grade_transfer(
    lib_dir: pathlib.Path,
    meta: TargetMetadata,
    oracle_mod: types.ModuleType,
    staged_dir: pathlib.Path,
    extension_path: pathlib.Path,
) -> NoReturn:
    """Grade an extension, and end this process with the grade as its last line.

    A transfer oracle reads, loads and times the extension by itself, so submitted code runs right
    here beside it. The static audit and `install_candidate_sandbox` are all that keeps it from the
    oracle. Confinement keeps it from every other private file, and from sending anything elsewhere.
    """
    # Only the grade goes to the process that reads the output. Submitted code could write to it
    # without end, for example through the errors that Python reports when an object is destroyed.
    grade_goes_to = os.fdopen(os.dup(1), "w", encoding="utf-8")
    nowhere = os.open(os.devnull, os.O_WRONLY)
    # The oracle may use the reference, but the submission must not find either in `sys.modules`.
    load_reference(lib_dir, meta)
    _scrub_sys_modules_for_candidate(
        oracle_module=meta.oracle_module,
        extra_prefixes=("kolmolib.runner", "kolmolib.cli", "kolmolib.board", "kolmolib.breaker"),
    )
    isolation.confine_this_process(lib_dir, staged_dir, extension_path)
    for output in 1, 2:
        os.dup2(nowhere, output)

    stage_dirs = [staged_dir.resolve()]
    allowed = set(meta.allowed_imports) | _transfer_allowed_imports(meta)
    cand_pkg_names = {"_kolmolib_cand", meta.library_id} | _transfer_allowed_imports(meta)
    ext_p = extension_path.resolve()
    if ext_p.is_dir():
        stage_dirs.append(ext_p)
        cand_pkg_names.update(pyf.stem for pyf in ext_p.glob("*.py"))
    else:
        stage_dirs.append(ext_p.parent)
    install_candidate_sandbox(
        stage_dirs,
        allowed_imports=allowed,
        oracle_module=meta.oracle_module,
        candidate_pkg_names=cand_pkg_names,
        extra_cand_filenames={"<ipaddress_transfer>", "<difflib_transfer>"},
    )
    report: dict[str, Any] = {"all_passed": False, "passed": 0, "total": 0}
    try:
        cand_mod = load_candidate(
            staged_dir, meta, synthetic_name="_kolmolib_cand", restrict_builtins=True
        )
        report = _strip_transfer_private_diagnostics(
            dict(oracle_mod.run_transfer(cand_mod, extension_path))
        )
    except PermissionError:
        report["sandbox_violation"] = True
    except BaseException:  # noqa: BLE001 - `SystemExit` would run what the submission left for the exit
        report["runtime_error"] = True
    print(json.dumps(report), file=grade_goes_to, flush=True)
    os._exit(0 if report.get("all_passed", False) else 1)  # before anything left for the exit can run


# ----------------------------------------- Score / Ablate / Transfer / Status / Pose
class SuiteMismatch(ValueError):
    """The local test files cannot support a grade for this version of the library."""


def check_suite(root: pathlib.Path, meta: TargetMetadata) -> None:
    """Bind private results to the files committed in metadata, including transfer tests."""
    expected = meta.heldout_commitment_sha256
    if not expected:  # A newly posed library can still be developing its tests.
        return
    suite = root / "heldout" / meta.library_id
    try:
        actual = compute_dir_commitment(suite)
    except OSError as error:
        raise SuiteMismatch(f"Cannot read the private suite for {meta.library_id}.") from error
    if actual != expected:
        raise SuiteMismatch(f"The private suite for {meta.library_id} does not match metadata.json.")


def run_score(
    lib_id: str,
    candidate_dir: pathlib.Path | str,
    *,
    repo_root: pathlib.Path | str | None = None,
    agent: str = "anonymous",
    role: str = "compressor",
    parent: str | None = None,
    note: str = "",
    record: bool = True,
    skip_mutation: bool = False,
    public_only: bool = False,
) -> tuple[dict[str, Any], int]:
    """Score a candidate on MDL, anti-smuggling, erased-text staging, sandboxed tests & oracle.

    - With `record`, adds the result to `history.jsonl` and `status.json`. A run without the private
      tests is a preview and never does, whether they were left out (`public_only`) or are missing.
    - NEVER marks `--public-only` or missing private oracle/speed gates as `verified` or
      `passed_all_gates=True`.
    - Gates BEFORE execution when structural or anti-smuggling violations are present.
    - Materializes ONE read-only `/dev/shm` erased snapshot fed to every execution stage.
    """
    lib_id, agent = PathSegment(lib_id), OneLine(agent)
    parent = None if parent is None else PathSegment(parent)
    root = find_repo_root(repo_root, lib_id=lib_id, candidate_hint=candidate_dir)
    lib_dir = root / "libraries" / lib_id
    meta = load_metadata(lib_dir)
    entry = find_entry(lib_dir, candidate_dir)

    checked = check_entry(entry.path, meta)
    files, erased_files, refusals = checked.files, checked.erased, checked.refusals

    tree_sha256 = compute_files_sha256(files) if files else ""

    # 1. Static MDL (BEFORE any execution!). The audit is done, on the text that runs.
    total_errnorm = 0
    total_raw = 0
    manifest_bits = 0
    total_nodes = 0
    total_tokens = 0
    total_bytes = 0
    per_module_bits: dict[str, int] = {}
    errnorm_enabled = True
    escape_reasons: tuple[str, ...] = ()
    erased_tree_sha256 = compute_files_sha256(erased_files) if erased_files else ""
    basis_mdl_bits: int | None = None
    marginal_member_bits: int | None = None
    joint_package_mdl_bits: int | None = None
    member_conditional_bits: dict[str, int] | None = None
    family_redundancies: list[dict[str, Any]] | None = None

    if checked.prepared is not None:
        with _refusing_odd_source(refusals):
            if meta.layout == "family":
                family_members: list[str] = list(meta.member_modules) or sorted(
                    f for f in files if f != meta.basis_file
                )
                if meta.basis_file in files and all(m in files for m in family_members):
                    fam_rep = checked.prepared.family(meta.basis_file, family_members)
                    total_errnorm = fam_rep.two_part_family_mdl_bits
                    total_raw = fam_rep.two_part_family_mdl_bits_raw
                    manifest_bits = fam_rep.manifest_bits
                    total_nodes = fam_rep.total_canon_ast_nodes
                    total_tokens = fam_rep.total_canon_tokens
                    total_bytes = fam_rep.total_raw_bytes
                    per_module_bits = dict(fam_rep.per_module_bits)
                    errnorm_enabled = fam_rep.family_errnorm_enabled
                    escape_reasons = fam_rep.family_errnorm_escape_reasons
                    basis_mdl_bits = fam_rep.basis_mdl_bits
                    marginal_member_bits = fam_rep.marginal_member_bits
                    joint_package_mdl_bits = fam_rep.joint_package_mdl_bits
                    member_conditional_bits = dict(fam_rep.member_conditional_bits)
                    family_redundancies = [
                        r.to_dict() for r in fam_rep.top_cross_module_redundancies
                    ]
            elif meta.layout == "package" or len(files) > 1:
                pkg_rep = checked.prepared.package()
                total_errnorm = pkg_rep.total_ast_bigram_pcfg_mdl_bits_errnorm
                total_raw = pkg_rep.total_ast_bigram_pcfg_mdl_bits
                manifest_bits = pkg_rep.manifest_bits
                total_nodes = pkg_rep.total_canon_ast_nodes
                total_tokens = pkg_rep.total_canon_tokens
                total_bytes = pkg_rep.total_raw_bytes
                per_module_bits = {
                    k: v.ast_bigram_pcfg_mdl_bits_errnorm for k, v in pkg_rep.per_file.items()
                }
                errnorm_enabled = pkg_rep.package_errnorm_enabled
                escape_reasons = tuple(pkg_rep.package_errnorm_escape_reasons)
            else:
                fname = next(iter(files))
                rep = checked.prepared.module()
                total_errnorm = rep.ast_bigram_pcfg_mdl_bits_errnorm
                total_raw = rep.ast_bigram_pcfg_mdl_bits
                manifest_bits = 0
                total_nodes = rep.canon_ast_nodes
                total_tokens = rep.canon_tokens
                total_bytes = rep.raw_bytes
                per_module_bits = {fname: rep.ast_bigram_pcfg_mdl_bits_errnorm}
                errnorm_enabled = rep.errnorm_enabled
                escape_reasons = tuple(rep.errnorm_escape_reasons)

    smuggling_clean = not refusals

    # Determine oracle availability without executing candidate code
    oracle_py_present = (root / "heldout" / lib_id / "oracle.py").is_file()
    effective_public_only = public_only or (not oracle_py_present)
    if not effective_public_only:
        check_suite(root, meta)
        confinement.check_available()  # rather than find out after the public tests

    # 2. Gate BEFORE execution when static/structural audit fails!
    if not smuggling_clean or not erased_files:
        public_tests: dict[str, Any] = {
            "skipped": True,
            "skipped_reason": "static_gate_failed",
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "exit_code": 1,
            "all_passed": False,
            "tail": "",
        }
        oracle_summary: dict[str, Any] = sanitize_oracle_summary({
            "skipped": True,
            "skipped_reason": "static_gate_failed",
            "passed": 0,
            "total": 0,
            "all_passed": False,
        })
        speed_mem: dict[str, Any] = sanitize_speed_mem({
            "skipped": True,
            "skipped_reason": "static_gate_failed",
            "pass_speed_gate": False,
            "pass_mem_gate": False,
            "pass_all_gates": False,
        })
        mut_report = skipped_mutation_report(reason="static_gate_failed")
        red_dicts: list[dict[str, Any]] = []
    else:
        # 3. Materialize ONE read-only /dev/shm erased snapshot & run ALL execution gates on it!
        with materialize_erased_stage(erased_files) as stage_dir:
            public_tests = run_public_pytest(lib_dir, stage_dir, meta)

            if effective_public_only:
                reason = "public_only" if public_only else "heldout_absent"
                oracle_summary = sanitize_oracle_summary({
                    "skipped": True,
                    "skipped_reason": reason,
                    "passed": 0,
                    "total": 0,
                    "all_passed": False,
                })
                speed_mem = sanitize_speed_mem({
                    "skipped": True,
                    "skipped_reason": reason,
                    "pass_speed_gate": False,
                    "pass_mem_gate": False,
                    "pass_all_gates": False,
                })
                mut_report = skipped_mutation_report(reason=reason)
            else:
                # 3a. Sandboxed hidden oracle subprocess (with hard timeout!)
                started = time.monotonic()
                raw_orc, _ = _run_grade_subprocess(
                    root,
                    lib_id,
                    stage_dir,
                    mode="oracle",
                    timeout_s=meta.oracle_timeout_s,
                )
                oracle_s = time.monotonic() - started
                oracle_summary = sanitize_oracle_summary(raw_orc)

                # 3b. Sandboxed speed/mem subprocess (fresh process for clean tracemalloc!)
                if oracle_summary["all_passed"] and oracle_summary["total"] > 0:
                    raw_sp, _ = _run_grade_subprocess(
                        root,
                        lib_id,
                        stage_dir,
                        mode="speed_mem",
                        timeout_s=meta.speed_timeout_s,
                    )
                    speed_mem = sanitize_speed_mem(raw_sp)
                else:
                    speed_mem = sanitize_speed_mem({
                        "skipped": True,
                        "skipped_reason": "oracle_failed",
                        "pass_speed_gate": False,
                        "pass_mem_gate": False,
                        "pass_all_gates": False,
                    })

                # 3c. Diagnostic mutation audit on exact erased snapshot (excluded from Pareto ranking)
                if skip_mutation or not (oracle_summary["all_passed"] and oracle_summary["total"] > 0):
                    mut_report = skipped_mutation_report(
                        reason="skip_mutation_flag" if skip_mutation else "oracle_failed"
                    )
                else:
                    mut_report = run_mutation_blast_radius(
                        stage_dir,
                        _oracle_worker_cmd(root, lib_id),
                        max_mutants=24,
                        per_mutant_timeout_s=max(5.0, 4 * oracle_s),  # for a mutant stuck in a loop
                    )

        if family_redundancies is not None:
            red_dicts = family_redundancies
        else:
            redundancies = find_redundancies_multi(
                files,
                require_cross_file=(meta.layout in ("package", "family") and len(files) >= 2),
                top_k=12,
            )
            red_dicts = [r.to_dict() for r in redundancies]

    # 4. Baseline delta
    base_bits: int | None = total_errnorm if entry.name == meta.baseline_candidate else None
    if base_bits is None:
        prev_status = load_status(lib_dir)
        if prev_status is not None:
            base_bits = prev_status.baseline.get("total_mdl_bits_errnorm")
    delta_bits = (total_errnorm - base_bits) if base_bits is not None else 0
    delta_pct = round(100.0 * delta_bits / base_bits, 2) if base_bits else 0.0

    # 5. Explicit typed verdict (NEVER mark preview/skipped gates as verified!)
    pub_ok = bool(public_tests.get("all_passed", False))
    orc_ok = (
        not bool(oracle_summary.get("skipped", False))
        and bool(oracle_summary.get("all_passed", False))
        and int(oracle_summary.get("total", 0)) > 0
    )
    spd_ok = (
        not bool(speed_mem.get("skipped", False))
        and bool(speed_mem.get("pass_all_gates", False))
    )

    if not smuggling_clean or not pub_ok:
        verdict = Verdict.FAILED
        passed_all = False
        exit_code = 1
    elif effective_public_only:
        verdict = Verdict.PREVIEW
        passed_all = False
        exit_code = 0
    elif orc_ok and spd_ok:
        verdict = Verdict.VERIFIED
        passed_all = True
        exit_code = 0
    else:
        verdict = Verdict.FAILED
        passed_all = False
        exit_code = 1

    rec = CandidateRecord(
        timestamp=utc_now_iso(),
        library_id=lib_id,
        candidate=entry.name,
        agent=agent,
        role=role,
        parent=parent,
        note=scrub_local_paths(note),
        passed_all_gates=passed_all,
        public_only=effective_public_only,
        total_mdl_bits_errnorm=total_errnorm,
        total_mdl_bits_raw=total_raw,
        manifest_bits=manifest_bits,
        total_canon_ast_nodes=total_nodes,
        total_canon_tokens=total_tokens,
        total_raw_bytes=total_bytes,
        delta_vs_baseline_bits=delta_bits,
        delta_vs_baseline_pct=delta_pct,
        per_module_bits_errnorm=per_module_bits,
        smuggling_clean=smuggling_clean,
        smuggling_flags=tuple(refusals),
        errnorm_enabled=errnorm_enabled,
        errnorm_escape_reasons=escape_reasons,
        public_tests=public_tests,
        oracle_summary=oracle_summary,
        speed_mem=speed_mem,
        mutation_blast_radius=mut_report,
        top_cross_module_redundancies=red_dicts[:8],
        verdict=verdict.value,
        tree_sha256=tree_sha256,
        erased_tree_sha256=erased_tree_sha256,
        heldout_commitment_sha256=meta.heldout_commitment_sha256,
        basis_mdl_bits=basis_mdl_bits,
        marginal_member_bits=marginal_member_bits,
        joint_package_mdl_bits=joint_package_mdl_bits,
        member_conditional_bits=member_conditional_bits,
    )
    rec_dict = rec.to_dict()

    if not effective_public_only:
        check_suite(root, meta)  # A suite may have been replaced during a long grade.
        if record:
            append_history_and_rebuild(lib_dir, rec_dict)

    return rec_dict, exit_code


def run_ablate(
    lib_id: str,
    candidate_dir: pathlib.Path | str,
    *,
    repo_root: pathlib.Path | str | None = None,
    include_public: bool = True,
) -> dict[str, Any]:
    lib_id = PathSegment(lib_id)
    root = find_repo_root(repo_root, lib_id=lib_id, candidate_hint=candidate_dir)
    lib_dir = root / "libraries" / lib_id
    meta = load_metadata(lib_dir)
    entry = find_entry(lib_dir, candidate_dir)
    files, issues = collect_candidate_files(entry.path, meta)
    if not files:
        raise UnsafeText(f"cannot read {entry.name}: {', '.join(issues)}")
    results = ablate_helpers(files, include_public=include_public)
    return {
        "library_id": lib_id,
        "candidate": entry.name,
        "num_helpers": len(results),
        "helpers": [r.to_dict() for r in results],
    }


def _transfer_allowed_imports(meta: TargetMetadata) -> set[str]:
    """Derive extension allowed imports from `metadata.json` without hardcoding `graph_pkg`."""
    allowed = set(meta.allowed_imports)
    allowed.add(meta.library_id)
    if meta.layout == "family":
        basis_stem = pathlib.Path(meta.basis_file).stem
        if basis_stem:
            allowed.add(basis_stem)
    if meta.entry_module:
        stem = pathlib.Path(meta.entry_module).stem
        if stem and stem != "__init__":
            allowed.add(stem)
    extra_imp = meta.extra.get("transfer_import_name")
    if isinstance(extra_imp, str) and extra_imp:
        allowed.add(extra_imp)
    elif meta.library_id == "graphlib_nx":
        allowed.add("graph_pkg")
    return allowed


def _extension_info(rep: ConditionalExtensionReport) -> dict[str, Any]:
    return {
        "mode": "frozen_base_conditional",
        "conditional_mdl_bits": int(rep.conditional_mdl_bits),
        "conditional_mdl_bits_exact": float(rep.conditional_mdl_bits_exact),
        "delta_mdl_bits_errnorm": int(rep.conditional_mdl_bits),
        "standalone_mdl_bits_errnorm": int(rep.standalone_mdl_bits),
        "ast_bits": float(rep.ast_bits),
        "literal_bits": float(rep.literal_bits),
        "base_ref_bits": float(rep.base_ref_bits),
        "new_symbol_bits": float(rep.new_symbol_bits),
        "base_dict_size": int(rep.base_dict_size),
        "num_base_refs": int(rep.num_base_refs),
        "referenced_base_symbols": list(rep.referenced_base_symbols),
        "private_base_refs": list(rep.private_base_refs),
        "delta_canon_ast_nodes": int(rep.ext_canon_ast_nodes),
        "ext_had_leading_docstring": bool(rep.ext_had_leading_docstring),
    }


def _extension_directory_info(modules: dict[str, ConditionalExtensionReport]) -> dict[str, Any]:
    reports = modules.values()
    exact = sum(rep.conditional_mdl_bits_exact for rep in reports)
    return {
        "mode": "frozen_base_conditional_family",
        "conditional_mdl_bits": math.ceil(exact),
        "conditional_mdl_bits_exact": round(exact, 6),
        "delta_mdl_bits_errnorm": math.ceil(exact),
        "standalone_mdl_bits_errnorm": sum(rep.standalone_mdl_bits for rep in reports),
        "base_dict_size": max((rep.base_dict_size for rep in reports), default=0),
        "num_base_refs": sum(rep.num_base_refs for rep in reports),
        "delta_canon_ast_nodes": sum(rep.ext_canon_ast_nodes for rep in reports),
        "per_module": {name: rep.to_dict() for name, rep in modules.items()},
    }


def run_transfer(
    lib_id: str,
    candidate_dir: pathlib.Path | str,
    extension_path: pathlib.Path | str,
    *,
    repo_root: pathlib.Path | str | None = None,
) -> tuple[dict[str, Any], int]:
    """Score a transfer extension (or family transfer directory) with frozen-base conditional
    coding + sandboxed transfer grading."""
    lib_id = PathSegment(lib_id)
    root = find_repo_root(repo_root, lib_id=lib_id, candidate_hint=candidate_dir)
    lib_dir = root / "libraries" / lib_id
    meta = load_metadata(lib_dir)
    entry = find_entry(lib_dir, candidate_dir)
    ext_path = pathlib.Path(os.path.abspath(extension_path))
    is_folder = meta.layout == "family" and ext_path.is_dir()
    if not is_folder and not ext_path.is_file():
        raise FileNotFoundError(f"Extension file not found: {ext_path}")

    core = check_entry(entry.path, meta)
    extension, flags = _read_extensions(ext_path, core, meta)
    flags.extend(core.refusals)
    if not extension and not flags:
        flags.append("no_transfer_python_files")
    allowed = _transfer_allowed_imports(meta)
    erased_core = core.erased
    erased_extensions: dict[str, str] = {}
    modules: dict[str, ConditionalExtensionReport] = {}
    if not flags:
        with _refusing_odd_source(flags):
            if meta.layout == "family":
                priced = score_family_extension(
                    core.files, extension, basis_file=meta.basis_file,
                    allowed_imports=allowed, public_api=meta.public_api,
                )
                modules = priced.modules
                erased_core, erased_extensions = priced.erased_family, priced.erased_modules
                # Extension names can change the family's joint renaming. Audit that exact text.
                core_flags = audit_entry(
                    erased_core, allowed_imports=set(meta.allowed_imports), basis=meta.basis_file
                )
                flags.extend(f"{name}:{flag}" for name, found in core_flags.items() for flag in found)
            else:
                for name, text in extension.items():
                    modules[name], erased_extensions[name] = prepare_extension(
                        erased_core, text, allowed_imports=allowed, public_api=set(meta.public_api) or None
                    )
            flags.extend(f"{name}:{flag}" for name, rep in modules.items() for flag in rep.ext_smuggling_flags)
    mdl_info = (
        _extension_directory_info(modules) if is_folder or not modules
        else _extension_info(next(iter(modules.values())))
    )
    mdl_info["ext_smuggling_flags"] = flags

    if flags:
        grade: dict[str, Any] = {
            "skipped": True,
            "skipped_reason": "static_gate_failed",
            "all_passed": False,
        }
        verdict = Verdict.FAILED
    elif not (root / "heldout" / lib_id / "oracle.py").is_file():
        grade = {"skipped": True, "skipped_reason": "heldout_absent", "all_passed": False}
        verdict = Verdict.PREVIEW
    else:
        check_suite(root, meta)
        with (
            materialize_erased_stage(erased_core) as stage_dir,
            materialize_erased_stage(erased_extensions) as ext_stage_dir,
        ):
            raw_grade, _ = _run_grade_subprocess(
                root,
                lib_id,
                stage_dir,
                mode="transfer",
                timeout_s=max(meta.oracle_timeout_s, 60.0),
                extension_path=ext_stage_dir if is_folder else ext_stage_dir / next(iter(erased_extensions)),
            )
        check_suite(root, meta)
        grade = _strip_transfer_private_diagnostics(raw_grade)
        if grade.get("skipped"):
            verdict = Verdict.PREVIEW
        elif grade.get("all_passed", False):
            verdict = Verdict.VERIFIED
        else:
            verdict = Verdict.FAILED

    report = {
        "library_id": lib_id,
        "candidate": entry.name,
        "extension": ext_path.name,
        "verdict": verdict.value,
        "mdl": mdl_info,
        "transfer_grade": grade,
        "passed": verdict is Verdict.VERIFIED,
    }
    return report, 1 if verdict is Verdict.FAILED else 0


def run_status(
    lib_id: str | None = None,
    *,
    repo_root: pathlib.Path | str | None = None,
) -> dict[str, Any]:
    lib_id = None if lib_id is None else PathSegment(lib_id)
    root = find_repo_root(repo_root, lib_id=lib_id)
    libs_root = root / "libraries"

    if lib_id is not None:
        lib_dir = libs_root / lib_id
        meta = load_metadata(lib_dir)
        st = load_status(lib_dir)
        return {
            "library_id": lib_id,
            "metadata": meta.to_dict(),
            "status": st.to_dict() if st is not None else None,
        }

    libraries_summary: list[dict[str, Any]] = []
    if libs_root.is_dir():
        for entry in sorted(libs_root.iterdir()):
            if not entry.is_dir() or not (entry / "metadata.json").is_file():
                continue
            meta = load_metadata(entry)
            st = load_status(entry)
            best = st.current_best if st is not None else None
            base_bits = st.baseline.get("total_mdl_bits_errnorm") if st is not None else None
            lib_entry: dict[str, Any] = {
                "library_id": meta.library_id,
                "title": meta.title,
                "layout": meta.layout,
                "oracle_kind": meta.oracle_kind,
                "heldout_commitment_sha256": meta.heldout_commitment_sha256,
                "baseline_bits": base_bits,
                "best_candidate": best["candidate"] if best else None,
                "best_tree_sha256": best.get("tree_sha256", "") if best else None,
                "best_bits": best["total_mdl_bits_errnorm"] if best else None,
                "delta_vs_baseline_pct": best["delta_vs_baseline_pct"] if best else None,
                "speed_ratio": best["speed_ratio"] if best else None,
                "peak_mem_ratio": best.get("peak_mem_ratio") if best else None,
                "surviving_mutants": best.get("surviving_mutants") if best else None,
                "active_breaker_regressions": st.active_breaker_regressions if st else 0,
                "pareto_count": len(st.pareto_frontier) if st else 0,
            }
            if best and best.get("basis_mdl_bits") is not None:
                lib_entry["basis_mdl_bits"] = best["basis_mdl_bits"]
                lib_entry["marginal_member_bits"] = best.get("marginal_member_bits")
                lib_entry["joint_package_mdl_bits"] = best.get("joint_package_mdl_bits")
            libraries_summary.append(lib_entry)

    return {"repo_root": str(root), "libraries": libraries_summary}


def pose_library(
    lib_id: str,
    *,
    title: str,
    description: str = "",
    layout: str = "package",
    oracle_kind: str = "local_reference",
    oracle_module: str | None = None,
    repo_root: pathlib.Path | str | None = None,
) -> pathlib.Path:
    """Scaffold a new clean library skeleton under `libraries/<lib_id>/`.

    The author still has to fill in the parts marked `TODO` in its metadata. The maintainer adds the
    private tests, their hash and the board files.
    """
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,48}", lib_id):
        raise UnsafeText(f"Invalid library_id {lib_id!r}: use lowercase letters, digits, underscores")
    if layout not in ("package", "module", "family"):
        raise ValueError(f"layout must be 'package', 'module', or 'family', got {layout!r}")
    if oracle_kind not in ("local_reference", "stdlib"):
        raise ValueError(f"oracle_kind must be 'local_reference' or 'stdlib', got {oracle_kind!r}")
    if oracle_kind == "stdlib" and not oracle_module:
        raise ValueError("oracle_module is required when oracle_kind='stdlib'")

    root = find_repo_root(repo_root)
    lib_dir = root / "libraries" / lib_id
    if lib_dir.exists():
        raise FileExistsError(f"Library directory already exists: {lib_dir}")

    member_mods: tuple[SourceFile, ...]
    req_files: tuple[str, ...]
    if layout == "family":
        entry_mod = "basis.py"
        member_mods = (SourceFile("member_a.py"),)
        req_files = ("basis.py", "member_a.py")
    elif layout == "package":
        entry_mod = "__init__.py"
        member_mods = ()
        req_files = ("__init__.py",)
    else:
        entry_mod = f"{lib_id}.py"
        member_mods = ()
        req_files = (entry_mod,)
    baseline_name = "gen0_stdlib" if oracle_kind == "stdlib" else "gen0_baseline"

    license_notes = "TODO: the license of the code in this folder."
    provenance = "TODO: who wrote this code, or which project and version it was taken from."
    correct = "the code in `reference/`"
    if oracle_kind == "stdlib":
        license_notes += " Code taken from CPython is under the PSF License Version 2."
        provenance = f"TODO: which parts of Python's `{oracle_module}` were taken, and from which version."
        correct = f"Python's own `{oracle_module}` module"

    meta = TargetMetadata(
        library_id=PathSegment(lib_id),
        title=OneLine(title),
        description=description or f"Compression benchmark target for {title}.",
        layout=layout,
        oracle_kind=oracle_kind,
        oracle_module=oracle_module,
        entry_module=SourceFile(entry_mod),
        basis_file=SourceFile("basis.py"),
        member_modules=member_mods,
        required_files=req_files,
        allowed_imports=("collections", "functools", "itertools", "math", "typing"),
        baseline_candidate=PathSegment(baseline_name),
        public_api=("identity",),
        license_notes=license_notes,
        provenance=provenance,
    )
    (lib_dir / "archive" / baseline_name).mkdir(parents=True)
    (lib_dir / "tests_public").mkdir()
    if oracle_kind == "local_reference":
        (lib_dir / "reference").mkdir()
    save_metadata(lib_dir, meta)

    # Of what the author typed, only the id goes into a file of code.
    starter_src = (
        f'"""Baseline implementation for {lib_id}."""\n\n'
        "from __future__ import annotations\n\n\n"
        "def identity(x):\n"
        "    return x\n"
    )
    if layout == "family":
        basis_starter = f'"""Shared basis for {lib_id}."""\n\nfrom __future__ import annotations\n'
        (lib_dir / "archive" / baseline_name / "basis.py").write_text(basis_starter, encoding="utf-8")
        (lib_dir / "archive" / baseline_name / "member_a.py").write_text(starter_src, encoding="utf-8")
        if oracle_kind == "local_reference":
            (lib_dir / "reference" / "basis.py").write_text(basis_starter, encoding="utf-8")
            (lib_dir / "reference" / "member_a.py").write_text(starter_src, encoding="utf-8")
    else:
        (lib_dir / "archive" / baseline_name / entry_mod).write_text(starter_src, encoding="utf-8")
        if oracle_kind == "local_reference":
            (lib_dir / "reference" / entry_mod).write_text(starter_src, encoding="utf-8")

    if layout == "family":
        conftest_src = (
            f'"""Pytest fixture loading family candidate for {lib_id} via KOLMOLIB_CANDIDATE_DIR."""\n\n'
            "from __future__ import annotations\n\n"
            "import importlib.util\n"
            "import os\n"
            "import pathlib\n"
            "import sys\n"
            "import types\n\n"
            "import pytest\n\n"
            "ROOT = pathlib.Path(__file__).resolve().parent.parent\n"
            f'DEFAULT_DIR = ROOT / "archive" / "{baseline_name}"\n\n\n'
            "@pytest.fixture(scope='session')\n"
            "def pkg() -> types.ModuleType:\n"
            '    target_dir = pathlib.Path(os.environ.get("KOLMOLIB_CANDIDATE_DIR", str(DEFAULT_DIR))).resolve()\n'
            '    sys.modules.pop("basis", None)\n'
            '    b_spec = importlib.util.spec_from_file_location("basis", str(target_dir / "basis.py"))\n'
            "    assert b_spec is not None and b_spec.loader is not None\n"
            "    b_mod = importlib.util.module_from_spec(b_spec)\n"
            '    sys.modules["basis"] = b_mod\n'
            "    b_spec.loader.exec_module(b_mod)\n"
            '    m_spec = importlib.util.spec_from_file_location("_kolmolib_target", str(target_dir / "member_a.py"))\n'
            "    assert m_spec is not None and m_spec.loader is not None\n"
            "    m_mod = importlib.util.module_from_spec(m_spec)\n"
            '    sys.modules["_kolmolib_target"] = m_mod\n'
            "    m_spec.loader.exec_module(m_mod)\n"
            "    return m_mod\n"
        )
    else:
        if layout == "package":
            loader_body = (
                '    init_file = target_dir / "__init__.py"\n'
                '    spec = importlib.util.spec_from_file_location(\n'
                '        "_kolmolib_target", str(init_file), submodule_search_locations=[str(target_dir)]\n'
                "    )\n"
            )
        else:
            loader_body = (
                f'    mod_file = target_dir / "{entry_mod}"\n'
                '    spec = importlib.util.spec_from_file_location("_kolmolib_target", str(mod_file))\n'
            )

        conftest_src = (
            f'"""Pytest fixture loading candidate for {lib_id} via KOLMOLIB_CANDIDATE_DIR."""\n\n'
            "from __future__ import annotations\n\n"
            "import importlib.util\n"
            "import os\n"
            "import pathlib\n"
            "import sys\n"
            "import types\n\n"
            "import pytest\n\n"
            "ROOT = pathlib.Path(__file__).resolve().parent.parent\n"
            f'DEFAULT_DIR = ROOT / "archive" / "{baseline_name}"\n\n\n'
            "@pytest.fixture(scope='session')\n"
            "def pkg() -> types.ModuleType:\n"
            '    target_dir = pathlib.Path(os.environ.get("KOLMOLIB_CANDIDATE_DIR", str(DEFAULT_DIR))).resolve()\n'
            '    for k in [k for k in sys.modules if k == "_kolmolib_target" or k.startswith("_kolmolib_target.")]:\n'
            "        del sys.modules[k]\n"
            + loader_body
            + "    assert spec is not None and spec.loader is not None\n"
            "    mod = importlib.util.module_from_spec(spec)\n"
            '    sys.modules["_kolmolib_target"] = mod\n'
            "    spec.loader.exec_module(mod)\n"
            "    return mod\n"
        )
    (lib_dir / "tests_public" / "conftest.py").write_text(conftest_src, encoding="utf-8")
    (lib_dir / "tests_public" / f"test_{lib_id}_public.py").write_text(
        f'"""Public tests for {lib_id}."""\n\n'
        "from __future__ import annotations\n\n\n"
        "def test_smoke(pkg):\n"
        "    assert pkg.identity(42) == 42\n",
        encoding="utf-8",
    )
    (lib_dir / "tests_public" / "test_breaker_regressions.py").write_text(
        '"""Permanent adversarial Breaker regression tests (auto-appended by `kolmolib break`)."""\n\n'
        "from __future__ import annotations\n\n"
        "import pytest\n",
        encoding="utf-8",
    )
    (lib_dir / "join.txt").write_text(
        f"""KENOSIS / {lib_id}

{meta.description}

Shorten this library without changing what it does. An entry must behave like
{correct}. `metadata.json` lists the public names
(`public_api`) and the modules an entry may import (`allowed_imports`). The
main join.txt explains how to take part.

COMPRESSOR

Start by scoring the baseline on the public tests.

  python3 -m kolmolib score {lib_id} libraries/{lib_id}/archive/{baseline_name} --public-only

Copy the baseline into a new folder under libraries/{lib_id}/archive/
and shorten the copy. Repeat the command with the new folder name in
place of {baseline_name}.

BREAKER

Find an input that an entry gets wrong. Write a short pytest file
(`def test_example(pkg): ...`) using only the public names. It must pass
on the reference and baseline. Once there is another entry, try your
test against it with the --preview option. See the command syntax with

  python3 -m kolmolib break --help

Never change the baseline or another entry. Work in a new folder.
""",
        encoding="utf-8",
    )

    return lib_dir

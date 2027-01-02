"""Give up files and sockets for good, before any submitted code runs.

`restrict` confines the calling process and everything it starts later. It needs
no root, no container and no extra package, only two features of Linux:

- Landlock (5.13 and later) refuses to open, list or change any file outside the
  given paths. It also denies TCP (6.7) and confines signals (6.12), and it stops
  the process from tracing anything outside its own sandbox.
- A seccomp filter refuses every new socket. Landlock lets a process connect to a
  unix socket by its path, and a session bus or a terminal multiplexer behind one
  would run commands for it outside the sandbox.

Neither can be undone, and both pass on through `exec`. Files that are already
open keep working, so the caller must hold none that submitted code should not use.

`limit` caps the memory, processor time and file size of the calling process, and
lets it start no other. It needs neither feature, so it holds in every process that
runs submitted code, also where nothing is private and `restrict` is not used.

The Landlock implementation is adapted from the original Kenosis prototype.
Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import os
import platform
import resource
import signal
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


class ConfinementError(Exception):
    """A process could not be confined, so submitted code must not run in it."""


# ----------------------------------------- Landlock
# The system calls have the same numbers on every architecture that has them.
_SYS_CREATE_RULESET = 444
_SYS_ADD_RULE = 445
_SYS_RESTRICT_SELF = 446
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_PDEATHSIG = 1

_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_ALL_OF_ABI_1 = (1 << 13) - 1
_FS_REFER = 1 << 13  # ABI 2
_FS_TRUNCATE = 1 << 14  # ABI 3
_FS_IOCTL_DEV = 1 << 15  # ABI 5
_NET_BIND_AND_CONNECT_TCP = 0b11  # ABI 4
_SCOPE_ABSTRACT_UNIX_SOCKET_AND_SIGNAL = 0b11  # ABI 6

_FS_READ = _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR
_FS_OF_A_FILE = _FS_EXECUTE | _FS_WRITE_FILE | _FS_READ_FILE | _FS_TRUNCATE | _FS_IOCTL_DEV


def _libc() -> Any:
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def _check(result: int, what: str) -> int:
    if result < 0:
        import ctypes

        raise ConfinementError(f"{what} failed: {os.strerror(ctypes.get_errno())}")
    return result


def landlock_abi() -> int:
    """The kernel's Landlock version, or 0 where Landlock is not available."""
    import ctypes

    if platform.system() != "Linux":
        return 0
    version = _libc().syscall(
        _SYS_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(_CREATE_RULESET_VERSION)
    )
    return max(0, version)


def _restrict_files(libc: Any, read: Iterable[str], write: Iterable[str]) -> None:
    import ctypes

    abi = landlock_abi()
    handled = _FS_ALL_OF_ABI_1
    handled |= _FS_REFER if abi >= 2 else 0
    handled |= _FS_TRUNCATE if abi >= 3 else 0
    handled |= _FS_IOCTL_DEV if abi >= 5 else 0
    attributes = struct.pack("Q", handled)
    if abi >= 4:
        attributes += struct.pack("Q", _NET_BIND_AND_CONNECT_TCP)
    if abi >= 6:
        attributes += struct.pack("Q", _SCOPE_ABSTRACT_UNIX_SOCKET_AND_SIGNAL)
    ruleset = _check(
        libc.syscall(
            _SYS_CREATE_RULESET, attributes, ctypes.c_size_t(len(attributes)), ctypes.c_uint32(0)
        ),
        "landlock_create_ruleset",
    )
    try:
        for paths, rights in ((read, _FS_READ), (write, handled)):
            for path in paths:
                try:
                    beneath = os.open(path, os.O_PATH | os.O_CLOEXEC)
                except FileNotFoundError:
                    continue
                try:
                    allowed = rights & handled & (~0 if os.path.isdir(path) else _FS_OF_A_FILE)
                    rule = struct.pack("=Qi", allowed, beneath)
                    _check(
                        libc.syscall(
                            _SYS_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(_RULE_PATH_BENEATH),
                            rule, ctypes.c_uint32(0),
                        ),
                        f"landlock_add_rule({path})",
                    )
                finally:
                    os.close(beneath)
        _check(
            libc.syscall(_SYS_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0)),
            "landlock_restrict_self",
        )
    finally:
        os.close(ruleset)


# ----------------------------------------- Seccomp
@dataclass(frozen=True)
class _Machine:
    audit_arch: int
    socket: int  # the number of the `socket` system call


_MACHINES: dict[str, _Machine] = {
    "x86_64": _Machine(audit_arch=0xC000003E, socket=41),
    "aarch64": _Machine(audit_arch=0xC00000B7, socket=198),
}
_SYS_IO_URING_SETUP = 425  # it can open sockets of its own; the number is the same everywhere
_X32_CALLS = 0x40000000  # x86-64 accepts a second set of numbers from here on

_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2
_LOAD, _IF_EQUAL, _IF_AT_LEAST, _RETURN = 0x20, 0x15, 0x35, 0x06
_NUMBER_OFFSET, _ARCH_OFFSET = 0, 4
_ALLOW, _KILL, _REFUSE = 0x7FFF0000, 0x80000000, 0x00050000 | 13  # 13 is EACCES


def _refuse_sockets(libc: Any) -> None:
    import ctypes

    machine = _MACHINES[platform.machine()]
    # Each step is (operation, steps to skip if true, steps to skip if false, operand).
    steps = (
        (_LOAD, 0, 0, _ARCH_OFFSET),
        (_IF_EQUAL, 0, 5, machine.audit_arch),
        (_LOAD, 0, 0, _NUMBER_OFFSET),
        (_IF_AT_LEAST, 3, 0, _X32_CALLS),
        (_IF_EQUAL, 3, 0, machine.socket),
        (_IF_EQUAL, 2, 0, _SYS_IO_URING_SETUP),
        (_RETURN, 0, 0, _ALLOW),
        (_RETURN, 0, 0, _KILL),
        (_RETURN, 0, 0, _REFUSE),
    )
    code = b"".join(struct.pack("HBBI", *step) for step in steps)
    buffer = ctypes.create_string_buffer(code, len(code))

    class Program(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("steps", ctypes.c_void_p)]

    program = Program(len(steps), ctypes.addressof(buffer))
    _check(
        libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(program), 0, 0),
        "prctl(PR_SET_SECCOMP)",
    )


# ----------------------------------------- Public
_MEMORY_BYTES = 2 << 30
_PROCESSOR_SECONDS = 600


def limit(file_bytes: int = 0) -> None:
    """Let this process use at most 2 GiB of memory, 10 minutes of processor time and `file_bytes` in
    any one file, and start no other process. It cannot raise a limit again."""
    for kind, most in (
        (resource.RLIMIT_AS, _MEMORY_BYTES),
        (resource.RLIMIT_CPU, _PROCESSOR_SECONDS),
        (resource.RLIMIT_FSIZE, file_bytes),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NPROC, 0),
    ):
        _, already = resource.getrlimit(kind)
        most = most if already == resource.RLIM_INFINITY else min(most, already)
        try:
            resource.setrlimit(kind, (most, most))
        except (OSError, ValueError):  # macOS has no such limit on memory, and only previews run there
            if platform.system() == "Linux":
                raise


def check_available() -> None:
    """Raise `ConfinementError` where `restrict` cannot work."""
    if landlock_abi() < 1:
        raise ConfinementError("submitted code can only be confined by Linux 5.13 or later with Landlock")
    if platform.machine() not in _MACHINES:
        raise ConfinementError(f"no socket filter is written for {platform.machine()}")


def end_with_parent() -> None:
    """Have the kernel kill this process when the one that started it ends, however it ends."""
    _check(_libc().prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0), "prctl(PR_SET_PDEATHSIG)")


def restrict(read: Iterable[str] = (), write: Iterable[str] = ()) -> None:
    """Confine this process: read only under `read` and `write`, change only under `write`, open no
    socket. If it raises, the process is not confined."""
    check_available()
    libc = _libc()
    _check(libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), "prctl(PR_SET_NO_NEW_PRIVS)")
    _restrict_files(libc, read, write)
    _refuse_sockets(libc)

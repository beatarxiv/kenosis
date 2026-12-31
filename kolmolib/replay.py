"""Reproduce the public part of a leader's score without changing the board."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from kolmolib.board import CandidateRecord, PathSegment, Verdict, load_status
from kolmolib.runner import find_repo_root, run_score


class Issue(StrEnum):
    MISSING_LIBRARY = "missing_library"
    INVALID_LIBRARY = "invalid_library"
    MISSING_BOARD = "missing_board"
    INVALID_BOARD = "invalid_board"
    NO_LEADER = "no_leader"
    MISSING_ENTRY = "missing_entry"
    BITS = "total_mdl_bits_errnorm"
    SOURCE = "tree_sha256"
    ERASED = "erased_tree_sha256"
    STATIC_CHECK = "static_check"
    PUBLIC_TESTS = "public_tests"
    PYTEST_UNAVAILABLE = "pytest_not_installed"


@dataclass(frozen=True)
class Measurement:
    total_mdl_bits_errnorm: int
    tree_sha256: str
    erased_tree_sha256: str


@dataclass(frozen=True)
class Replay:
    library_id: PathSegment
    issues: tuple[Issue, ...]
    candidate: PathSegment | None = None
    published: Measurement | None = None
    measured: Measurement | None = None
    tests_passed: int = 0

    def summary(self) -> str:
        label = f"{self.library_id}/{self.candidate}" if self.candidate else self.library_id
        if self.issues:
            why = ", ".join(self.issues)
            if Issue.PYTEST_UNAVAILABLE in self.issues:
                why += " (install pytest in a virtual environment)"
            return f"FAIL  {label}  {why}"
        assert self.measured is not None
        return f"MATCH {label}  {self.measured.total_mdl_bits_errnorm} bits  {self.tests_passed} public tests"


def _leader(root: Path, library: PathSegment) -> Replay:
    folder = root / "libraries" / library
    if folder.is_symlink() or not (folder / "metadata.json").is_file():
        return Replay(library, (Issue.MISSING_LIBRARY,))
    if (folder / "metadata.json").is_symlink() or (folder / "status.json").is_symlink():
        return Replay(library, (Issue.INVALID_LIBRARY,))
    try:
        board = load_status(folder)
        if board is None:
            return Replay(library, (Issue.MISSING_BOARD,))
        row = board.current_best
        if not row:
            return Replay(library, (Issue.NO_LEADER,))
        if (
            board.library_id != library or row["verdict"] != Verdict.VERIFIED
            or row.get("public_only") or row.get("broken_by_breaker")
        ):
            return Replay(library, (Issue.INVALID_BOARD,))
        name = PathSegment(row["candidate"])
        bits = row["total_mdl_bits_errnorm"]
        source, erased = row["tree_sha256"], row["erased_tree_sha256"]
        if type(bits) is not int or not all(isinstance(d, str) and len(d) == 64 for d in (source, erased)):
            return Replay(library, (Issue.INVALID_BOARD,))
        published = Measurement(bits, source, erased)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return Replay(library, (Issue.INVALID_BOARD,))

    entry = folder / "archive" / name
    if entry.parent.is_symlink() or entry.is_symlink() or not entry.is_dir():
        return Replay(library, (Issue.MISSING_ENTRY,), name, published)

    try:
        data, code = run_score(library, entry, repo_root=root, public_only=True, record=False, skip_mutation=True)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return Replay(library, (Issue.INVALID_LIBRARY,), name, published)
    score = CandidateRecord.from_dict(data)
    measured = Measurement(score.total_mdl_bits_errnorm, score.tree_sha256, score.erased_tree_sha256)
    issues = []
    if measured.total_mdl_bits_errnorm != published.total_mdl_bits_errnorm:
        issues.append(Issue.BITS)
    if measured.tree_sha256 != published.tree_sha256:
        issues.append(Issue.SOURCE)
    if measured.erased_tree_sha256 != published.erased_tree_sha256:
        issues.append(Issue.ERASED)
    # Accepted Breaker regressions can increase the number of tests since publication.
    passed = score.public_tests["passed"]
    if not score.smuggling_clean:
        issues.append(Issue.STATIC_CHECK)
    elif score.public_tests.get("skipped_reason") == Issue.PYTEST_UNAVAILABLE:
        issues.append(Issue.PYTEST_UNAVAILABLE)
    elif code or score.verdict != Verdict.PREVIEW or not score.public_tests["all_passed"] or not passed:
        issues.append(Issue.PUBLIC_TESTS)
    return Replay(library, tuple(issues), name, published, measured, passed)


def replay(lib_id: str | None = None, *, repo_root: Path | None = None) -> list[Replay]:
    """Replay one library or all libraries, including those missing a board or metadata."""
    library = PathSegment(lib_id) if lib_id is not None else None
    root = find_repo_root(repo_root, lib_id=library)
    if library is not None:
        return [_leader(root, library)]
    names = {
        PathSegment(path.parent.name)
        for filename in ("metadata.json", "status.json")
        for path in (root / "libraries").glob(f"*/{filename}")
    }
    return [_leader(root, name) for name in sorted(names)]

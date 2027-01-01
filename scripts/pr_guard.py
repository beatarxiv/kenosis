#!/usr/bin/env python3
"""Check that a pull request changes only the files its author may change.

CI runs the base branch's copy of this script, so a pull request cannot change the rules that judge
it. The script asks git what merging the pull request would change. It never runs or checks out the
pull request's files.

To check your own branch before you open a pull request:

    python3 scripts/pr_guard.py --base origin/main --head HEAD

Standard library only (Python 3.10+). Needs git 2.38 or later. Exits 0 when every change is allowed,
and 1 when one is not or when the two branches conflict.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

REPO_DEFAULT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DEFAULT))
from kolmolib.board import PathSegment, SourceFile, UnsafeText  # noqa: E402

MAINTAINER_LABEL = "maintainer-change"
BOARD_LABEL = "maintainer-board-update"


class Conflict(Exception):
    """Two commits cannot be merged until somebody resolves a conflict between them."""


class Who(Enum):
    """Who may make a change."""

    ANYONE = "anyone"
    MAINTAINER = "maintainer"
    BOARD = "board"
    NOBODY = "nobody"


@dataclass(frozen=True)
class Change:
    """One file that a pull request adds, edits or deletes."""

    path: str
    is_new: bool
    mode: str
    blob: str


@dataclass(frozen=True, order=True)
class Entry:
    library: PathSegment
    name: PathSegment


@dataclass(frozen=True)
class Counterexample:
    library: PathSegment
    target: PathSegment | None
    filename: SourceFile
    blob: str


@dataclass(frozen=True)
class Review:
    decisions: dict[str, Who]
    entries: dict[Entry, dict[str, str]]  # relative path to blob id
    counterexamples: tuple[Counterexample, ...]


def is_private(path: str) -> bool:
    """Say whether a file must stay out of git: held-out suites, private notes and generated files.

    A file named `heldout` counts too, and so does a folder with the name of a private note. To check
    one out, git deletes the private files in its way, and it does not warn because they are ignored.
    Letter case is ignored, because some file systems ignore it.
    """
    parts = PurePosixPath(path.lower()).parts
    match parts:
        case ("heldout", "readme.md"):
            return False
        case ("experiments" | "heldout" | "site", *_) | ("docs",):
            return True
        case ("docs", name, *_) if fnmatchcase(name, "review_*.md"):
            return True
    return any(part.endswith(".local.md") or part == ".board.lock" for part in parts)


def _git(repo: Path, *args: str) -> list[str]:
    """Run a git command that ends each item with a NUL byte, and return the items."""
    done = subprocess.run(["git", "-C", str(repo), *args], stdout=subprocess.PIPE, check=True)
    return os.fsdecode(done.stdout).split("\0")[:-1]


def _merge(repo: Path, base: str, head: str) -> str:
    """Merge `head` into `base` without touching the checkout, and return the resulting tree."""
    try:
        [tree] = _git(repo, "merge-tree", "--write-tree", "-z", base, head)
    except subprocess.CalledProcessError as error:
        if error.returncode == 1:
            raise Conflict from error
        raise
    return tree


def _changes(repo: Path, before: str, after: str) -> list[Change]:
    """List how two trees differ. A rename counts as a deletion and an addition."""
    fields = _git(repo, "diff", "--raw", "--no-abbrev", "--no-renames", "-z", before, after, "--")
    changes = []
    for info, path in zip(fields[::2], fields[1::2], strict=True):
        _, mode, _, blob, status = info.split()
        changes.append(Change(path, status == "A", mode, blob))
    return changes


def _files(repo: Path, commit: str) -> list[str]:
    """List every file in `commit`."""
    return _git(repo, "ls-tree", "-r", "-z", "--name-only", commit)


def review(repo: Path, base: str, head: str) -> Review:
    """Decide permissions and identify the exact files to score from one synthetic merge.

    A diff from a merge base can miss a deletion when there are several merge bases. Private paths
    in the head count even if merging leaves them out, since checkout would write them.
    """
    decisions = {path: Who.NOBODY for path in _files(repo, head) if is_private(path)}
    entries: dict[Entry, dict[str, str]] = {}
    counterexamples: list[Counterexample] = []
    libraries: set[str] = set()
    archived: set[tuple[str, str]] = set()
    for path in _files(repo, base):
        match PurePosixPath(path).parts:
            case ("libraries", library, "metadata.json"):
                libraries.add(library)
            case ("libraries", library, "archive", name, *_):
                archived.add((library, name.casefold()))

    for change in _changes(repo, base, _merge(repo, base, head)):
        path = change.path
        if is_private(path):
            decisions[path] = Who.NOBODY
            continue
        parts = PurePosixPath(path).parts
        match tuple(part.casefold() for part in parts):
            case ("libraries", _, "history.jsonl" | "status.json", *_):
                decisions[path] = Who.BOARD
                continue

        decisions[path] = Who.MAINTAINER
        match parts:
            case ("libraries", library, "breakers", *tail) if library in libraries and change.is_new:
                # Only new, standalone proposals. Never let a label skip verification.
                decisions[path] = Who.NOBODY
                if change.mode != "100644" or len(tail) not in (1, 2):
                    continue
                try:
                    filename = SourceFile(tail[-1])
                    target = PathSegment(tail[0]) if len(tail) == 2 else None
                    proposal = Counterexample(PathSegment(library), target, filename, change.blob)
                except UnsafeText:
                    continue
                if filename in {"__init__.py", "conftest.py"}:
                    continue
                counterexamples.append(proposal)
                decisions[path] = Who.ANYONE
            case ("libraries", library, "archive", name, *source) if library in libraries:
                if (library, name.casefold()) in archived:
                    continue
                # Never score a subset of a new entry, even with a maintainer label.
                decisions[path] = Who.NOBODY
                if not source or not change.is_new or change.mode != "100644":
                    continue
                try:
                    entry = Entry(PathSegment(library), PathSegment(name))
                    SourceFile(source[-1])
                except UnsafeText:
                    continue
                if any(not d.isascii() or not d.isidentifier() or d == "__pycache__" for d in source[:-1]):
                    continue
                entries.setdefault(entry, {})["/".join(source)] = change.blob
                decisions[path] = Who.ANYONE
    return Review(decisions, entries, tuple(counterexamples))


def judge(repo: Path, base: str, head: str) -> dict[str, Who]:
    return review(repo, base, head).decisions


def parse_labels(text: str) -> frozenset[str]:
    labels = json.loads(text)
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise ValueError("expected a list of label names")
    return frozenset(labels)


def allowed(reviewed: Review, labels: frozenset[str]) -> bool:
    permitted = {Who.ANYONE}
    if MAINTAINER_LABEL in labels:
        permitted.add(Who.MAINTAINER)
    if BOARD_LABEL in labels:
        permitted.add(Who.BOARD)
    refused = {path: who for path, who in reviewed.decisions.items() if who not in permitted}
    for path, who in refused.items():
        reason = {
            Who.NOBODY: "private or generated path, or invalid entry file",
            Who.MAINTAINER: f"requires the {MAINTAINER_LABEL} label",
            Who.BOARD: f"requires the {BOARD_LABEL} label",
        }[who]
        # Quote line breaks so a filename cannot introduce a workflow command.
        print(f"::error::{path!r}: {reason}", file=sys.stderr)
    return not refused


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check which files a pull request changes.")
    parser.add_argument("--base", required=True, help="Latest commit of the branch it would be merged into.")
    parser.add_argument("--head", required=True, help="Latest commit of the pull request.")
    parser.add_argument("--labels", type=parse_labels, default="[]", help="Its labels, as a JSON list.")
    parser.add_argument("--repo", type=Path, default=REPO_DEFAULT, help="Repository to read.")
    args = parser.parse_args(argv)

    try:
        reviewed = review(args.repo, args.base, args.head)
    except Conflict:
        print("::error::Resolve conflicts with the base branch before submitting.", file=sys.stderr)
        return 1
    return 0 if allowed(reviewed, args.labels) else 1


if __name__ == "__main__":
    raise SystemExit(main())

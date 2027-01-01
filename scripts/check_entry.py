#!/usr/bin/env python3
"""Check a pull request that submits an entry: which files it changes, then its score.

    python3 scripts/check_entry.py guard <base> <head>
    python3 scripts/check_entry.py score <base> <head>
    python3 scripts/check_entry.py grade <base> <head>

Run it from a checkout of <base>. The submitted files are read out of Git and are never
checked out, so the scorer, the tests and this script always come from <base>.

Contributors can add new archive entries and new Breaker tests. CI previews a test
against the current leader or the entry named by its parent directory. A maintainer
opens other files with a label, passed as a JSON list in PR_LABELS_JSON:

    maintainer-change        any file except board records and private files
    maintainer-board-update  libraries/*/status.json and libraries/*/history.jsonl

No label opens held-out tests, experiments, review notes, site/ or local files.

CI uses guard and score. After review, a maintainer can use grade in a trusted base
checkout with the committed private suites. It accepts only new entries, ignores
labels and leaves the board unchanged. No command records a result.

Exit codes: 0 passed, 1 the entry was rejected, 2 the check itself could not run.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from enum import Enum, IntEnum
from pathlib import Path

from pr_guard import REPO_DEFAULT, Conflict, Counterexample, Entry, allowed, parse_labels, review

from kolmolib.board import CandidateRecord, PathSegment, Verdict, load_metadata, load_status
from kolmolib.breaker import MAX_TEST_FILE_BYTES, submit_counterexample
from kolmolib.confinement import ConfinementError
from kolmolib.python313 import GRADING_VERSION
from kolmolib.runner import MAX_SOURCE_BYTES, MAX_SOURCE_FILES, run_score


class Command(Enum):
    GUARD = "guard"
    SCORE = "score"
    GRADE = "grade"


class Outcome(IntEnum):
    PASSED = 0
    REJECTED = 1
    ERROR = 2


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO_DEFAULT, stdout=subprocess.PIPE, check=True).stdout


def score_entry(entry: Entry, files: dict[str, str], command: Command) -> Outcome:
    label = f"{entry.library}/{entry.name}"
    private = command is Command.GRADE
    if private:
        meta = load_metadata(REPO_DEFAULT / "libraries" / entry.library)
        oracle_path = REPO_DEFAULT / "heldout" / entry.library / "oracle.py"
        if not meta.heldout_commitment_sha256 or not oracle_path.is_file():
            print(f"ERROR {label}: grading requires the committed private suite", file=sys.stderr)
            return Outcome.ERROR
    if len(files) > MAX_SOURCE_FILES or sum(
        int(git("cat-file", "-s", blob)) for blob in files.values()
    ) > MAX_SOURCE_BYTES:
        print(f"REJECTED {label}: entry exceeds the source limits")
        return Outcome.REJECTED

    with tempfile.TemporaryDirectory(prefix="kolmolib_entry_") as tmp:
        entry_dir = Path(tmp) / entry.name
        for name, blob in files.items():
            target = entry_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(git("cat-file", "blob", blob))
        result, code = run_score(
            entry.library, entry_dir, repo_root=REPO_DEFAULT,
            public_only=not private, record=False, skip_mutation=not private,
        )

    report = CandidateRecord.from_dict(result)
    tests = report.public_tests
    if private and report.public_only:
        print(f"ERROR {label}: private grading was unavailable", file=sys.stderr)
        return Outcome.ERROR
    if report.smuggling_clean and tests.get("skipped_reason"):
        print(f"ERROR {label}: could not run the public tests")
        return Outcome.ERROR
    passed = (
        code == 0 and report.verdict == (Verdict.VERIFIED if private else Verdict.PREVIEW)
        and report.smuggling_clean
        and tests["all_passed"] and tests["passed"] > 0 and not tests.get("skipped")
    )
    outcome = Outcome.PASSED if passed else Outcome.REJECTED
    # Never echo text produced by the entry into a workflow command.
    print(
        f"{outcome.name} {label}: {report.total_mdl_bits_errnorm} bits "
        f"({report.delta_vs_baseline_pct:+.2f}% against the baseline), "
        f"{tests['passed']} passed, {tests['failed']} failed, {tests['errors']} errors"
    )
    if private:
        oracle, bench = report.oracle_summary, report.speed_mem
        print(
            f"Private grade: {report.verdict}. {oracle['passed']}/{oracle['total']} private tests passed. "
            f"Speed gate passed: {bench.get('pass_speed_gate', False)}. "
            f"Memory gate passed: {bench.get('pass_mem_gate', False)}."
        )
        print(f"Board unchanged. Source SHA-256: {report.tree_sha256}")
    elif not passed:
        print(f"Replay with python3 -m kolmolib score {entry.library} libraries/{entry.library}/archive/{entry.name} "
              "--public-only")
    return outcome


def preview_counterexample(proposal: Counterexample) -> Outcome:
    """Check the proposed Git blob against the trusted base without recording it."""
    library = REPO_DEFAULT / "libraries" / proposal.library
    board = load_status(library)
    if not board:
        return Outcome.ERROR
    target = proposal.target
    if target is None:
        if not board.current_best:
            return Outcome.REJECTED
        target = PathSegment(board.current_best["candidate"])
    if target == load_metadata(library).baseline_candidate or not any(
        row["candidate"] == target and not row.get("broken_by_breaker")
        and row["verdict"] == Verdict.VERIFIED for row in board.leaderboard
    ):
        print(f"REJECTED {proposal.library}/{target}: choose an active entry other than the baseline")
        return Outcome.REJECTED
    if int(git("cat-file", "-s", proposal.blob)) > MAX_TEST_FILE_BYTES:
        print(f"REJECTED {proposal.filename}: test exceeds the size limit")
        return Outcome.REJECTED
    with tempfile.TemporaryDirectory(prefix="kenosis_breaker_") as tmp:
        test = Path(tmp) / proposal.filename
        test.write_bytes(git("cat-file", "blob", proposal.blob))
        report, code = submit_counterexample(library, target, test, preview=True)
    outcome = Outcome.PASSED if code == 0 and report["would_accept"] else Outcome.REJECTED
    print(f"{outcome.name} {proposal.library}/{target} with {proposal.filename}")
    return outcome


def main(argv: list[str]) -> Outcome:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return Outcome.ERROR
    action, base, head = argv
    try:
        command = Command(action)
        if git("rev-parse", "HEAD") != git("rev-parse", base) or git("diff", "--name-only", "HEAD", "--"):
            print("Run the check from a clean checkout of the base commit.", file=sys.stderr)
            return Outcome.ERROR
        reviewed = review(REPO_DEFAULT, base, head)
        labels = frozenset() if command is Command.GRADE else parse_labels(os.environ.get("PR_LABELS_JSON") or "[]")
        if not allowed(reviewed, labels):
            return Outcome.REJECTED
        if command is Command.GUARD:
            return Outcome.PASSED
        if command is Command.GRADE:
            if reviewed.counterexamples:
                print("Private grading accepts only new entries.", file=sys.stderr)
                return Outcome.REJECTED
            if not reviewed.entries:
                print("No new entries to grade.", file=sys.stderr)
                return Outcome.REJECTED
            if sys.implementation.name != "cpython" or sys.version_info[:2] != GRADING_VERSION:
                major, minor = GRADING_VERSION
                print(f"Use CPython {major}.{minor} for private grading.", file=sys.stderr)
                return Outcome.ERROR
        outcomes = [score_entry(entry, files, command) for entry, files in sorted(reviewed.entries.items())]
        if command is Command.SCORE:
            outcomes.extend(preview_counterexample(proposal) for proposal in reviewed.counterexamples)
        return max(outcomes, default=Outcome.PASSED)
    except Conflict:
        print("Resolve conflicts with the base branch before submitting.", file=sys.stderr)
        return Outcome.REJECTED
    except (ConfinementError, OSError, subprocess.CalledProcessError, ValueError) as exc:
        print(f"Entry check failed ({type(exc).__name__}).", file=sys.stderr)
        return Outcome.ERROR


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

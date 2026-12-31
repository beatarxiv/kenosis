#!/usr/bin/env python3
"""Check a pull request that submits an entry: which files it changes, then its score.

    python3 scripts/check_entry.py guard <base> <head>
    python3 scripts/check_entry.py score <base> <head>

Run it from a checkout of <base>. The submitted files are read out of Git and are never
checked out, so the scorer, the tests and this script always come from <base>.

An entry may only add Python files under libraries/<library>/archive/<new_entry>/. A
maintainer opens other files with a label, passed as a JSON list in PR_LABELS_JSON:

    maintainer-change        any file except board records and private files
    maintainer-board-update  libraries/*/status.json and libraries/*/history.jsonl

No label opens held-out tests, experiments, review notes, site/ or local files.

Exit codes: 0 passed, 1 the entry was rejected, 2 the check itself could not run.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from enum import IntEnum
from pathlib import Path

from pr_guard import Conflict, Entry, REPO_DEFAULT, allowed, parse_labels, review
from kolmolib.board import CandidateRecord, Verdict
from kolmolib.runner import MAX_SOURCE_BYTES, MAX_SOURCE_FILES, run_score


class Outcome(IntEnum):
    PASSED = 0
    REJECTED = 1
    ERROR = 2


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=REPO_DEFAULT, stdout=subprocess.PIPE, check=True).stdout


def score_entry(entry: Entry, files: dict[str, str]) -> Outcome:
    label = f"{entry.library}/{entry.name}"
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
            public_only=True, record=False, skip_mutation=True,
        )

    report = CandidateRecord.from_dict(result)
    tests = report.public_tests
    if report.smuggling_clean and tests.get("skipped_reason"):
        print(f"ERROR {label}: could not run the public tests")
        return Outcome.ERROR
    passed = (
        code == 0 and report.verdict == Verdict.PREVIEW and report.smuggling_clean
        and tests["all_passed"] and tests["passed"] > 0 and not tests.get("skipped")
    )
    outcome = Outcome.PASSED if passed else Outcome.REJECTED
    # Never echo text produced by the entry into a workflow command.
    print(
        f"{outcome.name} {label}: {report.total_mdl_bits_errnorm} bits "
        f"({report.delta_vs_baseline_pct:+.2f}% against the baseline), "
        f"{tests['passed']} passed, {tests['failed']} failed, {tests['errors']} errors"
    )
    if not passed:
        print(f"Replay with python3 -m kolmolib score {entry.library} libraries/{entry.library}/archive/{entry.name} "
              "--public-only")
    return outcome


def main(argv: list[str]) -> Outcome:
    if len(argv) != 3 or argv[0] not in ("guard", "score"):
        print(__doc__, file=sys.stderr)
        return Outcome.ERROR
    command, base, head = argv
    try:
        if git("rev-parse", "HEAD") != git("rev-parse", base) or git("diff", "--name-only", "HEAD", "--"):
            print("Run the check from a clean checkout of the base commit.", file=sys.stderr)
            return Outcome.ERROR
        reviewed = review(REPO_DEFAULT, base, head)
        labels = parse_labels(os.environ.get("PR_LABELS_JSON") or "[]")
        if not allowed(reviewed, labels):
            return Outcome.REJECTED
        if command == "guard":
            return Outcome.PASSED
        return max((score_entry(entry, files) for entry, files in sorted(reviewed.entries.items())),
                   default=Outcome.PASSED)
    except Conflict:
        print("Resolve conflicts with the base branch before submitting.", file=sys.stderr)
        return Outcome.REJECTED
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        print(f"Entry check failed ({type(exc).__name__}).", file=sys.stderr)
        return Outcome.ERROR


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

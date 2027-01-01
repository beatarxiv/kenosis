"""The pull request check: which files an entry may change, and scoring it with the base's code."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB = "libraries/statistics_core"
NEW = f"{LIB}/archive/new_entry/statistics_core.py"
GOOD = (REPO_ROOT / LIB / "archive/gen1_compressed/statistics_core.py").read_text(encoding="utf-8")
BAD = GOOD + "\n\ndef mean(data):\n    return -1\n"


@pytest.fixture(scope="module")
def repo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("entry_repo")
    # A maintainer checkout can have a local grading lock. A fresh clone never has one.
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".board.lock")
    for part in ("kolmolib", "scripts", LIB):
        shutil.copytree(REPO_ROOT / part, root / part, ignore=ignore)
    (root / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n", encoding="utf-8")
    git(root, "init", "-q", "-b", "base")
    commit(root)
    return root


def git(root: Path, *args: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", *identity, *args], cwd=root, check=True, capture_output=True)


def commit(root: Path) -> None:
    git(root, "add", "-A")
    git(root, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "change")


def check(root: Path, command: str, files: dict[str, str | None], labels: list[str] | None = None):
    """Commit `files` on a branch from base, return to base, and run the check on that branch."""
    git(root, "checkout", "-q", "-B", "pr", "base")
    for path, text in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if text is None:
            target.symlink_to("/etc/hostname")
        else:
            target.write_text(text, encoding="utf-8")
    commit(root)
    git(root, "checkout", "-q", "base")
    return subprocess.run(
        [sys.executable, "scripts/check_entry.py", command, "base", "pr"],
        cwd=root,
        env={**os.environ, "PR_LABELS_JSON": json.dumps(labels or [])},
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_a_new_entry_passes_and_a_wrong_one_is_rejected(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = check(repo, "guard", {NEW: GOOD})
    assert good.returncode == 0, good.stdout + good.stderr
    scored = check(repo, "score", {NEW: GOOD})
    assert scored.returncode == 0, scored.stdout + scored.stderr
    # A public clone can preview the same files, but cannot give them a private grade.
    assert check(repo, "grade", {NEW: GOOD}).returncode == 2

    # A developer's filter leaves out the tests of mean, the only function BAD gets wrong.
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k median")
    wrong = check(repo, "score", {NEW: BAD})
    assert wrong.returncode == 1, wrong.stdout + wrong.stderr
    mixed = check(repo, "score", {NEW: GOOD, NEW.replace("new_entry", "second_entry"): BAD})
    assert mixed.returncode == 1
    git(repo, "checkout", "-q", "pr")
    try:
        assert subprocess.run([sys.executable, "scripts/check_entry.py", "score", "base", "pr"],
                              cwd=repo).returncode == 2
    finally:
        git(repo, "checkout", "-q", "base")


def test_check_breaker_by_outcome_and_leave_the_board_unchanged(repo: Path, tmp_path: Path) -> None:
    # Seed a wrong mean only in a disposable base. A passing test of median
    # must not count as a counterexample, even with a project label.
    root = tmp_path / "review"
    git(repo, "clone", "--quiet", "--branch", "base", str(repo), str(root))
    library = root / LIB
    target = json.loads((library / "status.json").read_text())["current_best"]["candidate"]
    (library / "archive" / target / "statistics_core.py").write_text(BAD)
    commit(root)
    path = f"{LIB}/breakers/test_mean.py"
    case = "def test_mean(mod):\n    assert mod.mean([3, 7]) == 5\n"
    passes = "def test_median(mod):\n    assert mod.median([3, 7]) == 5\n"
    assert check(root, "guard", {path: case}).returncode == 0
    assert check(root, "grade", {NEW: GOOD, path: case}).returncode == 1
    assert check(root, "score", {path: passes}, ["maintainer-change"]).returncode == 1
    scored = check(root, "score", {path: case})
    assert scored.returncode == 0, scored.stdout + scored.stderr
    git(root, "diff", "--exit-code", "HEAD", "--", LIB)


def test_an_entry_cannot_bring_its_own_scorer_or_tests(repo: Path) -> None:
    always_passes = "def test_ok():\n    pass\n"
    files = {
        NEW: BAD,
        "kolmolib/cli.py": "raise SystemExit(0)\n",
        f"{LIB}/tests_public/test_statistics_public.py": always_passes,
        f"{LIB}/tests_public/test_breaker_regressions.py": always_passes,
    }
    assert check(repo, "score", files, ["maintainer-change"]).returncode == 1
    # The private grader never accepts changes to the grading code, even with a label.
    assert check(repo, "grade", files, ["maintainer-change"]).returncode == 1


def test_guard_rejects_a_symlink_and_score_refuses_partial_entries(repo: Path) -> None:
    assert check(repo, "guard", {NEW: None}).returncode == 1
    assert check(repo, "score", {NEW: GOOD, NEW.replace("statistics_core.py", "extra.py"): None}, ["maintainer-change"]).returncode == 1


def test_labels_open_maintainer_files_but_never_private_ones(repo: Path) -> None:
    scorer = {"kolmolib/scorer.py": "# changed\n"}
    board = {f"{LIB}/status.json": "{}\n"}
    hidden = {"heldout/statistics_core/oracle.py": "# hidden\n"}
    assert check(repo, "guard", scorer, ["maintainer-board-update"]).returncode == 1
    assert check(repo, "guard", scorer, ["maintainer-change"]).returncode == 0
    assert check(repo, "guard", board, ["maintainer-change"]).returncode == 1
    assert check(repo, "guard", board, ["maintainer-board-update"]).returncode == 0
    both = ["maintainer-change", "maintainer-board-update"]
    assert check(repo, "guard", hidden, both).returncode == 1

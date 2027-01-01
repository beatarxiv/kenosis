"""The pull request guard, judged on real git histories."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from enum import Enum
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from pr_guard import BOARD_LABEL, MAINTAINER_LABEL, Who, judge, main  # noqa: E402


class Edit(Enum):
    ADD = "add"
    REWRITE = "rewrite"
    DELETE = "delete"


CHANGES: tuple[tuple[Who, Edit, str], ...] = (
    (Who.ANYONE, Edit.ADD, "libraries/graphs/archive/alice/core.py"),
    (Who.ANYONE, Edit.ADD, "libraries/graphs/breakers/alice.py"),
    (Who.ANYONE, Edit.ADD, "libraries/graphs/breakers/leader/test_tie.py"),
    (Who.NOBODY, Edit.ADD, "libraries/graphs/breakers/conftest.py"),
    (Who.MAINTAINER, Edit.REWRITE, "heldout/README.md"),
    (Who.MAINTAINER, Edit.REWRITE, "kolmolib/scorer.py"),
    (Who.MAINTAINER, Edit.REWRITE, ".github/workflows/ci.yml"),
    (Who.MAINTAINER, Edit.REWRITE, ".gitignore"),
    (Who.MAINTAINER, Edit.REWRITE, "libraries/graphs/archive/leader/core.py"),
    (Who.MAINTAINER, Edit.ADD, "libraries/graphs/archive/leader/extra.py"),
    (Who.MAINTAINER, Edit.ADD, "libraries/graphs/archive/merged_meanwhile/extra.py"),
    (Who.MAINTAINER, Edit.ADD, "libraries/graphs/archive/LEADER/core.py"),
    (Who.MAINTAINER, Edit.DELETE, "libraries/graphs/archive/gen0/core.py"),
    (Who.MAINTAINER, Edit.REWRITE, "libraries/graphs/breakers/bob.py"),
    (Who.BOARD, Edit.REWRITE, "libraries/graphs/history.jsonl"),
    (Who.MAINTAINER, Edit.REWRITE, "libraries/graphs/metadata.json"),
    (Who.MAINTAINER, Edit.REWRITE, "libraries/graphs/reference/core.py"),
    (Who.MAINTAINER, Edit.ADD, "libraries/graphs/reference/extra.py"),
    (Who.BOARD, Edit.REWRITE, "libraries/graphs/status.json"),
    (Who.MAINTAINER, Edit.REWRITE, "libraries/graphs/tests_public/test_breaker_regressions.py"),
    (Who.MAINTAINER, Edit.ADD, "libraries/graphs/tests_public/test_more.py"),
    (Who.MAINTAINER, Edit.REWRITE, "scripts/pr_guard.py"),
    (Who.MAINTAINER, Edit.REWRITE, "scripts/check_entry.py"),
    (Who.MAINTAINER, Edit.ADD, "libraries/missing/archive/entry/core.py"),
    (Who.NOBODY, Edit.ADD, "docs/REVIEW_draft.md"),
    (Who.NOBODY, Edit.ADD, "experiments/run.log"),
    (Who.NOBODY, Edit.ADD, "heldout/graphs/oracle.py"),
    (Who.NOBODY, Edit.ADD, "heldout/graphs/résumé 2.md"),
    (Who.NOBODY, Edit.ADD, "libraries/graphs/.board.lock"),
    (Who.NOBODY, Edit.ADD, "notes.local.md/draft.txt"),
    (Who.NOBODY, Edit.ADD, "site"),
    (Who.NOBODY, Edit.ADD, "libraries/graphs/archive/new/data.json"),
    (Who.NOBODY, Edit.ADD, "libraries/graphs/archive/new/__pycache__/core.py"),
)


GIT_ENV = {
    **os.environ,
    **{f"GIT_{who}_{what}": "tester" for who in ("AUTHOR", "COMMITTER") for what in ("NAME", "EMAIL")},
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}


class Repo:
    """A scratch git repository."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.git("init", "--quiet")

    def git(self, *args: str) -> str:
        command = ["git", "-C", str(self.root), *args]
        done = subprocess.run(command, env=GIT_ENV, stdout=subprocess.PIPE, check=True, text=True)
        return done.stdout.strip()

    def write(self, path: str, text: str = "first\n") -> None:
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        (self.root / path).write_text(text, encoding="utf-8")

    def commit(self) -> str:
        self.git("add", "--all")
        self.git("commit", "--quiet", "--message", "change")
        return self.git("rev-parse", "HEAD")

    def switch(self, commit: str) -> None:
        self.git("checkout", "--quiet", "--detach", commit)

    def merge(self, commit: str) -> None:
        """Merge a commit into the files here, and leave the merge open for more changes."""
        self.git("merge", "--quiet", "--no-ff", "--no-commit", commit)


def test_guard_allows_contributions_and_stops_everything_else(tmp_path: Path) -> None:
    repo = Repo(tmp_path)
    for _, edit, path in CHANGES:
        if edit is not Edit.ADD:
            repo.write(path, "first\nsecond\n")
    start = repo.commit()

    # One pull request that grows by the changes of one kind of author at a time.
    heads: dict[Who, str] = {}
    for author in Who:
        for who, edit, path in CHANGES:
            if who is not author:
                continue
            if edit is Edit.DELETE:
                (tmp_path / path).unlink()
            else:
                repo.write(path, "first\nchanged\n")
        heads[author] = repo.commit()

    # Meanwhile somebody else's entry is merged.
    repo.switch(start)
    repo.write("libraries/graphs/archive/merged_meanwhile/core.py")
    base = repo.commit()

    assert judge(tmp_path, base, heads[Who.NOBODY]) == {path: who for who, _, path in CHANGES}

    labelled = json.dumps(["question", MAINTAINER_LABEL])
    both = json.dumps([MAINTAINER_LABEL, BOARD_LABEL])
    for author, labels, status in (
        (Who.ANYONE, "[]", 0),
        (Who.MAINTAINER, "[]", 1),
        (Who.MAINTAINER, labelled, 0),
        (Who.BOARD, labelled, 1),
        (Who.BOARD, both, 0),
        (Who.NOBODY, both, 1),
    ):
        args = ["--repo", str(tmp_path), "--base", base, "--head", heads[author], "--labels", labels]
        assert main(args) == status, (author, labels)


def test_guard_judges_what_a_merge_or_a_checkout_would_do(tmp_path: Path) -> None:
    """A diff between a branch and the commit it started from would miss both."""
    repo = Repo(tmp_path)
    repo.write("libraries/graphs/metadata.json")
    repo.write("site")
    start = repo.commit()
    entry = "libraries/graphs/archive/{}/core.py".format
    repo.write(entry("bob"))
    bob = repo.commit()
    repo.switch(start)
    (tmp_path / "site").unlink()
    cleaned = repo.commit()
    repo.merge(bob)
    main_now = repo.commit()

    # Mallory merges what main merged, and leaves Bob's entry out.
    repo.switch(cleaned)
    repo.merge(bob)
    (tmp_path / entry("bob")).unlink()
    repo.write(entry("mallory"))
    assert judge(tmp_path, main_now, repo.commit()) == {
        entry("bob"): Who.MAINTAINER,
        entry("mallory"): Who.ANYONE,
    }

    # Bob goes on from his own merge of the same commits.
    repo.switch(bob)
    repo.merge(cleaned)
    repo.write(entry("bob_again"))
    assert judge(tmp_path, main_now, repo.commit()) == {entry("bob_again"): Who.ANYONE}

    # Carol starts from an old commit. A merge would leave its `site` out, but a checkout would write it.
    repo.switch(start)
    repo.write(entry("carol"))
    assert judge(tmp_path, main_now, repo.commit()) == {"site": Who.NOBODY, entry("carol"): Who.ANYONE}

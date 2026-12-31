"""A reader can reproduce a leader, detect drift, and leave the checkout alone."""

import json
import shutil
from pathlib import Path

import pytest

from kolmolib.cli import main
from kolmolib.replay import Issue


def test_replay_checks_published_values_and_todays_public_tests(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    source = Path(__file__).resolve().parents[1] / "libraries" / "statistics_core"
    folder = tmp_path / "libraries" / source.name
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns("__pycache__", ".board.lock"))
    status = folder / "status.json"
    board = json.loads(status.read_text())
    leader = board["current_best"]
    entry = folder / "archive" / leader["candidate"] / "statistics_core.py"
    regression = folder / "tests_public" / "test_later.py"
    regression.write_text("def test_mean(mod):\n    assert mod.mean([1, 3]) == 2\n")

    def check(*issues: Issue) -> None:
        rc = main(["replay", source.name, "--root", str(tmp_path), "--json"])
        data = json.loads(capsys.readouterr().out)
        assert rc == int(bool(issues))
        assert data["public_only"] and data["success"] is (not issues)
        [result] = data["results"]
        assert set(result["issues"]) == set(issues)

    before = {p: p.stat().st_ctime_ns for p in folder.rglob("*")}
    check()
    assert before == {p: p.stat().st_ctime_ns for p in folder.rglob("*")}

    # Comments change the source digest alone. A new regression can fail independently.
    entry.write_text(entry.read_text() + "\n# Another comment\n")
    check(Issue.SOURCE)
    leader["total_mdl_bits_errnorm"] += 1
    leader["erased_tree_sha256"] = "0" * 64
    status.write_text(json.dumps(board))
    regression.write_text("def test_mean(mod):\n    assert mod.mean([1, 3]) == 1\n")
    check(Issue.SOURCE, Issue.BITS, Issue.ERASED, Issue.PUBLIC_TESTS)


def test_replay_cannot_succeed_without_a_leader(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["replay", "--root", str(tmp_path), "--json"]
    assert main(args) == 2
    assert not json.loads(capsys.readouterr().out)["success"]
    libraries = tmp_path / "libraries"
    for issue in (Issue.MISSING_BOARD, Issue.NO_LEADER, Issue.INVALID_BOARD, Issue.MISSING_LIBRARY):
        folder = libraries / issue.value
        folder.mkdir(parents=True)
        if issue is not Issue.MISSING_LIBRARY:
            (folder / "metadata.json").write_text("{}")
        if issue is not Issue.MISSING_BOARD:
            leader = {"candidate": "../outside", "verdict": "verified"} if issue is Issue.INVALID_BOARD else None
            (folder / "status.json").write_text(json.dumps({"library_id": folder.name, "current_best": leader}))
    assert main(args) == 1
    results = json.loads(capsys.readouterr().out)["results"]
    assert {r["library_id"]: r["issues"] for r in results} == {
        issue: [issue] for issue in (Issue.MISSING_BOARD, Issue.NO_LEADER, Issue.INVALID_BOARD, Issue.MISSING_LIBRARY)
    }

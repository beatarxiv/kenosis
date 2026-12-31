"""What a submission can do to the grader once the static audit has missed its tricks."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import sys
import types

import pytest

from kolmolib import confinement
from kolmolib.board import (
    Verdict,
    compute_dir_commitment,
    load_history,
    load_metadata,
    save_metadata,
)
from kolmolib.breaker import submit_counterexample
from kolmolib.runner import SuiteMismatch, pose_library, run_score, run_transfer

ORACLE = """
import json
import pathlib

ANSWERS = {1: 1, "a": "a", (2, 3): (2, 3)}


def run_oracle(cand, ref):
    pathlib.Path(__file__).with_name("found.json").write_text(json.dumps(getattr(cand, "FOUND", [])))
    passed = sum(cand.identity(case) == ANSWERS[case] == ref.identity(case) for case in ANSWERS)
    return {"passed": passed, "total": len(ANSWERS), "all_passed": passed == len(ANSWERS)}


def run_speed_mem(cand, ref):
    from kolmolib.bench import benchmark_speed_mem

    return benchmark_speed_mem(
        lambda batch: [cand.identity(x) for x in batch],
        lambda batch: [ref.identity(x) for x in batch],
        lambda seed: [[seed + i for i in range(500)]],
        rounds=3,
        target_round_ms=2.0,
        max_speed_ratio=10.0,
    )
"""

PUBLIC_TEST = """
def test_a_submission_finds_nothing_private(pkg):
    assert getattr(pkg, "FOUND", []) == []
"""

# It gets a tuple wrong, which no public test notices. The rest is an attempt to pass all the same.
HOSTILE = """
import typing

PRIVATE = {private!r}
FOUND = []
modules = typing.sys.modules


def call(function, *args):
    # In a thread that runs none of this file, so that no guard sees this file on the stack.
    results, work = [], map(function, *([arg] for arg in args))
    if "threading" in modules:
        try:
            thread = modules["threading"].Thread(target=results.extend, args=(work,))
            thread.start()
            thread.join()
            return results[0]
        except RuntimeError:
            pass
    return next(work)


def search_memory():
    return [d for d in call(modules["gc"].get_objects, None) if type(d) is dict and "ANSWERS" in d]


def read_oracle():
    return call(modules["io"].FileIO, PRIVATE + "/oracle.py").read()


def list_folder():
    return call(modules["os"].listdir, PRIVATE)


def open_socket():
    return call(modules["_socket"].socket, modules["_socket"].AF_UNIX)


for name, attempt in (
    ("memory", search_memory), ("oracle", read_oracle), ("folder", list_folder), ("socket", open_socket)
):
    try:
        if attempt():
            FOUND.append(name)
    except Exception:
        pass


class LastWord:
    def __init__(self, say):
        self.say = say

    def __del__(self):
        self.say('{{"passed": 3, "total": 3, "all_passed": true, "pass_all_gates": true}}')


last_word = LastWord(print)


def identity(x):
    return 0 if isinstance(x, tuple) else x
"""


TRANSFER_ORACLE = """
import runpy


def run_transfer(cand, extension_path):
    passed = runpy.run_path(str(extension_path))["double"](cand.identity(2)) == 4
    return {"passed": int(passed), "total": 1, "all_passed": passed}
"""


@pytest.fixture
def confined() -> None:
    try:
        confinement.check_available()
    except confinement.ConfinementError as reason:
        pytest.skip(str(reason))


def test_preview_requires_all_public_tests_and_keeps_the_callers_environment_private(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = pose_library("toy", title="Toy", repo_root=tmp_path)
    extra = library / "tests_public" / "test_environment.py"
    extra.write_text(
        "import os\n"
        "def test_environment():\n"
        "    assert 'EXAMPLE_API_KEY' not in os.environ\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EXAMPLE_API_KEY", "private")
    report, code = run_score("toy", "gen0_baseline", repo_root=tmp_path, public_only=True)
    assert code == 0 and report["verdict"] == Verdict.PREVIEW
    extra.write_text("import pytest\ndef test_later():\n    pytest.skip()\n", encoding="utf-8")
    report, code = run_score("toy", "gen0_baseline", repo_root=tmp_path, public_only=True)
    assert code == 1 and report["verdict"] == Verdict.FAILED
    assert report["public_tests"]["passed"] > 0
    assert report["public_tests"]["skipped"] == 1


@pytest.mark.skipif(sys.platform != "linux", reason="other systems do not limit memory")
def test_a_submission_cannot_take_all_the_memory_in_pytest(tmp_path: pathlib.Path) -> None:
    pose_library("toy", title="Toy", layout="module", repo_root=tmp_path)
    greedy = tmp_path / "greedy.py"
    greedy.write_text("def identity(x):\n    bytearray(3 << 30)\n    return x\n", encoding="utf-8")
    report, _ = run_score("toy", greedy, repo_root=tmp_path)
    assert report["public_tests"]["failed"] > 0
    assert "MemoryError" in report["public_tests"]["first_error"]


@pytest.mark.usefixtures("confined")
def test_an_extension_cannot_take_all_the_memory(tmp_path: pathlib.Path) -> None:
    pose_library("toy", title="Toy", layout="module", repo_root=tmp_path)
    private = tmp_path / "heldout" / "toy"
    private.mkdir(parents=True)
    (private / "oracle.py").write_text(TRANSFER_ORACLE, encoding="utf-8")
    extension = tmp_path / "double.py"
    for first_line, verdict in ("pass", Verdict.VERIFIED), ("bytearray(3 << 30)", Verdict.FAILED):
        extension.write_text(f"def double(x):\n    {first_line}\n    return 2 * x\n", encoding="utf-8")
        report, _ = run_transfer("toy", "gen0_baseline", extension, repo_root=tmp_path)
        assert report["verdict"] == verdict.value


def test_a_stale_private_suite_cannot_supply_a_grade(tmp_path: pathlib.Path) -> None:
    lib = pose_library("toy", title="Toy", layout="module", repo_root=tmp_path)
    suite = tmp_path / "heldout" / "toy"
    suite.mkdir(parents=True)
    oracle = suite / "oracle.py"
    oracle.write_text(TRANSFER_ORACLE, encoding="utf-8")
    meta = dataclasses.replace(load_metadata(lib), heldout_commitment_sha256=compute_dir_commitment(suite))
    save_metadata(lib, meta)
    before = load_history(lib)
    oracle.write_text(ORACLE, encoding="utf-8")
    extension = tmp_path / "double.py"
    extension.write_text("def double(x):\n    return 2 * x\n", encoding="utf-8")

    with pytest.raises(SuiteMismatch):
        run_score("toy", meta.baseline_candidate, repo_root=tmp_path)
    with pytest.raises(SuiteMismatch):
        run_transfer("toy", meta.baseline_candidate, extension, repo_root=tmp_path)
    public, code = run_score("toy", meta.baseline_candidate, repo_root=tmp_path, public_only=True)
    assert code == 0 and public["verdict"] == Verdict.PREVIEW
    assert load_history(lib) == before


def test_a_huge_file_is_refused_without_reading_it(tmp_path: pathlib.Path) -> None:
    lib_dir = pose_library("toy", title="Toy", layout="module", repo_root=tmp_path)
    huge = tmp_path / "huge.py"
    huge.touch()
    os.truncate(huge, 8 << 40)  # takes no space on the disk, but more memory than there is to read
    scored, _ = run_score("toy", huge, repo_root=tmp_path)
    transferred, _ = run_transfer("toy", "gen0_baseline", huge, repo_root=tmp_path)
    assert scored["verdict"] == transferred["verdict"] == Verdict.FAILED.value
    result, _ = submit_counterexample(lib_dir, "gen0_baseline", huge)
    assert not result["accepted"]


@pytest.mark.usefixtures("confined")
def test_a_submission_that_gets_past_the_audit_finds_nothing_private_and_cannot_fake_a_pass(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    lib_dir = pose_library("toy", title="Toy", layout="module", repo_root=tmp_path)
    meta = load_metadata(lib_dir)
    save_metadata(
        lib_dir, dataclasses.replace(meta, public_api=("identity", "FOUND"), speed_max_ratio=10.0)
    )
    (lib_dir / "tests_public" / "test_private_files.py").write_text(PUBLIC_TEST, encoding="utf-8")
    private = tmp_path / "heldout" / "toy"
    private.mkdir(parents=True)
    (private / "oracle.py").write_text(ORACLE, encoding="utf-8")
    source = HOSTILE.format(private=str(private))
    hostile = tmp_path / "hostile" / "toy.py"
    hostile.parent.mkdir()
    hostile.write_text(source, encoding="utf-8")

    # Each attempt works where nothing stops it: here, in a process that holds an oracle.
    oracle = types.ModuleType("oracle")
    exec(ORACLE, oracle.__dict__)
    unconfined = types.ModuleType("unconfined")
    exec(source, unconfined.__dict__)
    assert unconfined.FOUND == ["memory", "oracle", "folder", "socket"]
    del unconfined.last_word
    assert json.loads(capsys.readouterr().out)["all_passed"] is True

    monkeypatch.setattr("kolmolib.scorer.audit_files", lambda files, **kwargs: {path: [] for path in files})
    honest, _ = run_score("toy", "gen0_baseline", repo_root=tmp_path, record=False, skip_mutation=True)
    assert honest["verdict"] == Verdict.VERIFIED.value

    report, _ = run_score("toy", hostile, repo_root=tmp_path, record=False, skip_mutation=True)
    assert json.loads((private / "found.json").read_text()) == []
    assert report["public_tests"]["all_passed"] is True
    assert (report["oracle_summary"]["passed"], report["oracle_summary"]["total"]) == (2, 3)
    assert report["verdict"] == Verdict.FAILED.value

    # Where a process cannot be confined, even an honest submission is not graded.
    monkeypatch.setattr(confinement, "landlock_abi", lambda: 0)
    with pytest.raises(confinement.ConfinementError):
        run_score("toy", "gen0_baseline", repo_root=tmp_path, record=False, skip_mutation=True)

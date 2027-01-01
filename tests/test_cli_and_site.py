"""Behavior tests for the kolmolib CLI, static site builder, offline score.pyz, and check_public."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path

import pytest

from kolmolib.board import compute_dir_commitment, load_history, rebuild_board_status


REPO_ROOT = Path(__file__).resolve().parent.parent
SHM_DIR = Path("/dev/shm") if Path("/dev/shm").is_dir() else None
CHECK_PUBLIC = REPO_ROOT / "scripts" / "check_public.py"


def _run(
    cmd: list[str], *, cwd: Path = REPO_ROOT, timeout: int = 60
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _baseline(lib_id: str) -> Path:
    """Return a library's baseline entry. No accepted counterexample can break it."""
    lib_dir = REPO_ROOT / "libraries" / lib_id
    metadata = json.loads((lib_dir / "metadata.json").read_text(encoding="utf-8"))
    return lib_dir / "archive" / metadata["baseline_candidate"]


def _copy_with_one_library(repo: Path, lib_id: str) -> Path:
    """Copy the package and one library into a new git repository, and return the library's folder."""
    for rel in ("kolmolib", f"libraries/{lib_id}"):
        shutil.copytree(
            REPO_ROOT / rel, repo / rel, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    assert _run(["git", "init", "-q"], cwd=repo).returncode == 0
    return repo / "libraries" / lib_id


def _edit_json(path: Path, edit: Callable[[dict], None]) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def test_cli_kraft_and_status_json() -> None:
    kraft = _run([sys.executable, "-m", "kolmolib", "kraft"])
    assert kraft.returncode == 0, f"kraft failed:\nstdout={kraft.stdout}\nstderr={kraft.stderr}"

    status = _run([sys.executable, "-m", "kolmolib", "status", "--json"])
    assert status.returncode == 0, f"status --json failed:\nstdout={status.stdout}\nstderr={status.stderr}"
    payload = json.loads(status.stdout)
    assert isinstance(payload, dict) and isinstance(payload.get("libraries"), list)
    lib_ids = {
        item["library_id"]
        for item in payload["libraries"]
        if isinstance(item, dict) and "library_id" in item
    }

    expected = {
        "graphlib_nx",
        "statistics_core",
        "ipaddress_core",
        "difflib_core",
        "mini_dsl_family",
    }
    assert expected.issubset(lib_ids), f"Missing expected libraries: {expected - lib_ids}"

    by_id = {
        item["library_id"]: item
        for item in payload["libraries"]
        if isinstance(item, dict) and "library_id" in item
    }
    fam = by_id["mini_dsl_family"]
    assert fam.get("layout") == "family"
    assert isinstance(fam.get("baseline_bits"), int) and fam["baseline_bits"] > 0
    assert isinstance(fam.get("best_bits"), int) and fam["best_bits"] <= fam["baseline_bits"]
    assert isinstance(fam.get("basis_mdl_bits"), int) and fam["basis_mdl_bits"] > 0
    assert isinstance(fam.get("marginal_member_bits"), int) and fam["marginal_member_bits"] > 0
    assert isinstance(fam.get("joint_package_mdl_bits"), int) and fam["joint_package_mdl_bits"] > 0


def test_build_site_score_pyz_exit_code_and_check_public() -> None:
    with tempfile.TemporaryDirectory(prefix="kolmolib_site_test_", dir=SHM_DIR) as tmp:
        tmp_path = Path(tmp)
        site_dir = tmp_path / "site"
        isolated_dir = tmp_path / "isolated"
        isolated_dir.mkdir()

        build = _run([
            sys.executable, str(REPO_ROOT / "scripts" / "build_site.py"),
            "--site-dir", str(site_dir), "--base-url", "https://kenosis.beatarxiv.org/",
        ])
        assert build.returncode == 0, f"build_site failed:\n{build.stdout}\n{build.stderr}"

        for rel in (
            "index.html",
            "style.css",
            "join.txt",
            "llms.txt",
            "rules.txt",
            "licensing.txt",
            "libraries.txt",
            "libraries.json",
            "score.pyz",
            ".nojekyll",
            "libraries/mini_dsl_family/index.html",
            "libraries/mini_dsl_family/status.json",
            "libraries/mini_dsl_family/metadata.json",
            "libraries/mini_dsl_family/join.txt",
        ):
            assert (site_dir / rel).is_file(), f"Missing generated site file: {rel}"
        assert (site_dir / "CNAME").read_text(encoding="ascii") == "kenosis.beatarxiv.org\n"

        libs_index = json.loads((site_dir / "libraries.json").read_text(encoding="utf-8"))
        libs_by_id = {entry["library_id"]: entry for entry in libs_index["libraries"]}
        for library_id, entry in libs_by_id.items():
            # A Breaker must distinguish the target from the baseline it must pass.
            metadata = json.loads((site_dir / entry["metadata"]).read_text(encoding="utf-8"))
            assert metadata["library_id"] == library_id
            assert entry["baseline_candidate"] == metadata["baseline_candidate"]
        assert "mini_dsl_family" in libs_by_id
        assert libs_by_id["mini_dsl_family"]["layout"] == "family"
        assert isinstance(libs_by_id["mini_dsl_family"].get("best_basis_mdl_bits"), int)
        assert isinstance(libs_by_id["mini_dsl_family"].get("best_marginal_member_bits"), int)

        pyz = site_dir / "score.pyz"

        # Visitors can reproduce the example with just the downloaded zipapp.
        # A zipapp lacks regular source paths, which can break source inspection.
        demo = _run([sys.executable, "-I", str(pyz), "demo", "--json"], cwd=isolated_dir)
        assert demo.returncode == 0, demo.stderr
        report = json.loads(demo.stdout)
        original, shorter, broken = report["versions"]
        assert original["bits"] > shorter["bits"] > broken["bits"] > 0
        expected = [max(0, min(x, 100)) for x in report["inputs"]]
        assert original["outputs"] == shorter["outputs"] == expected
        assert broken["outputs"] != expected

        bad_dir = tmp_path / "bad_stats"
        bad_dir.mkdir()
        (bad_dir / "statistics_core.py").write_text("def mean(xs):\n    return -999999\n", encoding="utf-8")

        bad_args = [
            "score",
            "statistics_core",
            str(bad_dir),
            "--public-only",
            "--no-record",
            "--skip-mutation",
            "--json",
        ]

        # Run independent read-only CLI / zipapp / check_public subprocesses concurrently
        p_kraft = subprocess.Popen(
            [sys.executable, str(pyz), "kraft"],
            cwd=isolated_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        p_good = subprocess.Popen(
            [
                sys.executable,
                str(pyz),
                "score",
                "graphlib_nx",
                str(_baseline("graphlib_nx")),
                "--public-only",
                "--no-record",
                "--skip-mutation",
                "--json",
            ],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        p_fam = subprocess.Popen(
            [
                sys.executable,
                str(pyz),
                "score",
                "mini_dsl_family",
                str(_baseline("mini_dsl_family")),
                "--public-only",
                "--no-record",
                "--skip-mutation",
                "--json",
            ],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        p_cli_bad = subprocess.Popen(
            [sys.executable, "-m", "kolmolib", *bad_args],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        p_pyz_bad = subprocess.Popen(
            [sys.executable, str(pyz), *bad_args],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        p_check = subprocess.Popen(
            [
                sys.executable,
                str(CHECK_PUBLIC),
                "--check-site",
                "--site-dir",
                str(site_dir),
            ],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        k_out, k_err = p_kraft.communicate(timeout=60)
        g_out, g_err = p_good.communicate(timeout=60)
        f_out, f_err = p_fam.communicate(timeout=60)
        p_cli_bad.communicate(timeout=60)
        p_pyz_bad.communicate(timeout=60)
        c_out, c_err = p_check.communicate(timeout=120)

        # 1. Offline kraft verification from an isolated working directory
        assert p_kraft.returncode == 0, f"score.pyz kraft failed:\n{k_out}\n{k_err}"

        # 2. Offline public-only score of a package -> preview verdict
        assert p_good.returncode == 0, f"score.pyz score failed:\n{g_out}\n{g_err}"
        score_data = json.loads(g_out)
        assert score_data.get("smuggling_flags") in ([], None, 0)
        assert score_data.get("verdict") == "preview"
        assert score_data.get("passed_all_gates") is False
        mdl_bits = score_data.get("total_mdl_bits_errnorm")
        assert isinstance(mdl_bits, (int, float)) and mdl_bits > 0

        # 2b. Offline public-only score of a family -> preview verdict with two-part breakdown
        assert p_fam.returncode == 0, f"score.pyz family score failed:\n{f_out}\n{f_err}"
        fam_data = json.loads(f_out)
        assert fam_data.get("smuggling_flags") in ([], None, 0)
        assert fam_data.get("verdict") == "preview"
        assert fam_data.get("passed_all_gates") is False
        assert isinstance(fam_data.get("total_mdl_bits_errnorm"), int) and fam_data["total_mdl_bits_errnorm"] > 0
        assert isinstance(fam_data.get("basis_mdl_bits"), int) and fam_data["basis_mdl_bits"] > 0
        assert isinstance(fam_data.get("marginal_member_bits"), int) and fam_data["marginal_member_bits"] > 0
        assert isinstance(fam_data.get("member_conditional_bits"), dict)
        assert len(fam_data["member_conditional_bits"]) == 6

        # 3. Failing candidate: score.pyz MUST exit non-zero with the same exit code as `python3 -m kolmolib`
        assert p_cli_bad.returncode != 0
        assert p_pyz_bad.returncode != 0
        assert p_pyz_bad.returncode == p_cli_bad.returncode

        # 4. Full pre-publish check passes on clean repo + built site
        assert p_check.returncode == 0, f"check_public failed:\n{c_out}\n{c_err}"


@pytest.mark.parametrize(
    "claimed", ["../../libraries/statistics_core", "{repo}/elsewhere", "statistics_core"]
)
def test_a_library_cannot_name_the_folder_that_its_site_files_go_to(tmp_path: Path, claimed: str) -> None:
    # The site builder used the id from metadata.json as a path. With the first of these, a new library
    # replaced the board of another one. With the second it could write anywhere.
    lib_dir = _copy_with_one_library(tmp_path, "statistics_core")
    shutil.copytree(REPO_ROOT / "docs", tmp_path / "docs")
    for name in ("LICENSE", "LICENSING.md"):
        shutil.copy2(REPO_ROOT / name, tmp_path)
    shutil.copytree(REPO_ROOT / "LICENSES", tmp_path / "LICENSES")
    intruder = lib_dir.with_name("intruder")
    shutil.copytree(lib_dir, intruder)
    (intruder / "status.json").write_text("{}\n", encoding="utf-8")
    _edit_json(intruder / "metadata.json", lambda meta: meta.update(library_id=claimed.format(repo=tmp_path)))

    board = (lib_dir / "status.json").read_bytes()
    build = [sys.executable, str(REPO_ROOT / "scripts" / "build_site.py"), "--repo-root", str(tmp_path)]
    assert _run(build).returncode != 0
    assert (lib_dir / "status.json").read_bytes() == board
    assert not (tmp_path / "elsewhere").exists()

    shutil.rmtree(intruder)
    assert _run(build).returncode == 0


def test_check_public_catches_staged_hidden_copy_demo_zip_and_history_home_path() -> None:
    with tempfile.TemporaryDirectory(prefix="kolmolib_privacy_repo_", dir=SHM_DIR) as tmp:
        tmp_path = Path(tmp)
        tmp_repo = tmp_path / "repo"
        lib_dst = _copy_with_one_library(tmp_repo, "statistics_core")

        # A made-up private suite, about something else entirely. A public clone has no real one.
        # Git puts quotes around the first name unless it is told not to.
        suite = tmp_repo / "heldout" / "statistics_core"
        suite.mkdir(parents=True)
        (suite / "épreuve.py").write_text(
            "def passes(candidate):\n    return candidate.greet('Ada') == 'Good morning, Ada'\n", encoding="utf-8"
        )
        (suite / "transfer_spec.md").write_text(
            "# Made-up task\n\nWrite `greet(name)`. It returns a short morning greeting that uses the name.\n",
            encoding="utf-8",
        )
        commitment = compute_dir_commitment(suite)
        _edit_json(lib_dst / "metadata.json", lambda data: data.update(heldout_commitment_sha256=commitment))
        rebuild_board_status(lib_dst)

        check_cmd = [sys.executable, str(CHECK_PUBLIC), "--repo-root", str(tmp_repo)]

        # Prepare (b) unexpected archive `site/demo.zip` to check concurrently with clean baseline
        mini_site = tmp_path / "site"
        mini_site.mkdir()
        with zipfile.ZipFile(mini_site / "demo.zip", "w") as zf:
            zf.writestr("hello.txt", "unexpected archive payload\n")

        p_clean = subprocess.Popen(
            check_cmd, cwd=tmp_repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        p_zip = subprocess.Popen(
            [*check_cmd, "--check-site", "--site-dir", str(mini_site)],
            cwd=tmp_repo,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        clean_out, clean_err = p_clean.communicate(timeout=60)
        zip_out, zip_err = p_zip.communicate(timeout=60)

        assert p_clean.returncode == 0, f"clean scratch repo failed:\n{clean_out}\n{clean_err}"
        assert p_zip.returncode != 0, "check_public failed to reject unexpected site/demo.zip"
        assert "demo.zip" in (zip_err + zip_out)

        # (a) A staged private file, and a staged copy of one anywhere in the repo, MUST FAIL
        leaked_copy = tmp_repo / "scratch_notes" / "copied_spec.md"
        leaked_copy.parent.mkdir(parents=True)
        shutil.copy2(suite / "transfer_spec.md", leaked_copy)
        leaks = ["heldout/statistics_core/épreuve.py", "scratch_notes/copied_spec.md"]
        assert _run(["git", "add", *leaks], cwd=tmp_repo).returncode == 0

        staged_res = _run(check_cmd, cwd=tmp_repo)
        assert staged_res.returncode != 0
        for leak in leaks:
            assert leak in staged_res.stderr, f"check_public did not name {leak}:\n{staged_res.stderr}"

        assert _run(["git", "rm", "--cached", "-q", *leaks], cwd=tmp_repo).returncode == 0
        leaked_copy.unlink()

        # (c) `/home/someone/` local path leak in `history.jsonl` MUST FAIL
        hist_path = lib_dst / "history.jsonl"
        with hist_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"note": "run from /home/someone/secret/workdir"}) + "\n")

        path_leak_res = _run(check_cmd, cwd=tmp_repo)
        assert path_leak_res.returncode != 0, "check_public failed to catch /home/someone/ leak in history.jsonl"
        assert "/home/someone/" in (path_leak_res.stderr + path_leak_res.stdout)


def _edit_archived_file(lib_dir: Path, entry: str) -> None:
    with next((lib_dir / "archive" / entry).glob("*.py")).open("a", encoding="utf-8") as fh:
        fh.write("# one more comment\n")


def _change_recorded_hash(lib_dir: Path, entry: str) -> None:
    def edit(status: dict) -> None:
        [row] = [row for row in status["leaderboard"] if row["candidate"] == entry]
        row["tree_sha256"] = "0" * 64

    _edit_json(lib_dir / "status.json", edit)


def _edit_receipt(lib_dir: Path, entry: str, change: Callable[[dict], None]) -> None:
    events = load_history(lib_dir)
    for event in events:
        if event.get("candidate") == entry and event.get("kind") == "score":
            change(event)
    text = "".join(json.dumps(event) + "\n" for event in events)
    (lib_dir / "history.jsonl").write_text(text, encoding="utf-8")
    rebuild_board_status(lib_dir)


def _lower_score_in_history(lib_dir: Path, entry: str) -> None:
    def lower(event: dict) -> None:
        event["total_mdl_bits_errnorm"] -= 1

    _edit_receipt(lib_dir, entry, lower)


def _change_transformed_hash(lib_dir: Path, entry: str) -> None:
    _edit_receipt(lib_dir, entry, lambda event: event.update(erased_tree_sha256="0" * 64))


def _edit_board_by_hand(lib_dir: Path, entry: str) -> None:
    _edit_json(lib_dir / "status.json", lambda status: status["current_best"].update(speed_ratio=0.5))


def _swap_commitment(lib_dir: Path, entry: str) -> None:
    _edit_json(lib_dir / "metadata.json", lambda meta: meta.update(heldout_commitment_sha256="0" * 64))


@pytest.mark.parametrize(
    ("tamper", "named"),
    [
        (_edit_archived_file, "libraries/statistics_core/archive/{entry}"),
        (_change_recorded_hash, "libraries/statistics_core/archive/{entry}"),
        pytest.param(
            _lower_score_in_history,
            "libraries/statistics_core/archive/{entry}",
            marks=pytest.mark.skipif(sys.version_info[:2] != (3, 13), reason="measured on Python 3.13"),
        ),
        pytest.param(
            _change_transformed_hash,
            "libraries/statistics_core/archive/{entry}",
            marks=pytest.mark.skipif(sys.version_info[:2] != (3, 13), reason="measured on Python 3.13"),
        ),
        (_edit_board_by_hand, "libraries/statistics_core/status.json"),
        (_swap_commitment, "libraries/statistics_core/status.json"),
    ],
)
def test_check_public_names_what_was_tampered_with(
    tmp_path: Path, tamper: Callable[[Path, str], None], named: str
) -> None:
    lib_dir = _copy_with_one_library(tmp_path, "statistics_core")
    entry = json.loads((lib_dir / "status.json").read_text(encoding="utf-8"))["current_best"]["candidate"]
    tamper(lib_dir, entry)

    result = _run([sys.executable, str(CHECK_PUBLIC), "--repo-root", str(tmp_path)])
    assert result.returncode == 1, result.stdout + result.stderr
    assert named.format(entry=entry) in result.stderr

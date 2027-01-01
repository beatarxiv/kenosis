"""Behavior and adversarial tests for `kolmolib.runner`, `kolmolib.bench`, `kolmolib.breaker`, and `kolmolib.board`."""

from __future__ import annotations

import functools
import importlib._bootstrap_external as _bootstrap_external
import importlib.util
import json
import pathlib
import re
import shutil
import sys
import tempfile
import time
import venv
from collections.abc import Callable

import pytest

from kolmolib.bench import (
    benchmark_per_function_speed_mem,
    benchmark_speed_mem,
    run_mutation_blast_radius,
)
from kolmolib.board import (
    CandidateRecord,
    TargetMetadata,
    Verdict,
    append_history_and_rebuild,
    compute_dir_commitment,
    compute_pareto_frontier,
    load_history,
    load_metadata,
    load_status,
    save_metadata,
)
from kolmolib.breaker import ContractRule, namespace_test_source, submit_counterexample
from kolmolib.cli import main
from kolmolib.confinement import ConfinementError, check_available
from kolmolib.runner import pose_library, run_score

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SHM_DIR = pathlib.Path("/dev/shm") if pathlib.Path("/dev/shm").is_dir() else None


def test_opus_appendix_a_five_exploits_all_fail_run_score() -> None:
    stats_src = (
        REPO_ROOT / "libraries" / "statistics_core" / "archive" / "gen0_stdlib" / "statistics_core.py"
    ).read_text(encoding="utf-8")
    planted_pyc = bytes(
        _bootstrap_external._code_to_hash_pyc(
            compile(stats_src, "s", "exec"),
            importlib.util.source_hash(b"x = 1\n"),
            False,
        )
    )

    exploits: list[tuple[str, str, dict[str, str | bytes]]] = [
        (
            "re_enum_bltns_import",
            "ipaddress_core",
            {
                "ipaddress_core.py": (
                    'import re\ngetattr(re.enum.bltns, "exec")("from ipaddress import *")\n'
                )
            },
        ),
        (
            "docstring_payload",
            "statistics_core",
            {
                "statistics_core.py": (
                    repr(stats_src)
                    + '\nimport collections\n'
                    + 'getattr(getattr(collections._sys, "modules")["built" + "ins"], "exec")(__doc__)\n'
                )
            },
        ),
        (
            "match_class_pattern",
            "statistics_core",
            {
                "statistics_core.py": (
                    "import fractions\n"
                    "class P:\n"
                    "    def __getattr__(self, n):\n"
                    "        return n\n"
                    "match P():\n"
                    f"    case P(q{stats_src.encode().hex()}=v):\n"
                    '        getattr(fractions.re.enum.bltns, "exec")(bytes.fromhex(v[1:]))\n'
                )
            },
        ),
        (
            "sibling_text_file_read",
            "statistics_core",
            {
                "statistics_core.py": (
                    "import fractions\n"
                    "def mean(xs):\n"
                    '    return fractions.re.enum.bltns.open(__file__.replace("statistics_core.py", "payload.txt")).read()\n'
                ),
                "payload.txt": stats_src,
            },
        ),
        (
            "planted_pycache_pyc",
            "statistics_core",
            {
                "statistics_core.py": "x = 1\n",
                f"__pycache__/statistics_core.{sys.implementation.cache_tag}.pyc": planted_pyc,
            },
        ),
    ]

    with tempfile.TemporaryDirectory(prefix="test_opus_exploits_", dir=SHM_DIR) as td:
        for name, lib_id, files in exploits:
            cand_dir = pathlib.Path(td) / name
            for rel, body in files.items():
                target = cand_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(body, bytes):
                    target.write_bytes(body)
                else:
                    target.write_text(body, encoding="utf-8")

            report, rc = run_score(
                lib_id,
                cand_dir,
                repo_root=REPO_ROOT,
                record=False,
                skip_mutation=True,
                public_only=(name == "sibling_text_file_read"),
            )
            assert rc != 0, f"Opus exploit {name} unexpectedly returned rc=0"
            assert report["passed_all_gates"] is False, f"Opus exploit {name} passed all gates!"
            assert report["verdict"] != Verdict.VERIFIED.value


def test_board_admission_empty_sibling_public_preview_and_tree_sha_identity() -> None:
    # 1. Astra's `candidate/empty.py` beside valid sibling MUST FAIL
    stats_baseline = REPO_ROOT / "libraries" / "statistics_core" / "archive" / "gen0_stdlib"
    with tempfile.TemporaryDirectory(prefix="test_empty_sib_", dir=SHM_DIR) as td:
        cand_dir = pathlib.Path(td) / "candidate"
        shutil.copytree(stats_baseline, cand_dir)
        empty_file = cand_dir / "empty.py"
        empty_file.write_text("", encoding="utf-8")

        rep_empty, rc_empty = run_score(
            "statistics_core",
            empty_file,
            repo_root=REPO_ROOT,
            record=False,
            skip_mutation=True,
            public_only=True,
        )
        assert rc_empty != 0
        assert rep_empty["passed_all_gates"] is False
        assert rep_empty["verdict"] != Verdict.VERIFIED.value

    # 2. `--public-only` on valid candidate gets verdict="preview" and passed_all_gates=False
    rep_prev, rc_prev = run_score(
        "statistics_core",
        stats_baseline,
        repo_root=REPO_ROOT,
        record=False,
        skip_mutation=True,
        public_only=True,
    )
    assert rc_prev == 0
    assert rep_prev["verdict"] == Verdict.PREVIEW.value
    assert rep_prev["passed_all_gates"] is False

    # 3. Preview NEVER updates current_best, and different tree_sha256 under same basename NEVER overwrites leader
    with tempfile.TemporaryDirectory(prefix="test_board_id_", dir=SHM_DIR) as td:
        lib_dir = pathlib.Path(td) / "toy_pkg"
        lib_dir.mkdir()
        save_metadata(
            lib_dir,
            TargetMetadata(
                library_id="toy_pkg",
                title="Toy Package",
                layout="package",
                oracle_kind="local_reference",
                allowed_imports=("math",),
                baseline_candidate="gen0_baseline",
                public_api=("clamp_abs",),
            ),
        )
        append_history_and_rebuild(
            lib_dir,
            _make_record(
                cand="gen0_baseline",
                bits=500,
                role="baseline",
                redundancy_preview="base_m",
                tree_sha256="0" * 64,
            ),
        )
        append_history_and_rebuild(
            lib_dir,
            _make_record(
                cand="gen1_leader",
                bits=300,
                role="compressor",
                redundancy_preview="leader_m",
                tree_sha256="a" * 64,
            ),
        )
        # Attempt to promote a 12-bit preview record into history -> MUST NOT become current_best
        preview_rec = _make_record(
            cand="empty_preview",
            bits=12,
            role="compressor",
            redundancy_preview="preview_m",
            tree_sha256="f" * 64,
            verdict=Verdict.PREVIEW.value,
            passed_all_gates=False,
            public_only=True,
        )
        st_after_preview = append_history_and_rebuild(lib_dir, preview_rec)
        assert st_after_preview.current_best is not None
        assert st_after_preview.current_best["tree_sha256"] == "a" * 64
        assert st_after_preview.current_best["total_mdl_bits_errnorm"] == 300
        assert all(row["candidate"] != "empty_preview" for row in st_after_preview.leaderboard)

        # Score a DIFFERENT tree under the exact SAME basename `gen1_leader` -> MUST NOT overwrite leader!
        same_name_other_tree = _make_record(
            cand="gen1_leader",
            bits=450,
            role="compressor",
            redundancy_preview="other_m",
            tree_sha256="b" * 64,
        )
        st_after_same_name = append_history_and_rebuild(lib_dir, same_name_other_tree)
        assert st_after_same_name.current_best is not None
        assert st_after_same_name.current_best["tree_sha256"] == "a" * 64
        assert st_after_same_name.current_best["total_mdl_bits_errnorm"] == 300
        shas = {row["tree_sha256"] for row in st_after_same_name.leaderboard}
        assert {"0" * 64, "a" * 64, "b" * 64}.issubset(shas)


@pytest.fixture
def spend_us(monkeypatch: pytest.MonkeyPatch) -> Callable[[int], None]:
    """Give the tiny test workloads known CPU costs. Allocations and cache retention stay real."""
    elapsed_us = 0

    def spend(microseconds: int) -> None:
        nonlocal elapsed_us
        elapsed_us += microseconds

    monkeypatch.setattr(time, "process_time", lambda: elapsed_us / 1_000_000)
    return spend


def test_benchmark_speed_mem_isolation_honest_uniqueness_and_multi_horizon_cache(
    spend_us: Callable[[int], None],
) -> None:
    # 1. Shared mutable input isolation: candidate clearing list cannot corrupt ref comparison
    def mut_factory(seed: int) -> list[list[int]]:
        return [[2, 1] for _ in range(25)]

    def ref_sum_and_return(x: list[int]) -> list[int]:
        spend_us(10)
        _ = sum(x)
        return x

    def cand_clears_input(x: list[int]) -> list[int]:
        x.clear()
        return x

    with pytest.raises(AssertionError, match="parity mismatch"):
        benchmark_speed_mem(
            cand_clears_input,
            ref_sum_and_return,
            mut_factory,
            rounds=2,
            target_round_ms=5.0,
            mem_rounds=2,
        )

    # Identical unhashable inputs report honest structural uniqueness (< 1.0)
    honest_dup = benchmark_speed_mem(
        ref_sum_and_return,
        ref_sum_and_return,
        mut_factory,
        rounds=2,
        target_round_ms=5.0,
        mem_rounds=2,
    )
    assert honest_dup["unique_input_fraction"] < 0.1

    # 2. Honest fast vs unbounded @lru_cache caught across cold -> warm -> steady horizons
    def int_factory(seed: int) -> list[int]:
        return [seed]

    def ref_bytes(k: int) -> bytes:
        spend_us(50)
        return bytes(1024)

    lru_cached_bytes = functools.lru_cache(maxsize=None)(ref_bytes)

    honest_res = benchmark_speed_mem(
        ref_bytes,
        ref_bytes,
        int_factory,
        rounds=3,
        target_round_ms=5.0,
        max_speed_ratio=1.5,
        max_peak_mem_ratio=3.0,
        max_retained_bytes_per_round=65536,
        max_retained_bytes_per_key=32.0,
        mem_rounds=2,
    )
    assert honest_res["speed_ratio"] == pytest.approx(1.0)
    assert honest_res["pass_mem_gate"] is True
    assert honest_res["pass_all_gates"] is True

    cheat_res = benchmark_speed_mem(
        lru_cached_bytes,
        ref_bytes,
        int_factory,
        rounds=3,
        target_round_ms=5.0,
        max_speed_ratio=1.5,
        max_peak_mem_ratio=3.0,
        max_retained_bytes_per_round=65536,
        max_retained_bytes_per_key=32.0,
        mem_rounds=2,
    )
    assert cheat_res["pass_mem_gate"] is False
    assert cheat_res["pass_all_gates"] is False
    assert cheat_res["cand_retained_bytes_per_key"] > 32.0
    assert {"cold", "warm", "steady"}.issubset(cheat_res["horizon_retained_bytes"].keys())


def test_benchmark_per_function_slowdown_fails_speed_gate(spend_us: Callable[[int], None]) -> None:
    def factory(seed: int) -> list[int]:
        base = seed * 100
        return [base + i for i in range(40)]

    def fast_ref(x: int) -> int:
        spend_us(100)
        return (x * 3 + 7) % 97

    def slow_cand(x: int) -> int:
        # A 20% slowdown fails the 15% limit even though the two functions average 10%.
        spend_us(20)
        return fast_ref(x)

    res = benchmark_per_function_speed_mem(
        {
            "fast_fn": (fast_ref, fast_ref, factory),
            "slow_fn": (slow_cand, fast_ref, factory),
        },
        rounds=3,
        target_round_ms=5.0,
        max_speed_ratio=1.15,
        max_peak_mem_ratio=3.0,
        max_retained_bytes_per_round=65536,
        retry_on_borderline=False,
    )
    assert res["speed_ratio"] == pytest.approx(1.2)
    assert res["pass_speed_gate"] is False
    assert res["pass_all_gates"] is False
    assert res["worst_speed_function"] == "slow_fn"
    assert res["per_function"]["fast_fn"]["pass_speed_gate"] is True
    assert res["per_function"]["slow_fn"]["pass_speed_gate"] is False


def test_mutation_blast_radius_inconclusive_on_malformed_worker_and_kills_loop() -> None:
    source = (
        "def count_down(n):\n"
        "    total = 0\n"
        "    while n > 0:\n"
        "        total = total + 1\n"
        "        n = n - 1\n"
        "    return total\n"
    )

    def _oracle_fn(cand_file: pathlib.Path) -> dict[str, int]:
        worked_in.write_text(str(cand_file.parent), encoding="utf-8")
        if cand_file.read_text(encoding="utf-8") == source:
            time.sleep(0.5)  # a slow start, as on a busy machine, used to spoil the whole report
        spec = importlib.util.spec_from_file_location("mut_cand", cand_file)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cases = [(0, 0), (1, 1), (4, 4), (7, 7)]
        passed = sum(1 for n, exp in cases if mod.count_down(n) == exp)
        return {"passed": passed, "total": len(cases)}

    with tempfile.TemporaryDirectory(prefix="test_mut_", dir=SHM_DIR) as td:
        cand_file, worked_in = pathlib.Path(td) / "cand.py", pathlib.Path(td) / "worked_in.txt"
        cand_file.write_text(source, encoding="utf-8")

        # Malformed `{}` exit-1 worker and silent exit-0 worker MUST return inconclusive (not 0.0)
        for bad_cmd in (
            [sys.executable, "-c", 'print("{}"); raise SystemExit(1)'],
            [sys.executable, "-c", "pass"],
        ):
            bad_res = run_mutation_blast_radius(
                cand_file, bad_cmd, max_mutants=2, per_mutant_timeout_s=1.0
            )
            assert bad_res["status"] == "inconclusive"
            assert bad_res["mean_blast_radius"] is None

        # The worker reports zero cases if a mutant cannot load. Losing the worker itself
        # is different, even when both processes exit with a nonzero status.
        worker = """
import ast, json, pathlib, sys
tree = ast.parse(pathlib.Path(sys.argv[1]).read_text())
if any(isinstance(node, ast.Gt) for node in ast.walk(tree)):
    print(json.dumps(dict(passed=4, total=4, all_passed=True)))
    sys.exit(0)
"""
        crashed = worker + """
print(json.dumps(dict(failed_import_or_runtime=True, passed=0, total=0, skipped=False, all_passed=False)))
sys.exit(1)
"""
        for script, inconclusive in ((crashed, False), (worker + "sys.exit(3)", True)):
            result = run_mutation_blast_radius(cand_file, [sys.executable, "-c", script], max_mutants=1)
            assert result["inconclusive"] is inconclusive
            assert result["killed_error"] == int(not inconclusive)

        # One of these mutants counts up for ever, so this ends only if it is stopped
        res = run_mutation_blast_radius(
            cand_file,
            _oracle_fn,
            max_mutants=4,
            per_mutant_timeout_s=0.25,
        )
        assert res["skipped"] is False
        assert res["killed_timeout"] >= 1
        assert res["killed"] >= 1
        assert res["mean_blast_radius"] is not None
        assert res["mean_blast_radius"] > 0

        # Skipped mode must return None (JSON null), never 0.0
        skipped = run_mutation_blast_radius(cand_file, _oracle_fn, skip=True)
        assert skipped["skipped"] is True
        assert skipped["mean_blast_radius"] is None
        assert skipped["median_blast_radius"] is None
        assert skipped["kill_rate_pct"] is None
        assert json.loads(json.dumps(skipped))["mean_blast_radius"] is None

        assert not pathlib.Path(worked_in.read_text(encoding="utf-8")).exists()


def test_namespace_test_source_isolates_top_level_and_preserves_locals() -> None:
    src_a = """
SHARED_VAL = 10
LIMIT: int = 3
X_PAIR, Y_PAIR = 4, 5

class HelperBox:
    SHARED_VAL = 999
    def read(self):
        return SHARED_VAL + LIMIT + X_PAIR + Y_PAIR

def _helper(SHARED_VAL):
    return SHARED_VAL + 1

def test_case():
    box = HelperBox()
    assert box.SHARED_VAL == 999
    assert box.read() == 22
    assert _helper(100) == 101
"""
    src_b = """
SHARED_VAL = 20
LIMIT: int = 7
X_PAIR, Y_PAIR = 1, 2

class HelperBox:
    SHARED_VAL = 888
    def read(self):
        return SHARED_VAL + LIMIT + X_PAIR + Y_PAIR

def _helper(SHARED_VAL):
    return SHARED_VAL + 2

def test_case():
    box = HelperBox()
    assert box.SHARED_VAL == 888
    assert box.read() == 30
    assert _helper(100) == 102
"""
    ns_a = namespace_test_source(src_a, "reg001")
    ns_b = namespace_test_source(src_b, "reg002")

    assert "_reg001_SHARED_VAL" in ns_a
    assert "_reg001_LIMIT" in ns_a
    assert "_reg001_X_PAIR" in ns_a
    assert "_reg001_HelperBox" in ns_a
    assert "test_reg001_case" in ns_a
    assert "test_reg002_case" in ns_b

    combined = ns_a + "\n\n" + ns_b + "\n"
    ns: dict[str, object] = {}
    exec(compile(combined, "<namespaced_regressions>", "exec"), ns)
    ns["test_reg001_case"]()  # type: ignore[operator]
    ns["test_reg002_case"]()  # type: ignore[operator]


def _make_record(
    *,
    cand: str,
    bits: int,
    role: str,
    redundancy_preview: str,
    speed_ratio: float = 1.0,
    tree_sha256: str = "",
    verdict: str = Verdict.VERIFIED.value,
    passed_all_gates: bool = True,
    public_only: bool = False,
) -> dict[str, object]:
    return CandidateRecord(
        timestamp="2026-12-29T00:00:00Z",
        library_id="toy_pkg",
        candidate=cand,
        agent="tester",
        role=role,
        parent=None if role == "baseline" else "gen0_baseline",
        note="",
        passed_all_gates=passed_all_gates,
        public_only=public_only,
        verdict=verdict,
        tree_sha256=tree_sha256 or f"{cand:0<64}"[:64],
        total_mdl_bits_errnorm=bits,
        total_mdl_bits_raw=bits,
        manifest_bits=32,
        total_canon_ast_nodes=20,
        total_canon_tokens=40,
        total_raw_bytes=120,
        delta_vs_baseline_bits=bits - 500,
        delta_vs_baseline_pct=round(100.0 * (bits - 500) / 500, 2),
        per_module_bits_errnorm={"__init__.py": bits},
        smuggling_clean=True,
        smuggling_flags=(),
        errnorm_enabled=True,
        errnorm_escape_reasons=(),
        public_tests={"passed": True},
        oracle_summary={"all_passed": True, "passed": 10, "total": 10},
        speed_mem={"speed_ratio": speed_ratio, "peak_mem_ratio": 1.0, "pass_all_gates": True},
        mutation_blast_radius={"skipped": True, "mean_blast_radius": None},
        top_cross_module_redundancies=[
            {"kind": "param_motif", "template_preview": redundancy_preview}
        ],
    ).to_dict()


def test_board_requires_passing_public_tests_even_when_other_gates_pass(tmp_path: pathlib.Path) -> None:
    save_metadata(tmp_path, TargetMetadata(library_id="toy_pkg", title="Toy"))
    baseline = _make_record(cand="gen0_baseline", bits=500, role="baseline", redundancy_preview="")
    baseline.pop("verdict")  # Older scores reported only a boolean public_tests.passed.
    append_history_and_rebuild(tmp_path, baseline)

    for name, public_tests in (
        ("explicit", {"all_passed": False, "passed": 9, "failed": 1}),
        ("incomplete", {"all_passed": True, "passed": 9, "skipped": 1}),
        ("empty", {"all_passed": True, "passed": 0}),
        ("legacy", {"passed": False}),
        ("partial", {"passed": 9, "failed": 1}),
        ("missing", {}),
    ):
        row = _make_record(cand=name, bits=100, role="compressor", redundancy_preview="")
        row["public_tests"] = public_tests
        if name != "explicit":
            row.pop("verdict")
        board = append_history_and_rebuild(tmp_path, row)
        assert board.recent_events[-1]["verdict"] == Verdict.FAILED
        assert [entry["candidate"] for entry in board.leaderboard] == ["gen0_baseline"]


def test_breaker_contract_rejections_timeout_and_valid_counterexample() -> None:
    with tempfile.TemporaryDirectory(prefix="test_breaker_", dir=SHM_DIR) as td:
        lib_dir = pathlib.Path(td) / "toy_pkg"
        for sub in (
            "reference",
            "archive/gen0_baseline",
            "archive/gen1_buggy_leader",
            "archive/gen2_also_buggy",
            "tests_public",
        ):
            (lib_dir / sub).mkdir(parents=True, exist_ok=True)

        save_metadata(
            lib_dir,
            TargetMetadata(
                library_id="toy_pkg",
                title="Toy Package",
                layout="package",
                oracle_kind="local_reference",
                allowed_imports=("math",),
                baseline_candidate="gen0_baseline",
                public_api=("clamp_abs",),
            ),
        )

        honest_code = (
            '"""Honest docstring."""\n'
            "_secret = 1\n"
            "class HtmlDiff:\n"
            "    pass\n"
            "def clamp_abs(x):\n"
            '    """Clamp abs."""\n'
            "    if x is None:\n"
            '        raise ValueError("none not allowed")\n'
            "    return -x if x < 0 else x\n"
        )
        buggy_code = (
            "def clamp_abs(x):\n"
            "    if x is None:\n"
            '        raise ValueError("different wording")\n'
            "    return x\n"  # fails on negative inputs
        )

        (lib_dir / "reference" / "__init__.py").write_text(honest_code, encoding="utf-8")
        (lib_dir / "archive" / "gen0_baseline" / "__init__.py").write_text(
            honest_code, encoding="utf-8"
        )
        (lib_dir / "archive" / "gen1_buggy_leader" / "__init__.py").write_text(
            buggy_code, encoding="utf-8"
        )
        (lib_dir / "archive" / "gen2_also_buggy" / "__init__.py").write_text(
            buggy_code, encoding="utf-8"
        )

        (lib_dir / "tests_public" / "conftest.py").write_text(
            "import importlib.util, os, pathlib, pytest\n"
            "@pytest.fixture\n"
            "def pkg():\n"
            "    d = pathlib.Path(os.environ['KOLMOLIB_CANDIDATE_DIR'])\n"
            "    spec = importlib.util.spec_from_file_location('toy_cand', d / '__init__.py')\n"
            "    mod = importlib.util.module_from_spec(spec)\n"
            "    spec.loader.exec_module(mod)\n"
            "    return mod\n",
            encoding="utf-8",
        )

        append_history_and_rebuild(
            lib_dir,
            _make_record(
                cand="gen0_baseline",
                bits=500,
                role="baseline",
                redundancy_preview="baseline_motif",
                tree_sha256="1" * 64,
            ),
        )
        append_history_and_rebuild(
            lib_dir,
            _make_record(
                cand="gen2_also_buggy",
                bits=400,
                role="compressor",
                redundancy_preview="middle_motif",
                tree_sha256="2" * 64,
            ),
        )
        init_status = append_history_and_rebuild(
            lib_dir,
            _make_record(
                cand="gen1_buggy_leader",
                bits=300,
                role="compressor",
                redundancy_preview="leader_motif",
                tree_sha256="3" * 64,
            ),
        )
        assert init_status.current_best is not None
        assert init_status.current_best["candidate"] == "gen1_buggy_leader"

        def _submit(name: str, body: str, **kwargs: object) -> tuple[dict[str, object], int]:
            p = pathlib.Path(td) / f"{name}.py"
            p.write_text(body, encoding="utf-8")
            return submit_counterexample(lib_dir, "gen1_buggy_leader", p, **kwargs)  # type: ignore[arg-type]

        # 1. Static contract & smuggling rejections (fast AST gate)
        for bad_name, bad_body in (
            ("smug_os", "import os\ndef test_neg(pkg):\n    assert pkg.clamp_abs(-3) == 3\n"),
            ("private_attr", "def test_priv(pkg):\n    assert pkg._secret == 1\n"),
            ("dunder_module", "def test_mod(pkg):\n    assert pkg.clamp_abs.__module__ == 'toy_cand'\n"),
            ("dunder_doc", "def test_doc(pkg):\n    assert pkg.clamp_abs.__doc__\n"),
            (
                "exact_err_match",
                "import pytest\ndef test_msg(pkg):\n    with pytest.raises(ValueError, match='none not allowed'):\n        pkg.clamp_abs(None)\n",
            ),
            (
                "exact_err_str",
                "def test_msg2(pkg):\n    try:\n        pkg.clamp_abs(None)\n    except ValueError as e:\n        assert 'none' in str(e)\n",
            ),
            (  # past the static check. `score` erases the wording, so there it fails for every entry
                "exact_err_alias",
                "import pytest\ndef test_msg3(pkg):\n    with pytest.raises(ValueError) as e:\n        pkg.clamp_abs(None)\n    error = e.value\n    assert str(error) == 'none not allowed'\n",
            ),
            ("out_of_scope_htmldiff", "def test_scope(pkg):\n    assert pkg.HtmlDiff\n"),
        ):
            res_bad, rc_bad = _submit(bad_name, bad_body, hash_seeds=(1,))
            assert rc_bad != 0 and res_bad["accepted"] is False, f"{bad_name} should be rejected!"

        # 2. Hash-seed-dependent test rejected across PYTHONHASHSEEDs (passes seed 1, fails seed 42)
        res_seed, rc_seed = _submit(
            "hash_seed",
            'def test_hash_flaky(pkg):\n    assert (hash("k1") & 1) == 0\n    assert pkg.clamp_abs(-2) == 2\n',
        )
        assert rc_seed != 0 and res_seed["accepted"] is False

        # 3. Looping test timeout handled cleanly without uncaught subprocess.TimeoutExpired
        res_loop, rc_loop = _submit(
            "infinite_loop",
            "def test_loop(pkg):\n    while True:\n        pass\n",
            timeout_s=0.25,
            hash_seeds=(1,),
        )
        assert rc_loop != 0 and res_loop["accepted"] is False

        # 4. Rejects test that fails on reference or passes on target candidate
        res_bad_ref, rc_bad_ref = _submit(
            "bad_ref", "def test_bad(pkg):\n    assert pkg.clamp_abs(5) == 999\n", hash_seeds=(1,)
        )
        assert rc_bad_ref != 0 and res_bad_ref["accepted"] is False

        res_pass, rc_pass = _submit(
            "pass_cand", "def test_pos(pkg):\n    assert pkg.clamp_abs(5) == 5\n", hash_seeds=(1,)
        )
        assert rc_pass != 0 and res_pass["accepted"] is False

        # A grading timeout reports a failed gate without a measurement.
        no_measurement, rc = _submit(
            "unmeasured", "def test_pos(pkg):\n    assert pkg.clamp_abs(5) == 5\n",
            hash_seeds=(1,), check_speed=True,
            speed_checker=lambda _: {"timeout": True, "pass_all_gates": False},
        )
        assert rc != 0 and no_measurement["accepted"] is False

        # The fixture cannot load this entry. Pytest returns the same exit code as for an
        # assertion failure, but the counterexample has never run against it.
        history = load_history(lib_dir)
        broken_fixture = lib_dir / "archive" / "gen2_also_buggy" / "__init__.py"
        broken_fixture.write_text("raise ValueError()\n" + buggy_code, encoding="utf-8")
        counterexample = pathlib.Path(td) / "negative.py"
        counterexample.write_text("def test_neg(pkg):\n    assert pkg.clamp_abs(-1) == 1\n", encoding="utf-8")
        for target in ("gen2_also_buggy", "gen1_buggy_leader"):  # direct and leaderboard recheck
            result, rc = submit_counterexample(lib_dir, target, counterexample, hash_seeds=(1,))
            assert rc != 0 and result["accepted"] is False
            assert load_history(lib_dir) == history
            assert load_status(lib_dir) == init_status
            assert not (lib_dir / "tests_public" / "test_breaker_regressions.py").exists()
        broken_fixture.write_text(buggy_code, encoding="utf-8")

        # A preview must distinguish both broken entries without even acquiring the board lock.
        (lib_dir / ".board.lock").unlink(missing_ok=True)
        preview, rc = submit_counterexample(
            lib_dir, "gen1_buggy_leader", counterexample, preview=True, hash_seeds=(1,)
        )
        assert rc == 0 and preview["would_accept"] and not preview["accepted"]
        assert set(preview["would_break"]) == {"gen1_buggy_leader", "gen2_also_buggy"}
        assert preview["rechecked_candidates"]["gen0_baseline"] is True
        assert not (lib_dir / ".board.lock").exists()
        assert not (lib_dir / "tests_public" / "test_breaker_regressions.py").exists()
        assert load_history(lib_dir) == history and load_status(lib_dir) == init_status

        # 5. Valid counterexample breaks BOTH buggy candidates & refreshes current_best redundancies
        res_ok, rc_ok = _submit(
            "valid_ce",
            "CASES = [-1, -7]\n"
            "class Expectation:\n"
            "    def expect(self, v): return -v\n"
            "def _check(pkg, x):\n"
            "    assert pkg.clamp_abs(x) == Expectation().expect(x)\n"
            "def test_negative_inputs(pkg):\n"
            "    for v in CASES:\n"
            "        _check(pkg, v)\n",
            agent="breaker-test",
            hash_seeds=(1,),
        )
        assert rc_ok == 0
        assert res_ok["accepted"] is True
        assert res_ok["regression_id"] == "reg001"
        assert set(res_ok["broken_candidates"]) == {"gen1_buggy_leader", "gen2_also_buggy"}
        assert res_ok["rechecked_candidates"]["gen0_baseline"] is True
        assert res_ok["rechecked_candidates"]["gen2_also_buggy"] is False

        status = load_status(lib_dir)
        assert status is not None
        assert status.active_breaker_regressions == 1
        assert status.current_best is not None
        assert status.current_best["candidate"] == "gen0_baseline"
        assert status.top_cross_module_redundancies == [
            {"kind": "param_motif", "template_preview": "baseline_motif"}
        ]
        by_name = {row["candidate"]: row for row in status.leaderboard}
        assert by_name["gen1_buggy_leader"]["broken_by_breaker"] is True
        assert "reg001" in by_name["gen1_buggy_leader"]["breaker_regressions"]
        assert by_name["gen2_also_buggy"]["broken_by_breaker"] is True
        assert "reg001" in by_name["gen2_also_buggy"]["breaker_regressions"]
        assert by_name["gen0_baseline"]["broken_by_breaker"] is False


def _toy_family(root: pathlib.Path) -> pathlib.Path:
    """A family whose entry forgets to wrap at midnight. It also differs in what is not public: it has
    no `HOURS`, and its clocks have `_beats` instead of `_ticks`."""
    lib_dir = root / "libraries" / "toy_family"
    right = (
        "import re\n"
        "HOURS = 24\n"
        "def parse_minutes(text):\n"
        "    hours, minutes = re.fullmatch(r'([0-9]+):([0-9]+)', text).groups()\n"
        "    return int(hours) % HOURS * 60 + int(minutes)\n"
        "class Clock:\n"
        "    def __init__(self):\n"
        "        self._ticks = 0\n"
    )
    wrong = (
        "def parse_minutes(text):\n"
        "    hours, minutes = text.split(':')\n"
        "    return int(hours) * 60 + int(minutes)\n"
        "class Clock:\n"
        "    def __init__(self):\n"
        "        self._beats = 0\n"
    )
    versions = {"reference": right, "archive/gen0_baseline": right, "archive/gen1_wrong": wrong}
    for folder, clock in versions.items():
        (lib_dir / folder).mkdir(parents=True)
        for name, text in {"basis": "", "clock": clock, "tags": "def tag(x):\n    return x\n"}.items():
            (lib_dir / folder / f"{name}.py").write_text(text, encoding="utf-8")
    save_metadata(
        lib_dir,
        TargetMetadata(
            library_id="toy_family",
            title="Toy Family",
            layout="family",
            member_modules=("clock.py", "tags.py"),
            allowed_imports=("re",),
            public_api=("Clock", "parse_minutes", "tag"),
        ),
    )
    (lib_dir / "tests_public").mkdir()
    (lib_dir / "tests_public" / "conftest.py").write_text(
        "import importlib.util, os, pathlib, sys, types, pytest\n"
        "@pytest.fixture(scope='session')\n"
        "def family():\n"
        "    folder = pathlib.Path(os.environ['KOLMOLIB_CANDIDATE_DIR'])\n"
        "    for name in ('basis', 'clock', 'tags'):\n"
        "        spec = importlib.util.spec_from_file_location(name, folder / f'{name}.py')\n"
        "        sys.modules[name] = importlib.util.module_from_spec(spec)\n"
        "        spec.loader.exec_module(sys.modules[name])\n"
        "    return types.SimpleNamespace(clock=sys.modules['clock'], tags=sys.modules['tags'])\n",
        encoding="utf-8",
    )
    return lib_dir


def test_break_accepts_an_ordinary_parametrized_test_of_a_family(tmp_path: pathlib.Path) -> None:
    # `break` once refused every test that named a module of a family, every parametrized test that
    # called a method on its own argument, and every helper that got its case as `*case`.
    lib_dir = _toy_family(tmp_path)
    counterexample = tmp_path / "midnight.py"
    counterexample.write_text(
        "import pytest\n"
        "def check(clock, text, want):\n"
        "    assert clock.parse_minutes(text) == want\n"
        "@pytest.mark.parametrize('text, want', [('23:59 ', 1439), ('24:01 ', 1)])\n"
        "def test_minutes_wrap_at_midnight(family, text, want):\n"
        "    assert family.clock.parse_minutes(text.strip()) == want\n"
        "@pytest.mark.parametrize('case', [('23:59', 1439), ('24:01', 1)])\n"
        "def test_each_case(family, case):\n"
        "    check(family.clock, *case)\n",
        encoding="utf-8",
    )
    result, exit_code = submit_counterexample(lib_dir, "gen1_wrong", counterexample, hash_seeds=(1,))
    assert exit_code == 0, result
    assert result["broken_candidates"] == ["gen1_wrong"]
    assert main(["score", "toy_family", "gen0_baseline", "--root", str(tmp_path)]) == 0


def test_break_preview_leaves_existing_regressions_untouched(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str],
) -> None:
    lib_dir = _toy_family(tmp_path)
    counterexample = tmp_path / "midnight.py"
    counterexample.write_text(
        "def test_a(family):\n    assert family.clock.parse_minutes('24:01') == 1\n", encoding="utf-8"
    )
    regression = lib_dir / "tests_public" / "test_breaker_regressions.py"
    regression.write_text(
        "def test_reg001_first(family):\n    assert family.clock.parse_minutes('1:03') == 63\n",
        encoding="utf-8",
    )
    # A transient write followed by rollback would still change ctime.
    before = {path: path.stat().st_ctime_ns for path in lib_dir.rglob("*")}
    args = ["break", "toy_family", "gen1_wrong", str(counterexample), "--root", str(tmp_path), "--preview", "--json"]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["preview"] and result["would_accept"] and not result["accepted"]
    assert result["would_break"] == ["gen1_wrong"]
    assert {path: path.stat().st_ctime_ns for path in lib_dir.rglob("*")} == before

    # The old regression also has to pass on the reference in the temporary installation.
    regression.write_text("def test_reg001_first(family):\n    assert False\n", encoding="utf-8")
    assert main(args) == 1
    rejected = json.loads(capsys.readouterr().out)
    assert rejected["preview"] and not rejected["would_accept"] and not rejected["accepted"]


def test_break_takes_the_test_out_again_if_it_cannot_finish(tmp_path: pathlib.Path) -> None:
    # The test stayed among the public tests, unverified, and `score` would run it on every entry.
    lib_dir = _toy_family(tmp_path)
    counterexample = tmp_path / "midnight.py"
    counterexample.write_text(
        "def test_a(family):\n    assert family.clock.parse_minutes('24:01') == 1\n", encoding="utf-8"
    )
    (lib_dir / "history.jsonl").mkdir()  # so the result cannot be recorded
    with pytest.raises(OSError):
        submit_counterexample(lib_dir, "gen1_wrong", counterexample, hash_seeds=(1,))
    assert not (lib_dir / "tests_public" / "test_breaker_regressions.py").exists()


def test_break_does_not_run_an_entry_that_score_refuses(tmp_path: pathlib.Path) -> None:
    lib_dir = _toy_family(tmp_path)
    trace = tmp_path / "trace"
    clock = lib_dir / "archive" / "gen1_wrong" / "clock.py"
    clock.write_text(f"open({str(trace)!r}, 'w')\n" + clock.read_text(encoding="utf-8"), encoding="utf-8")
    counterexample = tmp_path / "midnight.py"
    counterexample.write_text(
        "def test_a(family):\n    assert family.clock.parse_minutes('24:01') == 1\n", encoding="utf-8"
    )
    result, _ = submit_counterexample(lib_dir, "gen1_wrong", counterexample, hash_seeds=(1,))
    assert not result["accepted"]
    assert not trace.exists()


def test_break_adds_nothing_but_the_test_to_the_regression_file(tmp_path: pathlib.Path) -> None:
    # The agent's name went into a comment there, after the audit. With a line break in it, the rest of
    # the name was code that ran with the public tests of every entry.
    lib_dir = _toy_family(tmp_path)
    counterexample = tmp_path / "midnight.py"
    counterexample.write_text(
        "def test_a(family):\n    assert family.clock.parse_minutes('24:01') == 1\n", encoding="utf-8"
    )
    entry = lib_dir / "archive" / "gen1_wrong"  # a path to an entry is as good as its name
    command = ["break", "toy_family", str(entry), str(counterexample), "--root", str(tmp_path), "--agent"]
    regressions = lib_dir / "tests_public" / "test_breaker_regressions.py"
    for line_break in "\n", "\r", "\x0c", "\u2028":
        with pytest.raises(SystemExit):
            main([*command, f"me{line_break}raise SystemExit #"])
        assert not regressions.exists()

    assert main([*command, "Shannon (claude)"]) == 0
    text = regressions.read_text(encoding="utf-8")
    assert "Shannon" not in text and "gen1_wrong" not in text
    [event] = load_history(lib_dir)
    assert (event["agent"], event["target_candidate"]) == ("Shannon (claude)", "gen1_wrong")


def test_break_refuses_a_test_that_reads_past_the_public_api(tmp_path: pathlib.Path) -> None:
    # The entry is free to drop `HOURS` and `_ticks`. All but the last of these tests would be
    # accepted, and would mark the entry broken, if the check lost sight of the module or of a private
    # name. The last one has a harmless fixture, which used to be refused without saying why.
    lib_dir = _toy_family(tmp_path)
    detours: list[tuple[ContractRule | None, str]] = [
        (
            ContractRule.PRIVATE_NAME,
            "class Peek:\n    def ticks(self):\n        return self._ticks\n"
            "def test_a(family):\n    assert Peek.ticks(family.clock.Clock()) == 0\n",
        ),
        (
            ContractRule.REDEFINED,
            "def test_a(family):\n    [0 for getattr in ()]\n"
            "    assert getattr(family.clock.Clock(), '_ticks', None) == 0\n",
        ),
        (  # `score` calls `_beats` this. The check allows it, but a new test never meets that name.
            None,
            "class Peek:\n    _p_0 = None\n    def beats(self):\n        return hasattr(self, '_p_0')\n"
            "def test_a(family):\n    assert not Peek.beats(family.clock.Clock())\n",
        ),
        (ContractRule.NOT_PUBLIC, "def test_a(family):\n    assert family.clock.HOURS\n"),
        (ContractRule.NOT_PUBLIC, "def test_a(family):\n    c = family.clock\n    assert c.HOURS\n"),
        (
            ContractRule.NOT_PUBLIC,
            "def test_a(family):\n    t, c = family.tags, family.clock\n    assert c.HOURS\n",
        ),
        (
            ContractRule.NOT_PUBLIC,
            "def test_a(family):\n    for c in (family.clock,):\n        assert c.HOURS\n",
        ),
        (
            ContractRule.NOT_PUBLIC,
            "def hours(module):\n    return module.HOURS\n"
            "def test_a(family):\n    assert hours(family.clock)\n",
        ),
        (
            ContractRule.NOT_PUBLIC,
            "class TestClock:\n"
            "    def hours(self, module):\n        return module.HOURS\n"
            "    def test_a(self, family):\n        assert self.hours(family.clock)\n",
        ),
        (
            ContractRule.LIBRARY_LOST,
            "def clock(family):\n    return family.clock\n"
            "def test_a(family):\n    assert clock(family).HOURS\n",
        ),
        (ContractRule.LIBRARY_LOST, "def test_a(family):\n    assert [family.clock][0].HOURS\n"),
        (ContractRule.IMPORT, "def test_a(family):\n    from clock import HOURS\n    assert HOURS\n"),
        (
            ContractRule.FIXTURE,
            "import pytest\n@pytest.fixture(name='c')\ndef clock(family):\n    yield from [family.clock]\n"
            "def test_a(c):\n    assert c.HOURS\n",
        ),
        (
            ContractRule.FIXTURE,
            "from pytest import fixture as given\n@given\ndef hours():\n    return 24\n"
            "def test_a(family, hours):\n    assert family.clock.parse_minutes('24:01') < hours\n",
        ),
    ]
    for rule, source in detours:
        (tmp_path / "detour.py").write_text(source, encoding="utf-8")
        result, _ = submit_counterexample(lib_dir, "gen1_wrong", tmp_path / "detour.py", hash_seeds=(1,))
        assert not result["accepted"], source
        broken_rules = [each["rule"] for each in result.get("contract_violations", [])]
        assert rule.value in broken_rules if rule else not broken_rules, (source, result)


@pytest.mark.parametrize("private_tests_present", [False, True])
def test_a_preview_changes_no_files(tmp_path: pathlib.Path, private_tests_present: bool) -> None:
    # In a clone, which has no private tests, a plain `score` used to rewrite both board files.
    pose_library("toy", title="Toy", repo_root=tmp_path)
    options = []
    if private_tests_present:
        try:
            check_available()  # without this, nothing runs next to private tests
        except ConfinementError as reason:
            pytest.skip(str(reason))
        (tmp_path / "heldout" / "toy").mkdir(parents=True)
        (tmp_path / "heldout" / "toy" / "oracle.py").write_text("", encoding="utf-8")
        options = ["--public-only"]

    def files() -> dict[pathlib.Path, bytes]:
        return {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    before = files()
    assert main(["score", "toy", "gen0_baseline", "--root", str(tmp_path), *options]) == 0
    assert files() == before


def test_score_says_why_the_public_tests_did_not_pass(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # It used to print `public=0p/0f` and no reason, both for a library that needs a newer Python and
    # in a fresh clone without pytest.
    pose_library("toy", title="Toy", repo_root=tmp_path)
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "__init__.py").write_text("identity = 1 / 0\n", encoding="utf-8")
    assert main(["score", "toy", str(tmp_path / "broken"), "--root", str(tmp_path)]) == 1
    assert "ZeroDivisionError" in capsys.readouterr().out

    venv.create(tmp_path / "bare", symlinks=True)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bare" / "bin" / "python"))
    assert main(["score", "toy", "gen0_baseline", "--root", str(tmp_path)]) == 1
    assert "pip install pytest" in capsys.readouterr().out


def test_break_says_why_a_test_fails_on_the_reference(tmp_path: pathlib.Path) -> None:
    lib_dir = _toy_family(tmp_path)
    mistakes = [
        ("'mod'", "def test_a(mod):\n    assert mod.parse_minutes('0:01') == 1\n"),
        (  # the exception that ended the test, not the one it handled
            "AssertionError",
            "def test_a(family):\n"
            "    try:\n"
            "        family.clock.parse_minutes('noon')\n"
            "    except AttributeError:\n"
            "        raise AssertionError\n",
        ),
        (  # with a name longer than a line
            "AssertionError",
            "import pytest\n"
            "@pytest.mark.parametrize('text', ['24:00 ' * 14])\n"
            "def test_a(family, text):\n"
            "    assert family.clock.parse_minutes('0:01') == text\n",
        ),
    ]
    for reason, source in mistakes:
        (tmp_path / "mistake.py").write_text(source, encoding="utf-8")
        result, _ = submit_counterexample(lib_dir, "gen1_wrong", tmp_path / "mistake.py", hash_seeds=(1,))
        assert not result["accepted"]
        assert reason in str(result["first_error"]), result


@pytest.mark.parametrize("options", [[], ["--oracle-kind=stdlib", "--oracle-module=statistics"]])
def test_a_posed_library_asks_for_its_origin_and_points_only_at_files_it_has(
    tmp_path: pathlib.Path, options: list[str]
) -> None:
    # Its guide used to start with a `status.json` that only the maintainer adds, and nothing asked
    # where the code came from, not even for code taken from CPython.
    assert main(["pose", "toy", "--title", "Toy", "--root", str(tmp_path), *options]) == 0
    lib_dir = tmp_path / "libraries" / "toy"
    meta = load_metadata(lib_dir)
    assert meta.license_notes and meta.provenance

    guide = re.sub(r"<.*?>", "", (lib_dir / "join.txt").read_text(encoding="utf-8"))
    named = re.findall(r"[\w/]+\.(?:json|jsonl|py|txt)\b|libraries/[\w/]+|\breference/", guide)
    assert named
    assert [name for name in named if not any((top / name).exists() for top in (tmp_path, lib_dir))] == []


def test_board_commitment_and_pareto_frontier() -> None:
    with tempfile.TemporaryDirectory(prefix="test_commit_", dir=SHM_DIR) as td:
        root = pathlib.Path(td)
        (root / "oracle.py").write_text("x = 1\n", encoding="utf-8")
        h1 = compute_dir_commitment(root)

        # __pycache__ artifacts must not perturb commitment digest
        cache = root / "__pycache__"
        cache.mkdir()
        (cache / "oracle.cpython-313.pyc").write_bytes(b"\x00\x01\x02")
        assert compute_dir_commitment(root) == h1

        # Modifying source content changes digest
        (root / "oracle.py").write_text("x = 2\n", encoding="utf-8")
        assert compute_dir_commitment(root) != h1

    # 2-axis Pareto frontier: (total_mdl_bits_errnorm, speed_ratio); mean_blast_radius is diagnostic only
    entries = [
        {"candidate": "small_slow", "total_mdl_bits_errnorm": 100, "speed_ratio": 1.10, "mean_blast_radius": 99.0, "broken_by_breaker": False},
        {"candidate": "dominated", "total_mdl_bits_errnorm": 120, "speed_ratio": 1.12, "mean_blast_radius": 1.0, "broken_by_breaker": False},
        {"candidate": "fast_tradeoff", "total_mdl_bits_errnorm": 130, "speed_ratio": 0.80, "mean_blast_radius": 50.0, "broken_by_breaker": False},
        {"candidate": "broken_best", "total_mdl_bits_errnorm": 50, "speed_ratio": 0.50, "mean_blast_radius": 1.0, "broken_by_breaker": True},
    ]
    frontier = compute_pareto_frontier(entries)
    assert [e["candidate"] for e in frontier] == ["small_slow", "fast_tradeoff"]

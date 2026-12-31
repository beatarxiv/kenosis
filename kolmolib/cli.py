"""Command-line interface for `kolmolib` (`python3 -m kolmolib` and `score.pyz`).

Subcommands:
  demo      Compare three versions of a function using the real scorer, without a checkout
  kraft     Verify exact rational Kraft's inequality across all 18 AST-PCFG contexts & sub-codes
  score     Score a candidate directory/file on MDL, anti-smuggling, erased tests, oracle, speed/mem
  break     Submit a verified Breaker counterexample and re-check all active leaderboard candidates
  ablate    Run leave-one-out AST helper utility ablation on a candidate
  transfer  Score a blind transfer extension against a candidate (frozen-base conditional code)
  replay    Reproduce the public results for current leaders
  status    Show leaderboard, 2-axis Pareto frontier, and metrics for one or all libraries
  pose      Scaffold a new clean library skeleton under libraries/<lib_id>/
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Callable, Sequence
from typing import TypeVar

from kolmolib.board import OneLine, PathSegment, UnsafeText, load_metadata
from kolmolib.breaker import submit_counterexample
from kolmolib.confinement import ConfinementError
from kolmolib.runner import (
    EXIT_CANNOT_CONFINE,
    SuiteMismatch,
    _run_grade_subprocess,
    check_suite,
    erased_entry,
    find_repo_root,
    materialize_erased_stage,
    pose_library,
    run_ablate,
    run_grade_worker,
    run_oracle_worker,
    run_score,
    run_status,
    run_transfer,
)
from kolmolib.scorer import verify_kraft_inequality

EXIT_UNSAFE_TEXT = 2  # as argparse does for an argument it refuses


def _cmd_demo(args: argparse.Namespace) -> int:
    from dataclasses import asdict
    from kolmolib.demo import INPUTS, examples

    versions = examples()
    if args.json:
        print(json.dumps({"inputs": INPUTS, "versions": [asdict(v) for v in versions]}, indent=2))
        return 0

    original = versions[0]
    print("Keep an integer in the range 0 to 100, including both endpoints.")
    print("Each version is measured with the same scorer as a library entry.")
    for version in versions:
        print(f"\n{version.version} · {version.bits} bits")
        print(version.source)
        passed = 0
        for value, expected, actual in zip(INPUTS, original.outputs, version.outputs, strict=True):
            if actual == expected:
                passed += 1
            else:
                print(f"  clamp({value}) returned {actual}, expected {expected}")
        print(f"  {passed} of {len(INPUTS)} examples passed")
    print("\nA shorter program can miss a case. Try changing the tests before trusting the score.")
    return 0


def _cmd_kraft(args: argparse.Namespace) -> int:
    res = verify_kraft_inequality()
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        status = "PASS" if res["all_valid"] else "FAIL"
        print(
            f"Kraft verification: {status} | "
            f"AST types={res['ast_type_count']} | "
            f"bigram contexts={res['num_bigram_contexts']} (all exact 1: {res['all_contexts_exact_kraft_1']}) | "
            f"float={res['float_code_kraft_sum']} | "
            f"builtin={res['builtin_vocab_size']}/{1 << res['builtin_index_bits']}"
        )
    return 0 if res["all_valid"] else 1


def _cmd_score(args: argparse.Namespace) -> int:
    record, rc = run_score(
        args.lib_id,
        args.candidate_dir,
        repo_root=args.root,
        agent=args.agent,
        role=args.role,
        parent=args.parent,
        note=args.note,
        record=not args.no_record,
        skip_mutation=args.skip_mutation,
        public_only=args.public_only,
    )
    if args.json:
        print(json.dumps(record, indent=2))
        return rc

    verdict_str = str(record.get("verdict", "failed")).upper()
    digest_short = str(record.get("tree_sha256", ""))[:12]
    digest_tag = f" sha256={digest_short}" if digest_short else ""
    print(f"=== {record['library_id']}/{record['candidate']} [{verdict_str}]{digest_tag} ===")
    if record["public_only"] and not record["smuggling_clean"]:
        print("Static check failed. Public tests did not run.")
        for flag in record["smuggling_flags"]:
            print(f"  {flag}")
        return rc
    print(
        f"MDL (errnorm): {record['total_mdl_bits_errnorm']} bits "
        f"(raw={record['total_mdl_bits_raw']}, manifest={record['manifest_bits']}, "
        f"delta={record['delta_vs_baseline_bits']:+d}b / {record['delta_vs_baseline_pct']:+.2f}%) | "
        f"AST nodes={record['total_canon_ast_nodes']} | raw bytes={record['total_raw_bytes']}"
    )
    if record.get("basis_mdl_bits") is not None:
        print(
            f"Family MDL: two_part={record['total_mdl_bits_errnorm']}b = "
            f"basis({record['basis_mdl_bits']}b) + members({record.get('marginal_member_bits')}b) | "
            f"joint_pkg={record.get('joint_package_mdl_bits')}b"
        )
    mods = ", ".join(f"{k}={v}" for k, v in sorted(record["per_module_bits_errnorm"].items()))
    print(f"Per-module bits: {mods}")
    pt = record["public_tests"]
    smug = "OK" if record["smuggling_clean"] else str(record["smuggling_flags"])
    orc = record["oracle_summary"]
    sp = record["speed_mem"]
    mut = record["mutation_blast_radius"]
    pt_str = (
        f"skipped({pt.get('skipped_reason')})"
        if pt.get("skipped")
        else f"{pt.get('passed', 0)}p/{pt.get('failed', 0)}f"
    )
    orc_str = (
        f"skipped({orc.get('skipped_reason')})"
        if orc.get("skipped")
        else ("TIMEOUT" if orc.get("timeout") else f"{orc['passed']}/{orc['total']}")
    )
    spd_str = (
        f"skipped({sp.get('skipped_reason')})"
        if sp.get("skipped")
        else f"{sp.get('speed_ratio')}x mem={sp.get('peak_mem_ratio')}x ret={sp.get('cand_median_retained_bytes_per_round')}B"
    )
    mut_str = (
        f"skipped({mut.get('skipped_reason')})"
        if mut.get("skipped")
        else (
            f"inconclusive({mut.get('inconclusive_reason')})"
            if mut.get("inconclusive")
            else f"kill={mut.get('kill_rate_pct')}% survived={mut.get('survived')} timeout={mut.get('killed_timeout')}"
        )
    )
    if record["public_only"]:
        print(
            f"Public tests: {pt['passed']} passed, {pt['failed']} failed, "
            f"{pt['errors']} errors, {pt.get('skipped', 0)} skipped"
        )
        print("Private checks did not run. The leaderboard is unchanged.")
    else:
        print(
            f"Gates: smuggling={smug} | public={pt_str} | "
            f"oracle={orc_str} | speed={spd_str} | mut_diag={mut_str}"
        )
    if pt.get("first_error"):
        print(f"First error in the public tests: {pt['first_error']}")
    reds = record.get("top_cross_module_redundancies") or []
    if reds:
        print(f"Top redundancies ({len(reds)}):")
        for r in reds[:3]:
            print(
                f"  - [{r['kind']}] save~{r['estimated_global_savings_bits']}b "
                f"occ={r['occurrences']} files={r['distinct_files']} {r['template_preview']}"
            )
    return rc


def _cmd_break(args: argparse.Namespace) -> int:
    root = find_repo_root(args.root, lib_id=args.lib_id)
    lib_dir = root / "libraries" / args.lib_id

    speed_checker = None
    if args.check_speed and (root / "heldout" / args.lib_id / "oracle.py").is_file():
        meta = load_metadata(lib_dir)
        check_suite(root, meta)

        def _check_spd(cdir: pathlib.Path) -> dict:
            with materialize_erased_stage(erased_entry(cdir, meta)) as stage_dir:
                res, _ = _run_grade_subprocess(
                    root,
                    args.lib_id,
                    stage_dir,
                    mode="speed_mem",
                    timeout_s=meta.speed_timeout_s,
                )
                check_suite(root, meta)
                return res

        speed_checker = _check_spd

    res, rc = submit_counterexample(
        lib_dir,
        args.candidate_id,
        args.counterexample,
        agent=args.agent,
        note=args.note,
        check_speed=args.check_speed,
        speed_checker=speed_checker,
        preview=args.preview,
    )
    if args.json:
        print(json.dumps(res, indent=2))
    elif args.preview and res["would_accept"]:
        print(f"PREVIEW: The test would break {', '.join(res['would_break'])} "
              f"({res['failure_mode']}). No regression or board changes were recorded.")
    elif res.get("accepted"):
        print(
            f"ACCEPTED [{res['regression_id']}] on {res['library_id']}: "
            f"broken={res['broken_candidates']} ({res['failure_mode']}) | "
            f"active_regressions={res['active_breaker_regressions']}"
        )
    else:
        print(f"REJECTED: {res.get('error')}", file=sys.stderr)
    return rc


def _cmd_ablate(args: argparse.Namespace) -> int:
    report = run_ablate(
        args.lib_id,
        args.candidate_dir,
        repo_root=args.root,
        include_public=not args.private_only,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return 0
    print(f"=== Helper Ablation: {report['library_id']}/{report['candidate']} ({report['num_helpers']} helpers) ===")
    for h in report["helpers"][: args.top]:
        print(
            f"  {h['file']}:{h['name']:24s} calls={h['total_call_sites']:2d} "
            f"(local={h['local_call_sites']}, cross={h['cross_file_call_sites']}) "
            f"def={h['def_mdl_bits']:4d}b inline_delta={h['estimated_inlining_delta_bits']:+5d}b "
            f"[{h['verdict']}]"
        )
    return 0


def _cmd_transfer(args: argparse.Namespace) -> int:
    report, rc = run_transfer(
        args.lib_id,
        args.candidate_dir,
        args.extension,
        repo_root=args.root,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return rc
    mdl = report["mdl"]
    gr = report["transfer_grade"]
    verdict = str(report.get("verdict", "failed")).upper()
    print(f"=== Transfer: {report['library_id']}/{report['candidate']} [{verdict}] ===")
    print(
        f"Extension MDL ({mdl.get('mode')}): conditional={mdl.get('conditional_mdl_bits')}b | "
        f"standalone={mdl.get('standalone_mdl_bits_errnorm')}b | "
        f"nodes={mdl.get('delta_canon_ast_nodes')} | flags={mdl.get('ext_smuggling_flags')}"
    )
    if isinstance(mdl.get("per_module"), dict):
        for m_name, m_rep in sorted(mdl["per_module"].items()):
            print(
                f"  - {m_name:18s}: cond={m_rep.get('conditional_mdl_bits')}b "
                f"standalone={m_rep.get('standalone_mdl_bits')}b "
                f"refs={m_rep.get('num_base_refs')}"
            )
    if gr.get("skipped"):
        print(f"Transfer grade: skipped ({gr.get('skipped_reason')})")
    else:
        print(f"Transfer grade: {gr.get('passed')}/{gr.get('total')} (all_passed={gr.get('all_passed')})")
    return rc


def _cmd_replay(args: argparse.Namespace) -> int:
    from dataclasses import asdict
    from kolmolib.replay import replay

    results = replay(args.lib_id, repo_root=args.root)
    success = bool(results) and all(not result.issues for result in results)
    if args.json:
        print(json.dumps({"public_only": True, "success": success, "results": [asdict(r) for r in results]}, indent=2))
    elif results:
        print("Public replay of bit counts, source and transformed hashes, and tests.")
        print("Private tests, speed and memory checks were not run.")
        for result in results:
            print(result.summary())
    else:
        print("No libraries found. Run from a Kenosis checkout or use --root PATH.", file=sys.stderr)
    return 0 if success else (1 if results else 2)


def _cmd_status(args: argparse.Namespace) -> int:
    res = run_status(args.lib_id, repo_root=args.root)
    if args.lib_id is None and not res["libraries"]:
        print("No libraries found. Run from a Kenosis checkout or use --root PATH.", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(res, indent=2))
        return 0
    if args.lib_id is not None:
        meta = res["metadata"]
        st = res["status"]
        print(f"=== {meta['library_id']}: {meta['title']} ({meta['layout']}, {meta['oracle_kind']}) ===")
        if meta.get("heldout_commitment_sha256"):
            print(f"Held-out SHA-256: {meta['heldout_commitment_sha256']}")
        if st is None:
            print("No status.json recorded yet.")
            return 0
        best = st.get("current_best")
        if best:
            fam_tag = (
                f" (basis={best['basis_mdl_bits']}b + members={best.get('marginal_member_bits')}b)"
                if best.get("basis_mdl_bits") is not None
                else ""
            )
            print(
                f"Current best: {best['candidate']} | {best['total_mdl_bits_errnorm']}b{fam_tag} "
                f"({best['delta_vs_baseline_pct']:+.2f}%) | speed={best['speed_ratio']}x | "
                f"regressions={st['active_breaker_regressions']}"
            )
        print(f"Pareto frontier ({len(st['pareto_frontier'])}): {[r['candidate'] for r in st['pareto_frontier']]}")
        print(f"Leaderboard ({len(st['leaderboard'])}):")
        for row in st["leaderboard"]:
            brk = f" [BROKEN: {','.join(row['breaker_regressions'])}]" if row["broken_by_breaker"] else ""
            pf = " *" if row.get("on_pareto_frontier") else ""
            vtag = f" [{row.get('verdict', 'verified')}]" if row.get("verdict") != "verified" else ""
            print(
                f"  - {row['candidate']:20s} {row['total_mdl_bits_errnorm']:6d}b "
                f"({row['delta_vs_baseline_pct']:+6.2f}%) speed={row['speed_ratio']}x "
                f"surv={row.get('surviving_mutants')}{pf}{vtag}{brk}"
            )
        return 0

    libs = res["libraries"]
    print(f"{'Library':17s} {'Baseline':>9s} {'Best':>8s} {'Change':>8s} {'Time':>7s} {'Memory':>7s} {'Breakers':>8s}")
    for lib in libs:
        baseline = f"{lib['baseline_bits']:,}" if lib["baseline_bits"] is not None else "-"
        best_bits = f"{lib['best_bits']:,}" if lib["best_bits"] is not None else "-"
        delta = f"{lib['delta_vs_baseline_pct']:.2f}%" if lib["delta_vs_baseline_pct"] is not None else "-"
        time = f"{lib['speed_ratio']:.3f}x" if lib["speed_ratio"] is not None else "-"
        memory = f"{lib['peak_mem_ratio']:.3f}x" if lib["peak_mem_ratio"] is not None else "-"
        print(
            f"{lib['library_id']:17s} {baseline:>9s} {best_bits:>8s} {delta:>8s} "
            f"{time:>7s} {memory:>7s} {lib['active_breaker_regressions']:8d}"
        )
    print("Lengths in bits. Time and peak memory are relative to the reference.")
    return 0


def _cmd_pose(args: argparse.Namespace) -> int:
    lib_dir = pose_library(
        args.lib_id,
        title=args.title,
        description=args.description,
        layout=args.layout,
        oracle_kind=args.oracle_kind,
        oracle_module=args.oracle_module,
        repo_root=args.root,
    )
    meta = load_metadata(lib_dir)
    baseline = f"libraries/{meta.library_id}/archive/{meta.baseline_candidate}"
    code = f"{baseline}/" if meta.oracle_kind == "stdlib" else f"{baseline}/ and reference/"
    print(f"""Scaffolded new library at {lib_dir}

Next:
  1. Replace the starter code in {code}.
  2. In metadata.json, list its public names (`public_api`) and the modules it
     may import (`allowed_imports`). Say what its license is (`license_notes`)
     and where the code came from (`provenance`).
  3. Write public tests in tests_public/test_{meta.library_id}_public.py, and run them:
     python3 -m kolmolib score {meta.library_id} {baseline} --public-only
  4. Open an issue. The maintainer adds the private tests, their hash,
     status.json and history.jsonl.""")
    return 0


def _cmd_oracle_worker(args: argparse.Namespace) -> int:
    root = find_repo_root(args.root, lib_id=args.lib_id)
    return run_oracle_worker(root, args.lib_id, pathlib.Path(args.candidate_dir))


def _cmd_grade_worker(args: argparse.Namespace) -> int:
    root = find_repo_root(args.root, lib_id=args.lib_id)
    ext = pathlib.Path(args.extension) if args.extension else None
    return run_grade_worker(
        root,
        args.lib_id,
        pathlib.Path(args.candidate_dir),
        mode=args.mode,
        extension_path=ext,
    )


_Text = TypeVar("_Text", bound=str)


def _as(kind: Callable[[str], _Text]) -> Callable[[str], _Text]:
    """Parse an argument into `kind`. argparse shows the reason only for an error of its own."""

    def parse(text: str) -> _Text:
        try:
            return kind(text)
        except UnsafeText as error:
            raise argparse.ArgumentTypeError(str(error)) from None

    return parse


def build_parser() -> argparse.ArgumentParser:
    invocation = pathlib.Path(sys.argv[0]).name
    parser = argparse.ArgumentParser(
        prog="python3 -m kolmolib" if invocation == "__main__.py" else invocation,
        description="Kenosis measures the length of Python libraries and checks their behavior.",
        epilog="Try demo with just Python. From a checkout, use replay to check the current leaders.",
    )
    sub = parser.add_subparsers(title="commands", dest="command", metavar="command", required=True)

    demo = sub.add_parser("demo", help="Compare three tiny programs without a checkout")
    demo.add_argument("--json", action="store_true", help="Show source, bit counts and example outputs as JSON")
    demo.set_defaults(func=_cmd_demo)

    # kraft
    p_kraft = sub.add_parser("kraft", help="Verify the scorer’s probability tables")
    p_kraft.add_argument("--json", action="store_true", help="Output full JSON verification report")
    p_kraft.set_defaults(func=_cmd_kraft)

    # score
    p_score = sub.add_parser("score", help="Score an entry, preview with --public-only")
    p_score.add_argument("lib_id", type=_as(PathSegment), help="Library identifier under libraries/")
    p_score.add_argument("candidate_dir", help="Path to candidate dir/file (or archive name)")
    p_score.add_argument("--agent", type=_as(OneLine), default="anonymous", help="Agent identifier")
    p_score.add_argument(
        "--role",
        default="compressor",
        choices=["baseline", "compressor", "curator", "extender", "breaker"],
        help="Contributor role",
    )
    p_score.add_argument("--parent", type=_as(PathSegment), default=None, help="Parent candidate name")
    p_score.add_argument("--note", default="", help="Short note describing the change")
    p_score.add_argument("--no-record", action="store_true", help="Do not update status.json/history.jsonl")
    p_score.add_argument("--skip-mutation", action="store_true", help="Skip mutation diagnostic audit")
    p_score.add_argument("--public-only", action="store_true", help="Preview: skip the private tests, and record nothing")
    p_score.add_argument("--json", action="store_true", help="Print full JSON report")
    p_score.add_argument("--root", type=pathlib.Path, default=None, help="Workspace root containing libraries/")
    p_score.set_defaults(func=_cmd_score)

    # break
    p_break = sub.add_parser(
        "break", help="Check a counterexample, try --preview first",
        description="Use --preview to leave the board and regression suite unchanged. "
                    "Without it, an accepted test updates both in this checkout.",
    )
    p_break.add_argument("lib_id", type=_as(PathSegment), help="Library identifier under libraries/")
    p_break.add_argument("candidate_id", help="Target candidate name under archive/")
    p_break.add_argument("counterexample", type=pathlib.Path, help="Counterexample pytest file")
    p_break.add_argument("--agent", type=_as(OneLine), default="breaker", help="Agent identifier")
    p_break.add_argument("--note", default="", help="Short description of bug demonstrated")
    p_break.add_argument("--check-speed", action="store_true", help="Also accept speed/memory gate failures")
    p_break.add_argument("--preview", action="store_true", help="Check the test without changing the regression suite or leaderboard")
    p_break.add_argument("--json", action="store_true", help="Print full JSON result")
    p_break.add_argument("--root", type=pathlib.Path, default=None, help="Workspace root containing libraries/")
    p_break.set_defaults(func=_cmd_break)

    # ablate
    p_ablate = sub.add_parser("ablate", help="Estimate how many bits each helper saves")
    p_ablate.add_argument("lib_id", type=_as(PathSegment), help="Library identifier under libraries/")
    p_ablate.add_argument("candidate_dir", help="Path to candidate dir/file (or archive name)")
    p_ablate.add_argument("--top", type=int, default=20, help="Number of helpers to display")
    p_ablate.add_argument("--private-only", action="store_true", help="Show private helpers only")
    p_ablate.add_argument("--json", action="store_true", help="Print full JSON report")
    p_ablate.add_argument("--root", type=pathlib.Path, default=None, help="Workspace root containing libraries/")
    p_ablate.set_defaults(func=_cmd_ablate)

    # transfer
    p_trans = sub.add_parser("transfer", help="Measure an extension to an existing entry")
    p_trans.add_argument("lib_id", type=_as(PathSegment), help="Library identifier under libraries/")
    p_trans.add_argument("candidate_dir", help="Path to candidate dir/file (or archive name)")
    p_trans.add_argument("extension", type=pathlib.Path, help="Path to extension.py")
    p_trans.add_argument("--json", action="store_true", help="Print full JSON report")
    p_trans.add_argument("--root", type=pathlib.Path, default=None, help="Workspace root containing libraries/")
    p_trans.set_defaults(func=_cmd_transfer)

    p_replay = sub.add_parser("replay", help="Replay the public results for one leader or all leaders")
    p_replay.add_argument("lib_id", type=_as(PathSegment), nargs="?", metavar="LIBRARY")
    p_replay.add_argument("--root", type=pathlib.Path, help="Checkout containing libraries/")
    p_replay.add_argument("--json", action="store_true", help="Print JSON results")
    p_replay.set_defaults(func=_cmd_replay)

    # status
    p_stat = sub.add_parser("status", help="Show status for one library or all libraries")
    p_stat.add_argument("lib_id", type=_as(PathSegment), nargs="?", default=None, help="Optional library identifier")
    p_stat.add_argument("--json", action="store_true", help="Print JSON status")
    p_stat.add_argument("--root", type=pathlib.Path, default=None, help="Workspace root containing libraries/")
    p_stat.set_defaults(func=_cmd_status)

    # pose
    p_pose = sub.add_parser("pose", help="Scaffold a new library skeleton under libraries/<lib_id>/")
    p_pose.add_argument("lib_id", type=_as(PathSegment), help="New library identifier (lowercase_snake_case)")
    p_pose.add_argument("--title", type=_as(OneLine), required=True, help="Human-readable library title")
    p_pose.add_argument("--description", default="", help="Short library description")
    p_pose.add_argument("--layout", default="package", choices=["package", "module", "family"])
    p_pose.add_argument("--oracle-kind", default="local_reference", choices=["local_reference", "stdlib"])
    p_pose.add_argument("--oracle-module", default=None, help="Stdlib module name (when oracle-kind=stdlib)")
    p_pose.add_argument("--root", type=pathlib.Path, default=None, help="Workspace root containing libraries/")
    p_pose.set_defaults(func=_cmd_pose)

    # internal sandboxed workers
    p_ow = sub.add_parser("_oracle_worker")
    p_ow.add_argument("lib_id", type=_as(PathSegment))
    p_ow.add_argument("candidate_dir")
    p_ow.add_argument("--root", type=pathlib.Path, default=None)
    p_ow.set_defaults(func=_cmd_oracle_worker)

    p_gw = sub.add_parser("_grade_worker")
    p_gw.add_argument("lib_id", type=_as(PathSegment))
    p_gw.add_argument("candidate_dir")
    p_gw.add_argument("--mode", default="oracle", choices=["oracle", "speed_mem", "transfer"])
    p_gw.add_argument("--extension", type=pathlib.Path, default=None)
    p_gw.add_argument("--root", type=pathlib.Path, default=None)
    p_gw.set_defaults(func=_cmd_grade_worker)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except ConfinementError as error:
        print(f"cannot grade here: {error}", file=sys.stderr)
        return EXIT_CANNOT_CONFINE
    except SuiteMismatch as error:
        print(error, file=sys.stderr)
        return 2
    except UnsafeText as error:
        print(f"refused: {error}", file=sys.stderr)
        return EXIT_UNSAFE_TEXT
    except SyntaxError as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    except FileNotFoundError as error:  # such as a mistyped library or entry
        if error.filename and pathlib.Path(error.filename).name == "metadata.json":
            print(
                f"Cannot find library {pathlib.Path(error.filename).parent.name!r}. Check its name with status "
                "and run from a Kenosis checkout or use --root PATH.",
                file=sys.stderr,
            )
        else:
            print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""Kenosis measures Python library length and checks behavior.

The kolmolib package uses only the Python 3.12 or 3.13 standard library.
"""

from __future__ import annotations

__version__ = "0.2.0"

from kolmolib.audit import audit_files, audit_smuggling
from kolmolib.bench import (
    benchmark_per_function_speed_mem,
    benchmark_speed_mem,
    run_mutation_blast_radius,
    thresholds_from_metadata,
)
from kolmolib.board import (
    BoardStatus,
    BreakerRecord,
    CandidateRecord,
    TargetMetadata,
    Verdict,
    compute_dir_commitment,
    compute_files_sha256,
    compute_pareto_frontier,
    load_metadata,
    load_status,
    rebuild_board_status,
    sanitize_event_for_history,
    save_metadata,
)
from kolmolib.breaker import (
    BREAKER_HASH_SEEDS,
    namespace_test_source,
    submit_counterexample,
    validate_breaker_test_ast,
)
from kolmolib.runner import (
    install_candidate_sandbox,
    load_candidate,
    load_reference,
    materialize_erased_stage,
    pose_library,
    run_ablate,
    run_score,
    run_status,
    run_transfer,
)
from kolmolib.scorer import (
    ConditionalExtensionReport,
    CrossModuleRedundancyFinding,
    ExtensionDeltaReport,
    HelperAblationResult,
    PackageScoreReport,
    ScoreReport,
    ablate_helpers,
    canonicalize_module,
    emit_erased_package,
    emit_erased_source,
    find_redundancies,
    find_redundancies_multi,
    score_extension_conditional,
    score_extension_delta,
    score_package,
    score_source,
    strip_leading_docstring,
    verify_kraft_inequality,
)

__all__ = [
    "__version__",
    # scorer
    "ScoreReport",
    "ConditionalExtensionReport",
    "ExtensionDeltaReport",
    "PackageScoreReport",
    "CrossModuleRedundancyFinding",
    "HelperAblationResult",
    "verify_kraft_inequality",
    "audit_files",
    "audit_smuggling",
    "strip_leading_docstring",
    "canonicalize_module",
    "emit_erased_source",
    "emit_erased_package",
    "score_source",
    "score_extension_conditional",
    "score_extension_delta",
    "score_package",
    "find_redundancies",
    "find_redundancies_multi",
    "ablate_helpers",
    # bench
    "benchmark_speed_mem",
    "benchmark_per_function_speed_mem",
    "thresholds_from_metadata",
    "run_mutation_blast_radius",
    # board
    "Verdict",
    "TargetMetadata",
    "CandidateRecord",
    "BreakerRecord",
    "BoardStatus",
    "compute_dir_commitment",
    "compute_files_sha256",
    "compute_pareto_frontier",
    "sanitize_event_for_history",
    "load_metadata",
    "save_metadata",
    "load_status",
    "rebuild_board_status",
    # breaker
    "BREAKER_HASH_SEEDS",
    "validate_breaker_test_ast",
    "namespace_test_source",
    "submit_counterexample",
    # runner
    "install_candidate_sandbox",
    "materialize_erased_stage",
    "load_candidate",
    "load_reference",
    "run_score",
    "run_ablate",
    "run_transfer",
    "run_status",
    "pose_library",
]

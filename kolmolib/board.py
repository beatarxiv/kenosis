"""Typed dataclasses, explicit verdicts, content-hash identity, SHA-256 commitment hashing,
2-axis Pareto frontier computation, path/diagnostic sanitization, and locked JSON / JSONL board
persistence (`metadata.json`, `status.json`, `history.jsonl`).

Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import ast
import datetime
import fcntl
import hashlib
import json
import math
import pathlib
import re
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from kolmolib.audit import LISTED_NAMES

TARGET_SCHEMA = "kolmolib-target/2"
STATUS_SCHEMA = "kolmolib-status/2"

_COMMITMENT_IGNORE_DIRS = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache"})
_COMMITMENT_IGNORE_SUFFIXES = (".pyc", ".pyo")
_COMMITMENT_IGNORE_NAMES = frozenset({".DS_Store"})

_HOME_PATH_RE = re.compile(r"(?:/home/|/Users/|/root/)[^\s\"',:;)}\]]*")

_PRIVATE_DIAGNOSTIC_KEYS = frozenset({
    "error",
    "traceback",
    "failures",
    "failure_samples",
    "_debug_failure_samples",
    "debug_failures",
    "reference_output",
    "candidate_output",
    "failures_by_category",
    "detail",
    "details",
})


class Verdict(str, Enum):
    """Explicit grading verdict for every candidate evaluation."""

    VERIFIED = "verified"
    PREVIEW = "preview"
    FAILED = "failed"
    INCONCLUSIVE = "inconclusive"
    STALE = "stale"


VERDICT_VALUES: frozenset[str] = frozenset(v.value for v in Verdict)


# ----------------------------------------- Names From Outside
# Contributors choose these texts, and they end up in a path, in an import or on a line of a file.
# Each is parsed into one of these types where it enters, so nothing later has to check it again.
class UnsafeText(ValueError):
    """A contributor's text cannot be used as what it is given for."""


class PathSegment(str):
    """The name of a library, an entry or a file: one part of a path, and never more.

    It has no separator, is never `..`, and looks like neither a hidden file nor an option.
    """

    _form = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,99}")
    _wanted = "a name of up to 100 letters, digits, `_`, `-` and `.`, with neither `-` nor `.` in front"

    def __new__(cls, text: object) -> PathSegment:
        if not isinstance(text, str) or not cls._form.fullmatch(text):
            raise UnsafeText(f"{str(text)[:120]!r} is not {cls._wanted}")
        return super().__new__(cls, text)


class SourceFile(PathSegment):
    """The name of a Python file that is also imported, such as `basis.py`."""

    _form = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,96}\.py")
    _wanted = "the name of a Python file that can be imported"

    @property
    def module(self) -> str:
        return self.removesuffix(".py")


class OneLine(str):
    """A short text for people to read, such as an agent's name or a title."""

    def __new__(cls, text: object) -> OneLine:
        if not isinstance(text, str) or not text.strip() or not text.isprintable() or len(text) > 100:
            raise UnsafeText(f"{str(text)[:120]!r} is not one line of up to 100 printable characters")
        return super().__new__(cls, text)


def _is_standard_module(name: object) -> bool:
    top, *rest = name.split(".") if isinstance(name, str) else [""]
    return top in sys.stdlib_module_names and all(part.isidentifier() for part in rest)


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def scrub_local_paths(obj: Any) -> Any:
    """Recursively scrub local `/home/<user>/...` and `/Users/<user>/...` paths."""
    if isinstance(obj, str):
        return _HOME_PATH_RE.sub("<local-path>", obj)
    if isinstance(obj, dict):
        return {k: scrub_local_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub_local_paths(v) for v in obj]
    if isinstance(obj, tuple):
        return [scrub_local_paths(v) for v in obj]
    return obj


def sanitize_oracle_summary(oracle_summary: dict[str, Any]) -> dict[str, Any]:
    """Strip hidden oracle exception messages, failure tracebacks, and private diagnostics.

    Public receipts and `history.jsonl` record only pass/fail booleans and aggregate counts.
    """
    if not isinstance(oracle_summary, dict):
        return {"skipped": True, "passed": 0, "total": 0, "all_passed": False}

    out: dict[str, Any] = {
        "skipped": bool(oracle_summary.get("skipped", False)),
        "passed": int(oracle_summary.get("passed", 0)),
        "total": int(oracle_summary.get("total", 0)),
        "all_passed": bool(oracle_summary.get("all_passed", False)),
    }
    if oracle_summary.get("skipped_reason"):
        out["skipped_reason"] = str(oracle_summary["skipped_reason"])
    if oracle_summary.get("timeout"):
        out["timeout"] = True
    if oracle_summary.get("sandbox_violation"):
        out["sandbox_violation"] = True
    if oracle_summary.get("error") or oracle_summary.get("failed_import_or_runtime"):
        out["failed_import_or_runtime"] = True
    failed_count = max(0, out["total"] - out["passed"])
    out["failed"] = failed_count
    return out


def sanitize_speed_mem(speed_mem: dict[str, Any]) -> dict[str, Any]:
    """Keep aggregate/per-function numeric metrics and booleans; drop tracebacks/errors."""
    if not isinstance(speed_mem, dict):
        return {
            "skipped": True,
            "pass_speed_gate": False,
            "pass_mem_gate": False,
            "pass_all_gates": False,
        }
    allowed_keys = {
        "skipped",
        "skipped_reason",
        "timeout",
        "sandbox_violation",
        "unique_input_fraction",
        "unique_identity_fraction",
        "rounds",
        "sub_batches_per_round",
        "cand_median_ms",
        "ref_median_ms",
        "speed_ratio",
        "initial_speed_ratio",
        "retry_speed_ratio",
        "retried_borderline",
        "cand_median_peak_bytes",
        "ref_median_peak_bytes",
        "peak_mem_ratio",
        "cand_median_retained_bytes_per_round",
        "ref_median_retained_bytes_per_round",
        "cand_retained_bytes_per_key",
        "ref_retained_bytes_per_key",
        "horizon_retained_bytes",
        "worst_speed_function",
        "worst_peak_mem_function",
        "pass_speed_gate",
        "pass_mem_gate",
        "pass_all_gates",
        "thresholds",
        "per_function_summary",
    }
    cleaned: dict[str, Any] = {}
    for k, v in speed_mem.items():
        if k in allowed_keys:
            cleaned[k] = scrub_local_paths(v)
    if "per_function" in speed_mem and isinstance(speed_mem["per_function"], dict):
        cleaned["per_function_summary"] = {
            fn: {
                "speed_ratio": sub.get("speed_ratio"),
                "peak_mem_ratio": sub.get("peak_mem_ratio"),
                "cand_median_retained_bytes_per_round": sub.get("cand_median_retained_bytes_per_round"),
                "cand_retained_bytes_per_key": sub.get("cand_retained_bytes_per_key"),
                "pass_speed_gate": bool(sub.get("pass_speed_gate", False)),
                "pass_mem_gate": bool(sub.get("pass_mem_gate", False)),
                "pass_all_gates": bool(sub.get("pass_all_gates", False)),
            }
            for fn, sub in sorted(speed_mem["per_function"].items())
            if isinstance(sub, dict)
        }
    if speed_mem.get("error"):
        cleaned["runtime_error"] = True
    return cleaned


def sanitize_event_for_history(event: dict[str, Any]) -> dict[str, Any]:
    """Sanitize a board history event before writing to public `history.jsonl`."""
    clean = dict(event)
    if "oracle_summary" in clean and isinstance(clean["oracle_summary"], dict):
        clean["oracle_summary"] = sanitize_oracle_summary(clean["oracle_summary"])
    if "speed_mem" in clean and isinstance(clean["speed_mem"], dict):
        clean["speed_mem"] = sanitize_speed_mem(clean["speed_mem"])
    if "public_tests" in clean and isinstance(clean["public_tests"], dict):
        pt = dict(clean["public_tests"])
        # Pytest output can contain temporary paths and arbitrary text from the entry.
        # Keep diagnostics for the caller and publish only the structured test results.
        pt.pop("tail", None)
        pt.pop("first_error", None)
        clean["public_tests"] = pt
    # Strip any leftover private diagnostic keys at top level
    for pk in _PRIVATE_DIAGNOSTIC_KEYS:
        clean.pop(pk, None)
    return scrub_local_paths(clean)


def compute_files_sha256(files: dict[str, str]) -> str:
    """Deterministic content SHA-256 over a `{rel_path: utf8_source}` mapping."""
    h = hashlib.sha256()
    for rel in sorted(files):
        data = files[rel].encode("utf-8")
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(f"{len(data)}\n".encode("ascii"))
        h.update(data)
        h.update(b"\n")
    return h.hexdigest()


def compute_dir_commitment(path: pathlib.Path | str) -> str:
    """Deterministic SHA-256 commitment over sorted relative file paths and raw file bytes.

    Ignores Python bytecode caches (`__pycache__`, `*.pyc`, `*.pyo`) and `.DS_Store` so running
    tests or importing modules inside `heldout/<lib_id>/` never perturbs the commitment digest.
    """
    root = pathlib.Path(path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Commitment path does not exist: {root}")

    h = hashlib.sha256()
    if root.is_file():
        data = root.read_bytes()
        h.update(root.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(f"{len(data)}\n".encode("ascii"))
        h.update(data)
        h.update(b"\n")
        return h.hexdigest()

    files: list[tuple[str, pathlib.Path]] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if any(part in _COMMITMENT_IGNORE_DIRS for part in rel_parts):
            continue
        if p.name in _COMMITMENT_IGNORE_NAMES or p.name.endswith(_COMMITMENT_IGNORE_SUFFIXES):
            continue
        files.append((p.relative_to(root).as_posix(), p))

    files.sort(key=lambda item: item[0])
    for rel, fpath in files:
        data = fpath.read_bytes()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(f"{len(data)}\n".encode("ascii"))
        h.update(data)
        h.update(b"\n")
    return h.hexdigest()


def parse_verdict(
    raw_verdict: str | Verdict | None,
    *,
    passed_all_gates: bool = False,
    public_only: bool = False,
    oracle_summary: dict[str, Any] | None = None,
    speed_mem: dict[str, Any] | None = None,
    smuggling_clean: bool = True,
    public_tests: dict[str, Any] | None = None,
) -> Verdict:
    """Resolve an explicit typed `Verdict`, never promoting previews or skipped gates to `VERIFIED`."""
    if isinstance(raw_verdict, Verdict):
        v = raw_verdict
    elif isinstance(raw_verdict, str) and raw_verdict in VERDICT_VALUES:
        v = Verdict(raw_verdict)
    else:
        v = None

    orc = oracle_summary or {}
    sp = speed_mem or {}
    pt = public_tests or {}

    orc_ran_and_passed = (
        not bool(orc.get("skipped", False))
        and bool(orc.get("all_passed", False))
        and int(orc.get("total", 0)) > 0
    )
    sp_ran_and_passed = (
        not bool(sp.get("skipped", False))
        and bool(sp.get("pass_all_gates", False))
    )
    # Legacy reports used a boolean "passed". A count alone cannot establish success.
    pub_passed = (
        pt.get("all_passed", pt.get("passed")) is True
        and bool(pt.get("passed", True))
        and not any(pt.get(key) for key in ("failed", "errors", "skipped", "exit_code", "timeout"))
    )

    if v is not None and v != Verdict.VERIFIED:
        return v

    # Only legacy records infer a preview from a skipped oracle.
    if public_only or (v is None and orc.get("skipped", False)):
        if smuggling_clean and pub_passed:
            return Verdict.PREVIEW
        return Verdict.FAILED
    if passed_all_gates and smuggling_clean and pub_passed and orc_ran_and_passed and sp_ran_and_passed:
        return Verdict.VERIFIED
    return Verdict.FAILED


@dataclass(frozen=True)
class TargetMetadata:
    """What a library's `metadata.json` says. A record with an unsafe name in it cannot be made."""

    library_id: PathSegment
    title: OneLine
    description: str = ""
    schema: str = TARGET_SCHEMA
    layout: str = "package"  # "package" | "module" | "family"
    oracle_kind: str = "local_reference"  # "local_reference" | "stdlib"
    oracle_module: str | None = None
    entry_module: SourceFile | None = None
    basis_file: SourceFile = SourceFile("basis.py")
    member_modules: tuple[SourceFile, ...] = ()
    required_files: tuple[str, ...] = ()
    allowed_imports: tuple[str, ...] = ()
    baseline_candidate: PathSegment = PathSegment("gen0_baseline")
    public_test_env_var: str = "KOLMOLIB_CANDIDATE_DIR"
    heldout_commitment_sha256: str = ""
    speed_max_ratio: float = 1.15
    peak_mem_max_ratio: float = 2.0
    retained_bytes_max_per_round: int = 32768
    retained_bytes_max_per_key: float = 64.0
    oracle_timeout_s: float = 30.0
    speed_timeout_s: float = 120.0
    public_api: tuple[str, ...] = ()
    tie_break_policy: str = ""
    license_notes: str = ""
    provenance: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, value in (
            ("library_id", PathSegment(self.library_id)),
            ("title", OneLine(self.title)),
            ("entry_module", SourceFile(self.entry_module) if self.entry_module else None),
            ("basis_file", SourceFile(self.basis_file)),
            ("member_modules", tuple(SourceFile(each) for each in self.member_modules)),
            ("baseline_candidate", PathSegment(self.baseline_candidate)),
        ):
            object.__setattr__(self, name, value)
        if self.layout not in ("package", "module", "family"):
            raise UnsafeText(f"there is no layout {self.layout!r}")
        if self.oracle_module and not _is_standard_module(self.oracle_module):
            raise UnsafeText(f"oracle_module {self.oracle_module!r} is not in the standard library")
        # The audit refuses an unlisted module, but the process that runs an entry imports what is here.
        for module in self.allowed_imports:
            if module not in LISTED_NAMES or module == "pytest":
                raise UnsafeText(f"allowed_imports has {module!r}, which `kolmolib/audit.py` does not list")
        if not re.fullmatch(r"KOLMOLIB_[A-Z_]+", self.public_test_env_var):
            raise UnsafeText("public_test_env_var must start with KOLMOLIB_")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "schema": self.schema,
            "library_id": self.library_id,
            "title": self.title,
            "description": self.description,
            "layout": self.layout,
            "oracle_kind": self.oracle_kind,
            "oracle_module": self.oracle_module,
            "entry_module": self.entry_module or "",
            "required_files": list(self.required_files),
            "allowed_imports": list(self.allowed_imports),
            "baseline_candidate": self.baseline_candidate,
            "public_test_env_var": self.public_test_env_var,
            "heldout_commitment_sha256": self.heldout_commitment_sha256,
            "speed_max_ratio": self.speed_max_ratio,
            "peak_mem_max_ratio": self.peak_mem_max_ratio,
            "retained_bytes_max_per_round": self.retained_bytes_max_per_round,
            "retained_bytes_max_per_key": self.retained_bytes_max_per_key,
            "oracle_timeout_s": self.oracle_timeout_s,
            "speed_timeout_s": self.speed_timeout_s,
            "public_api": list(self.public_api),
        }
        if self.layout == "family" or self.member_modules or self.basis_file != "basis.py":
            d["basis_file"] = self.basis_file
            d["member_modules"] = list(self.member_modules)
        if self.tie_break_policy:
            d["tie_break_policy"] = self.tie_break_policy
        if self.license_notes:
            d["license_notes"] = self.license_notes
        if self.provenance:
            d["provenance"] = self.provenance
        for k, v in self.extra.items():
            if k not in d:
                d[k] = v
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TargetMetadata:
        known = {
            "schema", "library_id", "title", "description", "layout", "oracle_kind",
            "oracle_module", "entry_module", "basis_file", "member_modules",
            "required_files", "allowed_imports",
            "baseline_candidate", "public_test_env_var", "heldout_commitment_sha256",
            "speed_max_ratio", "peak_mem_max_ratio", "retained_bytes_max_per_round",
            "retained_bytes_max_per_key", "oracle_timeout_s", "speed_timeout_s",
            "public_api", "tie_break_policy", "license_notes", "provenance",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        lib_id = PathSegment(data.get("library_id") or data.get("id"))
        return cls(
            schema=str(data.get("schema", TARGET_SCHEMA)),
            library_id=lib_id,
            title=OneLine(data.get("title", lib_id)),
            description=str(data.get("description", "")),
            layout=str(data.get("layout", "package")),
            oracle_kind=str(data.get("oracle_kind", "local_reference")),
            oracle_module=data.get("oracle_module"),
            entry_module=data.get("entry_module"),
            basis_file=SourceFile(data.get("basis_file") or "basis.py"),
            member_modules=tuple(data.get("member_modules", ())),
            required_files=tuple(data.get("required_files", ())),
            allowed_imports=tuple(data.get("allowed_imports", ())),
            baseline_candidate=data.get("baseline_candidate", "gen0_baseline"),
            public_test_env_var=str(data.get("public_test_env_var", "KOLMOLIB_CANDIDATE_DIR")),
            heldout_commitment_sha256=str(data.get("heldout_commitment_sha256", "")),
            speed_max_ratio=float(data.get("speed_max_ratio", 1.15)),
            peak_mem_max_ratio=float(data.get("peak_mem_max_ratio", 2.0)),
            retained_bytes_max_per_round=int(data.get("retained_bytes_max_per_round", 32768)),
            retained_bytes_max_per_key=float(data.get("retained_bytes_max_per_key", 64.0)),
            oracle_timeout_s=float(data.get("oracle_timeout_s", 30.0)),
            speed_timeout_s=float(data.get("speed_timeout_s", 120.0)),
            public_api=tuple(data.get("public_api", ())),
            tie_break_policy=str(data.get("tie_break_policy", "")),
            license_notes=str(data.get("license_notes", "")),
            provenance=str(data.get("provenance", "")),
            extra=extra,
        )


@dataclass(frozen=True)
class CandidateRecord:
    timestamp: str
    library_id: str
    candidate: str
    agent: str
    role: str
    parent: str | None
    note: str
    passed_all_gates: bool
    public_only: bool
    total_mdl_bits_errnorm: int
    total_mdl_bits_raw: int
    manifest_bits: int
    total_canon_ast_nodes: int
    total_canon_tokens: int
    total_raw_bytes: int
    delta_vs_baseline_bits: int
    delta_vs_baseline_pct: float
    per_module_bits_errnorm: dict[str, int]
    smuggling_clean: bool
    smuggling_flags: tuple[str, ...]
    errnorm_enabled: bool
    errnorm_escape_reasons: tuple[str, ...]
    public_tests: dict[str, Any]
    oracle_summary: dict[str, Any]
    speed_mem: dict[str, Any]
    mutation_blast_radius: dict[str, Any]
    top_cross_module_redundancies: list[dict[str, Any]]
    kind: str = "score"
    verdict: str = ""
    tree_sha256: str = ""
    erased_tree_sha256: str = ""
    heldout_commitment_sha256: str = ""
    basis_mdl_bits: int | None = None
    marginal_member_bits: int | None = None
    joint_package_mdl_bits: int | None = None
    member_conditional_bits: dict[str, int] | None = None

    def __post_init__(self) -> None:
        resolved = parse_verdict(
            self.verdict or None,
            passed_all_gates=self.passed_all_gates,
            public_only=self.public_only,
            oracle_summary=self.oracle_summary,
            speed_mem=self.speed_mem,
            smuggling_clean=self.smuggling_clean,
            public_tests=self.public_tests,
        )
        object.__setattr__(self, "verdict", resolved.value)
        if resolved != Verdict.VERIFIED:
            object.__setattr__(self, "passed_all_gates", False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["smuggling_flags"] = list(self.smuggling_flags)
        d["errnorm_escape_reasons"] = list(self.errnorm_escape_reasons)
        for opt_k in (
            "basis_mdl_bits",
            "marginal_member_bits",
            "joint_package_mdl_bits",
            "member_conditional_bits",
        ):
            if d.get(opt_k) is None:
                d.pop(opt_k, None)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateRecord:
        return cls(
            kind=str(data.get("kind", "score")),
            timestamp=str(data["timestamp"]),
            library_id=str(data.get("library_id", "")),
            candidate=str(data["candidate"]),
            agent=str(data.get("agent", "anonymous")),
            role=str(data.get("role", "compressor")),
            parent=data.get("parent"),
            note=str(data.get("note", "")),
            passed_all_gates=bool(data.get("passed_all_gates", False)),
            public_only=bool(data.get("public_only", False)),
            total_mdl_bits_errnorm=int(data["total_mdl_bits_errnorm"]),
            total_mdl_bits_raw=int(data.get("total_mdl_bits_raw", data["total_mdl_bits_errnorm"])),
            manifest_bits=int(data.get("manifest_bits", 0)),
            total_canon_ast_nodes=int(data.get("total_canon_ast_nodes", 0)),
            total_canon_tokens=int(data.get("total_canon_tokens", 0)),
            total_raw_bytes=int(data.get("total_raw_bytes", 0)),
            delta_vs_baseline_bits=int(data.get("delta_vs_baseline_bits", 0)),
            delta_vs_baseline_pct=float(data.get("delta_vs_baseline_pct", 0.0)),
            per_module_bits_errnorm=dict(data.get("per_module_bits_errnorm", {})),
            smuggling_clean=bool(data.get("smuggling_clean", True)),
            smuggling_flags=tuple(data.get("smuggling_flags", ())),
            errnorm_enabled=bool(data.get("errnorm_enabled", True)),
            errnorm_escape_reasons=tuple(data.get("errnorm_escape_reasons", ())),
            public_tests=dict(data.get("public_tests", {})),
            oracle_summary=dict(data.get("oracle_summary", {})),
            speed_mem=dict(data.get("speed_mem", {})),
            mutation_blast_radius=dict(data.get("mutation_blast_radius", {})),
            top_cross_module_redundancies=list(data.get("top_cross_module_redundancies", [])),
            verdict=str(data.get("verdict", "")),
            tree_sha256=str(data.get("tree_sha256", "")),
            erased_tree_sha256=str(data.get("erased_tree_sha256", "")),
            heldout_commitment_sha256=str(data.get("heldout_commitment_sha256", "")),
            basis_mdl_bits=(
                int(data["basis_mdl_bits"]) if data.get("basis_mdl_bits") is not None else None
            ),
            marginal_member_bits=(
                int(data["marginal_member_bits"])
                if data.get("marginal_member_bits") is not None
                else None
            ),
            joint_package_mdl_bits=(
                int(data["joint_package_mdl_bits"])
                if data.get("joint_package_mdl_bits") is not None
                else None
            ),
            member_conditional_bits=(
                {str(k): int(v) for k, v in data["member_conditional_bits"].items()}
                if isinstance(data.get("member_conditional_bits"), dict)
                else None
            ),
        )


@dataclass(frozen=True)
class BreakerRecord:
    timestamp: str
    library_id: str
    regression_id: str
    target_candidate: str
    broken_candidates: tuple[str, ...]
    agent: str
    failure_mode: str
    test_functions: tuple[str, ...]
    note: str = ""
    role: str = "breaker"
    kind: str = "breaker"
    broken_digests: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "timestamp": self.timestamp,
            "library_id": self.library_id,
            "regression_id": self.regression_id,
            "target_candidate": self.target_candidate,
            "candidate": self.target_candidate,
            "broken_candidates": list(self.broken_candidates),
            "broken_digests": list(self.broken_digests),
            "agent": self.agent,
            "role": self.role,
            "failure_mode": self.failure_mode,
            "test_functions": list(self.test_functions),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BreakerRecord:
        target = str(data.get("target_candidate") or data.get("candidate") or "")
        broken = tuple(data.get("broken_candidates") or ([target] if target else []))
        return cls(
            kind=str(data.get("kind", "breaker")),
            timestamp=str(data["timestamp"]),
            library_id=str(data.get("library_id", "")),
            regression_id=str(data["regression_id"]),
            target_candidate=target,
            broken_candidates=broken,
            broken_digests=tuple(data.get("broken_digests") or ()),
            agent=str(data.get("agent", "breaker")),
            role=str(data.get("role", "breaker")),
            failure_mode=str(data.get("failure_mode", "functional")),
            test_functions=tuple(data.get("test_functions", ())),
            note=str(data.get("note", "")),
        )


@dataclass(frozen=True)
class BoardStatus:
    library_id: str
    updated_at: str
    heldout_commitment_sha256: str
    active_breaker_regressions: int
    baseline: dict[str, Any]
    current_best: dict[str, Any] | None
    pareto_frontier: list[dict[str, Any]]
    leaderboard: list[dict[str, Any]]
    top_cross_module_redundancies: list[dict[str, Any]]
    recent_events: list[dict[str, Any]]
    schema: str = STATUS_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BoardStatus:
        return cls(
            schema=str(data.get("schema", STATUS_SCHEMA)),
            library_id=str(data.get("library_id", "")),
            updated_at=str(data.get("updated_at", "")),
            heldout_commitment_sha256=str(data.get("heldout_commitment_sha256", "")),
            active_breaker_regressions=int(data.get("active_breaker_regressions", 0)),
            baseline=dict(data.get("baseline", {})),
            current_best=data.get("current_best"),
            pareto_frontier=list(data.get("pareto_frontier", [])),
            leaderboard=list(data.get("leaderboard", [])),
            top_cross_module_redundancies=list(data.get("top_cross_module_redundancies", [])),
            recent_events=list(data.get("recent_events", [])),
        )


# ----------------------------------------- 2-Axis Pareto Frontier & Board Rebuild
def _objective_tuple(entry: dict[str, Any]) -> tuple[float, float]:
    """Competitive objectives: minimize `(total_mdl_bits_errnorm, speed_ratio)` ONLY.

    `mean_blast_radius` is intentionally excluded from competitive ranking and Pareto dominance.
    """
    bits = float(entry["total_mdl_bits_errnorm"])
    spd = entry.get("speed_ratio")
    return (
        bits,
        float(spd) if spd is not None else math.inf,
    )


def compute_pareto_frontier(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute non-dominated 2-axis Pareto frontier minimizing `(total_mdl_bits_errnorm, speed_ratio)`.

    Only considers active non-broken, non-stale verified candidates (`not broken_by_breaker` and
    `verdict in (None, "verified")`). `None` speed values are treated as `+inf` so measured
    candidates dominate unmeasured ones on equal/better bits.
    """
    active = [
        e
        for e in entries
        if not e.get("broken_by_breaker", False)
        and e.get("verdict", Verdict.VERIFIED.value) == Verdict.VERIFIED.value
    ]
    objs = [_objective_tuple(e) for e in active]

    frontier: list[dict[str, Any]] = []
    for i, entry in enumerate(active):
        oi = objs[i]
        dominated = False
        for j, oj in enumerate(objs):
            if i == j:
                continue
            if all(a <= b for a, b in zip(oj, oi)) and any(a < b for a, b in zip(oj, oi)):
                dominated = True
                break
        if not dominated:
            frontier.append(entry)

    frontier.sort(key=lambda e: (e["total_mdl_bits_errnorm"], _objective_tuple(e)[1], str(e.get("candidate", ""))))
    return frontier


def count_breaker_regressions(lib_dir: pathlib.Path) -> int:
    reg_file = lib_dir / "tests_public" / "test_breaker_regressions.py"
    if not reg_file.is_file():
        return 0
    tree = ast.parse(reg_file.read_text(encoding="utf-8"))
    count = 0
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("test_"):
            count += 1
        elif isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            for m in stmt.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test_"):
                    count += 1
    return count


def read_metadata(lib_dir: pathlib.Path) -> TargetMetadata:
    """What `metadata.json` says, for a copy of a library that lies in a folder of any name."""
    data = json.loads((lib_dir / "metadata.json").read_text(encoding="utf-8"))
    try:
        return TargetMetadata.from_dict(data)
    except UnsafeText as error:
        raise UnsafeText(f"metadata.json in {lib_dir.name}: {error}") from None


def load_metadata(lib_dir: pathlib.Path) -> TargetMetadata:
    """The metadata of the library in `lib_dir`. Its id must be the name of that folder, or files
    written under the id would land in the folder of another library."""
    meta = read_metadata(lib_dir)
    if meta.library_id != (folder := lib_dir.resolve().name):
        raise UnsafeText(f"metadata.json in {folder}: library_id is {meta.library_id!r}, not the folder's name")
    return meta


def save_metadata(lib_dir: pathlib.Path, meta: TargetMetadata) -> pathlib.Path:
    meta_path = lib_dir / "metadata.json"
    meta_path.write_text(json.dumps(meta.to_dict(), indent=2) + "\n", encoding="utf-8")
    return meta_path


def load_history(lib_dir: pathlib.Path) -> list[dict[str, Any]]:
    history_path = lib_dir / "history.jsonl"
    if not history_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in history_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            events.append(json.loads(line))
    return events


def load_status(lib_dir: pathlib.Path) -> BoardStatus | None:
    status_path = lib_dir / "status.json"
    if not status_path.is_file():
        return None
    return BoardStatus.from_dict(json.loads(status_path.read_text(encoding="utf-8")))


def _event_identity_key(ev: dict[str, Any]) -> str:
    """Stable identity key: content `tree_sha256` when present, else legacy name key."""
    digest = str(ev.get("tree_sha256") or "").strip()
    if digest:
        return f"sha256:{digest}"
    return f"name:{ev['candidate']}"


def _event_verdict(ev: dict[str, Any], meta: TargetMetadata) -> Verdict:
    v = parse_verdict(
        ev.get("verdict"),
        passed_all_gates=bool(ev.get("passed_all_gates", False)),
        public_only=bool(ev.get("public_only", False)),
        oracle_summary=ev.get("oracle_summary"),
        speed_mem=ev.get("speed_mem"),
        smuggling_clean=bool(ev.get("smuggling_clean", True)),
        public_tests=ev.get("public_tests"),
    )
    if v == Verdict.VERIFIED:
        ev_commit = str(ev.get("heldout_commitment_sha256") or "").strip()
        meta_commit = str(meta.heldout_commitment_sha256 or "").strip()
        if ev_commit and meta_commit and ev_commit != meta_commit:
            return Verdict.STALE
    return v


def _build_status_from_events(
    lib_dir: pathlib.Path,
    meta: TargetMetadata,
    events: list[dict[str, Any]],
) -> BoardStatus:
    # Keyed by content-hash identity so scoring a different tree under an existing leader's
    # basename can NEVER overwrite the leader.
    verified_by_key: dict[str, dict[str, Any]] = {}
    broken_by_key: dict[str, list[str]] = defaultdict(list)
    baseline_entry: dict[str, Any] | None = None
    baseline_name = meta.baseline_candidate

    for ev in events:
        kind = ev.get("kind", "score")
        if kind in ("breaker", "breaker_counterexample"):
            reg_id = str(ev.get("regression_id", "")) or "breaker"
            broken_names = set(ev.get("broken_candidates") or [])
            broken_digests = set(ev.get("broken_digests") or [])
            if not broken_names and not broken_digests:
                single = ev.get("target_candidate") or ev.get("candidate")
                if single:
                    broken_names.add(str(single))
            for key, rec in verified_by_key.items():
                rec_digest = str(rec.get("tree_sha256") or "")
                rec_name = str(rec.get("candidate") or "")
                matched = False
                if broken_digests and rec_digest and rec_digest in broken_digests:
                    matched = True
                elif rec_name in broken_names:
                    matched = True
                if matched and reg_id not in broken_by_key[key]:
                    broken_by_key[key].append(reg_id)
        elif kind == "score":
            v = _event_verdict(ev, meta)
            cname = str(ev["candidate"])
            if v in (Verdict.VERIFIED, Verdict.STALE):
                key = _event_identity_key(ev)
                verified_by_key[key] = ev
                if cname == baseline_name or (baseline_entry is None and ev.get("role") == "baseline"):
                    baseline_entry = ev
            # Non-verified (`preview`, `failed`, `inconclusive`) NEVER enter verified_by_key
            # and NEVER overwrite an existing verified candidate!

    base_bits = (
        int(baseline_entry["total_mdl_bits_errnorm"])
        if baseline_entry is not None
        else None
    )

    leaderboard: list[dict[str, Any]] = []
    for key, ev in verified_by_key.items():
        v = _event_verdict(ev, meta)
        cname = str(ev["candidate"])
        is_broken = bool(broken_by_key.get(key))
        mdl_bits = int(ev["total_mdl_bits_errnorm"])
        delta_bits = (
            (mdl_bits - base_bits)
            if base_bits is not None
            else int(ev.get("delta_vs_baseline_bits", 0))
        )
        delta_pct = (
            round(100.0 * delta_bits / base_bits, 2)
            if base_bits
            else float(ev.get("delta_vs_baseline_pct", 0.0))
        )

        sp = ev.get("speed_mem") or {}
        mut = ev.get("mutation_blast_radius") or {}
        mut_skipped = bool(mut.get("skipped")) or bool(mut.get("inconclusive"))
        surviving_mutants = None if mut_skipped else mut.get("survived")
        kill_rate_pct = None if mut_skipped else mut.get("kill_rate_pct")
        # Diagnostic only — never used for competitive ranking or Pareto frontier!
        mbr_diag = None if mut_skipped else mut.get("mean_blast_radius")

        row_dict: dict[str, Any] = {
            "candidate": cname,
            "tree_sha256": str(ev.get("tree_sha256", "")),
            "erased_tree_sha256": str(ev.get("erased_tree_sha256", "")),
            "verdict": v.value,
            "agent": ev.get("agent", "anonymous"),
            "role": ev.get("role", "compressor"),
            "parent": ev.get("parent"),
            "public_only": False,
            "total_mdl_bits_errnorm": mdl_bits,
            "delta_vs_baseline_bits": delta_bits,
            "delta_vs_baseline_pct": delta_pct,
            "per_module_bits_errnorm": ev.get("per_module_bits_errnorm", {}),
            "speed_ratio": sp.get("speed_ratio"),
            "peak_mem_ratio": sp.get("peak_mem_ratio"),
            "surviving_mutants": surviving_mutants,
            "mutation_kill_rate_pct": kill_rate_pct,
            "mean_blast_radius": mbr_diag,
            "broken_by_breaker": is_broken,
            "breaker_regressions": list(broken_by_key.get(key, [])),
            "on_pareto_frontier": False,
            "timestamp": ev.get("timestamp", ""),
        }
        if ev.get("basis_mdl_bits") is not None:
            row_dict["basis_mdl_bits"] = int(ev["basis_mdl_bits"])
        if ev.get("marginal_member_bits") is not None:
            row_dict["marginal_member_bits"] = int(ev["marginal_member_bits"])
        if ev.get("joint_package_mdl_bits") is not None:
            row_dict["joint_package_mdl_bits"] = int(ev["joint_package_mdl_bits"])
        if isinstance(ev.get("member_conditional_bits"), dict):
            row_dict["member_conditional_bits"] = dict(ev["member_conditional_bits"])
        leaderboard.append(row_dict)

    leaderboard.sort(
        key=lambda r: (
            int(r["verdict"] != Verdict.VERIFIED.value),
            int(r["broken_by_breaker"]),
            r["total_mdl_bits_errnorm"],
            float(r["speed_ratio"]) if r.get("speed_ratio") is not None else math.inf,
            r["candidate"],
            r["tree_sha256"],
        )
    )

    frontier = compute_pareto_frontier(leaderboard)
    frontier_ids = {(r["tree_sha256"], r["candidate"]) for r in frontier}
    for row in leaderboard:
        row["on_pareto_frontier"] = (row["tree_sha256"], row["candidate"]) in frontier_ids
    frontier_rows = [dict(r) for r in leaderboard if r["on_pareto_frontier"]]

    active_verified = [
        r
        for r in leaderboard
        if not r["broken_by_breaker"] and r["verdict"] == Verdict.VERIFIED.value
    ]
    current_best = active_verified[0] if active_verified else None
    best_full = None
    if current_best is not None:
        best_key = (
            f"sha256:{current_best['tree_sha256']}"
            if current_best["tree_sha256"]
            else f"name:{current_best['candidate']}"
        )
        best_full = verified_by_key.get(best_key)

    updated_at = events[-1].get("timestamp", utc_now_iso()) if events else utc_now_iso()

    recent_events = [
        {
            "timestamp": e.get("timestamp"),
            "kind": e.get("kind", "score"),
            "candidate": e.get("target_candidate") or e.get("candidate"),
            "tree_sha256": e.get("tree_sha256", ""),
            "verdict": (
                _event_verdict(e, meta).value
                if e.get("kind", "score") == "score"
                else "breaker"
            ),
            "broken_candidates": e.get("broken_candidates"),
            "agent": e.get("agent"),
            "role": e.get("role"),
            "passed_all_gates": e.get("passed_all_gates"),
            "total_mdl_bits_errnorm": e.get("total_mdl_bits_errnorm"),
            "regression_id": e.get("regression_id"),
            "note": scrub_local_paths(str(e.get("note", ""))),
        }
        for e in events[-20:]
    ]

    baseline_dict: dict[str, Any] = {
        "candidate": baseline_entry["candidate"] if baseline_entry else baseline_name,
        "tree_sha256": baseline_entry.get("tree_sha256", "") if baseline_entry else "",
        "total_mdl_bits_errnorm": base_bits,
        "per_module_bits_errnorm": (
            baseline_entry.get("per_module_bits_errnorm", {}) if baseline_entry else {}
        ),
    }
    if baseline_entry is not None:
        if baseline_entry.get("basis_mdl_bits") is not None:
            baseline_dict["basis_mdl_bits"] = int(baseline_entry["basis_mdl_bits"])
        if baseline_entry.get("marginal_member_bits") is not None:
            baseline_dict["marginal_member_bits"] = int(baseline_entry["marginal_member_bits"])
        if baseline_entry.get("joint_package_mdl_bits") is not None:
            baseline_dict["joint_package_mdl_bits"] = int(baseline_entry["joint_package_mdl_bits"])
        if isinstance(baseline_entry.get("member_conditional_bits"), dict):
            baseline_dict["member_conditional_bits"] = dict(
                baseline_entry["member_conditional_bits"]
            )

    return BoardStatus(
        library_id=meta.library_id,
        updated_at=updated_at,
        heldout_commitment_sha256=meta.heldout_commitment_sha256,
        active_breaker_regressions=count_breaker_regressions(lib_dir),
        baseline=baseline_dict,
        current_best=current_best,
        pareto_frontier=frontier_rows,
        leaderboard=leaderboard,
        top_cross_module_redundancies=(
            list(best_full.get("top_cross_module_redundancies", [])) if best_full else []
        ),
        recent_events=recent_events,
    )


def rebuild_board_status(lib_dir: pathlib.Path, *, _locked: bool = False) -> BoardStatus:
    """Rebuild and persist `status.json` from `history.jsonl` and `metadata.json`."""
    meta = read_metadata(lib_dir)
    status_path = lib_dir / "status.json"

    def _do() -> BoardStatus:
        events = load_history(lib_dir)
        status = _build_status_from_events(lib_dir, meta, events)
        status_path.write_text(json.dumps(status.to_dict(), indent=2) + "\n", encoding="utf-8")
        return status

    if _locked:
        return _do()

    lock_path = lib_dir / ".board.lock"
    with open(lock_path, "w", encoding="utf-8") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            return _do()
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)


def append_history_and_rebuild(lib_dir: pathlib.Path, event: dict[str, Any]) -> BoardStatus:
    """Atomically sanitize & append an event to `history.jsonl` and rebuild `status.json` under `.board.lock`."""
    lock_path = lib_dir / ".board.lock"
    history_path = lib_dir / "history.jsonl"
    sanitized = sanitize_event_for_history(event)

    with open(lock_path, "w", encoding="utf-8") as lockf:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
        try:
            with open(history_path, "a", encoding="utf-8") as hf:
                hf.write(json.dumps(sanitized) + "\n")
            return rebuild_board_status(lib_dir, _locked=True)
        finally:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)

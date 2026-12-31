#!/usr/bin/env python3
"""Check the repository, and optionally the built site, before anything is published.

Checks:
1. Git: no private or generated file (see `is_private` in pr_guard.py) is tracked or staged.
2. Held-out copies: when `heldout/` has suites, hashes every file, every >=10-line top-level
   function/class AST, verbatim file bodies, and 10-line normalized blocks in it, and FAILS if any
   tracked, staged, public (`libraries/`, `docs/`, `kolmolib/`, `scripts/`), or `site/` file
   (including `score.pyz`) matches or embeds one of them.
3. Local path leak check: scans tracked, staged, public (including
   `libraries/*/history.jsonl`), and `site/` files for `/home/<user>/` path leaks.
4. No `heldout` imports or references in `libraries/`, `kolmolib/tests_public`, or `site/`.
5. `kolmolib.scorer.verify_kraft_inequality()` passes exact `Fraction` checks.
6. Library files: `metadata.json`, `status.json`, `history.jsonl` and `join.txt` are valid. When
   `heldout/<id>` exists here, it matches the commitment in `metadata.json`.
7. Results: `status.json` is what the package writes from `history.jsonl` and `metadata.json`, and
   the files in `archive/` have the hashes recorded in it. On CPython 3.13 they are also measured
   again and must give the recorded lengths and transformed file hashes. Nothing in them is run.
8. With `--check-site`: verifies required site files, per-library outputs, relative HTML
   links, zero unexpected archives or symlinks inside `site/` (only `site/score.pyz` is
   allowed), clean `score.pyz` contents, `site/score.pyz kraft` exit 0, AND that
   `site/score.pyz` exits non-zero on a deliberately failing candidate.

Works without the private suites or CPython 3.13, and then says what it could not check.
Standard library only (Python 3.12 or 3.13). Exits 0 when clean, 1 on any violation.
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence
from urllib.parse import unquote, urlsplit

from pr_guard import is_private

if TYPE_CHECKING:
    from kolmolib.board import BoardStatus, TargetMetadata


REPO_DEFAULT = Path(__file__).resolve().parent.parent

# The lengths in status.json were measured on this version. Other versions can differ by a few bits.
MEASURED_ON = (3, 13)

SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
HELDOUT_WORD_RE = re.compile(r"\bheldout\b", re.IGNORECASE)
HELDOUT_PATH_RE = re.compile(
    r"(?:heldout[/\\]|heldout_private|tests_heldout|oracle\.py)",
    re.IGNORECASE,
)
HOME_PATH_RE = re.compile(r"/home/([a-zA-Z0-9._-]+)/")
TEST_SYNTHETIC_USERS: frozenset[str] = frozenset(
    {"someone", "user", "example", "alice", "bob", "testuser", "dummy"}
)

SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {"__pycache__", ".pytest_cache", ".git", ".mypy_cache", ".ruff_cache", ".venv"}
)
BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyz",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".whl",
        ".egg",
        ".jar",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".woff2",
    }
)
ARCHIVE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".zip",
        ".pyz",
        ".tar",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".whl",
        ".egg",
        ".jar",
    }
)

REQUIRED_SITE_FILES: tuple[tuple[str, bool], ...] = (
    ("index.html", True),
    ("style.css", True),
    ("site.js", True),
    ("mark.svg", True),
    ("share.png", True),
    ("licensing.txt", True),
    ("join.txt", True),
    ("llms.txt", True),
    ("rules.txt", True),
    ("libraries.txt", True),
    ("libraries.json", True),
    ("score.pyz", True),
    ("score.pyz.sha256", True),
    ("404.html", True),
    (".nojekyll", False),
)


@dataclass(frozen=True)
class Finding:
    category: str
    path: str
    message: str


@dataclass(frozen=True)
class Report:
    findings: tuple[Finding, ...]
    libraries_without_suite: tuple[str, ...]
    lengths_measured: bool


@dataclass(frozen=True)
class HeldoutFingerprints:
    raw_hashes: dict[str, str]
    stripped_hashes: dict[str, str]
    embedded_texts: tuple[tuple[str, str], ...]
    line_blocks: dict[str, str]
    ast_hashes: dict[str, str]

    @property
    def empty(self) -> bool:
        return not (
            self.raw_hashes
            or self.stripped_hashes
            or self.embedded_texts
            or self.line_blocks
            or self.ast_hashes
        )


class _LinkExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.ids: set[str] = set()
        self.duplicates: set[str] = set()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for key, value in attrs:
            if value and key in ("href", "src"):
                self.links.append(value)
            if value and key == "id":
                if value in self.ids:
                    self.duplicates.add(value)
                self.ids.add(value)
            if value and key in ("for", "data-copy"):
                self.links.append("#" + value)


def _iter_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    out: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIR_NAMES for part in path.parts):
            continue
        out.append(path)
    return out


def _git_tracked_and_staged(repo_root: Path) -> tuple[set[str], set[str], list[Finding]]:
    findings: list[Finding] = []
    if not (repo_root / ".git").exists():
        return set(), set(), findings

    def run_git(args: list[str]) -> list[str]:
        # Without -z, git puts quotes around a name that is not plain ASCII.
        proc = subprocess.run(
            ["git", *args, "-z"], cwd=repo_root, capture_output=True, check=False
        )
        if proc.returncode != 0:
            error = os.fsdecode(proc.stderr).strip()
            findings.append(Finding("git", ".git", f"git {' '.join(args)} failed: {error}"))
            return []
        return os.fsdecode(proc.stdout).split("\0")[:-1]

    tracked = set(run_git(["ls-files"]))
    staged = set(run_git(["diff", "--cached", "--name-only"]))
    return tracked, staged, findings


def check_git_cleanliness(repo_root: Path) -> list[Finding]:
    """Ensure no private or generated file is tracked or staged."""
    tracked, staged, findings = _git_tracked_and_staged(repo_root)
    for rel in sorted(tracked | staged):
        if is_private(rel):
            where = "staged" if rel in staged else "tracked"
            findings.append(Finding("privacy", rel, f"Private or generated file is {where} in git"))
    return findings


def _collect_public_and_git_files(
    repo_root: Path,
    site_dir: Path | None,
) -> list[tuple[Path, str]]:
    """Collect deduplicated (path, display_label) across tracked/staged, public dirs, and site/."""
    tracked, staged, _ = _git_tracked_and_staged(repo_root)
    seen: set[Path] = set()
    items: list[tuple[Path, str]] = []

    def add(path: Path, label: str) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            return
        if resolved in seen or not path.is_file():
            return
        seen.add(resolved)
        items.append((path, label))

    # 1. All tracked and staged files (excluding heldout/* other than README.md)
    for rel in sorted(tracked | staged):
        if rel.startswith("heldout/") and rel != "heldout/README.md":
            continue
        p = repo_root / rel
        if p.is_file():
            add(p, rel)

    # 2. Public repository directories & top-level docs
    for subdir in ("libraries", "docs", "kolmolib", "scripts", "harness"):
        for p in _iter_files(repo_root / subdir):
            rel = p.relative_to(repo_root).as_posix()
            if not is_private(rel):
                add(p, rel)

    readme = repo_root / "README.md"
    if readme.is_file():
        add(readme, "README.md")

    # 3. Generated static site directory (when checked)
    if site_dir is not None and site_dir.is_dir():
        for p in _iter_files(site_dir):
            rel = "site/" + p.relative_to(site_dir).as_posix()
            add(p, rel)

    return items


def _collect_heldout_fingerprints(repo_root: Path) -> HeldoutFingerprints:
    heldout_dir = repo_root / "heldout"
    if not heldout_dir.is_dir():
        return HeldoutFingerprints({}, {}, (), {}, {})

    raw_hashes: dict[str, str] = {}
    stripped_hashes: dict[str, str] = {}
    embedded_texts: list[tuple[str, str]] = []
    line_blocks: dict[str, str] = {}
    ast_hashes: dict[str, str] = {}

    for path in _iter_files(heldout_dir):
        rel = path.relative_to(repo_root).as_posix()
        if rel == "heldout/README.md" or path.name == ".DS_Store":
            continue
        if path.suffix.lower() in (".pyc", ".pyo"):
            continue
        raw = path.read_bytes()
        if len(raw) >= 32:
            raw_hashes[hashlib.sha256(raw).hexdigest()] = rel

        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        text = raw.decode("utf-8", errors="replace")
        stripped = text.strip()
        if len(stripped) >= 64:
            stripped_hashes[hashlib.sha256(stripped.encode("utf-8")).hexdigest()] = rel
        if len(stripped) >= 120:
            embedded_texts.append((stripped, rel))

        non_empty = [ln.strip() for ln in text.splitlines() if ln.strip()]
        for i in range(0, max(0, len(non_empty) - 9)):
            block = "\n".join(non_empty[i : i + 10])
            if len(block) >= 250:
                bh = hashlib.sha256(block.encode("utf-8")).hexdigest()
                line_blocks.setdefault(bh, f"{rel}:L{i + 1}")

        if path.suffix == ".py":
            try:
                tree = ast.parse(text, filename=rel)
            except SyntaxError:
                continue
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    end = getattr(node, "end_lineno", node.lineno) or node.lineno
                    span = end - node.lineno + 1
                    if span >= 10:
                        dump = ast.dump(node, include_attributes=False)
                        ah = hashlib.sha256(dump.encode("utf-8")).hexdigest()
                        ast_hashes.setdefault(ah, f"{rel}:{node.name}({span}L)")

    return HeldoutFingerprints(
        raw_hashes=raw_hashes,
        stripped_hashes=stripped_hashes,
        embedded_texts=tuple(embedded_texts),
        line_blocks=line_blocks,
        ast_hashes=ast_hashes,
    )


def _scan_text_against_fingerprints(
    text: str,
    raw: bytes | None,
    label: str,
    is_python: bool,
    fp: HeldoutFingerprints,
) -> list[Finding]:
    findings: list[Finding] = []
    if raw is not None and len(raw) >= 32:
        rh = hashlib.sha256(raw).hexdigest()
        if rh in fp.raw_hashes:
            findings.append(
                Finding(
                    "privacy",
                    label,
                    f"Exact file bytes match hidden file {fp.raw_hashes[rh]}",
                )
            )
            return findings

    stripped = text.strip()
    if len(stripped) >= 64:
        sh = hashlib.sha256(stripped.encode("utf-8")).hexdigest()
        if sh in fp.stripped_hashes:
            findings.append(
                Finding(
                    "privacy",
                    label,
                    f"File text matches hidden file {fp.stripped_hashes[sh]}",
                )
            )
            return findings

    for hidden_text, hidden_rel in fp.embedded_texts:
        if hidden_text in text:
            findings.append(
                Finding(
                    "privacy",
                    label,
                    f"Embeds verbatim content from hidden file {hidden_rel}",
                )
            )
            return findings

    non_empty = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for i in range(0, max(0, len(non_empty) - 9)):
        block = "\n".join(non_empty[i : i + 10])
        if len(block) >= 250:
            bh = hashlib.sha256(block.encode("utf-8")).hexdigest()
            if bh in fp.line_blocks:
                findings.append(
                    Finding(
                        "privacy",
                        label,
                        f"Contains >=10-line block matching hidden file {fp.line_blocks[bh]}",
                    )
                )
                return findings

    if is_python and fp.ast_hashes:
        try:
            tree = ast.parse(text, filename=label)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    end = getattr(node, "end_lineno", node.lineno) or node.lineno
                    span = end - node.lineno + 1
                    if span >= 10:
                        dump = ast.dump(node, include_attributes=False)
                        ah = hashlib.sha256(dump.encode("utf-8")).hexdigest()
                        if ah in fp.ast_hashes:
                            findings.append(
                                Finding(
                                    "privacy",
                                    label,
                                    f"Python definition '{node.name}' matches hidden AST fingerprint {fp.ast_hashes[ah]}",
                                )
                            )
                            return findings

    return findings


def check_heldout_content_fingerprints(
    repo_root: Path,
    site_dir: Path | None,
) -> list[Finding]:
    """Fail if any tracked, staged, public, or site file matches or embeds heldout content."""
    fp = _collect_heldout_fingerprints(repo_root)
    if fp.empty:
        return []

    findings: list[Finding] = []
    for path, label in _collect_public_and_git_files(repo_root, site_dir):
        if path.suffix.lower() in BINARY_SUFFIXES:
            # Also inspect text entries inside site/score.pyz
            if label == "site/score.pyz" and zipfile.is_zipfile(path):
                try:
                    with zipfile.ZipFile(path, "r") as zf:
                        for name in zf.namelist():
                            if name.endswith(("/", ".pyc", ".pyo")):
                                continue
                            data = zf.read(name)
                            text = data.decode("utf-8", errors="replace")
                            findings.extend(
                                _scan_text_against_fingerprints(
                                    text,
                                    data,
                                    f"site/score.pyz:{name}",
                                    name.endswith(".py"),
                                    fp,
                                )
                            )
                except zipfile.BadZipFile:
                    pass
            continue

        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        findings.extend(
            _scan_text_against_fingerprints(
                text,
                raw,
                label,
                path.suffix == ".py",
                fp,
            )
        )
    return findings


def check_local_path_leaks(repo_root: Path, site_dir: Path | None) -> list[Finding]:
    """Fail if any tracked, staged, public (including history.jsonl), or site file leaks /home/<user>/."""
    findings: list[Finding] = []
    for path, label in _collect_public_and_git_files(repo_root, site_dir):
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        is_test_file = label.startswith("tests/")
        matches = HOME_PATH_RE.findall(text)
        leaked_users = [
            user
            for user in matches
            if not (is_test_file and user.lower() in TEST_SYNTHETIC_USERS)
        ]
        if leaked_users:
            sample = sorted(set(leaked_users))[0]
            findings.append(
                Finding(
                    "privacy",
                    label,
                    f"Leaks local home path '/home/{sample}/'",
                )
            )
    return findings


def _check_python_file_no_heldout(path: Path, rel_label: str) -> list[Finding]:
    findings: list[Finding] = []
    try:
        src = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return findings

    if HELDOUT_WORD_RE.search(src):
        findings.append(
            Finding(
                "privacy",
                rel_label,
                "Python file under public path references 'heldout'",
            )
        )
        return findings

    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError:
        return findings

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if "heldout" in alias.name.lower():
                    findings.append(
                        Finding("privacy", rel_label, f"Forbidden import of {alias.name}")
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if "heldout" in mod.lower():
                findings.append(
                    Finding("privacy", rel_label, f"Forbidden from-import of {mod}")
                )
    return findings


def check_no_heldout_leaks(repo_root: Path, site_dir: Path | None) -> list[Finding]:
    """Verify zero heldout imports/references across libraries/, kolmolib/tests_public, and site/."""
    findings: list[Finding] = []

    # 1. libraries/ (all files inside library directories; skip top-level libraries/README.md)
    libs_dir = repo_root / "libraries"
    for path in _iter_files(libs_dir):
        if path == libs_dir / "README.md":
            continue
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        rel = path.relative_to(repo_root).as_posix()
        if path.suffix == ".py":
            findings.extend(_check_python_file_no_heldout(path, rel))
            continue

        text = path.read_text(encoding="utf-8", errors="replace")
        if path.name == "metadata.json":
            # metadata.json is allowed ONLY the schema key `heldout_commitment_sha256`
            sanitized = text.replace('"heldout_commitment_sha256"', "")
            if HELDOUT_WORD_RE.search(sanitized) or HELDOUT_PATH_RE.search(sanitized):
                findings.append(
                    Finding(
                        "privacy",
                        rel,
                        "metadata.json references 'heldout' outside heldout_commitment_sha256 key",
                    )
                )
        elif path.name in ("status.json", "history.jsonl"):
            sanitized = text.replace('"heldout_commitment_sha256"', "")
            if HELDOUT_PATH_RE.search(sanitized):
                findings.append(
                    Finding("privacy", rel, "Public board file references heldout path or oracle")
                )
        else:
            if HELDOUT_PATH_RE.search(text):
                findings.append(
                    Finding("privacy", rel, "Public library file references heldout path or oracle")
                )

    # 2. kolmolib/tests_public (if present)
    pkg_pub_tests = repo_root / "kolmolib" / "tests_public"
    for path in _iter_files(pkg_pub_tests):
        rel = path.relative_to(repo_root).as_posix()
        if path.suffix == ".py":
            findings.extend(_check_python_file_no_heldout(path, rel))
        elif path.suffix.lower() not in BINARY_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            if HELDOUT_WORD_RE.search(text):
                findings.append(
                    Finding("privacy", rel, "kolmolib/tests_public references 'heldout'")
                )

    # 3. site/ (when checking site)
    if site_dir is not None and site_dir.exists():
        if (site_dir / "heldout").exists():
            findings.append(
                Finding("privacy", "site/heldout", "heldout/ directory leaked into site/")
            )
        for path in _iter_files(site_dir):
            rel = "site/" + path.relative_to(site_dir).as_posix()
            if "heldout" in path.name.lower() or path.name == "oracle.py":
                findings.append(
                    Finding("privacy", rel, "Held-out file leaked into site/")
                )
            if path.suffix.lower() in BINARY_SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if path.name in ("metadata.json", "libraries.json", "index.html"):
                sanitized = text.replace("heldout_commitment_sha256", "")
                if HELDOUT_PATH_RE.search(sanitized):
                    findings.append(
                        Finding(
                            "privacy",
                            rel,
                            "Generated site file leaks heldout path or oracle filename",
                        )
                    )
            elif path.name not in ("join.txt", "rules.txt"):
                if HELDOUT_PATH_RE.search(text):
                    findings.append(
                        Finding(
                            "privacy",
                            rel,
                            "Generated site file references heldout path or oracle",
                        )
                    )

    return findings


def _import_kolmolib_from(repo_root: Path) -> None:
    """Make later `import kolmolib` statements load the copy that is being checked."""
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def check_kraft_inequality(repo_root: Path) -> list[Finding]:
    """Import kolmolib.scorer and verify exact rational Fraction Kraft checks."""
    findings: list[Finding] = []
    _import_kolmolib_from(repo_root)
    try:
        from kolmolib import scorer as scorer_mod
    except Exception as exc:
        findings.append(
            Finding("kraft", "kolmolib/scorer.py", f"Failed to import kolmolib.scorer: {exc}")
        )
        return findings

    verify_fn = getattr(scorer_mod, "verify_kraft_inequality", None)
    if not callable(verify_fn):
        findings.append(
            Finding(
                "kraft",
                "kolmolib/scorer.py",
                "Missing callable kolmolib.scorer.verify_kraft_inequality()",
            )
        )
        return findings

    try:
        res = verify_fn()
    except Exception as exc:
        findings.append(
            Finding("kraft", "kolmolib/scorer.py", f"verify_kraft_inequality() raised: {exc}")
        )
        return findings

    ok = False
    if isinstance(res, bool):
        ok = res
    elif isinstance(res, dict):
        ok = bool(res.get("all_valid", False))
    elif hasattr(res, "all_valid"):
        ok = bool(getattr(res, "all_valid"))
    else:
        ok = bool(res)

    if not ok:
        findings.append(
            Finding("kraft", "kolmolib/scorer.py", f"Kraft verification failed: {res!r}")
        )
    return findings


def _load_commitment_fn(repo_root: Path):
    _import_kolmolib_from(repo_root)
    from kolmolib.board import compute_dir_commitment

    return compute_dir_commitment


def check_libraries(repo_root: Path) -> tuple[list[str], list[Finding]]:
    """Validate every library under libraries/ has valid metadata, status, history, and commitment."""
    findings: list[Finding] = []
    lib_ids: list[str] = []
    libs_root = repo_root / "libraries"
    if not libs_root.is_dir():
        findings.append(Finding("schema", "libraries/", "Missing libraries/ directory"))
        return lib_ids, findings

    subdirs = [
        p
        for p in sorted(libs_root.iterdir(), key=lambda x: x.name)
        if p.is_dir() and not p.name.startswith(".") and p.name != "__pycache__"
    ]
    if not subdirs:
        findings.append(Finding("schema", "libraries/", "No libraries found under libraries/"))
        return lib_ids, findings

    commitment_fn = None
    try:
        commitment_fn = _load_commitment_fn(repo_root)
    except Exception as exc:
        findings.append(
            Finding("commitment", "kolmolib/board.py", f"Failed to import compute_dir_commitment: {exc}")
        )

    for lib_dir in subdirs:
        rel_dir = f"libraries/{lib_dir.name}"
        meta_path = lib_dir / "metadata.json"
        if not meta_path.is_file():
            findings.append(Finding("schema", f"{rel_dir}/metadata.json", "Missing metadata.json"))
            continue

        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            findings.append(Finding("schema", f"{rel_dir}/metadata.json", f"Invalid JSON: {exc}"))
            continue

        if not isinstance(meta, dict):
            findings.append(Finding("schema", f"{rel_dir}/metadata.json", "metadata.json must be a JSON object"))
            continue

        if meta.get("schema") not in ("kolmolib-target/1", "kolmolib-target/2"):
            findings.append(
                Finding(
                    "schema",
                    f"{rel_dir}/metadata.json",
                    f"Expected schema 'kolmolib-target/1' or 'kolmolib-target/2', got {meta.get('schema')!r}",
                )
            )
        lib_id = meta.get("library_id") or meta.get("id")
        if not isinstance(lib_id, str) or not lib_id.strip():
            findings.append(Finding("schema", f"{rel_dir}/metadata.json", "Missing non-empty 'library_id'"))
            lib_id = lib_dir.name
        elif lib_id != lib_dir.name:
            findings.append(
                Finding(
                    "schema",
                    f"{rel_dir}/metadata.json",
                    f"metadata library_id {lib_id!r} does not match directory name {lib_dir.name!r}",
                )
            )
            lib_id = lib_dir.name
        lib_ids.append(lib_id)

        layout = meta.get("layout") or meta.get("kind")
        if layout not in ("package", "module", "family"):
            findings.append(
                Finding(
                    "schema",
                    f"{rel_dir}/metadata.json",
                    f"Invalid layout {layout!r}; expected 'package', 'module', or 'family'",
                )
            )
        elif layout == "family":
            basis_file = meta.get("basis_file")
            member_modules = meta.get("member_modules")
            if not isinstance(basis_file, str) or not basis_file.strip():
                findings.append(
                    Finding(
                        "schema",
                        f"{rel_dir}/metadata.json",
                        "layout=='family' requires a non-empty string 'basis_file'",
                    )
                )
            if (
                not isinstance(member_modules, list)
                or not member_modules
                or not all(isinstance(m, str) and m.strip() for m in member_modules)
            ):
                findings.append(
                    Finding(
                        "schema",
                        f"{rel_dir}/metadata.json",
                        "layout=='family' requires a non-empty list of strings 'member_modules'",
                    )
                )

        commit = meta.get("heldout_commitment_sha256")
        if not isinstance(commit, str) or not SHA256_HEX_RE.match(commit):
            findings.append(
                Finding(
                    "schema",
                    f"{rel_dir}/metadata.json",
                    f"heldout_commitment_sha256 must be a 64-char lowercase hex SHA-256, got {commit!r}",
                )
            )
        else:
            heldout_lib_dir = repo_root / "heldout" / lib_id
            if heldout_lib_dir.is_dir() and commitment_fn is not None:
                actual = commitment_fn(heldout_lib_dir)
                if actual != commit:
                    findings.append(
                        Finding(
                            "commitment",
                            f"{rel_dir}/metadata.json",
                            f"heldout_commitment_sha256 mismatch: metadata={commit}, actual heldout/{lib_id}={actual}",
                        )
                    )

        # Validate status.json
        status_path = lib_dir / "status.json"
        if not status_path.is_file():
            findings.append(Finding("schema", f"{rel_dir}/status.json", "Missing status.json"))
        else:
            try:
                status = json.loads(status_path.read_text(encoding="utf-8"))
                if not isinstance(status, dict):
                    findings.append(Finding("schema", f"{rel_dir}/status.json", "status.json must be a JSON object"))
                else:
                    if not isinstance(status.get("leaderboard"), list) or not status["leaderboard"]:
                        findings.append(
                            Finding("schema", f"{rel_dir}/status.json", "status.json must have a non-empty leaderboard")
                        )
                    if "current_best" not in status:
                        findings.append(
                            Finding("schema", f"{rel_dir}/status.json", "status.json missing 'current_best'")
                        )
            except json.JSONDecodeError as exc:
                findings.append(Finding("schema", f"{rel_dir}/status.json", f"Invalid JSON: {exc}"))

        # Validate history.jsonl
        hist_path = lib_dir / "history.jsonl"
        if not hist_path.is_file():
            findings.append(Finding("schema", f"{rel_dir}/history.jsonl", "Missing history.jsonl"))
        else:
            non_empty = 0
            for idx, line in enumerate(hist_path.read_text(encoding="utf-8").splitlines(), start=1):
                text = line.strip()
                if not text:
                    continue
                non_empty += 1
                try:
                    obj = json.loads(text)
                    if not isinstance(obj, dict):
                        findings.append(
                            Finding("schema", f"{rel_dir}/history.jsonl:{idx}", "Line must be a JSON object")
                        )
                except json.JSONDecodeError as exc:
                    findings.append(
                        Finding("schema", f"{rel_dir}/history.jsonl:{idx}", f"Invalid JSONL: {exc}")
                    )
            if non_empty == 0:
                findings.append(Finding("schema", f"{rel_dir}/history.jsonl", "history.jsonl is empty"))

        # Validate join.txt
        join_path = lib_dir / "join.txt"
        if not join_path.is_file() or join_path.stat().st_size == 0:
            findings.append(Finding("schema", f"{rel_dir}/join.txt", "Missing or empty join.txt"))

    return lib_ids, findings


def _measure(files: dict[str, str], meta: TargetMetadata) -> dict[str, Any]:
    """Measure an entry as `kolmolib score` does, without running it. Keys are those of status.json."""
    from kolmolib.board import compute_files_sha256
    from kolmolib.scorer import prepare_source

    source = prepare_source(
        files, allowed_imports=set(meta.allowed_imports), public_api=set(meta.public_api) or None,
        basis=meta.basis_file if meta.layout == "family" else None,
    )
    measured = {"erased_tree_sha256": compute_files_sha256(source.erased.text_by_path)}
    if meta.layout == "family":
        family = source.family(meta.basis_file, meta.member_modules)
        return {
            **measured,
            "total_mdl_bits_errnorm": family.two_part_family_mdl_bits,
            "per_module_bits_errnorm": family.per_module_bits,
            "basis_mdl_bits": family.basis_mdl_bits,
            "marginal_member_bits": family.marginal_member_bits,
            "joint_package_mdl_bits": family.joint_package_mdl_bits,
            "member_conditional_bits": family.member_conditional_bits,
        }
    if meta.layout == "package" or len(files) > 1:
        package = source.package()
        return {
            **measured,
            "total_mdl_bits_errnorm": package.total_ast_bigram_pcfg_mdl_bits_errnorm,
            "per_module_bits_errnorm": {
                path: module.ast_bigram_pcfg_mdl_bits_errnorm for path, module in package.per_file.items()
            },
        }
    bits = source.module().ast_bigram_pcfg_mdl_bits_errnorm
    return {**measured, "total_mdl_bits_errnorm": bits, "per_module_bits_errnorm": {next(iter(files)): bits}}


def _rebuild(lib_dir: Path) -> BoardStatus:
    """Return the board that the package writes from a library's metadata.json and history.jsonl."""
    from kolmolib.board import rebuild_board_status

    with tempfile.TemporaryDirectory(prefix="kolmolib_board_") as tmp:
        for name in ("metadata.json", "history.jsonl"):
            shutil.copy2(lib_dir / name, tmp)
        return rebuild_board_status(Path(tmp))


def check_results(repo_root: Path, lib_ids: Sequence[str], *, measure: bool) -> list[Finding]:
    """Compare each board with the files it is made from.

    status.json must be what the package writes from history.jsonl and metadata.json. The archived
    files of each entry must have the recorded hash and, if `measure` is true, the recorded lengths.
    """
    _import_kolmolib_from(repo_root)
    try:
        from kolmolib.board import compute_files_sha256, count_breaker_regressions, load_metadata, load_status
        from kolmolib.runner import collect_candidate_files
    except Exception as exc:
        return [Finding("result", "kolmolib/", f"Failed to import the package: {type(exc).__name__}: {exc}")]

    findings: list[Finding] = []

    def report(path: str, message: str) -> None:
        findings.append(Finding("result", path, message))

    for lib_id in lib_ids:
        rel_dir = f"libraries/{lib_id}"
        meta, status = load_metadata(repo_root / rel_dir), load_status(repo_root / rel_dir)
        if status is None:
            report(f"{rel_dir}/status.json", "Missing board")
            continue

        try:
            rebuilt = _rebuild(repo_root / rel_dir)
        except Exception as exc:
            report(f"{rel_dir}/history.jsonl", f"Cannot rebuild the board from it: {type(exc).__name__}: {exc}")
        else:
            # A counterexample is merged before the board is updated, so their number may differ.
            rebuilt = dataclasses.replace(rebuilt, active_breaker_regressions=status.active_breaker_regressions)
            for field in dataclasses.fields(rebuilt):
                if getattr(status, field.name) != getattr(rebuilt, field.name):
                    report(f"{rel_dir}/status.json", f"{field.name} is not what history.jsonl and metadata.json give")

        installed = count_breaker_regressions(repo_root / rel_dir)
        if status.active_breaker_regressions > installed:
            claimed = f"status.json counts {status.active_breaker_regressions} Breaker tests"
            report(f"{rel_dir}/tests_public", f"{claimed}, but {installed} are installed")

        entries: dict[str, list[dict[str, Any]]] = {}
        for row in (status.baseline, status.current_best, *status.pareto_frontier, *status.leaderboard):
            if row:
                entries.setdefault(str(row.get("candidate")), []).append(row)
        for name, rows in entries.items():
            path = f"{rel_dir}/archive/{name}"
            files, problems = collect_candidate_files(repo_root / path, meta)
            actual: dict[str, Any] = {"tree_sha256": compute_files_sha256(files)}
            unchanged = all(row.get("tree_sha256") == actual["tree_sha256"] for row in rows)
            if measure and unchanged and not problems:
                try:
                    actual |= _measure(files, meta)
                except Exception as exc:
                    problems = [f"{type(exc).__name__}: {exc}"]
            for problem in problems:
                report(path, f"Cannot measure this entry: {problem}")
            for row in rows:
                for key, value in actual.items():
                    if key == "erased_tree_sha256" and row is status.baseline:
                        continue  # The shorter baseline summary contains only the original source hash.
                    if row.get(key) != value:
                        report(path, f"{key} is {value}, but status.json says {row.get(key)}")
    return findings


def _check_score_pyz_exit_code(
    pyz_path: Path,
    repo_root: Path,
    lib_ids: Sequence[str],
    tmp_dir: Path,
) -> list[Finding]:
    """Verify site/score.pyz propagates a non-zero exit code on a deliberately failing candidate."""
    findings: list[Finding] = []
    ordered_ids = list(lib_ids)
    if "statistics_core" in ordered_ids:
        ordered_ids.remove("statistics_core")
        ordered_ids.insert(0, "statistics_core")

    target_lib: str | None = None
    target_meta: dict = {}
    for candidate_lib in ordered_ids:
        meta_path = repo_root / "libraries" / candidate_lib / "metadata.json"
        if meta_path.is_file():
            try:
                parsed = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    target_lib = candidate_lib
                    target_meta = parsed
                    break
            except json.JSONDecodeError:
                continue

    if target_lib is None:
        return findings

    bad_dir = tmp_dir / "bad_candidate"
    bad_dir.mkdir(parents=True, exist_ok=True)
    req_files = list(target_meta.get("required_files") or [])
    if not req_files and target_meta.get("layout") == "family":
        basis_f = str(target_meta.get("basis_file") or "basis.py")
        req_files = [basis_f, *[str(m) for m in (target_meta.get("member_modules") or [])]]
    if req_files:
        for rel_name in req_files:
            out = bad_dir / str(rel_name)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text("def mean(xs):\n    return -999999\n", encoding="utf-8")
    else:
        entry = str(target_meta.get("entry_module") or target_lib)
        (bad_dir / f"{entry}.py").write_text(
            "def mean(xs):\n    return -999999\n", encoding="utf-8"
        )

    proc = subprocess.run(
        [
            sys.executable,
            str(pyz_path),
            "score",
            target_lib,
            str(bad_dir),
            "--public-only",
            "--no-record",
            "--skip-mutation",
            "--root",
            str(repo_root),
        ],
        cwd=tmp_dir,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode == 0:
        findings.append(
            Finding(
                "site",
                "site/score.pyz",
                f"`python3 site/score.pyz score {target_lib} <broken_candidate>` exited 0 (must exit non-zero on failing candidate)",
            )
        )
    return findings


def check_site(
    site_dir: Path,
    lib_ids: Sequence[str],
    *,
    repo_root: Path | None = None,
) -> list[Finding]:
    """Verify site files, zero unexpected archives/symlinks, relative links, and score.pyz behavior."""
    findings: list[Finding] = []
    if not site_dir.is_dir():
        findings.append(Finding("site", str(site_dir), "Site directory does not exist"))
        return findings

    # Reject unexpected archives and symlinks anywhere inside site/
    for path in sorted(site_dir.rglob("*")):
        rel_posix = path.relative_to(site_dir).as_posix()
        if path.is_symlink():
            findings.append(
                Finding("privacy", f"site/{rel_posix}", "Unexpected symlink inside site/")
            )
            continue
        if not path.is_file():
            continue
        if rel_posix != "score.pyz":
            if path.suffix.lower() in ARCHIVE_SUFFIXES:
                findings.append(
                    Finding(
                        "privacy",
                        f"site/{rel_posix}",
                        "Unexpected archive inside site/ (only site/score.pyz is allowed)",
                    )
                )
            elif zipfile.is_zipfile(path):
                findings.append(
                    Finding(
                        "privacy",
                        f"site/{rel_posix}",
                        "Unexpected zip archive inside site/ (only site/score.pyz is allowed)",
                    )
                )

    for rel, require_nonempty in REQUIRED_SITE_FILES:
        target = site_dir / rel
        if not target.is_file():
            findings.append(Finding("site", f"site/{rel}", "Missing required site file"))
        elif require_nonempty and target.stat().st_size == 0:
            findings.append(Finding("site", f"site/{rel}", "Required site file is empty"))

    for lib_id in lib_ids:
        for fname in ("index.html", "join.txt", "status.json", "history.jsonl", "metadata.json"):
            target = site_dir / "libraries" / lib_id / fname
            if not target.is_file() or target.stat().st_size == 0:
                findings.append(
                    Finding("site", f"site/libraries/{lib_id}/{fname}", "Missing or empty library site file")
                )

    # Check relative links across all generated HTML files
    site_resolved = site_dir.resolve()
    pages: dict[Path, _LinkExtractor] = {}
    for html_path in sorted(site_resolved.rglob("*.html")):
        if html_path.is_symlink() or not html_path.is_file():
            continue
        parser = _LinkExtractor()
        parser.feed(html_path.read_text(encoding="utf-8", errors="replace"))
        parser.close()
        pages[html_path] = parser
    for html_path, parser in pages.items():
        rel_html = "site/" + html_path.relative_to(site_resolved).as_posix()
        for duplicate in sorted(parser.duplicates):
            findings.append(Finding("site", rel_html, f"Duplicate ID: {duplicate}"))
        for raw_link in parser.links:
            parsed = urlsplit(raw_link)
            if parsed.scheme in ("http", "https", "mailto", "data", "javascript"):
                continue
            if "heldout" in parsed.path.lower():
                findings.append(
                    Finding("privacy", rel_html, f"HTML link references heldout: {raw_link}")
                )
                continue
            link_path = unquote(parsed.path)
            if not link_path:
                resolved = html_path
            elif link_path.startswith("/"):
                resolved = (site_resolved / link_path.lstrip("/")).resolve()
            else:
                resolved = (html_path.parent / link_path).resolve()
            if resolved.is_dir():
                resolved = (resolved / "index.html").resolve()
            try:
                resolved.relative_to(site_resolved)
            except ValueError:
                findings.append(
                    Finding("site", rel_html, f"Link escapes site directory: {raw_link}")
                )
                continue
            if not resolved.exists():
                findings.append(
                    Finding("site", rel_html, f"Broken relative link: {raw_link}")
                )
            elif parsed.fragment and resolved in pages and unquote(parsed.fragment) not in pages[resolved].ids:
                findings.append(Finding("site", rel_html, f"Missing link target: {raw_link}"))

    # Verify score.pyz contents, `kraft` exit 0, and non-zero exit on failing candidate
    pyz_path = site_dir / "score.pyz"
    if pyz_path.is_file():
        manifest = site_dir / "score.pyz.sha256"
        digest = hashlib.sha256(pyz_path.read_bytes()).hexdigest()
        if not manifest.is_file() or manifest.read_bytes() != f"{digest}  score.pyz\n".encode("ascii"):
            findings.append(Finding("site", "site/score.pyz.sha256", "Download checksum mismatch"))
            return findings
        try:
            with zipfile.ZipFile(pyz_path, "r") as zf:
                names = zf.namelist()
                for name in names:
                    if "heldout" in name.lower():
                        findings.append(
                            Finding("privacy", "site/score.pyz", f"Held-out file bundled in score.pyz: {name}")
                        )
                    if "__pycache__" in name or name.endswith((".pyc", ".pyo")):
                        findings.append(
                            Finding("site", "site/score.pyz", f"Bytecode bundled in score.pyz: {name}")
                        )
        except zipfile.BadZipFile as exc:
            findings.append(Finding("site", "site/score.pyz", f"Invalid zipapp archive: {exc}"))
            return findings

        tmp_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else None
        with tempfile.TemporaryDirectory(prefix="kolmolib_check_pyz_", dir=tmp_base) as tmp:
            tmp_path = Path(tmp)
            proc = subprocess.run(
                [sys.executable, str(pyz_path), "kraft"],
                cwd=tmp_path,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                findings.append(
                    Finding(
                        "site",
                        "site/score.pyz",
                        f"`python3 site/score.pyz kraft` exited {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}",
                    )
                )
            effective_repo = repo_root if repo_root is not None else REPO_DEFAULT
            findings.extend(_check_score_pyz_exit_code(pyz_path, effective_repo, lib_ids, tmp_path))

    return findings


def run_checks(repo_root: Path, *, check_site_flag: bool, site_dir: Path | None) -> Report:
    repo_root = repo_root.resolve()
    effective_site = (site_dir if site_dir is not None else repo_root / "site").resolve() if check_site_flag else None
    measure = sys.implementation.name == "cpython" and sys.version_info[:2] == MEASURED_ON

    findings: list[Finding] = []
    findings.extend(check_git_cleanliness(repo_root))
    findings.extend(check_heldout_content_fingerprints(repo_root, effective_site))
    findings.extend(check_local_path_leaks(repo_root, effective_site))
    findings.extend(check_no_heldout_leaks(repo_root, effective_site))
    findings.extend(check_kraft_inequality(repo_root))
    lib_ids, lib_findings = check_libraries(repo_root)
    findings.extend(lib_findings)
    malformed = {item.path.split("/")[1] for item in lib_findings if item.category == "schema"}
    well_formed = [lib_id for lib_id in lib_ids if lib_id not in malformed]
    findings.extend(check_results(repo_root, well_formed, measure=measure))
    if check_site_flag and effective_site is not None:
        findings.extend(check_site(effective_site, lib_ids, repo_root=repo_root))
    return Report(
        findings=tuple(dict.fromkeys(findings)),
        libraries_without_suite=tuple(
            lib_id for lib_id in lib_ids if not (repo_root / "heldout" / lib_id).is_dir()
        ),
        lengths_measured=measure,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify kolmolib privacy, fingerprints, commitments, Kraft validity, schemas, and static site."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_DEFAULT,
        help="Path to the kolmolib repository root (default: parent of scripts/).",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=None,
        help="Path to the generated site directory (default: <repo-root>/site).",
    )
    parser.add_argument(
        "--check-site",
        action="store_true",
        help="Also verify generated site files, archives, relative HTML links, and working score.pyz.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = run_checks(
        args.repo_root,
        check_site_flag=args.check_site,
        site_dir=args.site_dir,
    )

    passed = ["clean git", "no home paths", "valid Kraft sums", "valid library files"]
    passed += ["boards match their history", "archived files unchanged"]
    skipped = []
    if report.lengths_measured:
        passed.append("recorded lengths reproduced")
    else:
        wanted = ".".join(map(str, MEASURED_ON))
        here = f"{platform.python_implementation()} {platform.python_version()}"
        skipped.append(f"the recorded lengths. They were measured on CPython {wanted}, and this is {here}.")
    if report.libraries_without_suite:
        missing = ", ".join(report.libraries_without_suite)
        skipped.append(
            "held-out commitments, and copies of held-out files in public ones. "
            f"There is no private suite here for {missing}."
        )
    else:
        passed.append("commitments verified, no copies of held-out files")

    out = sys.stderr if report.findings else sys.stdout
    if report.findings:
        print(f"check_public FAILED ({len(report.findings)} issue(s)):", file=out)
        for item in report.findings:
            print(f"  [{item.category}] {item.path}: {item.message}", file=out)
    else:
        scope = "repo + site" if args.check_site else "repo"
        print(f"check_public OK ({scope}: {', '.join(passed)})", file=out)
    for gap in skipped:
        print(f"NOT checked: {gap}", file=out)
    return 1 if report.findings else 0


if __name__ == "__main__":
    raise SystemExit(main())

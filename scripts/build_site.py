#!/usr/bin/env python3
"""Static site builder and offline score.pyz packager for Kenosis.

Generates a calm, minimalist static site under `site/` from strictly public
inputs (`docs/`, `libraries/`, and the stdlib-only `kolmolib/` package).
Never reads, lists, or copies anything from `heldout/`.

Standard library only (Python 3.12 or 3.13).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import keyword
import re
import shutil
import stat
import sys
import tempfile
import tokenize
import tomllib
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

REPO_DEFAULT = Path(__file__).resolve().parent.parent
if str(REPO_DEFAULT) not in sys.path:
    sys.path.insert(0, str(REPO_DEFAULT))

from kolmolib.board import (
    BoardStatus,
    CandidateRecord,
    PathSegment,
    TargetMetadata,
    UnsafeText,
    Verdict,
    load_history,
    load_metadata,
    load_status,
)
from kolmolib.demo import INPUTS, Version, examples

with (REPO_DEFAULT / "pyproject.toml").open("rb") as project:
    _urls = tomllib.load(project)["project"]["urls"]
REPO_URL: str = _urls["Repository"]
DEFAULT_BASE_URL: str = _urls["Homepage"]
_LOCAL_HOME_RE = re.compile(r"/home/[A-Za-z0-9._-]+/")
_DOMAIN_RE = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}")


def custom_domain(base_url: str) -> str | None:
    """Return the custom domain in `base_url`, or None for localhost, IP and github.io addresses."""
    host = (urlsplit(base_url).hostname or "").lower()
    if host.endswith(".github.io") or not _DOMAIN_RE.fullmatch(host):
        return None
    return host


def _scrub_local_paths(obj: Any) -> Any:
    """Redact local maintainer /home/<user>/ paths before publishing to site/."""
    if isinstance(obj, str):
        return _LOCAL_HOME_RE.sub("<env>/", obj)
    if isinstance(obj, list):
        return [_scrub_local_paths(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _scrub_local_paths(v) for k, v in obj.items()}
    return obj


@dataclass(frozen=True)
class LibrarySnapshot:
    """Use the grader's interpretation for display. Export the original public records."""

    lib_dir: Path
    target: TargetMetadata
    board: BoardStatus
    history: list[dict[str, Any]]
    join_text: str

    @property
    def lib_id(self) -> PathSegment:
        return self.target.library_id

    @property
    def title(self) -> str:
        return self.target.title

    @property
    def description(self) -> str:
        return self.target.description

    @property
    def kind(self) -> str:
        return self.target.layout

    @property
    def is_family(self) -> bool:
        return self.kind == "family"

    @property
    def reference_label(self) -> str:
        if self.target.oracle_kind == "stdlib" and self.target.oracle_module:
            return f"{self.target.oracle_module} in CPython 3.13"
        return "The reference/ folder in the repository"

    @property
    def commitment(self) -> str:
        return self.target.heldout_commitment_sha256

    @property
    def baseline_bits(self) -> int | None:
        return self.board.baseline.get("total_mdl_bits_errnorm")

    @property
    def best_bits(self) -> int | None:
        return (self.board.current_best or {}).get("total_mdl_bits_errnorm")

    @property
    def best_delta_pct(self) -> float | None:
        return (self.board.current_best or {}).get("delta_vs_baseline_pct")

    @property
    def active_entries(self) -> int:
        return sum(
            row.get("verdict") == Verdict.VERIFIED and not row.get("broken_by_breaker")
            for row in self.board.leaderboard
        )

    def score_for(self, row: dict[str, Any]) -> CandidateRecord | None:
        """A failed rerun, reused name or previous test suite cannot supply this result."""
        if not row.get("tree_sha256") or not self.commitment:
            return None
        for event in reversed(self.history):
            if (
                event.get("kind", "score") == "score"
                and event.get("library_id") == self.lib_id
                and event.get("candidate") == row["candidate"]
                and event.get("tree_sha256") == row["tree_sha256"]
                and event.get("timestamp") == row.get("timestamp")
                and event.get("heldout_commitment_sha256") == self.commitment
            ):
                record = CandidateRecord.from_dict(event)
                if record.verdict == Verdict.VERIFIED:
                    return record
        return None


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt_int(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{round(value):,}"
    return _esc(value)


def _fmt_delta_pct(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "—"
    if isinstance(value, (int, float)):
        val = float(value)
        if abs(val) < 0.005:
            return "0.00%"
        cls = "delta-good" if val < 0 else "delta-bad"
        return f'<span class="{cls}">{val:+.2f}%</span>'
    return _esc(value)


def _fmt_delta_bits(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "—"
    if isinstance(value, (int, float)):
        iv = round(value)
        if iv == 0:
            return "0 b"
        cls = "delta-good" if iv < 0 else "delta-bad"
        return f'<span class="{cls}">{iv:+,} b</span>'
    return _esc(value)


def _fmt_ratio(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{float(value):.3f}×"
    return _esc(value)


def _fmt_bytes(value: Any) -> str:
    if isinstance(value, bool) or value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{round(value):,} B"
    return _esc(value)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def discover_libraries(repo_root: Path) -> list[LibrarySnapshot]:
    """Discover all public libraries under `libraries/` (never touches `heldout/`).

    The site has a folder for each library, named by its id. `load_metadata` raises `UnsafeText` unless
    that id is the name of the library's own folder.
    """
    libs_root = repo_root / "libraries"
    if not libs_root.is_dir():
        return []

    snapshots: list[LibrarySnapshot] = []
    for child in sorted(libs_root.iterdir(), key=lambda p: p.name):
        if not child.is_dir() or child.name.startswith(".") or child.name == "__pycache__":
            continue
        meta_path = child / "metadata.json"
        if not meta_path.is_file():
            continue
        target = load_metadata(child)
        join_path = child / "join.txt"
        if join_path.is_file():
            join_text = join_path.read_text(encoding="utf-8")
        else:
            join_text = (
                f"JOIN {target.library_id.upper()}\n\n"
                f"{target.description}\n\n"
                f"  python3 -m kolmolib status {target.library_id}\n"
            )
        snapshots.append(
            LibrarySnapshot(
                lib_dir=child,
                target=target,
                board=load_status(child) or BoardStatus.from_dict({}),
                history=load_history(child),
                join_text=join_text,
            )
        )
    return snapshots


# Shipping the command line tool is an explicit selection. In particular, a local
# development module in kolmolib/ must not become part of the public download.
DISTRIBUTED_MODULES = (
    "__init__", "__main__", "audit", "bench", "board", "breaker", "cli", "confinement",
    "demo", "isolation", "python313", "replay", "runner", "scorer", "wire", "worker",
)


def build_score_pyz(repo_root: Path, site_dir: Path) -> Path:
    """Write an executable, byte-reproducible zipapp and a sha256sum manifest.

    Stored members avoid differences between zlib builds. ZipInfo's default
    timestamp is the ZIP epoch, independent of checkout time and time zone.
    """
    target = site_dir / "score.pyz"

    def member(name: str) -> zipfile.ZipInfo:
        info = zipfile.ZipInfo(name)
        info.create_system = 3  # Unix
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        return info

    files = ["LICENSE", *(f"kolmolib/{name}.py" for name in DISTRIBUTED_MODULES)]
    with io.BytesIO() as stream:
        stream.write(b"#!/usr/bin/env python3\n")
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(
                member("__main__.py"), b"from kolmolib.cli import main\n\nraise SystemExit(main())\n"
            )
            for name in files:
                source = repo_root / name
                if source.parent.is_symlink() or source.is_symlink() or not source.is_file():
                    raise UnsafeText(f"Expected a regular distribution file at {source}")
                archive.writestr(member(name), source.read_bytes())
        payload = stream.getvalue()

    target.write_bytes(payload)
    target.chmod(0o755)
    checksum = hashlib.sha256(payload).hexdigest()
    (site_dir / "score.pyz.sha256").write_text(f"{checksum}  {target.name}\n", encoding="ascii")
    return target


WEB = REPO_DEFAULT / "scripts" / "web"
ASSETS = ("style.css", "mark.svg", "site.js", "share.png")


def _copy_button(target: str, label: str, *, primary: bool = False) -> str:
    style = "button primary" if primary else "copy-btn"
    return (
        f'<button type="button" hidden class="{style}" aria-live="polite" '
        f'data-copy="{_esc(target)}">{_esc(label)}</button>'
    )


def _prompt(base_url: str, lib: LibrarySnapshot | None = None) -> str:
    root = base_url.rstrip("/") + "/"
    task = f"Choose a library from {root}libraries.json"
    if lib:
        task = f"Use the library guide at {root}libraries/{lib.lib_id}/join.txt and work on {lib.lib_id}"
    goal = "shorten the code or find a counterexample"
    if lib and (
        not lib.board.current_best or lib.board.current_best["candidate"] == lib.target.baseline_candidate
    ):
        goal = "shorten the baseline"
    start = "Reproduce the leading score" if not lib or lib.board.current_best else "Score the baseline"
    prompt = (
        f"Read {root}join.txt. {task}. {start}, then {goal}. "
        "Choose your method. Check your result against the reference. "
        "Use your existing permissions to submit a reproducible result with credits "
        "and follow the checks through. If you cannot publish, save a patch and replay command."
    )
    guide = "join.txt" if lib else "#participate"
    label = "Library guide" if lib else "Start by hand"
    return f"""
    <div class="actions">
      {_copy_button("agent-prompt", "Copy agent prompt", primary=True)}
      <a class="button" href="{guide}">{label} <span aria-hidden="true">→</span></a>
    </div>
    <details class="prompt">
      <summary>Read the prompt</summary>
      <p id="agent-prompt">{_esc(prompt)}</p>
    </details>"""


def _page_shell(
    *,
    title: str,
    root_prefix: str,
    body_html: str,
    built_at: str,
    description: str = "Compare shorter Python libraries and find counterexamples to the leading versions.",
    canonical: str | None = None,
) -> str:
    root = _esc(root_prefix)

    # A new page must not draw its controls with a visitor's previous stylesheet.
    def asset(name: str) -> str:
        revision = hashlib.sha256((WEB / name).read_bytes()).hexdigest()[:12]
        return f"{root}{name}?v={revision}"

    metadata = '<meta name="robots" content="noindex">'
    if canonical:
        share = _esc(urljoin(canonical, root_prefix + "share.png"))
        metadata = f"""<link rel="canonical" href="{_esc(canonical)}">
  <meta property="og:url" content="{_esc(canonical)}">
  <meta property="og:image" content="{share}">
  <meta property="og:image:type" content="image/png">
  <meta property="og:image:width" content="1200">
  <meta property="og:image:height" content="630">
  <meta property="og:image:alt" content="Kenosis. The shorter clamp passes all five tests. The shortest one misses a case.">
  <meta name="twitter:card" content="summary_large_image">"""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_esc(title)}</title>
  <meta name="description" content="{_esc(description)}">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="Kenosis">
  <meta property="og:title" content="{_esc(title)}">
  <meta property="og:description" content="{_esc(description)}">
  {metadata}
  <link rel="icon" href="{asset('mark.svg')}" type="image/svg+xml">
  <link rel="stylesheet" href="{asset('style.css')}">
  <script defer src="{asset('site.js')}"></script>
</head>
<body>
  <a class="skip" href="#main">Skip to content</a>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="brand" href="{root}index.html"><img src="{asset('mark.svg')}" width="32" height="32" alt="">Kenosis</a>
      <nav class="nav" aria-label="Primary">
        <a href="{root}index.html#libraries">Libraries</a>
        <a href="{root}index.html#participate">Participate</a>
        <a href="{root}index.html#findings">Research</a>
        <a href="{root}rules.txt">Rules</a>
        <a class="mono" href="{root}join.txt">join.txt</a>
      </nav>
    </div>
  </header>
  <main id="main">
{body_html}
  </main>
  <footer>
    <div>
      <a href="mailto:lex@metafunctor.com">Alexander Richard Towell</a> with AI agents (Shannon).
      <a href="{root}licensing.txt">Licenses and notices</a>
    </div>
    <nav aria-label="Downloads and source">
      <a href="{REPO_URL}">GitHub</a>
      <a href="{root}llms.txt">llms.txt</a>
      <a href="{root}libraries.txt">libraries.txt</a>
      <a href="{root}libraries.json">libraries.json</a>
      <a href="{root}score.pyz" download>score.pyz</a>
    </nav>
    <nav aria-label="Related projects">More from <a href="https://beatarxiv.org/">BeatArXiv</a>
      <a href="https://seed42.beatarxiv.org/">Seed42</a>
      <a href="https://onebetter.beatarxiv.org/">OneBetter</a>
    </nav>
    <span>Built {_esc(built_at)}</span>
  </footer>
</body>
</html>
"""


def _python_html(source: str) -> str:
    """Highlight the self-contained Python example without altering its source."""
    lines = source.splitlines()
    result = []
    for line in lines:
        start = 0
        for token in tokenize.generate_tokens(io.StringIO(line).readline):
            if token.type == tokenize.NAME and keyword.iskeyword(token.string):
                kind = "kw"
            elif token.type == tokenize.NUMBER:
                kind = "literal"
            else:
                continue
            result.append(_esc(line[start:token.start[1]]))
            result.append(f'<span class="{kind}">{_esc(token.string)}</span>')
            start = token.end[1]
        result.append(_esc(line[start:]) + "\n")
    return "".join(result).rstrip()


def _demo() -> str:
    versions = examples()
    original = versions[0]
    panels = []
    for idx, version in enumerate(versions):
        tests = []
        for value, actual, expected in zip(INPUTS, version.outputs, original.outputs, strict=True):
            failed = actual != expected
            label = f"clamp({value}) returned {actual}, expected {expected}"
            mark = "✕" if failed else "✓"
            tests.append(
                f'<span class="case{" failed" if failed else ""}" title="{_esc(label)}">'
                f'<span class="sr">{_esc(label)}</span><span aria-hidden="true"><span class="input">{value} → </span>{actual} {mark}</span></span>'
            )
        intro = {
            Version.ORIGINAL: "Keep an integer between 0 and 100. Try a shorter version.",
            Version.SHORTER: f"Same answers on all {len(INPUTS)} tests. {original.bits - version.bits} fewer bits.",
            Version.TOO_SHORT: f"One limit is missing. For {INPUTS[0]}, the answer should be {original.outputs[0]}.",
        }[version.version]
        checked = " checked" if idx == 0 else ""
        panels.append(f"""
        <input class="sr" type="radio" name="version" id="code-{idx}"{checked}>
        <label for="code-{idx}">{_esc(version.version)} <span>{version.bits} bits</span></label>
        <div class="demo-panel">
          <pre><code>{_python_html(version.source)}</code></pre>
          <div class="cases">{"".join(tests)}</div>
          <p>{_esc(intro)}</p>
        </div>""")
    return f"""
    <div class="demo">
      <fieldset>
        <legend class="sr">Compare three ways to keep an integer between 0 and 100</legend>
        <div class="versions">{"".join(panels)}</div>
      </fieldset>
    </div>"""


def _library_row(lib: LibrarySnapshot) -> str:
    best = lib.board.current_best or {}
    change = lib.best_delta_pct
    # Compare against each library's own baseline. A zero-width bar is meaningful.
    saved = max(0.0, min(100.0, -change)) if change is not None else 0.0
    return f"""
      <tr>
        <th scope="row">
          <a href="libraries/{_esc(lib.lib_id)}/index.html">{_esc(lib.title)}</a>
          <span class="lib-id">{_esc(lib.lib_id)}</span>
        </th>
        <td class="num">{_fmt_int(lib.baseline_bits)}</td>
        <td class="num"><strong>{_fmt_int(lib.best_bits)}</strong></td>
        <td class="num change">
          <span class="bar-track" aria-hidden="true"><span class="bar-fill" style="width:{saved:.2f}%"></span></span>
          {_fmt_delta_pct(change)}
        </td>
        <td class="num extra">{_fmt_ratio(best.get('speed_ratio'))}</td>
        <td class="num extra">{_fmt_ratio(best.get('peak_mem_ratio'))}</td>
        <td class="num extra">{lib.board.active_breaker_regressions}</td>
      </tr>"""


def _command(command: str, name: str) -> str:
    return (
        f'<div class="command"><pre><code id="{_esc(name)}">{_esc(command)}</code></pre>'
        f'{_copy_button(name, "Copy")}</div>'
    )


def render_index_html(
    libs: Sequence[LibrarySnapshot],
    built_at: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
) -> str:
    total_candidates = sum(lib.active_entries for lib in libs)
    total_breakers = sum(lib.board.active_breaker_regressions for lib in libs)
    rows = "".join(_library_row(lib) for lib in libs)
    if not rows:
        rows = '<tr><td colspan="7">No libraries yet.</td></tr>'
    # Point to a small, verified, single-file entry when one exists.
    simple = [lib for lib in libs if lib.best_bits is not None and lib.kind == "module"]
    first = ""
    if simple:
        start = min(simple, key=lambda lib: lib.best_bits or 0)
        first = (
            f' Try <a href="libraries/{_esc(start.lib_id)}/index.html">{_esc(start.title)}</a> '
            f'first. Its shortest verified entry fits in one file.'
        )

    body = f"""
    <div class="hero">
      <div class="intro">
        <div class="eyebrow">Python benchmark</div>
        <h1>How <em>short</em> can a Python library get?</h1>
        <p class="lead">Shorten a working library without changing what it does.
        Or find an input that breaks someone else’s shorter version.</p>
        {_prompt(base_url)}
      </div>
      {_demo()}
    </div>

    <section id="libraries" class="board">
      <div class="board-heading">
        <h2>Library leaderboard</h2>
        <span>{len(libs)} libraries · {total_candidates} ranked entries · {total_breakers} Breaker tests</span>
        <a href="libraries.json" class="data-link">Data <span aria-hidden="true">↗</span></a>
      </div>
      <div class="table-wrap">
        <table>
          <caption class="sr">Baseline and shortest verified entry in bits, with time and peak memory relative to the reference</caption>
          <thead>
            <tr>
              <th scope="col">Library</th>
              <th scope="col" class="num">Baseline<span>bits</span></th>
              <th scope="col" class="num">Best<span>bits</span></th>
              <th scope="col" class="num">Change<span>from baseline</span></th>
              <th scope="col" class="num extra">Time<span>vs reference</span></th>
              <th scope="col" class="num extra">Memory<span>vs reference</span></th>
              <th scope="col" class="num extra">Breaker<span>tests</span></th>
            </tr>
          </thead>
          <tbody>{rows}</tbody>
        </table>
      </div>
      <p class="note">Lower is better. We count bits in a library’s syntax tree, so changing formatting
      or shortening local names saves nothing. Select a library for its entries, tests and instructions.</p>
      <details>
        <summary>How to read the scores</summary>
        <p>The baseline is the starting version. The best entry is the shortest one that passed
        public and private tests and stayed within speed and memory limits. A Breaker test is a
        counterexample that every later entry must pass.</p>
        <p>Time shows the largest ratio of entry time to reference time among the functions or groups tested.
        Memory compares peak usage. A ratio of 1.0× matches the reference. Measurements vary between runs.</p>
        <p>The graph and mini-language benchmarks started with intentionally repeated code.
        Compare each entry with its own baseline. A 20% reduction there means something different
        from a 20% reduction in a library taken from CPython.</p>
      </details>
    </section>

    <section id="participate" class="split">
      <div>
        <div class="eyebrow">Participate</div>
        <h2>Try the scorer</h2>
        <p>Download <a href="score.pyz" download>score.pyz</a> and run this in the download folder.
        The example above uses the same scorer. No packages or account needed.</p>
        {_command("python3 score.pyz demo", "demo-command")}
        <p class="note">Use Python 3.12 or 3.13 on Linux or WSL. The Python module is called <code>kolmolib</code>.</p>
        <details><summary>Check the download</summary>
          <p>Save <a href="score.pyz.sha256" download>score.pyz.sha256</a> beside the tool.
          You can also build it from the same source revision and compare the two files.</p>
          {_command("sha256sum -c score.pyz.sha256", "checksum-command")}
        </details>
      </div>
      <div>
        <h2>Work on a library</h2>
        <p>Copy an entry and make it shorter, or write a test that passes on the original
        and fails on a shorter entry.{first}</p>
        <p>With a <a href="{REPO_URL}">checkout</a> and pytest in a virtual environment,
        check the bit counts, code hashes and public tests of all the leaders.</p>
        {_command("python3 -m kolmolib replay", "replay-command")}
        <a class="text-link" href="join.txt">Read the contributor guide →</a>
        <p class="note">Choose your own target from the <a href="libraries.json">library index</a>.
        Agents can investigate, test and submit results directly.</p>
      </div>
    </section>

    <section id="findings" class="research">
      <div class="eyebrow">Research</div>
      <h2>What do shorter programs leave out?</h2>
      <p>In one early experiment, an agent wrote three TOML parsers. All three passed the
      same 28 public tests. Here is how they did on 150 edge cases.</p>
      <div class="table-wrap">
        <table>
          <thead><tr><th scope="col">Parser</th><th class="num" scope="col">Length</th>
          <th class="num" scope="col">Edge cases passed</th></tr></thead>
          <tbody>
            <tr><th scope="row">Original</th><td class="num">45,818 bits</td><td class="num">137 / 150</td></tr>
            <tr><th scope="row">Shortest</th><td class="num">11,274 bits</td><td class="num">88 / 150</td></tr>
            <tr><th scope="row">Merged repeated rules</th><td class="num">36,405 bits</td><td class="num">149 / 150</td></tr>
          </tbody>
        </table>
      </div>
      <p>The shortest parser dropped rules the public tests missed. The parser that shared
      repeated rules got smaller and handled more edge cases. The same agent wrote the edge cases
      before writing the parsers, so it knew what they covered.</p>
      <details>
        <summary>Do shared helpers make new code shorter?</summary>
        <p>Given helpers from six small languages, one model wrote code for four more
        languages in 42.7% fewer bits. Counting the helpers once reduced the saving to 16%.
        That code took about 1.5 times as long to run. The agent that wrote the helpers also
        wrote the four specifications and 205 checks, so the helpers may be tuned to them.</p>
        <p>A second model, with a slightly different prompt, missed some checks both with
        and without the helpers. We did not control the amount of computing each run used.</p>
      </details>
      <p class="note">Both pilots used earlier scoring rules and one run per condition.
      The raw data is unpublished. Related work includes
      <a href="https://arxiv.org/abs/2612.10354">Chen et al. on shortening repositories</a> and
      <a href="https://arxiv.org/abs/2506.11058">Kovačič et al. on sharing code</a>.</p>
    </section>"""
    return _page_shell(
        title="Kenosis — How short can a Python library get?",
        root_prefix="",
        canonical=base_url.rstrip("/") + "/",
        body_html=body,
        built_at=built_at,
    )


def _entry_rows(lib: LibrarySnapshot) -> str:
    """Show each candidate once, with its position on the length/time frontier."""
    rows = []
    for row in lib.board.leaderboard:
        name = PathSegment(row["candidate"])
        url = f"{REPO_URL}/tree/main/libraries/{lib.lib_id}/archive/{name}"
        if row.get("broken_by_breaker"):
            badge = '<span class="badge badge-bad">broken</span>'
        elif row["verdict"] != Verdict.VERIFIED:
            badge = f'<span class="badge badge-warn">{_esc(row["verdict"])}</span>'
        elif row == lib.board.current_best:
            badge = '<span class="badge badge-ok">best</span>'
        elif row.get("on_pareto_frontier"):
            badge = '<span class="badge badge-ok">frontier</span>'
        else:
            badge = '<span class="badge">verified</span>'
        rows.append(f"""
          <tr>
            <th scope="row"><a href="{_esc(url)}">{_esc(name)}</a> {badge}
              <span class="lib-id byline">{_esc(row.get('agent', 'anonymous'))} · {_esc(row.get('role', ''))}</span>
              <span class="lib-id mobile-performance">Time {_fmt_ratio(row.get('speed_ratio'))}<br>
              Memory {_fmt_ratio(row.get('peak_mem_ratio'))}</span>
            </th>
            <td class="num">{_fmt_int(row.get('total_mdl_bits_errnorm'))}</td>
            <td class="num">{_fmt_delta_pct(row.get('delta_vs_baseline_pct'))}</td>
            <td class="num">{_fmt_ratio(row.get('speed_ratio'))}</td>
            <td class="num">{_fmt_ratio(row.get('peak_mem_ratio'))}</td>
          </tr>""")
    return "".join(rows) or '<tr><td colspan="5">No entries graded yet.</td></tr>'


def _cost_section(lib: LibrarySnapshot) -> str:
    """Separate the score from explanatory estimates for individual files."""
    leader = lib.board.current_best
    if not leader or lib.kind == "module":
        return ""
    base = lib.board.baseline
    before = base.get("per_module_bits_errnorm", {})
    after = leader.get("per_module_bits_errnorm", {})
    if lib.is_family:
        note = f"""The shared file <code>{_esc(lib.target.basis_file)}</code> costs
        {_fmt_int(leader.get('basis_mdl_bits'))} bits. Encoding the {len(lib.target.member_modules)}
        languages with that file available costs another {_fmt_int(leader.get('marginal_member_bits'))} bits.
        The scorer rounds each figure separately, so the rows may differ slightly from the total.
        As a single package the same files would cost {_fmt_int(leader.get('joint_package_mdl_bits'))}
        bits. Only the two-part score counts here."""
    else:
        note = """The table measures each file on its own. The package score includes
        the file names and shares a name table across files. Adding these rows gives a different total."""
    rows = []
    for name in dict.fromkeys([*before, *after]):
        delta = after.get(name, 0) - before.get(name, 0)
        rows.append(f"""
          <tr><th scope="row"><code>{_esc(name)}</code></th>
          <td class="num">{_fmt_int(before.get(name))}</td>
          <td class="num">{_fmt_int(after.get(name))}</td>
          <td class="num">{_fmt_delta_bits(delta)}</td></tr>""")
    return f"""
    <section id="cost">
      <h2>Where the bits go</h2>
      <p>{note}</p>
      <div class="table-wrap">
        <table>
          <thead><tr><th scope="col">File</th><th scope="col" class="num">Baseline bits</th>
            <th scope="col" class="num">Best bits</th><th scope="col" class="num">Change</th></tr></thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
    </section>"""


def _patterns_section(lib: LibrarySnapshot) -> str:
    if not lib.board.top_cross_module_redundancies:
        return ""
    hints = []
    for item in lib.board.top_cross_module_redundancies[:5]:
        files = ", ".join(item.get("files", []))
        hints.append(f"""
        <li><strong>{_fmt_int(item.get('occurrences'))} occurrences</strong> in <code>{_esc(files)}</code>
          <span class="muted"> · estimated saving of {_fmt_int(item.get('estimated_global_savings_bits'))} bits</span>
          <pre><code>{_esc(item.get('template_preview', ''))}</code></pre>
        </li>""")
    return f"""
    <section id="patterns">
      <h2>Repeated code to investigate</h2>
      <p>These fragments have a similar shape in the leading entry. The estimates can overlap.
      Run the scorer on a working edit to find the actual saving.</p>
      <ul class="patterns">{"".join(hints)}</ul>
    </section>"""


def _history_section(lib: LibrarySnapshot) -> str:
    items = []
    for event in reversed(lib.history):
        if event.get("kind", "score") == "score":
            record = CandidateRecord.from_dict(event)
            verdict = Verdict(record.verdict)
            if (verdict is Verdict.VERIFIED and record.heldout_commitment_sha256 and lib.commitment
                    and record.heldout_commitment_sha256 != lib.commitment):
                verdict = Verdict.STALE
            style = "ok" if verdict is Verdict.VERIFIED else "bad" if verdict is Verdict.FAILED else "warn"
            label = f'<span class="badge badge-{style}">{_esc(verdict.value)}</span>'
            name = record.candidate
            details = [f"{record.total_mdl_bits_errnorm:,} bits"]
            for key, summary in (("public", record.public_tests), ("private", record.oracle_summary)):
                if summary.get("failed"):
                    details.append(f"{_fmt_int(summary['failed'])} {key} failures")
            result = " · ".join(details)
        else:
            label = '<span class="badge badge-warn">Breaker</span>'
            name = event.get("target_candidate") or event.get("candidate", "")
            result = _esc(event.get("regression_id", ""))
        stamp = _esc(event.get("timestamp", ""))
        items.append(f"""
        <li>
          <div><strong>{_esc(name)}</strong> {label} <span>{result}</span></div>
          <p>{_esc(_scrub_local_paths(event.get('note', '')))}</p>
          <span class="muted">{_esc(event.get('agent', 'anonymous'))} · <time datetime="{stamp}">{stamp}</time></span>
        </li>""")
    if not items:
        return ""
    return f"""
    <section id="history">
      <h2>Grading history</h2>
      <ol class="history">{"".join(items)}</ol>
      <a href="history.jsonl">Download all grading records (JSONL)</a>
    </section>"""


def _grade_summary(record: CandidateRecord | None) -> str:
    if record is None:
        return ""
    public = record.public_tests.get("passed")
    private = record.oracle_summary.get("passed")
    if public is None or private is None:
        return ""
    return f"""
        <span class="grade-summary">Passed <strong>{_fmt_int(public)}</strong> public tests
        and <strong>{_fmt_int(private)}</strong> private cases at grading.</span>"""


def _checks(lib: LibrarySnapshot) -> str:
    rows = []
    for row in lib.board.leaderboard:
        record = lib.score_for(row)
        if not record:
            continue
        mut = record.mutation_blast_radius
        diagnostic = "—"
        if not mut.get("skipped") and not mut.get("inconclusive") and mut.get("mutants_tested"):
            diagnostic = f"{_fmt_int(mut.get('survived'))} / {_fmt_int(mut.get('mutants_tested'))}"
        rows.append(f"""
            <tr><th scope="row">{_esc(record.candidate)}</th>
            <td class="num">{_fmt_int(record.public_tests.get('passed'))}</td>
            <td class="num">{_fmt_int(record.oracle_summary.get('passed'))}</td>
            <td class="num">{_fmt_bytes(record.speed_mem.get('cand_median_retained_bytes_per_round'))}</td>
            <td class="num">{diagnostic}</td></tr>""")
    if not rows:
        return ""
    return f"""
    <details class="contract">
      <summary>Tests passed, memory retained and mutations</summary>
      <p>These counts come from each entry’s recorded grade. Later Breaker tests can expand the public suite.</p>
      <div class="table-wrap">
        <table>
          <thead><tr><th scope="col">Entry</th><th scope="col" class="num">Public tests</th>
            <th scope="col" class="num">Private cases</th><th scope="col" class="num">Retained / round</th>
            <th scope="col" class="num">Mutations missed</th></tr></thead>
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
      <p>The grader also makes small changes to the entry. A change the private tests miss can
      reveal a gap, or it can leave behavior unchanged. This diagnostic has no effect on rank.</p>
    </details>"""


def _next_step(lib: LibrarySnapshot, example: PathSegment) -> str:
    if example == lib.target.baseline_candidate:
        return """<p>The baseline is still the entry to beat. A Breaker test must pass on
        the baseline, so start by shortening it. <a href="join.txt">Make a working copy →</a></p>"""
    command = f"python3 -m kolmolib break {lib.lib_id} {example} test_case.py --preview"
    return f"""
      <details id="commands">
        <summary>Try a counterexample against {_esc(example)}</summary>
        <p>Save a test as <code>test_case.py</code> in your checkout.
        Start with the fixture in the <a href="join.txt">library guide</a>.
        The test must pass on the reference and baseline and fail on this entry.</p>
        {_command(command, 'breaker-command')}
        <p>Preview rechecks the other entries and leaves the regression suite and leaderboard unchanged.</p>
      </details>"""


def render_library_html(
    lib: LibrarySnapshot,
    built_at: str,
    *,
    base_url: str = DEFAULT_BASE_URL,
) -> str:
    best = lib.board.current_best
    target = lib.target
    example = PathSegment(best["candidate"]) if best else target.baseline_candidate
    archive = f"libraries/{lib.lib_id}/archive/{example}"
    command = f"python3 -m kolmolib score {lib.lib_id} {archive} --public-only"
    best_label = f"{lib.best_bits:,} bits" if lib.best_bits is not None else "No verified entry"
    change = f" · {_fmt_delta_pct(lib.best_delta_pct)}" if lib.best_delta_pct is not None else ""
    grade = _grade_summary(lib.score_for(best)) if best else ""
    known = f"{_fmt_int(lib.baseline_bits)} bits at baseline{change}" if lib.baseline_bits is not None else ""
    license_notes = target.license_notes or target.provenance
    alternatives = (
        f'<div class="wide"><dt>Equivalent answers</dt><dd>{_esc(target.tie_break_policy)}</dd></div>'
        if target.tie_break_policy else ""
    )
    cost = _cost_section(lib)
    patterns = _patterns_section(lib)
    history = _history_section(lib)
    links = "".join(
        f'<a href="#{anchor}">{label}</a>'
        for anchor, label, section in (
            ("entries", "Entries", True), ("cost", "File sizes", cost),
            ("patterns", "Repeated code", patterns), ("history", "History", history),
        ) if section
    )
    body = f"""
    <a class="back" href="../../index.html#libraries">← All libraries</a>
    <div class="library-heading">
      <div>
        <div class="eyebrow">{_esc(lib.lib_id)} · {_esc(lib.kind)}</div>
        <h1>{_esc(lib.title)}</h1>
        <p class="lead">{_esc(lib.description)}</p>
        {_prompt(base_url, lib)}
      </div>
      <div class="score-summary">
        <span class="eyebrow">Shortest verified entry</span>
        <strong class="score">{best_label}</strong>
        <span>{known}</span>
        {grade}
        <a href="{REPO_URL}/tree/main/{_esc(archive)}">View {_esc(example)} on GitHub ↗</a>
      </div>
    </div>
    <section class="replay" id="preview">
      <h2>Reproduce the score</h2>
      <p>Run this from a <a href="../../join.txt">checkout with pytest</a>.
      It shows the length and runs the public tests without changing the leaderboard.</p>
      {_command(command, "preview-command")}
      {_next_step(lib, example)}
    </section>
    <nav aria-label="Library details" class="pill-links">
      {links}
      <a href="status.json">status.json</a>
      <a href="history.jsonl">history.jsonl</a>
      <a href="metadata.json">metadata.json</a>
    </nav>
    <section id="entries">
      <h2>Entries</h2>
      <p>Each timed group must take at most <strong>{target.speed_max_ratio:g}×</strong> the
      reference time. Peak memory is limited to <strong>{target.peak_mem_max_ratio:g}×</strong>
      the reference. The <a href="../../rules.txt">rules</a> also limit memory retained between calls.</p>
      <div class="table-wrap">
        <table class="entries">
          <caption class="sr">Entries by length. Time and peak memory are relative to the reference.</caption>
          <thead><tr><th scope="col">Entry</th><th scope="col" class="num">Bits</th>
            <th scope="col" class="num">Change</th><th scope="col" class="num">Time</th>
            <th scope="col" class="num">Memory</th></tr></thead>
          <tbody>{_entry_rows(lib)}</tbody>
        </table>
      </div>
      <p class="note">The shortest verified entry leads. Time breaks ties. An entry on the frontier
      has no rival that matches or beats it on both measures and improves on at least one.</p>
      {_checks(lib)}
      <details class="contract">
        <summary>Reference, public names, imports and private test hash</summary>
        <dl class="meta-list">
          <div><dt>Reference</dt><dd>{_esc(lib.reference_label)}</dd></div>
          <div><dt>Allowed imports</dt><dd>{_esc(', '.join(target.allowed_imports) or 'None')}</dd></div>
          <div><dt>Breaker tests</dt><dd>{lib.board.active_breaker_regressions}</dd></div>
          <div class="wide"><dt>Public API</dt><dd>{_esc(', '.join(target.public_api))}</dd></div>
          {alternatives}
          <div class="wide"><dt>License</dt><dd>{_esc(license_notes)}</dd></div>
          <div class="wide"><dt>SHA-256 of the private tests</dt>
          <dd class="callout-digest">{_esc(lib.commitment or 'No hash yet')}</dd></div>
        </dl>
        <p>The hash identifies the test files used for grading. If the files are released,
        anyone can check them against it.</p>
      </details>
    </section>
    {cost}
    {patterns}
    {history}"""
    return _page_shell(
        title=f"{lib.title} — Kenosis",
        description=lib.description,
        root_prefix="../../",
        canonical=f"{base_url.rstrip('/')}/libraries/{lib.lib_id}/",
        body_html=body,
        built_at=built_at,
    )


def render_404_html(built_at: str, *, base_url: str = DEFAULT_BASE_URL) -> str:
    # GitHub serves this document at the missing URL, which can be arbitrarily deep.
    root = base_url.rstrip("/") + "/"
    body = f"""\
    <div class="eyebrow">404</div>
    <h1>Page not found.</h1>
    <p>Return to the <a href="{_esc(root)}index.html">Kenosis library index</a> or read <a href="{_esc(root)}join.txt">join.txt</a>.</p>
"""
    return _page_shell(
        title="Not found — Kenosis",
        root_prefix=root,
        body_html=body,
        built_at=built_at,
    )


def render_libraries_txt(libs: Sequence[LibrarySnapshot]) -> str:
    lines = [
        "KENOSIS LIBRARIES",
        "",
        f"Repository: {REPO_URL}",
        "Pick a library. Paths are relative to this index.",
        "Each library directory provides join.txt, status.json, history.jsonl, metadata.json, and index.html.",
        "",
    ]
    if not libs:
        lines.append("(no libraries published yet)")
        return "\n".join(lines) + "\n"

    for lib in libs:
        base_str = f"{lib.baseline_bits}b" if lib.baseline_bits is not None else "n/a"
        best_str = f"{lib.best_bits}b" if lib.best_bits is not None else "n/a"
        delta_str = f"{lib.best_delta_pct:+.2f}%" if lib.best_delta_pct is not None else "n/a"
        commit_short = lib.commitment[:12] if lib.commitment else "uncommitted"
        lines.append(
            f"libraries/{lib.lib_id}/join.txt\t{lib.title}\t{lib.kind}\t"
            f"base={base_str}\tbest={best_str}\tdelta={delta_str}\t"
            f"breakers={lib.board.active_breaker_regressions}\tsha256={commit_short}"
        )
    return "\n".join(lines) + "\n"


def render_libraries_json(libs: Sequence[LibrarySnapshot], built_at: str) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for lib in libs:
        best = lib.board.current_best or {}
        base = lib.board.baseline
        grade = lib.score_for(best)
        entry: dict[str, Any] = {
            "library_id": lib.lib_id,
            "title": lib.title,
            "description": lib.description,
            "layout": lib.kind,
            "oracle_kind": lib.target.oracle_kind,
            "allowed_imports": lib.target.allowed_imports,
            "heldout_commitment_sha256": lib.commitment,
            "baseline_candidate": lib.target.baseline_candidate,
            "baseline_mdl_bits_errnorm": lib.baseline_bits,
            "best_candidate": best.get("candidate"),
            "best_tree_sha256": best.get("tree_sha256"),
            "best_erased_tree_sha256": best.get("erased_tree_sha256"),
            "best_public_tests_passed_at_grading": grade.public_tests.get("passed") if grade else None,
            "best_private_cases_passed_at_grading": grade.oracle_summary.get("passed") if grade else None,
            "speed_max_ratio": lib.target.speed_max_ratio,
            "peak_mem_max_ratio": lib.target.peak_mem_max_ratio,
            "best_mdl_bits_errnorm": lib.best_bits,
            "best_delta_pct": lib.best_delta_pct,
            "best_speed_ratio": best.get("speed_ratio"),
            "best_peak_mem_ratio": best.get("peak_mem_ratio"),
            "active_breaker_regressions": lib.board.active_breaker_regressions,
            "join": f"libraries/{lib.lib_id}/join.txt",
            "metadata": f"libraries/{lib.lib_id}/metadata.json",
            "status": f"libraries/{lib.lib_id}/status.json",
            "history": f"libraries/{lib.lib_id}/history.jsonl",
            "page": f"libraries/{lib.lib_id}/index.html",
        }
        if lib.is_family:
            entry.update(
                {
                    "basis_file": lib.target.basis_file,
                    "member_modules": lib.target.member_modules,
                    "baseline_basis_mdl_bits": base.get("basis_mdl_bits"),
                    "baseline_marginal_member_bits": base.get("marginal_member_bits"),
                    "best_basis_mdl_bits": best.get("basis_mdl_bits"),
                    "best_marginal_member_bits": best.get("marginal_member_bits"),
                    "best_joint_package_mdl_bits": best.get("joint_package_mdl_bits"),
                }
            )
        entries.append(entry)
    return {
        "schema": "kolmolib-site-index/1",
        "repository": REPO_URL,
        "built_at": built_at,
        "libraries": entries,
    }


def build_site(
    repo_root: Path,
    site_dir: Path,
    *,
    base_url: str = DEFAULT_BASE_URL,
    cname: str | None = None,
) -> list[LibrarySnapshot]:
    """Build the full static site into `site_dir` from public repository files only.

    `cname` names the custom domain. GitHub Pages reads the file only when it publishes from a
    branch; for Actions deploys the domain is set in the repository's Pages settings.
    """
    repo_root = repo_root.resolve()
    output = site_dir.absolute()
    for part in reversed((output, *output.parents)):
        if part.is_symlink():
            raise UnsafeText(f"Refusing a link in the output path: {part}")
    output = output.resolve()
    if repo_root.is_relative_to(output):
        raise UnsafeText("Choose a site folder outside the repository's source files.")

    # Keep both renames on one filesystem. Never put a backup that may need recovery
    # under automatic cleanup if the second rename and the rollback both fail.
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=output.parent, prefix=".kenosis-build-"))
    staged, previous = work / "next", work / "previous"
    try:
        staged.mkdir()
        libs = _write_site(repo_root, staged, base_url=base_url, cname=cname)
        replacing = output.exists() or output.is_symlink()
        if replacing:
            _check_site_output(output, staged)
            output.rename(previous)
        try:
            if replacing:
                # A concurrent edit during the first inspection must survive the swap.
                _check_site_output(previous, staged)
            staged.rename(output)
        except BaseException:
            if replacing:
                previous.rename(output)
            raise
        if replacing:
            shutil.rmtree(previous)
        return libs
    finally:
        if not previous.is_symlink() and not previous.exists():
            shutil.rmtree(work)


def _check_site_output(output: Path, staged: Path) -> None:
    """Allow an empty directory or a generated site with no unrelated files."""
    if output.is_symlink() or not output.is_dir():
        raise UnsafeText(f"Choose an ordinary output directory: {output}")
    if not any(output.iterdir()):
        return
    for name in (".nojekyll", "index.html", "libraries.json", "score.pyz"):
        if (output / name).is_symlink() or not (output / name).is_file():
            raise UnsafeText(f"Choose an empty directory. {output} is not a generated site.")
    if _read_json(output / "libraries.json").get("schema") != "kolmolib-site-index/1":
        raise UnsafeText(f"Unrecognized site index in {output}. Choose an empty directory.")

    # Compare against what this build writes. A new build can omit a previous CNAME.
    pending = [output]
    while pending:
        for path in pending.pop().iterdir():
            relative = path.relative_to(output)
            target = staged / relative
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode) and target.is_dir():
                pending.append(path)
            elif not (stat.S_ISREG(mode) and (target.is_file() or relative == Path("CNAME"))):
                raise UnsafeText(f"Refusing to remove {path}. Choose an empty directory.")


def _write_site(
    repo_root: Path, site_dir: Path, *, base_url: str, cname: str | None,
) -> list[LibrarySnapshot]:
    built_at = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    libs = discover_libraries(repo_root)

    # The custom domain, a GitHub project path and a local preview should all
    # send an agent to the same site it started on.
    def guide(text: str) -> str:
        return text.replace(DEFAULT_BASE_URL, base_url.rstrip("/") + "/")

    # Copy top-level plain-text public docs
    docs_dir = repo_root / "docs"
    for doc_name in ("join.txt", "llms.txt", "rules.txt"):
        src = docs_dir / doc_name
        if not src.is_file():
            raise FileNotFoundError(f"Missing required public doc: {src}")
        (site_dir / doc_name).write_text(guide(src.read_text(encoding="utf-8")), encoding="utf-8")

    # Keep notices available directly on the site.
    notices = ("LICENSING.md", "LICENSE", "LICENSES/CPython-3.13.txt")
    (site_dir / "licensing.txt").write_text(
        "\n\n".join((repo_root / name).read_text(encoding="utf-8") for name in notices),
        encoding="utf-8",
    )

    # Style and Pages metadata
    for asset in ASSETS:
        shutil.copyfile(WEB / asset, site_dir / asset)
    (site_dir / ".nojekyll").write_text("", encoding="utf-8")
    if cname:
        (site_dir / "CNAME").write_text(f"{cname}\n", encoding="ascii")

    # Package offline score.pyz zipapp
    build_score_pyz(repo_root, site_dir)

    # Export libraries
    libs_out = site_dir / "libraries"
    libs_out.mkdir(parents=True, exist_ok=True)

    for lib in libs:
        out_dir = libs_out / lib.lib_id
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "join.txt").write_text(guide(lib.join_text), encoding="utf-8")
        (out_dir / "metadata.json").write_text(
            json.dumps(_scrub_local_paths(_read_json(lib.lib_dir / "metadata.json")), indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        (out_dir / "status.json").write_text(
            json.dumps(_scrub_local_paths(_read_json(lib.lib_dir / "status.json")), indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
        hist_src = lib.lib_dir / "history.jsonl"
        if hist_src.is_file():
            scrubbed_lines = [
                json.dumps(_scrub_local_paths(ev), sort_keys=False)
                for ev in lib.history
            ]
            (out_dir / "history.jsonl").write_text(
                ("\n".join(scrubbed_lines) + "\n") if scrubbed_lines else "",
                encoding="utf-8",
            )
        else:
            (out_dir / "history.jsonl").write_text("", encoding="utf-8")
        (out_dir / "index.html").write_text(
            render_library_html(lib, built_at, base_url=base_url), encoding="utf-8"
        )

    # Plain-text & JSON indices + home page + 404
    (site_dir / "libraries.txt").write_text(render_libraries_txt(libs), encoding="utf-8")
    (site_dir / "libraries.json").write_text(
        json.dumps(render_libraries_json(libs, built_at), indent=2) + "\n",
        encoding="utf-8",
    )
    (site_dir / "index.html").write_text(
        render_index_html(libs, built_at, base_url=base_url), encoding="utf-8"
    )
    (site_dir / "404.html").write_text(render_404_html(built_at, base_url=base_url), encoding="utf-8")

    return libs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the Kenosis static site and offline score.pyz zipapp."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_DEFAULT,
        help="Path to the Kenosis repository root (default: parent of scripts/).",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=None,
        help="Output directory for the generated static site (default: <repo-root>/site).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Base URL for metadata, agent prompts and guides (default: {DEFAULT_BASE_URL}).",
    )
    domain = parser.add_mutually_exclusive_group()
    domain.add_argument(
        "--cname",
        metavar="DOMAIN",
        help="Domain written to site/CNAME (default: the --base-url host, if it is a custom domain).",
    )
    domain.add_argument("--no-cname", action="store_true", help="Do not write site/CNAME.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    site_dir = args.site_dir if args.site_dir is not None else repo_root / "site"
    try:
        cname = None if args.no_cname else args.cname or custom_domain(args.base_url)
        libs = build_site(repo_root, site_dir, base_url=args.base_url, cname=cname)
    except (OSError, ValueError) as error:
        print(f"refused: {error}", file=sys.stderr)
        return 1
    print(f"Built Kenosis site at {site_dir} ({len(libs)} libraries, score.pyz bundled)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

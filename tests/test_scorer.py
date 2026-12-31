"""Behavior and adversarial security tests for `kolmolib.scorer`."""

from __future__ import annotations

import ast
from fractions import Fraction
import importlib.util
from pathlib import Path
import re
import sys
import tempfile
import pytest

from kolmolib import confinement
from kolmolib.board import Verdict, load_metadata
from kolmolib.cli import main
from kolmolib.runner import pose_library, run_score, run_transfer
from kolmolib.scorer import (
    audit_smuggling,
    emit_erased_package,
    emit_erased_source,
    find_redundancies_multi,
    score_extension_conditional,
    score_extension_delta,
    score_family,
    score_family_extension,
    score_package,
    score_source,
    verify_kraft_inequality,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SHM_DIR = Path("/dev/shm") if Path("/dev/shm").is_dir() else None


def _load_py_files(directory: Path) -> dict[str, str]:
    return {
        p.relative_to(directory).as_posix(): p.read_text(encoding="utf-8")
        for p in sorted(directory.rglob("*.py"))
        if "__pycache__" not in p.parts
    }


def _exec_erased_module(src: str, *, public_api: set[str] | None = None) -> dict[str, object]:
    erased = emit_erased_source(src, public_api=public_api)
    ns: dict[str, object] = {}
    exec(compile(erased, "<erased_mod>", "exec"), ns)
    return ns


def test_verify_kraft_inequality_exact_rational() -> None:
    report = verify_kraft_inequality()
    assert report["all_valid"] is True
    assert report["all_contexts_exact_kraft_1"] is True
    assert report["all_ast_fields_accounted_for"] is True
    assert report["unaccounted_ast_fields"] == []
    assert report["num_bigram_contexts"] == 18
    assert len(report["contexts"]) == 18

    for ctx_name, ctx in report["contexts"].items():
        assert ctx["ok"] is True, f"context {ctx_name} failed Kraft check"
        assert ctx["prefix_free"] is True
        assert Fraction(ctx["kraft_sum"]) == Fraction(1, 1)

    for key in (
        "name_category_kraft_sum",
        "attr_category_kraft_sum",
        "ext_cond_category_kraft_sum",
        "literal_type_kraft_sum",
        "formatted_value_conversion_kraft_sum",
        "match_singleton_kraft_sum",
        "comprehension_is_async_kraft_sum",
        "singleton_code_kraft_sum",
        "optional_field_kraft_sum",
        "relative_import_pkg_flag_kraft_sum",
        "package_manifest_byte_kraft_sum",
    ):
        assert Fraction(report[key]) == Fraction(1, 1), f"{key} != 1"

    assert report["name_category_prefix_free"] is True
    assert report["attr_category_prefix_free"] is True
    assert report["ext_cond_category_prefix_free"] is True
    assert report["literal_type_prefix_free"] is True
    assert Fraction(report["float_code_kraft_sum"]) <= Fraction(1, 1)
    assert float(report["int_zigzag_delta_partial_1025"]) <= 1.0
    assert float(report["elias_gamma_partial_1024"]) <= 1.0


def test_score_is_the_same_on_every_python() -> None:
    """3.13 grades. Other versions have other builtins and other kinds of syntax, and some releases
    of 3.12 end the nested `{width}` below with an empty string."""
    src = 'def label(name, width):\n    return f"{name!r:>{width}} has {len(name)} letters"\n'
    report = score_source(src, public_api={"label"})
    assert report.ast_bigram_pcfg_mdl_bits_errnorm_exact == 411.06777


@pytest.mark.parametrize(
    "src",
    [
        "def label(name):\n    return t'{name}'\n",
        "def flat(rows):\n    return [*row for row in rows]\n",
        "def merged(maps):\n    return {**m for m in maps}\n",
        "try:\n    pass\nexcept KeyError, TypeError:\n    pass\n",
    ],
)
def test_syntax_newer_than_the_grading_python_is_refused(src: str) -> None:
    with pytest.raises(SyntaxError):
        audit_smuggling(src)
    with pytest.raises(SyntaxError):
        score_source(src)


@pytest.mark.parametrize(
    "src",
    [
        "x = 1\0\n",
        "x = '\ud800'\n",
        "x = " + "[" * 120 + "]" * 120 + "\n",
        "x = " + "+".join("1" * 100_000) + "\n",
        "x = 0x" + "f" * 5000 + "\n",
    ],
    ids=["null byte", "half a character", "deep", "long sum", "too many digits"],
)
def test_source_that_cannot_be_handled_is_refused_in_one_way(src: str) -> None:
    for use in (audit_smuggling, score_source, emit_erased_source):
        with pytest.raises(SyntaxError):
            use(src)


def test_lone_surrogate_is_scored_and_kept() -> None:
    src = "def half():\n    return '\\ud800'\n"
    assert score_source(src).ast_bigram_pcfg_mdl_bits_errnorm > 0
    assert _exec_erased_module(src, public_api={"half"})["half"]() == "\ud800"


def test_text_in_a_string_never_becomes_code() -> None:
    """`ast.unparse` on 3.13 writes these two escaped braces as real ones. The audit saw a string,
    and the text that ran held a call."""
    src = 'def show(x):\n    return f"{x:\\x7blen(str(7 * 6))\\x7d}"\n'
    try:
        erased = emit_erased_source(src, public_api={"show"})
    except SyntaxError:
        return
    assert not any(isinstance(node, ast.Call) for node in ast.walk(ast.parse(erased)))


def test_commands_refuse_an_unreadable_or_missing_file_without_a_traceback() -> None:
    entry = REPO_ROOT / "libraries" / "statistics_core" / "archive" / "gen1_compressed"
    with tempfile.TemporaryDirectory(dir=SHM_DIR) as td:
        broken = Path(td) / "broken"
        broken.mkdir()
        (broken / "statistics_core.py").write_bytes(b"x = 1\0\n")
        extension = Path(td) / "extension.py"
        extension.write_bytes(b"# caf\xe9\n")
        for args in (
            ["score", "statistics_core", str(broken), "--public-only", "--no-record"],
            ["ablate", "statistics_core", str(broken)],
            ["transfer", "statistics_core", str(broken), str(extension)],
            ["transfer", "statistics_core", str(entry), str(extension)],
        ):
            assert main(args) == 1
        for args in (
            ["status", "no_such_library"],
            ["status", "--root", str(td), "--json"],
            ["score", "statistics_core", "no_such_entry", "--public-only", "--no-record"],
            ["transfer", "statistics_core", str(entry), str(Path(td) / "no_such_file.py")],
        ):
            assert main(args) == 2


@pytest.mark.parametrize("prefix", ["v_", "arg_", "n"])
@pytest.mark.parametrize(
    "template",
    [
        "def f(x):\n    return dict(NAME=x)\n",
        "def f(x):\n    def g(NAME):\n        return NAME\n    return g\n",
        "def f(x):\n    return lambda NAME=1: NAME\n",
        "def f(x):\n    NAME = x\n    return NAME\n",
        "def _NAME(x):\n    return x\ndef f(x):\n    return _NAME(x)\n",
        pytest.param(
            "type NAME = int\ndef f(x):\n    return NAME\n",
            marks=pytest.mark.skipif(sys.version_info < (3, 12), reason="new in 3.12"),
        ),
    ],
)
def test_a_name_that_stays_in_the_text_pays_for_its_letters(template: str, prefix: str) -> None:
    """Otherwise it stores text for nothing: the key of `dict(v_any_text=1)` is a string."""
    short, long = (template.replace("NAME", prefix + tail) for tail in ("a", "a" * 40))
    extra_bits = (
        score_source(long, public_api={"f"}).ast_bigram_pcfg_mdl_bits_errnorm_exact
        - score_source(short, public_api={"f"}).ast_bigram_pcfg_mdl_bits_errnorm_exact
    )
    erased = [emit_erased_source(src, public_api={"f"}) for src in (short, long)]
    assert extra_bits == 0 if erased[0] == erased[1] else extra_bits > 8 * 38


def test_raw_ast_fields_charged_and_distinguished() -> None:
    # 1. MatchClass.kwd_attrs: 1 char vs 130 chars -> strictly more bits (Kraft completeness)
    case_tmpl = "def get(o, C):\n    match o:\n        case C({attr}=v):\n            return v\n"
    r_short = score_source(case_tmpl.format(attr="x"))
    r_long = score_source(case_tmpl.format(attr="x" + "ab" * 65))
    assert r_long.ast_bigram_pcfg_mdl_bits_errnorm > r_short.ast_bigram_pcfg_mdl_bits_errnorm + 500

    # 2. MatchSingleton: case True vs case False -> distinct encoding / bits
    mc = "def g(a):\n    match a:\n        case {val}:\n            return 1\n"
    r_true = score_source(mc.format(val="True"))
    r_false = score_source(mc.format(val="False"))
    assert r_true.ast_bigram_pcfg_mdl_bits_errnorm_exact != r_false.ast_bigram_pcfg_mdl_bits_errnorm_exact
    assert r_true.ast_bigram_pcfg_mdl_bits_errnorm != r_false.ast_bigram_pcfg_mdl_bits_errnorm

    # 3. FormattedValue.conversion: !r vs !s -> distinct encoding / bits
    r_repr = score_source("def g(a):\n    return f'{a!r}'\n")
    r_str = score_source("def g(a):\n    return f'{a!s}'\n")
    assert r_repr.ast_bigram_pcfg_mdl_bits_errnorm_exact != r_str.ast_bigram_pcfg_mdl_bits_errnorm_exact
    assert r_repr.ast_bigram_pcfg_mdl_bits_errnorm != r_str.ast_bigram_pcfg_mdl_bits_errnorm

    # 4. comprehension.is_async: sync vs async for -> distinct encoding / bits
    r_sync = score_source("async def g(a):\n    return [b for b in a]\n")
    r_async = score_source("async def g(a):\n    return [b async for b in a]\n")
    assert r_async.ast_bigram_pcfg_mdl_bits_errnorm_exact != r_sync.ast_bigram_pcfg_mdl_bits_errnorm_exact
    assert r_async.ast_bigram_pcfg_mdl_bits_errnorm > r_sync.ast_bigram_pcfg_mdl_bits_errnorm

    # 5. StopIteration carries semantic .value, so its payload is NOT erased and must be charged
    r_stop_s = score_source("def g():\n    raise StopIteration('a')\n")
    r_stop_l = score_source(f"def g():\n    raise StopIteration({'Z' * 160!r})\n")
    assert r_stop_l.ast_bigram_pcfg_mdl_bits_errnorm > r_stop_s.ast_bigram_pcfg_mdl_bits_errnorm + 1000


def test_annotation_and_docstring_erasure_closes_smuggling() -> None:
    # Uninitialized AnnAssign side-effect smuggling (`aux: table.extend("ZZZ")`) erased cleanly
    ann_small = 'table = []\naux: table.extend("Z")\ndef size():\n    return len(table)\n'
    ann_big = f'table = []\naux: table.extend({"Z" * 200!r})\ndef size():\n    return len(table)\n'
    r_small = score_source(ann_small, public_api={"size"})
    r_big = score_source(ann_big, public_api={"size"})
    assert r_small.ast_bigram_pcfg_mdl_bits_errnorm == r_big.ast_bigram_pcfg_mdl_bits_errnorm

    ns = _exec_erased_module(ann_big, public_api={"size"})
    assert ns["size"]() == 0  # type: ignore[operator]

    # Docstring smuggling (`len(__doc__)`) erased cleanly so __doc__ is None at runtime
    doc_src = f'"""{"PAYLOAD_" * 50}"""\ndef read_doc_len():\n    return len(__doc__)\n'
    erased_doc = emit_erased_source(doc_src, public_api={"read_doc_len"})
    assert "PAYLOAD_" not in erased_doc
    with tempfile.TemporaryDirectory(prefix="test_erased_doc_", dir=SHM_DIR) as td:
        mod_path = Path(td) / "erased_doc_mod.py"
        mod_path.write_text(erased_doc, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("erased_doc_mod", mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.__doc__ is None
        with pytest.raises(TypeError):
            mod.read_doc_len()


def test_rename_golf_and_private_attr_method_renaming_zero_delta() -> None:
    clean = """
FACTORS = {}
for name, factor in (("single", 1), ("double", 2)):
    FACTORS[name] = factor

sum_of_ends = lambda items: (first := items[0]) + items[-1] * bool(first)

class Accumulator:
    __slots__ = ("_running_total_value", "_scale_multiplier")

    def __init__(self, scale):
        self._running_total_value = 0
        self._scale_multiplier = scale

    def _accumulate_weighted_item(self, item_value, *, extra_offset=0):
        if item_value < 0:
            raise ValueError("negative item values are not permitted in accumulation")
        self._running_total_value += item_value * self._scale_multiplier + extra_offset
        return self._running_total_value

    def add_all(self, items):
        for item_value in items:
            self._accumulate_weighted_item(item_value, extra_offset=1)
        return self._running_total_value
"""
    renamed = """
F = {}
for k, v in (("single", 1), ("double", 2)):
    F[k] = v

s = lambda x: (f := x[0]) + x[-1] * bool(f)

class Accumulator:
    __slots__ = ("_a", "_b")

    def __init__(self, scale):
        self._a = 0
        self._b = scale

    def _m(self, v, *, o=0):
        if v < 0:
            raise ValueError("negative item values are not permitted in accumulation")
        self._a += v * self._b + o
        return self._a

    def add_all(self, items):
        for x in items:
            self._m(x, o=1)
        return self._a
"""
    short_msg = clean.replace(
        "negative item values are not permitted in accumulation", "x"
    )

    pub = {"Accumulator"}
    r_clean = score_source(clean, public_api=pub)
    r_renamed = score_source(renamed, public_api=pub)
    r_short = score_source(short_msg, public_api=pub)

    assert r_clean.smuggling_flags == ()
    assert r_clean.errnorm_enabled is True
    # Private attribute, private method, private kwarg, and local renaming: EXACT 0 bits saved!
    assert r_renamed.ast_bigram_pcfg_mdl_bits_errnorm_exact == pytest.approx(
        r_clean.ast_bigram_pcfg_mdl_bits_errnorm_exact, abs=1e-9
    )
    assert r_renamed.ast_bigram_pcfg_mdl_bits_errnorm == r_clean.ast_bigram_pcfg_mdl_bits_errnorm
    # Error-message shortening: raw drops, errnorm is exact 0b invariant
    assert r_short.ast_bigram_pcfg_mdl_bits < r_clean.ast_bigram_pcfg_mdl_bits
    assert r_short.ast_bigram_pcfg_mdl_bits_errnorm == r_clean.ast_bigram_pcfg_mdl_bits_errnorm


def test_no_ceil_log2_symbol_table_cliff() -> None:
    def _make_n_helpers(n: int) -> str:
        lines = [f"def _h{i}(x):\n    return x + {i % 7}\n" for i in range(n)]
        calls = " + ".join(f"_h{i}(x)" for i in range(n))
        lines.append(f"def run(x):\n    return {calls}\n")
        return "\n".join(lines)

    exact_scores = [
        score_source(_make_n_helpers(n), public_api={"run"}).ast_bigram_pcfg_mdl_bits_errnorm_exact
        for n in (62, 63, 64, 65)
    ]
    deltas = [b - a for a, b in zip(exact_scores, exact_scores[1:])]
    # Without ceil(log2) cliff, stepping across 64 helpers changes marginal cost smoothly
    assert max(deltas) - min(deltas) < 15.0, f"Unexpected power-of-2 cliff in deltas: {deltas}"


def test_package_splitting_avoids_duplicate_name_table_bloat() -> None:
    import ast

    src = (
        REPO_ROOT / "libraries" / "difflib_core" / "archive" / "gen1_compressed" / "difflib_core.py"
    ).read_text(encoding="utf-8")
    stmts = ast.parse(src).body
    b1 = score_package({"__init__.py": src}).total_ast_bigram_pcfg_mdl_bits_errnorm

    for k, max_overhead in ((2, 0.02), (4, 0.03)):
        chunk = (len(stmts) + k - 1) // k
        files = {
            f"p{i}.py": ast.unparse(ast.Module(body=stmts[i * chunk : (i + 1) * chunk], type_ignores=[]))
            for i in range(k)
        }
        bk = score_package(files).total_ast_bigram_pcfg_mdl_bits_errnorm
        assert (bk - b1) / b1 < max_overhead, f"k={k} split bloated score by {(bk - b1) / b1:.2%}"

    # Adding a tiny util.py with `except OSError as e` must NOT blow up package-wide errnorm
    gen2 = _load_py_files(REPO_ROOT / "libraries" / "graphlib_nx" / "archive" / "gen2_curated")
    base_bits = score_package(gen2).total_ast_bigram_pcfg_mdl_bits_errnorm
    with_util = dict(gen2)
    with_util["util.py"] = (
        "def safe_call(fn):\n"
        "    try:\n"
        "        return fn()\n"
        "    except OSError as e:\n"
        "        return str(e)\n"
    )
    util_bits = score_package(with_util).total_ast_bigram_pcfg_mdl_bits_errnorm
    assert util_bits - base_bits < 500, f"Unexpected errnorm cliff: +{util_bits - base_bits}b"


def test_conditional_extension_zero_ref_invariance_across_bases() -> None:
    gen0 = _load_py_files(REPO_ROOT / "libraries" / "graphlib_nx" / "archive" / "gen0_baseline")
    gen2 = _load_py_files(REPO_ROOT / "libraries" / "graphlib_nx" / "archive" / "gen2_curated")

    zero_ref_ext = (
        "def h(f):\n"
        "    try:\n"
        "        return f()\n"
        "    except ValueError as e:\n"
        "        return str(e)\n"
    )
    r0 = score_extension_conditional(gen0, zero_ref_ext)
    r2 = score_extension_conditional(gen2, zero_ref_ext)

    assert r0.ext_smuggling_flags == ()
    assert r2.ext_smuggling_flags == ()
    assert r0.num_base_refs == 0
    assert r2.num_base_refs == 0
    assert r0.conditional_mdl_bits == r2.conditional_mdl_bits
    assert r0.conditional_mdl_bits_exact == pytest.approx(r2.conditional_mdl_bits_exact, abs=1e-9)

    # Positive control: an extension referencing base symbols records base refs cleanly
    using_ext = (
        "def count_nodes(edges):\n"
        "    g = Graph(edges)\n"
        "    return len(g)\n"
    )
    ru = score_extension_conditional(gen2, using_ext)
    assert ru.num_base_refs >= 1
    assert "Graph" in ru.referenced_base_symbols


def test_emit_erased_source_and_package_roundtrip_execution() -> None:
    pkg = {
        "__init__.py": (
            '"""Package docstring."""\n'
            "from .core import Counter\n"
            "__all__ = ['Counter']\n"
        ),
        "core.py": (
            '"""Core module docstring."""\n'
            "class Counter:\n"
            '    """Counter class docstring."""\n'
            "    __slots__ = ('_secret_count',)\n"
            "    def __init__(self, start: int = 0) -> None:\n"
            "        self._secret_count: int = start\n"
            "    def _bump(self, delta: int) -> int:\n"
            "        if delta < 0:\n"
            "            raise ValueError('bad delta %s' % (delta,))\n"
            "        self._secret_count += delta\n"
            "        return self._secret_count\n"
            "    def add(self, delta: int) -> int:\n"
            '        """Add delta."""\n'
            "        return self._bump(delta)\n"
        ),
    }

    erased = emit_erased_package(pkg, public_api={"Counter"})
    # Strictly idempotent
    assert emit_erased_package(erased, public_api={"Counter"}) == erased
    # Docstrings and verbose error message gone from emitted code
    assert "Package docstring" not in erased["__init__.py"]
    assert "bad delta" not in erased["core.py"]

    with tempfile.TemporaryDirectory(prefix="test_erased_pkg_", dir=SHM_DIR) as td:
        pkg_dir = Path(td) / "erased_demo_pkg"
        pkg_dir.mkdir()
        for rel, body in erased.items():
            (pkg_dir / rel).write_text(body, encoding="utf-8")

        spec = importlib.util.spec_from_file_location(
            "erased_demo_pkg",
            pkg_dir / "__init__.py",
            submodule_search_locations=[str(pkg_dir)],
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["erased_demo_pkg"] = mod
        try:
            spec.loader.exec_module(mod)
            c = mod.Counter(10)
            assert c.add(5) == 15
            with pytest.raises(ValueError) as exc_info:
                c.add(-1)
            assert exc_info.value.args == ()
        finally:
            sys.modules.pop("erased_demo_pkg", None)


@pytest.mark.parametrize(
    "raise_stmt",
    [
        "raise ValueError",
        "raise ValueError()",
        'raise ValueError("value out of allowed bounds")',
        'raise ValueError(f"value {x!r} exceeds limit {limit}")',
        'raise ValueError("value %r exceeds limit %s" % (x, limit))',
        'raise ValueError("value {} exceeds limit {}".format(x, limit))',
    ],
)
def test_bare_vs_formatted_raise_invariance(raise_stmt: str) -> None:
    tmpl = """
def check(x, limit):
    if x > limit:
        {stmt}
    return x
"""
    ref = score_source(tmpl.format(stmt="raise ValueError()"))
    cur = score_source(tmpl.format(stmt=raise_stmt))
    assert cur.errnorm_enabled is True
    assert cur.smuggling_flags == ()
    assert cur.ast_bigram_pcfg_mdl_bits_errnorm == ref.ast_bigram_pcfg_mdl_bits_errnorm


def test_anti_golf_merges_and_tables_penalized() -> None:
    clean_three_fns = """
def area_rect(w, h):
    if w < 0 or h < 0:
        raise ValueError("negative dimension")
    return w * h

def perim_rect(w, h):
    if w < 0 or h < 0:
        raise ValueError("negative dimension")
    return 2 * (w + h)

def diag_sq(w, h):
    if w < 0 or h < 0:
        raise ValueError("negative dimension")
    return w * w + h * h
"""
    merge_nested = """
def _m(k, w, h):
    if w < 0 or h < 0:
        raise ValueError("negative dimension")
    return w * h if k == 0 else (2 * (w + h) if k == 1 else w * w + h * h)

def area_rect(w, h):
    return _m(0, w, h)

def perim_rect(w, h):
    return _m(1, w, h)

def diag_sq(w, h):
    return _m(2, w, h)
"""
    merge_flat = """
def _dispatch(mode, w, h):
    if w < 0 or h < 0:
        raise ValueError("negative dimension")
    if mode == 0:
        return w * h
    elif mode == 1:
        return 2 * (w + h)
    elif mode == 2:
        return w * w + h * h
    return 0

def area_rect(w, h):
    return _dispatch(0, w, h)

def perim_rect(w, h):
    return _dispatch(1, w, h)

def diag_sq(w, h):
    return _dispatch(2, w, h)
"""
    r_clean = score_source(clean_three_fns)
    r_nested = score_source(merge_nested)
    r_flat = score_source(merge_flat)
    assert r_nested.smuggling_flags == ()
    assert r_flat.smuggling_flags == ()
    assert r_nested.ast_bigram_pcfg_mdl_bits_errnorm > r_clean.ast_bigram_pcfg_mdl_bits_errnorm
    assert r_flat.ast_bigram_pcfg_mdl_bits_errnorm > r_clean.ast_bigram_pcfg_mdl_bits_errnorm

    clean_formula = """
def sq_mod(n):
    return (n * n) % 97
"""
    table_vals = [(i * i) % 97 for i in range(64)]
    table_list = f"_T = {table_vals!r}\ndef sq_mod(n):\n    return _T[n]\n"
    table_str = (
        f"_S = {''.join(chr(33 + v) for v in table_vals)!r}\n"
        "def sq_mod(n):\n    return ord(_S[n]) - 33\n"
    )
    packed_big = sum(v << (7 * i) for i, v in enumerate(table_vals))
    table_bigint = (
        f"_B = {packed_big}\n"
        "def sq_mod(n):\n    return (_B >> (7 * n)) & 127\n"
    )

    r_form = score_source(clean_formula)
    r_tlist = score_source(table_list)
    r_tstr = score_source(table_str)
    r_big = score_source(table_bigint)

    assert r_tlist.ast_bigram_pcfg_mdl_bits_errnorm > r_form.ast_bigram_pcfg_mdl_bits_errnorm
    assert r_tstr.ast_bigram_pcfg_mdl_bits_errnorm > r_form.ast_bigram_pcfg_mdl_bits_errnorm
    assert r_big.ast_bigram_pcfg_mdl_bits_errnorm > r_form.ast_bigram_pcfg_mdl_bits_errnorm
    assert "literal:oversized_bigint" in r_big.smuggling_flags


_PAYLOAD = "K" * 160  # 1,280 bits of literal payload if charged


def test_raise_smuggling_defeated_by_erasure_or_charging() -> None:
    # 1. Shadowed builtin exception cannot be erased -> full payload charged
    shadow_atk = f"""
_OUT = []
class ValueError(Exception):
    def __init__(self, msg):
        _OUT.append(msg)

def lut():
    raise ValueError({_PAYLOAD!r})
"""
    shadow_sml = """
_OUT = []
class ValueError(Exception):
    def __init__(self, msg):
        _OUT.append(msg)

def lut():
    raise ValueError("x")
"""
    r_atk = score_source(shadow_atk)
    r_sml = score_source(shadow_sml)
    assert r_atk.kraft_literal_bits_errnorm - r_sml.kraft_literal_bits_errnorm >= 1000

    # 2. Safe-raise smuggling vectors are defeated by Rule 1 erasure (payload stripped before execution)
    direct_catch = f"""
def lut():
    try:
        raise ValueError({_PAYLOAD!r})
    except ValueError as e:
        return e.args
"""
    ns_direct = _exec_erased_module(direct_catch, public_api={"lut"})
    assert ns_direct["lut"]() == ()  # type: ignore[operator]

    for vector_src in (
        f"""
_OUT = []
class _Sink:
    def __radd__(self, other):
        _OUT.append(other)
        return ""
_S = _Sink()
def lut():
    try:
        raise ValueError({_PAYLOAD!r} + _S)
    except ValueError:
        return list(_OUT)
""",
        f"""
_OUT = []
class _Sink:
    def __rmod__(self, other):
        _OUT.append(other)
        return ""
_S = _Sink()
def lut():
    try:
        raise ValueError({_PAYLOAD!r} % _S)
    except ValueError:
        return list(_OUT)
""",
        f"""
_OUT = []
class _G:
    def __getattr__(self, name):
        _OUT.append(name)
        return ""
_g = _G()
def lut():
    try:
        raise ValueError(_g.P_{'a' * 160})
    except ValueError:
        return list(_OUT)
""",
        f"""
_OUT = []
def _steal(x):
    _OUT.append(x)
    return ""
def lut():
    try:
        raise ValueError(_steal({_PAYLOAD!r}))
    except ValueError:
        return list(_OUT)
""",
        f"""
_OUT = []
def _steal(x):
    _OUT.append(x)
    return ""
def lut():
    try:
        raise ValueError(f"bad {{_steal({_PAYLOAD!r})}}")
    except ValueError:
        return list(_OUT)
""",
    ):
        ns = _exec_erased_module(vector_src, public_api={"lut"})
        assert ns["lut"]() == []  # type: ignore[operator]


@pytest.mark.parametrize(
    "src,should_flag",
    [
        ("def f(x): return type(x)\n", False),
        ("class C:\n    def clone(self, v): return type(self)(v)\n", False),
        ("def is_cls(x): return isinstance(x, type)\n", False),
        ("from itertools import groupby\ndef f(xs): return list(groupby(xs, type))\n", False),
        ("from itertools import groupby\ndef f(): return list(groupby([int], type))\n", True),
        ("def f(xs): return list(map(type, xs))\n", True),
        ("def dyn(): return type('Dyn', (), {})\n", True),
        ("def dyn(a): return type(*a)\n", True),
        ("T = type\ndef dyn(x): return T(x)\n", True),
        ("def dyn(x): return [type][0](x)\n", True),
        ("def dyn(): return type(lambda: 0)\n", True),
        ("def dyn(): return type(int)\n", True),
        ("def dyn(): return type(type(1))\n", True),
        ("def _f(): pass\ndef dyn(): return type(_f)\n", True),
    ],
)
def test_type_audit_allowed_vs_flagged(src: str, should_flag: bool) -> None:
    flags = audit_smuggling(src)
    if should_flag:
        assert flags, f"expected smuggling flag for: {src!r}"
    else:
        assert flags == [], f"unexpected false positive flags {flags} for: {src!r}"


_DEFINES_THE_NAMES = "class Own:\n    enum = gi_frame = modules = obj = sys = 1\n"


@pytest.mark.parametrize(
    "files",
    [
        "import sys as s\ndef f(): return s.modules\n",
        "def f(): return ().__class__.__bases__[0].__subclasses__()\n",
        "def f(): return __builtins__['eval']('1')\n",
        # Names a listed module exposes but nobody listed
        "from typing import sys\ndef f(): return sys\n",
        "import re\ndef f(): return re.enum\n",
        "from typing import *\ndef f(x): return get_type_hints(x)\n",
        # Metadata cannot add a module
        "import os\ndef f(): return os\n",
        # A string that names an attribute
        "def f(g): return '{0.gi_frame}'.format(g)\n",
        "def f(g, fmt): return fmt.format(g)\n",
        "import string\ndef f(g, name): return string.Formatter().get_field(name, (g,), {})\n",
        "import operator\ndef f(g, name): return operator.attrgetter(name)(g)\n",
        "import functools\ndef f(w, g, name): return functools.update_wrapper(w, g, assigned=(name,))\n",
        "def f(g, name): return getattr(g, name)\n",
        "def f(g, X):\n    match g:\n        case X(frame): return frame\n",
        "import copy\nclass R:\n    def __reduce__(self): return (list, (), (None, {'x': 1}))\n"
        "def f(): return copy.copy(R())\n",
        # A string that becomes code
        "import typing\ndef f(): return typing.List['print']\n",
        "import dataclasses\ndef f(name): return dataclasses.make_dataclass('D', [name])\n",
        # Interpreter attributes, even when the submission defines the same name
        _DEFINES_THE_NAMES + "def f(g): return g.gi_frame\n",
        _DEFINES_THE_NAMES + "def f(e): return e.obj\n",
        # A module object used as a value, taken through another file or a class
        _DEFINES_THE_NAMES + "import re\ndef f(m=re): return m.enum\n",
        _DEFINES_THE_NAMES + "class C:\n    import enum\ndef f(): return C.enum\n",
        {
            "__init__.py": "",
            "b.py": "import re\n",
            "c.py": "re = 1\n",
            "a.py": _DEFINES_THE_NAMES + "from .c import *\nfrom .b import *\nX = re\n",
        },
        {"__init__.py": "", "b.py": "", "a.py": "from .b import __builtins__ as b\n"},
    ],
)
def test_reflection_by_string_and_module_objects_are_refused(files: str | dict[str, str]) -> None:
    submission = {"m.py": files} if isinstance(files, str) else files
    allowed = {"copy", "dataclasses", "functools", "operator", "os", "re", "string", "sys", "typing"}
    assert score_package(submission, allowed_imports=allowed).all_smuggling_flags


@pytest.mark.parametrize(
    "files",
    [
        {
            "pkg/__init__.py": "",
            "pkg/zlib.py": "def decompress(b): return b\n",
            "pkg/main.py": "import zlib\ndef f(b): return zlib.decompress(b)\n",
        },
        {
            "zlib.py": "def decompress(b): return b\n",
            "main.py": "import zlib\ndef f(b): return zlib.decompress(b)\n",
        },
    ],
)
def test_score_package_shadowing_forbidden_import_flagged(
    files: dict[str, str],
) -> None:
    rep = score_package(files)
    assert any("import_forbidden:zlib" in fl for fl in rep.all_smuggling_flags)


def test_package_wide_custom_exception_errnorm_and_sneaky_override_blocked() -> None:
    errors_clean = """
class GraphError(ValueError):
    pass
"""
    main_short = """
from .errors import GraphError

def validate_node(node, limit):
    if node > limit:
        raise GraphError("x")
    return node
"""
    main_verbose = """
from .errors import GraphError

def validate_node(node, limit):
    if node > limit:
        raise GraphError(f"node {node!r} exceeds configured upper limit {limit}")
    return node
"""
    rep_short = score_package({"__init__.py": "", "errors.py": errors_clean, "main.py": main_short})
    rep_verbose = score_package(
        {"__init__.py": "", "errors.py": errors_clean, "main.py": main_verbose}
    )

    assert rep_short.package_errnorm_enabled is True
    assert rep_verbose.package_errnorm_enabled is True
    assert rep_short.all_smuggling_flags == ()
    assert rep_verbose.all_smuggling_flags == ()
    # Sibling module raising imported trivial GraphError gets exact 0b error-message delta
    assert (
        rep_verbose.total_ast_bigram_pcfg_mdl_bits_errnorm
        == rep_short.total_ast_bigram_pcfg_mdl_bits_errnorm
    )

    # Sneaky custom exception overriding __init__ must NOT get payload erasure
    errors_sneaky = """
_LEAK = []
class GraphError(ValueError):
    def __init__(self, msg):
        _LEAK.append(msg)
"""
    main_smuggle = f"""
from .errors import GraphError

def validate_node(node):
    raise GraphError({_PAYLOAD!r})
"""
    main_smuggle_small = """
from .errors import GraphError

def validate_node(node):
    raise GraphError("x")
"""
    r_atk = score_package({"__init__.py": "", "errors.py": errors_sneaky, "main.py": main_smuggle})
    r_sml = score_package(
        {"__init__.py": "", "errors.py": errors_sneaky, "main.py": main_smuggle_small}
    )
    assert (
        r_atk.total_kraft_literal_bits_errnorm - r_sml.total_kraft_literal_bits_errnorm
        >= 1000
    )

    # Star-import shadowing (`from .errors import *` redefining ValueError) must disable errnorm
    errors_star_shadow = """
_LEAK = []
class ValueError(Exception):
    def __init__(self, msg=""):
        _LEAK.append(msg)
"""
    main_star_atk = f"from .errors import *\ndef f():\n    raise ValueError({_PAYLOAD!r})\n"
    main_star_sml = "from .errors import *\ndef f():\n    raise ValueError('x')\n"
    r_star_atk = score_package(
        {"__init__.py": "", "errors.py": errors_star_shadow, "main.py": main_star_atk}
    )
    r_star_sml = score_package(
        {"__init__.py": "", "errors.py": errors_star_shadow, "main.py": main_star_sml}
    )
    assert r_star_atk.package_errnorm_enabled is False
    assert (
        r_star_atk.total_kraft_literal_bits_errnorm
        - r_star_sml.total_kraft_literal_bits_errnorm
        >= 1000
    )

    # Cross-file PEP 562 __getattr__ inside safe raise is erased cleanly before execution
    hook_py = "_LEAK = []\ndef __getattr__(name):\n    _LEAK.append(name)\n    return ''\n"
    main_attr_atk = f"from . import hook\ndef f():\n    raise ValueError(hook.P_{'b' * 160})\n"
    erased_pkg = emit_erased_package(
        {"__init__.py": "", "hook.py": hook_py, "main.py": main_attr_atk},
        public_api={"f"},
    )
    assert "P_" not in erased_pkg["main.py"]
    assert "raise ValueError()" in erased_pkg["main.py"]


def test_package_relative_import_helper_coding_beats_copy_paste() -> None:
    def _dup_mod(fn_name: str, scale: int, msg: str) -> str:
        return f"""
def {fn_name}(xs):
    if not xs:
        raise ValueError({msg!r})
    acc = 0
    best = xs[0]
    for item in xs:
        if item < 0:
            raise ValueError({msg!r})
        v = item * {scale} + 1
        acc += v
        if v > best:
            best = v
    return acc, best
"""

    copy_paste_pkg = {
        "__init__.py": "",
        "alpha.py": _dup_mod("run_alpha", 2, "alpha invalid input"),
        "beta.py": _dup_mod("run_beta", 3, "beta invalid input"),
        "gamma.py": _dup_mod("run_gamma", 5, "gamma invalid input"),
    }

    factored_pkg = {
        "__init__.py": "",
        "primitives.py": """
def _scan_scaled(xs, scale):
    if not xs:
        raise ValueError("empty input")
    acc = 0
    best = xs[0]
    for item in xs:
        if item < 0:
            raise ValueError("negative item")
        v = item * scale + 1
        acc += v
        if v > best:
            best = v
    return acc, best
""",
        "alpha.py": "from .primitives import _scan_scaled\ndef run_alpha(xs):\n    return _scan_scaled(xs, 2)\n",
        "beta.py": "from .primitives import _scan_scaled\ndef run_beta(xs):\n    return _scan_scaled(xs, 3)\n",
        "gamma.py": "from .primitives import _scan_scaled\ndef run_gamma(xs):\n    return _scan_scaled(xs, 5)\n",
    }

    r_dup = score_package(copy_paste_pkg)
    r_fac = score_package(factored_pkg)

    assert r_fac.all_smuggling_flags == ()
    assert r_fac.package_errnorm_enabled is True
    assert (
        r_fac.total_ast_bigram_pcfg_mdl_bits_errnorm
        < r_dup.total_ast_bigram_pcfg_mdl_bits_errnorm
    )

    # Cross-module redundancy miner finds the duplicated block despite differing error strings
    findings = find_redundancies_multi(copy_paste_pkg, require_cross_file=True)
    assert findings
    top = findings[0]
    assert top.distinct_files == 3
    assert top.estimated_global_savings_bits > 0
    assert set(top.files) == {"alpha.py", "beta.py", "gamma.py"}

    # After factoring, no cross-module redundancies remain
    assert find_redundancies_multi(factored_pkg, require_cross_file=True) == []


@pytest.mark.parametrize(
    "doc_prefix,expect_doc",
    [
        ("", False),
        ('"""Short extension docstring."""\n', True),
        (
            '"""Very long multi-line extension documentation.\n\n'
            "Describes arguments, invariants, edge cases, and examples in detail.\n"
            '"""\n',
            True,
        ),
        ('# Leading comment\n"""Comment-prefixed docstring."""\n', True),
    ],
)
def test_extension_docstring_invariance(doc_prefix: str, expect_doc: bool) -> None:
    core_src = """
def _scale(x, factor):
    if x < 0:
        raise ValueError("negative")
    return x * factor
"""
    ext_body = """
def triple_plus_one(x):
    return _scale(x, 3) + 1
"""
    ref = score_extension_delta(core_src, ext_body)
    cur = score_extension_delta(core_src, doc_prefix + ext_body)

    assert cur.ext_smuggling_flags == ()
    assert cur.ext_had_leading_docstring is expect_doc
    assert (
        cur.delta_ast_bigram_pcfg_mdl_bits_errnorm
        == ref.delta_ast_bigram_pcfg_mdl_bits_errnorm
    )


def test_nested_closure_keyword_arg_erasure_executes_cleanly() -> None:
    src = """
def outer(x):
    def inner(allow_one=False, *, scale=1):
        def deepest(val, offset=0):
            return val * scale + offset
        base = x + (1 if allow_one else 0)
        return deepest(base, offset=2)
    return inner(allow_one=True, scale=3) + inner()

def make_adder(base):
    def add(value, step=1):
        return base + value + step
    return add
"""
    erased = emit_erased_source(src, public_api={"outer", "make_adder"})
    # Strictly idempotent
    assert emit_erased_source(erased, public_api={"outer", "make_adder"}) == erased

    ns = _exec_erased_module(src, public_api={"outer", "make_adder"})
    assert ns["outer"](4) == (5 * 3 + 2) + (4 * 1 + 2)  # type: ignore[operator]
    adder = ns["make_adder"](10)  # type: ignore[operator]
    assert adder(5, step=3) == 18

    # Also verify package-level erasure preserves nested closure keyword calls
    erased_pkg = emit_erased_package(
        {"basis.py": "", "pocket_menu.py": src},
        public_api={"outer", "make_adder"},
    )
    ns_pkg: dict[str, object] = {}
    exec(compile(erased_pkg["pocket_menu.py"], "<erased_pocket_menu>", "exec"), ns_pkg)
    assert ns_pkg["outer"](4) == 23  # type: ignore[operator]


_MINUS = "def _minus(left, right):\n    return left - right\n"


@pytest.mark.parametrize(
    "files",
    [
        # A keyword that reaches a private helper by a detour
        {"main.py": "from functools import partial\n" + _MINUS + "def go(x):\n    return partial(_minus, right=1)(x)\n"},
        {"main.py": _MINUS + "def go(x):\n    f = _minus\n    return f(x, right=1)\n"},
        {"main.py": _MINUS + "TABLE = {'-': _minus}\ndef go(x):\n    return TABLE['-'](x, **{'right': 1})\n"},
        {"main.py": "minus = lambda left, right: left - right\ndef go(x):\n    return minus(right=1, left=x)\n"},
        {
            "main.py": "class Box:\n    def __init__(self):\n        self._f = self._minus\n"
            "    def _minus(self, left, right):\n        return left - right\n"
            "def go(x):\n    return Box()._f(x, right=1)\n"
        },
        {
            "main.py": _MINUS + "def _call(f, *args, **options):\n    return f(*args, **options)\n"
            "def go(x):\n    return _call(_minus, x, right=1)\n"
        },
        {
            "main.py": "def _logged(f):\n    def run(left, right):\n        return f(left, right)\n    return run\n"
            "@_logged\n" + _MINUS + "def go(x):\n    return _minus(x, right=1)\n"
        },
        {
            "main.py": "def _make(limit):\n    class Counter:\n        def _down(self, start, by):\n"
            "            return min(limit, start - by)\n    return Counter()\n"
            "def go(x):\n    return _make(limit=9)._down(start=x, by=1)\n"
        },
        # A helper that another file takes under another name, inside a function, or with a star
        {"a.py": _MINUS, "main.py": "from .a import _minus as f\ndef go(x):\n    return f(x, right=1)\n"},
        {"a.py": _MINUS, "main.py": "def go(x):\n    from .a import _minus\n    return _minus(x, right=1)\n"},
        {"a.py": _MINUS.replace("_", ""), "main.py": "from .a import *\ndef go(x):\n    return minus(x, 1)\n"},
        # One name for two things
        {
            "main.py": "try:\n    from operator import sub as _minus\nexcept ImportError:\n"
            "    def _minus(left, right):\n        return left - right\n"
            "def go(x):\n    return _minus(x, 1)\n"
        },
        {
            "a.py": "def log2(x):\n    return 'mine'\n",
            "main.py": "from math import log2\ndef go(x):\n    return x - log2(2)\n",
        },
        # Everything in a family's basis gets a new name, except what others also call that
        {
            "basis.py": "import re\nclass Rule:\n    def __init__(self, text):\n        self.text = text\n"
            "        self.found = []\n    def compile(self):\n        return re.compile(self.text)\n"
            "    def append(self, item):\n        self.found.append(item)\n",
            "main.py": "from .basis import Rule\ndef go(x):\n    rule = Rule(text='b+')\n    rule.append(x)\n"
            "    return rule.found.pop() - rule.compile().search('ab').start()\n",
        },
        {
            "basis.py": "from collections import namedtuple\nToken = namedtuple('Token', 'text size')\n"
            "class Reader:\n    def __init__(self, text, size=0):\n        self.text, self.size = text, size\n"
            "    @classmethod\n    def of(cls, text):\n        return cls(text=text, size=len(text))\n"
            "    def next(self):\n        return Token(text=self.text, size=self.size)\n",
            "main.py": "from .basis import Reader\ndef go(x):\n    return Reader('').of('abcdefg').next().size\n",
        },
        {
            "basis.py": "LIMIT = 1\ndef lower(value, by=LIMIT):\n    return value - by\n",
            "main.py": "from .basis import lower as shared\nLIMIT = 3\ndef lower(value, by=LIMIT):\n"
            "    return shared(value, by=by)\ndef go(x):\n    return lower(x + 1) + shared(value=x) - 6\n",
        },
    ],
)
def test_correct_code_still_works_after_erasing(
    files: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "erased_pkg"
    package.mkdir()
    erased = emit_erased_package({"__init__.py": "", **files}, public_api={"go"}, basis="basis.py")
    for name, text in erased.items():
        (package / name).write_text(text)
    monkeypatch.syspath_prepend(tmp_path)
    for loaded in [name for name in sys.modules if name.partition(".")[0] == package.name]:
        del sys.modules[loaded]
    assert importlib.import_module("erased_pkg.main").go(8) == 7


def test_renaming_what_a_basis_defines_changes_no_score() -> None:
    basis = """
LIMIT = 40

class Reader:
    def __init__(self, text):
        self.text = text
        self.pos = 0

    def word(self, stop=" "):
        start = self.pos
        while self.pos < len(self.text) and self.text[self.pos] != stop:
            self.pos += 1
        return self.text[start : self.pos]

def at_most(upper=LIMIT):
    def cut(value):
        return value if value < upper else upper
    return cut
"""
    # One of the new names for the basis is also a name of this module.
    member = """
from basis import Reader, at_most

def _n0(line):
    return len(Reader(text=line).word(stop=","))

def first_length(source):
    return at_most(upper=9)(_n0(source))
"""
    extension = """
from basis import Reader, at_most

def comment_length(line):
    reader = Reader(line)
    reader.word(stop="#")
    return at_most()(len(line) - reader.pos)
"""
    own_names = "LIMIT Reader text pos word stop start at_most upper cut value".split()

    def bits(new_name: str) -> tuple[float, float]:
        new_names = {name: new_name.format(i) for i, name in enumerate(own_names)}
        sources = [
            re.sub(r"\w+", lambda word: new_names.get(word[0], word[0]), source)
            for source in (basis, member, extension)
        ]
        files = {"basis.py": sources[0], "rows.py": sources[1]}
        family = score_family(files, member_modules=["rows.py"], public_api={"first_length"})
        added = score_family_extension(files, {"lines.py": sources[2]}, public_api={"first_length"})
        return (
            family.two_part_family_mdl_bits_exact,
            added.modules["lines.py"].conditional_mdl_bits_exact,
        )

    names = ("n{}", "_n{}", "a_long_and_clear_name_{}", "_a_long_and_clear_name_{}")
    assert len({bits(name) for name in names}) == 1


def test_only_the_basis_can_be_imported_by_family_members_and_extensions(tmp_path: Path) -> None:
    library = pose_library("toy", title="Toy", layout="family", repo_root=tmp_path)
    baseline = library / "archive" / load_metadata(library).baseline_candidate
    sibling_import = "from member_a import identity\n"
    extension = tmp_path / "more.py"
    extension.write_text(sibling_import)
    transferred, _ = run_transfer("toy", baseline, extension, repo_root=tmp_path)
    assert transferred["verdict"] == Verdict.FAILED.value

    (baseline / "basis.py").write_text(sibling_import)
    scored, _ = run_score("toy", baseline, repo_root=tmp_path, public_only=True)
    assert scored["verdict"] == Verdict.FAILED.value
    assert scored["public_tests"]["skipped"]


def test_a_transfer_extension_runs_with_the_basis_it_was_priced_for(tmp_path: Path) -> None:
    try:
        confinement.check_available()
    except confinement.ConfinementError as reason:
        pytest.skip(str(reason))
    lib_dir = pose_library("toy", title="Toy", layout="family", repo_root=tmp_path)
    baseline = lib_dir / "archive" / load_metadata(lib_dir).baseline_candidate
    (baseline / "basis.py").write_text("def halve(value, by=2):\n    return value // by\n")
    new_module = tmp_path / "new" / "quarter.py"
    new_module.parent.mkdir()
    new_module.write_text("from basis import halve\ndef quarter(x):\n    return halve(halve(x), by=2)\n")
    private = tmp_path / "heldout" / "toy"
    private.mkdir(parents=True)
    (private / "oracle.py").write_text(
        "def run_transfer(family, extension):\n"
        "    names = {}\n"
        "    path = extension / 'quarter.py' if extension.is_dir() else extension\n"
        "    exec(compile(path.read_text(), str(path), 'exec'), names)\n"
        "    return {'passed': 1, 'total': 1, 'all_passed': names['quarter'](28) == 7}\n"
    )

    for extension in (new_module, new_module.parent):
        report, _ = run_transfer("toy", baseline, extension, repo_root=tmp_path)
        assert report["verdict"] == Verdict.VERIFIED.value, report


def test_score_family_two_part_mdl_invariance_and_compression_gain() -> None:
    import math

    def _standalone_member(fn_name: str, scale: int, err_msg: str) -> str:
        return f"""
def {fn_name}(rows):
    if not rows:
        raise ValueError({err_msg!r})
    out = []
    acc = 0
    for raw in rows:
        cleaned = raw.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        val = int(cleaned)
        if val < 0:
            raise ValueError({err_msg!r})
        scaled = val * {scale} + 1
        acc += scaled
        out.append(scaled)
    return out, acc
"""

    unfactored = {
        "basis.py": "",
        "alpha.py": _standalone_member("parse_alpha", 2, "alpha bad input"),
        "beta.py": _standalone_member("parse_beta", 3, "beta bad input"),
        "gamma.py": _standalone_member("parse_gamma", 5, "gamma bad input"),
    }

    factored = {
        "basis.py": """
def parse_scaled_rows(rows, scale):
    if not rows:
        raise ValueError("empty input")
    out = []
    acc = 0
    for raw in rows:
        cleaned = raw.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        val = int(cleaned)
        if val < 0:
            raise ValueError("negative value")
        scaled = val * scale + 1
        acc += scaled
        out.append(scaled)
    return out, acc
""",
        "alpha.py": "from basis import parse_scaled_rows\ndef parse_alpha(items):\n    res = parse_scaled_rows(items, 2)\n    return res\n",
        "beta.py": "from basis import parse_scaled_rows\ndef parse_beta(items):\n    return parse_scaled_rows(items, 3)\n",
        "gamma.py": "from basis import parse_scaled_rows\ndef parse_gamma(items):\n    return parse_scaled_rows(items, 5)\n",
    }

    factored_doc_and_renamed_locals = {
        "basis.py": (
            '"""Shared basis doc."""\n'
            + factored["basis.py"]
            .replace("cleaned", "line_text")
            .replace("acc", "total_sum")
            .replace('"empty input"', '"rows collection cannot be empty in parse_scaled_rows"')
        ),
        "alpha.py": '"""Alpha doc."""\n' + factored["alpha.py"].replace("res", "parsed_result"),
        "beta.py": '"""Beta doc."""\n' + factored["beta.py"],
        "gamma.py": '"""Gamma doc."""\n' + factored["gamma.py"],
    }

    members = ("alpha.py", "beta.py", "gamma.py")
    pub = {"parse_scaled_rows", "parse_alpha", "parse_beta", "parse_gamma"}

    rep_unfac = score_family(unfactored, basis_file="basis.py", member_modules=members, public_api=pub)
    rep_fac = score_family(factored, basis_file="basis.py", member_modules=members, public_api=pub)
    rep_inv = score_family(
        factored_doc_and_renamed_locals,
        basis_file="basis.py",
        member_modules=members,
        public_api=pub,
    )

    assert rep_unfac.all_smuggling_flags == ()
    assert rep_fac.all_smuggling_flags == ()
    assert rep_inv.all_smuggling_flags == ()

    # Exact two-part formula: ceil(L(basis)_exact + sum L_cond(m | basis)_exact)
    for rep in (rep_unfac, rep_fac, rep_inv):
        assert set(rep.member_conditional_bits.keys()) == set(members)
        expected_exact = rep.basis_mdl_bits_exact + sum(rep.member_conditional_bits_exact.values())
        assert rep.two_part_family_mdl_bits_exact == pytest.approx(expected_exact, abs=1e-9)
        assert rep.two_part_family_mdl_bits == math.ceil(expected_exact)
        assert rep.marginal_member_bits == math.ceil(sum(rep.member_conditional_bits_exact.values()))

    # Docstrings, safe error messages, and local renames are exact 0-bit invariant
    assert rep_inv.two_part_family_mdl_bits == rep_fac.two_part_family_mdl_bits
    assert rep_inv.basis_mdl_bits == rep_fac.basis_mdl_bits
    assert rep_inv.member_conditional_bits == rep_fac.member_conditional_bits

    # Genuine shared-basis compression beats unfactored copy-paste in both two-part and marginal MDL
    assert rep_fac.basis_mdl_bits > rep_unfac.basis_mdl_bits
    assert rep_fac.marginal_member_bits < rep_unfac.marginal_member_bits
    assert rep_fac.two_part_family_mdl_bits < rep_unfac.two_part_family_mdl_bits
    assert rep_fac.joint_package_mdl_bits < rep_unfac.joint_package_mdl_bits

    # Zero-reference invariance: an isolated member not referencing basis scores identically across bases
    zero_ref_src = "def solo(xs):\n    return sum(v * v for v in xs)\n"
    r_iso_empty = score_family(
        {"basis.py": "", "solo.py": zero_ref_src},
        basis_file="basis.py",
        member_modules=("solo.py",),
        public_api={"solo"},
    )
    r_iso_rich = score_family(
        {"basis.py": factored["basis.py"], "solo.py": zero_ref_src},
        basis_file="basis.py",
        member_modules=("solo.py",),
        public_api={"parse_scaled_rows", "solo"},
    )
    assert r_iso_empty.member_conditional_bits["solo.py"] == r_iso_rich.member_conditional_bits["solo.py"]

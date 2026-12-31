"""Hardened v2 Kraft-verified 18-context tree-bigram AST-PCFG MDL scorer, exact erased
canonical source emitter, frozen-base conditional extension scorer, anti-smuggling lint,
cross-module structural redundancy miner, and leave-one-out helper ablation analyzer.

Stdlib-only (Python 3.10+). Implements Opus 5.6 + Astra 6.3 v2 guarantees:
1. **Run what you score (`emit_erased_source` / `emit_erased_package`):**
   - Strips all module, class, and function docstrings (empty body -> `pass`).
   - Strips all type annotations (`arg.annotation`, `fn.returns`, `AnnAssign` -> `Assign` or
     removed when `value is None`, closing `aux: table.extend("ZZZ")`).
   - Normalizes safe `raise <Exc>(...)` / `raise <Exc>` to `raise <Exc>()` directly in the
     emitted executable AST (so error wording and side effects inside safe raises never execute
     and never cause `%`-formatting crashes or package-wide errnorm cliffs).
   - Deterministically alpha-renames package-defined private names (`_foo` -> `_p_i`,
     `__mangled` -> `__p_i`), non-public top-level helpers (when `public_api` is given),
     private-function parameters (updating direct keyword call sites consistently, and leaving
     alone those that a keyword can reach by a detour, such as `partial(_g, beta=1)`), and all
     locals/comprehension targets/lambdas/`posonlyargs`/`*args`/`**kwargs`.
2. **Charge everything you cannot erase (complete raw-field encoding):**
   - Charges every non-erased raw AST field (`MatchClass.kwd_attrs`, `MatchSingleton.value`,
     `FormattedValue.conversion`, `comprehension.is_async`, `ImportFrom.level`, `Global.names`,
     `Nonlocal.names`, `ExceptHandler.name`, `MatchAs.name`, `MatchStar.name`,
     `MatchMapping.rest`, `alias.name`/`asname`, `FunctionDef.name`, `ClassDef.name`,
     preserved public `arg.arg`, nullable AST list elements in `Dict.keys`/`kw_defaults`,
     and Python 3.12+ `TypeVar`/`ParamSpec`/`TypeVarTuple`/`TypeAlias`).
   - Flat canonical pricing for package-defined private names (`_foo`): exact 0-bit delta
     under private attribute/method/helper renaming.
   - Single unified symbol table per package + exact `math.log2` bit accumulation rounded once
     at the end (no `ceil(log2)` cliffs, no multi-file duplicate-table penalty).
   - The same score on every Python from 3.10 up: builtins and syntax come from the written-out
     lists in `kolmolib.python313`.
3. **Frozen-base conditional extension code (`score_extension_conditional`):**
   - Freezes the base package's public/exported symbol dictionary without re-pricing the base.
   - Scores only `ext_src` (leading docstring & annotations erased) referencing the frozen base
     dictionary plus an escape code for new local symbols.
   - Exact zero-reference invariance: an extension referencing zero base symbols scores the
     exact same bits against any base package.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
import copy
import heapq
import io
import math
import struct
import tokenize
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from typing import Any, TypeGuard

from kolmolib.audit import (
    LISTED_NAMES,
    audit_files,
    audit_smuggling,
    is_dunder_name,
    is_private_name,
    path_to_mod_key,
    resolve_relative_import,
)
from kolmolib.python313 import (
    BUILTIN_NAMES,
    NODE_FIELDS,
    VALUE_ATTRIBUTES,
    iter_fields,
    parse_source,
    write_source,
)

SIGNIFICANT_TOKENS = frozenset({tokenize.NAME, tokenize.OP, tokenize.NUMBER, tokenize.STRING})

# Python 3.10 compatibility: ast.TryStar was introduced in Python 3.11.
_TRY_STAR_CLS: type[ast.AST] | None = getattr(ast, "TryStar", None)
_TRY_TYPES: tuple[type[ast.AST], ...] = (
    (ast.Try, _TRY_STAR_CLS) if _TRY_STAR_CLS is not None else (ast.Try,)
)

_TYPE_PARAM_TYPES: tuple[type[ast.AST], ...] = tuple(
    cls
    for cls in (
        getattr(ast, "TypeVar", None),
        getattr(ast, "ParamSpec", None),
        getattr(ast, "TypeVarTuple", None),
    )
    if cls is not None
)
_TYPE_ALIAS_CLS: type[ast.AST] | None = getattr(ast, "TypeAlias", None)

BUILTIN_NAME_SET: frozenset[str] = frozenset(BUILTIN_NAMES)
BUILTIN_INDEX_BITS: int = math.ceil(math.log2(len(BUILTIN_NAMES)))
BUILTIN_INDEX_BITS_EXACT: float = math.log2(len(BUILTIN_NAMES))

# Strictly diagnostic builtin exceptions whose 0-arg constructor `Exc()` is valid and carries
# no semantic non-message payload (excludes StopIteration, StopAsyncIteration, SystemExit,
# GeneratorExit, ExceptionGroup, BaseExceptionGroup, Unicode*Error, etc.).
ERASABLE_BUILTIN_EXCEPTIONS: frozenset[str] = frozenset({
    "Exception",
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "BufferError",
    "EOFError",
    "FloatingPointError",
    "IndexError",
    "KeyError",
    "LookupError",
    "MemoryError",
    "NameError",
    "NotImplementedError",
    "OverflowError",
    "RecursionError",
    "ReferenceError",
    "RuntimeError",
    "TypeError",
    "UnboundLocalError",
    "ValueError",
    "ZeroDivisionError",
})

# Prefix-free name category code (exact Kraft sum = 1/2 + 1/4 + 1/8 + 1/16 + 1/16 = 1)
NAME_CATEGORY_CODEWORDS: dict[str, str] = {
    "local": "0",
    "external": "10",
    "builtin": "110",
    "helper": "1110",
    "private": "1111",
}
NAME_CATEGORY_BITS: dict[str, int] = {k: len(v) for k, v in NAME_CATEGORY_CODEWORDS.items()}

# Prefix-free attribute category code (exact Kraft sum = 1/2 + 1/4 + 1/4 = 1)
ATTR_CATEGORY_CODEWORDS: dict[str, str] = {
    "private": "0",
    "pkg_internal": "10",
    "external": "11",
}
ATTR_CATEGORY_BITS: dict[str, int] = {k: len(v) for k, v in ATTR_CATEGORY_CODEWORDS.items()}

# Prefix-free conditional extension name category code (exact Kraft sum = 1)
EXT_COND_CATEGORY_CODEWORDS: dict[str, str] = {
    "local": "0",
    "builtin": "10",
    "frozen_base": "111",
    "ext_private": "1100",
    "ext_new": "1101",
}
EXT_COND_CATEGORY_BITS: dict[str, int] = {k: len(v) for k, v in EXT_COND_CATEGORY_CODEWORDS.items()}

# Prefix-free literal type tags (exact Kraft sum = 1)
LITERAL_TYPE_CODEWORDS: dict[str, str] = {
    "int": "0",
    "str": "10",
    "float": "110",
    "singleton": "1110",
    "bytes": "11110",
    "complex": "11111",
}
LITERAL_TYPE_BITS: dict[str, int] = {k: len(v) for k, v in LITERAL_TYPE_CODEWORDS.items()}

# Exact rational probability tables for raw scalar AST fields (each sums to Fraction(1, 1))
FORMATTED_VALUE_CONVERSION_PROBS: dict[int, Fraction] = {
    -1: Fraction(1, 2),   # no conversion -> 1.0 bit
    115: Fraction(1, 4),  # !s -> 2.0 bits
    114: Fraction(1, 8),  # !r -> 3.0 bits
    97: Fraction(1, 8),   # !a -> 3.0 bits
}
FORMATTED_VALUE_CONVERSION_BITS: dict[int, float] = {
    k: -math.log2(float(p)) for k, p in FORMATTED_VALUE_CONVERSION_PROBS.items()
}

MATCH_SINGLETON_PROBS: dict[Any, Fraction] = {
    None: Fraction(1, 2),   # 1.0 bit
    True: Fraction(3, 8),   # ~1.4150 bits
    False: Fraction(1, 8),  # 3.0 bits
}
MATCH_SINGLETON_BITS: dict[Any, float] = {
    k: -math.log2(float(p)) for k, p in MATCH_SINGLETON_PROBS.items()
}

COMPREHENSION_IS_ASYNC_PROBS: dict[int, Fraction] = {
    0: Fraction(15, 16),  # sync -> ~0.0931 bits
    1: Fraction(1, 16),   # async -> 4.0 bits
}
COMPREHENSION_IS_ASYNC_BITS: dict[int, float] = {
    k: -math.log2(float(p)) for k, p in COMPREHENSION_IS_ASYNC_PROBS.items()
}

# Exact distinguishable special float table (11 entries -> 4-bit index, 2^4 = 16 >= 11).
SPECIAL_FINITE_FLOATS: tuple[float, ...] = (0.0, -0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5)
SPECIAL_FLOAT_LABELS: tuple[str, ...] = (
    "+0.0", "-0.0", "1.0", "-1.0", "2.0", "-2.0", "0.5", "-0.5", "+inf", "-inf", "nan",
)
SPECIAL_FLOAT_INDEX_BITS: int = math.ceil(math.log2(len(SPECIAL_FLOAT_LABELS)))  # 4 bits

# Syntactic/erased AST fields always canonicalized to None/[] and never carrying payload in erased ASTs
_ERASED_SYNTAX_FIELDS: frozenset[str] = frozenset({
    "type_comment",
    "type_ignores",
    "kind",
    "annotation",
    "returns",
    "simple",
})

# Non-AST raw fields explicitly encoded by the scorer (verified against all ast.AST._fields)
_ENCODED_RAW_FIELDS: frozenset[tuple[str, str]] = frozenset({
    ("Name", "id"),
    ("Attribute", "attr"),
    ("Constant", "value"),
    ("FunctionDef", "name"),
    ("AsyncFunctionDef", "name"),
    ("ClassDef", "name"),
    ("arg", "arg"),
    ("keyword", "arg"),
    ("alias", "name"),
    ("alias", "asname"),
    ("ImportFrom", "module"),
    ("ImportFrom", "level"),
    ("ExceptHandler", "name"),
    ("Global", "names"),
    ("Nonlocal", "names"),
    ("FormattedValue", "conversion"),
    ("comprehension", "is_async"),
    ("MatchClass", "kwd_attrs"),
    ("MatchSingleton", "value"),
    ("MatchAs", "name"),
    ("MatchStar", "name"),
    ("MatchMapping", "rest"),
    ("TypeVar", "name"),
    ("ParamSpec", "name"),
    ("TypeVarTuple", "name"),
    ("TypeAlias", "name"),
    # Legacy deprecated AST aliases still present as subclasses in CPython
    ("Bytes", "s"),
    ("Str", "s"),
    ("Num", "n"),
    ("NameConstant", "value"),
    ("TypeIgnore", "lineno"),
    ("TypeIgnore", "tag"),
})

# AST list fields whose elements may legitimately be `None` (e.g., `**d` in Dict.keys, missing kw_defaults)
_NULLABLE_AST_LIST_SLOTS: frozenset[tuple[str, str]] = frozenset({
    ("Dict", "keys"),
    ("arguments", "kw_defaults"),
})


def _build_huffman_from_weights(weights: dict[str, int]) -> tuple[dict[str, str], dict[str, int]]:
    """Build deterministic canonical Huffman prefix code over every kind of Python 3.13 node."""
    heap: list[tuple[int, str, Any]] = []
    for name in NODE_FIELDS:
        w = max(1, int(weights.get(name, 1)))
        heapq.heappush(heap, (w, name, name))

    while len(heap) > 1:
        w1, k1, n1 = heapq.heappop(heap)
        w2, k2, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, min(k1, k2), (n1, n2)))

    codewords: dict[str, str] = {}

    def _assign(node: Any, prefix: str) -> None:
        if isinstance(node, str):
            codewords[node] = prefix or "0"
            return
        left, right = node
        _assign(left, prefix + "0")
        _assign(right, prefix + "1")

    _assign(heap[0][2], "")
    lengths = {k: len(v) for k, v in codewords.items()}
    return codewords, lengths


def _is_prefix_free(codewords: list[str]) -> bool:
    s = sorted(codewords)
    for a, b in zip(s, s[1:]):
        if b.startswith(a):
            return False
    return True


def _elias_gamma_nonneg(n: int) -> int:
    """Kraft-valid prefix code length for integer n >= 0 (encodes n + 1 >= 1)."""
    return 2 * (n + 1).bit_length() - 1


def _elias_delta_pos(m: int) -> int:
    """Exact-Kraft prefix code length for integer m >= 1."""
    assert m >= 1
    L = m.bit_length()
    return (2 * L.bit_length() - 1) + (L - 1)


def _zigzag_int_bits(n: int) -> int:
    """Exact-Kraft prefix code over ALL integers Z (no 0-bit small-int loophole)."""
    z = 0 if n == 0 else (2 * n - 1 if n > 0 else -2 * n)
    return _elias_delta_pos(z + 1)


# ----------------------------------------- Tree-Bigram (Parent-Slot -> Child-Type) PCFG
_BASE_CLEAN_EXPR: dict[str, int] = {
    "Name": 65536,
    "Constant": 40960,
    "Attribute": 32768,
    "Call": 32768,
    "Subscript": 16384,
    "BinOp": 16384,
    "UnaryOp": 8192,
    "Compare": 4096,
    "Tuple": 8192,
    "List": 4096,
    "Dict": 2048,
    "JoinedStr": 2048,
    "Slice": 2048,
    "GeneratorExp": 2048,
    "ListComp": 2048,
    "Set": 1024,
    "DictComp": 512,
    "SetComp": 512,
    "Lambda": 512,
    "Starred": 512,
    "Await": 256,
    "Yield": 256,
    "YieldFrom": 256,
    "BoolOp": 512,
    "IfExp": 256,
    "NamedExpr": 1,
}

_BIGRAM_CONTEXT_WEIGHTS: dict[str, dict[str, int]] = {
    "root": {
        "Module": 65536,
    },
    "stmt_body": {
        "Assign": 65536,
        "If": 65536,
        "Return": 65536,
        "Expr": 32768,
        "For": 32768,
        "AugAssign": 16384,
        "Raise": 16384,
        "FunctionDef": 16384,
        "ClassDef": 8192,
        "Try": 8192,
        "Import": 4096,
        "ImportFrom": 4096,
        "Pass": 4096,
        "Continue": 4096,
        "Break": 4096,
        "While": 4096,
        "With": 4096,
        "Assert": 2048,
        "Delete": 2048,
        "AnnAssign": 2048,
        "Global": 512,
        "Nonlocal": 512,
        "AsyncFunctionDef": 512,
        "AsyncFor": 256,
        "AsyncWith": 256,
        "Match": 256,
    },
    "if_orelse": {
        "If": 131072,
        "Return": 32768,
        "Assign": 32768,
        "Expr": 16384,
        "Raise": 16384,
        "AugAssign": 8192,
        "For": 8192,
        "Pass": 4096,
        "Break": 4096,
        "Continue": 4096,
        "Try": 2048,
        "While": 2048,
        "With": 2048,
        "Delete": 1024,
        "Assert": 1024,
    },
    "expr_stmt_value": {
        "Call": 262144,
        "Yield": 8192,
        "YieldFrom": 4096,
        "Await": 4096,
        "Constant": 1024,
        "BoolOp": 1,
        "IfExp": 1,
        "NamedExpr": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
        "Tuple": 1,
        "List": 1,
        "Subscript": 1,
    },
    "ifexp_test": {
        "Compare": 65536,
        "Name": 65536,
        "Call": 32768,
        "UnaryOp": 32768,
        "Attribute": 32768,
        "BoolOp": 16384,
        "Subscript": 16384,
        "BinOp": 8192,
        "Constant": 4096,
        "IfExp": 1,
        "NamedExpr": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
        "Lambda": 1,
    },
    "ifexp_branch": {
        "Name": 131072,
        "Constant": 131072,
        "Attribute": 65536,
        "Call": 65536,
        "Subscript": 32768,
        "BinOp": 32768,
        "UnaryOp": 16384,
        "Tuple": 16384,
        "List": 8192,
        "JoinedStr": 8192,
        "Dict": 4096,
        "Set": 2048,
        "IfExp": 1,
        "NamedExpr": 1,
        "BoolOp": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
        "Lambda": 1,
    },
    "cond_test": {
        "Compare": 131072,
        "Name": 65536,
        "Call": 65536,
        "UnaryOp": 32768,
        "BoolOp": 32768,
        "Attribute": 32768,
        "Subscript": 16384,
        "BinOp": 8192,
        "Constant": 4096,
        "NamedExpr": 1,
        "IfExp": 1,
        "ListComp": 1,
        "DictComp": 1,
        "SetComp": 1,
        "Lambda": 1,
    },
    "boolop_value": {
        "Compare": 131072,
        "Name": 65536,
        "Call": 65536,
        "UnaryOp": 32768,
        "Attribute": 32768,
        "Subscript": 16384,
        "BoolOp": 8192,
        "BinOp": 8192,
        "Constant": 4096,
        "NamedExpr": 1,
        "IfExp": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
        "Tuple": 1,
        "List": 1,
        "Dict": 1,
        "Lambda": 1,
    },
    "subscript_value": {
        "Name": 131072,
        "Attribute": 65536,
        "Subscript": 32768,
        "Call": 16384,
        "Constant": 2048,
        "BinOp": 1024,
        "ListComp": 1,
        "Tuple": 1,
        "List": 1,
        "Dict": 1,
        "IfExp": 1,
        "NamedExpr": 1,
        "BoolOp": 1,
        "GeneratorExp": 1,
    },
    "comp_elt": {
        "Name": 131072,
        "Attribute": 65536,
        "Call": 65536,
        "Subscript": 32768,
        "BinOp": 32768,
        "Tuple": 32768,
        "UnaryOp": 16384,
        "Constant": 16384,
        "JoinedStr": 8192,
        "List": 4096,
        "Dict": 2048,
        "Compare": 2048,
        "NamedExpr": 1,
        "IfExp": 1,
        "BoolOp": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
        "Lambda": 1,
    },
    "return_value": {
        "Name": 131072,
        "Constant": 65536,
        "Call": 65536,
        "BinOp": 32768,
        "Attribute": 32768,
        "Tuple": 32768,
        "Subscript": 16384,
        "UnaryOp": 16384,
        "Compare": 16384,
        "List": 8192,
        "Dict": 8192,
        "JoinedStr": 4096,
        "GeneratorExp": 4096,
        "ListComp": 4096,
        "Set": 2048,
        "DictComp": 1024,
        "SetComp": 1024,
        "Lambda": 512,
        "IfExp": 128,
        "BoolOp": 128,
        "NamedExpr": 1,
    },
    "container_elt": {
        "Name": 131072,
        "Constant": 131072,
        "Attribute": 65536,
        "Call": 65536,
        "Subscript": 32768,
        "BinOp": 32768,
        "UnaryOp": 16384,
        "Tuple": 16384,
        "List": 8192,
        "Dict": 4096,
        "JoinedStr": 4096,
        "Starred": 4096,
        "Compare": 2048,
        "NamedExpr": 1,
        "IfExp": 1,
        "BoolOp": 1,
        "ListComp": 1,
        "SetComp": 1,
        "DictComp": 1,
        "GeneratorExp": 1,
    },
    "call_arg": {
        "Name": 131072,
        "Constant": 131072,
        "Attribute": 65536,
        "Call": 65536,
        "Subscript": 32768,
        "BinOp": 32768,
        "UnaryOp": 16384,
        "Tuple": 16384,
        "List": 8192,
        "Dict": 8192,
        "GeneratorExp": 8192,
        "ListComp": 4096,
        "JoinedStr": 8192,
        "Starred": 4096,
        "Compare": 4096,
        "Lambda": 2048,
        "Set": 2048,
        "NamedExpr": 1,
        "IfExp": 1,
        "BoolOp": 1,
    },
    "general_expr": _BASE_CLEAN_EXPR,
    "ctx_slot": {
        "Load": 131072,
        "Store": 32768,
        "Del": 2048,
    },
    "op_slot": {
        "Eq": 16384, "NotEq": 8192, "Lt": 8192, "LtE": 8192, "Gt": 8192, "GtE": 8192,
        "Add": 16384, "Sub": 16384, "Mult": 16384, "Div": 8192, "FloorDiv": 8192, "Mod": 8192,
        "Pow": 4096, "BitAnd": 8192, "BitOr": 8192, "BitXor": 4096, "LShift": 8192, "RShift": 8192,
        "And": 16384, "Or": 16384, "Not": 16384, "USub": 16384, "Invert": 4096, "UAdd": 1024,
        "In": 16384, "NotIn": 8192, "Is": 16384, "IsNot": 16384, "MatMult": 512,
    },
    "struct_slot": {
        "arguments": 65536,
        "arg": 131072,
        "alias": 32768,
        "ExceptHandler": 16384,
        "withitem": 8192,
        "comprehension": 16384,
        "keyword": 32768,
        "FormattedValue": 16384,
        "Constant": 16384,
        "match_case": 2048,
    },
    "target_slot": {
        "Name": 131072,
        "Attribute": 32768,
        "Subscript": 16384,
        "Tuple": 32768,
        "List": 4096,
        "Starred": 2048,
    },
}

BIGRAM_PCFG_CODEWORDS: dict[str, dict[str, str]] = {}
BIGRAM_PCFG_BITS: dict[str, dict[str, int]] = {}
for _ctx_name, _ctx_weights in _BIGRAM_CONTEXT_WEIGHTS.items():
    _cw, _bl = _build_huffman_from_weights(_ctx_weights)
    BIGRAM_PCFG_CODEWORDS[_ctx_name] = _cw
    BIGRAM_PCFG_BITS[_ctx_name] = _bl


_NONEMPTY_STMT_LIST_SLOTS: frozenset[tuple[str, str]] = frozenset({
    ("FunctionDef", "body"),
    ("AsyncFunctionDef", "body"),
    ("ClassDef", "body"),
    ("If", "body"),
    ("For", "body"),
    ("AsyncFor", "body"),
    ("While", "body"),
    ("With", "body"),
    ("AsyncWith", "body"),
    ("Try", "body"),
    ("TryStar", "body"),
    ("ExceptHandler", "body"),
})

_NONEMPTY_TARGETS_SLOTS: frozenset[tuple[str, str]] = frozenset({
    ("Assign", "targets"),
})


def classify_parent_slot(parent_type: str, field_name: str) -> str:
    """Deterministic mapping from (parent AST class name, field name) -> bigram context class."""
    if parent_type == "<ROOT>":
        return "root"
    if field_name == "ctx":
        return "ctx_slot"
    if field_name in ("op", "ops"):
        return "op_slot"
    if field_name in (
        "args", "posonlyargs", "kwonlyargs", "vararg", "kwarg", "names", "handlers",
        "items", "generators", "keywords", "cases",
    ) and parent_type in (
        "FunctionDef", "AsyncFunctionDef", "Lambda", "arguments", "Import", "ImportFrom",
        "Try", "TryStar", "With", "AsyncWith", "ListComp", "SetComp", "DictComp", "GeneratorExp",
        "Call", "ClassDef", "Match",
    ):
        if parent_type == "Call" and field_name == "args":
            return "call_arg"
        return "struct_slot"
    if parent_type == "JoinedStr" and field_name == "values":
        return "struct_slot"
    if field_name == "orelse" and parent_type == "If":
        return "if_orelse"
    if field_name in ("body", "orelse", "finalbody") and parent_type in (
        "Module", "FunctionDef", "AsyncFunctionDef", "ClassDef", "If", "For", "AsyncFor",
        "While", "With", "AsyncWith", "Try", "TryStar", "ExceptHandler", "match_case",
    ):
        return "stmt_body"
    if parent_type == "Expr" and field_name == "value":
        return "expr_stmt_value"
    if parent_type == "IfExp":
        if field_name == "test":
            return "ifexp_test"
        return "ifexp_branch"
    if (parent_type in ("If", "While", "Assert") and field_name == "test") or (
        parent_type == "comprehension" and field_name == "ifs"
    ):
        return "cond_test"
    if parent_type == "BoolOp" and field_name == "values":
        return "boolop_value"
    if parent_type == "Subscript" and field_name == "value":
        return "subscript_value"
    if parent_type in ("ListComp", "SetComp", "GeneratorExp") and field_name == "elt":
        return "comp_elt"
    if parent_type == "DictComp" and field_name in ("key", "value"):
        return "comp_elt"
    if parent_type == "Return" and field_name == "value":
        return "return_value"
    if (parent_type in ("Tuple", "List", "Set") and field_name == "elts") or (
        parent_type == "Dict" and field_name in ("keys", "values")
    ):
        return "container_elt"
    if (parent_type == "Call" and field_name == "args") or (
        parent_type == "keyword" and field_name == "value"
    ):
        return "call_arg"
    if field_name in ("target", "targets") and parent_type in (
        "Assign", "AugAssign", "AnnAssign", "For", "AsyncFor", "comprehension", "Delete", "NamedExpr",
    ):
        return "target_slot"
    return "general_expr"


def _audit_ast_field_completeness() -> list[str]:
    """Verify every non-AST raw field of every kind of Python 3.13 node is either erased or encoded."""
    # Fields known to always hold AST nodes or lists of AST nodes (walked generically by `iter_fields`)
    ast_child_fields: frozenset[str] = frozenset({
        "target", "targets", "value", "values", "left", "right", "op", "ops", "operand",
        "comparators", "test", "body", "orelse", "finalbody", "handlers", "type", "exc", "cause",
        "msg", "func", "args", "keywords", "posonlyargs", "kwonlyargs", "vararg", "kwarg",
        "defaults", "kw_defaults", "bases", "decorator_list", "elts", "keys", "elt", "key",
        "generators", "iter", "ifs", "items", "context_expr", "optional_vars", "slice", "lower",
        "upper", "step", "ctx", "format_spec", "subject", "cases", "pattern", "patterns", "guard",
        "cls", "kwd_patterns", "type_params", "bound", "default_value", "argtypes",
    })
    unaccounted: list[str] = []
    for cname, fields in NODE_FIELDS.items():
        for fname in fields:
            if fname in _ERASED_SYNTAX_FIELDS:
                continue
            if (cname, fname) in _ENCODED_RAW_FIELDS:
                continue
            if fname in ast_child_fields:
                continue
            # Import.names / ImportFrom.names hold list[ast.alias]; Global/Nonlocal.names are in _ENCODED_RAW_FIELDS
            if cname in ("Import", "ImportFrom") and fname == "names":
                continue
            unaccounted.append(f"{cname}.{fname}")
    return sorted(unaccounted)


def verify_kraft_inequality() -> dict[str, Any]:
    """Verify exact rational Kraft's inequality (sum 2^{-l_i} <= 1), prefix-freeness, and
    complete AST field accounting across all grammar tables and raw-field sub-codes.
    """
    per_context: dict[str, dict[str, Any]] = {}
    all_ctx_ok = True
    for ctx_name, bits_map in BIGRAM_PCFG_BITS.items():
        ksum = sum(Fraction(1, 1 << b) for b in bits_map.values())
        pfree = _is_prefix_free(list(BIGRAM_PCFG_CODEWORDS[ctx_name].values()))
        ok = (ksum == Fraction(1, 1)) and pfree
        if not ok:
            all_ctx_ok = False
        per_context[ctx_name] = {
            "kraft_sum": str(ksum),
            "prefix_free": pfree,
            "min_bits": min(bits_map.values()),
            "max_bits": max(bits_map.values()),
            "ok": ok,
        }

    cat_kraft = sum(Fraction(1, 1 << b) for b in NAME_CATEGORY_BITS.values())
    cat_pfree = _is_prefix_free(list(NAME_CATEGORY_CODEWORDS.values()))

    attr_cat_kraft = sum(Fraction(1, 1 << b) for b in ATTR_CATEGORY_BITS.values())
    attr_cat_pfree = _is_prefix_free(list(ATTR_CATEGORY_CODEWORDS.values()))

    ext_cond_kraft = sum(Fraction(1, 1 << b) for b in EXT_COND_CATEGORY_BITS.values())
    ext_cond_pfree = _is_prefix_free(list(EXT_COND_CATEGORY_CODEWORDS.values()))

    lit_type_kraft = sum(Fraction(1, 1 << b) for b in LITERAL_TYPE_BITS.values())
    lit_type_pfree = _is_prefix_free(list(LITERAL_TYPE_CODEWORDS.values()))

    conv_kraft = sum(FORMATTED_VALUE_CONVERSION_PROBS.values())
    match_sing_kraft = sum(MATCH_SINGLETON_PROBS.values())
    comp_async_kraft = sum(COMPREHENSION_IS_ASYNC_PROBS.values())

    int_partial = sum(Fraction(1, 1 << _zigzag_int_bits(n)) for n in range(-512, 513))

    special_float_slots_ok = len(SPECIAL_FLOAT_LABELS) <= (1 << SPECIAL_FLOAT_INDEX_BITS)
    float_special_kraft = Fraction(len(SPECIAL_FLOAT_LABELS), 1 << (1 + SPECIAL_FLOAT_INDEX_BITS))
    float_kraft = float_special_kraft + Fraction(1, 4) + Fraction(53, 256)

    singleton_kraft = Fraction(4, 4)
    builtin_kraft = Fraction(len(BUILTIN_NAMES), 1 << BUILTIN_INDEX_BITS)
    opt_kraft = Fraction(1, 2) + Fraction(1, 2)
    rel_pkg_flag_kraft = Fraction(1, 2) + Fraction(1, 2)
    gamma_partial = sum(Fraction(1, 1 << _elias_gamma_nonneg(k)) for k in range(1024))
    byte_kraft = Fraction(256, 1 << 8)

    unaccounted_fields = _audit_ast_field_completeness()
    fields_complete = len(unaccounted_fields) == 0

    all_ok = (
        all_ctx_ok
        and cat_kraft == 1
        and cat_pfree
        and attr_cat_kraft == 1
        and attr_cat_pfree
        and ext_cond_kraft == 1
        and ext_cond_pfree
        and lit_type_kraft == 1
        and lit_type_pfree
        and conv_kraft == 1
        and match_sing_kraft == 1
        and comp_async_kraft == 1
        and int_partial <= 1
        and special_float_slots_ok
        and float_kraft <= 1
        and singleton_kraft == 1
        and builtin_kraft <= 1
        and opt_kraft == 1
        and rel_pkg_flag_kraft == 1
        and gamma_partial <= 1
        and byte_kraft == 1
        and fields_complete
    )
    return {
        "all_valid": all_ok,
        "scope_note": (
            "Verifies exact Kraft sums & prefix-freeness for all 18 AST bigram tables, "
            "all symbol/literal/raw-field sub-codes, and complete AST field coverage over "
            "erased canonical Python ASTs."
        ),
        "ast_type_count": len(NODE_FIELDS),
        "num_bigram_contexts": len(BIGRAM_PCFG_BITS),
        "all_contexts_exact_kraft_1": all_ctx_ok,
        "contexts": per_context,
        "name_category_kraft_sum": str(cat_kraft),
        "name_category_prefix_free": cat_pfree,
        "attr_category_kraft_sum": str(attr_cat_kraft),
        "attr_category_prefix_free": attr_cat_pfree,
        "ext_cond_category_kraft_sum": str(ext_cond_kraft),
        "ext_cond_category_prefix_free": ext_cond_pfree,
        "literal_type_kraft_sum": str(lit_type_kraft),
        "literal_type_prefix_free": lit_type_pfree,
        "formatted_value_conversion_kraft_sum": str(conv_kraft),
        "match_singleton_kraft_sum": str(match_sing_kraft),
        "comprehension_is_async_kraft_sum": str(comp_async_kraft),
        "all_ast_fields_accounted_for": fields_complete,
        "unaccounted_ast_fields": unaccounted_fields,
        "int_zigzag_delta_partial_1025": f"{float(int_partial):.6f}",
        "float_code_kraft_sum": str(float_kraft),
        "singleton_code_kraft_sum": str(singleton_kraft),
        "builtin_vocab_size": len(BUILTIN_NAMES),
        "builtin_index_bits": BUILTIN_INDEX_BITS,
        "builtin_kraft_sum": f"{float(builtin_kraft):.6f}",
        "optional_field_kraft_sum": str(opt_kraft),
        "relative_import_pkg_flag_kraft_sum": str(rel_pkg_flag_kraft),
        "elias_gamma_partial_1024": f"{float(gamma_partial):.6f}",
        "package_manifest_byte_kraft_sum": str(byte_kraft),
        "key_anti_golf_bit_costs": {
            "If.orelse->If (elif)": BIGRAM_PCFG_BITS["if_orelse"]["If"],
            "IfExp.orelse->IfExp (nested ternary)": BIGRAM_PCFG_BITS["ifexp_branch"]["IfExp"],
            "Expr.value->Call (clean stmt)": BIGRAM_PCFG_BITS["expr_stmt_value"]["Call"],
            "Expr.value->BoolOp (short-circuit golf)": BIGRAM_PCFG_BITS["expr_stmt_value"]["BoolOp"],
            "Expr.value->ListComp (side-effect comp)": BIGRAM_PCFG_BITS["expr_stmt_value"]["ListComp"],
            "Subscript.value->ListComp ([...][-1])": BIGRAM_PCFG_BITS["subscript_value"]["ListComp"],
            "Subscript.value->Tuple ((a,b)[c])": BIGRAM_PCFG_BITS["subscript_value"]["Tuple"],
            "cond_test->NamedExpr (if x:=...)": BIGRAM_PCFG_BITS["cond_test"]["NamedExpr"],
            "comp_elt->NamedExpr (comp walrus)": BIGRAM_PCFG_BITS["comp_elt"]["NamedExpr"],
            "stmt_body->Assign (clean assign)": BIGRAM_PCFG_BITS["stmt_body"]["Assign"],
        },
    }


# ----------------------------------------- Basic Identifier & Path Helpers
def _is_docstring_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


class _LocalName(str):
    """A name the eraser made for a local variable or a parameter.

    Its type gives it the flat price, not its spelling. A submission's own `v_anything` pays for its
    letters like any other name, because a keyword or a parameter can be read back as a string.
    """


def _is_local_canon(name: str) -> bool:
    return isinstance(name, _LocalName)


def _is_erased_private_canon(name: str) -> bool:
    return (
        (name.startswith("_p_") and name[3:].isdigit())
        or (name.startswith("__p_") and name[4:].isdigit())
    )


def strip_leading_docstring(src: str) -> str:
    """Remove a leading module docstring (body[0]) while preserving all remaining source verbatim."""
    tree = parse_source(src)
    assert isinstance(tree, ast.Module)
    if not tree.body or not _is_docstring_stmt(tree.body[0]):
        return src

    stmt0 = tree.body[0]
    if (
        stmt0.lineno is None
        or stmt0.end_lineno is None
        or stmt0.col_offset is None
        or stmt0.end_col_offset is None
    ):
        tree.body = tree.body[1:]
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)

    raw_bytes = src.encode("utf-8")
    lines = raw_bytes.splitlines(keepends=True)
    line_starts: list[int] = []
    pos = 0
    for ln in lines:
        line_starts.append(pos)
        pos += len(ln)

    start_idx = line_starts[stmt0.lineno - 1] + stmt0.col_offset
    end_idx = line_starts[stmt0.end_lineno - 1] + stmt0.end_col_offset

    prefix = raw_bytes[:start_idx].decode("utf-8")
    suffix = raw_bytes[end_idx:].decode("utf-8")

    stripped_suffix = suffix.lstrip(" \t")
    if stripped_suffix.startswith(";"):
        suffix = stripped_suffix[1:].lstrip(" \t")
    elif stripped_suffix.startswith("\r\n"):
        suffix = stripped_suffix[2:]
    elif stripped_suffix.startswith("\n"):
        suffix = stripped_suffix[1:]

    candidate = prefix + suffix
    try:
        parse_source(candidate)
        return candidate
    except SyntaxError:
        tree.body = tree.body[1:]
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)


def _strip_docstrings_and_annotations(tree: ast.AST) -> ast.AST:
    """Strip all docstrings, parameter/return annotations, and `AnnAssign` annotations.

    `AnnAssign(target, ann, value)` becomes `Assign([target], value)` when `value is not None`,
    and is removed completely when `value is None` (closing `aux: table.extend("ZZZ")`).
    """

    class _Stripper(ast.NodeTransformer):
        def _clean_body(self, body: list[ast.stmt], strip_doc: bool) -> list[ast.stmt]:
            stmts = list(body)
            if strip_doc and stmts and _is_docstring_stmt(stmts[0]):
                stmts = stmts[1:]
            out: list[ast.stmt] = []
            for stmt in stmts:
                res = self.visit(stmt)
                if res is None:
                    continue
                if isinstance(res, list):
                    out.extend(res)
                else:
                    out.append(res)
            return out or [ast.Pass()]

        def visit_Module(self, node: ast.Module) -> ast.Module:
            node.body = self._clean_body(node.body, strip_doc=True)
            node.type_ignores = []
            return node

        def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
            node.bases = [self.visit(b) for b in node.bases]
            node.keywords = [self.visit(k) for k in node.keywords]
            node.decorator_list = [self.visit(d) for d in node.decorator_list]
            node.body = self._clean_body(node.body, strip_doc=True)
            return node

        def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
            node.returns = None
            node.type_comment = None
            node.args = self.visit(node.args)
            node.decorator_list = [self.visit(d) for d in node.decorator_list]
            node.body = self._clean_body(node.body, strip_doc=True)
            return node

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_arg(self, node: ast.arg) -> ast.arg:
            node.annotation = None
            node.type_comment = None
            return node

        def visit_Assign(self, node: ast.Assign) -> ast.Assign:
            node.type_comment = None
            self.generic_visit(node)
            return node

        def visit_For(self, node: ast.For) -> ast.For:
            node.type_comment = None
            node.target = self.visit(node.target)
            node.iter = self.visit(node.iter)
            node.body = self._clean_body(node.body, strip_doc=False)
            if node.orelse:
                node.orelse = self._clean_body(node.orelse, strip_doc=False)
            return node

        def visit_AsyncFor(self, node: ast.AsyncFor) -> ast.AsyncFor:
            node.type_comment = None
            node.target = self.visit(node.target)
            node.iter = self.visit(node.iter)
            node.body = self._clean_body(node.body, strip_doc=False)
            if node.orelse:
                node.orelse = self._clean_body(node.orelse, strip_doc=False)
            return node

        def visit_While(self, node: ast.While) -> ast.While:
            node.test = self.visit(node.test)
            node.body = self._clean_body(node.body, strip_doc=False)
            if node.orelse:
                node.orelse = self._clean_body(node.orelse, strip_doc=False)
            return node

        def visit_If(self, node: ast.If) -> ast.If:
            node.test = self.visit(node.test)
            node.body = self._clean_body(node.body, strip_doc=False)
            if node.orelse:
                node.orelse = self._clean_body(node.orelse, strip_doc=False)
            return node

        def visit_With(self, node: ast.With) -> ast.With:
            node.type_comment = None
            node.items = [self.visit(it) for it in node.items]
            node.body = self._clean_body(node.body, strip_doc=False)
            return node

        def visit_AsyncWith(self, node: ast.AsyncWith) -> ast.AsyncWith:
            node.type_comment = None
            node.items = [self.visit(it) for it in node.items]
            node.body = self._clean_body(node.body, strip_doc=False)
            return node

        def _visit_try(self, node: Any) -> Any:
            node.body = self._clean_body(node.body, strip_doc=False)
            for h in node.handlers:
                if h.type is not None:
                    h.type = self.visit(h.type)
                h.body = self._clean_body(h.body, strip_doc=False)
            if node.orelse:
                node.orelse = self._clean_body(node.orelse, strip_doc=False)
            if node.finalbody:
                node.finalbody = self._clean_body(node.finalbody, strip_doc=False)
            return node

        visit_Try = _visit_try
        if _TRY_STAR_CLS is not None:
            visit_TryStar = _visit_try

        def visit_Match(self, node: ast.Match) -> ast.Match:
            node.subject = self.visit(node.subject)
            for c in node.cases:
                c.pattern = self.visit(c.pattern)
                if c.guard is not None:
                    c.guard = self.visit(c.guard)
                c.body = self._clean_body(c.body, strip_doc=False)
            return node

        def visit_Constant(self, node: ast.Constant) -> ast.Constant:
            node.kind = None
            return node

        def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST | None:
            if node.value is None:
                return None
            assign = ast.Assign(targets=[self.visit(node.target)], value=self.visit(node.value))
            return ast.copy_location(assign, node)

    return ast.fix_missing_locations(_Stripper().visit(tree))


# ----------------------------------------- Safe Raise Erasure (Rule 1 — Executable)
def _collect_all_bound_names(tree: ast.Module) -> dict[str, int]:
    counts: dict[str, int] = {}

    def _bump(name: str | None) -> None:
        if name:
            counts[name] = counts.get(name, 0) + 1

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _bump(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            _bump(node.id)
        elif isinstance(node, ast.arg):
            _bump(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            _bump(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    _bump(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            _bump(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            _bump(node.rest)
    return counts


def _module_mutates_dunder_or_attr(tree: ast.Module) -> tuple[bool, set[str]]:
    has_dunder_mut = False
    mutated_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            mutated_attrs.add(node.attr)
            if is_dunder_name(node.attr):
                has_dunder_mut = True
    return has_dunder_mut, mutated_attrs


def _resolve_package_erasable_exceptions(
    trees_by_path: dict[str, ast.Module], names: _PackageNames
) -> dict[str, frozenset[str]]:
    """Fixed-point resolution of erasable exception names per file in a package.

    Includes ONLY unshadowed `ERASABLE_BUILTIN_EXCEPTIONS` plus trivial custom exception
    subclasses (`class MyErr(SafeBase): pass`, no methods/decorators/keywords, bound once,
    no dunder mutation, no star-import shadowing) and their imports from the other files.
    """
    bound_counts: dict[str, dict[str, int]] = {}
    has_star_import: dict[str, bool] = {}
    pkg_has_dunder_mut = False
    pkg_mutated_attrs: set[str] = set()

    for path, tree in trees_by_path.items():
        mk = names.files[path].key
        bound_counts[mk] = _collect_all_bound_names(tree)
        has_star_import[mk] = any(
            isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
            for n in ast.walk(tree)
        )
        has_d, mut_a = _module_mutates_dunder_or_attr(tree)
        if has_d:
            pkg_has_dunder_mut = True
        pkg_mutated_attrs.update(mut_a)

    safe_by_mod: dict[str, set[str]] = {}
    exported_by_mod: dict[str, set[str]] = {}
    for path in trees_by_path:
        mk = names.files[path].key
        if has_star_import[mk]:
            safe_by_mod[mk] = set()
        else:
            safe_by_mod[mk] = {
                name
                for name in ERASABLE_BUILTIN_EXCEPTIONS
                if bound_counts[mk].get(name, 0) == 0
            }
        exported_by_mod[mk] = set()

    if not pkg_has_dunder_mut:
        changed = True
        while changed:
            changed = False
            for path, tree in trees_by_path.items():
                mk = names.files[path].key
                if has_star_import[mk]:
                    continue
                bc = bound_counts[mk]
                for stmt in tree.body:
                    if isinstance(stmt, ast.ClassDef) and stmt.name not in safe_by_mod[mk]:
                        if (
                            bc.get(stmt.name, 0) == 1
                            and stmt.name not in pkg_mutated_attrs
                            and not stmt.decorator_list
                            and not stmt.keywords
                            and stmt.bases
                            and all(
                                isinstance(b, ast.Name) and b.id in safe_by_mod[mk]
                                for b in stmt.bases
                            )
                            and all(
                                isinstance(s, ast.Pass) or _is_docstring_stmt(s)
                                for s in stmt.body
                            )
                        ):
                            safe_by_mod[mk].add(stmt.name)
                            exported_by_mod[mk].add(stmt.name)
                            changed = True
                    elif isinstance(stmt, ast.ImportFrom):
                        target_mk = names.source_of(stmt, names.files[path])
                        if target_mk is None:
                            continue
                        for alias in stmt.names:
                            if alias.name == "*":
                                continue
                            local_name = alias.asname or alias.name
                            if (
                                bc.get(local_name, 0) == 1
                                and local_name not in pkg_mutated_attrs
                                and alias.name in exported_by_mod[target_mk]
                                and local_name not in safe_by_mod[mk]
                            ):
                                safe_by_mod[mk].add(local_name)
                                exported_by_mod[mk].add(local_name)
                                changed = True

    return {path: frozenset(safe_by_mod[file.key]) for path, file in names.files.items()}


def _is_pure_str_const_expr(expr: ast.AST) -> bool:
    """True iff `expr` is a side-effect-free string constant or concatenation of string constants."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _is_pure_str_const_expr(expr.left) and _is_pure_str_const_expr(expr.right)
    return False


def _count_str_constants(nodes: list[ast.AST]) -> int:
    cnt = 0
    for root in nodes:
        for sub in ast.walk(root):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                cnt += 1
    return cnt


def _erase_safe_raises_in_module(
    tree: ast.Module, safe_exc_names: frozenset[str]
) -> tuple[int, int]:
    """Rewrite safe `raise Exc(...)` and bare `raise Exc` -> `raise Exc()` in place.

    Also deletes dead local string-constant assignments (`msg = "bad value"`) inside function
    bodies whose ONLY loads occurred inside erased `raise` arguments (preventing dead error
    templates from bloating baselines like `ipaddress_core/gen0_stdlib` while guaranteeing
    they never exist in the executed program).

    Returns `(num_normalized_raises, num_erased_strings)`.
    """
    norm_raises = 0
    erased_strings = 0

    def _is_erasable_raise(node: ast.Raise) -> bool:
        if isinstance(node.exc, ast.Name) and node.exc.id in safe_exc_names:
            return True
        if (
            isinstance(node.exc, ast.Call)
            and isinstance(node.exc.func, ast.Name)
            and node.exc.func.id in safe_exc_names
        ):
            return True
        return False

    def _find_dead_msg_assign_ids(fn_body: list[ast.stmt]) -> set[int]:
        """Find simple `v = <pure str const>` assignments only read inside erasable `raise` args."""
        assigns_by_var: dict[str, list[ast.Assign]] = defaultdict(list)
        store_counts: dict[str, int] = defaultdict(int)
        read_in_raise: set[str] = set()
        read_outside: set[str] = set()
        nonlocal_or_global: set[str] = set()

        def _scan(node: ast.AST, in_raise_args: bool) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                        read_outside.add(sub.id)
                return
            if isinstance(node, (ast.Global, ast.Nonlocal)):
                nonlocal_or_global.update(node.names)
                return
            if isinstance(node, ast.Assign):
                if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    vname = node.targets[0].id
                    store_counts[vname] += 1
                    assigns_by_var[vname].append(node)
                    _scan(node.value, False)
                    return
                for t in node.targets:
                    for sub in ast.walk(t):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, (ast.Store, ast.Del)):
                            store_counts[sub.id] += 1
                _scan(node.value, False)
                return
            if isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Name):
                    store_counts[node.target.id] += 1
                    read_outside.add(node.target.id)
                _scan(node.value, False)
                return
            if isinstance(node, ast.Raise) and _is_erasable_raise(node):
                if isinstance(node.exc, ast.Call):
                    for a in node.exc.args:
                        _scan(a, True)
                    for kw in node.exc.keywords:
                        _scan(kw.value, True)
                if node.cause is not None:
                    _scan(node.cause, False)
                return
            if isinstance(node, ast.Name):
                if isinstance(node.ctx, ast.Load):
                    if in_raise_args:
                        read_in_raise.add(node.id)
                    else:
                        read_outside.add(node.id)
                elif isinstance(node.ctx, (ast.Store, ast.Del)):
                    store_counts[node.id] += 1
                return
            for ch in ast.iter_child_nodes(node):
                _scan(ch, in_raise_args)

        for s in fn_body:
            _scan(s, False)

        dead_ids: set[int] = set()
        for vname, assigns in assigns_by_var.items():
            if (
                vname in read_in_raise
                and vname not in read_outside
                and vname not in nonlocal_or_global
                and store_counts[vname] == len(assigns)
                and all(_is_pure_str_const_expr(a.value) for a in assigns)
            ):
                for a in assigns:
                    dead_ids.add(id(a))
        return dead_ids

    def _transform_stmts(stmts: list[ast.stmt], dead_assign_ids: set[int]) -> list[ast.stmt]:
        nonlocal norm_raises, erased_strings
        out: list[ast.stmt] = []
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and id(stmt) in dead_assign_ids:
                erased_strings += _count_str_constants([stmt.value])
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_dead = _find_dead_msg_assign_ids(stmt.body)
                stmt.body = _transform_stmts(stmt.body, fn_dead)
                out.append(stmt)
                continue
            if isinstance(stmt, ast.ClassDef):
                stmt.body = _transform_stmts(stmt.body, set())
                out.append(stmt)
                continue
            if isinstance(stmt, ast.Raise) and _is_erasable_raise(stmt):
                if isinstance(stmt.exc, ast.Name):
                    stmt.exc = ast.copy_location(
                        ast.Call(func=stmt.exc, args=[], keywords=[]), stmt.exc
                    )
                    norm_raises += 1
                elif isinstance(stmt.exc, ast.Call) and (stmt.exc.args or stmt.exc.keywords):
                    erased_strings += _count_str_constants(
                        [*stmt.exc.args, *(kw.value for kw in stmt.exc.keywords)]
                    )
                    stmt.exc.args = []
                    stmt.exc.keywords = []
                    norm_raises += 1
                out.append(stmt)
                continue

            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list) and sub:
                    setattr(stmt, attr, _transform_stmts(sub, dead_assign_ids))
            if isinstance(stmt, _TRY_TYPES):
                for h in stmt.handlers:  # type: ignore[attr-defined]
                    h.body = _transform_stmts(h.body, dead_assign_ids)
            elif isinstance(stmt, ast.Match):
                for c in stmt.cases:
                    c.body = _transform_stmts(c.body, dead_assign_ids)
            out.append(stmt)
        return out or [ast.Pass()]

    tree.body = _transform_stmts(tree.body, set())
    ast.fix_missing_locations(tree)
    return norm_raises, erased_strings


# ----------------------------------------- Package-Wide Canonical Erasure (Rule 1)
def _iter_arg_names(args: ast.arguments) -> list[str]:
    names: list[str] = []
    for a in [*args.posonlyargs, *args.args]:
        names.append(a.arg)
    if args.vararg:
        names.append(args.vararg.arg)
    for a in args.kwonlyargs:
        names.append(a.arg)
    if args.kwarg:
        names.append(args.kwarg.arg)
    return names


def _collect_top_level_defs(mod: ast.Module) -> list[str]:
    """Every name that a file defines for itself, in order. A name that it also imports is left out."""
    _, _, imported, names = _collect_scope_bindings(mod.body)
    for node in ast.walk(mod):
        if isinstance(node, ast.Global):
            names += [name for name in node.names if name not in imported]
    return [name for name in dict.fromkeys(names) if not is_dunder_name(name)]


def _collect_scope_bindings(
    stmts: list[ast.stmt],
) -> tuple[set[str], set[str], set[str], list[str]]:
    """Return `(globals_set, nonlocals_set, local_import_names, locals_ordered)` for a function body."""
    globals_set: set[str] = set()
    nonlocals_set: set[str] = set()
    local_imports: set[str] = set()
    locals_ordered: list[str] = []
    seen_locals: set[str] = set()

    def _add_local(name: str | None) -> None:
        if name and name not in seen_locals:
            seen_locals.add(name)
            locals_ordered.append(name)

    def _walk(node: ast.AST) -> None:
        if isinstance(node, ast.Global):
            globals_set.update(node.names)
            return
        if isinstance(node, ast.Nonlocal):
            nonlocals_set.update(node.names)
            return
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    local_imports.add(alias.asname or alias.name.split(".")[0])
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _add_local(node.name)
            for d in node.decorator_list:
                _walk(d)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d in node.args.defaults:
                    _walk(d)
                for default in node.args.kw_defaults:
                    if default is not None:
                        _walk(default)
            else:
                for b in node.bases:
                    _walk(b)
                for kw in node.keywords:
                    _walk(kw.value)
            return
        if isinstance(node, ast.Lambda):
            for d in node.args.defaults:
                _walk(d)
            for default in node.args.kw_defaults:
                if default is not None:
                    _walk(default)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if node.generators:
                _walk(node.generators[0].iter)
            for sub in ast.walk(node):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    _add_local(sub.target.id)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            _add_local(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            _add_local(node.name)
        elif isinstance(node, ast.MatchAs) and node.name:
            _add_local(node.name)
        elif isinstance(node, ast.MatchStar) and node.name:
            _add_local(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            _add_local(node.rest)

        for child in ast.iter_child_nodes(node):
            _walk(child)

    for s in stmts:
        _walk(s)

    excluded = globals_set | nonlocals_set | local_imports
    locals_filtered = [n for n in locals_ordered if n not in excluded]
    return globals_set, nonlocals_set, local_imports, locals_filtered


def _collect_comp_targets(generators: list[ast.comprehension]) -> list[str]:
    targets: list[str] = []
    seen: set[str] = set()

    def _visit_target(t: ast.AST) -> None:
        if isinstance(t, ast.Name):
            if t.id not in seen:
                seen.add(t.id)
                targets.append(t.id)
        else:
            for ch in ast.iter_child_nodes(t):
                _visit_target(ch)

    for gen in generators:
        _visit_target(gen.target)
    return targets


def _names_in_all(tree: ast.Module) -> set[str]:
    """The names that a file lists in `__all__`."""
    return {
        sub.value
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets)
        for sub in ast.walk(stmt.value)
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
    }


def _own_scope(stmts: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """The nodes that belong to a body itself, not to a function or class inside it."""
    queue: list[ast.AST] = list(stmts)
    for node in queue:
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            queue.extend(ast.iter_child_nodes(node))


def _function_variables(tree: ast.Module) -> set[int]:
    """The `Name` nodes, by id, that stand for a parameter or a variable of a function."""
    found: set[int] = set()
    for function in ast.walk(tree):
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            own = list(_own_scope(function.body if isinstance(function.body, list) else [function.body]))
            bound = {n.id for n in own if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            bound -= {name for n in own if isinstance(n, ast.Global) for name in n.names}
            bound.update(_iter_arg_names(function.args))
            found |= {id(n) for n in ast.walk(function) if isinstance(n, ast.Name) and n.id in bound}
    return found


@dataclass
class _FileNames:
    """What the names of one file stand for, before any of them is renamed."""

    key: str
    is_pkg: bool
    is_basis: bool  # the shared file of a family, which only the family itself uses
    defs: frozenset[str]  # defined at the top level
    exports: set[str]  # what another file can take from it: `defs` and what it imports itself
    imported: dict[str, tuple[str, str]] = field(default_factory=dict)  # local -> (file, name there)
    modules: dict[str, str] = field(default_factory=dict)  # local -> file, after `from . import x`
    listed_modules: set[str] = field(default_factory=set)  # local names of modules from outside
    variables: set[int] = field(default_factory=set)  # `Name` nodes of functions' own variables
    new_names: dict[str, str] = field(default_factory=dict)  # exports that the eraser renames

    def module(self, expr: ast.AST) -> str | None:
        """The file of the submission that a name stands for."""
        own = isinstance(expr, ast.Name) and id(expr) not in self.variables
        return self.modules.get(expr.id) if own else None  # type: ignore[attr-defined]


class _PackageNames:
    """Follows the imports between a submission's own files."""

    def __init__(
        self,
        trees: dict[str, ast.Module],
        public_api: frozenset[str] = frozenset(),
        basis: str | None = None,
    ) -> None:
        self.keys = frozenset(path_to_mod_key(path)[0] for path in trees)
        self.is_family = basis in trees
        self.files: dict[str, _FileNames] = {}  # by path
        self.star_imported: set[str] = set()  # names that a `from .x import *` brings along
        at_top: list[tuple[_FileNames, str]] = []
        star_sources: set[str] = set()
        for path, tree in trees.items():
            defs = frozenset(_collect_top_level_defs(tree))
            key, is_pkg = path_to_mod_key(path)
            file = self.files[path] = _FileNames(key, is_pkg, path == basis, defs, set(defs))
            top_level = {id(node) for node in _own_scope(tree.body)}
            # `ast.walk` meets an import at the top level before one inside a function.
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if self._is_own(alias.name):
                            file.modules.setdefault(alias.asname or alias.name, alias.name)
                        else:
                            file.listed_modules.add(alias.asname or alias.name.split(".")[0])
                if not isinstance(node, ast.ImportFrom):
                    continue
                source = self.source_of(node, file)
                if source is None:
                    file.listed_modules |= {
                        alias.asname or alias.name
                        for alias in node.names
                        if f"{node.module}.{alias.name}" in LISTED_NAMES
                    }
                    continue
                for alias in node.names:
                    local = alias.asname or alias.name
                    inner = f"{source}.{alias.name}" if source else alias.name
                    if alias.name == "*":
                        star_sources.add(source)
                    elif inner in self.keys:
                        file.modules.setdefault(local, inner)
                    else:
                        file.imported.setdefault(local, (source, alias.name))
                    if id(node) in top_level:
                        at_top.append((file, local))
        self.by_key = {file.key: file for file in self.files.values()}

        changed = True
        while changed:
            changed = False
            for file, local in at_top:
                source, name = file.imported.get(local, (None, ""))
                if local not in file.exports and (
                    local in file.modules
                    or (source is not None and name in self.by_key[source].exports)
                ):
                    file.exports.add(local)
                    changed = True
        for path, file in self.files.items():
            if file.key in star_sources:
                listed = _names_in_all(trees[path])
                self.star_imported |= listed or {n for n in file.exports if not is_private_name(n)}

        classes = {
            (self.files[path].key, stmt.name): stmt
            for path, tree in trees.items()
            for stmt in _own_scope(tree.body)
            if isinstance(stmt, ast.ClassDef)
        }
        # Classes that a caller outside the submission can use, with the classes they are built on
        self.public_classes = {target: cls for target, cls in classes.items() if target[1] in public_api}
        queue = list(self.public_classes)
        for key, name in queue:
            for base in classes[key, name].bases:
                target = self.target(self.by_key[key], base)
                if target in classes and target not in self.public_classes:
                    self.public_classes[target] = classes[target]
                    queue.append(target)

    def _is_own(self, module: str | None) -> bool:
        return module in self.keys and module not in LISTED_NAMES

    def source_of(self, node: ast.ImportFrom, file: _FileNames) -> str | None:
        """The submission's own file that `from x import y` reads, or `None` for another module."""
        if node.level:
            key = resolve_relative_import(file.key, file.is_pkg, node.level, node.module)
            return key if key in self.keys else None
        return node.module if self._is_own(node.module) else None

    def resolve(self, key: str, name: str) -> tuple[str, str]:
        """The file that defines a name, and what it is called there."""
        seen: set[tuple[str, str]] = set()
        while (key, name) not in seen:
            seen.add((key, name))
            file = self.by_key[key]
            if name in file.defs or name not in file.imported:
                break
            key, name = file.imported[name]
        return key, name

    def target(self, file: _FileNames, expr: ast.AST) -> tuple[str | None, str] | None:
        """What a name or attribute stands for: (file, name), or (`None`, name) for a method.

        `None` for a variable of a function, which can be anything.
        """
        if isinstance(expr, ast.Name):
            return None if id(expr) in file.variables else self.resolve(file.key, expr.id)
        if isinstance(expr, ast.Attribute):
            module = file.module(expr.value)
            return (None, expr.attr) if module is None else self.resolve(module, expr.attr)
        return None

    def rename(self, renames: dict[str, str]) -> None:
        """Give the top-level names of every file their new names."""
        for file in self.files.values():
            for name in file.exports & renames.keys():
                key, original = self.resolve(file.key, name)
                if original == name and name in self.by_key[key].defs:
                    file.new_names[name] = renames[name]


_Function = tuple[str | None, str]  # (file, name), or (`None`, name) for a method


@dataclass(frozen=True)
class _Parameters:
    """How a submission's functions are called, and the new names of their parameters.

    A keyword is loose when a call passes it to something that is not known to take it: `partial`, a
    variable, an entry of a table. It can then end up in any function that is used as a value, so
    such a function keeps its parameter names if one of them is loose.
    """

    new_names: dict[_Function, dict[str, str]]
    loose: frozenset[str]
    passed: dict[_Function | None, set[str]]  # keywords that calls pass to a known function


def _is_maker(stmt: ast.stmt) -> TypeGuard[ast.FunctionDef]:
    """Whether a statement in a class defines what gets the arguments of a call to the class."""
    return isinstance(stmt, ast.FunctionDef) and stmt.name in ("__init__", "__new__")


def _new_parameter_names(
    trees: dict[str, ast.Module],
    names: _PackageNames,
    attributes: dict[str, str],
) -> _Parameters:
    """Find the functions that can have their parameters renamed, together with the calls to them."""
    signatures: dict[_Function, list[dict[str, str]]] = defaultdict(list)
    accepts: dict[_Function | None, set[str]] = defaultdict(set)
    as_value: set[_Function | None] = set()  # calling it by name can also call something else
    classes: set[_Function | None] = set()
    decorators: list[tuple[_Function, _FileNames, ast.expr]] = []
    for path, tree in trees.items():
        file = names.files[path]
        in_functions: set[int] = set()
        scopes: list[tuple[str | None, dict[str, str], list[ast.stmt]]] = [
            (file.key, file.new_names, tree.body)
        ]
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                scopes.append((file.key, {}, node.body))
                in_functions.update(id(inner) for inner in ast.walk(node) if inner is not node)
            elif isinstance(node, ast.ClassDef):
                scopes.append((None, attributes, node.body))
            elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                as_value.add((None, node.attr))
        for key, renamed, body in scopes:
            for node in _own_scope(body):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    if key is None:
                        as_value.add((None, node.id))
                    elif id(node) not in file.variables:
                        as_value |= {(key, node.id), names.resolve(key, node.id)}
                    continue
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                function = (key, node.name)
                decorators += [(function, file, decorator) for decorator in node.decorator_list]
                if key is not None and node.name in file.imported:
                    as_value |= {function, names.resolve(*file.imported[node.name])}
                callees: list[ast.FunctionDef | ast.AsyncFunctionDef]
                if isinstance(node, ast.ClassDef):  # a call passes the arguments on to `__init__`
                    callees = [stmt for stmt in node.body if _is_maker(stmt)]
                    classes.add(function)
                else:
                    callees = [node]
                parameters = [_iter_arg_names(callee.args) for callee in callees]
                accepts[function].update(*parameters)
                if node.name in renamed and (callees == [node] or (file.is_basis and len(callees) == 1)):
                    # A function inside another one has new names of its own, which a call through
                    # an attribute cannot tell. So those keep the old ones.
                    signatures[function].append(
                        {}
                        if id(node) in in_functions
                        else {name: _LocalName(f"arg_{i}") for i, name in enumerate(parameters[0])}
                    )
    for function, file, decorator in decorators:
        if names.target(file, getattr(decorator, "func", decorator)) in accepts:
            as_value.add(function)
    for value in as_value:
        accepts.pop(value, None)

    takes_a_dict: set[_Function | None] = set()  # called with `**`
    loose: set[str] = set()
    passed: dict[_Function | None, set[str]] = defaultdict(set)
    to_builtins: set[str] = set()
    strings: set[str] = set()
    for path, tree in trees.items():
        file = names.files[path]
        called: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                called.add(id(node.func))
                target = names.target(file, node.func)
                builtin = isinstance(node.func, ast.Name) and node.func.id in BUILTIN_NAME_SET
                for kw in node.keywords:
                    if kw.arg is None:
                        takes_a_dict.add(target)
                        passed[target] |= accepts.get(target, set())
                    elif kw.arg in accepts.get(target, ()):
                        passed[target].add(kw.arg)
                    else:
                        (to_builtins if builtin else loose).add(kw.arg)
            elif isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
                if id(node) not in called and id(node) not in file.variables:
                    # A bare name in a class body can be a method.
                    as_value |= {names.target(file, node), (None, getattr(node, "id", ""))}
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                strings.add(node.value)
    if takes_a_dict:  # its keys were written somewhere, as `{"beta": 1}` or `dict(beta=1)`
        loose |= to_builtins | strings

    # A class can also be called as `cls` or `type(self)`, and its `__init__` through `super()`.
    to_classes = loose | passed[(None, "__init__")] | passed[(None, "__new__")]
    new_names = {
        function: found[0]
        for function, found in signatures.items()
        if function not in takes_a_dict
        and all(other == found[0] for other in found)
        and (function not in as_value or loose.isdisjoint(found[0]))
        and (function not in classes or to_classes.isdisjoint(found[0]))
    }
    return _Parameters(new_names, frozenset(loose), passed)


def _is_slots(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == "__slots__" for t in stmt.targets
    )


def _attributes_defined(tree: ast.AST) -> Iterator[str]:
    """Every name that the code gives to an attribute: class-level names, slots and `x.name = ...`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            yield node.attr
        elif isinstance(node, ast.ClassDef):
            *_, class_level = _collect_scope_bindings(node.body)
            yield from (name for name in class_level if not is_dunder_name(name))
            for stmt in filter(_is_slots, node.body):
                yield from (text for text in _strings(stmt) if text.isidentifier())


def _attributes_of_classes(tree: ast.AST) -> set[str]:
    """The attributes that the classes in a file define for themselves."""
    classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    return {name for cls in classes for name in _attributes_defined(cls)}


def _strings(tree: ast.AST) -> Iterator[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


def _attributes_in_strings(trees: list[ast.Module]) -> Iterator[str]:
    """Attributes that keep their names because we do not follow the strings that name them.

    These are the fields of a named tuple or a `SimpleNamespace`, and slots as in `"a b".split()`.
    """
    for node in (node for tree in trees for node in ast.walk(tree)):
        if isinstance(node, ast.Call):
            maker = getattr(node.func, "attr", getattr(node.func, "id", ""))
            if maker not in ("namedtuple", "SimpleNamespace"):
                continue
            all_here = all(kw.arg for kw in node.keywords) and all(
                isinstance(arg, (ast.Constant, ast.List, ast.Tuple)) for arg in node.args[1:2]
            )
            for source in [node] if all_here else trees:
                yield from (n.arg for n in ast.walk(source) if isinstance(n, ast.keyword) and n.arg)
                for text in _strings(source):
                    yield from text.replace(",", " ").split()
        elif isinstance(node, ast.ClassDef):
            for stmt in filter(_is_slots, node.body):
                for text in _strings(stmt):
                    yield from () if text.isidentifier() else text.split()


def _plan_renames(
    trees: dict[str, ast.Module],
    names: _PackageNames,
    public_api: frozenset[str] | None,
    reserved: frozenset[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """New names (`_p_0`, `__p_0`) for the submission's own ones: `(top_level, attributes)`.

    Top level: names that start with `_`, and with a `public_api` every other name outside it.
    Attributes: methods, class-level names, stored attributes and slots that start with `_`. One that
    is only read, such as `Match._make`, belongs to another library and stays as it is.

    A name in both keeps one new name. A name that a `from .x import *` brings along stays.

    Only the family itself uses its basis, so there every name counts as if it started with `_`.
    Two kinds of attribute are exceptions: those of a class in the public API, or of a class that one
    is built on; and those that built-in values have too, because renaming `.append` would break
    every list.
    """
    public = (public_api or frozenset()) | names.star_imported
    top_level = {
        name
        for tree in trees.values()
        for name in _collect_top_level_defs(tree)
        if name not in public and (public_api is not None or is_private_name(name))
    }
    of_basis = {
        name
        for path, tree in trees.items()
        if names.files[path].is_basis
        for name in _attributes_of_classes(tree) - VALUE_ATTRIBUTES
    }
    for cls in names.public_classes.values():
        of_basis.difference_update(_attributes_defined(cls))
    fixed = set(_attributes_in_strings(list(trees.values())))
    attributes = {
        name
        for tree in trees.values()
        for name in _attributes_defined(tree)
        if name not in public and name not in fixed and (is_private_name(name) or name in of_basis)
    }

    in_use: set[str] = set(BUILTIN_NAME_SET) | public
    for tree in trees.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                in_use.add(node.id)
            elif isinstance(node, ast.Attribute):
                in_use.add(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                in_use.add(node.name)
            elif isinstance(node, ast.arg):
                in_use.add(node.arg)
    new_names: dict[str, str] = {}
    counts = {"_p_": 0, "__p_": 0}
    for tree in trees.values():
        # In document order, so that erasing the erased text again changes nothing
        for name in (*_collect_top_level_defs(tree), *_attributes_defined(tree)):
            if name in new_names or name not in top_level | attributes:
                continue
            # Python itself rewrites `__x` inside a class, so its new name starts with `__` too.
            prefix = "__p_" if name.startswith("__") and not name.endswith("__") else "_p_"
            while (new := f"{prefix}{counts[prefix]}") in reserved or (
                new in in_use and new not in top_level | attributes
            ):
                counts[prefix] += 1
            counts[prefix] += 1
            new_names[name] = new
    return (
        {name: new for name, new in new_names.items() if name in top_level},
        {name: new for name, new in new_names.items() if name in attributes},
    )


def _collect_class_body_bound_names(body: list[ast.stmt]) -> set[str]:
    _, _, imported, names = _collect_scope_bindings(body)
    return imported | set(names)


def _analyze_nested_fn_params(
    stmts: list[ast.stmt],
    *,
    own_param_names: set[str],
    globals_set: set[str],
    nonlocals_set: set[str],
    local_imports: set[str],
    child_fn_depth: int,
) -> dict[str, dict[str, str]]:
    """Identify nested functions defined directly in `stmts` whose parameters can be safely
    alpha-renamed together with every lexically visible direct keyword call site.

    A nested function is eligible iff:
    - It has a unique `FunctionDef`/`AsyncFunctionDef` in this scope and no decorators.
    - It is not shadowed/reassigned/deleted/bound as a param/global/nonlocal/import in this scope.
    - In its entire lexically visible region (respecting shadowing in deeper scopes), it NEVER
      escapes as a value (`Load` outside `Call.func`), is NEVER called with `**kwargs`, and is
      NEVER reassigned/deleted (e.g., via `nonlocal`).
    """
    defs_by_name: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = defaultdict(list)
    other_bindings: set[str] = set(own_param_names) | set(globals_set) | set(nonlocals_set) | set(local_imports)

    def _collect_direct_defs(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs_by_name[node.name].append(node)
            return
        if isinstance(node, ast.ClassDef):
            other_bindings.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    other_bindings.add(sub.target.id)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            other_bindings.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            other_bindings.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            other_bindings.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            other_bindings.add(node.rest)
        for ch in ast.iter_child_nodes(node):
            _collect_direct_defs(ch)

    for s in stmts:
        _collect_direct_defs(s)

    candidates: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {
        name: defs[0]
        for name, defs in defs_by_name.items()
        if len(defs) == 1 and name not in other_bindings and not defs[0].decorator_list
    }
    if not candidates:
        return {}

    unsafe: set[str] = set()

    def _scan_expr_or_stmt(node: ast.AST, active: frozenset[str], *, in_class_body: bool = False) -> None:
        if not active:
            return
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in active:
                for kw in node.keywords:
                    if kw.arg is None:
                        unsafe.add(node.func.id)
            else:
                _scan_expr_or_stmt(node.func, active, in_class_body=in_class_body)
            for a in node.args:
                _scan_expr_or_stmt(a, active, in_class_body=in_class_body)
            for kw in node.keywords:
                _scan_expr_or_stmt(kw.value, active, in_class_body=in_class_body)
            return

        if isinstance(node, ast.Name):
            if node.id in active:
                # In a class body, storing a class attribute does not rebind the enclosing local
                if in_class_body and isinstance(node.ctx, (ast.Store, ast.Del)):
                    return
                unsafe.add(node.id)
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for d in node.decorator_list:
                _scan_expr_or_stmt(d, active, in_class_body=in_class_body)
            for d in node.args.defaults:
                _scan_expr_or_stmt(d, active, in_class_body=in_class_body)
            for default in node.args.kw_defaults:
                if default is not None:
                    _scan_expr_or_stmt(default, active, in_class_body=in_class_body)
            g_s, nl_s, li_s, loc_s = _collect_scope_bindings(node.body)
            shadowed = (set(_iter_arg_names(node.args)) | set(loc_s) | li_s | g_s) - nl_s
            inner_active = active - shadowed
            for s in node.body:
                _scan_expr_or_stmt(s, inner_active, in_class_body=False)
            return

        if isinstance(node, ast.ClassDef):
            for d in node.decorator_list:
                _scan_expr_or_stmt(d, active, in_class_body=in_class_body)
            for b in node.bases:
                _scan_expr_or_stmt(b, active, in_class_body=in_class_body)
            for kw in node.keywords:
                _scan_expr_or_stmt(kw.value, active, in_class_body=in_class_body)
            bound_so_far: set[str] = set()
            for s in node.body:
                cls_active = active - bound_so_far
                if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # Decorators & defaults see class-body scope at definition point;
                    # method body sees enclosing function's scope (skipping class body).
                    for d in s.decorator_list:
                        _scan_expr_or_stmt(d, cls_active, in_class_body=True)
                    for d in s.args.defaults:
                        _scan_expr_or_stmt(d, cls_active, in_class_body=True)
                    for default in s.args.kw_defaults:
                        if default is not None:
                            _scan_expr_or_stmt(default, cls_active, in_class_body=True)
                    g_s, nl_s, li_s, loc_s = _collect_scope_bindings(s.body)
                    shadowed = (set(_iter_arg_names(s.args)) | set(loc_s) | li_s | g_s) - nl_s
                    method_active = active - shadowed
                    for ms in s.body:
                        _scan_expr_or_stmt(ms, method_active, in_class_body=False)
                else:
                    _scan_expr_or_stmt(s, cls_active, in_class_body=True)
                bound_so_far.update(_collect_class_body_bound_names([s]))
            return

        if isinstance(node, ast.Lambda):
            for d in node.args.defaults:
                _scan_expr_or_stmt(d, active, in_class_body=in_class_body)
            for default in node.args.kw_defaults:
                if default is not None:
                    _scan_expr_or_stmt(default, active, in_class_body=in_class_body)
            lam_active = active - set(_iter_arg_names(node.args))
            _scan_expr_or_stmt(node.body, lam_active, in_class_body=False)
            return

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            if node.generators:
                _scan_expr_or_stmt(node.generators[0].iter, active, in_class_body=in_class_body)
            comp_active = active - set(_collect_comp_targets(node.generators))
            for idx, gen in enumerate(node.generators):
                if idx > 0:
                    _scan_expr_or_stmt(gen.iter, comp_active, in_class_body=False)
                for cond in gen.ifs:
                    _scan_expr_or_stmt(cond, comp_active, in_class_body=False)
            if isinstance(node, ast.DictComp):
                _scan_expr_or_stmt(node.key, comp_active, in_class_body=False)
                _scan_expr_or_stmt(node.value, comp_active, in_class_body=False)
            else:
                _scan_expr_or_stmt(node.elt, comp_active, in_class_body=False)
            return

        for ch in ast.iter_child_nodes(node):
            _scan_expr_or_stmt(ch, active, in_class_body=in_class_body)

    active0 = frozenset(candidates.keys())
    for s in stmts:
        _scan_expr_or_stmt(s, active0, in_class_body=False)

    child_sfx = f"d{child_fn_depth}_"
    result: dict[str, dict[str, str]] = {}
    for name, fn_node in candidates.items():
        if name in unsafe:
            continue
        g_s, nl_s, li_s, _ = _collect_scope_bindings(fn_node.body)
        preserved = g_s | nl_s | li_s
        pmap: dict[str, str] = {}
        arg_idx = 0
        for an in _iter_arg_names(fn_node.args):
            while f"arg_{child_sfx}{arg_idx}" in preserved:
                arg_idx += 1
            pmap[an] = _LocalName(f"arg_{child_sfx}{arg_idx}")
            arg_idx += 1
        result[name] = pmap
    return result


class _PackageErasingCanonicalizer(ast.NodeTransformer):
    """Deterministic alpha-renamer producing valid executable canonical Python AST."""

    def __init__(
        self,
        names: _PackageNames,
        file: _FileNames,
        attributes: dict[str, str],
        parameters: _Parameters,
    ) -> None:
        self.names = names
        self.file = file
        self.attributes = attributes
        self.parameters = parameters
        self.classes: list[_Function] = []  # those around the node that we visit
        self.scopes: list[dict[str, str]] = [file.new_names]
        self.fn_param_scopes: list[dict[str, dict[str, str] | None]] = [
            {
                name: parameters.new_names.get(names.resolve(file.key, name))
                for name in {*file.defs, *file.imported}
            }
        ]
        self.fn_depth: int = 0
        self.comp_depth: int = 0
        self.erased_priv_str_node_ids: set[int] = set()

    def _lookup_fn_param_map(self, name: str) -> dict[str, str] | None:
        for frame in reversed(self.fn_param_scopes):
            if name in frame:
                return frame[name]
        return None

    def _lookup(self, name: str) -> str:
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return name

    def _lookup_enclosing(self, name: str) -> str:
        for scope in reversed(self.scopes[:-1]):
            if name in scope:
                return scope[name]
        return name

    def visit_Name(self, node: ast.Name) -> ast.Name:
        node.id = self._lookup(node.id)
        return node

    def visit_Global(self, node: ast.Global) -> ast.Global:
        node.names = [self.file.new_names.get(n, n) for n in node.names]
        return node

    def visit_Nonlocal(self, node: ast.Nonlocal) -> ast.Nonlocal:
        node.names = [self._lookup_enclosing(n) for n in node.names]
        return node

    def _own_import(self, node: ast.ImportFrom) -> dict[str, str]:
        """The new names of what an import takes from the submission's own files."""
        source = self.names.source_of(node, self.file)
        if source is None:
            return {}
        new_names = self.names.by_key[source].new_names
        return {alias.name: new_names.get(alias.name, alias.name) for alias in node.names}

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.ImportFrom:
        new_names = self._own_import(node)
        for alias in node.names if new_names else ():
            local = self._lookup(alias.asname or alias.name)
            alias.name = new_names[alias.name]
            alias.asname = None if alias.name in (local, "*") else local
        return node

    def _new_attribute(self, owner: ast.AST, name: str) -> str:
        """The new name of `owner.name`, where `owner` has not been visited yet."""
        module = self.file.module(owner)
        if module is not None:
            return self.names.by_key[module].new_names.get(name, name)
        while isinstance(owner, ast.Attribute):
            owner = owner.value
        if (
            isinstance(owner, ast.Name)
            and owner.id in self.file.listed_modules
            and id(owner) not in self.file.variables
        ):
            return name  # `re.compile`
        return self.attributes.get(name, name)

    def _keywords_from_callers(self, name: str, *, is_method: bool) -> set[str] | frozenset[str] | None:
        """The keywords that can reach a function, or `None` if we do not know all its callers.

        We know them all in a family's basis, except for what the public API names.
        """
        key = self.file.key
        if not self.file.is_basis or (self.classes and self.classes[0] in self.names.public_classes):
            return None
        called_as = {(None if is_method else key, name)}
        if is_method and name in ("__init__", "__new__"):
            _, owner = self.classes[-1]
            called_as |= {(key, owner), (None, owner)}
        elif not is_method and self.fn_depth == 0 and name not in self.file.new_names:
            return None
        return self.parameters.loose.union(*(self.parameters.passed.get(f, ()) for f in called_as))

    def visit_Attribute(self, node: ast.Attribute) -> ast.Attribute:
        node.attr = self._new_attribute(node.value, node.attr)
        node.value = self.visit(node.value)
        return node

    def visit_Call(self, node: ast.Call) -> ast.Call:
        # `getattr(x, "_foo")` names an attribute with a string
        if (
            isinstance(node.func, ast.Name)
            and node.func.id in ("getattr", "hasattr", "setattr", "delattr")
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            new_name = self._new_attribute(node.args[0], node.args[1].value)
            if new_name != node.args[1].value:
                node.args[1].value = new_name
                self.erased_priv_str_node_ids.add(id(node.args[1]))

        if isinstance(node.func, ast.Name):
            new_parameters = self._lookup_fn_param_map(node.func.id)
        else:
            target = self.names.target(self.file, node.func)
            new_parameters = self.parameters.new_names.get(target) if target is not None else None
        node.func = self.visit(node.func)
        node.args = [self.visit(a) for a in node.args]
        for kw in node.keywords:
            if kw.arg is not None and new_parameters is not None:
                kw.arg = new_parameters.get(kw.arg, kw.arg)
            kw.value = self.visit(kw.value)
        return node

    def _visit_class_assign_target(self, target: ast.expr) -> ast.expr:
        if isinstance(target, ast.Name):
            target.id = self.attributes.get(target.id, target.id)
            return target
        if isinstance(target, (ast.Tuple, ast.List)):
            target.elts = [self._visit_class_assign_target(e) for e in target.elts]
            return target
        if isinstance(target, ast.Starred):
            target.value = self._visit_class_assign_target(target.value)
            return target
        return self.visit(target)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        self.classes.append((self.file.key if len(self.scopes) == 1 else None, node.name))
        node.name = self._lookup(node.name)
        node.bases = [self.visit(b) for b in node.bases]
        node.keywords = [self.visit(k) for k in node.keywords]
        node.decorator_list = [self.visit(d) for d in node.decorator_list]
        # Inside class body:
        # - Private class-level attributes map through `attributes`.
        # - Non-method statements see names already bound in the class body (masking enclosing
        #   function locals/nested closures), while method bodies skip class scope per Python rules.
        bound_so_far: set[str] = set()
        new_body: list[ast.stmt] = []
        for stmt in node.body:
            stmt_bound = _collect_class_body_bound_names([stmt])
            cls_scope: dict[str, str] = {}
            cls_param_frame: dict[str, dict[str, str] | None] = {}
            nested = not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign))
            for bname in bound_so_far | stmt_bound if nested else bound_so_far:
                cls_scope[bname] = self.attributes.get(bname, bname)
                cls_param_frame[bname] = (
                    self.parameters.new_names.get((None, bname)) if self.fn_depth == 0 else None
                )

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                new_body.append(
                    self._visit_function(
                        stmt,
                        is_method=True,
                        header_scope=cls_scope,
                        header_param_frame=cls_param_frame,
                    )
                )
            elif isinstance(stmt, ast.Assign):
                for sub in ast.walk(stmt.value) if _is_slots(stmt) else ():
                    if isinstance(sub, ast.Constant) and sub.value in self.attributes:
                        sub.value = self.attributes[sub.value]
                        self.erased_priv_str_node_ids.add(id(sub))
                self.scopes.append(cls_scope)
                self.fn_param_scopes.append(cls_param_frame)
                stmt.value = self.visit(stmt.value)
                stmt.targets = [self._visit_class_assign_target(t) for t in stmt.targets]
                self.fn_param_scopes.pop()
                self.scopes.pop()
                new_body.append(stmt)
            elif isinstance(stmt, ast.ClassDef):
                self.scopes.append(cls_scope)
                self.fn_param_scopes.append(cls_param_frame)
                orig_cls_name = stmt.name
                visited_cls = self.visit_ClassDef(stmt)
                visited_cls.name = self.attributes.get(orig_cls_name, orig_cls_name)
                self.fn_param_scopes.pop()
                self.scopes.pop()
                new_body.append(visited_cls)
            else:
                self.scopes.append(cls_scope)
                self.fn_param_scopes.append(cls_param_frame)
                new_body.append(self.visit(stmt))
                self.fn_param_scopes.pop()
                self.scopes.pop()

            bound_so_far.update(stmt_bound)
        node.body = new_body
        self.classes.pop()
        return node

    def _rename_arguments(
        self, args: ast.arguments, mapping: dict[str, str]
    ) -> ast.arguments:
        args.defaults = [self.visit(d) for d in args.defaults]
        args.kw_defaults = [self.visit(d) if d is not None else None for d in args.kw_defaults]
        for a in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
            a.arg = mapping.get(a.arg, a.arg)
            a.annotation = None
        if args.vararg:
            args.vararg.arg = mapping.get(args.vararg.arg, args.vararg.arg)
            args.vararg.annotation = None
        if args.kwarg:
            args.kwarg.arg = mapping.get(args.kwarg.arg, args.kwarg.arg)
            args.kwarg.annotation = None
        return args

    def _visit_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        is_method: bool = False,
        header_scope: dict[str, str] | None = None,
        header_param_frame: dict[str, dict[str, str] | None] | None = None,
    ) -> ast.FunctionDef | ast.AsyncFunctionDef:
        from_callers = self._keywords_from_callers(node.name, is_method=is_method)
        new_parameters: dict[str, str] | None
        if is_method:
            function = self.classes[-1] if _is_maker(node) else (None, node.name)
            new_parameters = self.parameters.new_names.get(function) if self.fn_depth == 0 else None
            node.name = self.attributes.get(node.name, node.name)
        else:
            new_parameters = self.fn_param_scopes[-1].get(node.name)
            node.name = self._lookup(node.name)

        if header_scope is not None:
            self.scopes.append(header_scope)
        if header_param_frame is not None:
            self.fn_param_scopes.append(header_param_frame)
        try:
            node.decorator_list = [self.visit(d) for d in node.decorator_list]
        finally:
            if header_param_frame is not None:
                self.fn_param_scopes.pop()
            if header_scope is not None:
                self.scopes.pop()

        orig_arg_names = _iter_arg_names(node.args)
        globals_set, nonlocals_set, local_imports, local_names = _collect_scope_bindings(node.body)

        self.fn_depth += 1
        sfx = "" if self.fn_depth == 1 else f"d{self.fn_depth}_"

        # Determine which parameters can be alpha-renamed vs must preserve keyword names
        fn_map: dict[str, str] = {}
        preserved_in_scope: set[str] = set(globals_set) | set(nonlocals_set) | set(local_imports)

        if new_parameters is not None:
            fn_map.update(new_parameters)
        else:
            # Public function/method, escaping/ambiguous nested closure, or ambiguous private fn:
            # - posonlyargs, *vararg, **kwarg CANNOT be passed by keyword -> always alpha-renamed!
            # - args & kwonlyargs preserve keyword-callable parameter names (charged at ast.arg),
            #   unless every call is known and none uses the name as a keyword.
            renamed = list(node.args.posonlyargs)
            for a in [*node.args.args, *node.args.kwonlyargs]:
                if from_callers is not None and a.arg not in from_callers:
                    renamed.append(a)
                    continue
                preserved_in_scope.add(a.arg)
                fn_map[a.arg] = a.arg
            arg_idx = 0
            for a in renamed:
                while f"arg_{sfx}{arg_idx}" in preserved_in_scope:
                    arg_idx += 1
                fn_map[a.arg] = _LocalName(f"arg_{sfx}{arg_idx}")
                arg_idx += 1
            if node.args.vararg:
                while f"arg_{sfx}{arg_idx}" in preserved_in_scope:
                    arg_idx += 1
                fn_map[node.args.vararg.arg] = _LocalName(f"arg_{sfx}{arg_idx}")
                arg_idx += 1
            if node.args.kwarg:
                while f"arg_{sfx}{arg_idx}" in preserved_in_scope:
                    arg_idx += 1
                fn_map[node.args.kwarg.arg] = _LocalName(f"arg_{sfx}{arg_idx}")
                arg_idx += 1

        used_local_targets = set(fn_map.values()) | preserved_in_scope
        v_idx = 0
        for name in local_names:
            if name not in fn_map:
                while f"v_{sfx}{v_idx}" in used_local_targets:
                    v_idx += 1
                cand = _LocalName(f"v_{sfx}{v_idx}")
                fn_map[name] = cand
                used_local_targets.add(cand)
                v_idx += 1
        for g in globals_set:
            fn_map[g] = self.file.new_names.get(g, g)
        for li in local_imports:
            fn_map[li] = li
        for stmt in _own_scope(node.body):
            if isinstance(stmt, ast.ImportFrom):
                new_names = self._own_import(stmt)
                fn_map.update({a.name: new_names[a.name] for a in stmt.names if new_names and not a.asname})
        for nl in nonlocals_set:
            fn_map.pop(nl, None)

        nested_maps = _analyze_nested_fn_params(
            node.body,
            own_param_names=set(orig_arg_names),
            globals_set=globals_set,
            nonlocals_set=nonlocals_set,
            local_imports=local_imports,
            child_fn_depth=self.fn_depth + 1,
        )
        param_scope_frame: dict[str, dict[str, str] | None] = {}
        for bound_n in set(orig_arg_names) | set(local_names):
            param_scope_frame[bound_n] = None
        for g in globals_set | local_imports:
            param_scope_frame[g] = self.fn_param_scopes[0].get(g)
        for nested_n, pmap in nested_maps.items():
            param_scope_frame[nested_n] = pmap

        if header_scope is not None:
            self.scopes.append(header_scope)
        if header_param_frame is not None:
            self.fn_param_scopes.append(header_param_frame)
        try:
            node.args = self._rename_arguments(node.args, fn_map)
        finally:
            if header_param_frame is not None:
                self.fn_param_scopes.pop()
            if header_scope is not None:
                self.scopes.pop()
        self.scopes.append(fn_map)
        self.fn_param_scopes.append(param_scope_frame)
        node.body = [self.visit(s) for s in node.body]
        self.fn_param_scopes.pop()
        self.scopes.pop()
        self.fn_depth -= 1
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        return self._visit_function(node)  # type: ignore[return-value]

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
        return self._visit_function(node)  # type: ignore[return-value]

    def visit_Lambda(self, node: ast.Lambda) -> ast.Lambda:
        arg_names = _iter_arg_names(node.args)
        self.fn_depth += 1
        sfx = "" if self.fn_depth == 1 else f"d{self.fn_depth}_"
        # A lambda can be called by keyword. Keep the names that some call uses, and those of
        # keyword-only and defaulted arguments if we do not know every call.
        pos_and_reg = [*node.args.posonlyargs, *node.args.args]
        n_def = len(node.args.defaults)
        defaulted_nodes = pos_and_reg[len(pos_and_reg) - n_def :] if n_def > 0 else []
        reg_set = {id(a) for a in node.args.args}
        preserved_names = {a.arg for a in node.args.kwonlyargs} | {
            a.arg for a in defaulted_nodes if id(a) in reg_set
        }
        if self.file.is_basis:
            preserved_names &= self.parameters.loose
        preserved_names |= self.parameters.loose & {a.arg for a in node.args.args}
        lam_map: dict[str, str] = {}
        arg_idx = 0
        for name in arg_names:
            if name in preserved_names:
                lam_map[name] = name
            else:
                while f"arg_{sfx}{arg_idx}" in preserved_names:
                    arg_idx += 1
                lam_map[name] = _LocalName(f"arg_{sfx}{arg_idx}")
                arg_idx += 1
        # `(n := f(x))` inside a lambda binds a local of the lambda
        *_, assigned = _collect_scope_bindings([ast.Expr(node.body)])
        for i, name in enumerate(name for name in assigned if name not in lam_map):
            lam_map[name] = _LocalName(f"v_{sfx}{i}")
        node.args = self._rename_arguments(node.args, lam_map)
        self.scopes.append(lam_map)
        self.fn_param_scopes.append({name: None for name in lam_map})
        node.body = self.visit(node.body)
        self.fn_param_scopes.pop()
        self.scopes.pop()
        self.fn_depth -= 1
        return node

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> ast.ExceptHandler:
        if node.type is not None:
            node.type = self.visit(node.type)
        if node.name:
            node.name = self._lookup(node.name)
        node.body = [self.visit(s) for s in node.body]
        return node

    def visit_MatchAs(self, node: ast.MatchAs) -> ast.MatchAs:
        if node.pattern is not None:
            node.pattern = self.visit(node.pattern)
        if node.name:
            node.name = self._lookup(node.name)
        return node

    def visit_MatchStar(self, node: ast.MatchStar) -> ast.MatchStar:
        if node.name:
            node.name = self._lookup(node.name)
        return node

    def visit_MatchMapping(self, node: ast.MatchMapping) -> ast.MatchMapping:
        node.keys = [self.visit(k) for k in node.keys]
        node.patterns = [self.visit(p) for p in node.patterns]
        if node.rest:
            node.rest = self._lookup(node.rest)
        return node

    def visit_MatchClass(self, node: ast.MatchClass) -> ast.MatchClass:
        node.cls = self.visit(node.cls)
        node.patterns = [self.visit(p) for p in node.patterns]
        node.kwd_attrs = [self.attributes.get(a, a) for a in node.kwd_attrs]
        node.kwd_patterns = [self.visit(p) for p in node.kwd_patterns]
        return node

    def _visit_comp(
        self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> ast.AST:
        if node.generators:
            node.generators[0].iter = self.visit(node.generators[0].iter)
        targets = _collect_comp_targets(node.generators)
        self.comp_depth += 1
        sfx = "" if self.comp_depth == 1 else f"d{self.comp_depth}_"
        comp_map: dict[str, str] = {name: _LocalName(f"c_{sfx}{i}") for i, name in enumerate(targets)}
        self.scopes.append(comp_map)
        self.fn_param_scopes.append({name: None for name in targets})
        for idx, gen in enumerate(node.generators):
            if idx > 0:
                gen.iter = self.visit(gen.iter)
            gen.target = self.visit(gen.target)
            gen.ifs = [self.visit(cond) for cond in gen.ifs]
        if isinstance(node, ast.DictComp):
            node.key = self.visit(node.key)
            node.value = self.visit(node.value)
        else:
            node.elt = self.visit(node.elt)
        self.fn_param_scopes.pop()
        self.scopes.pop()
        self.comp_depth -= 1
        return node

    visit_ListComp = _visit_comp
    visit_SetComp = _visit_comp
    visit_DictComp = _visit_comp
    visit_GeneratorExp = _visit_comp


@dataclass(frozen=True)
class _ErasedPackageResult:
    sorted_paths: tuple[str, ...]
    trees_by_path: dict[str, ast.Module]
    text_by_path: dict[str, str]
    names: _PackageNames
    exported_by_mod: dict[str, frozenset[str]]  # after renaming
    priv_canon_names: frozenset[str]
    public_helpers: frozenset[str]
    erased_priv_str_ids_by_path: dict[str, frozenset[int]]
    num_norm_raises_by_path: dict[str, int]
    num_norm_strings_by_path: dict[str, int]
    star_import_paths: frozenset[str]

    def only(self, path: str) -> _ErasedPackageResult:
        """The same package with the name tables that a reader of one file needs."""
        tree = self.trees_by_path[path]
        written = {
            text
            for node in ast.walk(tree)
            for _, value in iter_fields(node)
            for text in (value if isinstance(value, list) else [value])
            if isinstance(text, str)
        }
        private = self.priv_canon_names & written
        return replace(
            self,
            priv_canon_names=private,
            public_helpers=frozenset(_collect_top_level_defs(tree)) - private,
        )


def _erase_package_asts(
    files: dict[str, str],
    *,
    public_api: frozenset[str] | set[str] | None = None,
    normalize_raises: bool = True,
    basis: str | None = None,
    reserved: frozenset[str] = frozenset(),
) -> _ErasedPackageResult:
    """Core Rule 1 erasure pipeline returning exact canonical ASTs & metadata for a package.

    `basis` is the path of a family's basis file. All its names are private to the family, except
    for those in `public_api`. So without a `public_api` we cannot tell, and it is an ordinary file.
    """
    sorted_paths = sorted(files.keys())
    pub_frozen = frozenset(public_api) if public_api is not None else None

    # Step 1: Parse & strip docstrings and annotations
    trees_by_path: dict[str, ast.Module] = {}
    for p in sorted_paths:
        t = _strip_docstrings_and_annotations(parse_source(files[p], p))
        assert isinstance(t, ast.Module)
        trees_by_path[p] = t

    names = _PackageNames(
        trees_by_path, pub_frozen or frozenset(), basis if pub_frozen is not None else None
    )

    # Step 2: Safe raise erasure (on stripped ASTs before renaming)
    num_norm_raises_by_path: dict[str, int] = {p: 0 for p in sorted_paths}
    num_norm_strings_by_path: dict[str, int] = {p: 0 for p in sorted_paths}
    star_import_paths: set[str] = {
        p
        for p in sorted_paths
        if any(
            isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
            for n in ast.walk(trees_by_path[p])
        )
    }
    if normalize_raises:
        safe_exc_by_path = _resolve_package_erasable_exceptions(trees_by_path, names)
        for p in sorted_paths:
            nr, ns = _erase_safe_raises_in_module(trees_by_path[p], safe_exc_by_path[p])
            num_norm_raises_by_path[p] = nr
            num_norm_strings_by_path[p] = ns

    # Step 3: Choose the new names and apply them
    for p in sorted_paths:
        names.files[p].variables = _function_variables(trees_by_path[p])
    top_level, attributes = _plan_renames(trees_by_path, names, pub_frozen, reserved)
    names.rename(top_level)
    parameters = _new_parameter_names(trees_by_path, names, attributes)

    canon_trees: dict[str, ast.Module] = {}
    texts: dict[str, str] = {}
    erased_priv_str_ids: dict[str, frozenset[int]] = {}

    for p in sorted_paths:
        canon = _PackageErasingCanonicalizer(names, names.files[p], attributes, parameters)
        new_tree = canon.visit(trees_by_path[p])
        assert isinstance(new_tree, ast.Module)
        ast.fix_missing_locations(new_tree)
        canon_trees[p] = new_tree
        texts[p] = write_source(new_tree, p)
        erased_priv_str_ids[p] = frozenset(canon.erased_priv_str_node_ids)

    # Post-rename exported symbols, private canonical names, and public helpers
    priv_canon_names = frozenset({*top_level.values(), *attributes.values()})
    exported_post: dict[str, frozenset[str]] = {
        file.key: frozenset(file.new_names.get(name, name) for name in file.exports)
        for file in names.files.values()
    }

    public_helpers: set[str] = set()
    for p in sorted_paths:
        for name in _collect_top_level_defs(canon_trees[p]):
            if name not in priv_canon_names:
                public_helpers.add(name)

    return _ErasedPackageResult(
        sorted_paths=tuple(sorted_paths),
        trees_by_path=canon_trees,
        text_by_path=texts,
        names=names,
        exported_by_mod=exported_post,
        priv_canon_names=priv_canon_names,
        public_helpers=frozenset(public_helpers),
        erased_priv_str_ids_by_path=erased_priv_str_ids,
        num_norm_raises_by_path=num_norm_raises_by_path,
        num_norm_strings_by_path=num_norm_strings_by_path,
        star_import_paths=frozenset(star_import_paths),
    )


def emit_erased_package(
    files: dict[str, str],
    *,
    public_api: frozenset[str] | set[str] | None = None,
    normalize_raises: bool = True,
    basis: str | None = None,
) -> dict[str, str]:
    """Emit the exact erased canonical executable Python package `{rel_path: erased_src}`.

    For a family, `basis` is the path of its basis file.
    """
    return _erase_package_asts(
        files, public_api=public_api, normalize_raises=normalize_raises, basis=basis
    ).text_by_path


def emit_erased_source(
    src: str,
    *,
    public_api: frozenset[str] | set[str] | None = None,
    normalize_raises: bool = True,
) -> str:
    """Emit the exact erased canonical executable Python source for a single module."""
    out = emit_erased_package(
        {"<module>.py": src}, public_api=public_api, normalize_raises=normalize_raises
    )
    return out["<module>.py"]


def canonicalize_module(
    src: str,
    *,
    public_api: frozenset[str] | set[str] | None = None,
) -> tuple[ast.Module, set[str]]:
    """Backwards-compatible single-module canonical AST helper."""
    erased = _erase_package_asts(
        {"<module>.py": src}, public_api=public_api, normalize_raises=False
    )
    tree = erased.trees_by_path["<module>.py"]
    helpers = set(_collect_top_level_defs(tree))
    return tree, helpers


# ----------------------------------------- Kraft-Verified Literal Entropy (ZERO LZ77)
def _is_special_float(val: float) -> bool:
    if math.isnan(val) or math.isinf(val):
        return True
    return val in SPECIAL_FINITE_FLOATS


def _kraft_float_bits(val: float) -> int:
    if _is_special_float(val):
        return 1 + SPECIAL_FLOAT_INDEX_BITS
    packed = struct.unpack("!Q", struct.pack("!d", abs(val)))[0]
    mant = packed & ((1 << 52) - 1)
    if mant == 0:
        sig_mant = 0
    else:
        trailing_zeros = (mant & -mant).bit_length() - 1
        sig_mant = 52 - trailing_zeros
    return min(2 + 64, 2 + 1 + 11 + 6 + sig_mant)


def _kraft_scalar_literal_bits(val: Any) -> int:
    if val is None or isinstance(val, bool) or val is Ellipsis:
        return LITERAL_TYPE_BITS["singleton"] + 2
    if isinstance(val, int):
        return LITERAL_TYPE_BITS["int"] + _zigzag_int_bits(val)
    if isinstance(val, float):
        return LITERAL_TYPE_BITS["float"] + _kraft_float_bits(val)
    if isinstance(val, complex):
        return (
            LITERAL_TYPE_BITS["complex"]
            + _kraft_float_bits(val.real)
            + _kraft_float_bits(val.imag)
        )
    if isinstance(val, str):
        raw = val.encode("utf-8", "surrogatepass")
        return LITERAL_TYPE_BITS["str"] + _elias_gamma_nonneg(len(raw)) + len(raw) * 8
    if isinstance(val, bytes):
        return LITERAL_TYPE_BITS["bytes"] + _elias_gamma_nonneg(len(val)) + len(val) * 8
    return LITERAL_TYPE_BITS["singleton"] + 2


def compute_kraft_literal_bits(
    canon: ast.Module, skip_const_ids: set[int] | frozenset[int] = frozenset()
) -> int:
    skip = frozenset(skip_const_ids)
    total = 0
    for node in ast.walk(canon):
        if isinstance(node, ast.Constant) and id(node) not in skip:
            total += _kraft_scalar_literal_bits(node.value)
    return total


# ----------------------------------------- Unified-Table Exact-Log2 AST-PCFG Coder
@dataclass
class _UnifiedScoreAccum:
    node_bits: float = 0.0
    list_len_bits: float = 0.0
    opt_bits: float = 0.0
    cat_bits: float = 0.0
    raw_field_bits: float = 0.0
    local_ref_bits: float = 0.0
    builtin_ref_bits: float = 0.0
    helper_ref_sites: int = 0
    priv_ref_sites: int = 0
    pkg_mod_ref_sites: int = 0
    ext_refs: int = 0
    ext_symbols: set[str] | None = None
    literal_bits: int = 0

    def __post_init__(self) -> None:
        if self.ext_symbols is None:
            self.ext_symbols = set()


def _collect_fn_local_names(fn_node: ast.AST) -> frozenset[str]:
    names: set[str] = set()
    if isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        for a in _iter_arg_names(fn_node.args):
            names.add(a)
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Name) and _is_local_canon(sub.id):
            names.add(sub.id)
        elif isinstance(sub, ast.ExceptHandler) and sub.name and _is_local_canon(sub.name):
            names.add(sub.name)
        elif isinstance(sub, (ast.MatchAs, ast.MatchStar)) and sub.name and _is_local_canon(sub.name):
            names.add(sub.name)
        elif isinstance(sub, ast.MatchMapping) and sub.rest and _is_local_canon(sub.rest):
            names.add(sub.rest)
    return frozenset(names)


def _walk_erased_tree_into_accum(
    acc: _UnifiedScoreAccum,
    erased: _ErasedPackageResult,
    path: str,
    *,
    is_package: bool,
    tree: ast.Module | None = None,
) -> None:
    """Walk one canonical erased AST, accumulating every structural, raw-field, literal, and
    symbol-reference cost into `acc` (sharing one unified symbol table across the package).

    `tree` is a part of the file at `path`, by default all of it.
    """
    assert acc.ext_symbols is not None
    ext_symbols = acc.ext_symbols
    file = erased.names.files[path]
    priv_canon_names = erased.priv_canon_names
    public_helpers = erased.public_helpers
    exported_by_mod = erased.exported_by_mod
    erased_priv_str_ids = erased.erased_priv_str_ids_by_path[path]

    def _charge_symbol_name(
        name: str, local_scope_vars: frozenset[str], scope_var_count: int
    ) -> None:
        if _is_local_canon(name) or name in local_scope_vars:
            acc.cat_bits += NAME_CATEGORY_BITS["local"]
            acc.local_ref_bits += math.log2(scope_var_count + 1)
        elif name in priv_canon_names:
            acc.cat_bits += NAME_CATEGORY_BITS["private"]
            acc.priv_ref_sites += 1
        elif name in public_helpers:
            acc.cat_bits += NAME_CATEGORY_BITS["helper"]
            acc.helper_ref_sites += 1
        elif name in BUILTIN_NAME_SET:
            acc.cat_bits += NAME_CATEGORY_BITS["builtin"]
            acc.builtin_ref_bits += BUILTIN_INDEX_BITS_EXACT
        else:
            acc.cat_bits += NAME_CATEGORY_BITS["external"]
            ext_symbols.add(name)
            acc.ext_refs += 1

    def _charge_def_name(name: str, scope_var_count: int) -> None:
        if _is_local_canon(name):
            acc.cat_bits += NAME_CATEGORY_BITS["local"]
            acc.local_ref_bits += math.log2(scope_var_count + 1)
        elif name in priv_canon_names:
            acc.cat_bits += NAME_CATEGORY_BITS["private"]
            acc.priv_ref_sites += 1
        else:
            # Public function/class/method name preserved in erased code -> charged in ext table
            acc.cat_bits += NAME_CATEGORY_BITS["external"]
            ext_symbols.add(name)
            acc.ext_refs += 1

    def _charge_optional_local_binding(name: str | None, scope_var_count: int) -> None:
        acc.opt_bits += 1
        if name is not None:
            if _is_local_canon(name):
                acc.local_ref_bits += math.log2(scope_var_count + 1)
            elif name in priv_canon_names:
                acc.priv_ref_sites += 1
            else:
                ext_symbols.add(name)
                acc.ext_refs += 1

    def _measure(
        node: ast.AST,
        parent_type: str,
        parent_field: str,
        local_scope_vars: frozenset[str],
        scope_var_count: int,
        rel_import_target: str | None = None,
    ) -> None:
        node_type = type(node).__name__
        ctx = classify_parent_slot(parent_type, parent_field)
        acc.node_bits += BIGRAM_PCFG_BITS[ctx][node_type]

        # Enter function/lambda local scope for children
        child_local_vars = local_scope_vars
        child_scope_count = scope_var_count
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            fn_locals = _collect_fn_local_names(node)
            child_local_vars = local_scope_vars | fn_locals
            child_scope_count = max(1, len(child_local_vars))

        child_rel_target: str | None = None

        # ---- Explicit raw non-AST field encoding (100% field completeness) ----
        if isinstance(node, ast.Name):
            _charge_symbol_name(node.id, local_scope_vars, scope_var_count)

        elif isinstance(node, ast.Constant):
            if id(node) in erased_priv_str_ids:
                # Erased private attribute string inside __slots__ / getattr -> flat private index
                acc.priv_ref_sites += 1
            else:
                acc.literal_bits += _kraft_scalar_literal_bits(node.value)

        elif isinstance(node, ast.Attribute):
            if node.attr in priv_canon_names:
                acc.cat_bits += ATTR_CATEGORY_BITS["private"]
                acc.priv_ref_sites += 1
            elif (
                is_package
                and isinstance(node.value, ast.Name)
                and node.value.id in file.modules
                and node.attr in exported_by_mod[file.modules[node.value.id]]
            ):
                acc.cat_bits += ATTR_CATEGORY_BITS["pkg_internal"]
                acc.helper_ref_sites += 1
            else:
                acc.cat_bits += ATTR_CATEGORY_BITS["external"]
                ext_symbols.add(node.attr)
                acc.ext_refs += 1

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _charge_def_name(node.name, scope_var_count)

        elif isinstance(node, ast.arg):
            if _is_local_canon(node.arg):
                acc.opt_bits += 1  # "0": erased sequential local parameter
            else:
                acc.opt_bits += 1  # "1": preserved public parameter name -> charged in ext table
                ext_symbols.add(node.arg)
                acc.ext_refs += 1

        elif isinstance(node, ast.keyword):
            acc.opt_bits += 1  # presence of kw.arg (None => **kwargs)
            if node.arg is not None:
                if _is_local_canon(node.arg):
                    acc.opt_bits += 1  # "0": erased private keyword arg
                    acc.local_ref_bits += math.log2(max(2, scope_var_count + 1))
                else:
                    acc.opt_bits += 1  # "1": external/public keyword arg
                    ext_symbols.add(node.arg)
                    acc.ext_refs += 1

        elif isinstance(node, ast.ImportFrom):
            acc.raw_field_bits += _elias_gamma_nonneg(node.level)
            acc.opt_bits += 1  # presence of node.module
            if is_package and (node.level > 0 or erased.names.is_family):
                child_rel_target = erased.names.source_of(node, file)
                if child_rel_target is not None:
                    if node.module:
                        acc.opt_bits += 1  # "0": internal package module
                        acc.pkg_mod_ref_sites += 1
                elif node.module:
                    acc.opt_bits += 1  # "1": external module
                    ext_symbols.add(node.module)
                    acc.ext_refs += 1
            elif node.module:
                ext_symbols.add(node.module)
                acc.ext_refs += 1

        elif isinstance(node, ast.alias):
            if is_package and rel_import_target is not None:
                sub_mk = f"{rel_import_target}.{node.name}" if rel_import_target else node.name
                if node.name in priv_canon_names:
                    acc.cat_bits += ATTR_CATEGORY_BITS["private"]
                    acc.priv_ref_sites += 1
                elif (
                    node.name in exported_by_mod[rel_import_target]
                    or sub_mk in erased.names.keys
                ):
                    acc.cat_bits += ATTR_CATEGORY_BITS["pkg_internal"]
                    acc.helper_ref_sites += 1
                else:
                    acc.cat_bits += ATTR_CATEGORY_BITS["external"]
                    ext_symbols.add(node.name)
                    acc.ext_refs += 1
            else:
                ext_symbols.add(node.name)
                acc.ext_refs += 1
            acc.opt_bits += 1  # presence of asname
            if node.asname is not None:
                if node.asname in priv_canon_names:
                    acc.priv_ref_sites += 1
                elif node.asname in public_helpers:
                    acc.helper_ref_sites += 1
                else:
                    ext_symbols.add(node.asname)
                    acc.ext_refs += 1

        elif isinstance(node, ast.ExceptHandler):
            _charge_optional_local_binding(node.name, scope_var_count)

        elif isinstance(node, ast.Global):
            acc.list_len_bits += _elias_gamma_nonneg(len(node.names))
            for gname in node.names:
                _charge_symbol_name(gname, frozenset(), 1)

        elif isinstance(node, ast.Nonlocal):
            acc.list_len_bits += _elias_gamma_nonneg(len(node.names))
            for nlname in node.names:
                _charge_symbol_name(nlname, local_scope_vars, scope_var_count)

        elif isinstance(node, ast.FormattedValue):
            conv_bits = FORMATTED_VALUE_CONVERSION_BITS.get(node.conversion)
            if conv_bits is None:
                acc.raw_field_bits += 3.0 + _zigzag_int_bits(node.conversion)
            else:
                acc.raw_field_bits += conv_bits

        elif isinstance(node, ast.comprehension):
            acc.raw_field_bits += COMPREHENSION_IS_ASYNC_BITS[1 if node.is_async else 0]

        elif isinstance(node, ast.MatchSingleton):
            val = node.value
            if val is None:
                acc.raw_field_bits += MATCH_SINGLETON_BITS[None]
            elif val is True:
                acc.raw_field_bits += MATCH_SINGLETON_BITS[True]
            elif val is False:
                acc.raw_field_bits += MATCH_SINGLETON_BITS[False]
            else:
                acc.raw_field_bits += _kraft_scalar_literal_bits(val)

        elif isinstance(node, ast.MatchClass):
            acc.list_len_bits += _elias_gamma_nonneg(len(node.kwd_attrs))
            for kattr in node.kwd_attrs:
                if kattr in priv_canon_names:
                    acc.opt_bits += 1  # "0": package private attr
                    acc.priv_ref_sites += 1
                else:
                    acc.opt_bits += 1  # "1": external/public attr -> full ext table pricing
                    ext_symbols.add(kattr)
                    acc.ext_refs += 1

        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            _charge_optional_local_binding(node.name, scope_var_count)

        elif isinstance(node, ast.MatchMapping):
            _charge_optional_local_binding(node.rest, scope_var_count)

        elif _TYPE_PARAM_TYPES and isinstance(node, _TYPE_PARAM_TYPES):
            tname = getattr(node, "name", "")
            ext_symbols.add(tname)
            acc.ext_refs += 1

        elif _TYPE_ALIAS_CLS is not None and isinstance(node, _TYPE_ALIAS_CLS):
            _charge_symbol_name(node.name.id, local_scope_vars, scope_var_count)  # type: ignore[attr-defined]

        # ---- Walk child AST fields ----
        for field_name, field_val in iter_fields(node):
            if field_name in _ERASED_SYNTAX_FIELDS:
                continue
            if (node_type, field_name) in _ENCODED_RAW_FIELDS:
                continue

            if isinstance(field_val, list):
                n_items = len(field_val)
                if (
                    (node_type, field_name) in _NONEMPTY_STMT_LIST_SLOTS
                    or (node_type, field_name) in _NONEMPTY_TARGETS_SLOTS
                ) and n_items >= 1:
                    acc.list_len_bits += _elias_gamma_nonneg(n_items - 1)
                else:
                    acc.list_len_bits += _elias_gamma_nonneg(n_items)

                is_nullable_list = (node_type, field_name) in _NULLABLE_AST_LIST_SLOTS
                pass_rel = (
                    child_rel_target
                    if (node_type == "ImportFrom" and field_name == "names")
                    else None
                )
                # Default arguments of functions/lambdas are evaluated in the ENCLOSING scope!
                use_enclosing = isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
                ) and field_name in ("decorator_list",)
                c_vars = local_scope_vars if use_enclosing else child_local_vars
                c_cnt = scope_var_count if use_enclosing else child_scope_count

                for item in field_val:
                    if is_nullable_list:
                        acc.opt_bits += 1
                    if isinstance(item, ast.AST):
                        _measure(item, node_type, field_name, c_vars, c_cnt, pass_rel)
            elif isinstance(field_val, ast.AST):
                acc.opt_bits += 1
                _measure(field_val, node_type, field_name, child_local_vars, child_scope_count, None)
            elif field_val is None:
                acc.opt_bits += 1

    _measure(tree or erased.trees_by_path[path], "<ROOT>", "", frozenset(), 1, None)


def _finalize_accum_bits(
    acc: _UnifiedScoreAccum,
    *,
    num_priv: int,
    num_helpers: int,
    num_pkg_modules: int,
) -> tuple[float, float, float, float]:
    """Compute `(ast_bits_f, literal_bits_f, helper_ref_bits_f, total_bits_f)` with exact `math.log2`."""
    assert acc.ext_symbols is not None
    ext_syms = acc.ext_symbols
    ext_count = len(ext_syms)

    ext_table_bits = (
        _elias_gamma_nonneg(ext_count)
        + sum(len(s.encode("utf-8")) * 8 + _elias_gamma_nonneg(len(s.encode("utf-8"))) for s in ext_syms)
        if ext_count > 0
        else 0
    )
    ext_index_bits = acc.ext_refs * math.log2(ext_count + 1) if ext_count > 0 else 0.0

    priv_table_bits = _elias_gamma_nonneg(num_priv) if num_priv > 0 else 0
    priv_index_bits = acc.priv_ref_sites * math.log2(num_priv + 1) if num_priv > 0 else 0.0

    pkg_mod_bits = (
        acc.pkg_mod_ref_sites * math.log2(num_pkg_modules + 1)
        if num_pkg_modules > 0 and acc.pkg_mod_ref_sites > 0
        else 0.0
    )

    helper_ref_bits = (
        (_elias_gamma_nonneg(num_helpers) + acc.helper_ref_sites * math.log2(num_helpers + 1))
        if num_helpers > 0 and acc.helper_ref_sites > 0
        else 0.0
    )

    ast_bits_f = (
        acc.node_bits
        + acc.list_len_bits
        + acc.opt_bits
        + acc.cat_bits
        + acc.raw_field_bits
        + acc.local_ref_bits
        + acc.builtin_ref_bits
        + pkg_mod_bits
        + priv_table_bits
        + priv_index_bits
        + ext_table_bits
        + ext_index_bits
    )
    lit_bits_f = float(acc.literal_bits)
    total_bits_f = ast_bits_f + lit_bits_f + helper_ref_bits
    return ast_bits_f, lit_bits_f, helper_ref_bits, total_bits_f


# ----------------------------------------- Public Single-File & Package Scoring API
def count_significant_tokens(src: str) -> int:
    toks = tokenize.generate_tokens(io.StringIO(src).readline)
    return sum(1 for t in toks if t.type in SIGNIFICANT_TOKENS)


def count_ast_nodes(tree: ast.AST) -> int:
    return sum(1 for _ in ast.walk(tree))


@dataclass(frozen=True)
class ScoreReport:
    raw_bytes: int
    canon_ast_nodes: int
    canon_tokens: int
    # Raw (without raise-arg erasure) Kraft-verified bigram PCFG MDL
    bigram_pcfg_ast_bits: int
    kraft_literal_bits: int
    helper_ref_bits: int
    ast_bigram_pcfg_mdl_bits: int
    # Canonical erased executable Kraft-verified bigram PCFG MDL (official score)
    bigram_pcfg_ast_bits_errnorm: int
    kraft_literal_bits_errnorm: int
    helper_ref_bits_errnorm: int
    ast_bigram_pcfg_mdl_bits_errnorm: int
    # Exact unrounded float totals (no ceil(log2) cliffs)
    ast_bigram_pcfg_mdl_bits_exact: float
    ast_bigram_pcfg_mdl_bits_errnorm_exact: float
    # Diagnostics
    errnorm_enabled: bool
    errnorm_escape_reasons: tuple[str, ...]
    num_normalized_raise_args: int
    num_normalized_raise_strings: int
    smuggling_flags: tuple[str, ...]
    num_helpers: int
    num_helper_refs: int
    num_private_symbols: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["errnorm_escape_reasons"] = list(self.errnorm_escape_reasons)
        d["smuggling_flags"] = list(self.smuggling_flags)
        return d


def _file_report(
    src: str,
    raw: _ErasedPackageResult,
    norm: _ErasedPackageResult,
    path: str,
    flags: tuple[str, ...],
    *,
    is_package: bool,
) -> ScoreReport:
    """Price one file on its own, before (`raw`) and after (`norm`) raise-argument erasure."""

    def _price(erased: _ErasedPackageResult) -> tuple[_UnifiedScoreAccum, tuple[float, ...]]:
        acc = _UnifiedScoreAccum()
        _walk_erased_tree_into_accum(acc, erased, path, is_package=is_package)
        return acc, _finalize_accum_bits(
            acc,
            num_priv=len(erased.priv_canon_names),
            num_helpers=len(erased.public_helpers),
            num_pkg_modules=len(erased.names.keys) if is_package else 0,
        )

    _, (ast_raw_f, lit_raw_f, hlp_raw_f, tot_raw_f) = _price(raw)
    acc_norm, (ast_norm_f, lit_norm_f, hlp_norm_f, tot_norm_f) = _price(norm)
    has_star = path in norm.star_import_paths
    return ScoreReport(
        raw_bytes=len(src.encode("utf-8")),
        canon_ast_nodes=count_ast_nodes(norm.trees_by_path[path]),
        canon_tokens=count_significant_tokens(norm.text_by_path[path]),
        bigram_pcfg_ast_bits=round(ast_raw_f),
        kraft_literal_bits=round(lit_raw_f),
        helper_ref_bits=round(hlp_raw_f),
        ast_bigram_pcfg_mdl_bits=math.ceil(tot_raw_f),
        bigram_pcfg_ast_bits_errnorm=round(ast_norm_f),
        kraft_literal_bits_errnorm=round(lit_norm_f),
        helper_ref_bits_errnorm=round(hlp_norm_f),
        ast_bigram_pcfg_mdl_bits_errnorm=math.ceil(tot_norm_f),
        ast_bigram_pcfg_mdl_bits_exact=round(tot_raw_f, 6),
        ast_bigram_pcfg_mdl_bits_errnorm_exact=round(tot_norm_f, 6),
        errnorm_enabled=not has_star,
        errnorm_escape_reasons=("star_import_shadowing",) if has_star else (),
        num_normalized_raise_args=norm.num_norm_raises_by_path[path],
        num_normalized_raise_strings=norm.num_norm_strings_by_path[path],
        smuggling_flags=flags,
        num_helpers=len(norm.public_helpers),
        num_helper_refs=acc_norm.helper_ref_sites,
        num_private_symbols=len(norm.priv_canon_names),
    )


@dataclass(frozen=True)
class PreparedSource:
    """A parsed submission. Score, audit, and stage the same normalized program."""

    files: dict[str, str]
    raw: _ErasedPackageResult
    erased: _ErasedPackageResult
    flags: dict[str, list[str]]

    def module(self) -> ScoreReport:
        (key,) = self.files
        return _file_report(
            self.files[key], self.raw, self.erased, key, tuple(self.flags[key]), is_package=False
        )

    def package(self) -> PackageScoreReport:
        return _package_report(self)

    def family(self, basis_file: str, member_modules: Sequence[str]) -> FamilyScoreReport:
        return _family_report(self, basis_file, member_modules)


def audit_entry(
    files: dict[str, str],
    *,
    allowed_imports: frozenset[str] | set[str] | None,
    basis: str | None,
) -> dict[str, list[str]]:
    """A member is priced given only the basis. It may never import another member."""
    if basis is None:
        return audit_files(files, allowed_imports=allowed_imports)
    return {
        path: audit_smuggling(
            text, allowed_imports=allowed_imports,
            library={basis: files[basis]} if path != basis and basis in files else None,
        )
        for path, text in files.items()
    }


def prepare_source(
    files: dict[str, str],
    *,
    allowed_imports: frozenset[str] | set[str] | None = None,
    public_api: frozenset[str] | set[str] | None = None,
    basis: str | None = None,
) -> PreparedSource:
    raw = _erase_package_asts(files, public_api=public_api, normalize_raises=False, basis=basis)
    erased = _erase_package_asts(files, public_api=public_api, basis=basis)
    flags = audit_entry(erased.text_by_path, allowed_imports=allowed_imports, basis=basis)
    return PreparedSource(files, raw, erased, flags)


def score_source(
    src: str,
    *,
    allowed_imports: frozenset[str] | set[str] | None = None,
    public_api: frozenset[str] | set[str] | None = None,
) -> ScoreReport:
    """Compute Kraft-verified v2 tree-bigram PCFG MDL + smuggling lint for a single module."""
    return prepare_source(
        {"<module>.py": src}, allowed_imports=allowed_imports, public_api=public_api
    ).module()


@dataclass(frozen=True)
class PackageScoreReport:
    num_files: int
    file_paths: tuple[str, ...]
    manifest_bits: int
    package_symbol_count: int
    per_file: dict[str, ScoreReport]
    total_raw_bytes: int
    total_canon_ast_nodes: int
    total_canon_tokens: int
    total_bigram_pcfg_ast_bits: int
    total_kraft_literal_bits: int
    total_helper_ref_bits: int
    total_ast_bigram_pcfg_mdl_bits: int
    total_bigram_pcfg_ast_bits_errnorm: int
    total_kraft_literal_bits_errnorm: int
    total_helper_ref_bits_errnorm: int
    total_ast_bigram_pcfg_mdl_bits_errnorm: int
    total_ast_bigram_pcfg_mdl_bits_exact: float
    total_ast_bigram_pcfg_mdl_bits_errnorm_exact: float
    package_errnorm_enabled: bool
    package_errnorm_escape_reasons: tuple[str, ...]
    smuggling_flags_by_file: dict[str, tuple[str, ...]]
    all_smuggling_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_files": self.num_files,
            "file_paths": list(self.file_paths),
            "manifest_bits": self.manifest_bits,
            "package_symbol_count": self.package_symbol_count,
            "per_file": {k: v.to_dict() for k, v in self.per_file.items()},
            "total_raw_bytes": self.total_raw_bytes,
            "total_canon_ast_nodes": self.total_canon_ast_nodes,
            "total_canon_tokens": self.total_canon_tokens,
            "total_bigram_pcfg_ast_bits": self.total_bigram_pcfg_ast_bits,
            "total_kraft_literal_bits": self.total_kraft_literal_bits,
            "total_helper_ref_bits": self.total_helper_ref_bits,
            "total_ast_bigram_pcfg_mdl_bits": self.total_ast_bigram_pcfg_mdl_bits,
            "total_bigram_pcfg_ast_bits_errnorm": self.total_bigram_pcfg_ast_bits_errnorm,
            "total_kraft_literal_bits_errnorm": self.total_kraft_literal_bits_errnorm,
            "total_helper_ref_bits_errnorm": self.total_helper_ref_bits_errnorm,
            "total_ast_bigram_pcfg_mdl_bits_errnorm": self.total_ast_bigram_pcfg_mdl_bits_errnorm,
            "total_ast_bigram_pcfg_mdl_bits_exact": self.total_ast_bigram_pcfg_mdl_bits_exact,
            "total_ast_bigram_pcfg_mdl_bits_errnorm_exact": self.total_ast_bigram_pcfg_mdl_bits_errnorm_exact,
            "package_errnorm_enabled": self.package_errnorm_enabled,
            "package_errnorm_escape_reasons": list(self.package_errnorm_escape_reasons),
            "smuggling_flags_by_file": {k: list(v) for k, v in self.smuggling_flags_by_file.items()},
            "all_smuggling_flags": list(self.all_smuggling_flags),
        }


def compute_package_manifest_bits(sorted_paths: list[str]) -> int:
    """Exact Kraft-valid prefix code for a multi-file package manifest."""
    bits = _elias_gamma_nonneg(len(sorted_paths))
    for p in sorted_paths:
        raw = p.encode("utf-8")
        bits += _elias_gamma_nonneg(len(raw)) + len(raw) * 8
    return bits


def score_package(
    files: dict[str, str],
    *,
    allowed_imports: frozenset[str] | set[str] | None = None,
    public_api: frozenset[str] | set[str] | None = None,
    basis: str | None = None,
) -> PackageScoreReport:
    """Score a multi-file Python package with ONE unified symbol table and exact `math.log2`.

    For a family, `basis` is the path of its basis file.
    """
    return prepare_source(
        files, allowed_imports=allowed_imports, public_api=public_api, basis=basis
    ).package()


def _package_report(prepared: PreparedSource) -> PackageScoreReport:
    files, flags_by_path = prepared.files, prepared.flags
    erased_raw, erased_norm = prepared.raw, prepared.erased
    sorted_paths = list(erased_norm.sorted_paths)
    manifest_bits = compute_package_manifest_bits(sorted_paths)

    acc_pkg_raw = _UnifiedScoreAccum()
    acc_pkg_norm = _UnifiedScoreAccum()

    per_file: dict[str, ScoreReport] = {}
    flags_by_file: dict[str, tuple[str, ...]] = {}
    all_flags: list[str] = []

    for p in sorted_paths:
        # Accumulate into unified package-wide tables
        _walk_erased_tree_into_accum(acc_pkg_raw, erased_raw, p, is_package=True)
        _walk_erased_tree_into_accum(acc_pkg_norm, erased_norm, p, is_package=True)

        # Standalone per-file diagnostic report (total uses unified package tables below!)
        flags_by_file[p] = tuple(flags_by_path[p])
        all_flags.extend(f"{p}:{fl}" for fl in flags_by_file[p])
        per_file[p] = _file_report(
            files[p], erased_raw, erased_norm, p, flags_by_file[p], is_package=True
        )

    pkg_ast_raw_f, pkg_lit_raw_f, pkg_hlp_raw_f, pkg_tot_raw_f = _finalize_accum_bits(
        acc_pkg_raw,
        num_priv=len(erased_raw.priv_canon_names),
        num_helpers=len(erased_raw.public_helpers),
        num_pkg_modules=len(erased_raw.names.keys),
    )
    pkg_ast_norm_f, pkg_lit_norm_f, pkg_hlp_norm_f, pkg_tot_norm_f = _finalize_accum_bits(
        acc_pkg_norm,
        num_priv=len(erased_norm.priv_canon_names),
        num_helpers=len(erased_norm.public_helpers),
        num_pkg_modules=len(erased_norm.names.keys),
    )

    total_raw_exact = manifest_bits + pkg_tot_raw_f
    total_norm_exact = manifest_bits + pkg_tot_norm_f
    pkg_symbol_count = (
        len(erased_norm.public_helpers)
        + len(erased_norm.priv_canon_names)
        + len(erased_norm.names.keys)
    )

    pkg_star_reasons = tuple(
        sorted(f"{p}:star_import_shadowing" for p in erased_norm.star_import_paths)
    )
    return PackageScoreReport(
        num_files=len(sorted_paths),
        file_paths=tuple(sorted_paths),
        manifest_bits=manifest_bits,
        package_symbol_count=pkg_symbol_count,
        per_file=per_file,
        total_raw_bytes=sum(r.raw_bytes for r in per_file.values()),
        total_canon_ast_nodes=sum(r.canon_ast_nodes for r in per_file.values()),
        total_canon_tokens=sum(r.canon_tokens for r in per_file.values()),
        total_bigram_pcfg_ast_bits=round(pkg_ast_raw_f),
        total_kraft_literal_bits=round(pkg_lit_raw_f),
        total_helper_ref_bits=round(pkg_hlp_raw_f),
        total_ast_bigram_pcfg_mdl_bits=math.ceil(total_raw_exact),
        total_bigram_pcfg_ast_bits_errnorm=round(pkg_ast_norm_f),
        total_kraft_literal_bits_errnorm=round(pkg_lit_norm_f),
        total_helper_ref_bits_errnorm=round(pkg_hlp_norm_f),
        total_ast_bigram_pcfg_mdl_bits_errnorm=math.ceil(total_norm_exact),
        total_ast_bigram_pcfg_mdl_bits_exact=round(total_raw_exact, 6),
        total_ast_bigram_pcfg_mdl_bits_errnorm_exact=round(total_norm_exact, 6),
        package_errnorm_enabled=len(pkg_star_reasons) == 0,
        package_errnorm_escape_reasons=pkg_star_reasons,
        smuggling_flags_by_file=flags_by_file,
        all_smuggling_flags=tuple(sorted(all_flags)),
    )


# ----------------------------------------- Frozen-Base Conditional Extension Code (Astra)
@dataclass(frozen=True)
class ConditionalExtensionReport:
    conditional_mdl_bits: int
    conditional_mdl_bits_exact: float
    standalone_mdl_bits: int
    ast_bits: float
    literal_bits: int
    base_ref_bits: float
    new_symbol_bits: float
    base_dict_size: int
    num_base_refs: int
    referenced_base_symbols: tuple[str, ...]
    private_base_refs: tuple[str, ...]
    ext_canon_ast_nodes: int
    ext_canon_tokens: int
    ext_had_leading_docstring: bool
    ext_smuggling_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["referenced_base_symbols"] = list(self.referenced_base_symbols)
        d["private_base_refs"] = list(self.private_base_refs)
        d["ext_smuggling_flags"] = list(self.ext_smuggling_flags)
        return d


def _extract_frozen_base_dictionary(
    base_files: dict[str, str],
    *,
    public_api: frozenset[str] | set[str] | None = None,
) -> tuple[frozenset[str], frozenset[str]]:
    """Extract `(frozen_public_symbols, base_private_symbols)` from a base library/package.

    `frozen_public_symbols` contains:
    - All declared `public_api` names (if given),
    - All non-private top-level definitions (functions, classes, exported primitives, constants),
    - All non-private public methods/attributes defined on exported classes,
    - Internal package module names (excluding `__init__` and private modules).

    `base_private_symbols` is returned purely for diagnostic logging (`private_base_refs`) and
    is NOT granted a frozen-base discount.
    """
    public_syms: set[str] = set(public_api) if public_api is not None else set()
    private_syms: set[str] = set()

    for rel_path in sorted(base_files.keys()):
        mk, _ = path_to_mod_key(rel_path)
        for part in mk.split("."):
            if part and not part.startswith("_"):
                public_syms.add(part)

        tree = parse_source(base_files[rel_path])
        assert isinstance(tree, ast.Module)
        for name in _collect_top_level_defs(tree):
            if is_private_name(name):
                private_syms.add(name)
            else:
                public_syms.add(name)

        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef):
                if is_private_name(stmt.name):
                    private_syms.add(stmt.name)
                for m in stmt.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if is_private_name(m.name):
                            private_syms.add(m.name)
                        elif not is_dunder_name(m.name):
                            public_syms.add(m.name)
                    elif isinstance(m, ast.Assign):
                        for t in m.targets:
                            if isinstance(t, ast.Name):
                                if is_private_name(t.id):
                                    private_syms.add(t.id)
                                elif not is_dunder_name(t.id):
                                    public_syms.add(t.id)

    # Never put Python builtins into the frozen base dictionary (builtins already have their own code)
    public_syms -= BUILTIN_NAME_SET
    return frozenset(public_syms), frozenset(private_syms)


def score_extension_conditional(
    base_files: dict[str, str] | str,
    ext_src: str,
    *,
    allowed_imports: frozenset[str] | set[str] | None = None,
    public_api: frozenset[str] | set[str] | None = None,
) -> ConditionalExtensionReport:
    """Frozen-base conditional extension code `L(ext | frozen base)`.

    Never re-prices `base_files`. Encodes ONLY `ext_src` (leading docstring & annotations
    stripped, safe raises erased, private ext symbols priced flat) referencing the frozen base
    symbol dictionary `D_base`, with an escape code for new symbols defined/used by `ext_src`.

    Exact zero-reference invariance: when `ext_src` makes 0 references to `D_base`, `|D_base|`
    multiplies 0 references, so the conditional score is bit-for-bit identical across ANY two
    base packages.
    """
    files_dict = {"<base>.py": base_files} if isinstance(base_files, str) else dict(base_files)
    report, _ = prepare_extension(
        files_dict, ext_src, allowed_imports=allowed_imports, public_api=public_api
    )
    return report


def prepare_extension(
    files_dict: dict[str, str],
    ext_src: str,
    *,
    allowed_imports: frozenset[str] | set[str] | None,
    public_api: frozenset[str] | set[str] | None,
) -> tuple[ConditionalExtensionReport, str]:
    """Price and audit an extension, reserving the names of the frozen base it runs with."""
    frozen_base_dict, base_priv_syms = _extract_frozen_base_dictionary(
        files_dict, public_api=public_api
    )

    ext_tree_raw = parse_source(ext_src)

    # Detect if raw ext_src reaches into base private attributes/names (diagnostic only)
    ext_priv_base_refs: set[str] = set()
    ext_top_defs_raw = set(_collect_top_level_defs(ext_tree_raw))
    for node in ast.walk(ext_tree_raw):
        if isinstance(node, ast.Attribute) and node.attr in base_priv_syms:
            ext_priv_base_refs.add(node.attr)
        elif (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in base_priv_syms
            and node.id not in ext_top_defs_raw
        ):
            ext_priv_base_refs.add(node.id)

    key = "<ext>.py"
    erased = _erase_package_asts({key: strip_leading_docstring(ext_src)}, reserved=base_priv_syms)
    text = erased.text_by_path[key]
    report = _conditional_report(
        erased, key, ext_src, known=frozen_base_dict,
        private_base_refs=tuple(sorted(ext_priv_base_refs)),
        flags=tuple(audit_smuggling(text, allowed_imports=allowed_imports, library=files_dict)),
    )
    return report, text


def _conditional_report(
    erased: _ErasedPackageResult,
    path: str,
    src: str,
    *,
    known: frozenset[str],
    private_base_refs: tuple[str, ...],
    flags: tuple[str, ...],
) -> ConditionalExtensionReport:
    """Price the erased file at `path` for a reader who already has the names in `known`."""
    frozen_base_dict = known
    tree = erased.trees_by_path[path]
    own = {*_collect_top_level_defs(tree), *_attributes_of_classes(tree)}
    priv_canon = erased.priv_canon_names - (known - own)
    erased_priv_str_ids = erased.erased_priv_str_ids_by_path[path]

    # Walk `tree` using the fixed prefix-free EXT_COND_CATEGORY_CODEWORDS
    node_bits = 0.0
    list_len_bits = 0.0
    opt_bits = 0.0
    cat_bits = 0.0
    raw_field_bits = 0.0
    local_ref_bits = 0.0
    builtin_ref_bits = 0.0
    literal_bits = 0
    priv_ref_sites = 0
    base_ref_sites = 0
    new_sym_refs = 0
    new_symbols: set[str] = set()
    referenced_base: set[str] = set()

    def _charge_ext_symbol(
        name: str, local_scope_vars: frozenset[str], scope_var_count: int, *, allow_base: bool
    ) -> None:
        nonlocal cat_bits, local_ref_bits, builtin_ref_bits
        nonlocal priv_ref_sites, base_ref_sites, new_sym_refs
        if _is_local_canon(name) or name in local_scope_vars:
            cat_bits += EXT_COND_CATEGORY_BITS["local"]
            local_ref_bits += math.log2(scope_var_count + 1)
        elif name in BUILTIN_NAME_SET:
            cat_bits += EXT_COND_CATEGORY_BITS["builtin"]
            builtin_ref_bits += BUILTIN_INDEX_BITS_EXACT
        elif name in priv_canon:
            cat_bits += EXT_COND_CATEGORY_BITS["ext_private"]
            priv_ref_sites += 1
        elif allow_base and name in frozen_base_dict:
            cat_bits += EXT_COND_CATEGORY_BITS["frozen_base"]
            base_ref_sites += 1
            referenced_base.add(name)
        else:
            cat_bits += EXT_COND_CATEGORY_BITS["ext_new"]
            new_symbols.add(name)
            new_sym_refs += 1

    def _charge_ext_attr_or_sym(name: str, *, allow_base: bool) -> None:
        nonlocal cat_bits, priv_ref_sites, base_ref_sites, new_sym_refs
        if name in priv_canon:
            cat_bits += ATTR_CATEGORY_BITS["private"]
            priv_ref_sites += 1
        elif allow_base and name in frozen_base_dict:
            cat_bits += ATTR_CATEGORY_BITS["pkg_internal"]
            base_ref_sites += 1
            referenced_base.add(name)
        else:
            cat_bits += ATTR_CATEGORY_BITS["external"]
            new_symbols.add(name)
            new_sym_refs += 1

    def _charge_opt_local(name: str | None, scope_var_count: int) -> None:
        nonlocal opt_bits, local_ref_bits, priv_ref_sites, new_sym_refs
        opt_bits += 1
        if name is not None:
            if _is_local_canon(name):
                local_ref_bits += math.log2(scope_var_count + 1)
            elif name in priv_canon:
                priv_ref_sites += 1
            else:
                new_symbols.add(name)
                new_sym_refs += 1

    def _walk(
        node: ast.AST,
        parent_type: str,
        parent_field: str,
        local_scope_vars: frozenset[str],
        scope_var_count: int,
    ) -> None:
        nonlocal node_bits, list_len_bits, opt_bits, cat_bits, raw_field_bits
        nonlocal local_ref_bits, literal_bits, priv_ref_sites, new_sym_refs

        node_type = type(node).__name__
        ctx = classify_parent_slot(parent_type, parent_field)
        node_bits += BIGRAM_PCFG_BITS[ctx][node_type]

        child_local_vars = local_scope_vars
        child_scope_count = scope_var_count
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            fn_locals = _collect_fn_local_names(node)
            child_local_vars = local_scope_vars | fn_locals
            child_scope_count = max(1, len(child_local_vars))

        if isinstance(node, ast.Name):
            allow_b = isinstance(node.ctx, ast.Load)
            _charge_ext_symbol(node.id, local_scope_vars, scope_var_count, allow_base=allow_b)
        elif isinstance(node, ast.Constant):
            if id(node) in erased_priv_str_ids:
                priv_ref_sites += 1
            else:
                literal_bits += _kraft_scalar_literal_bits(node.value)
        elif isinstance(node, ast.Attribute):
            _charge_ext_attr_or_sym(node.attr, allow_base=True)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _charge_ext_symbol(node.name, local_scope_vars, scope_var_count, allow_base=False)
        elif isinstance(node, ast.arg):
            opt_bits += 1
            if not _is_local_canon(node.arg):
                new_symbols.add(node.arg)
                new_sym_refs += 1
        elif isinstance(node, ast.keyword):
            opt_bits += 1
            if node.arg is not None:
                opt_bits += 1
                if _is_local_canon(node.arg):
                    local_ref_bits += math.log2(max(2, scope_var_count + 1))
                else:
                    new_symbols.add(node.arg)
                    new_sym_refs += 1
        elif isinstance(node, ast.ImportFrom):
            raw_field_bits += _elias_gamma_nonneg(node.level)
            opt_bits += 1
            if node.module:
                _charge_ext_attr_or_sym(node.module, allow_base=True)
        elif isinstance(node, ast.alias):
            _charge_ext_attr_or_sym(node.name, allow_base=True)
            opt_bits += 1
            if node.asname is not None:
                if node.asname in priv_canon:
                    priv_ref_sites += 1
                else:
                    new_symbols.add(node.asname)
                    new_sym_refs += 1
        elif isinstance(node, ast.ExceptHandler):
            _charge_opt_local(node.name, scope_var_count)
        elif isinstance(node, ast.Global):
            list_len_bits += _elias_gamma_nonneg(len(node.names))
            for gname in node.names:
                _charge_ext_symbol(gname, frozenset(), 1, allow_base=False)
        elif isinstance(node, ast.Nonlocal):
            list_len_bits += _elias_gamma_nonneg(len(node.names))
            for nlname in node.names:
                _charge_ext_symbol(nlname, local_scope_vars, scope_var_count, allow_base=False)
        elif isinstance(node, ast.FormattedValue):
            conv_bits = FORMATTED_VALUE_CONVERSION_BITS.get(node.conversion)
            raw_field_bits += (
                conv_bits if conv_bits is not None else 3.0 + _zigzag_int_bits(node.conversion)
            )
        elif isinstance(node, ast.comprehension):
            raw_field_bits += COMPREHENSION_IS_ASYNC_BITS[1 if node.is_async else 0]
        elif isinstance(node, ast.MatchSingleton):
            val = node.value
            if val is None:
                raw_field_bits += MATCH_SINGLETON_BITS[None]
            elif val is True:
                raw_field_bits += MATCH_SINGLETON_BITS[True]
            elif val is False:
                raw_field_bits += MATCH_SINGLETON_BITS[False]
            else:
                raw_field_bits += _kraft_scalar_literal_bits(val)
        elif isinstance(node, ast.MatchClass):
            list_len_bits += _elias_gamma_nonneg(len(node.kwd_attrs))
            for kattr in node.kwd_attrs:
                _charge_ext_attr_or_sym(kattr, allow_base=True)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            _charge_opt_local(node.name, scope_var_count)
        elif isinstance(node, ast.MatchMapping):
            _charge_opt_local(node.rest, scope_var_count)
        elif _TYPE_PARAM_TYPES and isinstance(node, _TYPE_PARAM_TYPES):
            new_symbols.add(getattr(node, "name", ""))
            new_sym_refs += 1
        elif _TYPE_ALIAS_CLS is not None and isinstance(node, _TYPE_ALIAS_CLS):
            _charge_ext_symbol(node.name.id, local_scope_vars, scope_var_count, allow_base=False)  # type: ignore[attr-defined]

        for field_name, field_val in iter_fields(node):
            if field_name in _ERASED_SYNTAX_FIELDS:
                continue
            if (node_type, field_name) in _ENCODED_RAW_FIELDS:
                continue
            if isinstance(field_val, list):
                n_items = len(field_val)
                if (
                    (node_type, field_name) in _NONEMPTY_STMT_LIST_SLOTS
                    or (node_type, field_name) in _NONEMPTY_TARGETS_SLOTS
                ) and n_items >= 1:
                    list_len_bits += _elias_gamma_nonneg(n_items - 1)
                else:
                    list_len_bits += _elias_gamma_nonneg(n_items)
                is_nullable = (node_type, field_name) in _NULLABLE_AST_LIST_SLOTS
                use_enclosing = isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
                ) and field_name in ("decorator_list",)
                c_vars = local_scope_vars if use_enclosing else child_local_vars
                c_cnt = scope_var_count if use_enclosing else child_scope_count
                for item in field_val:
                    if is_nullable:
                        opt_bits += 1
                    if isinstance(item, ast.AST):
                        _walk(item, node_type, field_name, c_vars, c_cnt)
            elif isinstance(field_val, ast.AST):
                opt_bits += 1
                _walk(field_val, node_type, field_name, child_local_vars, child_scope_count)
            elif field_val is None:
                opt_bits += 1

    _walk(tree, "<ROOT>", "", frozenset(), 1)

    # Zero-reference invariance: when base_ref_sites == 0, base_dict_size contributes EXACTLY 0.0!
    base_dict_size = len(frozen_base_dict)
    base_ref_bits = (
        base_ref_sites * math.log2(base_dict_size + 1) if base_ref_sites > 0 else 0.0
    )

    num_priv = len(priv_canon)
    priv_bits = (
        (_elias_gamma_nonneg(num_priv) + priv_ref_sites * math.log2(num_priv + 1))
        if num_priv > 0
        else 0.0
    )

    num_new = len(new_symbols)
    new_table_bits = (
        _elias_gamma_nonneg(num_new)
        + sum(len(s.encode("utf-8")) * 8 + _elias_gamma_nonneg(len(s.encode("utf-8"))) for s in new_symbols)
        if num_new > 0
        else 0
    )
    new_index_bits = new_sym_refs * math.log2(num_new + 1) if num_new > 0 else 0.0
    new_symbol_bits = new_table_bits + new_index_bits + priv_bits

    ast_bits_f = (
        node_bits
        + list_len_bits
        + opt_bits
        + cat_bits
        + raw_field_bits
        + local_ref_bits
        + builtin_ref_bits
    )
    total_exact = ast_bits_f + literal_bits + base_ref_bits + new_symbol_bits

    clean_src = strip_leading_docstring(src)
    return ConditionalExtensionReport(
        conditional_mdl_bits=math.ceil(total_exact),
        conditional_mdl_bits_exact=round(total_exact, 6),
        standalone_mdl_bits=score_source(clean_src).ast_bigram_pcfg_mdl_bits_errnorm,
        ast_bits=round(ast_bits_f, 6),
        literal_bits=literal_bits,
        base_ref_bits=round(base_ref_bits, 6),
        new_symbol_bits=round(new_symbol_bits, 6),
        base_dict_size=base_dict_size,
        num_base_refs=base_ref_sites,
        referenced_base_symbols=tuple(sorted(referenced_base)),
        private_base_refs=private_base_refs,
        ext_canon_ast_nodes=count_ast_nodes(tree),
        ext_canon_tokens=count_significant_tokens(erased.text_by_path[path]),
        ext_had_leading_docstring=clean_src != src,
        ext_smuggling_flags=flags,
    )


# ----------------------------------------- Backwards-Compatible Joint Delta Diagnostic
@dataclass(frozen=True)
class ExtensionDeltaReport:
    base: ScoreReport
    combined: ScoreReport
    conditional: ConditionalExtensionReport
    ext_had_leading_docstring: bool
    ext_smuggling_flags: tuple[str, ...]
    delta_ast_bigram_pcfg_mdl_bits_errnorm: int
    delta_ast_bigram_pcfg_mdl_bits: int
    delta_bigram_pcfg_ast_bits_errnorm: int
    delta_kraft_literal_bits_errnorm: int
    delta_helper_ref_bits_errnorm: int
    delta_canon_ast_nodes: int
    delta_canon_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "base": self.base.to_dict(),
            "combined": self.combined.to_dict(),
            "conditional": self.conditional.to_dict(),
            "ext_had_leading_docstring": self.ext_had_leading_docstring,
            "ext_smuggling_flags": list(self.ext_smuggling_flags),
            "delta_ast_bigram_pcfg_mdl_bits_errnorm": self.delta_ast_bigram_pcfg_mdl_bits_errnorm,
            "delta_ast_bigram_pcfg_mdl_bits": self.delta_ast_bigram_pcfg_mdl_bits,
            "delta_bigram_pcfg_ast_bits_errnorm": self.delta_bigram_pcfg_ast_bits_errnorm,
            "delta_kraft_literal_bits_errnorm": self.delta_kraft_literal_bits_errnorm,
            "delta_helper_ref_bits_errnorm": self.delta_helper_ref_bits_errnorm,
            "delta_canon_ast_nodes": self.delta_canon_ast_nodes,
            "delta_canon_tokens": self.delta_canon_tokens,
        }


def score_extension_delta(
    core_src: str,
    ext_src: str,
    *,
    allowed_imports: frozenset[str] | set[str] | None = None,
    public_api: frozenset[str] | set[str] | None = None,
) -> ExtensionDeltaReport:
    """Backwards-compatible joint-rewrite diagnostic wrapper (also includes `conditional`)."""
    cond = score_extension_conditional(
        core_src, ext_src, allowed_imports=allowed_imports, public_api=public_api
    )
    clean_ext = strip_leading_docstring(ext_src)
    combined_src = (
        core_src.rstrip() + "\n\n" + clean_ext.lstrip() if clean_ext.strip() else core_src
    )
    base_rep = score_source(core_src, allowed_imports=allowed_imports, public_api=public_api)
    comb_rep = score_source(combined_src, allowed_imports=allowed_imports, public_api=public_api)

    return ExtensionDeltaReport(
        base=base_rep,
        combined=comb_rep,
        conditional=cond,
        ext_had_leading_docstring=cond.ext_had_leading_docstring,
        ext_smuggling_flags=cond.ext_smuggling_flags,
        delta_ast_bigram_pcfg_mdl_bits_errnorm=(
            comb_rep.ast_bigram_pcfg_mdl_bits_errnorm - base_rep.ast_bigram_pcfg_mdl_bits_errnorm
        ),
        delta_ast_bigram_pcfg_mdl_bits=(
            comb_rep.ast_bigram_pcfg_mdl_bits - base_rep.ast_bigram_pcfg_mdl_bits
        ),
        delta_bigram_pcfg_ast_bits_errnorm=(
            comb_rep.bigram_pcfg_ast_bits_errnorm - base_rep.bigram_pcfg_ast_bits_errnorm
        ),
        delta_kraft_literal_bits_errnorm=(
            comb_rep.kraft_literal_bits_errnorm - base_rep.kraft_literal_bits_errnorm
        ),
        delta_helper_ref_bits_errnorm=(
            comb_rep.helper_ref_bits_errnorm - base_rep.helper_ref_bits_errnorm
        ),
        delta_canon_ast_nodes=comb_rep.canon_ast_nodes - base_rep.canon_ast_nodes,
        delta_canon_tokens=comb_rep.canon_tokens - base_rep.canon_tokens,
    )


# ----------------------------------------- Cross-Module Structural Redundancy Miner
@dataclass(frozen=True)
class CrossModuleRedundancyFinding:
    kind: str  # "exact_subtree" | "param_motif" | "stmt_ngram"
    occurrences: int
    distinct_files: int
    distinct_scopes: int
    files: tuple[str, ...]
    locations: tuple[str, ...]
    skeleton_nodes: int
    hole_count: int
    unit_bits_est: int
    estimated_global_savings_bits: int
    template_preview: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["files"] = list(self.files)
        d["locations"] = list(self.locations)
        return d


def _subtree_bigram_pcfg_estimate(lgg_nodes: list[ast.AST]) -> int:
    bits = 0

    def _walk(node: ast.AST, parent_type: str, parent_field: str) -> None:
        nonlocal bits
        if isinstance(node, ast.Name) and node.id.startswith("__H") and node.id.endswith("__"):
            return
        ntype = type(node).__name__
        ctx = classify_parent_slot(parent_type, parent_field)
        bits += BIGRAM_PCFG_BITS[ctx][ntype]
        if isinstance(node, ast.Name):
            bits += 4
        elif isinstance(node, ast.Attribute):
            bits += 6
        elif isinstance(node, ast.Constant):
            bits += _kraft_scalar_literal_bits(node.value)
        for fname, fval in iter_fields(node):
            if fname in _ERASED_SYNTAX_FIELDS:
                continue
            if isinstance(fval, list):
                bits += _elias_gamma_nonneg(len(fval))
                for item in fval:
                    if isinstance(item, ast.AST):
                        _walk(item, ntype, fname)
            elif isinstance(fval, ast.AST):
                bits += 1
                _walk(fval, ntype, fname)
            elif fval is None:
                bits += 1

    for root in lgg_nodes:
        parent_t = "Module" if isinstance(root, ast.stmt) else "Expr"
        parent_f = "body" if isinstance(root, ast.stmt) else "value"
        _walk(root, parent_t, parent_f)
    return bits


def _skeleton_key(nodes: list[ast.AST], *, abstract_leaves: bool) -> str:
    var_map: dict[str, str] = {}

    def _v(name: str) -> str:
        if name in BUILTIN_NAME_SET or name in ("self", "cls"):
            return name
        if name not in var_map:
            var_map[name] = f"$v{len(var_map)}"
        return var_map[name]

    parts: list[str] = []

    def _ser(n: ast.AST) -> None:
        t = type(n).__name__
        if isinstance(n, ast.Name):
            if abstract_leaves:
                parts.append(f"N({_v(n.id)})")
            else:
                parts.append(f"N({n.id if n.id in BUILTIN_NAME_SET else _v(n.id)})")
            return
        if isinstance(n, ast.Constant):
            if abstract_leaves:
                parts.append(f"C({type(n.value).__name__})")
            else:
                parts.append(f"C({type(n.value).__name__}:{n.value!r})")
            return
        if isinstance(n, ast.Attribute):
            parts.append("A(")
            _ser(n.value)
            parts.append(",?)" if abstract_leaves else f",{n.attr})")
            return
        parts.append(t)
        parts.append("(")
        for fname, fval in iter_fields(n):
            if fname in _ERASED_SYNTAX_FIELDS:
                continue
            if isinstance(fval, list):
                parts.append(f"{fname}=[")
                for item in fval:
                    if isinstance(item, ast.AST):
                        _ser(item)
                        parts.append(",")
                parts.append("]")
            elif isinstance(fval, ast.AST):
                parts.append(f"{fname}=")
                _ser(fval)
                parts.append(",")
            elif fname in ("arg", "name") and isinstance(fval, str):
                parts.append(f"{fname}={_v(fval)},")
        parts.append(")")

    for nd in nodes:
        _ser(nd)
        parts.append(";")
    return "".join(parts)


def _anti_unify_preview(instances: list[list[ast.AST]]) -> tuple[str, int, list[ast.AST]]:
    holes: dict[tuple[Any, ...], str] = {}
    store_vars: dict[tuple[str, ...], str] = {}

    def _hole_for(vals: tuple[Any, ...]) -> ast.Name:
        if vals not in holes:
            holes[vals] = f"__H{len(holes)}__"
        return ast.Name(id=holes[vals], ctx=ast.Load())

    def _lgg_node(nodes: list[ast.AST]) -> ast.AST:
        n0 = nodes[0]
        if isinstance(n0, ast.Constant):
            typed_vals = tuple(
                (type(getattr(n, "value", None)).__name__, repr(getattr(n, "value", None)))
                for n in nodes
            )
            if len(set(typed_vals)) == 1:
                return copy.deepcopy(n0)
            return _hole_for(("C", typed_vals))
        if isinstance(n0, ast.Name):
            ids = tuple(n.id for n in nodes)  # type: ignore[attr-defined]
            if len(set(ids)) == 1:
                return copy.deepcopy(n0)
            if isinstance(n0.ctx, ast.Load):
                return _hole_for(("N", ids))
            if ids not in store_vars:
                store_vars[ids] = f"_t{len(store_vars)}"
            return ast.Name(id=store_vars[ids], ctx=copy.deepcopy(n0.ctx))
        if isinstance(n0, ast.Attribute):
            attrs = tuple(n.attr for n in nodes)  # type: ignore[attr-defined]
            val_lgg = _lgg_node([n.value for n in nodes])  # type: ignore[attr-defined]
            assert isinstance(val_lgg, ast.expr)
            if len(set(attrs)) == 1:
                return ast.Attribute(value=val_lgg, attr=n0.attr, ctx=copy.deepcopy(n0.ctx))
            hole_key = ("A", attrs)
            if hole_key not in holes:
                holes[hole_key] = f"__H{len(holes)}__"
            return ast.Attribute(value=val_lgg, attr=holes[hole_key], ctx=copy.deepcopy(n0.ctx))

        cloned = copy.deepcopy(n0)
        for fname, fval in iter_fields(n0):
            if isinstance(fval, list):
                new_list = []
                for idx in range(len(fval)):
                    item = fval[idx]
                    if isinstance(item, ast.AST):
                        new_list.append(_lgg_node([getattr(n, fname)[idx] for n in nodes]))
                    else:
                        new_list.append(copy.deepcopy(item))
                setattr(cloned, fname, new_list)
            elif isinstance(fval, ast.AST):
                setattr(cloned, fname, _lgg_node([getattr(n, fname) for n in nodes]))
        return cloned

    lgg_nodes = [_lgg_node([inst[i] for inst in instances]) for i in range(len(instances[0]))]
    for nd in lgg_nodes:
        ast.fix_missing_locations(nd)
    try:
        preview = "; ".join(ast.unparse(nd) for nd in lgg_nodes)
    except Exception:
        preview = "<unparse-error>"
    preview = " ".join(preview.split())
    if len(preview) > 160:
        preview = preview[:157] + "..."
    return preview, len(holes), lgg_nodes


def find_redundancies_multi(
    files: dict[str, str],
    *,
    min_nodes: int = 8,
    top_k: int = 15,
    require_cross_file: bool = True,
    min_savings_bits: int = 40,
) -> list[CrossModuleRedundancyFinding]:
    """Mine duplicated structural motifs across multiple `.py` files."""
    sorted_paths = sorted(files.keys())

    stripped_trees: dict[str, ast.Module] = {}
    for p in sorted_paths:
        t = _strip_docstrings_and_annotations(parse_source(files[p]))
        assert isinstance(t, ast.Module)
        stripped_trees[p] = t

    safe_exc_by_path = _resolve_package_erasable_exceptions(
        stripped_trees, _PackageNames(stripped_trees)
    )
    for p in sorted_paths:
        _erase_safe_raises_in_module(stripped_trees[p], safe_exc_by_path[p])

    candidates: list[tuple[str, str, str, list[ast.AST], int]] = []

    def _collect_from_body(body: list[ast.stmt], file_path: str, scope_label: str) -> None:
        body_nodes = sum(sum(1 for _ in ast.walk(s)) for s in body)
        if body_nodes >= min_nodes:
            candidates.append(("method_body", file_path, scope_label, list(body), body_nodes))

        n_stmts = len(body)
        for win in range(2, min(6, n_stmts + 1)):
            for i in range(n_stmts - win + 1):
                sl = body[i : i + win]
                cnt = sum(sum(1 for _ in ast.walk(s)) for s in sl)
                if cnt >= min_nodes:
                    candidates.append(("stmt_ngram", file_path, scope_label, list(sl), cnt))

        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _collect_from_body(stmt.body, file_path, f"{scope_label}.{stmt.name}")
                continue
            scnt = sum(1 for _ in ast.walk(stmt))
            if scnt >= min_nodes:
                candidates.append(("stmt", file_path, scope_label, [stmt], scnt))
            for sub in ast.walk(stmt):
                if sub is stmt:
                    continue
                if isinstance(
                    sub,
                    (
                        ast.If, ast.For, ast.While, ast.Try, ast.With, ast.Return,
                        ast.Assign, ast.Call, ast.BoolOp, ast.Compare, ast.BinOp,
                        ast.IfExp, ast.GeneratorExp, ast.ListComp, ast.DictComp, ast.SetComp,
                    ),
                ):
                    ecnt = sum(1 for _ in ast.walk(sub))
                    if ecnt >= min_nodes:
                        candidates.append(("subtree", file_path, scope_label, [sub], ecnt))

    for file_path in sorted_paths:
        tree_norm = stripped_trees[file_path]
        for stmt in tree_norm.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _collect_from_body(stmt.body, file_path, f"{file_path}:{stmt.name}")
            elif isinstance(stmt, ast.ClassDef):
                for m in stmt.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _collect_from_body(m.body, file_path, f"{file_path}:{stmt.name}.{m.name}")
            elif isinstance(stmt, (ast.Assign, ast.If, ast.For, ast.While, ast.Try, ast.With)):
                scnt = sum(1 for _ in ast.walk(stmt))
                if scnt >= min_nodes:
                    candidates.append(("stmt", file_path, f"{file_path}:<module>", [stmt], scnt))

    buckets: dict[tuple[str, str], list[tuple[str, str, list[ast.AST], int]]] = defaultdict(list)
    for kind, file_path, scope_label, nodes, cnt in candidates:
        skel = _skeleton_key(nodes, abstract_leaves=True)
        buckets[(kind, skel)].append((file_path, scope_label, nodes, cnt))

    findings: list[CrossModuleRedundancyFinding] = []
    seen_previews: set[tuple[str, tuple[str, ...]]] = set()

    for (kind, _), items in buckets.items():
        if len(items) < 2:
            continue
        distinct_files = sorted({it[0] for it in items})
        distinct_scopes = sorted({it[1] for it in items})
        if require_cross_file and len(distinct_files) < 2:
            continue
        if len(distinct_scopes) < 2 and len(items) < 3:
            continue

        node_cnt = items[0][3]
        instances = [it[2] for it in items]
        preview, hole_count, lgg_nodes = _anti_unify_preview(instances)

        if hole_count > max(6, node_cnt // 3):
            continue

        occ = len(items)
        unit_bits = _subtree_bigram_pcfg_estimate(lgg_nodes)
        helper_overhead = 45 + 14 * hole_count
        import_overhead = 18 * len(distinct_files) if len(distinct_files) >= 2 else 0
        call_overhead = occ * (24 + 10 * hole_count)
        est_savings = (occ - 1) * unit_bits - helper_overhead - import_overhead - call_overhead
        if est_savings <= min_savings_bits:
            continue

        finding_kind = (
            "exact_subtree"
            if hole_count == 0
            else ("stmt_ngram" if kind == "stmt_ngram" else "param_motif")
        )
        dedup_key = (preview, tuple(distinct_scopes))
        if dedup_key in seen_previews:
            continue
        seen_previews.add(dedup_key)

        findings.append(
            CrossModuleRedundancyFinding(
                kind=finding_kind,
                occurrences=occ,
                distinct_files=len(distinct_files),
                distinct_scopes=len(distinct_scopes),
                files=tuple(distinct_files),
                locations=tuple(distinct_scopes[:10]),
                skeleton_nodes=node_cnt,
                hole_count=hole_count,
                unit_bits_est=unit_bits,
                estimated_global_savings_bits=est_savings,
                template_preview=preview,
            )
        )

    findings.sort(
        key=lambda f: (
            -f.estimated_global_savings_bits,
            -f.distinct_files,
            -f.distinct_scopes,
            -f.skeleton_nodes,
        )
    )

    pruned: list[CrossModuleRedundancyFinding] = []
    for f in findings:
        subsumed = False
        f_locs = set(f.locations)
        for kept in pruned:
            if f_locs.issubset(set(kept.locations)) and f.skeleton_nodes <= kept.skeleton_nodes:
                if f.template_preview[:40] in kept.template_preview or (
                    f_locs == set(kept.locations) and f.skeleton_nodes < kept.skeleton_nodes
                ):
                    subsumed = True
                    break
        if not subsumed:
            pruned.append(f)
        if len(pruned) >= top_k:
            break
    return pruned


def find_redundancies(
    src: str, *, min_nodes: int = 8, top_k: int = 15
) -> list[CrossModuleRedundancyFinding]:
    """Single-file convenience wrapper over `find_redundancies_multi`."""
    return find_redundancies_multi(
        {"<module>": src},
        min_nodes=min_nodes,
        top_k=top_k,
        require_cross_file=False,
    )


# ----------------------------------------- Two-Part Cross-Library Shared-Basis Family Scorer
def _names_from_basis(erased: _ErasedPackageResult, basis: str) -> frozenset[str]:
    """The names that a reader of a family's erased basis already has.

    Without the attributes of built-in values: otherwise a class in the basis with
    `append = strip = 0` would make every `.append` and `.strip` in the members cheap.
    """
    public, private = _extract_frozen_base_dictionary({basis: erased.text_by_path[basis]})
    return (public | private | erased.only(basis).priv_canon_names) - VALUE_ATTRIBUTES


@dataclass(frozen=True)
class FamilyExtensionReport:
    """New modules for a family, priced for a reader who has its basis."""

    modules: dict[str, ConditionalExtensionReport]
    erased_family: dict[str, str]
    erased_modules: dict[str, str]


def score_family_extension(
    files: dict[str, str],
    modules: dict[str, str],
    *,
    basis_file: str = "basis.py",
    allowed_imports: frozenset[str] | set[str] | None = None,
    public_api: Iterable[str] = (),
) -> FamilyExtensionReport:
    """Price new modules that import from a family's basis, each as `L_cond(module | basis_file)`.

    They are erased together with the family, so that both have the same new names. What a new
    module defines is public, unless its name starts with `_`.
    """
    if files.keys() & modules.keys():
        raise ValueError(f"The family already has {sorted(files.keys() & modules.keys())}")
    defined = {name for src in modules.values() for name in _collect_top_level_defs(parse_source(src))}
    erased = _erase_package_asts(
        {**files, **modules},
        public_api={*public_api, *(name for name in defined if not is_private_name(name))},
        basis=basis_file,
    )
    known = _names_from_basis(erased, basis_file)
    library = {basis_file: erased.text_by_path[basis_file]}
    return FamilyExtensionReport(
        modules={
            path: _conditional_report(
                erased.only(path),
                path,
                src,
                known=known,
                private_base_refs=(),
                flags=tuple(audit_smuggling(
                    erased.text_by_path[path], allowed_imports=allowed_imports, library=library
                )),
            )
            for path, src in modules.items()
        },
        erased_family={path: erased.text_by_path[path] for path in files},
        erased_modules={path: erased.text_by_path[path] for path in modules},
    )


@dataclass(frozen=True)
class FamilyScoreReport:
    basis_file: str
    member_modules: tuple[str, ...]
    basis_report: ScoreReport
    member_reports: dict[str, ConditionalExtensionReport]
    joint_package_report: PackageScoreReport
    basis_mdl_bits: int
    basis_mdl_bits_exact: float
    member_conditional_bits: dict[str, int]
    member_conditional_bits_exact: dict[str, float]
    marginal_member_bits: int
    marginal_member_bits_exact: float
    two_part_family_mdl_bits: int
    two_part_family_mdl_bits_exact: float
    two_part_family_mdl_bits_raw: int
    joint_package_mdl_bits: int
    joint_package_mdl_bits_raw: int
    manifest_bits: int
    per_module_bits: dict[str, int]
    total_raw_bytes: int
    total_canon_ast_nodes: int
    total_canon_tokens: int
    family_errnorm_enabled: bool
    family_errnorm_escape_reasons: tuple[str, ...]
    all_smuggling_flags: tuple[str, ...]
    top_cross_module_redundancies: tuple[CrossModuleRedundancyFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "basis_file": self.basis_file,
            "member_modules": list(self.member_modules),
            "basis_report": self.basis_report.to_dict(),
            "member_reports": {k: v.to_dict() for k, v in self.member_reports.items()},
            "joint_package_report": self.joint_package_report.to_dict(),
            "basis_mdl_bits": self.basis_mdl_bits,
            "basis_mdl_bits_exact": self.basis_mdl_bits_exact,
            "member_conditional_bits": dict(self.member_conditional_bits),
            "member_conditional_bits_exact": dict(self.member_conditional_bits_exact),
            "marginal_member_bits": self.marginal_member_bits,
            "marginal_member_bits_exact": self.marginal_member_bits_exact,
            "two_part_family_mdl_bits": self.two_part_family_mdl_bits,
            "two_part_family_mdl_bits_exact": self.two_part_family_mdl_bits_exact,
            "two_part_family_mdl_bits_raw": self.two_part_family_mdl_bits_raw,
            "joint_package_mdl_bits": self.joint_package_mdl_bits,
            "joint_package_mdl_bits_raw": self.joint_package_mdl_bits_raw,
            "manifest_bits": self.manifest_bits,
            "per_module_bits": dict(self.per_module_bits),
            "total_raw_bytes": self.total_raw_bytes,
            "total_canon_ast_nodes": self.total_canon_ast_nodes,
            "total_canon_tokens": self.total_canon_tokens,
            "family_errnorm_enabled": self.family_errnorm_enabled,
            "family_errnorm_escape_reasons": list(self.family_errnorm_escape_reasons),
            "all_smuggling_flags": list(self.all_smuggling_flags),
            "top_cross_module_redundancies": [
                r.to_dict() for r in self.top_cross_module_redundancies
            ],
        }


def score_family(
    files: dict[str, str],
    *,
    basis_file: str = "basis.py",
    member_modules: Sequence[str],
    allowed_imports: frozenset[str] | set[str] | None = None,
    public_api: frozenset[str] | set[str] | None = None,
) -> FamilyScoreReport:
    """Compute true two-part cross-library shared-basis MDL over a family of libraries:

        L_family = L(basis_file) + sum_{m in member_modules} L_cond(m | frozen basis_file)

    Accumulates exact float bit lengths and rounds once with `math.ceil`.

    All files are erased together. Whatever `basis_file` defines is private to the family, so its
    names have a flat price there and in the members, unless `public_api` lists them.
    """
    return prepare_source(
        files, allowed_imports=allowed_imports, public_api=public_api, basis=basis_file
    ).family(basis_file, member_modules)


def _family_report(
    prepared: PreparedSource, basis_file: str, member_modules: Sequence[str]
) -> FamilyScoreReport:
    files = prepared.files
    if basis_file not in files:
        raise KeyError(f"Missing basis file in family files: {basis_file!r}")
    members = tuple(member_modules)
    for m in members:
        if m not in files:
            raise KeyError(f"Missing member module in family files: {m!r}")

    basis_src = files[basis_file]
    erased_raw, erased = prepared.raw, prepared.erased
    flags = {path: tuple(found) for path, found in prepared.flags.items()}

    basis_rep = _file_report(
        basis_src,
        erased_raw.only(basis_file),
        erased.only(basis_file),
        basis_file,
        flags[basis_file],
        is_package=False,
    )
    known = _names_from_basis(erased, basis_file)
    member_reports = {
        m: _conditional_report(
            erased.only(m), m, files[m], known=known, private_base_refs=(), flags=flags[m]
        )
        for m in members
    }
    member_cond_bits = {m: r.conditional_mdl_bits for m, r in member_reports.items()}
    member_cond_exact = {m: r.conditional_mdl_bits_exact for m, r in member_reports.items()}

    marginal_exact = sum(member_cond_exact.values())
    marginal_bits = math.ceil(marginal_exact)
    two_part_exact = basis_rep.ast_bigram_pcfg_mdl_bits_errnorm_exact + marginal_exact
    two_part_bits = math.ceil(two_part_exact)
    two_part_raw_exact = basis_rep.ast_bigram_pcfg_mdl_bits_exact + marginal_exact
    two_part_raw_bits = math.ceil(two_part_raw_exact)

    joint_pkg = prepared.package()
    all_flags = joint_pkg.all_smuggling_flags

    per_module_bits: dict[str, int] = {basis_file: basis_rep.ast_bigram_pcfg_mdl_bits_errnorm}
    for m in members:
        per_module_bits[m] = member_cond_bits[m]

    total_raw_bytes = len(basis_src.encode("utf-8")) + sum(
        len(files[m].encode("utf-8")) for m in members
    )
    total_canon_ast_nodes = basis_rep.canon_ast_nodes + sum(
        r.ext_canon_ast_nodes for r in member_reports.values()
    )
    total_canon_tokens = basis_rep.canon_tokens + sum(
        r.ext_canon_tokens for r in member_reports.values()
    )

    escape_reasons = tuple(
        sorted(set(basis_rep.errnorm_escape_reasons) | set(joint_pkg.package_errnorm_escape_reasons))
    )
    redundancies = tuple(
        find_redundancies_multi(files, require_cross_file=(len(files) >= 2), top_k=12)
    )

    return FamilyScoreReport(
        basis_file=basis_file,
        member_modules=members,
        basis_report=basis_rep,
        member_reports=member_reports,
        joint_package_report=joint_pkg,
        basis_mdl_bits=basis_rep.ast_bigram_pcfg_mdl_bits_errnorm,
        basis_mdl_bits_exact=basis_rep.ast_bigram_pcfg_mdl_bits_errnorm_exact,
        member_conditional_bits=member_cond_bits,
        member_conditional_bits_exact=member_cond_exact,
        marginal_member_bits=marginal_bits,
        marginal_member_bits_exact=round(marginal_exact, 6),
        two_part_family_mdl_bits=two_part_bits,
        two_part_family_mdl_bits_exact=round(two_part_exact, 6),
        two_part_family_mdl_bits_raw=two_part_raw_bits,
        joint_package_mdl_bits=joint_pkg.total_ast_bigram_pcfg_mdl_bits_errnorm,
        joint_package_mdl_bits_raw=joint_pkg.total_ast_bigram_pcfg_mdl_bits,
        manifest_bits=joint_pkg.manifest_bits,
        per_module_bits=per_module_bits,
        total_raw_bytes=total_raw_bytes,
        total_canon_ast_nodes=total_canon_ast_nodes,
        total_canon_tokens=total_canon_tokens,
        family_errnorm_enabled=basis_rep.errnorm_enabled and joint_pkg.package_errnorm_enabled,
        family_errnorm_escape_reasons=escape_reasons,
        all_smuggling_flags=tuple(sorted(all_flags)),
        top_cross_module_redundancies=redundancies,
    )


# ----------------------------------------- Leave-One-Out AST Helper Ablation
@dataclass(frozen=True)
class HelperAblationResult:
    file: str
    name: str
    is_private: bool
    num_args: int
    def_ast_nodes: int
    def_mdl_bits: int
    body_mdl_bits: int
    local_call_sites: int
    cross_file_call_sites: int
    total_call_sites: int
    caller_files: tuple[str, ...]
    estimated_inlining_delta_bits: int
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["caller_files"] = list(self.caller_files)
        return d


def _measure_stmts_bits(stmts: list[ast.stmt], erased: _ErasedPackageResult, path: str) -> int:
    mod = ast.Module(body=copy.deepcopy(stmts), type_ignores=[])
    ast.fix_missing_locations(mod)
    acc = _UnifiedScoreAccum()
    _walk_erased_tree_into_accum(acc, erased, path, is_package=False, tree=mod)
    _, _, _, tot = _finalize_accum_bits(
        acc,
        num_priv=len(erased.priv_canon_names),
        num_helpers=len(erased.public_helpers),
        num_pkg_modules=0,
    )
    return math.ceil(tot)


def ablate_helpers(
    files_or_src: str | dict[str, str],
    *,
    include_public: bool = True,
) -> list[HelperAblationResult]:
    """Leave-one-out structural helper utility diagnostic over a single file or package."""
    files = {"<module>.py": files_or_src} if isinstance(files_or_src, str) else dict(files_or_src)
    sorted_paths = sorted(files.keys())
    erased = _erase_package_asts(files, public_api=None, normalize_raises=True)

    raw_trees = {p: parse_source(files[p], p) for p in sorted_paths}

    refs_by_target: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for p, tree in raw_trees.items():
        file = erased.names.files[p]
        local_fn_names = {
            s.name for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                if node.id in local_fn_names:
                    refs_by_target[(file.key, node.id)][p] += 1
                elif node.id in file.imported:
                    refs_by_target[file.imported[node.id]][p] += 1
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in file.modules
            ):
                refs_by_target[(file.modules[node.value.id], node.attr)][p] += 1

    pkg_sym_count = len(erased.public_helpers) + len(erased.priv_canon_names)
    pkg_idx_bits = math.log2(pkg_sym_count + 1) if pkg_sym_count > 0 else 4.0
    results: list[HelperAblationResult] = []

    for p in sorted_paths:
        mk = erased.names.files[p].key
        raw_tree = raw_trees[p]
        canon_tree = erased.trees_by_path[p]

        raw_fns = [
            s for s in raw_tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        canon_fns = [
            s for s in canon_tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]

        for raw_fn, canon_fn in zip(raw_fns, canon_fns):
            priv = is_private_name(raw_fn.name)
            if not include_public and not priv:
                continue

            num_args = len(_iter_arg_names(raw_fn.args))
            def_nodes = count_ast_nodes(canon_fn)
            def_bits = _measure_stmts_bits([canon_fn], erased, p)
            body_bits = _measure_stmts_bits(canon_fn.body, erased, p)

            caller_counts = refs_by_target.get((mk, raw_fn.name), {})
            local_calls = caller_counts.get(p, 0)
            cross_calls = sum(cnt for fpath, cnt in caller_counts.items() if fpath != p)
            total_calls = local_calls + cross_calls
            caller_files = tuple(sorted(fpath for fpath, cnt in caller_counts.items() if cnt > 0))
            cross_files = sum(1 for fpath in caller_files if fpath != p)

            call_overhead = total_calls * (24 + 10 * num_args)
            import_overhead = round(cross_files * (1 + pkg_idx_bits))

            if total_calls == 0:
                est_delta = -def_bits
                verdict = "unused_private" if priv else "public_api"
            else:
                est_delta = total_calls * body_bits - (def_bits + call_overhead + import_overhead)
                if est_delta > 40:
                    verdict = "valuable_primitive"
                elif est_delta > 0:
                    verdict = "marginal_helper"
                else:
                    verdict = "inlining_candidate"

            results.append(
                HelperAblationResult(
                    file=p,
                    name=raw_fn.name,
                    is_private=priv,
                    num_args=num_args,
                    def_ast_nodes=def_nodes,
                    def_mdl_bits=def_bits,
                    body_mdl_bits=body_bits,
                    local_call_sites=local_calls,
                    cross_file_call_sites=cross_calls,
                    total_call_sites=total_calls,
                    caller_files=caller_files,
                    estimated_inlining_delta_bits=est_delta,
                    verdict=verdict,
                )
            )

    results.sort(key=lambda r: (-r.estimated_inlining_delta_bits, -r.total_call_sites, r.file, r.name))
    return results

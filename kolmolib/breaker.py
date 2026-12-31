"""Adversarial Breaker counterexample validation, public-API scope enforcement, multi-seed
reference+baseline stability checks, lexical-scope-aware AST namespacing, installed regression
verification, full-leaderboard re-check, and board state updates.

Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import ast
import contextlib
import enum
import fcntl
import json
import math
import os
import pathlib
import re
import secrets
import shutil
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from kolmolib import isolation
from kolmolib.audit import audit_smuggling, is_private_name
from kolmolib.board import (
    BreakerRecord,
    OneLine,
    PathSegment,
    TargetMetadata,
    UnsafeText,
    compute_files_sha256,
    load_metadata,
    load_status,
    rebuild_board_status,
    utc_now_iso,
)
from kolmolib.runner import (
    EntryRefused,
    collect_candidate_files,
    erased_entry,
    find_entry,
    first_pytest_error,
    materialize_erased_stage,
    read_sources,
    run_public_pytest,
)

MAX_TEST_FILE_BYTES = 8192
BREAKER_HASH_SEEDS: tuple[int, ...] = (1, 42, 1337, 65537, 999999)

_DEFAULT_REGRESSIONS_HEADER = (
    '"""Permanent adversarial Breaker regression tests (auto-appended by `kolmolib break`)."""\n\n'
    "from __future__ import annotations\n\n"
    "import pytest\n"
)

# ----------------------------------------- The Contract
class ContractRule(enum.Enum):
    """What a Breaker test may not do. An entry can behave correctly and still fail such a test."""

    NOT_PUBLIC = "not_public"
    PRIVATE_NAME = "private_name"
    INTROSPECTION = "introspection"
    LIBRARY_LOST = "library_lost"
    REDEFINED = "redefined"
    IMPORT = "import"
    FIXTURE = "fixture"
    ERROR_WORDING = "error_wording"
    SKIP = "skip"


_REASONS: Mapping[ContractRule, str] = {
    ContractRule.NOT_PUBLIC: "`{code}` is not in the library's `public_api`, so an entry need not keep it",
    ContractRule.PRIVATE_NAME: "`{code}` is private, so an entry may rename or remove it",
    ContractRule.INTROSPECTION: "`{code}` describes the source code, which an entry may change",
    ContractRule.LIBRARY_LOST: (
        "the check cannot follow the library (`{code}`) here. Read public names from it, assign it to "
        "a variable, loop over a tuple of its modules, or pass it to a plain function in this file, "
        "before any `*` argument"
    ),
    ContractRule.REDEFINED: (
        "`{code}` gets a new meaning in this file, so the check cannot tell which names it reads. "
        "Use another name"
    ),
    ContractRule.IMPORT: (
        "`{code}` cannot be imported. A test gets the library as its argument {fixtures}"
    ),
    ContractRule.FIXTURE: (
        "`{code}`: a Breaker test may not define or look up fixtures. Take the library from the "
        "argument {fixtures}, and put any set-up in a plain function or a constant"
    ),
    ContractRule.ERROR_WORDING: (
        "`{code}` depends on the wording of an error, which an entry may change. Check its type"
    ),
    ContractRule.SKIP: "`{code}`: a Breaker test may not skip itself or expect to fail",
}


@dataclass(frozen=True)
class ContractViolation:
    rule: ContractRule
    line: int
    reason: str


_FORBIDDEN_INTROSPECTION_DUNDERS: frozenset[str] = frozenset({
    "__module__",
    "__doc__",
    "__qualname__",
    "__dict__",
    "__code__",
    "__globals__",
    "__builtins__",
    "__annotations__",
    "__file__",
    "__loader__",
    "__spec__",
    "__subclasses__",
    "__mro__",
    "__bases__",
    "__base__",
    "__slots__",
    "__closure__",
    "__defaults__",
    "__kwdefaults__",
    "__all__",
})

# Built-in functions that read the attribute named by a string
_READERS = ("getattr", "hasattr")

_Sequence = ast.Tuple | ast.List
_Definition = ast.FunctionDef | ast.AsyncFunctionDef
_Function = _Definition | ast.Lambda
_Variable = tuple[_Function | None, str]  # a name, and the outermost function it belongs to


def _mentions(node: ast.AST, word: str) -> bool:
    """Whether `word` occurs in a piece of code as a name or an attribute."""
    return any(word in (getattr(sub, "id", ""), getattr(sub, "attr", "")) for sub in ast.walk(node))


def _is_raises(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and "raises" in (
        getattr(node.func, "id", ""), getattr(node.func, "attr", "")
    )


def _names_bound_by(node: ast.AST) -> Iterator[str]:
    """Names that this node itself binds, such as a variable, a parameter or a definition."""
    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            yield node.id
    elif isinstance(node, ast.alias):
        yield (node.asname or node.name).partition(".")[0]
    elif not isinstance(node, ast.keyword):
        for field in ("name", "arg", "rest"):  # definitions, `except` and `case`; parameters; `case`
            if isinstance(name := getattr(node, field, None), str):
                yield name


class _ContractReader(ast.NodeVisitor):
    """Reads a test file and notes each place where it breaks the contract.

    The library enters through a parameter that has the name of one of its fixtures. The reader
    follows it into variables, loops and functions of the file, and checks every name read from it.
    It may go nowhere else, because there the reader would lose sight of it.

    Functions and classes inside a function share the names of the outermost one. The reader learns
    what names stand for as it goes, so it reads the file again until it learns nothing new.
    """

    def __init__(self, meta: TargetMetadata, fixtures: Collection[str]) -> None:
        self.public = frozenset(meta.public_api)
        family = (meta.basis_file, *meta.member_modules) if meta.layout == "family" else ()
        self.modules = frozenset(pathlib.PurePosixPath(path).stem for path in family)
        self.importable = {*meta.allowed_imports, "pytest", "__future__"}
        self.fixtures = fixtures

        # Where the reader is
        self.function: _Function | None = None  # the outermost one
        self.in_method = False  # whether that is a method of a class at the top of the file
        self.in_class = False  # directly in a class body

        # What it has learned: the nodes that bind each variable and each attribute, and which
        # variables hold the library, a caught error, or the result of `pytest.raises`
        self.variables: dict[_Variable, set[ast.AST]] = defaultdict(set)
        self.attributes: dict[str, set[ast.AST]] = defaultdict(set)
        self.global_names: set[str] = set()
        self.outermost: dict[ast.AST, _Function] = {}
        self.library: set[_Variable] = set()
        self.errors: set[_Variable] = set()
        self.raised: set[_Variable] = set()

        self.followed: set[int] = set()  # expressions that stand for the library, and may
        self.violations: list[ContractViolation] = []

    def read(self, tree: ast.Module) -> list[ContractViolation]:
        learned = -1
        while learned < self._facts():
            learned = self._facts()
            self.followed.clear()
            self.violations.clear()
            self.visit(tree)
        return sorted(dict.fromkeys(self.violations), key=lambda violation: violation.line)

    def _facts(self) -> int:
        bindings = (*self.variables.values(), *self.attributes.values())
        return (sum(map(len, bindings)) + len(self.global_names)
                + len(self.library) + len(self.errors) + len(self.raised))

    def _add(self, rule: ContractRule, node: ast.AST, code: str) -> None:
        fixtures = " or ".join(f"`{name}`" for name in sorted(self.fixtures))
        reason = _REASONS[rule].format(code=code, fixtures=fixtures)
        self.violations.append(ContractViolation(rule, getattr(node, "lineno", 0), reason))

    # What expressions stand for
    def _bindings(self, name: str) -> set[ast.AST]:
        return self.variables[self.function, name] or self.variables[None, name]

    def _named_read(self, node: ast.AST) -> tuple[ast.expr, str] | None:
        """The object and the name in `x.name`, `getattr(x, "name")` and `hasattr(x, "name")`."""
        if isinstance(node, ast.Attribute):
            return node.value, node.attr
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _READERS
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            return node.args[0], node.args[1].value
        return None

    def _is_library(self, node: ast.AST) -> bool:
        """Whether an expression is the library or, in a family, one of its modules."""
        if isinstance(node, ast.Name):
            return isinstance(node.ctx, ast.Load) and (self.function, node.id) in self.library
        read = self._named_read(node)
        return read is not None and read[1] in self.modules and self._is_library(read[0])

    def _is_error(self, node: ast.AST) -> bool:
        """Whether an expression is a caught error, or the `pytest.raises` result that holds one."""
        if isinstance(node, ast.Attribute) and node.attr == "value":
            return isinstance(node.value, ast.Name) and (self.function, node.value.id) in self.raised
        return isinstance(node, ast.Name) and (self.function, node.id) in self.errors | self.raised

    def _is_self(self, node: ast.AST) -> bool:
        """Whether an expression is the instance, in a method of a class at the top of the file."""
        if self.function is None or not self.in_method or not isinstance(node, ast.Name):
            return False
        first = set(self.function.args.args[:1])
        return bool(first) and self.variables[self.function, node.id] == first

    # Where the library goes
    def _assign(self, target: ast.expr, value: ast.expr) -> None:
        """Follow the library through `target = value`."""
        if (
            isinstance(target, _Sequence)
            and isinstance(value, _Sequence)
            and len(target.elts) == len(value.elts)
            and not any(isinstance(item, ast.Starred) for item in value.elts)
        ):
            for each_target, each_value in zip(target.elts, value.elts):
                self._assign(each_target, each_value)
        elif (
            self._is_library(value)
            and isinstance(target, ast.Name)
            and not self.in_class
            and target.id not in self.global_names
        ):
            self.library.add((self.function, target.id))
            self.followed.add(id(value))

    def _receivers(self, call: ast.Call, slot: int | str | None) -> set[_Variable]:
        """The parameters that get the argument in `slot`, or nothing if that is not certain."""
        if slot is None:
            return set()
        instance = 0
        if isinstance(call.func, ast.Name) and call.func.id not in self.global_names:
            called = self._bindings(call.func.id)
        elif isinstance(call.func, ast.Attribute) and self._is_self(call.func.value):
            called = self.attributes[call.func.attr]
            instance = 1
        else:
            return set()
        if isinstance(slot, int) and any(isinstance(arg, ast.Starred) for arg in call.args[:slot]):
            return set()
        found: set[_Variable] = set()
        for function in called:
            if not isinstance(function, _Definition) or function.decorator_list:
                return set()
            takes = function.args
            by_position = [arg.arg for arg in (*takes.posonlyargs, *takes.args)][instance:]
            by_name = [arg.arg for arg in (*takes.args, *takes.kwonlyargs)]
            names = by_position[slot:slot + 1] if isinstance(slot, int) else {slot} & {*by_name}
            if not names:
                return set()
            found |= {(self.outermost[function], name) for name in names}
        return found

    # Reading the file
    def visit(self, node: ast.AST) -> None:
        for name in _names_bound_by(node):
            home = self.attributes[name] if self.in_class else self.variables[self.function, name]
            home.add(node)
            if name in _READERS:
                self._add(ContractRule.REDEFINED, node, name)
        if isinstance(node, ast.expr) and id(node) not in self.followed and self._is_library(node):
            self._add(ContractRule.LIBRARY_LOST, node, ast.unparse(node))
        else:
            super().visit(node)

    def _visit_function(self, node: _Function) -> None:
        before = self.function, self.in_method, self.in_class
        if self.function is None:
            # A bare name such as `staticmethod` changes what the first parameter is.
            decorators = getattr(node, "decorator_list", [])
            plain = not any(isinstance(decorator, ast.Name) for decorator in decorators)
            self.function, self.in_method = node, self.in_class and plain
        self.outermost[node] = self.function
        self.in_class = False
        self.generic_visit(node)
        self.function, self.in_method, self.in_class = before

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _visit_function

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        before, self.in_class = self.in_class, True
        self.generic_visit(node)
        self.in_class = before

    def visit_arg(self, node: ast.arg) -> None:
        if node.arg in self.fixtures:
            self.library.add((self.function, node.arg))
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        self.global_names.update(node.names)

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1:
            self._assign(node.targets[0], node.value)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._assign(node.target, node.value)
        self.generic_visit(node)

    def visit_For(self, node: ast.For | ast.comprehension) -> None:
        for item in node.iter.elts if isinstance(node.iter, _Sequence) else ():
            self._assign(node.target, item)
        self.generic_visit(node)

    visit_comprehension = visit_For

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self.errors.add((self.function, node.name))
        self.generic_visit(node)

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        for item in node.items:
            if _is_raises(item.context_expr) and isinstance(item.optional_vars, ast.Name):
                self.raised.add((self.function, item.optional_vars.id))
        self.generic_visit(node)

    visit_AsyncWith = visit_With

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_import(node, alias.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._check_import(node, "." * node.level + (node.module or ""))
        if node.module == "pytest" and any(alias.name in ("fixture", "*") for alias in node.names):
            self._add(ContractRule.FIXTURE, node, ast.unparse(node))
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._check_name(node, node.value, node.attr)
        if isinstance(node.ctx, ast.Load):
            self.followed.add(id(node.value))
        else:
            self.attributes[node.attr].add(node)
        about_error = node.attr == "args" and self._is_error(node.value)
        if about_error or (
            node.attr == "match"
            and isinstance(node.value, ast.Name)
            and (self.function, node.value.id) in self.raised
        ):
            self._add(ContractRule.ERROR_WORDING, node, ast.unparse(node))
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if (read := self._named_read(node)) is not None:
            self._check_name(node, *read)
            self.followed.add(id(read[0]))
        slots = (*enumerate(node.args), *((keyword.arg, keyword.value) for keyword in node.keywords))
        for slot, value in slots:
            if self._is_library(value) and (receivers := self._receivers(node, slot)):
                self.library |= receivers
                self.followed.add(id(value))
        if _is_raises(node):
            for keyword in node.keywords:
                anything = isinstance(keyword.value, ast.Constant) and keyword.value.value is None
                if keyword.arg == "match" and not anything:
                    self._add(ContractRule.ERROR_WORDING, node, "match=")
        if isinstance(node.func, ast.Name) and node.func.id in ("str", "repr", "ascii", "format"):
            if node.args and self._is_error(node.args[0]):
                self._add(ContractRule.ERROR_WORDING, node, ast.unparse(node))
        self.generic_visit(node)

    def visit_MatchClass(self, node: ast.MatchClass) -> None:
        for name in node.kwd_attrs:  # `case Graph(name=x)` reads `name` from the subject
            self._check_name(node, node.cls, name)
        self.generic_visit(node)

    def visit_FormattedValue(self, node: ast.FormattedValue) -> None:
        if self._is_error(node.value):
            self._add(ContractRule.ERROR_WORDING, node, ast.unparse(node.value))
        self.generic_visit(node)

    # The other rules
    def _check_name(self, node: ast.AST, owner: ast.expr, name: str) -> None:
        """Check the name in `owner.name`, however the file writes it."""
        of_library = self._is_library(owner)
        rule: ContractRule | None = None
        if of_library and name in self.public | self.modules:
            pass
        elif name in ("fixture", "getfixturevalue"):
            rule = ContractRule.FIXTURE
        elif name in ("skip", "skipif", "xfail"):
            rule = ContractRule.SKIP
        elif is_private_name(name):
            # A class may use its own private names. Any other may come from a class of the library.
            its_own = self._is_self(owner) and self.attributes[name]
            rule = None if its_own else ContractRule.PRIVATE_NAME
        elif name in _FORBIDDEN_INTROSPECTION_DUNDERS:
            rule = ContractRule.INTROSPECTION
        elif of_library and self.public:
            rule = ContractRule.NOT_PUBLIC
        if rule is not None:
            self._add(rule, node, ast.unparse(node) if of_library else name)

    def _check_import(self, node: ast.stmt, module: str) -> None:
        """The audit has refused every other module, so what is left is a file of the library."""
        if module.partition(".")[0] not in self.importable:
            self._add(ContractRule.IMPORT, node, module)


def validate_breaker_test_ast(
    test_src: str, meta: TargetMetadata, fixtures: Collection[str]
) -> list[ContractViolation]:
    """Find where a Breaker test relies on something that an entry is free to change.

    `fixtures` are the names of the library's fixtures, which hand the library to a test. A test may
    use the names in `meta.public_api` and nothing else of the library. It may not use private or
    introspection names of any object, check the wording of an error, or skip itself. It may not
    define fixtures either. They could hand it the library under another name, and they stop working
    when the test is added to the regression file, which renames them.
    """
    return _ContractReader(meta, fixtures).read(ast.parse(test_src))


def library_fixtures(lib_dir: pathlib.Path) -> frozenset[str]:
    """Names of the fixtures in the library's `conftest.py`. Each hands the library to a test."""
    conftest = lib_dir / "tests_public" / "conftest.py"
    names: set[str] = set()
    if conftest.is_file():
        for node in ast.walk(ast.parse(conftest.read_text(encoding="utf-8"))):
            if not isinstance(node, _Definition):
                continue
            for decorator in node.decorator_list:
                if _mentions(decorator, "fixture"):
                    keywords = decorator.keywords if isinstance(decorator, ast.Call) else ()
                    given = {
                        str(keyword.value.value)
                        for keyword in keywords
                        if keyword.arg == "name" and isinstance(keyword.value, ast.Constant)
                    }
                    names |= given or {node.name}
    return frozenset(names)


# ----------------------------------------- The Regression File
def next_regression_id(reg_file: pathlib.Path) -> str:
    text = reg_file.read_text(encoding="utf-8") if reg_file.is_file() else ""
    nums = [int(m.group(1)) for m in re.finditer(r"(?:def test_reg|class Test_reg)(\d+)_", text)]
    nxt = (max(nums) + 1) if nums else 1
    return f"reg{nxt:03d}"


def _collect_target_names(target: ast.AST, out: list[str]) -> None:
    if isinstance(target, ast.Name):
        out.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_target_names(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_target_names(target.value, out)


def _collect_local_bindings(stmts: list[ast.stmt]) -> tuple[set[str], set[str]]:
    """Return `(globals_declared, locally_bound_names)` within a function body."""
    globals_set: set[str] = set()
    locals_set: set[str] = set()

    def _walk(node: ast.AST) -> None:
        if isinstance(node, ast.Global):
            globals_set.update(node.names)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            locals_set.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    locals_set.add(sub.target.id)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            locals_set.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            locals_set.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for a in node.names:
                locals_set.add(a.asname or a.name.split(".")[0])
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            locals_set.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            locals_set.add(node.rest)

        for ch in ast.iter_child_nodes(node):
            _walk(ch)

    for s in stmts:
        _walk(s)

    return globals_set, locals_set - globals_set


def namespace_test_source(src: str, reg_id: str) -> str:
    """Namespace top-level functions, classes, AND module-level assigned variables with `reg_id`.

    Respects lexical shadowing (function parameters, local bindings, class bodies, lambdas,
    comprehensions) so appended counterexamples never collide with each other or mangle locals.
    """
    tree = ast.parse(src)
    assert isinstance(tree, ast.Module)

    rename_map: dict[str, str] = {}
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name.startswith("test_"):
                rename_map[stmt.name] = f"test_{reg_id}_{stmt.name[5:]}"
            else:
                rename_map[stmt.name] = f"_{reg_id}_{stmt.name}"
        elif isinstance(stmt, ast.ClassDef):
            if stmt.name.startswith("Test"):
                rename_map[stmt.name] = f"Test_{reg_id}_{stmt.name[4:]}"
            else:
                rename_map[stmt.name] = f"_{reg_id}_{stmt.name}"
        elif isinstance(stmt, ast.Assign):
            names: list[str] = []
            for t in stmt.targets:
                _collect_target_names(t, names)
            for n in names:
                if not (n.startswith("__") and n.endswith("__")):
                    rename_map.setdefault(n, f"_{reg_id}_{n}")
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            names = []
            _collect_target_names(stmt.target, names)
            for n in names:
                if not (n.startswith("__") and n.endswith("__")):
                    rename_map.setdefault(n, f"_{reg_id}_{n}")
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            names = []
            _collect_target_names(stmt.target, names)
            for n in names:
                if not (n.startswith("__") and n.endswith("__")):
                    rename_map.setdefault(n, f"_{reg_id}_{n}")

    class _ScopeAwareRenamer(ast.NodeTransformer):
        def __init__(self) -> None:
            self.scope_depth = 0
            self.shadowed: list[set[str]] = []

        def _is_shadowed(self, name: str) -> bool:
            return any(name in s for s in self.shadowed)

        def visit_Name(self, node: ast.Name) -> ast.Name:
            if node.id in rename_map and not self._is_shadowed(node.id):
                node.id = rename_map[node.id]
            return node

        def visit_Global(self, node: ast.Global) -> ast.Global:
            node.names = [rename_map.get(n, n) for n in node.names]
            return node

        def _visit_fn(
            self, node: ast.FunctionDef | ast.AsyncFunctionDef, *, is_method: bool = False
        ) -> ast.FunctionDef | ast.AsyncFunctionDef:
            if self.scope_depth == 0 and not is_method and node.name in rename_map:
                node.name = rename_map[node.name]
            node.decorator_list = [self.visit(d) for d in node.decorator_list]
            node.args.defaults = [self.visit(d) for d in node.args.defaults]
            node.args.kw_defaults = [
                self.visit(d) if d is not None else None for d in node.args.kw_defaults
            ]
            if node.returns is not None:
                node.returns = self.visit(node.returns)
            for a in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
                if a.annotation is not None:
                    a.annotation = self.visit(a.annotation)
            if node.args.vararg and node.args.vararg.annotation is not None:
                node.args.vararg.annotation = self.visit(node.args.vararg.annotation)
            if node.args.kwarg and node.args.kwarg.annotation is not None:
                node.args.kwarg.annotation = self.visit(node.args.kwarg.annotation)

            arg_names = {
                a.arg for a in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            }
            if node.args.vararg:
                arg_names.add(node.args.vararg.arg)
            if node.args.kwarg:
                arg_names.add(node.args.kwarg.arg)
            globals_decl, local_binds = _collect_local_bindings(node.body)
            fn_shadowed = (arg_names | local_binds) - globals_decl

            self.scope_depth += 1
            self.shadowed.append(fn_shadowed)
            node.body = [self.visit(s) for s in node.body]
            self.shadowed.pop()
            self.scope_depth -= 1
            return node

        def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
            return self._visit_fn(node, is_method=False)  # type: ignore[return-value]

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AsyncFunctionDef:
            return self._visit_fn(node, is_method=False)  # type: ignore[return-value]

        def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
            if self.scope_depth == 0 and node.name in rename_map:
                node.name = rename_map[node.name]
            node.decorator_list = [self.visit(d) for d in node.decorator_list]
            node.bases = [self.visit(b) for b in node.bases]
            node.keywords = [self.visit(k) for k in node.keywords]

            class_locals: set[str] = set()
            for stmt in node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    class_locals.add(stmt.name)
                elif isinstance(stmt, ast.Assign):
                    names_c: list[str] = []
                    for t in stmt.targets:
                        _collect_target_names(t, names_c)
                    class_locals.update(names_c)
                elif isinstance(stmt, ast.AnnAssign):
                    names_c = []
                    _collect_target_names(stmt.target, names_c)
                    class_locals.update(names_c)

            self.scope_depth += 1
            new_body: list[ast.stmt] = []
            for stmt in node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    new_body.append(self._visit_fn(stmt, is_method=True))
                elif isinstance(stmt, ast.Assign):
                    stmt.value = self.visit(stmt.value)
                    new_body.append(stmt)
                elif isinstance(stmt, ast.AnnAssign):
                    if stmt.annotation is not None:
                        stmt.annotation = self.visit(stmt.annotation)
                    if stmt.value is not None:
                        stmt.value = self.visit(stmt.value)
                    new_body.append(stmt)
                else:
                    self.shadowed.append(class_locals)
                    new_body.append(self.visit(stmt))
                    self.shadowed.pop()
            node.body = new_body
            self.scope_depth -= 1
            return node

        def visit_Lambda(self, node: ast.Lambda) -> ast.Lambda:
            node.args.defaults = [self.visit(d) for d in node.args.defaults]
            node.args.kw_defaults = [
                self.visit(d) if d is not None else None for d in node.args.kw_defaults
            ]
            arg_names = {
                a.arg for a in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
            }
            if node.args.vararg:
                arg_names.add(node.args.vararg.arg)
            if node.args.kwarg:
                arg_names.add(node.args.kwarg.arg)
            self.scope_depth += 1
            self.shadowed.append(arg_names)
            node.body = self.visit(node.body)
            self.shadowed.pop()
            self.scope_depth -= 1
            return node

        def _visit_comp(
            self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
        ) -> ast.AST:
            if node.generators:
                node.generators[0].iter = self.visit(node.generators[0].iter)
            comp_targets: list[str] = []
            for gen in node.generators:
                _collect_target_names(gen.target, comp_targets)
            self.scope_depth += 1
            self.shadowed.append(set(comp_targets))
            for idx, gen in enumerate(node.generators):
                if idx > 0:
                    gen.iter = self.visit(gen.iter)
                gen.ifs = [self.visit(c) for c in gen.ifs]
            if isinstance(node, ast.DictComp):
                node.key = self.visit(node.key)
                node.value = self.visit(node.value)
            else:
                node.elt = self.visit(node.elt)
            self.shadowed.pop()
            self.scope_depth -= 1
            return node

        visit_ListComp = _visit_comp
        visit_SetComp = _visit_comp
        visit_DictComp = _visit_comp
        visit_GeneratorExp = _visit_comp

    filtered_body: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
            continue
        if isinstance(stmt, ast.Import) and all(
            a.name == "pytest" and a.asname is None for a in stmt.names
        ):
            continue
        filtered_body.append(stmt)
    tree.body = filtered_body

    tree = _ScopeAwareRenamer().visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def _shm_base() -> pathlib.Path:
    return (
        pathlib.Path("/dev/shm")
        if pathlib.Path("/dev/shm").is_dir()
        else pathlib.Path(tempfile.gettempdir())
    )


def _reference_files(lib_dir: pathlib.Path, meta: TargetMetadata) -> dict[str, str]:
    """The reference as it is written, or a module with the public names of `meta.oracle_module`."""
    if meta.oracle_kind == "local_reference":
        files, _ = collect_candidate_files(lib_dir / "reference", meta)
        if not files:
            raise FileNotFoundError(f"No reference in {lib_dir / 'reference'}")
        return files
    if not meta.oracle_module:
        raise ValueError(f"stdlib oracle library {meta.library_id} is missing oracle_module")
    entry = meta.entry_module or f"{meta.library_id}.py"
    if meta.public_api:
        allowed_repr = repr(tuple(meta.public_api))
        shim_src = (
            f"import {meta.oracle_module} as _ref_mod\n"
            f"for _k in {allowed_repr}:\n"
            "    if hasattr(_ref_mod, _k):\n"
            "        globals()[_k] = getattr(_ref_mod, _k)\n"
        )
    else:
        shim_src = (
            f"import {meta.oracle_module} as _ref_mod\n"
            "for _k in dir(_ref_mod):\n"
            "    if not _k.startswith('_'):\n"
            "        globals()[_k] = getattr(_ref_mod, _k)\n"
        )
    return {entry: shim_src}


def _with_secret_names(files: dict[str, str]) -> dict[str, str]:
    """An erased entry with private names that no test can know, in place of `_p_0` and so on."""
    secret = secrets.token_hex(4)
    return {path: re.sub(r"\b_?_p_\d+\b", rf"\g<0>_{secret}", text) for path, text in files.items()}


class _Outcome(enum.Enum):
    PASSED = 80
    FAILED = 81
    ERROR = 82
    TIMEOUT = 83


# Pytest normally exits with 1 for both a test failure and a fixture error. Only
# a complete run can send one of our two verdicts. No text from stdout counts.
_RESULT_PLUGIN = f"""
import pytest

calls = failures = 0
incomplete = False

def pytest_runtest_logreport(report):
    global calls, failures, incomplete
    if report.when == 'call':
        calls += 1
        failures += report.failed
    elif report.failed:
        incomplete = True
    if report.skipped or hasattr(report, 'wasxfail'):
        incomplete = True

def pytest_sessionfinish(session, exitstatus):
    if incomplete or not calls or calls != session.testscollected:
        return
    if exitstatus == pytest.ExitCode.OK and not failures:
        session.exitstatus = {_Outcome.PASSED.value}
    elif exitstatus == pytest.ExitCode.TESTS_FAILED and 0 < failures == session.testsfailed:
        session.exitstatus = {_Outcome.FAILED.value}
"""


def _run_pytest_subprocess(
    test_path: pathlib.Path,
    files: dict[str, str],
    lib_dir: pathlib.Path,
    meta: TargetMetadata,
    *,
    timeout_s: float = 20.0,
    hash_seed: int | None = None,
    k_expr: str | None = None,
) -> tuple[_Outcome, str]:
    """Run a test file with `files` as the library. Only completed test calls can break it."""
    try:
        with materialize_erased_stage(files) as stage_dir:
            proc = isolation.run_pytest(
                test_path,
                *(("-k", k_expr) if k_expr else ()),
                submission=stage_dir,
                lib_dir=lib_dir,
                meta=meta,
                variables={} if hash_seed is None else {"PYTHONHASHSEED": str(hash_seed)},
                plugin=("_kolmolib_breaker_result", _RESULT_PLUGIN),
                timeout_s=timeout_s,
            )
        if proc.returncode in (_Outcome.PASSED.value, _Outcome.FAILED.value):
            return _Outcome(proc.returncode), proc.stdout.strip()
        return _Outcome.ERROR, proc.stdout.strip()
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", "replace")
        return _Outcome.TIMEOUT, f"{output}\nTIMEOUT: pytest exceeded {timeout_s}s".strip()


@contextlib.contextmanager
def _scratch_tests(lib_dir: pathlib.Path, *, full_suite: bool) -> Iterator[pathlib.Path]:
    """Make a disposable fixture tree without changing the library used for isolation."""
    with tempfile.TemporaryDirectory(prefix="kolmolib_brk_", dir=_shm_base()) as tmp:
        source = lib_dir / "tests_public"
        tests = pathlib.Path(tmp) / lib_dir.name / "tests_public"
        if full_suite:
            # A link in the copy could redirect a write to the real regression file.
            shutil.copytree(
                source, tests, symlinks=True, copy_function=shutil.copyfile,
                ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
            )
            if any(item.is_symlink() for item in tests.rglob("*")):
                raise UnsafeText("A Breaker preview needs a tests_public folder without links")
            tests.chmod(0o700)
        else:
            tests.mkdir(parents=True)
            shutil.copyfile(source / "conftest.py", tests / "conftest.py")

        # Graph fixtures locate their reference relative to conftest.py. A zipapp
        # can be anywhere, so the package location is no guide to the checkout.
        reference = lib_dir / "reference"
        if reference.is_dir():
            (tests.parent / "reference").symlink_to(reference, target_is_directory=True)
        yield tests


@contextlib.contextmanager
def _regression_directory(lib_dir: pathlib.Path, *, preview: bool) -> Iterator[pathlib.Path]:
    if preview:
        with _scratch_tests(lib_dir, full_suite=True) as tests:
            yield tests
    else:
        with (lib_dir / ".board.lock").open("w", encoding="utf-8") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield lib_dir / "tests_public"


def _run_isolated_pytest(
    test_src: str,
    lib_dir: pathlib.Path,
    files: dict[str, str],
    meta: TargetMetadata,
    *,
    timeout_s: float = 20.0,
    hash_seed: int | None = None,
) -> tuple[_Outcome, str]:
    with _scratch_tests(lib_dir, full_suite=False) as tests:
        test_path = tests / "test_counterexample.py"
        test_path.write_text(test_src, encoding="utf-8")
        return _run_pytest_subprocess(
            test_path, files, lib_dir, meta, timeout_s=timeout_s, hash_seed=hash_seed
        )


def _dir_tree_sha256(path: pathlib.Path) -> str:
    if not path.exists():
        return ""
    files: dict[str, str] = {}
    if path.is_file():
        files[path.name] = path.read_text(encoding="utf-8")
    else:
        for pyf in sorted(p for p in path.rglob("*.py") if "__pycache__" not in p.parts):
            files[pyf.relative_to(path).as_posix()] = pyf.read_text(encoding="utf-8")
    return compute_files_sha256(files) if files else ""


def _inconclusive(candidate: str, outcome: _Outcome, output: str) -> tuple[dict[str, Any], int]:
    reason = first_pytest_error(output)
    return {
        "accepted": False,
        "error": f"Could not verify the counterexample on {candidate}: {reason}",
        "first_error": reason,
        "timed_out": outcome is _Outcome.TIMEOUT,
        "candidate_output": output,
    }, 1


def _measured_failure(report: Mapping[str, object]) -> bool:
    """A missing or failed grader may also return pass_all_gates=False."""
    if any(report.get(key) for key in ("timeout", "skipped", "runtime_error", "sandbox_violation", "error")):
        return False
    for key in ("speed_ratio", "peak_mem_ratio"):
        ratio = report.get(key)
        if isinstance(ratio, bool) or not isinstance(ratio, (float, int)) or ratio < 0:
            return False
        if isinstance(ratio, float) and not math.isfinite(ratio):
            return False
    return report.get("pass_all_gates") is False and (
        report.get("pass_speed_gate") is False or report.get("pass_mem_gate") is False
    )


def submit_counterexample(
    lib_dir: pathlib.Path | str,
    candidate_id: str,
    test_file: pathlib.Path | str,
    *,
    preview: bool = False,
    agent: str = "breaker",
    note: str = "",
    check_speed: bool = False,
    speed_checker: Callable[[pathlib.Path], Mapping[str, object]] | None = None,
    timeout_s: float = 15.0,
    hash_seeds: tuple[int, ...] = BREAKER_HASH_SEEDS,
) -> tuple[dict[str, Any], int]:
    """Validate and submit a Breaker counterexample against `candidate_id` under `lib_dir`.

    With `preview=True`, verify a temporary copy of the regression suite and report
    `would_accept` and (on success) `would_break`. Never lock or write the board.

    Entries run as `score` runs them (see `erased_entry`), so that both reach the same verdict. In
    steps 2 and 3 they also get new private names for each run, so that no test can depend on those.

    1. Validates size limit, syntax, anti-smuggling, public-API scope AST contract, and at least
       one top-level test function.
    2. Verifies the test passes deterministically on BOTH `reference` AND `baseline` across
       5 distinct `PYTHONHASHSEED` values (rejecting hash-seed flakes and baseline-breaking tests).
    3. Requires a failing test call or an explicitly requested, measured speed/memory failure.
       An incomplete test run (including a timeout) cannot mark an entry broken.
    4. Appends namespaced regression test to `tests_public/test_breaker_regressions.py` under
       `.board.lock`, verifies that with the **installed** regression the reference and the baseline
       pass and the target fails, re-checks ALL active non-broken leaderboard candidates with the
       installed regression, appends a `breaker` event, and rebuilds `status.json`. If anything stops
       it before the event is on record, the regression is taken out again.
    """
    report, status = _check_counterexample(
        lib_dir, candidate_id, test_file, preview=preview, agent=agent, note=note,
        check_speed=check_speed, speed_checker=speed_checker, timeout_s=timeout_s, hash_seeds=hash_seeds,
    )
    if preview:
        report.update(preview=True, would_accept=status == 0, accepted=False)
    return report, status


def _check_counterexample(
    lib_dir: pathlib.Path | str,
    candidate_id: str,
    test_file: pathlib.Path | str,
    *,
    preview: bool,
    agent: str,
    note: str,
    check_speed: bool,
    speed_checker: Callable[[pathlib.Path], Mapping[str, object]] | None,
    timeout_s: float,
    hash_seeds: tuple[int, ...],
) -> tuple[dict[str, Any], int]:
    agent = OneLine(agent)
    lib_path = pathlib.Path(lib_dir).resolve()
    meta = load_metadata(lib_path)

    try:
        entry = find_entry(lib_path, candidate_id, archive_first=True)
    except FileNotFoundError as error:
        return {"accepted": False, "error": str(error)}, 1
    candidate_id, cand_dir = entry.name, entry.path.resolve()

    test_path = pathlib.Path(os.path.abspath(test_file))
    if not test_path.is_file():
        return {"accepted": False, "error": f"Test file not found: {test_path}"}, 1
    sources, issues = read_sources({test_path.name: test_path}, most_bytes=MAX_TEST_FILE_BYTES)
    if issues:
        return {"accepted": False, "error": f"Cannot use the test file: {', '.join(issues)}"}, 1
    test_src = sources[test_path.name]

    try:
        tree = ast.parse(test_src)
    except SyntaxError as exc:
        return {"accepted": False, "error": f"SyntaxError: {exc}"}, 1

    # Strict allowlist: empty allowed_imports is set() (NEVER None!)
    allowed = set(meta.allowed_imports) | {"pytest"}
    baseline_dir = lib_path / "archive" / meta.baseline_candidate
    library = {
        p.relative_to(baseline_dir).as_posix(): p.read_text(encoding="utf-8")
        for p in sorted(baseline_dir.rglob("*.py"))
    }
    flags = audit_smuggling(test_src, allowed_imports=allowed, library=library)
    if flags:
        return {
            "accepted": False,
            "error": f"Test file failed anti-smuggling audit: {flags}",
            "smuggling_flags": flags,
        }, 1

    fixtures = library_fixtures(lib_path)
    if not fixtures:
        return {"accepted": False, "error": "tests_public/conftest.py defines no fixture"}, 1
    violations = validate_breaker_test_ast(test_src, meta, fixtures)
    if violations:
        reasons = "".join(f"\n  line {each.line}: {each.reason}" for each in violations)
        return {
            "accepted": False,
            "error": f"The test file breaks the Breaker contract:{reasons}",
            "contract_violations": [
                {"rule": each.rule.value, "line": each.line, "reason": each.reason}
                for each in violations
            ],
        }, 1

    test_fns: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name.startswith("test_"):
            test_fns.append(stmt.name)
        elif isinstance(stmt, ast.ClassDef) and stmt.name.startswith("Test"):
            for m in stmt.body:
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test_"):
                    test_fns.append(f"{stmt.name}.{m.name}")
    if not test_fns:
        return {
            "accepted": False,
            "error": "Test file must define at least one top-level `def test_*` function.",
        }, 1

    try:
        baseline, target = (erased_entry(path, meta) for path in (baseline_dir, cand_dir))
    except EntryRefused as refusal:
        return {"accepted": False, "error": str(refusal)}, 1
    reference = _reference_files(lib_path, meta)

    # 2a. Verify reference PASSES across ALL 5 PYTHONHASHSEED values
    for seed in hash_seeds:
        ref_result, ref_out = _run_isolated_pytest(
            test_src, lib_path, reference, meta, timeout_s=timeout_s, hash_seed=seed
        )
        if ref_result is _Outcome.TIMEOUT:
            return {
                "accepted": False,
                "error": f"Counterexample timed out on reference (PYTHONHASHSEED={seed})",
                "timed_out": True,
                "reference_output": ref_out,
            }, 1
        if ref_result is not _Outcome.PASSED:
            reason = first_pytest_error(ref_out)
            return {
                "accepted": False,
                "error": f"Counterexample FAILED on reference (PYTHONHASHSEED={seed}): {reason}",
                "first_error": reason,
                "reference_output": ref_out,
            }, 1

    # 2b. Verify baseline PASSES across ALL 5 PYTHONHASHSEED values
    for seed in hash_seeds:
        base_result, base_out = _run_isolated_pytest(
            test_src, lib_path, _with_secret_names(baseline), meta, timeout_s=timeout_s, hash_seed=seed
        )
        if base_result is _Outcome.TIMEOUT:
            return {
                "accepted": False,
                "error": f"Counterexample timed out on baseline {meta.baseline_candidate} (PYTHONHASHSEED={seed})",
                "timed_out": True,
                "baseline_output": base_out,
            }, 1
        if base_result is not _Outcome.PASSED:
            reason = first_pytest_error(base_out)
            return {
                "accepted": False,
                "error": (
                    f"Counterexample FAILED on baseline {meta.baseline_candidate} "
                    f"(PYTHONHASHSEED={seed}): {reason}\n"
                    "  An entry runs without its docstrings, annotations and error messages, and its "
                    "private names are replaced. A test may not depend on any of these."
                ),
                "first_error": reason,
                "baseline_output": base_out,
            }, 1

    # 3. Verify target candidate FAILS cleanly
    target_result, cand_out = _run_isolated_pytest(
        test_src, lib_path, _with_secret_names(target), meta, timeout_s=timeout_s, hash_seed=hash_seeds[0]
    )
    failure_mode = "functional"
    if target_result in (_Outcome.ERROR, _Outcome.TIMEOUT):
        return _inconclusive(candidate_id, target_result, cand_out)
    if target_result is _Outcome.PASSED:
        if check_speed and speed_checker is not None:
            sp = speed_checker(cand_dir)
            if sp.get("pass_all_gates", False):
                return {
                    "accepted": False,
                    "error": "Candidate passed both counterexample test and speed/mem gate",
                }, 1
            if not _measured_failure(sp):
                return {"accepted": False, "error": "No conclusive speed or memory measurement"}, 1
            failure_mode = f"speed_mem (speed={sp['speed_ratio']}x, mem={sp['peak_mem_ratio']}x)"
        else:
            return {
                "accepted": False,
                "error": "Target candidate PASSED the submitted counterexample (no bug demonstrated)",
                "candidate_output": cand_out,
            }, 1

    # 4. Run the installed suite in the real locked library or in a disposable copy.
    with _regression_directory(lib_path, preview=preview) as tests_dir:
        reg_file = tests_dir / "test_breaker_regressions.py"
        with contextlib.ExitStack() as undo:
            reg_file.parent.mkdir(parents=True, exist_ok=True)
            had_prev = reg_file.is_file()
            prev_text = (
                reg_file.read_text(encoding="utf-8")
                if had_prev
                else _DEFAULT_REGRESSIONS_HEADER
            )

            def _rollback() -> None:
                if had_prev:
                    reg_file.write_text(prev_text, encoding="utf-8")
                elif reg_file.exists():
                    reg_file.unlink()

            undo.callback(_rollback)
            reg_id = next_regression_id(reg_file)
            namespaced = namespace_test_source(test_src, reg_id)
            ts = utc_now_iso()
            # pytest runs this file, so nothing goes into it but the audited test. Who wrote the test,
            # and against which entry, is in `history.jsonl` under the same id.
            banner = f"\n\n# --- Breaker regression {reg_id} ---\n"
            reg_file.write_text(prev_text.rstrip() + banner + namespaced + "\n", encoding="utf-8")

            # 4a. Installed regression file must pass on reference
            installed_ref, ver_ref_out = _run_pytest_subprocess(
                reg_file, reference, lib_path, meta, timeout_s=max(30.0, timeout_s)
            )
            if installed_ref is not _Outcome.PASSED:
                reason = first_pytest_error(ver_ref_out)
                return {
                    "accepted": False,
                    "error": f"Installed namespaced regression file failed verification on reference: {reason}",
                    "first_error": reason,
                    "timed_out": installed_ref is _Outcome.TIMEOUT,
                    "reference_output": ver_ref_out,
                }, 1

            # 4b. The baseline must still pass all the public tests, exactly as `score` runs them
            with materialize_erased_stage(baseline) as stage_dir:
                public_tests = run_public_pytest(lib_path, stage_dir, meta, tests_dir=tests_dir)
            if not public_tests["all_passed"]:
                reason = public_tests["first_error"]
                return {
                    "accepted": False,
                    "error": f"The baseline fails the public tests once this one is added: {reason}",
                    "first_error": reason,
                    "timed_out": public_tests.get("timeout", False),
                    "baseline_output": public_tests["tail"],
                }, 1

            # 4c. Namespacing must preserve the result, including for an optional speed check.
            installed_target, ver_tgt_out = _run_pytest_subprocess(
                reg_file, target, lib_path, meta, timeout_s=timeout_s, k_expr=reg_id
            )
            if installed_target is not target_result:
                return _inconclusive(candidate_id, installed_target, ver_tgt_out)

            # 4d. Re-check ALL active non-broken leaderboard candidates against the INSTALLED regression
            broken_set: set[str] = {candidate_id}
            broken_digests: set[str] = set()
            tgt_digest = _dir_tree_sha256(cand_dir)
            if tgt_digest:
                broken_digests.add(tgt_digest)

            current_status = load_status(lib_path)
            rechecked: dict[str, bool] = {candidate_id: False}
            if current_status is not None:
                for row in current_status.leaderboard:
                    cname = PathSegment(row["candidate"])
                    if row.get("broken_by_breaker", False) or cname == candidate_id:
                        continue
                    other_dir = lib_path / "archive" / cname
                    try:
                        other = erased_entry(other_dir, meta)
                    except EntryRefused as refusal:
                        return {"accepted": False, "error": str(refusal)}, 1
                    other_result, out_other = _run_pytest_subprocess(
                        reg_file, other, lib_path, meta, timeout_s=timeout_s, k_expr=reg_id
                    )
                    if other_result in (_Outcome.ERROR, _Outcome.TIMEOUT):
                        return _inconclusive(cname, other_result, out_other)
                    passed_other = other_result is _Outcome.PASSED
                    rechecked[cname] = passed_other
                    if not passed_other:
                        broken_set.add(cname)
                        row_digest = str(row.get("tree_sha256") or "") or _dir_tree_sha256(other_dir)
                        if row_digest:
                            broken_digests.add(row_digest)

            if preview:
                return {
                    "library_id": meta.library_id,
                    "target_candidate": candidate_id,
                    "would_break": sorted(broken_set),
                    "rechecked_candidates": rechecked,
                    "failure_mode": failure_mode,
                    "test_functions": test_fns,
                }, 0

            record = BreakerRecord(
                timestamp=ts,
                library_id=meta.library_id,
                regression_id=reg_id,
                target_candidate=candidate_id,
                broken_candidates=tuple(sorted(broken_set)),
                broken_digests=tuple(sorted(broken_digests)),
                agent=agent,
                failure_mode=failure_mode,
                test_functions=tuple(test_fns),
                note=note,
            )
            with (lib_path / "history.jsonl").open("a", encoding="utf-8") as hf:
                hf.write(json.dumps(record.to_dict()) + "\n")
            undo.pop_all()  # the test is on record now, so it stays

            new_status = rebuild_board_status(lib_path, _locked=True)
            return {
                "accepted": True,
                "regression_id": reg_id,
                "library_id": meta.library_id,
                "target_candidate": candidate_id,
                "broken_candidates": sorted(broken_set),
                "broken_digests": sorted(broken_digests),
                "rechecked_candidates": rechecked,
                "failure_mode": failure_mode,
                "test_functions": test_fns,
                "current_best": new_status.current_best,
                "active_breaker_regressions": new_status.active_breaker_regressions,
            }, 0

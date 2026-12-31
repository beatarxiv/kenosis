"""What a submission may say, checked before any of it runs.

Everything is written out: the modules a submission can import, the names each module offers, and
the builtins, attributes and double-underscore names it can use. Anything not listed is refused.
A library's metadata can leave modules out. It can never add one: that takes an edit to this file.

What is checked must be the exact text that will run. The caller first writes the source out again
without annotations and docstrings, then audits the result and runs that. So annotations get no
special treatment here: an honest one is gone by now, and one that is left is code like any other.

The rules close the ways to reach an attribute through a string (`string.Formatter`, fields in
`str.format`, `operator.attrgetter`, positional class patterns, ...) and the ways to get hold of a
module object, whose other attributes nobody listed.

This is the first of two layers, and it is a filter, not the boundary. The boundary is the separate
process in `kolmolib.isolation`, which never holds the oracle, the reference or the expected
answers.

The approach and much of the list content come from the original Kenosis prototype.

Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import ast
import builtins
import pathlib
import re
import string
import sys
import types
import typing
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass

from kolmolib.python313 import BUILTIN_NAMES, parse_source


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


# ----------------------------------------- The Lists
# What each module offers, for `from m import n` and `m.n` alike. "Every public name" would not be a
# safe rule: `typing.sys` and `re.enum` are public. Left out on purpose:
#   dataclasses                 builds source code from field names and runs it
#   functools.update_wrapper, wraps, singledispatch   take attribute names, or evaluate annotations
#   operator.attrgetter, methodcaller; string.Formatter   read attributes named by a string
#   typing.get_type_hints, ForwardRef   evaluate strings
LISTED_NAMES: Mapping[str, frozenset[str]] = {
    "__future__": _names("annotations"),
    "bisect": _names("bisect bisect_left bisect_right insort insort_left insort_right"),
    "collections": _names(
        "ChainMap Counter OrderedDict UserDict UserList UserString defaultdict deque namedtuple"
    ),
    "collections.abc": _names("""
        Callable Collection Container Generator Hashable ItemsView Iterable Iterator KeysView Mapping
        MappingView MutableMapping MutableSequence MutableSet Reversible Sequence Set Sized ValuesView
    """),
    "copy": _names("copy deepcopy"),
    "decimal": _names("""
        Context Decimal DivisionByZero InvalidOperation ROUND_05UP ROUND_CEILING ROUND_DOWN ROUND_FLOOR
        ROUND_HALF_DOWN ROUND_HALF_EVEN ROUND_HALF_UP ROUND_UP localcontext
    """),
    "fractions": _names("Fraction"),
    "functools": _names(
        "cache cached_property cmp_to_key lru_cache partial partialmethod reduce total_ordering"
    ),
    "heapq": _names("heapify heappop heappush heappushpop heapreplace merge nlargest nsmallest"),
    "itertools": _names("""
        accumulate batched chain combinations combinations_with_replacement compress count cycle dropwhile
        filterfalse groupby islice pairwise permutations product repeat starmap takewhile tee zip_longest
    """),
    "math": _names("""
        acos acosh asin asinh atan atan2 atanh cbrt ceil comb copysign cos cosh degrees dist e erf erfc exp
        exp2 expm1 fabs factorial floor fma fmod frexp fsum gamma gcd hypot inf isclose isfinite isinf isnan
        isqrt lcm ldexp lgamma log log10 log1p log2 modf nan nextafter perm pi pow prod radians remainder
        sin sinh sqrt sumprod tan tanh tau trunc ulp
    """),
    "numbers": _names("Complex Integral Number Rational Real"),
    "operator": _names("""
        abs add and_ call concat contains countOf delitem eq floordiv ge getitem gt iadd iand iconcat
        ifloordiv ilshift imatmul imod imul index indexOf inv invert ior ipow irshift is_ is_not isub
        itemgetter itruediv ixor le length_hint lshift lt matmul mod mul ne neg not_ or_ pos pow rshift
        setitem sub truediv truth xor
    """),
    # Only the Breaker's test files are ever allowed to import pytest.
    "pytest": _names("approx fixture mark param raises"),
    "re": _names("""
        A ASCII DOTALL I IGNORECASE M MULTILINE Match NOFLAG Pattern S U UNICODE VERBOSE X compile error
        escape findall finditer fullmatch match search split sub subn
    """),
    "string": _names("""
        ascii_letters ascii_lowercase ascii_uppercase capwords digits hexdigits octdigits printable
        punctuation whitespace
    """),
    "sys": _names("byteorder float_info hash_info int_info maxsize maxunicode version_info"),
    "types": _names(
        "EllipsisType GenericAlias MappingProxyType NoneType NotImplementedType SimpleNamespace UnionType"
    ),
    "typing": _names("""
        AbstractSet Annotated Any AnyStr Callable ChainMap ClassVar Collection Container Counter
        DefaultDict Deque Dict Final FrozenSet Generator Hashable ItemsView Iterable Iterator KeysView
        List Literal Mapping MappingView Match MutableMapping MutableSequence MutableSet Never NoReturn
        Optional OrderedDict Pattern Reversible Self Sequence Set Sized SupportsAbs SupportsFloat
        SupportsIndex SupportsInt SupportsRound Text Tuple Type Union ValuesView
    """),
}

# `typing` names are for annotations, which are gone from the text that is audited. The import stays
# behind, so it is allowed. Used as values they turn strings into code (`List["..."]` holds a
# ForwardRef).
ANNOTATION_ONLY_MODULES: frozenset[str] = _names("typing")

LISTED_BUILTINS: frozenset[str] = _names("""
    Ellipsis NotImplemented abs all any ascii bin bool bytearray bytes callable chr classmethod complex
    dict divmod enumerate filter float format frozenset getattr hasattr hash hex id int isinstance
    issubclass iter len list map max min next object oct ord pow property range repr reversed round set
    slice sorted staticmethod str sum super tuple type zip
    ArithmeticError AssertionError AttributeError BaseException BaseExceptionGroup BufferError EOFError
    Exception ExceptionGroup FloatingPointError GeneratorExit ImportError IndexError KeyError LookupError
    MemoryError NameError NotImplementedError OSError OverflowError RecursionError ReferenceError
    RuntimeError StopAsyncIteration StopIteration SyntaxError TimeoutError TypeError UnboundLocalError
    UnicodeDecodeError UnicodeEncodeError UnicodeError ValueError ZeroDivisionError
""")

# Attributes of plain values and of the listed classes. A submission may also use every attribute it
# defines itself.
LISTED_ATTRIBUTES: frozenset[str] = _names("""
    as_integer_ratio bit_count bit_length conjugate denominator from_bytes fromhex hex imag is_integer
    numerator real to_bytes
    capitalize casefold center count decode encode endswith expandtabs find index isalnum isalpha isascii
    isdecimal isdigit isidentifier islower isnumeric isprintable isspace istitle isupper join ljust lower
    lstrip maketrans partition removeprefix removesuffix replace rfind rindex rjust rpartition rsplit
    rstrip split splitlines startswith strip swapcase title translate upper zfill
    add append appendleft clear copy data default_factory difference difference_update discard elements
    extend extendleft from_iterable fromkeys get indices insert intersection intersection_update
    isdisjoint issubset issuperset items keys mapping maps maxlen most_common move_to_end new_child
    parents pop popitem popleft remove reverse rotate setdefault sort start step stop subtract
    symmetric_difference symmetric_difference_update total union update values
    _asdict _field_defaults _fields _make _replace
    from_decimal from_float limit_denominator
    Emax Emin Etiny Etop abs adjusted as_tuple canonical capitals clamp clear_flags clear_traps compare
    compare_signal compare_total compare_total_mag copy_abs copy_decimal copy_negate copy_sign
    create_decimal create_decimal_from_float digits divide divide_int divmod exp exponent fma is_canonical
    is_finite is_infinite is_nan is_normal is_qnan is_signed is_snan is_subnormal is_zero ln log10 logb
    logical_and logical_invert logical_or logical_xor max max_mag min min_mag minus multiply next_minus
    next_plus next_toward normalize number_class plus power prec quantize radix remainder remainder_near
    rounding same_quantum scaleb shift sign sqrt to_eng_string to_integral to_integral_exact
    to_integral_value to_sci_string traps
    end endpos expand findall finditer flags fullmatch group groupdict groupindex groups lastgroup
    lastindex match pattern pos re regs scanner search span string sub subn
    args close send throw value
    add_note characters_written colno derive encoding end_lineno end_offset errno exceptions filename
    filename2 lineno message msg name name_from object offset path reason strerror subgroup text
    with_traceback
    cache_clear cache_info cache_parameters currsize deleter fdel fget fset func getter hits keywords
    maxsize misses setter
    algorithm bits_per_digit cutoff default_max_str_digits dig epsilon hash_bits inf major mant_dig
    max_10_exp max_exp micro min_10_exp min_exp minor modulus nan releaselevel rounds seed_bits serial
    sizeof_digit str_digits_check_threshold width
    parametrize type
""")

# Double-underscore methods a class may define and call by name.
DUNDER_METHODS: frozenset[str] = _names("""
    __abs__ __add__ __and__ __bool__ __bytes__ __call__ __ceil__ __complex__ __contains__ __delitem__
    __divmod__ __enter__ __eq__ __exit__ __float__ __floor__ __floordiv__ __format__ __ge__ __getitem__
    __gt__ __hash__ __iadd__ __iand__ __ifloordiv__ __ilshift__ __imatmul__ __imod__ __imul__ __index__
    __init__ __init_subclass__ __int__ __invert__ __ior__ __ipow__ __irshift__ __isub__ __iter__
    __itruediv__ __ixor__ __le__ __len__ __length_hint__ __lshift__ __lt__ __matmul__ __missing__ __mod__
    __mul__ __ne__ __neg__ __new__ __next__ __or__ __pos__ __pow__ __radd__ __rand__ __rdivmod__ __repr__
    __reversed__ __rfloordiv__ __rlshift__ __rmatmul__ __rmod__ __rmul__ __ror__ __round__ __rpow__
    __rrshift__ __rshift__ __rsub__ __rtruediv__ __rxor__ __setitem__ __str__ __sub__ __truediv__
    __trunc__ __xor__
""")
DEFINABLE_DUNDERS: frozenset[str] = DUNDER_METHODS | _names("""
    __all__ __class_getitem__ __delete__ __get__ __reduce__ __set__ __set_name__ __slots__
""")
READABLE_DUNDERS: frozenset[str] = DUNDER_METHODS | _names("__class__ __name__ __qualname__")

MAX_ALLOWED_INT_LITERAL_BITS: int = 256

# Classes whose positional pattern, `case int(n)`, binds the whole value. Any other class would bind
# the attributes that its `__match_args__` names with strings.
_WHOLE_VALUE_PATTERNS: frozenset[str] = _names(
    "bool bytearray bytes dict float frozenset int list set str tuple"
)

_TYPE_PARAM_NODES: tuple[type[ast.AST], ...] = tuple(
    getattr(ast, name) for name in ("TypeVar", "ParamSpec", "TypeVarTuple") if hasattr(ast, name)
)

_BUILTIN_NAMES: frozenset[str] = frozenset(BUILTIN_NAMES)
_BUILTIN_CLASSES: frozenset[str] = frozenset(
    name for name in _BUILTIN_NAMES if isinstance(getattr(builtins, name, None), type)
)


# ----------------------------------------- Identifiers and Paths
def is_private_name(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def is_dunder_name(name: str) -> bool:
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


def path_to_mod_key(rel_path: str) -> tuple[str, bool]:
    """Convert a POSIX relative `.py` path to `(mod_key, is_pkg)`."""
    p = pathlib.PurePosixPath(rel_path.replace("\\", "/"))
    parts = list(p.parts)
    if not parts:
        return "", False
    if parts[-1] == "__init__.py":
        return ".".join(parts[:-1]), True
    stem = parts[-1][:-3] if parts[-1].endswith(".py") else parts[-1]
    return ".".join([*parts[:-1], stem]), False


def resolve_relative_import(
    current_mod_key: str, current_is_pkg: bool, level: int, module: str | None
) -> str | None:
    """Resolve `from ...module import ...` (`level >= 1`) to a dotted package-internal module key."""
    if level < 1:
        return None
    if current_is_pkg:
        pkg_parts = current_mod_key.split(".") if current_mod_key else []
    else:
        parts = current_mod_key.split(".") if current_mod_key else []
        pkg_parts = parts[:-1]
    up = level - 1
    if up > len(pkg_parts):
        return None
    base_parts = pkg_parts[: len(pkg_parts) - up]
    if module:
        mod_parts = [x for x in module.split(".") if x]
        return ".".join([*base_parts, *mod_parts])
    return ".".join(base_parts)


def _interpreter_internals() -> frozenset[str]:
    """Attributes of frames, code, tracebacks, generators and the like, read from this interpreter.

    Refused even when a submission defines the same name, because the audit cannot tell its object
    from the interpreter's.
    """
    kinds: tuple[type, ...] = (
        types.FrameType, types.CodeType, types.TracebackType, types.FunctionType, types.MethodType,
        types.BuiltinFunctionType, types.ModuleType, types.CellType, types.GeneratorType,
        types.CoroutineType, types.AsyncGeneratorType, type, typing.ForwardRef, type(re.RegexFlag),
    )
    found = {name for kind in kinds for name in dir(kind) if not is_dunder_name(name)}
    return frozenset(found) - LISTED_ATTRIBUTES


# `obj` is `AttributeError.obj`, the object that lacked an attribute, which can be a module. `tb` and
# `traceback` are how `pytest.raises` hands out frames.
REFUSED_ATTRIBUTES: frozenset[str] = _interpreter_internals() | _names("""
    delattr eval exec exec_module format format_map getattr globals import_module load_module locals
    obj setattr tb traceback vars
""")


# ----------------------------------------- What a File Binds
@dataclass(frozen=True)
class _Module:
    """A module a name can stand for: a listed one, or a file of the submission."""

    key: str
    internal: bool


@dataclass(frozen=True)
class _Imported:
    """One name bound by an import. It stands for a module, or for `name` taken from `origin`."""

    local: str
    module: _Module | None = None
    origin: _Module | None = None
    name: str = ""


def _bound_names(nodes: Iterable[ast.AST]) -> Iterator[str]:
    """Every name that one of the nodes binds, leaving out imports."""
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, *_TYPE_PARAM_NODES)):
            yield node.name  # type: ignore[attr-defined]
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            yield node.id
        elif isinstance(node, ast.arg):
            yield node.arg
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            yield node.name
        elif isinstance(node, ast.MatchMapping) and node.rest:
            yield node.rest


def _own_scope(body: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """The nodes that run in a module or class body itself, not in nested functions and classes."""
    stack = list(body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))


class _File:
    """One parsed file and what its names stand for."""

    def __init__(self, path: str, src: str, key: str, is_pkg: bool) -> None:
        self.tree = parse_source(src, path)
        self.key = key
        self.is_pkg = is_pkg
        self.bound = frozenset(_bound_names(ast.walk(self.tree)))
        self.bound_at_top = frozenset(_bound_names(_own_scope(self.tree.body))) | {
            name for node in ast.walk(self.tree) if isinstance(node, ast.Global) for name in node.names
        }
        self.imports: list[_Imported] = []
        self.stars: list[_Module] = []  # files imported with `from x import *`
        self.modules: dict[str, _Module] = {}
        self.refusals: set[str] = set()

    def listed_value(self, local: str) -> str:
        """`module.name` when `local` can only be that import from a listed module, else empty."""
        found = {
            f"{item.origin.key}.{item.name}" if item.origin and not item.origin.internal else ""
            for item in self.imports
            if item.local == local
        }
        return found.pop() if len(found) == 1 and local not in self.bound else ""


class _Submission:
    """All files whose names count: those under audit and the library they build on."""

    def __init__(
        self,
        files: Mapping[str, str],
        library: Mapping[str, str],
        allowed: frozenset[str] | None,
    ) -> None:
        self.allowed = allowed
        self.files: dict[str, _File] = {}
        self.library_keys = {path_to_mod_key(path)[0] for path in library}
        for path, src in {**library, **files}.items():
            key, is_pkg = path_to_mod_key(path)
            self.files[key] = _File(path, src, key, is_pkg)
        for file in self.files.values():
            self._bind_imports(file)
        self.library_names = frozenset(
            name for key in self.library_keys for name in self.exports(self.files[key])
        )
        # A test or an extension reaches the library's functions and files through a module object.
        self.attributes = (
            frozenset(name for file in self.files.values() for name in self._defined_attributes(file))
            | self.library_names
            | {key.rpartition(".")[2] for key in self.library_keys}
        )

    # Imports
    def _bind_imports(self, file: _File) -> None:
        if file.is_pkg:
            # Importing a submodule binds its name in the package, whatever the package itself says.
            prefix = f"{file.key}." if file.key else ""
            for key in self.files:
                leaf = key[len(prefix):]
                if key != file.key and key.startswith(prefix) and "." not in leaf:
                    file.modules[leaf] = _Module(key, internal=True)
        for node in ast.walk(file.tree):
            if isinstance(node, ast.Import):
                file.imports.extend(self._resolve_import(file, node))
            elif isinstance(node, ast.ImportFrom):
                file.imports.extend(self._resolve_import_from(file, node))
        file.modules.update({i.local: i.module for i in file.imports if i.module is not None})

    def _absolute(self, file: _File, dotted: str) -> _Module | None:
        """The module an absolute import names, or `None` after noting why it is refused."""
        root, _, rest = dotted.partition(".")
        if dotted in LISTED_NAMES:
            if self.allowed is None or root in self.allowed or dotted in self.allowed:
                return _Module(dotted, internal=False)
            file.refusals.add(f"import_unapproved:{root}")
            return None
        if root not in sys.stdlib_module_names:
            if dotted in self.files:
                return _Module(dotted, internal=True)
            # An extension imports the library it builds on by a name that metadata declares.
            if self.allowed is not None and root in self.allowed and rest in self.library_keys:
                return _Module(rest, internal=True)
        file.refusals.add(f"import_forbidden:{dotted}")
        return None

    def _resolve_import(self, file: _File, node: ast.Import) -> Iterator[_Imported]:
        for alias in node.names:
            module = self._absolute(file, alias.name)
            if module is not None and not alias.asname and "." in alias.name:
                # `import collections.abc` binds `collections`
                module = _Module(alias.name.split(".")[0], module.internal)
            yield _Imported(alias.asname or alias.name.split(".")[0], module=module)

    def _resolve_import_from(self, file: _File, node: ast.ImportFrom) -> Iterator[_Imported]:
        source: _Module | None
        if node.level:
            key = resolve_relative_import(file.key, file.is_pkg, node.level, node.module)
            source = _Module(key, internal=True) if key is not None and key in self.files else None
            if source is None:
                file.refusals.add(f"import_forbidden:{'.' * node.level}{node.module or ''}")
        elif node.module == "__future__":
            source = _Module("__future__", internal=False)  # allowed in every library
        else:
            source = self._absolute(file, node.module or "")
        for alias in node.names:
            if source is not None and alias.name == "*":
                if source.internal:
                    file.stars.append(source)
                else:
                    for name in LISTED_NAMES[source.key]:
                        yield _Imported(name, origin=source, name=name)
            elif alias.name != "*":
                inner = self.submodule(source, alias.name) if source is not None else None
                local = alias.asname or alias.name
                yield _Imported(local, inner, None if inner else source, alias.name)

    def submodule(self, module: _Module, name: str) -> _Module | None:
        key = f"{module.key}.{name}" if module.key else name
        known: Collection[str] = self.files if module.internal else LISTED_NAMES
        return _Module(key, module.internal) if key in known else None

    def module_of(self, file: _File, expr: ast.AST) -> _Module | None:
        """The module an expression stands for, when it is `alias` or `alias.submodule`."""
        if isinstance(expr, ast.Name):
            return file.modules.get(expr.id)
        if isinstance(expr, ast.Attribute):
            base = self.module_of(file, expr.value)
            return None if base is None else self.submodule(base, expr.attr)
        return None

    # Names
    def with_stars(self, file: _File) -> list[_File]:
        """The file and every file it star-imports, directly or not."""
        found = [file]
        for each in found:
            found += [
                f for f in (self.files[star.key] for star in each.stars) if f not in found
            ]
        return found

    def module_names(self, file: _File) -> frozenset[str]:
        """Names that may hold a module object in `file`: its own aliases and star-imported ones."""
        return frozenset(name for each in self.with_stars(file) for name in each.modules)

    def exports(self, file: _File) -> frozenset[str]:
        """Names another file can take from `file`, leaving out any that may hold a module."""
        found = {
            name
            for each in self.with_stars(file)
            for name in (*each.bound_at_top, *(i.local for i in each.imports))
        }
        return frozenset(found) - self.module_names(file)

    def offers(self, module: _Module, name: str) -> bool:
        """Whether `module.name` is a value a submission may use."""
        if module.internal:
            return name in self.exports(self.files[module.key])
        return name in LISTED_NAMES[module.key]

    def listed_value(self, file: _File, expr: ast.AST) -> str:
        """`module.name` when an expression names a listed value, else an empty string."""
        if isinstance(expr, ast.Name):
            return file.listed_value(expr.id)
        if isinstance(expr, ast.Attribute):
            base = self.module_of(file, expr.value)
            if base is not None and not base.internal:
                return f"{base.key}.{expr.attr}"
        return ""

    def _defined_attributes(self, file: _File) -> Iterator[str]:
        for node in ast.walk(file.tree):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
                yield node.attr
            elif isinstance(node, ast.ClassDef):
                for inner in _own_scope(node.body):
                    if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        yield inner.name
                    elif isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store):
                        yield inner.id
            elif isinstance(node, ast.Call):
                source = self.listed_value(file, node.func)
                if source == "collections.namedtuple":
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            yield from sub.value.replace(",", " ").split()
                elif source == "types.SimpleNamespace":
                    yield from (kw.arg for kw in node.keywords if kw.arg)

    def imports_module(self, key: str) -> bool:
        return any(
            key in (module.key for module in (item.module, item.origin) if module is not None)
            for file in self.files.values()
            for item in file.imports
        )


# ----------------------------------------- The Audit
def _is_plain_format(expr: ast.AST) -> bool:
    """Whether an expression is a string literal whose fields only name arguments: `{}`, `{0}`, `{x}`."""

    def plain(text: str) -> bool:
        try:
            parts = list(string.Formatter().parse(text))
        except ValueError:
            return False
        return all(
            field is None
            or ((not field or field.isdecimal() or field.isidentifier()) and plain(spec or ""))
            for _, field, spec, _ in parts
        )

    return isinstance(expr, ast.Constant) and isinstance(expr.value, str) and plain(expr.value)


class _Auditor(ast.NodeVisitor):
    """Collect the reasons one file is refused."""

    def __init__(self, submission: _Submission, file: _File, max_int_literal_bits: int) -> None:
        self.submission = submission
        self.file = file
        self.max_int_literal_bits = max_int_literal_bits
        self.module_names = submission.module_names(file)
        self.values = submission.exports(file) | (file.bound - self.module_names)
        self.classes_and_functions = _BUILTIN_CLASSES | {
            node.name
            for node in ast.walk(file.tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        self.annotation_only = {
            item.local
            for item in file.imports
            if item.origin is not None and item.origin.key in ANNOTATION_ONLY_MODULES
        }
        self.approved: set[int] = set()  # uses of `type`, `getattr` and `hasattr` found harmless
        self.flags: set[str] = set(file.refusals)

    def run(self) -> list[str]:
        for item in self.file.imports:
            if item.origin is not None and not self.submission.offers(item.origin, item.name):
                self.flags.add(f"module_name:{item.origin.key}.{item.name}")
        # `copy.copy` sets attributes named by the strings that `__reduce__` returns.
        copies = self.submission.imports_module("copy")
        for name in self.file.bound | {item.local for item in self.file.imports}:
            if is_dunder_name(name) and (
                name not in DEFINABLE_DUNDERS or (copies and name == "__reduce__")
            ):
                self.flags.add(f"dunder:{name}")
        for name in self.file.bound & self.module_names:
            self.flags.add(f"module_object:{name}")
        self.visit(self.file.tree)
        return sorted(self.flags)

    # Names and attributes
    def visit_Name(self, node: ast.Name) -> None:
        name = node.id
        if isinstance(node.ctx, ast.Store):
            return  # bindings are checked together in `run`
        if name in self.module_names:
            if not isinstance(node.ctx, ast.Del):
                self.flags.add(f"module_object:{name}")
        elif is_dunder_name(name):
            if name != "__name__" and name not in self.values:
                self.flags.add(f"dunder:{name}")
        elif name in _BUILTIN_NAMES:
            # Refused even where the file binds the name: a module-level name can fall back.
            if name not in LISTED_BUILTINS:
                self.flags.add(f"builtin:{name}")
            elif name in ("type", "getattr", "hasattr") and id(node) not in self.approved:
                self.flags.add(f"builtin_as_value:{name}")
        elif name in self.annotation_only:
            self.flags.add(f"annotation_only:{name}")
        elif name not in self.values and name not in self.submission.library_names:
            self.flags.add(f"unknown_name:{name}")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        module = self.submission.module_of(self.file, node.value)
        if module is not None:
            if self.submission.submodule(module, node.attr) or not isinstance(node.ctx, ast.Load):
                self.flags.add(f"module_object:{ast.unparse(node)}")
            elif not self.submission.offers(module, node.attr):
                self.flags.add(f"module_name:{module.key}.{node.attr}")
            elif module.key in ANNOTATION_ONLY_MODULES:
                self.flags.add(f"annotation_only:{node.attr}")
            return
        if node.attr in ("format", "format_map") and _is_plain_format(node.value):
            return
        self._check_attribute(node.attr, reading=isinstance(node.ctx, ast.Load))
        if node.attr == "__class__" and self._names_class_or_function(node.value):
            self.flags.add("builtin_as_value:type")
        self.visit(node.value)

    def _check_attribute(self, name: str, *, reading: bool = True) -> None:
        if is_dunder_name(name):
            if not (reading and name in READABLE_DUNDERS):
                self.flags.add(f"dunder:{name}")
        elif name in REFUSED_ATTRIBUTES or not (
            name in LISTED_ATTRIBUTES or name in self.submission.attributes
        ):
            self.flags.add(f"attribute:{name}")

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for keyword in node.keywords:
            self.flags.add(f"class_keyword:{keyword.arg or '**'}")
        if any(isinstance(inner, (ast.Import, ast.ImportFrom)) for inner in _own_scope(node.body)):
            self.flags.add(f"module_object:import_in_class:{node.name}")
        self.generic_visit(node)

    # Calls
    def visit_Call(self, node: ast.Call) -> None:
        called = node.func.id if isinstance(node.func, ast.Name) else ""
        if called in ("getattr", "hasattr"):
            self._check_getattr(node, called)
        elif called == "type":
            self._check_type_call(node)
        elif called not in self.values:  # not a function of the submission by the same name
            if called in ("isinstance", "issubclass") and len(node.args) == 2:
                kinds = node.args[1]
                self._approve_type(kinds.elts if isinstance(kinds, ast.Tuple) else [kinds])
            elif called in ("sorted", "min", "max"):
                self._check_type_as_key(node, [])
        if self.submission.listed_value(self.file, node.func) == "itertools.groupby":
            self._check_type_as_key(node, node.args[1:2])
        self.generic_visit(node)

    def _check_getattr(self, node: ast.Call, called: str) -> None:
        self.approved.add(id(node.func))
        name = node.args[1] if len(node.args) in (2, 3) and not node.keywords else None
        if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
            self.flags.add(f"attribute_by_string:{called}")
        elif called == "getattr":
            self._check_attribute(name.value, reading=False)

    # `type(x)` gives the class of a value. It may not give `type` itself or a function's class, make
    # a new class, or be passed around, except to `isinstance` and as a sort or grouping key.
    def _names_class_or_function(self, expr: ast.AST) -> bool:
        return (
            (isinstance(expr, ast.Name) and expr.id in self.classes_and_functions)
            or (isinstance(expr, ast.Attribute) and expr.attr == "__class__")
            or (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "type")
            or any(isinstance(sub, ast.Lambda) for sub in ast.walk(expr))
        )

    def _approve_type(self, exprs: Iterable[ast.expr]) -> None:
        self.approved |= {id(e) for e in exprs if isinstance(e, ast.Name) and e.id == "type"}

    def _check_type_call(self, node: ast.Call) -> None:
        self.approved.add(id(node.func))
        if len(node.args) != 1 or node.keywords or isinstance(node.args[0], ast.Starred):
            self.flags.add("class_from_strings:type")
        elif self._names_class_or_function(node.args[0]):
            self.flags.add("builtin_as_value:type")

    def _check_type_as_key(self, node: ast.Call, positional: list[ast.expr]) -> None:
        if node.args and not any(self._names_class_or_function(sub) for sub in ast.walk(node.args[0])):
            self._approve_type([*positional, *(kw.value for kw in node.keywords if kw.arg == "key")])

    # Patterns and literals
    def visit_MatchClass(self, node: ast.MatchClass) -> None:
        if node.patterns and not (
            isinstance(node.cls, ast.Name)
            and node.cls.id in _WHOLE_VALUE_PATTERNS
            and node.cls.id not in self.values
        ):
            self.flags.add("attribute_by_string:class_pattern")
        for name in node.kwd_attrs:
            self._check_attribute(name)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if type(node.value) is int and abs(node.value).bit_length() > self.max_int_literal_bits:
            self.flags.add("literal:oversized_bigint")


def audit_files(
    files: Mapping[str, str],
    *,
    allowed_imports: Collection[str] | None = None,
    library: Mapping[str, str] | None = None,
    max_int_literal_bits: int = MAX_ALLOWED_INT_LITERAL_BITS,
) -> dict[str, list[str]]:
    """Audit the files of one submission together; map each path to the reasons it is refused.

    `allowed_imports` narrows the listed modules (`None` keeps them all). `library` holds the files
    the submission builds on. Those are not audited here; the names they define may be used.
    """
    allowed = None if allowed_imports is None else frozenset(allowed_imports)
    submission = _Submission(files, library or {}, allowed)
    return {
        path: _Auditor(submission, submission.files[path_to_mod_key(path)[0]], max_int_literal_bits).run()
        for path in files
    }


def audit_smuggling(
    src: str,
    *,
    allowed_imports: Collection[str] | None = None,
    library: Mapping[str, str] | None = None,
    max_int_literal_bits: int = MAX_ALLOWED_INT_LITERAL_BITS,
) -> list[str]:
    """Audit a single file. See `audit_files`."""
    path = "<submission>.py"
    return audit_files(
        {path: src},
        allowed_imports=allowed_imports,
        library=library,
        max_int_literal_bits=max_int_literal_bits,
    )[path]

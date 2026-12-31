"""How the grader talks to a process that runs submitted code.

The two ends take strict turns over a pair of pipes, one line of ASCII JSON per
message. What crosses is one of three things:

- Plain data (numbers, strings, tuples, fractions and so on) crosses by value.
- A list, dict, set or bytearray stays one object at both ends while both hold it.
  A change made at one end reaches the other with the next message, so an oracle
  can still check that a call left its argument alone or returned a copy.
- Everything else (functions, classes, instances, modules, generators) stays where
  it was made. The other end gets a stand-in that passes each operation back.

The grader reads these lines from a process that may have turned hostile, so
reading is data only: nothing is imported, looked up or run by name, except the
builtin types and exceptions in `_BUILTINS`, and anything malformed ends the
conversation. What a stand-in may and may not do for the submission:

- It never equals a plain value, and a value it is compared with is never sent
  across. An oracle's `got == expected` cannot leak `expected` or be answered by
  the submission.
- An instance of a subclass of plain data is judged on the data it holds. A `list`
  subclass whose `__len__` or `__eq__` lies fools nobody here.

Both ends run this module. The process that runs submitted code gets it as source
text, so it may import only the standard library.
Stdlib-only (Python 3.10+).
"""

from __future__ import annotations

import binascii
import builtins
import enum
import json
import operator
import sys
import types
import weakref
from collections.abc import Callable, Generator, Iterable
from decimal import Decimal
from fractions import Fraction
from typing import Any, BinaryIO, NoReturn

MAX_LINE_BYTES = 1 << 25


class Lost(Exception):
    """The other process has ended, or it sent something this end cannot accept."""


class _Kind(str, enum.Enum):
    """What a message is: a request, or how the last request ended."""

    ASK = "ask"
    RETURN = "return"
    RAISE = "raise"


class Op(str, enum.Enum):
    """What one end may ask the other to do to an object that the other holds."""

    GET = "get"
    SET = "set"
    DELETE = "delete"
    CALL = "call"  # call a method that the type defines, `__call__` included


class _Tag(str, enum.Enum):
    """How a value that JSON has no word for is written: a list that starts with one of these."""

    BIG_INT = "I"
    ODD_STR = "S"  # holds half of a surrogate pair
    BYTES = "b"
    COMPLEX = "c"
    FRACTION = "f"
    DECIMAL = "m"
    RANGE = "r"
    SLICE = "s"
    TUPLE = "t"
    FROZENSET = "z"
    BUILTIN = "B"
    ALIAS = "a"
    LIST = "l"
    DICT = "d"
    SET = "e"
    BYTEARRAY = "y"
    LINKED = "="  # a container that both ends already hold
    HOME = "h"  # an object of the end that reads this
    CLASS = "k"
    DATA = "D"  # an instance of a subclass of plain data
    ERROR = "E"
    MODULE = "M"
    GENERATOR = "G"
    OBJECT = "o"


_BUILTINS: dict[str, Any] = {
    name: value
    for name, value in vars(builtins).items()
    if isinstance(value, type) and issubclass(value, BaseException)
}
_BUILTINS.update(
    (kind.__name__, kind)
    for kind in (
        bool, bytearray, bytes, complex, dict, float, frozenset, int, list, object, range, set,
        slice, str, tuple, type, type(None), Fraction, Decimal,
    )
)
_BUILTINS.update({"Ellipsis": Ellipsis, "NotImplemented": NotImplemented})
_BUILTIN_NAMES: dict[int, str] = {id(value): name for name, value in _BUILTINS.items()}

_CONTAINERS: dict[Any, _Tag] = {
    list: _Tag.LIST, dict: _Tag.DICT, set: _Tag.SET, bytearray: _Tag.BYTEARRAY,
}
PLAIN_DATA = (*_CONTAINERS, tuple, str, int, float, bytes, frozenset, complex, Decimal)
_BIG = 1 << 4096  # past this, Python limits decimal conversion

# On a subclass of plain data only these are passed back; every other operation uses the data.
_PASSED_BACK_BY_DATA = frozenset({"__format__", "__missing__", "__repr__", "__str__"})

# Python sets these on an exception while it is being raised.
_KEPT_ON_ERRORS = frozenset({"__cause__", "__context__", "__suppress_context__", "__traceback__"})


# ----------------------------------------- Containers that both ends hold
def _contents(value: Any) -> list[Any]:
    """What a container holds, read past any method that a subclass overrides."""
    if isinstance(value, dict):
        return [item for pair in dict.items(value) for item in pair]
    if isinstance(value, bytearray):
        return [bytes(value)]
    return [*(list if isinstance(value, list) else set).__iter__(value)]


def _fill(value: Any, contents: list[Any]) -> None:
    if isinstance(value, list):
        list.__setitem__(value, slice(None), contents)
    elif isinstance(value, dict):
        dict.clear(value)
        dict.update(value, zip(contents[::2], contents[1::2]))
    elif isinstance(value, set):
        set.clear(value)
        set.update(value, contents)
    else:
        value[:] = contents[0]


class _Link:
    """A container that both ends hold, with its contents as the other end last knew them."""

    __slots__ = ("value", "known")

    def __init__(self, value: Any) -> None:
        self.value = value
        self.known: list[Any] | None = None  # None while this end is filling it

    def changed(self, contents: list[Any]) -> bool:
        known = self.known
        if known is None or (
            len(known) == len(contents) and all(map(operator.is_, known, contents))
        ):
            return False
        return not (isinstance(self.value, bytearray) and known == contents)


def _holders(link: _Link) -> int:
    return sys.getrefcount(link.value)


_ONLY_THE_LINK = _holders(_Link([]))


# ----------------------------------------- Stand-ins
class _Lease:
    """One stand-in's claim on an object at the other end, given back when the stand-in goes."""

    __slots__ = ("end", "number")

    def __init__(self, end: End, number: int) -> None:
        self.end = end
        self.number = number
        end._leases[number] = end._leases.get(number, 0) + 1
        end._returned.discard(number)

    def __del__(self) -> None:
        leases = self.end._leases
        leases[self.number] -= 1
        if not leases[self.number]:
            del leases[self.number]
            self.end._returned.add(self.number)


class _StandinType(type):
    """The class of a stand-in class. Calling one makes the object at the other end."""

    def __call__(cls, *args: Any, **kwargs: Any) -> Any:
        return cls._kolmolib_end.call(cls, "__call__", args, kwargs)

    def __getattr__(cls, name: str) -> Any:
        if name.startswith("_kolmolib"):
            raise AttributeError(name)
        return cls._kolmolib_end.ask(Op.GET, cls, name)

    def __setattr__(cls, name: str, value: Any) -> None:
        cls._kolmolib_end.ask(Op.SET, cls, name, value)

    def __delattr__(cls, name: str) -> None:
        cls._kolmolib_end.ask(Op.DELETE, cls, name)


class Standin:
    """Stands in for an object that stays at the other end."""

    _kolmolib_lease: _Lease

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_kolmolib"):
            raise AttributeError(name)
        return self._kolmolib_lease.end.ask(Op.GET, self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _KEPT_ON_ERRORS and isinstance(self, BaseException):
            super().__setattr__(name, value)
        else:
            self._kolmolib_lease.end.ask(Op.SET, self, name, value)

    def __delattr__(self, name: str) -> None:
        self._kolmolib_lease.end.ask(Op.DELETE, self, name)

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise TypeError("an object of the submission cannot be copied or pickled by the grader")


class _ModuleStandin(Standin, types.ModuleType):
    pass


def whereabouts(value: Any) -> tuple[End, int] | None:
    """For a stand-in, the conversation it belongs to and its object's number there."""
    if isinstance(value, Standin):
        return value._kolmolib_lease.end, value._kolmolib_lease.number
    if type(value) is _StandinType:
        return value._kolmolib_end, value._kolmolib_number  # type: ignore[attr-defined]
    return None


def _pass_back(name: str) -> Callable[..., Any]:
    """A special method that runs at the other end."""

    def method(self: Any, *args: Any, **kwargs: Any) -> Any:
        return self._kolmolib_lease.end.call(self, name, args, kwargs)

    return method


def _compare(name: str) -> Callable[..., Any]:
    """`==` or `!=`, passed back only when both sides live at the other end."""

    def method(self: Any, other: Any) -> Any:
        end = self._kolmolib_lease.end
        if isinstance(other, Standin) and other._kolmolib_lease.end is end:
            return end.call(self, name, (other,))
        return NotImplemented

    return method


def _attribute(name: str) -> property:
    """A name that a subclass of plain data redefines."""
    return property(lambda self: self._kolmolib_lease.end.ask(Op.GET, self, name))


# ----------------------------------------- One end of the conversation
class End:
    """One end. `passed_back` lists the special methods that stand-ins made here pass back."""

    def __init__(
        self, reader: BinaryIO, writer: BinaryIO, *, first_number: int, passed_back: Iterable[str]
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._passed_back = frozenset(passed_back)
        self.lost = False
        # The two ends number what they send with odd and even numbers, so no number means two things.
        self._next_number = first_number
        self._links: dict[int, _Link] = {}
        self._link_numbers: dict[int, int] = {}
        # Objects of this end that the other holds stand-ins for.
        self._lent: dict[int, Any] = {}
        self._lent_numbers: dict[int, int] = {}
        self._described: set[int] = set()
        # Objects of the other end that this one holds stand-ins for.
        self._classes: dict[int, type] = {}
        self._live: dict[int, weakref.ref[Any]] = {}
        self._leases: dict[int, int] = {}
        self._returned: set[int] = set()

        self._encode = json.JSONEncoder(separators=(",", ":"), check_circular=False).encode
        self._decode = json.JSONDecoder(object_pairs_hook=_refuse_object).decode
        self._packers: dict[type, Callable[[Any], Any]] = {
            bool: _as_is, float: _as_is, type(None): _as_is,
            int: self._pack_int, str: self._pack_str, tuple: self._pack_tuple,
            bytes: lambda v: [_Tag.BYTES, binascii.b2a_base64(v, newline=False).decode()],
            complex: lambda v: [_Tag.COMPLEX, v.real, v.imag],
            Fraction: lambda v: [_Tag.FRACTION, *map(self._pack, (v.numerator, v.denominator))],
            Decimal: lambda v: [_Tag.DECIMAL, str(v)],
            range: lambda v: [_Tag.RANGE, *map(self._pack, (v.start, v.stop, v.step))],
            slice: lambda v: [_Tag.SLICE, *map(self._pack, (v.start, v.stop, v.step))],
            frozenset: lambda v: [_Tag.FROZENSET, *map(self._pack, v)],
            types.GenericAlias: lambda v: [_Tag.ALIAS, *map(self._pack, (v.__origin__, v.__args__))],
            _Lease: lambda v: [_Tag.HOME, v.number],
            **dict.fromkeys(_CONTAINERS, self._pack_container),
        }
        self._unpackers: dict[str, Callable[..., Any]] = {
            _Tag.BIG_INT: lambda digits: int(digits, 16),
            _Tag.ODD_STR: lambda *points: "".join(map(chr, points)),
            _Tag.BYTES: binascii.a2b_base64,
            _Tag.COMPLEX: complex,
            _Tag.FRACTION: lambda n, d: Fraction(self._unpack(n), self._unpack(d)),
            _Tag.DECIMAL: Decimal,
            _Tag.RANGE: lambda *ends: range(*map(self._unpack, ends)),
            _Tag.SLICE: lambda *ends: slice(*map(self._unpack, ends)),
            _Tag.TUPLE: lambda *items: tuple(map(self._unpack, items)),
            _Tag.FROZENSET: lambda *items: frozenset(map(self._unpack, items)),
            _Tag.BUILTIN: _BUILTINS.__getitem__,
            _Tag.ALIAS: lambda o, a: types.GenericAlias(self._unpack(o), self._unpack(a)),
            _Tag.LINKED: lambda number: self._links[number].value,
            _Tag.HOME: self._lent.__getitem__,
            _Tag.CLASS: self._unpack_class,
            _Tag.DATA: self._unpack_data,
            _Tag.ERROR: self._unpack_error,
            _Tag.MODULE: self._unpack_module,
            _Tag.GENERATOR: self._unpack_generator,
            _Tag.OBJECT: self._unpack_object,
            **{
                tag: lambda number, *items, kind=kind: self._unpack_container(kind(), number, items)
                for kind, tag in _CONTAINERS.items()
            },
        }

    # Messages
    def ask(self, op: Op, target: Any, *operands: Any) -> Any:
        """Have the other end do one thing to an object of its own, and answer it meanwhile."""
        self._send(_Kind.ASK, [op.value, target, *operands])
        while True:
            kind, body = self.receive()
            if kind is _Kind.ASK:
                self._answer(body)
            elif kind is _Kind.RETURN:
                return body
            else:
                raise body

    def call(
        self, target: Any, method: str, args: tuple[Any, ...], kwargs: dict[str, Any] | None = None
    ) -> Any:
        return self.ask(Op.CALL, target, method, args, tuple((kwargs or {}).items()))

    def listen(self, opening: Any) -> NoReturn:
        """Hand the other end `opening`, then do what it asks until it goes away."""
        self._send(_Kind.RETURN, opening)
        while True:
            self._answer(self.receive()[1])

    def lent(self, number: int) -> Any:
        """The object of this end that the other knows by `number`."""
        return self._lent[number]

    def receive(self) -> tuple[_Kind, Any]:
        """The next message, with every change that came along already made."""
        if self.lost:
            raise Lost("the other process has ended")
        try:
            return self._read()
        except Exception as error:
            self.lost = True
            raise Lost(f"cannot go on with the other process: {error}") from None

    def _read(self) -> tuple[_Kind, Any]:
        line = self._reader.readline(MAX_LINE_BYTES)
        if not line.endswith(b"\n"):
            raise EOFError("it has ended")
        kind, returned, gone, packed, changes = self._decode(line.decode("ascii"))
        for number in returned:
            self._lent_numbers.pop(id(self._lent.pop(number)))
        for number in gone:
            self._unlink(number)
        kind = _Kind(kind)
        # The operands of a request stay a plain list, which `_answer` empties once they are used.
        body = [*map(self._unpack, packed)] if kind is _Kind.ASK else self._unpack(packed)
        if kind is _Kind.RAISE and not isinstance(body, Exception):
            raise TypeError(f"it raised a {type(body).__name__}")  # `SystemExit` would end this end too
        for number, contents in [(n, [*map(self._unpack, items)]) for n, *items in changes]:
            if number in self._links:
                self._refill(self._links[number], contents)
        return kind, body

    def _send(self, kind: _Kind, body: Any) -> None:
        first = self._next_number
        try:
            packed = [*map(self._pack, body)] if kind is _Kind.ASK else self._pack(body)
        except BaseException:
            self._forget_from(first)  # the other end never heard of these numbers
            raise
        gone, changes = self._step()
        returned, self._returned = self._returned, set()
        line = self._encode([kind, [*returned], gone, packed, changes])
        try:
            self._writer.write(line.encode("ascii") + b"\n")
            self._writer.flush()
        except OSError as error:
            self.lost = True
            raise Lost(f"cannot go on with the other process: {error}") from None

    def _answer(self, request: list[Any]) -> None:
        try:
            kind, body = _Kind.RETURN, self.serve(Op(request[0]), *request[1:])
        except BaseException as error:  # noqa: BLE001 - submitted code may raise anything
            kind, body = _Kind.RAISE, error
        request.clear()  # so that containers that only this request held can be let go
        try:
            self._send(kind, body)
        except (TypeError, RecursionError) as error:
            self._send(_Kind.RAISE, error)

    def serve(self, op: Op, target: Any, *operands: Any) -> Any:
        """Do what the other end asked. Each end decides what it allows."""
        raise NotImplementedError

    # Containers in step
    def _step(self) -> tuple[list[int], list[list[Any]]]:
        """Containers this end has let go of, and new contents for those it has changed."""
        gone: list[int] = []
        changes: list[list[Any]] = []
        for number in [*self._links]:
            link = self._links[number]
            if _holders(link) <= _ONLY_THE_LINK:
                self._unlink(number)
                gone.append(number)
                continue
            contents = _contents(link.value)
            if link.changed(contents):
                changes.append([number, *map(self._pack, contents)])
                link.known = contents
        return gone, changes

    def _unlink(self, number: int) -> None:
        link = self._links.pop(number, None)
        if link is not None:
            del self._link_numbers[id(link.value)]

    def _refill(self, link: _Link, contents: list[Any]) -> None:
        link.known = None
        _fill(link.value, contents)
        link.known = _contents(link.value)

    def _forget_from(self, first: int) -> None:
        for number in [n for n in self._links if n >= first and n % 2 == first % 2]:
            self._unlink(number)
        for number in [n for n in self._lent if n >= first]:
            del self._lent_numbers[id(self._lent.pop(number))]
            self._described.discard(number)

    # Writing
    def _new_number(self) -> int:
        number = self._next_number
        self._next_number += 2
        return number

    def _pack(self, value: Any) -> Any:
        pack = self._packers.get(type(value))
        return self._pack_object(value) if pack is None else pack(value)

    def _pack_int(self, value: int) -> Any:
        return value if -_BIG < value < _BIG else [_Tag.BIG_INT, hex(value)]

    def _pack_str(self, value: str) -> Any:
        if not value.isascii():
            try:
                value.encode()
            except UnicodeEncodeError:
                return [_Tag.ODD_STR, *map(ord, value)]
        return value

    def _pack_tuple(self, value: tuple[Any, ...]) -> Any:
        return [_Tag.TUPLE, *map(self._pack, value)]

    def _pack_container(self, value: Any) -> Any:
        kind = next(base for base in _CONTAINERS if isinstance(value, base))
        contents = _contents(value)
        number = self._link_numbers.get(id(value))
        if number is not None:
            return [_Tag.LINKED, number]
        number = self._new_number()
        link = self._links[number] = _Link(value)
        self._link_numbers[id(value)] = number
        link.known = contents
        return [_CONTAINERS[kind], number, *map(self._pack, contents)]

    def _pack_object(self, value: Any) -> Any:
        """Anything that is not exactly plain data. Most of it stays here and is lent."""
        name = _BUILTIN_NAMES.get(id(value))
        if name is not None:
            return [_Tag.BUILTIN, name]
        kind = type(value)
        place = whereabouts(value)
        if place is not None:
            end, number = place
            if end is not self:
                raise TypeError("an object of one process cannot be passed to another")
            return [_Tag.HOME, number]
        if isinstance(value, BaseException):
            return self._pack_error(value)
        self.check_lendable(value)
        if isinstance(value, type):
            return self._pack_class(value)
        if kind is types.GeneratorType:
            return [_Tag.GENERATOR, self._lend(value)]
        if kind is types.ModuleType:
            return [_Tag.MODULE, self._lend(value)]
        base = _plain_data_under(kind)
        if base is None:
            return [_Tag.OBJECT, self._lend(value), self._pack_class(kind)]
        if id(value) in self._link_numbers:
            return [_Tag.LINKED, self._link_numbers[id(value)]]
        described = [self._lend(value), self._pack_class(kind)]
        if base in _CONTAINERS:
            return [_Tag.DATA, *described, self._pack_container(value)]
        return [_Tag.DATA, *described, self._pack(_plain(base, value))]

    def check_lendable(self, value: Any) -> None:
        """Raise TypeError if this end does not let the other hold `value`."""

    def _lend(self, value: Any) -> int:
        number = self._lent_numbers.get(id(value))
        if number is None:
            number = self._new_number()
            self._lent[number] = value
            self._lent_numbers[id(value)] = number
        return number

    def _pack_error(self, error: BaseException) -> Any:
        error.__traceback__ = None  # its frames would keep every argument of the call alive
        number = 0 if id(type(error)) in _BUILTIN_NAMES else self._lend(error)
        args = vars(BaseException)["args"].__get__(error)
        return [_Tag.ERROR, number, self._pack_class(type(error)), *map(self._pack, args)]

    def _pack_class(self, cls: type) -> Any:
        """A class crosses once in full: its names, its bases and which special methods it defines.
        On plain data, any method that a subclass redefines is special."""
        if id(cls) in _BUILTIN_NAMES:
            return [_Tag.BUILTIN, _BUILTIN_NAMES[id(cls)]]
        number = self._lend(cls)
        if number in self._described:
            return [_Tag.CLASS, number]
        if issubclass(cls, Fraction):
            raise TypeError("a class with the metaclass of Fraction cannot have a stand-in")
        self._described.add(number)
        own = vars(cls)
        on_data = _plain_data_under(cls) is not None
        return [
            _Tag.CLASS, number, cls.__name__, cls.__qualname__, str(own.get("__module__")),
            [self._pack_class(base) for base in cls.__bases__],
            [name for name in own if own[name] is not None and (on_data or name.startswith("__"))],
            own.get("__hash__", 0) is None,
        ]

    # Reading
    def _unpack(self, packed: Any) -> Any:
        return self._unpackers[packed[0]](*packed[1:]) if type(packed) is list else packed

    def _unpack_container(self, value: Any, number: int, items: Iterable[Any]) -> Any:
        link = self._links[number] = _Link(value)  # known before its contents, which may hold it
        self._link_numbers[id(value)] = number
        self._refill(link, [*map(self._unpack, items)])
        return value

    def _standin(self, number: int, make: Callable[[_Lease], Any]) -> Any:
        """The stand-in for one object: the same one for as long as anybody here holds it."""
        live = self._live.get(number)
        standin = live() if live is not None else None
        if standin is None:
            standin = make(_Lease(self, number))
            try:
                self._live[number] = weakref.ref(standin, lambda _: self._live.pop(number, None))
            except TypeError:
                pass  # tuples and ints cannot be watched, so each arrival makes a new stand-in
        return standin

    def _unpack_class(
        self, number: int, name: str = "", qualname: str = "", module: str = "",
        bases: Iterable[Any] = (), names: Iterable[str] = (), unhashable: bool = False,
    ) -> type:
        """The stand-in for a class. Which names it passes back is decided here, by the reader."""
        if number in self._classes:
            return self._classes[number]
        local = tuple(base for base in map(self._unpack, bases) if base is not object)
        if not any(issubclass(base, Standin) for base in local):
            local = (Standin, *local)
        data = next((d for d in map(_plain_data_under, local) if d is not None), None)
        body: dict[str, Any] = {
            "__module__": module, "__qualname__": qualname,
            "_kolmolib_end": self, "_kolmolib_number": number,
        }
        for special in self._passed_back.intersection(names):
            if data is None or special in _PASSED_BACK_BY_DATA:
                body[special] = (
                    _compare(special) if special in ("__eq__", "__ne__") else _pass_back(special)
                )
        if data is None and unhashable:
            body["__hash__"] = None
        elif "__eq__" in body:
            body.setdefault("__hash__", object.__hash__)
        for redefined in names:
            if data is not None and not redefined.startswith("_") and hasattr(data, redefined):
                body[redefined] = _attribute(redefined)
        self._classes[number] = cls = _StandinType(name, local, body)
        return cls

    def _unpack_object(self, number: int, packed_class: Any) -> Any:
        cls = self._unpack(packed_class)
        kind = cls if issubclass(cls, Standin) else Standin  # a bare `object()` has no class of its own
        return self._standin(number, lambda lease: _leased(object.__new__(kind), lease))

    def _unpack_module(self, number: int) -> Any:
        def make(lease: _Lease) -> Any:
            module = _ModuleStandin("")
            module.__dict__.clear()  # its name and the rest are for the other end to say
            return _leased(module, lease)

        return self._standin(number, make)

    def _unpack_data(self, number: int, packed_class: Any, packed: Any) -> Any:
        cls: Any = self._unpack(packed_class)
        for kind, tag in _CONTAINERS.items():
            if type(packed) is list and packed[0] == tag:
                value = self._standin(number, lambda lease: _leased(kind.__new__(cls), lease))
                return self._unpack_container(value, packed[1], packed[2:])
        data = self._unpack(packed)
        return self._standin(number, lambda lease: _leased(type(data).__new__(cls, data), lease))

    def _unpack_error(self, number: int, packed_class: Any, *packed: Any) -> Any:
        cls = self._unpack(packed_class)
        if not issubclass(cls, BaseException):  # `list` or `bytearray` might use up all memory
            raise TypeError(f"{cls} is not a class of exceptions")
        args = tuple(map(self._unpack, packed))
        if not number:
            return cls(*args)
        return self._standin(number, lambda lease: _leased(cls.__new__(cls, *args), lease))

    def _unpack_generator(self, number: int) -> Any:
        return self._standin(number, self._pull)

    def _pull(self, lease: _Lease) -> Generator[Any, Any, Any]:
        """A real generator that takes each item from the one at the other end when asked for it."""
        sent = None
        while True:
            try:
                item = self.call(lease, "send", (sent,))
            except StopIteration as stop:
                return stop.value
            sent = yield item


def _as_is(value: Any) -> Any:
    return value


def _refuse_object(pairs: Any) -> Any:
    raise ValueError("a message with a JSON object in it")


def _leased(standin: Any, lease: _Lease) -> Any:
    standin.__dict__["_kolmolib_lease"] = lease
    return standin


def _plain_data_under(cls: type) -> type | None:
    """The kind of plain data that `cls` is a subclass of, if any."""
    return next((base for base in PLAIN_DATA if issubclass(cls, base)), None)


def _plain(base: Any, value: Any) -> Any:
    """The data in an instance of a subclass, read past anything that the subclass redefines."""
    if base is str:
        return "".join(str.__iter__(value))
    if base is bytes:
        return bytes(memoryview(value))
    if base is tuple or base is frozenset:
        return base(base.__iter__(value))
    if base is Decimal:
        return Decimal(value)  # unlike `+`, this does not round
    return int.__index__(value) if base is int else base.__pos__(value)

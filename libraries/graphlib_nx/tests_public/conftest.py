"""Pytest fixture loading the target graph library package from KOLMOLIB_CANDIDATE_DIR.

Some functions have more than one right answer. `tie_break_policy` in `metadata.json` says which
answers count as right. A test sees the reference's answer in place of any right one, so it may compare
exactly, and it cannot tell which right answer the library gave. It sees a wrong answer as it is.
"""

from __future__ import annotations

import importlib.util
import inspect
import itertools
import math
import os
import pathlib
import sys
import types
from collections.abc import Callable
from numbers import Number
from typing import Any

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PKG_DIR = ROOT / "archive" / "gen0_baseline"
SEVERAL_RIGHT_ANSWERS = frozenset({
    "topological_sort", "connected_components", "weakly_connected_components", "descendants",
    "ancestors", "shortest_path", "single_source_shortest_path", "dijkstra_path",
    "single_source_dijkstra", "bellman_ford_path", "shortest_path_length",
    "single_source_shortest_path_length", "dijkstra_path_length", "bellman_ford_path_length",
    "all_pairs_shortest_path_length", "eccentricity", "diameter", "radius",
})


def load_graph_package(pkg_dir: pathlib.Path, pkg_name: str = "_graph_target") -> types.ModuleType:
    """Dynamically load a multi-file graph library directory as an isolated Python package."""
    pkg_dir = pkg_dir.resolve()
    for key in [k for k in sys.modules if k == pkg_name or k.startswith(pkg_name + ".")]:
        del sys.modules[key]

    init_file = pkg_dir / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(init_file),
        submodule_search_locations=[str(pkg_dir)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create package spec for {pkg_dir}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


def find_reference(pkg_dir: pathlib.Path) -> pathlib.Path:
    """The library's reference. `kolmolib break` runs a copy of this file, away from the library."""
    for folder in (ROOT, pkg_dir.parent, pkg_dir.parent.parent):
        if folder.name == "graphlib_nx" and (folder / "reference").is_dir():
            return folder / "reference"
    import kolmolib

    repository = pathlib.Path(kolmolib.__file__).resolve().parent.parent
    return repository / "libraries" / "graphlib_nx" / "reference"


# ----------------------------------------- Right Answers
def copy_graph(graph: Any, reference: types.ModuleType) -> Any:
    """The same graph in the reference's own class, read through the library's public methods."""
    directed = graph.is_directed()
    copy = reference.DiGraph() if directed else reference.Graph()
    # Filling these in, instead of adding edges, keeps the order of every node's neighbors.
    copy._nodes = {node: {} for node in graph}
    copy._adj = {u: {v: graph.get_edge_data(u, v) or {} for v in graph.neighbors(u)} for u in graph}
    if directed:
        copy._pred = {v: {u: copy._adj[u][v] for u in graph.predecessors(v)} for v in graph}
    return copy


class Question:
    """A call that a test makes, put to the reference as well, on a copy of the graph."""

    def __init__(self, reference: types.ModuleType, name: str, args: Any, kwargs: Any) -> None:
        function = getattr(reference, name)
        call = inspect.signature(function).bind(*args, **kwargs)
        call.apply_defaults()
        self.name = name
        self.graph = call.arguments["G"] = copy_graph(call.arguments["G"], reference)
        self.weight = call.arguments.get("weight")
        weights = (data.get(self.weight, 1) for *_, data in self.graph.edges(data=True))
        self.only_ints = all(isinstance(weight, int) for weight in weights)
        if self._luck_decides(reference, **call.arguments):
            pytest.fail(f"{name}: a negative edge starts as far away as the target, so either may come first")
        self.answer = function(*call.args, **call.kwargs)

    def _luck_decides(
        self, reference: types.ModuleType, source: Any = None, target: Any = None, cutoff: Any = None, **_: Any
    ) -> bool:
        """Whether Dijkstra's algorithm may give an answer here or refuse, and be right both times.

        It refuses once it meets a negative edge. Those that start closer than the target come first,
        and those that start farther away are never met. At the same distance, the library may choose.
        """
        if self.weight is None or source is None or target is None or "bellman" in self.name:
            return False
        rest = copy_graph(self.graph, reference)
        starts = set()
        for u, v, data in self.graph.edges(data=True):
            weight = data.get(self.weight, 1)
            if isinstance(weight, Number) and weight < 0:
                rest.remove_edge(u, v)
                starts |= {u} if self.graph.is_directed() else {u, v}
        starts.discard(target)  # Dijkstra stops before scanning the target's outgoing edges.
        if not starts or source == target or source in starts or target not in rest:
            return False
        # A zero-weight edge can tie two distances but force an order. To finish first, the
        # target needs a shortest path avoiding all negative-edge starts, and conversely.
        safe = copy_graph(rest, reference)
        for node in starts:
            safe.remove_node(node)
        safe_dist, _ = reference.single_source_dijkstra(safe, source, cutoff=cutoff, weight=self.weight)
        if target not in safe_dist:
            return False
        rest.remove_node(target)
        distances, _ = reference.single_source_dijkstra(rest, source, cutoff=cutoff, weight=self.weight)
        closest = min((distances[u] for u in starts if u in distances), default=None)
        return safe_dist[target] == closest

    def accepts(self, got: Any) -> bool:
        try:
            return self._is_right(got, self.answer)
        except Exception:  # noqa: BLE001 - it holds something that does not belong in an answer
            return False

    def _is_right(self, got: Any, want: Any) -> bool:
        if type(got) is not type(want):
            # 1 + 2 is an int and 1.5 + 1.5 a float, so the choice of a path also decides the type.
            numbers = isinstance(got, Number) and isinstance(want, Number)
            return numbers and not self.only_ints and _equal(got, want)
        if isinstance(want, dict):
            return got.keys() == want.keys() and all(self._is_right(got[k], want[k]) for k in want)
        if isinstance(want, tuple):
            return len(got) == len(want) and all(map(self._is_right, got, want))
        if isinstance(want, list):
            return self._is_right_list(got, want)
        return _equal(got, want)

    def _is_right_list(self, got: list[Any], want: list[Any]) -> bool:
        if self.name == "topological_sort":
            place = {node: index for index, node in enumerate(got)}
            in_order = all(place[u] < place[v] for u, v in self.graph.edges())
            return in_order and len(place) == len(got) and place.keys() == set(want)
        if self.name in ("connected_components", "weakly_connected_components"):
            same = set(map(frozenset, got)) == set(map(frozenset, want))
            return same and len(got) == len(want) and all(type(part) is set for part in got)
        same_ends = [got[0], got[-1]] == [want[0], want[-1]]  # as lists: a node may be NaN
        return same_ends and _equal(self._length(got), self._length(want))

    def _length(self, path: list[Any]) -> Any:
        """The total weight of a path. Fails if the graph does not have one of its edges."""
        total = 0
        for u, v in itertools.pairwise(path):
            total += self.graph.get_edge_data(u, v).get(self.weight, 1)
        return total


def _equal(got: Any, want: Any) -> bool:
    if isinstance(got, float) or isinstance(want, float):
        return math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12)
    return got == want


def as_tests_see(
    function: Callable[..., Any], reference: types.ModuleType, name: str
) -> Callable[..., Any]:
    """A function of the library, with the reference's answer in place of any right one."""

    def shown(*args: Any, **kwargs: Any) -> Any:
        question = refusal = None
        try:
            question = Question(reference, name, args, kwargs)  # first: the library may change the graph
        except Exception as error:  # noqa: BLE001 - the library has to refuse too
            refusal = error
        got = function(*args, **kwargs)
        if question is None:  # do not say what the library answers, or a test could read it here
            pytest.fail(f"{name} gives an answer where the reference raises {refusal!r}")
        return question.answer if question.accepts(got) else got

    shown.__name__ = name
    return shown


@pytest.fixture(scope="session")
def pkg() -> types.ModuleType:
    env_dir = os.environ.get("KOLMOLIB_CANDIDATE_DIR") or os.environ.get("GRAPH_PKG_DIR")
    target_dir = pathlib.Path(env_dir) if env_dir else DEFAULT_PKG_DIR
    library = load_graph_package(target_dir, pkg_name="_graph_public_target")
    reference = load_graph_package(find_reference(target_dir), pkg_name="_graph_reference")
    for name in [name for name in sys.modules if name.startswith("_graph_reference")]:
        del sys.modules[name]  # the library must not find it loaded
    shown = types.ModuleType(library.__name__)  # a copy, so the library still calls its own functions
    for name, value in vars(library).items():
        choice = name in SEVERAL_RIGHT_ANSWERS
        setattr(shown, name, as_tests_see(value, reference, name) if choice else value)
    return shown

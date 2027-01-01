"""Verified Breaker regression tests.

Populated exclusively by `kolmolib break` after verifying that the reference
passes and a candidate fails. Do not edit manually.
"""

from __future__ import annotations

import pytest


# --- Breaker regression reg001 | target=island_b_compact | agent=breaker-adversary | mode=functional | 2026-12-29T21:15:46Z ---
def test_reg001_init_falsy_non_iterable_edges_raises_typeerror(pkg):
    for bad in (0, False):
        with pytest.raises(TypeError):
            pkg.Graph(bad)
        with pytest.raises(TypeError):
            pkg.DiGraph(bad)


# --- Breaker regression reg002 | target=island_b_compact | agent=breaker-adversary | mode=functional | 2026-12-29T21:15:47Z ---
def test_reg002_unweighted_fractional_depth_limit_and_cutoff(pkg):
    g = pkg.Graph([(0, 1), (1, 2), (2, 3)])
    assert pkg.bfs_edges(g, 0, depth_limit=0.5) == [(0, 1)]
    assert pkg.bfs_edges(g, 0, depth_limit=1.5) == [(0, 1), (1, 2)]
    t = pkg.bfs_tree(g, 0, depth_limit=0.5)
    assert set(t) == {0, 1}
    assert t.edges() == [(0, 1)]
    assert pkg.single_source_shortest_path_length(g, 0, cutoff=0.5) == {0: 0, 1: 1}
    assert pkg.single_source_shortest_path(g, 0, cutoff=1.5) == {0: [0], 1: [0, 1], 2: [0, 1, 2]}
    apsp = pkg.all_pairs_shortest_path_length(g, cutoff=0.5)
    assert apsp[0] == {0: 0, 1: 1}


# --- Breaker regression reg003 | target=island_b_compact | agent=breaker-adversary | mode=functional | 2026-12-29T21:15:48Z ---
def test_reg003_algorithms_respect_graph_subclass_public_methods(pkg):

    class FilteredGraph(pkg.Graph):

        def neighbors(self, node):
            return (v for v in pkg.Graph.neighbors(self, node) if v != 2)
    fg = FilteredGraph([(0, 1), (0, 2), (2, 3)])
    assert pkg.bfs_edges(fg, 0) == [(0, 1)]
    assert pkg.dfs_preorder_nodes(fg, 0) == [0, 1]
    assert pkg.single_source_shortest_path_length(fg, 0) == {0: 0, 1: 1}
    assert pkg.descendants(fg, 0) == {1}

    class ScaledDiGraph(pkg.DiGraph):

        def get_edge_data(self, u, v, default=None):
            d = pkg.DiGraph.get_edge_data(self, u, v, default)
            if d is None:
                return default
            return {k: val * 10 for k, val in d.items()}

        def edges(self, data=False):
            if not data:
                return pkg.DiGraph.edges(self, data=False)
            return [(u, v, {k: val * 10 for k, val in d.items()}) for u, v, d in pkg.DiGraph.edges(self, data=True)]
    dg = ScaledDiGraph([(0, 1, {'weight': 2}), (1, 2, {'weight': 3})])
    assert pkg.dijkstra_path_length(dg, 0, 2) == 50
    assert pkg.bellman_ford_path_length(dg, 0, 2) == 50


# --- Breaker regression reg004 | target=island_a_primitives | agent=breaker-adversary | mode=functional | 2026-12-29T21:15:49Z ---
def test_reg004_single_source_dijkstra_weight_none_enforces_cutoff(pkg):
    g = pkg.Graph([(0, 1), (1, 2)])
    dists, paths = pkg.single_source_dijkstra(g, 0, cutoff=0.5, weight=None)
    assert dists == {0: 0}
    assert paths == {0: [0]}
    with pytest.raises(pkg.NoPathError):
        pkg.single_source_dijkstra(g, 0, target=1, cutoff=0.5, weight=None)
    with pytest.raises(pkg.NoPathError):
        pkg.single_source_dijkstra(g, 0, target=2, cutoff=1.5, weight=None)


# --- Breaker regression reg005 | target=gen2_curated | agent=astra-review | mode=functional | 2026-12-30T00:00:00Z ---
def test_reg005_subgraph_none_raises_typeerror(pkg):
    for cls in (pkg.Graph, pkg.DiGraph):
        g = cls([(0, 1)])
        with pytest.raises(TypeError):
            g.subgraph(None)

# --- Breaker regression reg006 ---
def test_reg006_only_explicit_nodes_get_labels(pkg):

    class LabeledGraph(pkg.Graph):

        def add_node(self, node, **attrs):
            pkg.Graph.add_node(self, node, explicit=True, **attrs)
    graph = LabeledGraph()
    graph.add_node(0)
    graph.add_edge(0, 1)
    assert graph.get_node_data(0) == {'explicit': True}
    assert graph.get_node_data(1) == {}

"""Public pytest suite for the 3-module pure-Python graph library."""

from __future__ import annotations

import pytest


# ------------------------------------------------ graph_core: Graph & DiGraph
def test_graph_add_nodes_and_edges(pkg):
    g = pkg.Graph()
    g.add_node("a", color="red")
    g.add_edge("a", "b", weight=3.5)
    g.add_edge("b", "c")
    assert g.number_of_nodes() == 3
    assert g.number_of_edges() == 2
    assert len(g) == 3
    assert "a" in g and "z" not in g
    assert set(g) == {"a", "b", "c"}
    assert g.get_node_data("a") == {"color": "red"}
    assert g.get_edge_data("a", "b") == {"weight": 3.5}
    assert g.get_edge_data("b", "a") == {"weight": 3.5}
    assert g.get_edge_data("a", "c") is None
    assert not g.is_directed()


def test_graph_init_edges_and_updates(pkg):
    g = pkg.Graph([(1, 2), (2, 3, {"weight": 5})])
    assert g.number_of_nodes() == 3
    assert g.number_of_edges() == 2
    assert g.get_edge_data(2, 3) == {"weight": 5}
    g.add_node(1, label="one")
    g.add_node(1, extra=True)
    assert g.get_node_data(1) == {"label": "one", "extra": True}
    g.add_edge(2, 3, color="blue")
    assert g.get_edge_data(3, 2) == {"weight": 5, "color": "blue"}


def test_graph_none_node_rejected(pkg):
    g = pkg.Graph()
    with pytest.raises(ValueError):
        g.add_node(None)
    with pytest.raises(ValueError):
        g.add_edge(1, None)


def test_graph_remove_node_and_edge(pkg):
    g = pkg.Graph([(1, 2), (2, 3), (3, 1), (2, 2)])
    assert g.number_of_edges() == 4
    assert g.degree(2) == 4  # 1, 3, and self-loop counts as 2
    g.remove_edge(2, 2)
    assert g.degree(2) == 2
    g.remove_node(2)
    assert 2 not in g
    assert g.number_of_nodes() == 2
    assert g.number_of_edges() == 1
    with pytest.raises(pkg.NodeNotFound):
        g.remove_node(99)
    with pytest.raises(pkg.EdgeNotFound):
        g.remove_edge(1, 2)


def test_graph_degree_and_neighbors(pkg):
    g = pkg.Graph([("x", "y"), ("y", "z"), ("z", "z")])
    assert set(g.neighbors("y")) == {"x", "z"}
    assert g.degree() == {"x": 1, "y": 2, "z": 3}
    with pytest.raises(pkg.NodeNotFound):
        list(g.neighbors("missing"))
    with pytest.raises(pkg.NodeNotFound):
        g.degree("missing")


def test_graph_copy_subgraph_reverse_isolation(pkg):
    g = pkg.Graph()
    g.add_node(1, tag="n1")
    g.add_edge(1, 2, weight=2)
    g.add_edge(2, 3, weight=4)

    c = g.copy()
    c.add_edge(1, 3, weight=9)
    c.add_node(1, tag="changed")
    assert not g.has_edge(1, 3)
    assert g.get_node_data(1) == {"tag": "n1"}

    sub = g.subgraph([1, 2, 999])
    assert set(sub) == {1, 2}
    assert sub.number_of_edges() == 1
    assert sub.get_edge_data(1, 2) == {"weight": 2}

    rev = g.reverse()
    assert rev.number_of_edges() == 2
    assert rev.get_edge_data(2, 3) == {"weight": 4}


def test_digraph_core_operations(pkg):
    dg = pkg.DiGraph([("a", "b", {"weight": 2}), ("b", "c", {"weight": 3}), ("c", "a")])
    assert dg.is_directed()
    assert dg.number_of_nodes() == 3
    assert dg.number_of_edges() == 3
    assert list(dg.successors("a")) == ["b"]
    assert list(dg.predecessors("a")) == ["c"]
    assert list(dg.neighbors("a")) == ["b"]
    assert dg.in_degree("a") == 1
    assert dg.out_degree("a") == 1
    assert dg.degree("a") == 2
    assert dg.in_degree() == {"a": 1, "b": 1, "c": 1}
    assert dg.out_degree() == {"a": 1, "b": 1, "c": 1}
    assert dg.degree() == {"a": 2, "b": 2, "c": 2}


def test_digraph_remove_selfloop_and_reverse(pkg):
    dg = pkg.DiGraph([(1, 2, {"w": 1}), (1, 1, {"w": 0}), (2, 3)])
    assert dg.degree(1) == 3  # 1 in + 2 out
    rev = dg.reverse()
    assert rev.has_edge(2, 1) and not rev.has_edge(1, 2)
    assert rev.has_edge(1, 1)
    assert rev.get_edge_data(2, 1) == {"w": 1}
    dg.remove_node(1)
    assert 1 not in dg
    assert list(dg.predecessors(2)) == []
    assert dg.number_of_edges() == 1


def test_digraph_subgraph_and_copy(pkg):
    dg = pkg.DiGraph([(0, 1, {"k": "v"}), (1, 2), (2, 0)])
    sub = dg.subgraph([0, 1])
    assert sub.is_directed()
    assert set(sub) == {0, 1}
    assert sub.edges() == [(0, 1)]
    cp = dg.copy()
    cp.remove_edge(0, 1)
    assert dg.has_edge(0, 1)


def test_non_int_hashable_nodes(pkg):
    g = pkg.Graph([((0, 0), (0, 1), {"weight": 1}), ((0, 1), (1, 1), {"weight": 2})])
    assert (0, 0) in g
    assert pkg.shortest_path_length(g, (0, 0), (1, 1), weight="weight") == 3
    assert pkg.shortest_path(g, (0, 0), (1, 1), weight="weight") == [(0, 0), (0, 1), (1, 1)]


# ------------------------------------------------ traversal
def test_bfs_edges_and_tree(pkg):
    g = pkg.Graph([(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)])
    assert pkg.bfs_edges(g, 0) == [(0, 1), (0, 2), (1, 3), (3, 4)]
    assert pkg.bfs_edges(g, 0, depth_limit=1) == [(0, 1), (0, 2)]
    assert pkg.bfs_edges(g, 0, depth_limit=0) == []

    t = pkg.bfs_tree(g, 0, depth_limit=2)
    assert t.is_directed()
    assert set(t) == {0, 1, 2, 3}
    assert t.has_edge(0, 1) and t.has_edge(1, 3) and not t.has_edge(3, 4)


def test_bfs_reverse_directed(pkg):
    dg = pkg.DiGraph([(1, 2), (2, 3), (0, 2)])
    assert pkg.bfs_edges(dg, 3, reverse=True) == [(3, 2), (2, 1), (2, 0)]
    t = pkg.bfs_tree(dg, 3, reverse=True, depth_limit=1)
    assert set(t) == {3, 2}
    assert t.edges() == [(3, 2)]


def test_dfs_edges_preorder_postorder(pkg):
    g = pkg.Graph([(0, 1), (0, 2), (1, 3), (1, 4)])
    assert pkg.dfs_edges(g, 0) == [(0, 1), (1, 3), (1, 4), (0, 2)]
    assert pkg.dfs_preorder_nodes(g, 0) == [0, 1, 3, 4, 2]
    assert pkg.dfs_postorder_nodes(g, 0) == [3, 4, 1, 2, 0]
    assert pkg.dfs_preorder_nodes(g, 0, depth_limit=1) == [0, 1, 2]
    assert pkg.dfs_postorder_nodes(g, 0, depth_limit=1) == [1, 2, 0]


def test_dfs_forest_without_source(pkg):
    g = pkg.Graph([(0, 1), (2, 3)])
    g.add_node(4)
    assert pkg.dfs_edges(g) == [(0, 1), (2, 3)]
    assert pkg.dfs_preorder_nodes(g) == [0, 1, 2, 3, 4]
    assert pkg.dfs_postorder_nodes(g) == [1, 0, 3, 2, 4]


def test_connected_components_and_is_connected(pkg):
    g = pkg.Graph([(0, 1), (1, 2), (3, 4)])
    g.add_node(5)
    comps = pkg.connected_components(g)
    assert {frozenset(c) for c in comps} == {frozenset({0, 1, 2}), frozenset({3, 4}), frozenset({5})}
    assert not pkg.is_connected(g)
    g.add_edge(2, 3)
    g.add_edge(4, 5)
    assert pkg.is_connected(g)

    with pytest.raises(pkg.GraphError):
        pkg.is_connected(pkg.Graph())
    with pytest.raises(pkg.UnsupportedGraphError):
        pkg.connected_components(pkg.DiGraph())
    with pytest.raises(pkg.UnsupportedGraphError):
        pkg.is_connected(pkg.DiGraph([(0, 1)]))


def test_weakly_connected_components(pkg):
    dg = pkg.DiGraph([(0, 1), (2, 1), (3, 4)])
    dg.add_node(5)
    comps = pkg.weakly_connected_components(dg)
    assert {frozenset(c) for c in comps} == {frozenset({0, 1, 2}), frozenset({3, 4}), frozenset({5})}
    with pytest.raises(pkg.UnsupportedGraphError):
        pkg.weakly_connected_components(pkg.Graph())


def test_topological_sort_dag_and_cycle(pkg):
    dg = pkg.DiGraph([("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")])
    order = pkg.topological_sort(dg)
    pos = {n: i for i, n in enumerate(order)}
    assert set(order) == {"a", "b", "c", "d"}
    for u, v in dg.edges():
        assert pos[u] < pos[v]

    dg.add_edge("d", "a")
    with pytest.raises(pkg.CycleError):
        pkg.topological_sort(dg)
    with pytest.raises(pkg.UnsupportedGraphError):
        pkg.topological_sort(pkg.Graph([(1, 2)]))


def test_has_cycle_and_is_dag(pkg):
    tree = pkg.Graph([(0, 1), (1, 2), (1, 3)])
    assert not pkg.has_cycle(tree)
    assert not pkg.is_dag(tree)
    tree.add_edge(2, 3)
    assert pkg.has_cycle(tree)

    dag = pkg.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3)])
    assert not pkg.has_cycle(dag)
    assert pkg.is_dag(dag)
    dag.add_edge(3, 1)
    assert pkg.has_cycle(dag)
    assert not pkg.is_dag(dag)

    selfloop_g = pkg.Graph([(0, 0)])
    assert pkg.has_cycle(selfloop_g)
    selfloop_dg = pkg.DiGraph([(0, 0)])
    assert pkg.has_cycle(selfloop_dg)
    assert not pkg.is_dag(selfloop_dg)


def test_descendants_and_ancestors(pkg):
    dg = pkg.DiGraph([(0, 1), (1, 2), (2, 3), (4, 1)])
    assert pkg.descendants(dg, 0) == {1, 2, 3}
    assert pkg.ancestors(dg, 2) == {0, 1, 4}
    assert pkg.ancestors(dg, 0) == set()
    with pytest.raises(pkg.NodeNotFound):
        pkg.descendants(dg, 99)
    with pytest.raises(pkg.NodeNotFound):
        pkg.ancestors(dg, 99)


# ------------------------------------------------ shortest_paths
def test_unweighted_shortest_path_modes(pkg):
    dg = pkg.DiGraph([(0, 1), (1, 2), (0, 3), (3, 2), (2, 4)])
    p = pkg.shortest_path(dg, 0, 4)
    assert p[0] == 0 and p[-1] == 4 and len(p) == 4
    assert pkg.shortest_path_length(dg, 0, 4) == 3
    assert pkg.shortest_path(dg, 0, 0) == [0]
    assert pkg.shortest_path_length(dg, 0, 0) == 0

    ss_len = pkg.shortest_path_length(dg, source=0)
    assert ss_len == {0: 0, 1: 1, 3: 1, 2: 2, 4: 3}

    st_len = pkg.shortest_path_length(dg, target=2)
    assert st_len == {2: 0, 1: 1, 3: 1, 0: 2}
    st_paths = pkg.shortest_path(dg, target=2)
    assert st_paths[0][0] == 0 and st_paths[0][-1] == 2 and len(st_paths[0]) == 3

    ap = pkg.shortest_path_length(dg)
    assert ap[0][4] == 3 and 0 not in ap[4]


def test_single_source_shortest_path_cutoff(pkg):
    g = pkg.Graph([(0, 1), (1, 2), (2, 3), (3, 4)])
    assert pkg.single_source_shortest_path_length(g, 0, cutoff=2) == {0: 0, 1: 1, 2: 2}
    assert pkg.single_source_shortest_path(g, 0, cutoff=1) == {0: [0], 1: [0, 1]}
    assert pkg.single_source_shortest_path_length(g, 0, cutoff=0) == {0: 0}


def test_dijkstra_basic_and_custom_weight(pkg):
    dg = pkg.DiGraph([
        ("a", "b", {"weight": 1, "cost": 10}),
        ("b", "c", {"weight": 2, "cost": 10}),
        ("a", "c", {"weight": 10, "cost": 5}),
    ])
    assert pkg.dijkstra_path(dg, "a", "c") == ["a", "b", "c"]
    assert pkg.dijkstra_path_length(dg, "a", "c") == 3
    assert pkg.dijkstra_path(dg, "a", "c", weight="cost") == ["a", "c"]
    assert pkg.dijkstra_path_length(dg, "a", "c", weight="cost") == 5
    assert pkg.shortest_path(dg, "a", "c", weight="weight") == ["a", "b", "c"]
    assert pkg.shortest_path_length(dg, "a", "c", weight="weight") == 3


def test_dijkstra_negative_weight_rejected(pkg):
    dg = pkg.DiGraph([(0, 1, {"weight": -1}), (1, 2, {"weight": 2})])
    with pytest.raises(ValueError):
        pkg.dijkstra_path(dg, 0, 2)
    with pytest.raises(ValueError):
        pkg.dijkstra_path_length(dg, 0, 2)
    with pytest.raises(ValueError):
        pkg.single_source_dijkstra(dg, 0)


def test_negative_edge_reachable_only_after_settling_target(pkg):
    graph = pkg.DiGraph([
        ("s", "t", {"weight": 1}),
        ("t", "u", {"weight": 0}),
        ("u", "v", {"weight": -1}),
    ])
    assert pkg.single_source_dijkstra(graph, "s", target="t") == (1, ["s", "t"])


def test_single_source_dijkstra_cutoff_and_target(pkg):
    g = pkg.Graph([
        (0, 1, {"weight": 2}),
        (1, 2, {"weight": 3}),
        (2, 3, {"weight": 4}),
    ])
    d, p = pkg.single_source_dijkstra(g, 0, target=2)
    assert d == 5 and p == [0, 1, 2]
    dists, paths = pkg.single_source_dijkstra(g, 0, cutoff=5)
    assert dists == {0: 0, 1: 2, 2: 5}
    assert paths[2] == [0, 1, 2]
    with pytest.raises(pkg.NoPathError):
        pkg.single_source_dijkstra(g, 0, target=3, cutoff=5)


def test_bellman_ford_negative_weights_and_cycles(pkg):
    dg = pkg.DiGraph([
        ("s", "a", {"weight": 4}),
        ("s", "b", {"weight": 5}),
        ("b", "a", {"weight": -3}),
        ("a", "t", {"weight": 2}),
    ])
    assert pkg.bellman_ford_path(dg, "s", "t") == ["s", "b", "a", "t"]
    assert pkg.bellman_ford_path_length(dg, "s", "t") == 4

    cyc = pkg.DiGraph([
        (0, 1, {"weight": 1}),
        (1, 2, {"weight": -3}),
        (2, 1, {"weight": 1}),
    ])
    with pytest.raises(pkg.NegativeCycleError):
        pkg.bellman_ford_path(cyc, 0, 2)
    with pytest.raises(pkg.NegativeCycleError):
        pkg.bellman_ford_path_length(cyc, 0, 2)


def test_bellman_ford_unreachable_negative_cycle_allowed(pkg):
    dg = pkg.DiGraph([
        (0, 1, {"weight": 2}),
        (2, 3, {"weight": -2}),
        (3, 2, {"weight": -2}),
    ])
    assert pkg.bellman_ford_path(dg, 0, 1) == [0, 1]
    assert pkg.bellman_ford_path_length(dg, 0, 1) == 2
    with pytest.raises(pkg.NoPathError):
        pkg.bellman_ford_path(dg, 0, 2)


def test_all_pairs_shortest_path_length(pkg):
    g = pkg.Graph([(0, 1, {"weight": 2}), (1, 2, {"weight": 3}), (0, 2, {"weight": 10})])
    unw = pkg.all_pairs_shortest_path_length(g)
    assert unw[0] == {0: 0, 1: 1, 2: 1}
    w = pkg.all_pairs_shortest_path_length(g, weight="weight")
    assert w[0] == {0: 0, 1: 2, 2: 5}
    w_cut = pkg.all_pairs_shortest_path_length(g, cutoff=3, weight="weight")
    assert w_cut[0] == {0: 0, 1: 2}


def test_eccentricity_diameter_radius(pkg):
    path = pkg.Graph([(0, 1), (1, 2), (2, 3), (3, 4)])
    ecc = pkg.eccentricity(path)
    assert ecc == {0: 4, 1: 3, 2: 2, 3: 3, 4: 4}
    assert pkg.eccentricity(path, 2) == 2
    assert pkg.diameter(path) == 4
    assert pkg.radius(path) == 2

    disc = pkg.Graph([(0, 1), (2, 3)])
    with pytest.raises(pkg.GraphError):
        pkg.eccentricity(disc)
    with pytest.raises(pkg.GraphError):
        pkg.diameter(disc)
    with pytest.raises(pkg.GraphError):
        pkg.radius(disc)


def test_shortest_path_missing_nodes_and_no_path(pkg):
    dg = pkg.DiGraph([(0, 1), (2, 3)])
    with pytest.raises(pkg.NodeNotFound):
        pkg.shortest_path(dg, 99, 1)
    with pytest.raises(pkg.NodeNotFound):
        pkg.dijkstra_path(dg, 0, 99)
    with pytest.raises(pkg.NoPathError):
        pkg.shortest_path(dg, 0, 3)
    with pytest.raises(pkg.NoPathError):
        pkg.dijkstra_path(dg, 0, 3)
    with pytest.raises(pkg.NoPathError):
        pkg.dijkstra_path_length(dg, 0, 3)


def test_mixed_hashable_node_types_in_dijkstra(pkg):
    g = pkg.Graph()
    g.add_edge("start", 1, weight=1)
    g.add_edge("start", (2, 3), weight=1)
    g.add_edge(1, "end", weight=2)
    g.add_edge((2, 3), "end", weight=1)
    assert pkg.dijkstra_path(g, "start", "end") == ["start", (2, 3), "end"]
    assert pkg.dijkstra_path_length(g, "start", "end") == 2


def test_single_node_metrics(pkg):
    g = pkg.Graph()
    g.add_node("only")
    assert pkg.is_connected(g)
    assert pkg.eccentricity(g) == {"only": 0}
    assert pkg.diameter(g) == 0
    assert pkg.radius(g) == 0
    assert pkg.descendants(g, "only") == set()
    assert pkg.ancestors(g, "only") == set()


def test_weighted_eccentricity_and_directed_strong(pkg):
    dg = pkg.DiGraph([
        (0, 1, {"weight": 2}),
        (1, 2, {"weight": 3}),
        (2, 0, {"weight": 4}),
    ])
    assert pkg.eccentricity(dg, weight="weight") == {0: 5, 1: 7, 2: 6}
    assert pkg.diameter(dg, weight="weight") == 7
    assert pkg.radius(dg, weight="weight") == 5


def test_zero_weight_edges_and_cycles(pkg):
    dg = pkg.DiGraph([
        (0, 1, {"weight": 0}),
        (1, 2, {"weight": 0}),
        (2, 0, {"weight": 0}),
        (2, 3, {"weight": 1}),
    ])
    assert pkg.dijkstra_path_length(dg, 0, 3) == 1
    assert pkg.bellman_ford_path_length(dg, 0, 3) == 1
    assert pkg.bellman_ford_path(dg, 0, 0) == [0]


def test_nodes_and_edges_data_views_isolated(pkg):
    g = pkg.Graph([(1, 2, {"w": 10})])
    g.add_node(1, label="one")
    ndata = dict(g.nodes(data=True))
    ndata[1]["label"] = "mutated"
    assert g.get_node_data(1) == {"label": "one"}
    edata = g.edges(data=True)
    edata[0][2]["w"] = 999
    assert g.get_edge_data(1, 2) == {"w": 10}


def test_negative_limits_rejected(pkg):
    g = pkg.Graph([(0, 1), (1, 2)])
    with pytest.raises(ValueError):
        pkg.bfs_edges(g, 0, depth_limit=-1)
    with pytest.raises(ValueError):
        pkg.dfs_edges(g, 0, depth_limit=-1)
    with pytest.raises(ValueError):
        pkg.single_source_shortest_path(g, 0, cutoff=-1)
    with pytest.raises(ValueError):
        pkg.all_pairs_shortest_path_length(g, cutoff=-1)


def test_empty_graph_operations(pkg):
    g = pkg.Graph()
    dg = pkg.DiGraph()
    assert g.number_of_nodes() == 0 and g.number_of_edges() == 0
    assert pkg.connected_components(g) == []
    assert pkg.weakly_connected_components(dg) == []
    assert pkg.topological_sort(dg) == []
    assert not pkg.has_cycle(g) and not pkg.has_cycle(dg)
    assert pkg.is_dag(dg) and not pkg.is_dag(g)
    assert pkg.all_pairs_shortest_path_length(g) == {}


"""Graph traversal, connectivity, DAG, and cycle algorithms."""

from .graph_core import DiGraph
from .primitives import (
    CycleError,
    dfs_walk,
    require_directed,
    require_nonempty,
    shortest_search,
)


def bfs_edges(G, source, reverse=False, depth_limit=None):
    """Return list of edges in a breadth-first search starting at source."""
    return [(u, v) for v, u in shortest_search(G, source, limit=depth_limit, reverse=reverse)[1].items()]


def bfs_tree(G, source, reverse=False, depth_limit=None):
    """Return an oriented DiGraph tree constructed from a BFS starting at source."""
    tree = DiGraph(bfs_edges(G, source, reverse, depth_limit))
    tree.add_node(source)
    return tree


def dfs_edges(G, source=None, depth_limit=None):
    """Return list of edges in a depth-first search."""
    return dfs_walk(G, source, depth_limit)[0]


def dfs_preorder_nodes(G, source=None, depth_limit=None):
    """Return list of nodes in depth-first search preorder."""
    return dfs_walk(G, source, depth_limit)[1]


def dfs_postorder_nodes(G, source=None, depth_limit=None):
    """Return list of nodes in depth-first search postorder."""
    return dfs_walk(G, source, depth_limit)[2]


def _components(G, directed):
    require_directed(G, directed)
    seen = set()
    components = []
    for node in G:
        if node not in seen:
            comp = set(shortest_search(G, node, undirected=directed)[0])
            seen.update(comp)
            components.append(comp)
    return components


def connected_components(G):
    """Return list of node sets, one for each connected component of an undirected graph."""
    return _components(G, False)


def is_connected(G):
    """Return True if an undirected graph is connected, False otherwise."""
    require_directed(G, False)
    require_nonempty(G)
    return len(shortest_search(G, next(iter(G)))[0]) == len(G)


def weakly_connected_components(G):
    """Return list of node sets, one for each weakly connected component of a directed graph."""
    return _components(G, True)


def topological_sort(G):
    """Return list of nodes in topological order for a directed acyclic graph."""
    require_directed(G, True)
    in_deg = G.in_degree()
    order = [n for n, d in in_deg.items() if d == 0]
    for u in order:
        for v in G.successors(u):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                order.append(v)
    if len(order) != len(G):
        raise CycleError("Graph has a cycle")
    return order


def has_cycle(G):
    """Return True if the graph contains at least one cycle, False otherwise."""
    directed = G.is_directed()
    adj = G.successors if directed else G.neighbors
    state = {}
    for start in G:
        if start in state:
            continue
        state[start] = 1
        stack = [(start, None, iter(adj(start)))]
        while stack:
            u, parent, children = stack[-1]
            v = next(children, None)
            if v is None:
                state[u] = 2
                stack.pop()
            elif v not in state:
                state[v] = 1
                stack.append((v, u, iter(adj(v))))
            elif state[v] == 1 and (directed or v != parent):
                return True
    return False


def is_dag(G):
    """Return True if G is a directed acyclic graph, False otherwise."""
    return G.is_directed() and not has_cycle(G)


def descendants(G, source):
    """Return set of all nodes reachable from source (excluding source itself)."""
    return set(shortest_search(G, source)[1])


def ancestors(G, source):
    """Return set of all nodes having a path to source (excluding source itself)."""
    return set(shortest_search(G, source, reverse=True)[1])

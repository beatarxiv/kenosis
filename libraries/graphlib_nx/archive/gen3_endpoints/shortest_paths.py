"""Shortest path and distance metric algorithms."""

from .primitives import (
    all_paths,
    bellman_ford_pair,
    check_optional,
    require_connected,
    require_node,
    require_nonempty,
    resolve_pair,
    shortest_search,
)

DEFAULT_WEIGHT = "weight"


def _dijkstra(G, source, target, weight):
    require_node(G, target)
    return single_source_dijkstra(G, source, target, None, weight)


def _query(G, source, target, weight, paths):
    if source is None and target is None:
        return {u: _query(G, u, None, weight, paths) for u in G}
    rev = source is None
    root = target if rev else source
    goal = None if rev else target
    dist, parent = shortest_search(G, root, goal, None, weight, rev)
    if goal is not None:
        d, p = resolve_pair(root, goal, dist, parent)
        return p if paths else d
    return all_paths(root, dist, parent, rev) if paths else dist


def single_source_shortest_path(G, source, cutoff=None):
    """Compute unweighted shortest paths from source to all reachable nodes."""
    return all_paths(source, *shortest_search(G, source, limit=cutoff))


def single_source_shortest_path_length(G, source, cutoff=None):
    """Compute unweighted shortest path lengths from source to all reachable nodes."""
    return shortest_search(G, source, limit=cutoff)[0]


def dijkstra_path(G, source, target, weight=DEFAULT_WEIGHT):
    """Compute weighted shortest path from source to target using Dijkstra's algorithm."""
    return _dijkstra(G, source, target, weight)[1]


def dijkstra_path_length(G, source, target, weight=DEFAULT_WEIGHT):
    """Compute weighted shortest path length from source to target using Dijkstra's algorithm."""
    return _dijkstra(G, source, target, weight)[0]


def single_source_dijkstra(G, source, target=None, cutoff=None, weight=DEFAULT_WEIGHT):
    """Compute shortest weighted path lengths and paths from source using Dijkstra."""
    dist, parent = shortest_search(G, source, target, cutoff, weight, weighted=True)
    if target is not None:
        return resolve_pair(source, target, dist, parent)
    return dist, all_paths(source, dist, parent)


def bellman_ford_path(G, source, target, weight=DEFAULT_WEIGHT):
    """Compute shortest path from source to target allowing negative weights."""
    return bellman_ford_pair(G, source, target, weight)[1]


def bellman_ford_path_length(G, source, target, weight=DEFAULT_WEIGHT):
    """Compute shortest path length from source to target allowing negative weights."""
    return bellman_ford_pair(G, source, target, weight)[0]


def shortest_path(G, source=None, target=None, weight=None):
    """Compute shortest paths in the graph (unweighted or weighted)."""
    return _query(G, source, target, weight, True)


def shortest_path_length(G, source=None, target=None, weight=None):
    """Compute shortest path lengths in the graph (unweighted or weighted)."""
    return _query(G, source, target, weight, False)


def all_pairs_shortest_path_length(G, cutoff=None, weight=None):
    """Compute shortest path lengths between all reachable pairs of nodes."""
    check_optional(G, limit=cutoff)
    return {u: shortest_search(G, u, None, cutoff, weight, track_parent=False)[0] for u in G}


def eccentricity(G, v=None, weight=None):
    """Return the eccentricity of node v (or a dict of eccentricities for all nodes)."""
    require_nonempty(G)
    ecc = {}
    for node in G if v is None else [v]:
        dists = shortest_search(G, node, weight=weight, track_parent=False)[0]
        require_connected(G, dists)
        ecc[node] = max(dists.values())
    return ecc if v is None else ecc[v]


def diameter(G, weight=None):
    """Return the diameter (maximum eccentricity) of the graph."""
    return max(eccentricity(G, None, weight).values())


def radius(G, weight=None):
    """Return the radius (minimum eccentricity) of the graph."""
    return min(eccentricity(G, None, weight).values())

"""Shortest path and distance metric algorithms."""

import heapq
import itertools
from collections import deque

from .graph_core import (
    GraphError,
    NegativeCycleError,
    NoPathError,
    NodeNotFound,
)


def single_source_shortest_path(G, source, cutoff=None):
    """Compute unweighted shortest paths from source to all reachable nodes."""
    if source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if cutoff is not None and cutoff < 0:
        raise ValueError("cutoff must be non-negative")
    paths = {source: [source]}
    if cutoff == 0:
        return paths
    queue = deque([(source, 0)])
    while queue:
        u, dist = queue.popleft()
        if cutoff is not None and dist >= cutoff:
            continue
        for v in G.neighbors(u):
            if v not in paths:
                paths[v] = paths[u] + [v]
                queue.append((v, dist + 1))
    return paths


def single_source_shortest_path_length(G, source, cutoff=None):
    """Compute unweighted shortest path lengths from source to all reachable nodes."""
    if source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if cutoff is not None and cutoff < 0:
        raise ValueError("cutoff must be non-negative")
    dists = {source: 0}
    if cutoff == 0:
        return dists
    queue = deque([(source, 0)])
    while queue:
        u, dist = queue.popleft()
        if cutoff is not None and dist >= cutoff:
            continue
        for v in G.neighbors(u):
            if v not in dists:
                dists[v] = dist + 1
                queue.append((v, dist + 1))
    return dists


def dijkstra_path(G, source, target, weight="weight"):
    """Compute weighted shortest path from source to target using Dijkstra's algorithm."""
    if source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if target not in G:
        raise NodeNotFound(f"Target {target!r} is not in graph")
    if source == target:
        return [source]
    counter = itertools.count()
    dist = {source: 0}
    parent = {}
    heap = [(0, next(counter), source)]
    while heap:
        d, _, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        if u == target:
            break
        for v in G.neighbors(u):
            data = G.get_edge_data(u, v)
            w = data.get(weight, 1) if data is not None else 1
            if w < 0:
                raise ValueError("Negative edge weights are not supported by Dijkstra")
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, next(counter), v))
    if target not in dist:
        raise NoPathError(f"No path between {source!r} and {target!r}")
    path = [target]
    curr = target
    while curr != source:
        curr = parent[curr]
        path.append(curr)
    path.reverse()
    return path


def dijkstra_path_length(G, source, target, weight="weight"):
    """Compute weighted shortest path length from source to target using Dijkstra's algorithm."""
    if source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if target not in G:
        raise NodeNotFound(f"Target {target!r} is not in graph")
    if source == target:
        return 0
    counter = itertools.count()
    dist = {source: 0}
    heap = [(0, next(counter), source)]
    while heap:
        d, _, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        if u == target:
            return d
        for v in G.neighbors(u):
            data = G.get_edge_data(u, v)
            w = data.get(weight, 1) if data is not None else 1
            if w < 0:
                raise ValueError("Negative edge weights are not supported by Dijkstra")
            nd = d + w
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(heap, (nd, next(counter), v))
    raise NoPathError(f"No path between {source!r} and {target!r}")


def single_source_dijkstra(G, source, target=None, cutoff=None, weight="weight"):
    """Compute shortest weighted path lengths and paths from source using Dijkstra."""
    if source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if target is not None and target not in G:
        raise NodeNotFound(f"Target {target!r} is not in graph")
    if cutoff is not None and cutoff < 0:
        raise ValueError("cutoff must be non-negative")
    counter = itertools.count()
    dist = {source: 0}
    parent = {}
    heap = [(0, next(counter), source)]
    while heap:
        d, _, u = heapq.heappop(heap)
        if d > dist.get(u, float("inf")):
            continue
        if target is not None and u == target:
            break
        for v in G.neighbors(u):
            data = G.get_edge_data(u, v)
            w = data.get(weight, 1) if data is not None else 1
            if w < 0:
                raise ValueError("Negative edge weights are not supported by Dijkstra")
            nd = d + w
            if cutoff is not None and nd > cutoff:
                continue
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                parent[v] = u
                heapq.heappush(heap, (nd, next(counter), v))
    if target is not None:
        if target not in dist:
            raise NoPathError(f"No path between {source!r} and {target!r}")
        path = [target]
        curr = target
        while curr != source:
            curr = parent[curr]
            path.append(curr)
        path.reverse()
        return dist[target], path
    paths = {}
    for node in dist:
        path = [node]
        curr = node
        while curr != source:
            curr = parent[curr]
            path.append(curr)
        path.reverse()
        paths[node] = path
    return dist, paths


def bellman_ford_path(G, source, target, weight="weight"):
    """Compute shortest path from source to target allowing negative weights."""
    if source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if target not in G:
        raise NodeNotFound(f"Target {target!r} is not in graph")
    directed = G.is_directed()
    edges = []
    for u, v, data in G.edges(data=True):
        w = data.get(weight, 1)
        edges.append((u, v, w))
        if not directed and u != v:
            edges.append((v, u, w))
    dist = {source: 0}
    parent = {}
    n_nodes = len(G)
    for _ in range(n_nodes - 1):
        updated = False
        for u, v, w in edges:
            if u in dist:
                nd = dist[u] + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    parent[v] = u
                    updated = True
        if not updated:
            break
    for u, v, w in edges:
        if u in dist and dist[u] + w < dist.get(v, float("inf")):
            raise NegativeCycleError("Negative weight cycle detected")
    if target not in dist:
        raise NoPathError(f"No path between {source!r} and {target!r}")
    path = [target]
    curr = target
    while curr != source:
        curr = parent[curr]
        path.append(curr)
    path.reverse()
    return path


def bellman_ford_path_length(G, source, target, weight="weight"):
    """Compute shortest path length from source to target allowing negative weights."""
    if source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if target not in G:
        raise NodeNotFound(f"Target {target!r} is not in graph")
    directed = G.is_directed()
    edges = []
    for u, v, data in G.edges(data=True):
        w = data.get(weight, 1)
        edges.append((u, v, w))
        if not directed and u != v:
            edges.append((v, u, w))
    dist = {source: 0}
    n_nodes = len(G)
    for _ in range(n_nodes - 1):
        updated = False
        for u, v, w in edges:
            if u in dist:
                nd = dist[u] + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    updated = True
        if not updated:
            break
    for u, v, w in edges:
        if u in dist and dist[u] + w < dist.get(v, float("inf")):
            raise NegativeCycleError("Negative weight cycle detected")
    if target not in dist:
        raise NoPathError(f"No path between {source!r} and {target!r}")
    return dist[target]


def shortest_path(G, source=None, target=None, weight=None):
    """Compute shortest paths in the graph (unweighted or weighted)."""
    if source is not None and source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if target is not None and target not in G:
        raise NodeNotFound(f"Target {target!r} is not in graph")
    if source is not None and target is not None:
        if weight is not None:
            return dijkstra_path(G, source, target, weight=weight)
        if source == target:
            return [source]
        parent = {}
        visited = {source}
        queue = deque([source])
        found = False
        while queue:
            u = queue.popleft()
            for v in G.neighbors(u):
                if v not in visited:
                    visited.add(v)
                    parent[v] = u
                    if v == target:
                        found = True
                        break
                    queue.append(v)
            if found:
                break
        if not found:
            raise NoPathError(f"No path between {source!r} and {target!r}")
        path = [target]
        curr = target
        while curr != source:
            curr = parent[curr]
            path.append(curr)
        path.reverse()
        return path
    if source is not None and target is None:
        if weight is not None:
            _, paths = single_source_dijkstra(G, source, weight=weight)
            return paths
        return single_source_shortest_path(G, source)
    if source is None and target is not None:
        rev = G.reverse() if G.is_directed() else G
        if weight is not None:
            _, rev_paths = single_source_dijkstra(rev, target, weight=weight)
        else:
            rev_paths = single_source_shortest_path(rev, target)
        return {node: list(reversed(p)) for node, p in rev_paths.items()}
    result = {}
    for node in G:
        if weight is not None:
            _, paths = single_source_dijkstra(G, node, weight=weight)
            result[node] = paths
        else:
            result[node] = single_source_shortest_path(G, node)
    return result


def shortest_path_length(G, source=None, target=None, weight=None):
    """Compute shortest path lengths in the graph (unweighted or weighted)."""
    if source is not None and source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if target is not None and target not in G:
        raise NodeNotFound(f"Target {target!r} is not in graph")
    if source is not None and target is not None:
        if weight is not None:
            return dijkstra_path_length(G, source, target, weight=weight)
        if source == target:
            return 0
        visited = {source}
        queue = deque([(source, 0)])
        while queue:
            u, dist = queue.popleft()
            for v in G.neighbors(u):
                if v == target:
                    return dist + 1
                if v not in visited:
                    visited.add(v)
                    queue.append((v, dist + 1))
        raise NoPathError(f"No path between {source!r} and {target!r}")
    if source is not None and target is None:
        if weight is not None:
            dists, _ = single_source_dijkstra(G, source, weight=weight)
            return dists
        return single_source_shortest_path_length(G, source)
    if source is None and target is not None:
        rev = G.reverse() if G.is_directed() else G
        if weight is not None:
            dists, _ = single_source_dijkstra(rev, target, weight=weight)
            return dists
        return single_source_shortest_path_length(rev, target)
    return all_pairs_shortest_path_length(G, weight=weight)


def all_pairs_shortest_path_length(G, cutoff=None, weight=None):
    """Compute shortest path lengths between all reachable pairs of nodes."""
    if cutoff is not None and cutoff < 0:
        raise ValueError("cutoff must be non-negative")
    result = {}
    for source in G:
        if weight is not None:
            counter = itertools.count()
            dist = {source: 0}
            heap = [(0, next(counter), source)]
            while heap:
                d, _, u = heapq.heappop(heap)
                if d > dist.get(u, float("inf")):
                    continue
                for v in G.neighbors(u):
                    data = G.get_edge_data(u, v)
                    w = data.get(weight, 1) if data is not None else 1
                    if w < 0:
                        raise ValueError("Negative edge weights are not supported by Dijkstra")
                    nd = d + w
                    if cutoff is not None and nd > cutoff:
                        continue
                    if nd < dist.get(v, float("inf")):
                        dist[v] = nd
                        heapq.heappush(heap, (nd, next(counter), v))
            result[source] = dist
        else:
            dists = {source: 0}
            if cutoff != 0:
                queue = deque([(source, 0)])
                while queue:
                    u, dist = queue.popleft()
                    if cutoff is not None and dist >= cutoff:
                        continue
                    for v in G.neighbors(u):
                        if v not in dists:
                            dists[v] = dist + 1
                            queue.append((v, dist + 1))
            result[source] = dists
    return result


def eccentricity(G, v=None, weight=None):
    """Return the eccentricity of node v (or a dict of eccentricities for all nodes)."""
    if len(G) == 0:
        raise GraphError("Eccentricity is undefined for the null graph")
    if v is not None and v not in G:
        raise NodeNotFound(f"Node {v!r} is not in graph")
    n_nodes = len(G)
    targets = [v] if v is not None else list(G)
    ecc = {}
    for node in targets:
        if weight is not None:
            dists, _ = single_source_dijkstra(G, node, weight=weight)
        else:
            dists = single_source_shortest_path_length(G, node)
        if len(dists) != n_nodes:
            raise GraphError("Found infinite path length because the graph is not connected")
        ecc[node] = max(dists.values())
    if v is not None:
        return ecc[v]
    return ecc


def diameter(G, weight=None):
    """Return the diameter (maximum eccentricity) of the graph."""
    ecc = eccentricity(G, weight=weight)
    return max(ecc.values())


def radius(G, weight=None):
    """Return the radius (minimum eccentricity) of the graph."""
    ecc = eccentricity(G, weight=weight)
    return min(ecc.values())

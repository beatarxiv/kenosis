"""Shared graph exceptions, validation guards, traversal/search drivers, and path primitives."""

from collections import deque
from heapq import heappop, heappush
from itertools import chain
from math import inf


class GraphError(Exception):
    """Base exception for graph library errors."""


class NodeNotFound(GraphError):
    """Raised when a requested node is not present in the graph."""


class EdgeNotFound(GraphError):
    """Raised when a requested edge is not present in the graph."""


class NoPathError(GraphError):
    """Raised when no path exists between source and target."""


class CycleError(GraphError):
    """Raised when an operation requires an acyclic graph but a cycle is found."""


class NegativeCycleError(GraphError):
    """Raised when a negative-weight cycle is detected."""


class UnsupportedGraphError(GraphError):
    """Raised when an algorithm is not defined for the given graph type."""


def require_node(container, node):
    """Validate that node is present in container."""
    if node not in container:
        raise NodeNotFound(f"Node {node!r} is not in graph")


def check_optional(G, node=None, limit=None):
    """Validate an optional node in G and an optional non-negative limit."""
    if node is not None:
        require_node(G, node)
    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")


def require_directed(G, directed=True):
    """Validate that G matches the required directedness."""
    if G.is_directed() != directed:
        raise UnsupportedGraphError("Operation not supported for this graph type")


def require_nonempty(G):
    """Validate that G contains at least one node."""
    if not G:
        raise GraphError("Operation is undefined for the null graph")


def require_connected(G, reachable):
    """Validate that a single-source search reached every node in G."""
    if len(reachable) != len(G):
        raise GraphError("Graph is not connected")


def shortest_search(
    G, source, target=None, limit=None, weight=None, reverse=False, undirected=False, weighted=False, track_parent=True
):
    """Run single-source shortest-path search (deque BFS or Dijkstra)."""
    require_node(G, source)
    check_optional(G, target, limit)
    dist = {source: 0}
    parent = {}
    is_weighted = weighted or weight is not None
    if source == target or (not is_weighted and limit == 0):
        return dist, parent
    directed = G.is_directed()
    use_rev = reverse and directed
    if undirected and directed:
        adj = lambda u: chain(G.successors(u), G.predecessors(u))
    else:
        adj = G.predecessors if use_rev else G.neighbors
    if not is_weighted:
        queue = deque([source])
        popleft = queue.popleft
        append = queue.append
        if limit is None and target is None:
            if not track_parent:
                while queue:
                    u = popleft()
                    nd = dist[u] + 1
                    for v in adj(u):
                        if v not in dist:
                            dist[v] = nd
                            append(v)
                return dist, parent
            while queue:
                u = popleft()
                nd = dist[u] + 1
                for v in adj(u):
                    if v not in dist:
                        dist[v] = nd
                        parent[v] = u
                        append(v)
            return dist, parent
        while queue:
            u = popleft()
            nd = dist[u] + 1
            for v in adj(u):
                if v not in dist:
                    dist[v] = nd
                    parent[v] = u
                    if v == target:
                        return dist, parent
                    if limit is None or nd < limit:
                        append(v)
        return dist, parent
    get_edge = G.get_edge_data
    seq = 0
    heap = [(0, 0, source)]
    while heap:
        d, _, u = heappop(heap)
        if d > dist[u]:
            continue
        if u == target:
            break
        for v in adj(u):
            data = get_edge(v, u) if use_rev else get_edge(u, v)
            w = data.get(weight, 1) if data is not None else 1
            if w < 0:
                raise ValueError("Negative edge weights are not supported by Dijkstra")
            nd = d + w
            if (limit is None or nd <= limit) and nd < dist.get(v, inf):
                dist[v] = nd
                parent[v] = u
                seq += 1
                heappush(heap, (nd, seq, v))
    return dist, parent


def dfs_walk(G, source=None, depth_limit=None):
    """Run iterative DFS returning (edges, preorder_nodes, postorder_nodes)."""
    check_optional(G, source, depth_limit)
    visited = set()
    edges = []
    pre = []
    post = []
    for start in G if source is None else [source]:
        if start in visited:
            continue
        visited.add(start)
        pre.append(start)
        stack = [(start, 0, iter(G.neighbors(start)))]
        while stack:
            u, depth, children = stack[-1]
            v = next(children, None) if depth_limit is None or depth < depth_limit else None
            if v is None:
                stack.pop()
                post.append(u)
            elif v not in visited:
                visited.add(v)
                edges.append((u, v))
                pre.append(v)
                stack.append((v, depth + 1, iter(G.neighbors(v))))
    return edges, pre, post


def bellman_ford_pair(G, source, target, weight):
    """Run Bellman-Ford relaxation with negative-cycle detection and return (dist, path)."""
    require_node(G, source)
    require_node(G, target)
    edges = [(u, v, d.get(weight, 1)) for u, v, d in G.edges(data=True)]
    if not G.is_directed():
        edges += [(v, u, w) for u, v, w in edges if u != v]
    dist = {source: 0}
    parent = {}
    n = len(G)
    for step in range(n):
        updated = False
        for u, v, w in edges:
            du = dist.get(u)
            if du is not None and du + w < dist.get(v, inf):
                if step == n - 1:
                    raise NegativeCycleError("Negative weight cycle detected")
                dist[v] = du + w
                parent[v] = u
                updated = True
        if not updated:
            break
    return resolve_pair(source, target, dist, parent)


def build_path(source, target, parent, reverse=False):
    """Reconstruct a path between source and target from a parent map."""
    path = [target]
    while path[-1] != source:
        path.append(parent[path[-1]])
    if not reverse:
        path.reverse()
    return path


def resolve_pair(source, target, dist, parent):
    """Return (distance, path) for target or raise NoPathError if unreachable."""
    if target not in dist:
        raise NoPathError(f"No path between {source!r} and {target!r}")
    return dist[target], build_path(source, target, parent)


def all_paths(source, dist, parent, reverse=False):
    """Reconstruct shortest paths for every reachable node in dist."""
    return {node: build_path(source, node, parent, reverse) for node in dist}

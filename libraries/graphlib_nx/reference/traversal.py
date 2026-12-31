"""Graph traversal, connectivity, DAG, and cycle algorithms."""

from collections import deque

from .graph_core import (
    CycleError,
    DiGraph,
    GraphError,
    NodeNotFound,
    UnsupportedGraphError,
)


def bfs_edges(G, source, reverse=False, depth_limit=None):
    """Return list of edges in a breadth-first search starting at source."""
    if source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if depth_limit is not None and depth_limit < 0:
        raise ValueError("depth_limit must be non-negative")
    use_pred = reverse and G.is_directed()
    visited = {source}
    edges = []
    if depth_limit == 0:
        return edges
    queue = deque([(source, 0)])
    while queue:
        u, depth = queue.popleft()
        if depth_limit is not None and depth >= depth_limit:
            continue
        nbrs = G.predecessors(u) if use_pred else G.neighbors(u)
        for v in nbrs:
            if v not in visited:
                visited.add(v)
                edges.append((u, v))
                queue.append((v, depth + 1))
    return edges


def bfs_tree(G, source, reverse=False, depth_limit=None):
    """Return an oriented DiGraph tree constructed from a BFS starting at source."""
    if source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if depth_limit is not None and depth_limit < 0:
        raise ValueError("depth_limit must be non-negative")
    tree = DiGraph()
    tree.add_node(source)
    if depth_limit == 0:
        return tree
    use_pred = reverse and G.is_directed()
    visited = {source}
    queue = deque([(source, 0)])
    while queue:
        u, depth = queue.popleft()
        if depth_limit is not None and depth >= depth_limit:
            continue
        nbrs = G.predecessors(u) if use_pred else G.neighbors(u)
        for v in nbrs:
            if v not in visited:
                visited.add(v)
                tree.add_edge(u, v)
                queue.append((v, depth + 1))
    return tree


def dfs_edges(G, source=None, depth_limit=None):
    """Return list of edges in a depth-first search."""
    if source is not None and source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if depth_limit is not None and depth_limit < 0:
        raise ValueError("depth_limit must be non-negative")
    starts = [source] if source is not None else list(G)
    visited = set()
    edges = []
    for start in starts:
        if start in visited:
            continue
        visited.add(start)
        if depth_limit == 0:
            continue
        stack = [(start, 0, iter(G.neighbors(start)))]
        while stack:
            u, depth, children = stack[-1]
            try:
                v = next(children)
                if v not in visited:
                    visited.add(v)
                    edges.append((u, v))
                    if depth_limit is None or depth + 1 < depth_limit:
                        stack.append((v, depth + 1, iter(G.neighbors(v))))
            except StopIteration:
                stack.pop()
    return edges


def dfs_preorder_nodes(G, source=None, depth_limit=None):
    """Return list of nodes in depth-first search preorder."""
    if source is not None and source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if depth_limit is not None and depth_limit < 0:
        raise ValueError("depth_limit must be non-negative")
    starts = [source] if source is not None else list(G)
    visited = set()
    order = []
    for start in starts:
        if start in visited:
            continue
        visited.add(start)
        order.append(start)
        if depth_limit == 0:
            continue
        stack = [(start, 0, iter(G.neighbors(start)))]
        while stack:
            u, depth, children = stack[-1]
            try:
                v = next(children)
                if v not in visited:
                    visited.add(v)
                    order.append(v)
                    if depth_limit is None or depth + 1 < depth_limit:
                        stack.append((v, depth + 1, iter(G.neighbors(v))))
            except StopIteration:
                stack.pop()
    return order


def dfs_postorder_nodes(G, source=None, depth_limit=None):
    """Return list of nodes in depth-first search postorder."""
    if source is not None and source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    if depth_limit is not None and depth_limit < 0:
        raise ValueError("depth_limit must be non-negative")
    starts = [source] if source is not None else list(G)
    visited = set()
    order = []
    for start in starts:
        if start in visited:
            continue
        visited.add(start)
        if depth_limit == 0:
            order.append(start)
            continue
        stack = [(start, 0, iter(G.neighbors(start)))]
        while stack:
            u, depth, children = stack[-1]
            try:
                v = next(children)
                if v not in visited:
                    visited.add(v)
                    if depth_limit is None or depth + 1 < depth_limit:
                        stack.append((v, depth + 1, iter(G.neighbors(v))))
                    else:
                        order.append(v)
            except StopIteration:
                stack.pop()
                order.append(u)
    return order


def connected_components(G):
    """Return list of node sets, one for each connected component of an undirected graph."""
    if G.is_directed():
        raise UnsupportedGraphError("connected_components is not defined for directed graphs")
    visited = set()
    components = []
    for node in G:
        if node in visited:
            continue
        comp = {node}
        visited.add(node)
        queue = deque([node])
        while queue:
            u = queue.popleft()
            for v in G.neighbors(u):
                if v not in visited:
                    visited.add(v)
                    comp.add(v)
                    queue.append(v)
        components.append(comp)
    return components


def is_connected(G):
    """Return True if an undirected graph is connected, False otherwise."""
    if G.is_directed():
        raise UnsupportedGraphError("is_connected is not defined for directed graphs")
    if len(G) == 0:
        raise GraphError("Connectivity is undefined for the null graph")
    start = next(iter(G))
    visited = {start}
    queue = deque([start])
    while queue:
        u = queue.popleft()
        for v in G.neighbors(u):
            if v not in visited:
                visited.add(v)
                queue.append(v)
    return len(visited) == len(G)


def weakly_connected_components(G):
    """Return list of node sets, one for each weakly connected component of a directed graph."""
    if not G.is_directed():
        raise UnsupportedGraphError("weakly_connected_components requires a directed graph")
    visited = set()
    components = []
    for node in G:
        if node in visited:
            continue
        comp = {node}
        visited.add(node)
        queue = deque([node])
        while queue:
            u = queue.popleft()
            for v in G.successors(u):
                if v not in visited:
                    visited.add(v)
                    comp.add(v)
                    queue.append(v)
            for v in G.predecessors(u):
                if v not in visited:
                    visited.add(v)
                    comp.add(v)
                    queue.append(v)
        components.append(comp)
    return components


def topological_sort(G):
    """Return list of nodes in topological order for a directed acyclic graph."""
    if not G.is_directed():
        raise UnsupportedGraphError("topological_sort requires a directed graph")
    in_deg = {}
    for node in G:
        in_deg[node] = G.in_degree(node)
    queue = deque()
    for node in G:
        if in_deg[node] == 0:
            queue.append(node)
    order = []
    while queue:
        u = queue.popleft()
        order.append(u)
        for v in G.successors(u):
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)
    if len(order) != len(G):
        raise CycleError("Graph contains a cycle; topological sort is impossible")
    return order


def has_cycle(G):
    """Return True if the graph contains at least one cycle, False otherwise."""
    if G.is_directed():
        state = {}
        for start in G:
            if state.get(start, 0) != 0:
                continue
            state[start] = 1
            stack = [(start, iter(G.successors(start)))]
            while stack:
                u, children = stack[-1]
                try:
                    v = next(children)
                    v_state = state.get(v, 0)
                    if v_state == 1:
                        return True
                    if v_state == 0:
                        state[v] = 1
                        stack.append((v, iter(G.successors(v))))
                except StopIteration:
                    state[u] = 2
                    stack.pop()
        return False
    visited = set()
    for start in G:
        if start in visited:
            continue
        visited.add(start)
        stack = [(start, None, iter(G.neighbors(start)))]
        while stack:
            u, parent, children = stack[-1]
            try:
                v = next(children)
                if v == u:
                    return True
                if v not in visited:
                    visited.add(v)
                    stack.append((v, u, iter(G.neighbors(v))))
                elif v != parent:
                    return True
            except StopIteration:
                stack.pop()
    return False


def is_dag(G):
    """Return True if G is a directed acyclic graph, False otherwise."""
    if not G.is_directed():
        return False
    return not has_cycle(G)


def descendants(G, source):
    """Return set of all nodes reachable from source (excluding source itself)."""
    if source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    visited = {source}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        for v in G.neighbors(u):
            if v not in visited:
                visited.add(v)
                queue.append(v)
    visited.remove(source)
    return visited


def ancestors(G, source):
    """Return set of all nodes having a path to source (excluding source itself)."""
    if source not in G:
        raise NodeNotFound(f"Source {source!r} is not in graph")
    use_pred = G.is_directed()
    visited = {source}
    queue = deque([source])
    while queue:
        u = queue.popleft()
        nbrs = G.predecessors(u) if use_pred else G.neighbors(u)
        for v in nbrs:
            if v not in visited:
                visited.add(v)
                queue.append(v)
    visited.remove(source)
    return visited

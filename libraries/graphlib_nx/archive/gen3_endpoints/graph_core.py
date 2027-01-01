"""Core pure-Python graph data structures (Graph and DiGraph)."""

from .primitives import (
    CycleError,
    EdgeNotFound,
    GraphError,
    NegativeCycleError,
    NoPathError,
    NodeNotFound,
    UnsupportedGraphError,
)

_UNSET = object()


class _BaseGraph:
    """Shared base implementation for undirected and directed graphs."""

    _directed = False

    def __init__(self, edges=None):
        self._nodes = {}
        self._adj = {}
        self._pred = {} if self._directed else self._adj
        if edges is not None:
            for item in edges:
                if len(item) == 2:
                    self.add_edge(*item)
                elif len(item) == 3:
                    u, v, data = item
                    self.add_edge(u, v, **data)
                else:
                    raise ValueError("Edge tuple must have 2 or 3 elements")

    def is_directed(self):
        return self._directed

    def _get(self, table, node):
        try:
            return table[node]
        except KeyError:
            raise NodeNotFound(f"Node {node!r} is not in graph")

    def add_node(self, node, **attrs):
        if node is None:
            raise ValueError("None cannot be a node")
        nodes = self._nodes
        if node not in nodes:
            nodes[node] = attrs
            self._adj[node] = {}
            if self._directed:
                self._pred[node] = {}
        elif attrs:
            nodes[node].update(attrs)

    def add_edge(self, u, v, **attrs):
        if u is None or v is None:
            raise ValueError("None cannot be a node")
        # Implicit endpoints do not call a subclass's public add_node override.
        for node in (u, v):
            if node not in self._nodes:
                _BaseGraph.add_node(self, node)
        adj_u = self._adj[u]
        if v in adj_u:
            if attrs:
                adj_u[v].update(attrs)
        else:
            adj_u[v] = attrs
            self._pred[v][u] = attrs

    def remove_node(self, node):
        for succ in self._get(self._adj, node):
            if succ != node:
                del self._pred[succ][node]
        if self._directed:
            for pred in self._pred.pop(node):
                if pred != node:
                    del self._adj[pred][node]
        del self._adj[node]
        del self._nodes[node]

    def remove_edge(self, u, v):
        try:
            del self._adj[u][v]
        except KeyError:
            raise EdgeNotFound(f"Edge ({u!r}, {v!r}) is not in graph")
        if self._directed or u != v:
            del self._pred[v][u]

    def get_node_data(self, node):
        return dict(self._get(self._nodes, node))

    def get_edge_data(self, u, v, default=None):
        try:
            return dict(self._adj[u][v])
        except (KeyError, TypeError):
            return default

    def has_edge(self, u, v):
        try:
            return v in self._adj[u]
        except (KeyError, TypeError):
            return False

    def nodes(self, data=False):
        return [(n, dict(d)) for n, d in self._nodes.items()] if data else list(self._nodes)

    def _iter_edges(self):
        seen = set()
        for u, nbrs in self._adj.items():
            for v, attr in nbrs.items():
                if self._directed or v not in seen:
                    yield u, v, attr
            if not self._directed:
                seen.add(u)

    def edges(self, data=False):
        return [(u, v, dict(d)) if data else (u, v) for u, v, d in self._iter_edges()]

    def neighbors(self, node):
        return iter(self._get(self._adj, node))

    def _deg(self, node):
        nbrs = self._adj[node]
        return len(nbrs) + (len(self._pred[node]) if self._directed else (node in nbrs))

    def degree(self, node=None):
        if node is None:
            return {n: self._deg(n) for n in self._nodes}
        self._get(self._nodes, node)
        return self._deg(node)

    def _build(self, nodes=_UNSET, rev=False):
        out = DiGraph() if self._directed else Graph()
        onodes, oadj, opred = out._nodes, out._adj, out._pred
        keep = self._nodes if nodes is _UNSET else {n for n in nodes if n in self._nodes}
        for n, attr in self._nodes.items():
            if n in keep:
                onodes[n] = dict(attr)
                oadj[n] = {}
                if self._directed:
                    opred[n] = {}
        for u, v, attr in self._iter_edges():
            if u in onodes and v in onodes:
                if rev:
                    u, v = v, u
                data = dict(attr)
                oadj[u][v] = data
                opred[v][u] = data
        return out

    def subgraph(self, nodes):
        return self._build(nodes)

    def copy(self):
        return self._build()

    def reverse(self):
        return self._build(rev=self._directed)

    def number_of_edges(self):
        if self._directed:
            return sum(map(len, self._adj.values()))
        return sum(len(nb) + (n in nb) for n, nb in self._adj.items()) // 2

    def __contains__(self, node):
        try:
            return node in self._nodes
        except TypeError:
            return False

    has_node = __contains__

    def __len__(self):
        return len(self._nodes)

    number_of_nodes = __len__

    def __iter__(self):
        return iter(self._nodes)


class Graph(_BaseGraph):
    """Undirected graph supporting arbitrary hashable nodes and node/edge attributes."""


class DiGraph(_BaseGraph):
    """Directed graph supporting arbitrary hashable nodes and node/edge attributes."""

    _directed = True
    successors = _BaseGraph.neighbors

    def predecessors(self, node):
        return iter(self._get(self._pred, node))

    def _deg_from(self, table, node):
        if node is None:
            return {n: len(v) for n, v in table.items()}
        return len(self._get(table, node))

    def in_degree(self, node=None):
        return self._deg_from(self._pred, node)

    def out_degree(self, node=None):
        return self._deg_from(self._adj, node)

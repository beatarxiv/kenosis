"""Core pure-Python graph data structures (Graph and DiGraph)."""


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


class Graph:
    """Undirected graph supporting arbitrary hashable nodes and node/edge attributes."""

    def __init__(self, edges=None):
        self._nodes = {}
        self._adj = {}
        if edges is not None:
            for item in edges:
                if len(item) == 2:
                    u, v = item
                    self.add_edge(u, v)
                elif len(item) == 3:
                    u, v, data = item
                    self.add_edge(u, v, **data)
                else:
                    raise ValueError(f"Edge tuple must have 2 or 3 elements, got {len(item)}")

    def is_directed(self):
        return False

    def add_node(self, node, **attrs):
        if node is None:
            raise ValueError("None cannot be a node")
        if node not in self._nodes:
            self._nodes[node] = dict(attrs)
            self._adj[node] = {}
        else:
            self._nodes[node].update(attrs)

    def add_edge(self, u, v, **attrs):
        if u is None or v is None:
            raise ValueError("None cannot be a node")
        if u not in self._nodes:
            self._nodes[u] = {}
            self._adj[u] = {}
        if v not in self._nodes:
            self._nodes[v] = {}
            self._adj[v] = {}
        if v in self._adj[u]:
            self._adj[u][v].update(attrs)
            if u != v:
                self._adj[v][u].update(attrs)
        else:
            self._adj[u][v] = dict(attrs)
            if u != v:
                self._adj[v][u] = dict(attrs)

    def remove_node(self, node):
        if node not in self._nodes:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        for nbr in list(self._adj[node]):
            if nbr != node:
                del self._adj[nbr][node]
        del self._adj[node]
        del self._nodes[node]

    def remove_edge(self, u, v):
        if u not in self._adj or v not in self._adj[u]:
            raise EdgeNotFound(f"Edge ({u!r}, {v!r}) is not in graph")
        del self._adj[u][v]
        if u != v:
            del self._adj[v][u]

    def has_node(self, node):
        try:
            return node in self._nodes
        except TypeError:
            return False

    def has_edge(self, u, v):
        try:
            return u in self._adj and v in self._adj[u]
        except TypeError:
            return False

    def get_node_data(self, node):
        if node not in self._nodes:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        return dict(self._nodes[node])

    def get_edge_data(self, u, v, default=None):
        try:
            return dict(self._adj[u][v])
        except (KeyError, TypeError):
            return default

    def nodes(self, data=False):
        if data:
            return [(n, dict(d)) for n, d in self._nodes.items()]
        return list(self._nodes)

    def edges(self, data=False):
        seen = set()
        result = []
        for u, nbrs in self._adj.items():
            for v, attr in nbrs.items():
                if v not in seen:
                    if data:
                        result.append((u, v, dict(attr)))
                    else:
                        result.append((u, v))
            seen.add(u)
        return result

    def neighbors(self, node):
        if node not in self._adj:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        return iter(self._adj[node])

    def degree(self, node=None):
        if node is None:
            result = {}
            for n, nbrs in self._adj.items():
                result[n] = len(nbrs) + (1 if n in nbrs else 0)
            return result
        if node not in self._adj:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        nbrs = self._adj[node]
        return len(nbrs) + (1 if node in nbrs else 0)

    def subgraph(self, nodes):
        keep = set()
        for n in nodes:
            if n in self._nodes:
                keep.add(n)
        sub = Graph()
        for n in self._nodes:
            if n in keep:
                sub.add_node(n, **self._nodes[n])
        seen = set()
        for u in self._nodes:
            if u not in keep:
                continue
            for v, attr in self._adj[u].items():
                if v in keep and v not in seen:
                    sub.add_edge(u, v, **attr)
            seen.add(u)
        return sub

    def reverse(self):
        return self.copy()

    def copy(self):
        clone = Graph()
        for n, attr in self._nodes.items():
            clone.add_node(n, **attr)
        seen = set()
        for u, nbrs in self._adj.items():
            for v, attr in nbrs.items():
                if v not in seen:
                    clone.add_edge(u, v, **attr)
            seen.add(u)
        return clone

    def number_of_nodes(self):
        return len(self._nodes)

    def number_of_edges(self):
        total = 0
        selfloops = 0
        for u, nbrs in self._adj.items():
            total += len(nbrs)
            if u in nbrs:
                selfloops += 1
        return (total + selfloops) // 2

    def __contains__(self, node):
        try:
            return node in self._nodes
        except TypeError:
            return False

    def __len__(self):
        return len(self._nodes)

    def __iter__(self):
        return iter(self._nodes)


class DiGraph:
    """Directed graph supporting arbitrary hashable nodes and node/edge attributes."""

    def __init__(self, edges=None):
        self._nodes = {}
        self._adj = {}
        self._pred = {}
        if edges is not None:
            for item in edges:
                if len(item) == 2:
                    u, v = item
                    self.add_edge(u, v)
                elif len(item) == 3:
                    u, v, data = item
                    self.add_edge(u, v, **data)
                else:
                    raise ValueError(f"Edge tuple must have 2 or 3 elements, got {len(item)}")

    def is_directed(self):
        return True

    def add_node(self, node, **attrs):
        if node is None:
            raise ValueError("None cannot be a node")
        if node not in self._nodes:
            self._nodes[node] = dict(attrs)
            self._adj[node] = {}
            self._pred[node] = {}
        else:
            self._nodes[node].update(attrs)

    def add_edge(self, u, v, **attrs):
        if u is None or v is None:
            raise ValueError("None cannot be a node")
        if u not in self._nodes:
            self._nodes[u] = {}
            self._adj[u] = {}
            self._pred[u] = {}
        if v not in self._nodes:
            self._nodes[v] = {}
            self._adj[v] = {}
            self._pred[v] = {}
        if v in self._adj[u]:
            self._adj[u][v].update(attrs)
            self._pred[v][u].update(attrs)
        else:
            self._adj[u][v] = dict(attrs)
            self._pred[v][u] = dict(attrs)

    def remove_node(self, node):
        if node not in self._nodes:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        for succ in list(self._adj[node]):
            if succ != node:
                del self._pred[succ][node]
        for pred in list(self._pred[node]):
            if pred != node:
                del self._adj[pred][node]
        del self._adj[node]
        del self._pred[node]
        del self._nodes[node]

    def remove_edge(self, u, v):
        if u not in self._adj or v not in self._adj[u]:
            raise EdgeNotFound(f"Edge ({u!r}, {v!r}) is not in graph")
        del self._adj[u][v]
        del self._pred[v][u]

    def has_node(self, node):
        try:
            return node in self._nodes
        except TypeError:
            return False

    def has_edge(self, u, v):
        try:
            return u in self._adj and v in self._adj[u]
        except TypeError:
            return False

    def get_node_data(self, node):
        if node not in self._nodes:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        return dict(self._nodes[node])

    def get_edge_data(self, u, v, default=None):
        try:
            return dict(self._adj[u][v])
        except (KeyError, TypeError):
            return default

    def nodes(self, data=False):
        if data:
            return [(n, dict(d)) for n, d in self._nodes.items()]
        return list(self._nodes)

    def edges(self, data=False):
        result = []
        for u, nbrs in self._adj.items():
            for v, attr in nbrs.items():
                if data:
                    result.append((u, v, dict(attr)))
                else:
                    result.append((u, v))
        return result

    def neighbors(self, node):
        if node not in self._adj:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        return iter(self._adj[node])

    def successors(self, node):
        if node not in self._adj:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        return iter(self._adj[node])

    def predecessors(self, node):
        if node not in self._pred:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        return iter(self._pred[node])

    def in_degree(self, node=None):
        if node is None:
            return {n: len(preds) for n, preds in self._pred.items()}
        if node not in self._pred:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        return len(self._pred[node])

    def out_degree(self, node=None):
        if node is None:
            return {n: len(succs) for n, succs in self._adj.items()}
        if node not in self._adj:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        return len(self._adj[node])

    def degree(self, node=None):
        if node is None:
            return {n: len(self._pred[n]) + len(self._adj[n]) for n in self._nodes}
        if node not in self._nodes:
            raise NodeNotFound(f"Node {node!r} is not in graph")
        return len(self._pred[node]) + len(self._adj[node])

    def subgraph(self, nodes):
        keep = set()
        for n in nodes:
            if n in self._nodes:
                keep.add(n)
        sub = DiGraph()
        for n in self._nodes:
            if n in keep:
                sub.add_node(n, **self._nodes[n])
        for u in self._nodes:
            if u not in keep:
                continue
            for v, attr in self._adj[u].items():
                if v in keep:
                    sub.add_edge(u, v, **attr)
        return sub

    def reverse(self):
        rev = DiGraph()
        for n, attr in self._nodes.items():
            rev.add_node(n, **attr)
        for u, nbrs in self._adj.items():
            for v, attr in nbrs.items():
                rev.add_edge(v, u, **attr)
        return rev

    def copy(self):
        clone = DiGraph()
        for n, attr in self._nodes.items():
            clone.add_node(n, **attr)
        for u, nbrs in self._adj.items():
            for v, attr in nbrs.items():
                clone.add_edge(u, v, **attr)
        return clone

    def number_of_nodes(self):
        return len(self._nodes)

    def number_of_edges(self):
        total = 0
        for nbrs in self._adj.values():
            total += len(nbrs)
        return total

    def __contains__(self, node):
        try:
            return node in self._nodes
        except TypeError:
            return False

    def __len__(self):
        return len(self._nodes)

    def __iter__(self):
        return iter(self._nodes)

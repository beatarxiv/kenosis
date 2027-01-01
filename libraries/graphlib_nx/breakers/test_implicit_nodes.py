def test_only_explicit_nodes_get_labels(pkg):
    class LabeledGraph(pkg.Graph):
        def add_node(self, node, **attrs):
            pkg.Graph.add_node(self, node, explicit=True, **attrs)

    graph = LabeledGraph()
    graph.add_node(0)
    graph.add_edge(0, 1)
    assert graph.get_node_data(0) == {"explicit": True}
    assert graph.get_node_data(1) == {}

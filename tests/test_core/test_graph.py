"""Tests for CausalGraph."""

import numpy as np
import pytest

from pcda.core.graph import CausalGraph
from pcda.core.types import DecisionVariable


class TestCausalGraph:
    def test_create_graph(self, simple_variables):
        graph = CausalGraph(simple_variables)
        assert graph.n_nodes == 2
        assert graph.n_edges == 0

    def test_add_valid_edge(self, simple_variables):
        graph = CausalGraph(simple_variables)
        graph.add_edge(0, 1)
        assert graph.has_edge(0, 1)
        assert graph.n_edges == 1

    def test_layer_monotonicity_enforced(self, simple_variables):
        graph = CausalGraph(simple_variables)
        with pytest.raises(ValueError, match="Layer monotonicity violated"):
            graph.add_edge(1, 0)  # Backward edge

    def test_same_layer_rejected(self):
        vars = [
            DecisionVariable(name="a", layer=0, index=0),
            DecisionVariable(name="b", layer=0, index=1),
        ]
        graph = CausalGraph(vars)
        with pytest.raises(ValueError):
            graph.add_edge(0, 1)

    def test_parents(self, four_layer_graph):
        assert 0 in four_layer_graph.parents(1)
        assert 1 in four_layer_graph.parents(2)
        assert four_layer_graph.parents(0) == []

    def test_children(self, four_layer_graph):
        children_0 = four_layer_graph.children(0)
        assert 1 in children_0
        assert 2 in children_0

    def test_ancestors(self, four_layer_graph):
        anc = four_layer_graph.ancestors(3)
        assert 0 in anc
        assert 1 in anc
        assert 2 in anc

    def test_is_dag(self, four_layer_graph):
        assert four_layer_graph.is_dag()

    def test_topological_order(self, four_layer_graph):
        order = four_layer_graph.topological_order()
        # First element should be layer 0
        assert order[0] == 0

    def test_adjacency_matrix(self, simple_graph):
        adj = simple_graph.adjacency_matrix()
        assert adj.shape == (2, 2)
        assert adj[0, 1] == 1.0
        assert adj[1, 0] == 0.0

    def test_d_separated(self, four_layer_graph):
        # With node 1 conditioned on, 0 and 2 should be d-separated
        # (since the only path 0->2 also goes through 0->1->2, and 0->2 direct)
        # Actually 0->2 is a direct edge, so they're NOT d-separated
        assert not four_layer_graph.d_separated(0, 2, {1})

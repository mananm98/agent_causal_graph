"""Causal graph representation with layer-monotonicity enforcement."""

from __future__ import annotations

import numpy as np
import networkx as nx

from pcda.core.types import DecisionVariable


class CausalGraph:
    """Layer-structured directed acyclic graph for the T-ADP model.

    Wraps networkx.DiGraph and enforces that all edges go from lower-layer
    to higher-layer nodes (Layer Monotonicity assumption).
    """

    def __init__(self, variables: list[DecisionVariable]):
        self._graph = nx.DiGraph()
        self._variables = variables
        self._layer_map: dict[int, int] = {}  # node index -> layer

        for v in variables:
            self._graph.add_node(v.index, name=v.name, layer=v.layer)
            self._layer_map[v.index] = v.layer

    @property
    def variables(self) -> list[DecisionVariable]:
        return self._variables

    @property
    def n_nodes(self) -> int:
        return self._graph.number_of_nodes()

    @property
    def n_edges(self) -> int:
        return self._graph.number_of_edges()

    def add_edge(self, source: int, target: int, weight: float = 0.0) -> None:
        """Add a directed edge, enforcing layer monotonicity."""
        src_layer = self._layer_map[source]
        tgt_layer = self._layer_map[target]
        if src_layer >= tgt_layer:
            raise ValueError(
                f"Layer monotonicity violated: node {source} (layer {src_layer}) "
                f"-> node {target} (layer {tgt_layer}). "
                f"Edges must go from lower to higher layers."
            )
        self._graph.add_edge(source, target, weight=weight)

    def has_edge(self, source: int, target: int) -> bool:
        return self._graph.has_edge(source, target)

    def remove_edge(self, source: int, target: int) -> None:
        self._graph.remove_edge(source, target)

    def parents(self, node: int) -> list[int]:
        """Return parent indices Pa_G(D_k)."""
        return list(self._graph.predecessors(node))

    def children(self, node: int) -> list[int]:
        return list(self._graph.successors(node))

    def ancestors(self, node: int) -> set[int]:
        return nx.ancestors(self._graph, node)

    def descendants(self, node: int) -> set[int]:
        return nx.descendants(self._graph, node)

    def nodes_in_layer(self, layer: int) -> list[int]:
        return [v.index for v in self._variables if v.layer == layer]

    def is_dag(self) -> bool:
        return nx.is_directed_acyclic_graph(self._graph)

    def d_separated(self, x: int, y: int, z: set[int]) -> bool:
        """Check d-separation: X _||_ Y | Z in the graph."""
        try:
            # networkx < 3.3
            return nx.d_separated(self._graph, {x}, {y}, z)
        except AttributeError:
            # networkx >= 3.4: use is_d_separator to check if Z d-separates X and Y
            from networkx.algorithms.d_separation import is_d_separator
            return is_d_separator(self._graph, {x}, {y}, z)

    def adjacency_matrix(self) -> np.ndarray:
        """Return binary adjacency matrix (n_nodes x n_nodes), ordered by variable index."""
        nodes = sorted(self._graph.nodes())
        return nx.to_numpy_array(self._graph, nodelist=nodes, weight=None)

    def edges(self) -> list[tuple[int, int]]:
        return list(self._graph.edges())

    def topological_order(self) -> list[int]:
        return list(nx.topological_sort(self._graph))

    def to_networkx(self) -> nx.DiGraph:
        return self._graph.copy()

    def layer_of(self, node: int) -> int:
        return self._layer_map[node]

    def __repr__(self) -> str:
        return (
            f"CausalGraph(nodes={self.n_nodes}, edges={self.n_edges}, "
            f"layers={max(self._layer_map.values()) + 1 if self._layer_map else 0})"
        )

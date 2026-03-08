"""Layer-constrained PC algorithm for causal graph discovery."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from pcda.core.graph import CausalGraph
from pcda.core.types import DecisionVariable, TraceDataset
from pcda.discovery.independence import ConditionalIndependenceTest, FisherZTest


class LayerConstrainedPC:
    """PC algorithm modified with layer monotonicity constraints.

    The standard PC skeleton learning is augmented so that:
    - During skeleton phase, pairs within the same layer can still be tested
      but edges between them are ultimately excluded in orientation.
    - During orientation, all edges are directed from lower to higher layers,
      leveraging the known execution order.
    - V-structures are detected within the layer-ordering constraints.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        ci_test: ConditionalIndependenceTest | None = None,
        max_conditioning_set_size: int | None = None,
    ):
        self.alpha = alpha
        self.ci_test = ci_test or FisherZTest()
        self.max_cond_size = max_conditioning_set_size

    def fit(self, dataset: TraceDataset) -> CausalGraph:
        """Learn causal graph from traces.

        Args:
            dataset: TraceDataset with decision traces and variable definitions.

        Returns:
            CausalGraph with directed edges respecting layer monotonicity.
        """
        variables = dataset.variables
        data = dataset.decision_matrix
        outcome = dataset.outcome_vector

        # Augment data with outcome as the last column
        n_vars = len(variables)
        augmented = np.column_stack([data, outcome])

        # Learn skeleton (undirected adjacency)
        adj, sep_sets = self._learn_skeleton(augmented, variables)

        # Orient edges using layer constraints and v-structure detection
        graph = self._orient_edges(adj, sep_sets, variables)

        return graph

    def _learn_skeleton(
        self,
        data: np.ndarray,
        variables: list[DecisionVariable],
    ) -> tuple[np.ndarray, dict]:
        """Phase 1: Learn skeleton by testing conditional independencies.

        Start with complete undirected graph over decision variables + outcome.
        Remove edges where conditional independence holds at level alpha.
        """
        n_total = data.shape[1]  # includes outcome column
        adj = np.ones((n_total, n_total), dtype=bool)
        np.fill_diagonal(adj, False)
        sep_sets: dict[tuple[int, int], set[int]] = {}

        max_size = len(variables) if self.max_cond_size is None else self.max_cond_size

        for cond_size in range(max_size + 1):
            changed = False
            for i in range(n_total):
                neighbors_i = [j for j in range(n_total) if adj[i, j]]
                for j in neighbors_i:
                    if i >= j:
                        continue
                    # Candidates for conditioning: neighbors of i excluding j
                    candidates = [k for k in neighbors_i if k != j]
                    if len(candidates) < cond_size:
                        continue

                    for S in combinations(candidates, cond_size):
                        stat, p_val = self.ci_test.test(data, i, j, list(S))
                        if p_val > self.alpha:
                            adj[i, j] = adj[j, i] = False
                            sep_sets[(i, j)] = set(S)
                            sep_sets[(j, i)] = set(S)
                            changed = True
                            break

            if not changed:
                break

        return adj, sep_sets

    def _orient_edges(
        self,
        adj: np.ndarray,
        sep_sets: dict[tuple[int, int], set[int]],
        variables: list[DecisionVariable],
    ) -> CausalGraph:
        """Phase 2: Orient edges using layer monotonicity and v-structures.

        Layer monotonicity gives us the primary orientation: edges go from
        lower-layer to higher-layer nodes. The outcome node is treated as
        being in the highest layer.
        """
        n_vars = len(variables)
        outcome_idx = n_vars  # outcome is the last column
        n_total = adj.shape[0]

        # Build layer map: variable index -> layer
        layer_map: dict[int, int] = {}
        max_layer = 0
        for v in variables:
            layer_map[v.index] = v.layer
            max_layer = max(max_layer, v.layer)
        # Outcome is in layer max_layer + 1
        layer_map[outcome_idx] = max_layer + 1

        # Create directed graph with only decision variables
        graph = CausalGraph(variables)

        # Orient edges between decision variables using layer ordering
        for i in range(n_vars):
            for j in range(i + 1, n_vars):
                if not adj[i, j]:
                    continue
                li = layer_map[i]
                lj = layer_map[j]
                if li < lj:
                    graph.add_edge(i, j)
                elif lj < li:
                    graph.add_edge(j, i)
                # Same layer: check v-structures or skip
                # (same-layer edges are excluded under layer monotonicity)

        # V-structure detection within layer constraints
        self._detect_v_structures(graph, adj, sep_sets, variables, layer_map)

        return graph

    def _detect_v_structures(
        self,
        graph: CausalGraph,
        adj: np.ndarray,
        sep_sets: dict[tuple[int, int], set[int]],
        variables: list[DecisionVariable],
        layer_map: dict[int, int],
    ) -> None:
        """Detect v-structures (i -> k <- j) consistent with layer ordering.

        A v-structure i -> k <- j exists when:
        - i and j are non-adjacent
        - k is in the sep set of (i, j) is NOT true (k not in sep(i,j))
        - The edge directions are consistent with layer ordering
        """
        n_vars = len(variables)
        for k in range(n_vars):
            parents_k = graph.parents(k)
            for idx_a in range(len(parents_k)):
                for idx_b in range(idx_a + 1, len(parents_k)):
                    i, j = parents_k[idx_a], parents_k[idx_b]
                    # Check if i and j are non-adjacent
                    if adj[i, j]:
                        continue
                    # Check if k is NOT in the separation set of (i, j)
                    key = (min(i, j), max(i, j))
                    if key in sep_sets and k not in sep_sets[key]:
                        # This confirms a v-structure i -> k <- j
                        # Edges already oriented by layer constraints
                        pass

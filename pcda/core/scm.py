"""Temporal Agent Decision Process (T-ADP) structural causal model."""

from __future__ import annotations

from pcda.core.graph import CausalGraph
from pcda.core.types import DecisionVariable, TraceDataset


class TemporalAgentDecisionProcess:
    """T-ADP: (D, U, F, P(U))

    Structural causal model for agent decision traces.
    - D = observable decision variables organized in L layers.
    - U = latent variables (one per decision, representing LLM internal state).
    - F = structural equations D_k = f_k(Pa(D_k), U_k).
    - P(U) = joint distribution over latent variables.
    """

    def __init__(
        self,
        variables: list[DecisionVariable],
        graph: CausalGraph,
    ):
        self.variables = variables
        self.graph = graph
        self.n_decisions = len(variables)
        self.n_layers = max(v.layer for v in variables) + 1 if variables else 0

    @classmethod
    def from_architecture(
        cls,
        layer_names: list[str],
        graph_edges: list[tuple[int, int]] | None = None,
    ) -> TemporalAgentDecisionProcess:
        """Create a T-ADP from an agent architecture specification.

        Args:
            layer_names: List of decision names, one per layer.
                E.g. ["routing", "tool_selection", "parameterization", "synthesis"]
            graph_edges: Optional list of directed edges. If None, creates
                a sequential chain: 0->1->2->...

        Returns:
            TemporalAgentDecisionProcess instance.
        """
        variables = [
            DecisionVariable(name=name, layer=i, index=i)
            for i, name in enumerate(layer_names)
        ]
        graph = CausalGraph(variables)

        if graph_edges is None:
            # Default: sequential chain
            for i in range(len(variables) - 1):
                graph.add_edge(i, i + 1)
        else:
            for src, tgt in graph_edges:
                graph.add_edge(src, tgt)

        return cls(variables=variables, graph=graph)

    def get_layer_variables(self, layer: int) -> list[DecisionVariable]:
        """Return variables in a given layer."""
        return [v for v in self.variables if v.layer == layer]

    def get_adjustment_set(self, target: int) -> list[int]:
        """Return the backdoor adjustment set S_k = Pa_G(D_k)."""
        return self.graph.parents(target)

    def describe(self) -> str:
        """Human-readable description of the T-ADP."""
        lines = [f"T-ADP: {self.n_decisions} decisions, {self.n_layers} layers"]
        for layer in range(self.n_layers):
            layer_vars = self.get_layer_variables(layer)
            names = ", ".join(v.name for v in layer_vars)
            lines.append(f"  Layer {layer}: {names}")
        lines.append(f"  Edges: {self.graph.edges()}")
        return "\n".join(lines)

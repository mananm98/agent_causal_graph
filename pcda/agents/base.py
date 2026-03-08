"""Base agent architecture configuration."""

from __future__ import annotations

from dataclasses import dataclass, field

from pcda.core.scm import TemporalAgentDecisionProcess
from pcda.synthetic.generator import GeneratorConfig


@dataclass
class AgentArchitecture:
    """Configuration for an agent architecture.

    Attributes:
        name: Human-readable name.
        layer_names: Names of each decision layer.
        description: Description of the architecture.
        default_generator_config: Default config for synthetic trace generation.
    """

    name: str
    layer_names: list[str]
    description: str = ""
    graph_edges: list[tuple[int, int]] | None = None
    default_generator_config: GeneratorConfig = field(default_factory=GeneratorConfig)

    @property
    def n_layers(self) -> int:
        return len(self.layer_names)

    @property
    def n_decisions(self) -> int:
        return len(self.layer_names)

    def create_tadp(self) -> TemporalAgentDecisionProcess:
        """Create a T-ADP model from this architecture."""
        return TemporalAgentDecisionProcess.from_architecture(
            layer_names=self.layer_names,
            graph_edges=self.graph_edges,
        )

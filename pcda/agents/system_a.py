"""System A: Production enterprise agent (L=4, |D|=4)."""

from pcda.agents.base import AgentArchitecture
from pcda.synthetic.generator import GeneratorConfig

SYSTEM_A = AgentArchitecture(
    name="System A: Production Enterprise Agent",
    layer_names=["routing", "tool_selection", "parameterization", "synthesis"],
    description=(
        "A deployed four-layer agent built on a directed-graph execution "
        "framework. Layer 1 routes to 4 domain subgraphs; Layer 2 selects "
        "from 12 API tools; Layer 3 extracts structured parameters; Layer 4 "
        "synthesizes responses. Each layer invokes GPT-4o with layer-specific "
        "prompts and full conversation history."
    ),
    graph_edges=[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
    default_generator_config=GeneratorConfig(
        n_layers=4,
        n_traces=2847,
        error_rate=0.12,
        propagation_strength=0.5,
        confounding_strength=0.0,
        error_layer=1,  # Tool selection as primary error source
        seed=42,
    ),
)

"""System C: Multi-tool research agent (L=6, |D|=6)."""

from pcda.agents.base import AgentArchitecture
from pcda.synthetic.generator import GeneratorConfig

SYSTEM_C = AgentArchitecture(
    name="System C: Multi-tool Research Agent",
    layer_names=[
        "query_decomposition",
        "source_selection",
        "retrieval",
        "extraction",
        "synthesis",
        "citation",
    ],
    description=(
        "A six-layer agent: query decomposition -> source selection "
        "(web, arxiv, internal) -> retrieval -> extraction -> synthesis -> "
        "citation. Custom orchestration with GPT-4o; 800 traces across "
        "10 research domains."
    ),
    graph_edges=[
        (0, 1), (0, 2), (0, 3),
        (1, 2), (1, 3), (1, 4),
        (2, 3), (2, 4),
        (3, 4), (3, 5),
        (4, 5),
    ],
    default_generator_config=GeneratorConfig(
        n_layers=6,
        n_traces=800,
        error_rate=0.10,
        propagation_strength=0.45,
        confounding_strength=0.15,  # Deeper pipeline has more confounding
        error_layer=1,  # Source selection as primary error source
        seed=44,
    ),
)

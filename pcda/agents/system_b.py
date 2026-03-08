"""System B: LangChain ReAct agent (L=3, |D|=3)."""

from pcda.agents.base import AgentArchitecture
from pcda.synthetic.generator import GeneratorConfig

SYSTEM_B = AgentArchitecture(
    name="System B: LangChain ReAct Agent",
    layer_names=["reasoning", "action_selection", "output_parsing"],
    description=(
        "A ReAct-style agent on HotpotQA-style multi-hop questions. "
        "Layers: reasoning -> action selection (search, lookup, finish) -> "
        "output parsing. 1,200 traces across 8 question categories "
        "(150 per category); all errors are naturally occurring."
    ),
    graph_edges=[(0, 1), (0, 2), (1, 2)],
    default_generator_config=GeneratorConfig(
        n_layers=3,
        n_traces=1200,
        error_rate=0.15,
        propagation_strength=0.4,
        confounding_strength=0.0,
        error_layer=0,  # Reasoning as primary error source
        seed=43,
    ),
)

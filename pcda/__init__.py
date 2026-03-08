"""P-CDA: Probabilistic Causal Decomposition Analysis for AI Agent Failure Diagnosis."""

__version__ = "0.1.0"

from pcda.core.types import DecisionVariable, TraceRecord, TraceDataset, AttributionResult
from pcda.core.graph import CausalGraph
from pcda.algorithm import PCDA

__all__ = [
    "PCDA",
    "DecisionVariable",
    "TraceRecord",
    "TraceDataset",
    "AttributionResult",
    "CausalGraph",
]

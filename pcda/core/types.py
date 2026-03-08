"""Foundation data types for P-CDA."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from pcda.core.graph import CausalGraph


class DecisionType(Enum):
    BINARY = auto()
    CATEGORICAL = auto()
    CONTINUOUS = auto()


@dataclass(frozen=True)
class DecisionVariable:
    """A single observable decision node in the T-ADP.

    Attributes:
        name: Human-readable name (e.g. "routing", "tool_selection").
        layer: Layer index (0-based).
        index: Global index k in D_0, ..., D_{M-1}.
        dtype: Variable type.
    """

    name: str
    layer: int
    index: int
    dtype: DecisionType = DecisionType.BINARY


@dataclass
class TraceRecord:
    """A single execution trace: decision vector + binary outcome."""

    decisions: np.ndarray  # shape (M,)
    outcome: int  # 1 = success, 0 = failure
    metadata: dict = field(default_factory=dict)


@dataclass
class TraceDataset:
    """Collection of execution traces with schema information."""

    traces: list[TraceRecord]
    variables: list[DecisionVariable]

    @property
    def decision_matrix(self) -> np.ndarray:
        """Shape (T, M) matrix of all decision values."""
        return np.array([t.decisions for t in self.traces])

    @property
    def outcome_vector(self) -> np.ndarray:
        """Shape (T,) vector of outcomes."""
        return np.array([t.outcome for t in self.traces])

    @property
    def n_traces(self) -> int:
        return len(self.traces)

    @property
    def n_decisions(self) -> int:
        return len(self.variables)

    @property
    def n_layers(self) -> int:
        if not self.variables:
            return 0
        return max(v.layer for v in self.variables) + 1

    def subsample(self, indices: np.ndarray) -> TraceDataset:
        """Return a new dataset with only the specified trace indices."""
        return TraceDataset(
            traces=[self.traces[i] for i in indices],
            variables=self.variables,
        )

    def failure_traces(self) -> TraceDataset:
        """Return subset containing only failure traces (outcome=0)."""
        indices = np.where(self.outcome_vector == 0)[0]
        return self.subsample(indices)

    def success_traces(self) -> TraceDataset:
        """Return subset containing only success traces (outcome=1)."""
        indices = np.where(self.outcome_vector == 1)[0]
        return self.subsample(indices)


@dataclass
class AttributionResult:
    """Output of the P-CDA algorithm."""

    attribution_vector: np.ndarray  # normalized a_k scores, shape (M,)
    causal_graph: Optional[CausalGraph]  # learned graph G_hat
    confidence_intervals: np.ndarray  # shape (M, 2) -- [lower, upper] per variable
    raw_effects: np.ndarray  # un-normalized beta_k estimates, shape (M,)
    iv_flags: np.ndarray  # boolean array: which variables used IV estimation
    cas_scores: Optional[np.ndarray] = None
    cc_scores: Optional[np.ndarray] = None
    if_scores: Optional[np.ndarray] = None
    variables: Optional[list[DecisionVariable]] = None

    def top_k(self, k: int = 1) -> list[int]:
        """Return indices of top-k attributed variables."""
        return list(np.argsort(self.attribution_vector)[::-1][:k])

    def root_cause(self) -> int:
        """Return the index of the most attributed variable."""
        return int(np.argmax(self.attribution_vector))

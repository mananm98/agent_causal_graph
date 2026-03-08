"""Layer accuracy baseline: per-layer accuracy without causal adjustment."""

from __future__ import annotations

import numpy as np

from pcda.core.types import TraceDataset


class LayerAccuracyBaseline:
    """Baseline: attribute failures based on per-layer error rates.

    Assigns higher attribution to layers with lower accuracy among
    failing traces (no causal adjustment).
    """

    def fit(self, dataset: TraceDataset) -> np.ndarray:
        """Compute layer-accuracy-based attribution.

        Returns:
            Normalized attribution vector of shape (M,).
        """
        data = dataset.decision_matrix
        outcome = dataset.outcome_vector
        M = dataset.n_decisions

        failure_mask = outcome == 0
        if failure_mask.sum() == 0:
            return np.ones(M) / M

        failing_data = data[failure_mask]

        # Error rate per layer among failures
        error_rates = 1.0 - failing_data.mean(axis=0)

        # Attribution proportional to error rate
        attributions = error_rates.copy()
        total = attributions.sum()
        if total > 0:
            attributions /= total

        return attributions

"""Correlation baseline: Pearson r between decision error and task failure."""

from __future__ import annotations

import numpy as np
from scipy import stats

from pcda.core.types import TraceDataset


class CorrelationBaseline:
    """Baseline: Pearson r between each decision's error indicator and failure.

    No causal adjustment -- just marginal correlation.
    """

    def fit(self, dataset: TraceDataset) -> np.ndarray:
        """Compute correlation-based attribution.

        Returns:
            Normalized attribution vector of shape (M,).
        """
        data = dataset.decision_matrix
        outcome = dataset.outcome_vector
        failure = 1 - outcome  # 1 = failure
        M = dataset.n_decisions

        attributions = np.zeros(M)
        for k in range(M):
            error_k = 1 - data[:, k]  # 1 = error at layer k
            if np.std(error_k) < 1e-10 or np.std(failure) < 1e-10:
                continue
            r, _ = stats.pearsonr(error_k, failure)
            attributions[k] = abs(r)

        total = attributions.sum()
        if total > 0:
            attributions /= total

        return attributions

"""Interventional Fragility (IF) metric."""

from __future__ import annotations

import numpy as np

from pcda.core.types import TraceDataset


class InterventionalFragility:
    """IF(D_k) = max_delta |P(Y=1 | do(D_k = d_k + delta)) - P(Y=1)|

    Measures the maximum change in success probability achievable
    by a small perturbation delta to decision D_k.

    High IF = fragile (near decision boundary, small changes cause large swings).
    Low IF = robust.
    """

    def compute(
        self,
        dataset: TraceDataset,
        variable: int,
        causal_effect: float,
        epsilon: float | None = None,
        n_grid: int = 50,
    ) -> float:
        """Estimate IF for a single variable.

        Uses linear approximation:
            P(Y=1 | do(D_k = d_k + delta)) ≈ P(Y=1) + beta_k * delta

        Args:
            dataset: TraceDataset.
            variable: Index k of the decision variable.
            causal_effect: Estimated beta_k.
            epsilon: Perturbation radius. If None, uses 2 * std(D_k).
            n_grid: Number of grid points for delta search.

        Returns:
            IF score (non-negative).
        """
        data = dataset.decision_matrix
        baseline_success = dataset.outcome_vector.mean()

        if epsilon is None:
            epsilon = 2.0 * np.std(data[:, variable])
            if epsilon < 1e-6:
                epsilon = 1.0

        delta_grid = np.linspace(-epsilon, epsilon, n_grid)
        max_fragility = 0.0

        for delta in delta_grid:
            # Linear approximation of interventional probability
            intervened = baseline_success + causal_effect * delta
            intervened = np.clip(intervened, 0.0, 1.0)
            fragility = abs(intervened - baseline_success)
            max_fragility = max(max_fragility, fragility)

        return max_fragility

    def compute_all(
        self,
        dataset: TraceDataset,
        causal_effects: np.ndarray,
        epsilon: float | None = None,
        n_grid: int = 50,
    ) -> np.ndarray:
        """Compute IF for all decision variables.

        Args:
            dataset: TraceDataset.
            causal_effects: Shape (M,) array of beta_k estimates.
            epsilon: Perturbation radius (shared, or None for auto).
            n_grid: Number of grid points.

        Returns:
            Shape (M,) array of IF scores.
        """
        M = dataset.n_decisions
        if_scores = np.zeros(M)

        for k in range(M):
            if_scores[k] = self.compute(
                dataset, k, causal_effects[k], epsilon=epsilon, n_grid=n_grid
            )

        return if_scores

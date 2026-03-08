"""LIME-Trace baseline: LIME applied to decision vector with binary outcome."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from pcda.core.types import TraceDataset


class LIMETraceBaseline:
    """LIME applied to the decision error vector.

    Generates local perturbations around each failing trace and fits
    a weighted local linear model to explain the failure.
    """

    def __init__(
        self,
        n_perturbations: int = 500,
        kernel_width: float = 0.75,
        seed: int | None = None,
    ):
        self.n_perturbations = n_perturbations
        self.kernel_width = kernel_width
        self.rng = np.random.default_rng(seed)

    def fit(self, dataset: TraceDataset) -> np.ndarray:
        """Compute LIME-based attribution averaged across failure traces.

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
        all_importances = np.zeros(M)

        for t in range(failing_data.shape[0]):
            instance = failing_data[t]
            importances = self._explain_instance(instance, data, outcome, M)
            all_importances += importances

        # Average and normalize
        all_importances /= failing_data.shape[0]
        all_importances = np.abs(all_importances)
        total = all_importances.sum()
        if total > 0:
            all_importances /= total

        return all_importances

    def _explain_instance(
        self,
        instance: np.ndarray,
        data: np.ndarray,
        outcome: np.ndarray,
        M: int,
    ) -> np.ndarray:
        """Generate LIME explanation for one instance."""
        # Generate perturbations around the instance
        perturbations = np.tile(instance, (self.n_perturbations, 1))
        for i in range(self.n_perturbations):
            # Randomly flip some decisions
            n_flip = self.rng.integers(1, max(2, M))
            flip_idx = self.rng.choice(M, size=n_flip, replace=False)
            perturbations[i, flip_idx] = 1.0 - perturbations[i, flip_idx]

        # Predict outcomes for perturbations using a simple model
        # (nearest-neighbor-style: find closest real traces)
        perturbed_outcomes = np.zeros(self.n_perturbations)
        for i in range(self.n_perturbations):
            distances = np.sum((data - perturbations[i]) ** 2, axis=1)
            nearest = np.argsort(distances)[:5]
            perturbed_outcomes[i] = 1 - outcome[nearest].mean()  # Failure prob

        # Kernel weights (exponential kernel)
        distances = np.sum((perturbations - instance) ** 2, axis=1)
        weights = np.exp(-distances / (self.kernel_width ** 2))

        # Fit weighted linear model
        model = Ridge(alpha=1.0)
        model.fit(perturbations, perturbed_outcomes, sample_weight=weights)

        return model.coef_

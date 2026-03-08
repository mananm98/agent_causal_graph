"""Bootstrap confidence intervals for attribution scores."""

from __future__ import annotations

from typing import Callable

import numpy as np

from pcda.core.types import TraceDataset


class BootstrapCI:
    """Bootstrap confidence intervals for P-CDA attribution scores.

    Procedure:
    1. Resample T traces with replacement B times.
    2. Run the estimator on each bootstrap sample.
    3. Compute percentile CIs from the distribution.
    """

    def __init__(self, n_bootstrap: int = 1000, seed: int | None = None):
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.default_rng(seed)

    def compute(
        self,
        dataset: TraceDataset,
        estimator_fn: Callable[[TraceDataset], np.ndarray],
        alpha: float = 0.05,
    ) -> np.ndarray:
        """Compute bootstrap confidence intervals.

        Args:
            dataset: The trace dataset.
            estimator_fn: Function that takes a TraceDataset and returns
                an attribution vector of shape (M,).
            alpha: Significance level (default 0.05 for 95% CIs).

        Returns:
            Shape (M, 2) array with [lower, upper] bounds per variable.
        """
        n = dataset.n_traces
        m = dataset.n_decisions
        bootstrap_attributions = np.zeros((self.n_bootstrap, m))

        for b in range(self.n_bootstrap):
            indices = self.rng.choice(n, size=n, replace=True)
            resampled = dataset.subsample(indices)
            try:
                bootstrap_attributions[b] = estimator_fn(resampled)
            except Exception:
                # If a bootstrap sample fails (e.g., singular matrix),
                # use NaN and exclude later
                bootstrap_attributions[b] = np.nan

        # Remove failed bootstrap samples
        valid = ~np.any(np.isnan(bootstrap_attributions), axis=1)
        if valid.sum() < 10:
            # Not enough valid samples; return wide CIs
            return np.column_stack([np.zeros(m), np.ones(m)])

        valid_samples = bootstrap_attributions[valid]

        lower = np.percentile(valid_samples, 100 * alpha / 2, axis=0)
        upper = np.percentile(valid_samples, 100 * (1 - alpha / 2), axis=0)

        return np.column_stack([lower, upper])

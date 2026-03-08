"""Latent confounding models for synthetic trace generation."""

from __future__ import annotations

import numpy as np


class LatentConfounderModel:
    """Models latent variables U = {U_1, ..., U_M}.

    Under Latent Mediation: U_k affects only D_k (diagonal covariance).
    With confounding_strength > 0: introduces off-diagonal correlations,
    violating Latent Mediation (used to test IV estimation).
    """

    def __init__(
        self,
        n_decisions: int,
        strength: float = 0.0,
        seed: int | None = None,
    ):
        self.n_decisions = n_decisions
        self.strength = strength
        self.rng = np.random.default_rng(seed)

        # Build covariance matrix
        self.cov = np.eye(n_decisions)
        if strength > 0:
            for i in range(n_decisions):
                for j in range(i + 1, n_decisions):
                    cov_ij = strength * self.rng.uniform(0.2, 0.8)
                    self.cov[i, j] = cov_ij
                    self.cov[j, i] = cov_ij

    def sample(self) -> np.ndarray:
        """Sample U ~ N(0, Sigma). Returns shape (n_decisions,)."""
        return self.rng.multivariate_normal(
            np.zeros(self.n_decisions), self.cov
        )

    def sample_batch(self, n: int) -> np.ndarray:
        """Sample n latent vectors. Returns shape (n, n_decisions)."""
        return self.rng.multivariate_normal(
            np.zeros(self.n_decisions), self.cov, size=n
        )

    def confounding_pairs(self) -> list[tuple[int, int]]:
        """Return pairs (i, j) where U_i and U_j are correlated."""
        pairs = []
        for i in range(self.n_decisions):
            for j in range(i + 1, self.n_decisions):
                if abs(self.cov[i, j]) > 0.01:
                    pairs.append((i, j))
        return pairs

    @property
    def has_confounding(self) -> bool:
        return self.strength > 0

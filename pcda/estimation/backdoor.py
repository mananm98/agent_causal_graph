"""Backdoor adjustment estimator for causal effect estimation."""

from __future__ import annotations

import numpy as np

from pcda.core.types import TraceDataset


class BackdoorAdjustment:
    """Backdoor adjustment via OLS regression.

    Given adjustment set S_k = Pa_G(D_k), estimates the causal effect
    of D_k on Y by regressing Y on D_k and S_k:

        Y ~ beta_k * D_k + gamma * S_k + intercept

    The coefficient beta_k is the causal effect estimate.
    """

    def estimate(
        self,
        data: np.ndarray,
        outcome: np.ndarray,
        target_var: int,
        adjustment_set: list[int],
    ) -> float:
        """Estimate causal effect of D_{target_var} on Y.

        Args:
            data: (T, M) decision matrix.
            outcome: (T,) outcome vector.
            target_var: Index k of the decision variable.
            adjustment_set: Indices of Pa_G(D_k).

        Returns:
            Estimated causal effect beta_k.
        """
        # Build design matrix: [D_k, S_k1, ..., intercept]
        cols = [data[:, target_var]]
        for s in adjustment_set:
            cols.append(data[:, s])
        cols.append(np.ones(len(outcome)))
        X = np.column_stack(cols)

        # OLS: beta = (X'X)^{-1} X'Y
        beta, residuals, rank, sv = np.linalg.lstsq(X, outcome, rcond=None)
        return float(beta[0])

    def estimate_all(
        self,
        dataset: TraceDataset,
        adjustment_sets: dict[int, list[int]],
    ) -> np.ndarray:
        """Estimate causal effects for all decision variables.

        Args:
            dataset: TraceDataset.
            adjustment_sets: Mapping from variable index to its adjustment set.

        Returns:
            Array of shape (M,) with beta_k estimates.
        """
        data = dataset.decision_matrix
        outcome = dataset.outcome_vector
        M = dataset.n_decisions
        betas = np.zeros(M)

        for k in range(M):
            adj_set = adjustment_sets.get(k, [])
            betas[k] = self.estimate(data, outcome, k, adj_set)

        return betas

    @staticmethod
    def conditional_variance(
        data: np.ndarray,
        target_var: int,
        conditioning_set: list[int],
    ) -> float:
        """Compute Var(D_k | S_k) as residual variance from regressing D_k on S_k.

        Args:
            data: (T, M) decision matrix.
            target_var: Index k.
            conditioning_set: Indices of conditioning variables.

        Returns:
            Conditional variance estimate.
        """
        y = data[:, target_var]

        if len(conditioning_set) == 0:
            return float(np.var(y))

        X = data[:, conditioning_set]
        X_aug = np.column_stack([X, np.ones(X.shape[0])])
        beta = np.linalg.lstsq(X_aug, y, rcond=None)[0]
        residuals = y - X_aug @ beta
        return float(np.var(residuals))

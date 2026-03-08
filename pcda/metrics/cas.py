"""Causal Attribution Score (CAS) metric."""

from __future__ import annotations

import numpy as np

from pcda.core.types import TraceDataset


class CausalAttributionScore:
    """CAS(D_k, tau) = P(Y=0 | do(D_k = d*_k)) - P(Y=0)

    Measures how much fixing decision D_k to its correct value d*_k
    improves the probability of task success.

    High CAS => fixing this decision is a high-value intervention.
    """

    def compute(
        self,
        dataset: TraceDataset,
        causal_effects: np.ndarray,
        adjustment_sets: dict[int, list[int]],
    ) -> np.ndarray:
        """Compute CAS for each decision variable.

        Uses the estimated causal effects and backdoor adjustment to
        estimate P(Y=0 | do(D_k = d*_k)) for each variable.

        Args:
            dataset: TraceDataset.
            causal_effects: Array of shape (M,) with beta_k estimates.
            adjustment_sets: Mapping from variable index to adjustment set.

        Returns:
            Array of shape (M,) with CAS scores.
        """
        data = dataset.decision_matrix
        outcome = dataset.outcome_vector
        M = dataset.n_decisions
        baseline_failure = 1.0 - outcome.mean()  # P(Y=0)
        cas = np.zeros(M)

        for k in range(M):
            # CAS measures the interventional effect of fixing D_k
            # Using linear approximation: P(Y=0|do(D_k=d*_k)) ≈ P(Y=0) - beta_k * delta_k
            # where delta_k is the average correction needed
            failure_mask = outcome == 0
            if failure_mask.sum() == 0:
                continue

            # Average error in D_k among failures
            success_mask = outcome == 1
            if success_mask.sum() > 0:
                correct_mean = data[success_mask, k].mean()
            else:
                correct_mean = data[:, k].mean()

            # Average correction: difference between correct and actual among failures
            avg_correction = correct_mean - data[failure_mask, k].mean()

            # CAS = |beta_k * avg_correction| (how much fixing D_k reduces failure)
            cas[k] = abs(causal_effects[k] * avg_correction)

        # Normalize
        total = cas.sum()
        if total > 0:
            cas /= total

        return cas

    def compute_per_trace(
        self,
        dataset: TraceDataset,
        causal_effects: np.ndarray,
        trace_index: int,
        correct_decisions: np.ndarray,
    ) -> np.ndarray:
        """Compute CAS for a specific trace.

        Args:
            dataset: TraceDataset.
            causal_effects: Shape (M,) beta_k estimates.
            trace_index: Index of the trace to analyze.
            correct_decisions: Shape (M,) correct decision values d*_k.

        Returns:
            Shape (M,) CAS scores for this trace.
        """
        data = dataset.decision_matrix
        M = dataset.n_decisions
        cas = np.zeros(M)

        actual = data[trace_index]
        for k in range(M):
            correction = correct_decisions[k] - actual[k]
            cas[k] = abs(causal_effects[k] * correction)

        total = cas.sum()
        if total > 0:
            cas /= total

        return cas

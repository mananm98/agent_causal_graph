"""Counterfactual Consistency (CC) metric."""

from __future__ import annotations

import numpy as np

from pcda.core.types import TraceDataset


class CounterfactualConsistency:
    """CC(tau) = P(Y^{d*_k} = Y^{d*'_k})

    Measures whether the agent produces the same outcome for
    semantically equivalent correct inputs d*_k and d*'_k.

    High CC = consistent agent (good).
    Low CC = brittle, sensitive to irrelevant input variations.

    The CC-Hallucination relationship (Proposition 3):
        P(H_tau) <= 1 - CC(tau)
    Low CC implies higher hallucination risk.
    """

    def compute(
        self,
        outcomes_variant_1: np.ndarray,
        outcomes_variant_2: np.ndarray,
    ) -> float:
        """Compute CC as fraction of traces where both variants agree.

        Args:
            outcomes_variant_1: (T,) outcomes under d*_k.
            outcomes_variant_2: (T,) outcomes under d*'_k (semantic equivalent).

        Returns:
            CC score in [0, 1].
        """
        return float(np.mean(outcomes_variant_1 == outcomes_variant_2))

    def compute_per_variable(
        self,
        variant_pairs: dict[int, tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        """Compute CC for each decision variable.

        Args:
            variant_pairs: Mapping from variable index k to
                (outcomes_variant_1, outcomes_variant_2) arrays.

        Returns:
            Array with CC scores indexed by variable.
        """
        if not variant_pairs:
            return np.array([])

        max_k = max(variant_pairs.keys()) + 1
        cc_scores = np.ones(max_k)  # Default 1.0 (perfectly consistent)

        for k, (v1, v2) in variant_pairs.items():
            cc_scores[k] = self.compute(v1, v2)

        return cc_scores

    def estimate_from_perturbations(
        self,
        dataset: TraceDataset,
        perturbed_outcomes: dict[int, np.ndarray],
    ) -> np.ndarray:
        """Estimate CC from prompt perturbation experiments.

        When exact semantic equivalents aren't available, we can estimate
        CC by comparing outcomes before and after small prompt perturbations.

        Args:
            dataset: Original trace dataset.
            perturbed_outcomes: Mapping from variable index to outcome vector
                under perturbed prompts for that variable.

        Returns:
            Array of CC estimates per variable.
        """
        M = dataset.n_decisions
        cc = np.ones(M)
        original = dataset.outcome_vector

        for k, perturbed in perturbed_outcomes.items():
            if k < M:
                cc[k] = float(np.mean(original == perturbed))

        return cc

    @staticmethod
    def hallucination_upper_bound(cc: float) -> float:
        """Compute upper bound on hallucination probability from CC.

        From Proposition 3: P(H_tau) <= 1 - CC(tau)

        Args:
            cc: Counterfactual consistency score.

        Returns:
            Upper bound on hallucination probability.
        """
        return 1.0 - cc

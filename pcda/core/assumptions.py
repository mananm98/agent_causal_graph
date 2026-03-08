"""Assumption verification for the T-ADP identifiability conditions."""

from __future__ import annotations

import numpy as np
from scipy import stats

from pcda.core.graph import CausalGraph
from pcda.core.types import TraceDataset


class AssumptionChecker:
    """Verify the three identifiability assumptions for P-CDA.

    1. Layer Monotonicity: parents of D_k reside in earlier layers.
    2. Latent Mediation: U_k affects only D_k (no cross-variable confounding).
    3. Faithfulness: CI in P corresponds to d-separation in G.
    """

    def __init__(self, graph: CausalGraph, dataset: TraceDataset):
        self.graph = graph
        self.dataset = dataset

    def check_layer_monotonicity(self) -> tuple[bool, list[str]]:
        """Verify all edges go from lower to higher layers.

        Returns:
            (passes, list_of_violation_descriptions)
        """
        violations = []
        for edge in self.graph.edges():
            src, tgt = edge
            src_layer = self.graph.layer_of(src)
            tgt_layer = self.graph.layer_of(tgt)
            if src_layer >= tgt_layer:
                violations.append(
                    f"D_{src} (layer {src_layer}) -> D_{tgt} (layer {tgt_layer})"
                )
        return len(violations) == 0, violations

    def check_latent_mediation(
        self, alpha: float = 0.05
    ) -> tuple[bool, list[int]]:
        """Test for evidence of latent mediation violation.

        Strategy: For each D_k, regress D_k on Pa(D_k) to get residuals.
        Then test whether these residuals correlate with other D_j (j != k).
        If they do, U_k may be affecting D_j, violating Latent Mediation.

        Returns:
            (passes, list_of_variable_indices_needing_IV)
        """
        data = self.dataset.decision_matrix
        M = self.dataset.n_decisions
        iv_needed = []

        for k in range(M):
            parents = self.graph.parents(k)
            # Compute residuals of D_k after conditioning on parents
            y_k = data[:, k]
            if len(parents) > 0:
                X = data[:, parents]
                X_aug = np.column_stack([X, np.ones(X.shape[0])])
                beta = np.linalg.lstsq(X_aug, y_k, rcond=None)[0]
                residuals_k = y_k - X_aug @ beta
            else:
                residuals_k = y_k - y_k.mean()

            # Test correlation of residuals with other variables
            for j in range(M):
                if j == k:
                    continue
                # Partial out Pa(D_k) from D_j as well
                y_j = data[:, j]
                if len(parents) > 0:
                    X_aug_j = np.column_stack([data[:, parents], np.ones(data.shape[0])])
                    beta_j = np.linalg.lstsq(X_aug_j, y_j, rcond=None)[0]
                    residuals_j = y_j - X_aug_j @ beta_j
                else:
                    residuals_j = y_j - y_j.mean()

                if np.std(residuals_k) < 1e-10 or np.std(residuals_j) < 1e-10:
                    continue

                r, p = stats.pearsonr(residuals_k, residuals_j)
                if p < alpha and abs(r) > 0.1:
                    iv_needed.append(k)
                    break

        return len(iv_needed) == 0, iv_needed

    def check_faithfulness(self, alpha: float = 0.05) -> tuple[bool, list[str]]:
        """Heuristic faithfulness check.

        Compare pairwise statistical associations with graph adjacencies.
        If variables are statistically associated but not adjacent in the graph
        (and not d-connected through other paths), faithfulness may be violated.

        Returns:
            (passes, list_of_potential_violations)
        """
        data = self.dataset.decision_matrix
        M = self.dataset.n_decisions
        violations = []

        for i in range(M):
            for j in range(i + 1, M):
                # Test marginal association
                if np.std(data[:, i]) < 1e-10 or np.std(data[:, j]) < 1e-10:
                    continue
                r, p = stats.pearsonr(data[:, i], data[:, j])

                is_adjacent = self.graph.has_edge(i, j) or self.graph.has_edge(j, i)
                is_associated = p < alpha

                if is_associated and not is_adjacent:
                    # Check if they could be d-connected through other paths
                    # If d-separated with empty conditioning set but correlated,
                    # this might be a faithfulness violation
                    if self.graph.d_separated(i, j, set()):
                        violations.append(
                            f"D_{i} and D_{j}: statistically associated "
                            f"(r={r:.3f}, p={p:.4f}) but d-separated in graph"
                        )

        return len(violations) == 0, violations

    def full_check(self, alpha: float = 0.05) -> dict:
        """Run all three assumption checks.

        Returns:
            Dictionary with results for each assumption.
        """
        mono_ok, mono_violations = self.check_layer_monotonicity()
        mediation_ok, iv_needed = self.check_latent_mediation(alpha)
        faith_ok, faith_violations = self.check_faithfulness(alpha)

        return {
            "layer_monotonicity": {
                "satisfied": mono_ok,
                "violations": mono_violations,
            },
            "latent_mediation": {
                "satisfied": mediation_ok,
                "iv_needed": iv_needed,
            },
            "faithfulness": {
                "satisfied": faith_ok,
                "violations": faith_violations,
            },
        }

"""P-CDA: Probabilistic Causal Decomposition Analysis (Algorithm 1)."""

from __future__ import annotations

import numpy as np

from pcda.core.assumptions import AssumptionChecker
from pcda.core.graph import CausalGraph
from pcda.core.types import AttributionResult, TraceDataset
from pcda.discovery.pc import LayerConstrainedPC
from pcda.estimation.backdoor import BackdoorAdjustment
from pcda.estimation.bootstrap import BootstrapCI
from pcda.estimation.iv import WaldEstimator
from pcda.metrics.cas import CausalAttributionScore
from pcda.metrics.cc import CounterfactualConsistency
from pcda.metrics.fragility import InterventionalFragility


class PCDA:
    """P-CDA: Probabilistic Causal Decomposition Analysis.

    Algorithm 1 from the paper:

    Input: Traces T = {(d^(i), y^(i))}, decisions D, level alpha
    1. Learn causal graph G_hat via layer-constrained PC on T
    2. For each D_k in D:
       - Identify adjustment set S_k = Pa_{G_hat}(D_k)
       - If IV needed: beta_k via Wald estimator
       - Else: beta_k via backdoor adjustment over S_k
    3. a_k = |beta_k| * Var(D_k | S_k)
    4. Normalize: a = a / ||a||_1
    5. Return a, G_hat, bootstrap CIs (B=1000)
    """

    def __init__(
        self,
        alpha: float = 0.05,
        n_bootstrap: int = 1000,
        seed: int | None = None,
        instruments: dict[int, np.ndarray] | None = None,
        compute_diagnostics: bool = True,
        max_conditioning_set_size: int | None = None,
    ):
        """
        Args:
            alpha: Significance level for CI tests and bootstrap CIs.
            n_bootstrap: Number of bootstrap samples for CIs.
            seed: Random seed for reproducibility.
            instruments: Mapping from variable index to binary instrument array.
                Required for IV estimation when latent mediation is violated.
            compute_diagnostics: Whether to compute CAS, CC, IF metrics.
            max_conditioning_set_size: Limit for PC algorithm conditioning sets.
        """
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.seed = seed
        self.instruments = instruments or {}
        self.compute_diagnostics = compute_diagnostics
        self.max_cond_size = max_conditioning_set_size

    def fit(self, dataset: TraceDataset) -> AttributionResult:
        """Run the full P-CDA algorithm.

        Args:
            dataset: TraceDataset with execution traces.

        Returns:
            AttributionResult with attribution vector, causal graph,
            confidence intervals, and optional diagnostic metrics.
        """
        # Step 1: Learn causal graph via layer-constrained PC
        pc = LayerConstrainedPC(
            alpha=self.alpha,
            max_conditioning_set_size=self.max_cond_size,
        )
        graph = pc.fit(dataset)

        # Check assumptions
        checker = AssumptionChecker(graph, dataset)
        mediation_ok, iv_needed = checker.check_latent_mediation(self.alpha)

        # Step 2: Estimate causal effects
        betas, iv_flags = self._estimate_effects(dataset, graph, iv_needed)

        # Step 3: Compute raw attribution a_k = |beta_k| * Var(D_k | S_k)
        attribution = self._compute_attribution(dataset, graph, betas)

        # Step 4: Bootstrap CIs
        ci = self._compute_bootstrap_ci(dataset)

        # Optional: compute diagnostic metrics
        cas_scores = None
        if_scores = None

        if self.compute_diagnostics:
            adjustment_sets = {k: graph.parents(k) for k in range(dataset.n_decisions)}
            cas = CausalAttributionScore()
            cas_scores = cas.compute(dataset, betas, adjustment_sets)

            fragility = InterventionalFragility()
            if_scores = fragility.compute_all(dataset, betas)

        return AttributionResult(
            attribution_vector=attribution,
            causal_graph=graph,
            confidence_intervals=ci,
            raw_effects=betas,
            iv_flags=iv_flags,
            cas_scores=cas_scores,
            if_scores=if_scores,
            variables=dataset.variables,
        )

    def _estimate_effects(
        self,
        dataset: TraceDataset,
        graph: CausalGraph,
        iv_needed: list[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Estimate causal effects for all variables.

        Uses backdoor adjustment by default, IV (Wald) when needed.
        """
        data = dataset.decision_matrix
        outcome = dataset.outcome_vector
        M = dataset.n_decisions

        betas = np.zeros(M)
        iv_flags = np.zeros(M, dtype=bool)

        backdoor = BackdoorAdjustment()
        wald = WaldEstimator()

        for k in range(M):
            adjustment_set = graph.parents(k)

            if k in iv_needed and k in self.instruments:
                # Use IV estimation
                try:
                    betas[k] = wald.estimate(data, outcome, k, self.instruments[k])
                    iv_flags[k] = True
                except ValueError:
                    # Weak instrument fallback: use backdoor
                    betas[k] = backdoor.estimate(data, outcome, k, adjustment_set)
            else:
                # Use backdoor adjustment
                betas[k] = backdoor.estimate(data, outcome, k, adjustment_set)

        return betas, iv_flags

    def _compute_attribution(
        self,
        dataset: TraceDataset,
        graph: CausalGraph,
        betas: np.ndarray,
    ) -> np.ndarray:
        """Compute normalized attribution: a_k = |beta_k| * Var(D_k | S_k)."""
        data = dataset.decision_matrix
        M = dataset.n_decisions

        attribution = np.zeros(M)
        for k in range(M):
            adjustment_set = graph.parents(k)
            cond_var = BackdoorAdjustment.conditional_variance(
                data, k, adjustment_set
            )
            attribution[k] = abs(betas[k]) * cond_var

        # L1 normalize
        total = np.sum(attribution)
        if total > 0:
            attribution /= total

        return attribution

    def _compute_bootstrap_ci(self, dataset: TraceDataset) -> np.ndarray:
        """Compute bootstrap confidence intervals for attribution."""
        if self.n_bootstrap <= 0:
            M = dataset.n_decisions
            return np.column_stack([np.zeros(M), np.ones(M)])

        bootstrap = BootstrapCI(
            n_bootstrap=self.n_bootstrap, seed=self.seed
        )

        def estimator_fn(ds: TraceDataset) -> np.ndarray:
            """Quick attribution estimate for bootstrap (skip full CI)."""
            pc = LayerConstrainedPC(
                alpha=self.alpha,
                max_conditioning_set_size=self.max_cond_size,
            )
            graph = pc.fit(ds)
            bd = BackdoorAdjustment()

            data = ds.decision_matrix
            outcome = ds.outcome_vector
            M = ds.n_decisions
            betas = np.zeros(M)
            for k in range(M):
                adj_set = graph.parents(k)
                betas[k] = bd.estimate(data, outcome, k, adj_set)

            attr = np.zeros(M)
            for k in range(M):
                adj_set = graph.parents(k)
                cond_var = BackdoorAdjustment.conditional_variance(
                    data, k, adj_set
                )
                attr[k] = abs(betas[k]) * cond_var

            total = np.sum(attr)
            if total > 0:
                attr /= total
            return attr

        return bootstrap.compute(dataset, estimator_fn, alpha=self.alpha)

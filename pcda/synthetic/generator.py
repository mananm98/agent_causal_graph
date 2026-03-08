"""Synthetic trace generator for P-CDA evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pcda.core.types import DecisionVariable, TraceDataset, TraceRecord
from pcda.synthetic.confounders import LatentConfounderModel


@dataclass
class GeneratorConfig:
    """Configuration for synthetic trace generation.

    Attributes:
        n_layers: Number of layers (L). Each layer has one decision variable.
        n_traces: Number of traces to generate (T).
        error_rate: Base probability of error at each layer.
        propagation_strength: How strongly errors propagate downstream (0-1).
        confounding_strength: Strength of latent confounding (0 = none).
        noise_std: Standard deviation of Gaussian noise added to decisions.
        error_layer: If set, inject errors primarily at this layer.
            If None, errors are distributed across all layers.
        seed: Random seed for reproducibility.
    """

    n_layers: int = 4
    n_traces: int = 1000
    error_rate: float = 0.15
    propagation_strength: float = 0.5
    confounding_strength: float = 0.0
    noise_std: float = 0.1
    error_layer: int | None = None
    seed: int = 42


class SyntheticTraceGenerator:
    """Generate synthetic execution traces from a known SCM.

    The generative model:
    1. For each layer k, D_k = f_k(Pa(D_k), U_k, noise)
    2. D_k = 1 (correct) or 0 (error)
    3. Errors propagate: if Pa(D_k) has errors, D_k is more likely to err
    4. Outcome Y = 1 (success) iff all decisions are correct
       (or with some tolerance for non-critical layers)
    """

    def __init__(self, config: GeneratorConfig | None = None):
        self.config = config or GeneratorConfig()
        self.rng = np.random.default_rng(self.config.seed)

    def generate(self) -> tuple[TraceDataset, np.ndarray]:
        """Generate synthetic traces.

        Returns:
            (dataset, ground_truth_attribution): The dataset and the true
            attribution vector (normalized) showing which layer is the
            actual root cause.
        """
        cfg = self.config
        L = cfg.n_layers

        # Create variables
        layer_names = [f"layer_{i}" for i in range(L)]
        variables = [
            DecisionVariable(name=layer_names[i], layer=i, index=i)
            for i in range(L)
        ]

        # Latent confounders
        confounder = LatentConfounderModel(
            L, strength=cfg.confounding_strength, seed=cfg.seed
        )
        latents = confounder.sample_batch(cfg.n_traces)

        # Generate decisions
        decisions = np.zeros((cfg.n_traces, L))
        for t in range(cfg.n_traces):
            for k in range(L):
                # Base error probability
                p_error = cfg.error_rate

                # Increased error at the designated error layer
                if cfg.error_layer is not None and k == cfg.error_layer:
                    p_error = min(cfg.error_rate * 3, 0.8)

                # Error propagation from upstream
                if k > 0:
                    upstream_errors = 1.0 - decisions[t, :k]
                    if upstream_errors.sum() > 0:
                        propagation = cfg.propagation_strength * upstream_errors.mean()
                        p_error = min(p_error + propagation, 0.95)

                # Latent confounder effect
                latent_effect = 0.1 * latents[t, k]
                p_error = np.clip(p_error + latent_effect, 0.01, 0.99)

                # Sample decision: 1 = correct, 0 = error
                decisions[t, k] = 1.0 if self.rng.random() > p_error else 0.0

        # Compute outcomes: success requires all (or most) decisions correct
        outcomes = np.zeros(cfg.n_traces, dtype=int)
        for t in range(cfg.n_traces):
            # Success if all decisions are correct
            # With noise: small probability of success even with errors
            all_correct = decisions[t].sum() == L
            if all_correct:
                outcomes[t] = 1
            else:
                # Small chance of success with minor errors
                error_count = L - decisions[t].sum()
                p_success = max(0, 0.1 * (1 - error_count / L))
                outcomes[t] = 1 if self.rng.random() < p_success else 0

        # Build traces
        traces = [
            TraceRecord(decisions=decisions[t], outcome=outcomes[t])
            for t in range(cfg.n_traces)
        ]
        dataset = TraceDataset(traces=traces, variables=variables)

        # Compute ground truth attribution
        ground_truth = self._compute_ground_truth(decisions, outcomes, cfg)

        return dataset, ground_truth

    def _compute_ground_truth(
        self,
        decisions: np.ndarray,
        outcomes: np.ndarray,
        cfg: GeneratorConfig,
    ) -> np.ndarray:
        """Compute ground-truth attribution based on the generating process.

        The true root cause is the earliest layer where an error occurs
        in failing traces.
        """
        L = cfg.n_layers
        attribution = np.zeros(L)

        failure_mask = outcomes == 0
        if failure_mask.sum() == 0:
            return attribution

        failing_decisions = decisions[failure_mask]

        for t in range(failing_decisions.shape[0]):
            # Find the first error layer (root cause)
            for k in range(L):
                if failing_decisions[t, k] == 0:
                    attribution[k] += 1
                    break

        total = attribution.sum()
        if total > 0:
            attribution /= total

        return attribution

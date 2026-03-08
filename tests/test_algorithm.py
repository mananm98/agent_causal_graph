"""End-to-end tests for the P-CDA algorithm."""

import numpy as np
import pytest

from pcda.algorithm import PCDA
from pcda.synthetic.generator import SyntheticTraceGenerator, GeneratorConfig


class TestPCDA:
    def test_basic_fit(self, small_dataset):
        """P-CDA should run without errors on a small dataset."""
        pcda = PCDA(alpha=0.05, n_bootstrap=0, seed=42)
        result = pcda.fit(small_dataset)

        assert result.attribution_vector.shape == (2,)
        assert abs(result.attribution_vector.sum() - 1.0) < 0.01
        assert result.causal_graph is not None
        assert result.raw_effects.shape == (2,)

    def test_root_cause_detection(self):
        """P-CDA should identify the correct root cause in synthetic data."""
        config = GeneratorConfig(
            n_layers=4, n_traces=1000, error_rate=0.12,
            propagation_strength=0.6, error_layer=1, seed=42,
        )
        gen = SyntheticTraceGenerator(config)
        dataset, ground_truth = gen.generate()

        pcda = PCDA(alpha=0.05, n_bootstrap=0, seed=42)
        result = pcda.fit(dataset)

        # The top-attributed variable should be among the top-2 ground truth
        top_estimated = result.top_k(2)
        top_true = list(np.argsort(ground_truth)[-2:])
        overlap = set(top_estimated) & set(top_true)
        assert len(overlap) > 0, (
            f"No overlap between estimated top-2 {top_estimated} "
            f"and true top-2 {top_true}"
        )

    def test_attribution_normalized(self, system_a_dataset):
        """Attribution vector should sum to 1."""
        dataset, _ = system_a_dataset
        pcda = PCDA(alpha=0.05, n_bootstrap=0, seed=42)
        result = pcda.fit(dataset)
        assert abs(result.attribution_vector.sum() - 1.0) < 0.01

    def test_with_bootstrap(self, small_dataset):
        """Test that bootstrap CIs are computed."""
        pcda = PCDA(alpha=0.05, n_bootstrap=10, seed=42)
        result = pcda.fit(small_dataset)
        assert result.confidence_intervals.shape == (2, 2)
        assert np.all(result.confidence_intervals[:, 0] <= result.confidence_intervals[:, 1])

    def test_diagnostic_metrics(self, small_dataset):
        """Test CAS and IF scores are computed."""
        pcda = PCDA(alpha=0.05, n_bootstrap=0, seed=42, compute_diagnostics=True)
        result = pcda.fit(small_dataset)
        assert result.cas_scores is not None
        assert result.if_scores is not None

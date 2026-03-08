"""Tests for CAS metric."""

import numpy as np
import pytest

from pcda.metrics.cas import CausalAttributionScore


class TestCAS:
    def test_normalized_output(self, small_dataset):
        causal_effects = np.array([0.5, 0.3])
        adj_sets = {0: [], 1: [0]}
        cas = CausalAttributionScore()
        scores = cas.compute(small_dataset, causal_effects, adj_sets)
        assert abs(scores.sum() - 1.0) < 0.01 or scores.sum() == 0

    def test_zero_effect_zero_cas(self, small_dataset):
        causal_effects = np.array([0.0, 0.0])
        adj_sets = {0: [], 1: [0]}
        cas = CausalAttributionScore()
        scores = cas.compute(small_dataset, causal_effects, adj_sets)
        assert np.allclose(scores, 0.0)

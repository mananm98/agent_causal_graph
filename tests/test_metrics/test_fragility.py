"""Tests for Interventional Fragility metric."""

import numpy as np
import pytest

from pcda.metrics.fragility import InterventionalFragility


class TestIF:
    def test_zero_effect_zero_fragility(self, small_dataset):
        frag = InterventionalFragility()
        score = frag.compute(small_dataset, variable=0, causal_effect=0.0)
        assert score == 0.0

    def test_large_effect_high_fragility(self, small_dataset):
        frag = InterventionalFragility()
        score = frag.compute(small_dataset, variable=0, causal_effect=2.0)
        assert score > 0.0

    def test_compute_all(self, small_dataset):
        effects = np.array([0.5, 0.3])
        frag = InterventionalFragility()
        scores = frag.compute_all(small_dataset, effects)
        assert scores.shape == (2,)
        assert np.all(scores >= 0)

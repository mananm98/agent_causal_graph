"""Tests for Counterfactual Consistency metric."""

import numpy as np
import pytest

from pcda.metrics.cc import CounterfactualConsistency


class TestCC:
    def test_perfect_consistency(self):
        v1 = np.array([1, 0, 1, 0, 1])
        v2 = np.array([1, 0, 1, 0, 1])
        cc = CounterfactualConsistency()
        assert cc.compute(v1, v2) == 1.0

    def test_no_consistency(self):
        v1 = np.array([1, 1, 1, 1])
        v2 = np.array([0, 0, 0, 0])
        cc = CounterfactualConsistency()
        assert cc.compute(v1, v2) == 0.0

    def test_hallucination_bound(self):
        cc_score = 0.85
        bound = CounterfactualConsistency.hallucination_upper_bound(cc_score)
        assert abs(bound - 0.15) < 1e-10

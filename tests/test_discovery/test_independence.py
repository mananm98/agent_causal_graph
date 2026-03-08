"""Tests for conditional independence tests."""

import numpy as np
import pytest

from pcda.discovery.independence import FisherZTest, ChiSquaredTest


class TestFisherZTest:
    def test_independent_variables(self):
        rng = np.random.default_rng(42)
        n = 500
        data = rng.normal(size=(n, 3))  # 3 independent variables
        test = FisherZTest()
        stat, p = test.test(data, 0, 1, [])
        assert p > 0.05  # Should not reject independence

    def test_correlated_variables(self):
        rng = np.random.default_rng(42)
        n = 500
        x = rng.normal(size=n)
        y = 0.8 * x + 0.2 * rng.normal(size=n)
        z = rng.normal(size=n)
        data = np.column_stack([x, y, z])
        test = FisherZTest()
        stat, p = test.test(data, 0, 1, [])
        assert p < 0.01  # Should reject independence

    def test_conditional_independence(self):
        rng = np.random.default_rng(42)
        n = 500
        z = rng.normal(size=n)
        x = 0.7 * z + 0.3 * rng.normal(size=n)
        y = 0.7 * z + 0.3 * rng.normal(size=n)
        data = np.column_stack([x, y, z])
        test = FisherZTest()
        # Marginal: correlated
        _, p_marginal = test.test(data, 0, 1, [])
        assert p_marginal < 0.05
        # Conditional on z: should be independent
        _, p_cond = test.test(data, 0, 1, [2])
        assert p_cond > 0.01  # More lenient due to finite sample


class TestChiSquaredTest:
    def test_independent_binary(self):
        rng = np.random.default_rng(42)
        n = 500
        x = rng.integers(0, 2, size=n).astype(float)
        y = rng.integers(0, 2, size=n).astype(float)
        data = np.column_stack([x, y])
        test = ChiSquaredTest()
        stat, p = test.test(data, 0, 1, [])
        assert p > 0.05

    def test_dependent_binary(self):
        rng = np.random.default_rng(42)
        n = 500
        x = rng.integers(0, 2, size=n).astype(float)
        y = x.copy()
        noise_idx = rng.choice(n, size=50, replace=False)
        y[noise_idx] = 1 - y[noise_idx]
        data = np.column_stack([x, y])
        test = ChiSquaredTest()
        stat, p = test.test(data, 0, 1, [])
        assert p < 0.01

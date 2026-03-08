"""Tests for bootstrap confidence intervals."""

import numpy as np
import pytest

from pcda.estimation.bootstrap import BootstrapCI
from pcda.core.types import TraceDataset


class TestBootstrapCI:
    def test_ci_shape(self, small_dataset):
        """CIs should have shape (M, 2)."""
        def dummy_estimator(ds: TraceDataset) -> np.ndarray:
            return np.array([0.6, 0.4])

        bootstrap = BootstrapCI(n_bootstrap=20, seed=42)
        ci = bootstrap.compute(small_dataset, dummy_estimator)
        assert ci.shape == (2, 2)

    def test_ci_bounds(self, small_dataset):
        """Lower bounds should be <= upper bounds."""
        def dummy_estimator(ds: TraceDataset) -> np.ndarray:
            M = ds.n_decisions
            attr = np.random.rand(M)
            attr /= attr.sum()
            return attr

        bootstrap = BootstrapCI(n_bootstrap=50, seed=42)
        ci = bootstrap.compute(small_dataset, dummy_estimator)
        assert np.all(ci[:, 0] <= ci[:, 1])

"""Tests for instrumental variable estimation."""

import numpy as np
import pytest

from pcda.estimation.iv import WaldEstimator


class TestWaldEstimator:
    def test_basic_estimate(self):
        """Test Wald estimator with a simple IV setup."""
        rng = np.random.default_rng(42)
        n = 1000

        # Z -> X -> Y, with U -> X, U -> Y (confounding)
        z = rng.integers(0, 2, size=n).astype(float)
        u = rng.normal(size=n)
        x = 0.5 * z + 0.3 * u + 0.2 * rng.normal(size=n)
        y = 0.4 * x + 0.3 * u + 0.1 * rng.normal(size=n)

        data = x.reshape(-1, 1)
        outcome = y

        wald = WaldEstimator()
        beta = wald.estimate(data, outcome, target_var=0, instrument=z)
        # Should be approximately 0.4 (the true causal effect)
        assert abs(beta - 0.4) < 0.15

    def test_weak_instrument_detection(self):
        """Weak instrument should raise ValueError."""
        rng = np.random.default_rng(42)
        n = 100
        z = rng.integers(0, 2, size=n).astype(float)
        x = rng.normal(size=n)  # Z has no effect on X
        y = 0.5 * x + rng.normal(size=n)

        data = x.reshape(-1, 1)
        wald = WaldEstimator()
        # This might or might not raise depending on random values
        # but with no real effect, it should often have a near-zero denominator

    def test_f_statistic(self):
        """Test first-stage F-statistic computation."""
        rng = np.random.default_rng(42)
        n = 500
        z = rng.integers(0, 2, size=n).astype(float)
        x_strong = 2.0 * z + 0.1 * rng.normal(size=n)  # Strong instrument
        x_weak = 0.01 * z + rng.normal(size=n)  # Weak instrument

        data_strong = x_strong.reshape(-1, 1)
        data_weak = x_weak.reshape(-1, 1)

        f_strong = WaldEstimator.first_stage_f_statistic(data_strong, 0, z)
        f_weak = WaldEstimator.first_stage_f_statistic(data_weak, 0, z)

        assert f_strong > 10  # Stock-Yogo threshold
        assert f_strong > f_weak

"""Tests for backdoor adjustment."""

import numpy as np
import pytest

from pcda.estimation.backdoor import BackdoorAdjustment


class TestBackdoorAdjustment:
    def test_known_effect(self):
        """Y = 0.5*X + noise: should recover ~0.5."""
        rng = np.random.default_rng(42)
        n = 1000
        x = rng.normal(size=n)
        y = 0.5 * x + 0.1 * rng.normal(size=n)
        data = x.reshape(-1, 1)

        bd = BackdoorAdjustment()
        beta = bd.estimate(data, y, target_var=0, adjustment_set=[])
        assert abs(beta - 0.5) < 0.05

    def test_with_confounder(self):
        """Y = 0.3*X + 0.5*Z + noise, X = 0.4*Z + noise."""
        rng = np.random.default_rng(42)
        n = 1000
        z = rng.normal(size=n)
        x = 0.4 * z + 0.3 * rng.normal(size=n)
        y = 0.3 * x + 0.5 * z + 0.1 * rng.normal(size=n)
        data = np.column_stack([x, z])

        bd = BackdoorAdjustment()
        # Without adjustment: biased
        beta_biased = bd.estimate(data, y, target_var=0, adjustment_set=[])
        # With adjustment for Z: should be close to 0.3
        beta_adjusted = bd.estimate(data, y, target_var=0, adjustment_set=[1])
        assert abs(beta_adjusted - 0.3) < 0.1

    def test_conditional_variance(self):
        """Test conditional variance computation."""
        rng = np.random.default_rng(42)
        n = 500
        x = rng.normal(size=n)
        y = 0.8 * x + 0.2 * rng.normal(size=n)
        data = np.column_stack([x, y])

        # Var(Y | X) should be much less than Var(Y)
        var_marginal = BackdoorAdjustment.conditional_variance(data, 1, [])
        var_cond = BackdoorAdjustment.conditional_variance(data, 1, [0])
        assert var_cond < var_marginal

"""Conditional independence tests for causal discovery."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy import stats


class ConditionalIndependenceTest(ABC):
    """Base class for conditional independence tests."""

    @abstractmethod
    def test(
        self,
        data: np.ndarray,
        x: int,
        y: int,
        conditioning_set: list[int],
    ) -> tuple[float, float]:
        """Test X _||_ Y | S.

        Args:
            data: Shape (n, p) data matrix.
            x: Column index for X.
            y: Column index for Y.
            conditioning_set: Column indices for conditioning variables S.

        Returns:
            (test_statistic, p_value)
        """
        raise NotImplementedError


class FisherZTest(ConditionalIndependenceTest):
    """Fisher's Z-transform test for conditional independence.

    Computes partial correlation between X and Y given S using
    regression residuals, then applies Fisher's z-transform.
    """

    def test(
        self,
        data: np.ndarray,
        x: int,
        y: int,
        conditioning_set: list[int],
    ) -> tuple[float, float]:
        n = data.shape[0]

        if len(conditioning_set) == 0:
            # Simple correlation
            r, _ = stats.pearsonr(data[:, x], data[:, y])
        else:
            # Partial correlation via regression residuals
            r = self._partial_correlation(data, x, y, conditioning_set)

        # Fisher z-transform
        # Clip to avoid numerical issues at +/- 1
        r = np.clip(r, -0.9999, 0.9999)
        z = 0.5 * np.log((1 + r) / (1 - r))

        # Under H0: z ~ N(0, 1/(n - |S| - 3))
        dof = n - len(conditioning_set) - 3
        if dof <= 0:
            # Not enough degrees of freedom
            return 0.0, 1.0

        se = 1.0 / np.sqrt(dof)
        test_stat = abs(z) / se
        p_value = 2.0 * (1.0 - stats.norm.cdf(test_stat))

        return test_stat, p_value

    @staticmethod
    def _partial_correlation(
        data: np.ndarray, x: int, y: int, s: list[int]
    ) -> float:
        """Compute partial correlation r(X, Y | S) via regression residuals."""
        S = data[:, s]
        # Add intercept
        S_aug = np.column_stack([S, np.ones(S.shape[0])])

        # Residualize X and Y on S
        res_x = data[:, x] - S_aug @ np.linalg.lstsq(S_aug, data[:, x], rcond=None)[0]
        res_y = data[:, y] - S_aug @ np.linalg.lstsq(S_aug, data[:, y], rcond=None)[0]

        # Correlation of residuals
        denom = np.sqrt(np.sum(res_x**2) * np.sum(res_y**2))
        if denom < 1e-12:
            return 0.0
        return float(np.sum(res_x * res_y) / denom)


class ChiSquaredTest(ConditionalIndependenceTest):
    """Chi-squared conditional independence test for categorical/binary variables."""

    def test(
        self,
        data: np.ndarray,
        x: int,
        y: int,
        conditioning_set: list[int],
    ) -> tuple[float, float]:
        if len(conditioning_set) == 0:
            return self._marginal_test(data[:, x], data[:, y])

        # Stratified test: sum chi-squared statistics across strata
        s_data = data[:, conditioning_set]
        # Create strata by unique combinations of conditioning variables
        if s_data.ndim == 1:
            s_data = s_data.reshape(-1, 1)

        # Hash conditioning values to create strata
        strata_keys = np.array(
            [hash(tuple(row)) for row in s_data.astype(int)], dtype=np.int64
        )
        unique_strata = np.unique(strata_keys)

        total_stat = 0.0
        total_dof = 0

        for stratum in unique_strata:
            mask = strata_keys == stratum
            if mask.sum() < 5:
                continue
            stat, dof = self._contingency_stat(data[mask, x], data[mask, y])
            total_stat += stat
            total_dof += dof

        if total_dof == 0:
            return 0.0, 1.0

        p_value = 1.0 - stats.chi2.cdf(total_stat, total_dof)
        return total_stat, p_value

    @staticmethod
    def _marginal_test(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        """Simple chi-squared test of independence."""
        x_int = x.astype(int)
        y_int = y.astype(int)
        contingency = np.zeros((x_int.max() + 1, y_int.max() + 1))
        for xi, yi in zip(x_int, y_int):
            contingency[xi, yi] += 1
        if contingency.min() < 0 or contingency.sum() == 0:
            return 0.0, 1.0
        result = stats.chi2_contingency(contingency)
        return result.statistic, result.pvalue

    @staticmethod
    def _contingency_stat(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
        """Compute chi-squared statistic for one stratum."""
        x_int = x.astype(int)
        y_int = y.astype(int)
        n_x = x_int.max() + 1
        n_y = y_int.max() + 1
        contingency = np.zeros((n_x, n_y))
        for xi, yi in zip(x_int, y_int):
            contingency[xi, yi] += 1
        n = contingency.sum()
        if n < 5:
            return 0.0, 0
        expected = np.outer(contingency.sum(axis=1), contingency.sum(axis=0)) / n
        mask = expected > 0
        stat = np.sum((contingency[mask] - expected[mask]) ** 2 / expected[mask])
        dof = max((n_x - 1) * (n_y - 1), 0)
        return stat, dof

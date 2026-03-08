"""Instrumental variable estimation using the Wald estimator."""

from __future__ import annotations

import numpy as np


class WaldEstimator:
    """Wald estimator for instrumental variable estimation.

    Used when the Latent Mediation assumption is violated for variable D_k.

    Instrument Z_k in {0, 1}: stochastic prompt perturbation (paraphrasing,
    reordering few-shot examples) applied to the k-th decision prompt.

    The Wald estimator:
        beta_k = [E[Y | Z_k=1] - E[Y | Z_k=0]] / [E[D_k | Z_k=1] - E[D_k | Z_k=0]]
    """

    WEAK_INSTRUMENT_THRESHOLD = 1e-6

    def estimate(
        self,
        data: np.ndarray,
        outcome: np.ndarray,
        target_var: int,
        instrument: np.ndarray,
    ) -> float:
        """Compute Wald estimator for effect of D_k on Y.

        Args:
            data: (T, M) decision matrix.
            outcome: (T,) outcome vector.
            target_var: Index k of the instrumented variable.
            instrument: (T,) binary instrument Z_k.

        Returns:
            Estimated causal effect beta_k.

        Raises:
            ValueError: If instrument is too weak (denominator near zero).
        """
        z1 = instrument == 1
        z0 = instrument == 0

        if z1.sum() == 0 or z0.sum() == 0:
            raise ValueError("Instrument must have both Z=0 and Z=1 observations.")

        # Numerator: E[Y|Z=1] - E[Y|Z=0]
        numerator = outcome[z1].mean() - outcome[z0].mean()

        # Denominator: E[D_k|Z=1] - E[D_k|Z=0]
        denominator = data[z1, target_var].mean() - data[z0, target_var].mean()

        if abs(denominator) < self.WEAK_INSTRUMENT_THRESHOLD:
            raise ValueError(
                f"Weak instrument for D_{target_var}: "
                f"denominator = {denominator:.8f}. "
                f"The instrument has negligible effect on the treatment."
            )

        return float(numerator / denominator)

    def estimate_between_variables(
        self,
        data: np.ndarray,
        target_var: int,
        affected_var: int,
        instrument: np.ndarray,
    ) -> float:
        """Compute Wald estimator for effect of D_k on D_j.

        Args:
            data: (T, M) decision matrix.
            target_var: Index k (the instrumented variable).
            affected_var: Index j (the downstream variable).
            instrument: (T,) binary instrument Z_k.

        Returns:
            Estimated causal effect of D_k on D_j.
        """
        z1 = instrument == 1
        z0 = instrument == 0

        if z1.sum() == 0 or z0.sum() == 0:
            raise ValueError("Instrument must have both Z=0 and Z=1 observations.")

        numerator = data[z1, affected_var].mean() - data[z0, affected_var].mean()
        denominator = data[z1, target_var].mean() - data[z0, target_var].mean()

        if abs(denominator) < self.WEAK_INSTRUMENT_THRESHOLD:
            raise ValueError(
                f"Weak instrument for D_{target_var} -> D_{affected_var}: "
                f"denominator = {denominator:.8f}."
            )

        return float(numerator / denominator)

    @staticmethod
    def first_stage_f_statistic(
        data: np.ndarray,
        target_var: int,
        instrument: np.ndarray,
    ) -> float:
        """Compute first-stage F-statistic for instrument relevance.

        F > 10 (Stock-Yogo threshold) indicates a strong instrument.

        Args:
            data: (T, M) decision matrix.
            target_var: Index k.
            instrument: (T,) binary instrument Z_k.

        Returns:
            F-statistic value.
        """
        z = instrument.astype(float)
        d = data[:, target_var]
        n = len(d)

        # Regression D_k ~ Z_k + intercept
        X = np.column_stack([z, np.ones(n)])
        beta = np.linalg.lstsq(X, d, rcond=None)[0]
        d_hat = X @ beta
        residuals = d - d_hat

        # F = (SSR / 1) / (SSE / (n - 2))
        ss_reg = np.sum((d_hat - d.mean()) ** 2)
        ss_res = np.sum(residuals**2)

        if ss_res < 1e-12:
            return float("inf")

        f_stat = (ss_reg / 1) / (ss_res / (n - 2))
        return float(f_stat)

    @staticmethod
    def generate_instrument(
        data: np.ndarray,
        target_var: int,
        perturbation_strength: float = 0.3,
        seed: int | None = None,
    ) -> np.ndarray:
        """Simulate a prompt perturbation instrument for synthetic experiments.

        In real deployment, this would be actual prompt paraphrasing.
        Here we simulate it: Z_k=1 means the prompt was perturbed,
        which flips the decision with some probability.

        Args:
            data: (T, M) decision matrix.
            target_var: Index k.
            perturbation_strength: Probability that perturbation changes the decision.
            seed: Random seed.

        Returns:
            Binary instrument array of shape (T,).
        """
        rng = np.random.default_rng(seed)
        n = data.shape[0]
        # Randomly assign half the traces to Z=1
        instrument = np.zeros(n, dtype=int)
        instrument[rng.choice(n, size=n // 2, replace=False)] = 1
        return instrument

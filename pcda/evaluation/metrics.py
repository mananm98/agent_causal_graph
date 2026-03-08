"""Evaluation metrics for comparing attribution methods."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr, kendalltau


class EvaluationMetrics:
    """Metrics for comparing estimated attribution against ground truth."""

    @staticmethod
    def precision_at_k(
        true_attr: np.ndarray, estimated_attr: np.ndarray, k: int = 1
    ) -> float:
        """Fraction of top-k estimated root causes in the true top-k.

        This is Precision@k from the paper (Tables I and II).
        """
        true_topk = set(np.argsort(true_attr)[-k:])
        est_topk = set(np.argsort(estimated_attr)[-k:])
        return len(true_topk & est_topk) / k

    @staticmethod
    def recall_at_k(
        true_attr: np.ndarray, estimated_attr: np.ndarray, k: int = 3
    ) -> float:
        """Fraction of true top-k that appear in estimated top-k."""
        true_topk = set(np.argsort(true_attr)[-k:])
        est_topk = set(np.argsort(estimated_attr)[-k:])
        if len(true_topk) == 0:
            return 1.0
        return len(true_topk & est_topk) / len(true_topk)

    @staticmethod
    def rank_correlation(
        true_attr: np.ndarray, estimated_attr: np.ndarray
    ) -> float:
        """Spearman rank correlation between true and estimated attribution."""
        if len(true_attr) < 3:
            return float(np.corrcoef(true_attr, estimated_attr)[0, 1])
        corr, _ = spearmanr(true_attr, estimated_attr)
        return float(corr) if not np.isnan(corr) else 0.0

    @staticmethod
    def kendall_tau(
        true_attr: np.ndarray, estimated_attr: np.ndarray
    ) -> float:
        """Kendall's tau rank correlation."""
        tau, _ = kendalltau(true_attr, estimated_attr)
        return float(tau) if not np.isnan(tau) else 0.0

    @staticmethod
    def l1_distance(
        true_attr: np.ndarray, estimated_attr: np.ndarray
    ) -> float:
        """L1 distance between normalized attribution vectors."""
        return float(np.sum(np.abs(true_attr - estimated_attr)))

    @staticmethod
    def coverage(
        true_attr: np.ndarray,
        estimated_attr: np.ndarray,
        threshold: float = 0.1,
    ) -> float:
        """Fraction of truly important variables identified as important."""
        truly_important = set(np.where(true_attr > threshold)[0])
        estimated_important = set(np.where(estimated_attr > threshold)[0])
        if len(truly_important) == 0:
            return 1.0
        return len(truly_important & estimated_important) / len(truly_important)

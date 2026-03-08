"""SHAP-Trace baseline: TreeSHAP on XGBoost classifier."""

from __future__ import annotations

import numpy as np

from pcda.core.types import TraceDataset


class SHAPTraceBaseline:
    """TreeSHAP on XGBoost predicting failure from decision error vector.

    Requires optional dependencies: xgboost, shap.
    """

    def fit(self, dataset: TraceDataset) -> np.ndarray:
        """Compute SHAP-based attribution.

        Returns:
            Normalized attribution vector of shape (M,).

        Raises:
            ImportError: If xgboost or shap are not installed.
        """
        try:
            import xgboost as xgb
            import shap
        except ImportError:
            raise ImportError(
                "SHAP-Trace baseline requires xgboost and shap. "
                "Install with: pip install pcda[baselines]"
            )

        data = dataset.decision_matrix
        failure = 1 - dataset.outcome_vector  # Predict failure

        # Train XGBoost
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            use_label_encoder=False,
            eval_metric="logloss",
            verbosity=0,
        )
        model.fit(data, failure)

        # Compute SHAP values
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(data)

        # Handle both old and new SHAP API
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

        attributions = np.abs(shap_values).mean(axis=0)
        total = attributions.sum()
        if total > 0:
            attributions /= total

        return attributions

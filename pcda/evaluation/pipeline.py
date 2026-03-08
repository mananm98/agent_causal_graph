"""Evaluation pipeline: run P-CDA + baselines and compare."""

from __future__ import annotations

import numpy as np

from pcda.algorithm import PCDA
from pcda.baselines.correlation import CorrelationBaseline
from pcda.baselines.layer_accuracy import LayerAccuracyBaseline
from pcda.baselines.lime_trace import LIMETraceBaseline
from pcda.baselines.shap_trace import SHAPTraceBaseline
from pcda.core.types import TraceDataset
from pcda.evaluation.metrics import EvaluationMetrics
from pcda.evaluation.report import DiagnosticReport


class EvaluationPipeline:
    """Run P-CDA and all baselines, compute evaluation metrics, generate report."""

    def __init__(
        self,
        dataset: TraceDataset,
        true_attribution: np.ndarray | None = None,
        alpha: float = 0.05,
        n_bootstrap: int = 100,
        seed: int | None = None,
        include_shap: bool = False,
    ):
        self.dataset = dataset
        self.true_attribution = true_attribution
        self.alpha = alpha
        self.n_bootstrap = n_bootstrap
        self.seed = seed
        self.include_shap = include_shap

    def run(self) -> DiagnosticReport:
        """Run the full evaluation pipeline."""
        results: dict[str, np.ndarray | None] = {}

        # P-CDA
        pcda = PCDA(
            alpha=self.alpha,
            n_bootstrap=self.n_bootstrap,
            seed=self.seed,
        )
        pcda_result = pcda.fit(self.dataset)
        results["P-CDA"] = pcda_result.attribution_vector

        # P-CDA (no IV) -- ablation
        pcda_no_iv = PCDA(
            alpha=self.alpha,
            n_bootstrap=0,
            seed=self.seed,
        )
        pcda_no_iv_result = pcda_no_iv.fit(self.dataset)
        results["P-CDA (no IV)"] = pcda_no_iv_result.attribution_vector

        # Baselines
        results["Correlation"] = CorrelationBaseline().fit(self.dataset)
        results["Layer Accuracy"] = LayerAccuracyBaseline().fit(self.dataset)
        results["LIME-Trace"] = LIMETraceBaseline(seed=self.seed).fit(self.dataset)

        if self.include_shap:
            try:
                results["SHAP-Trace"] = SHAPTraceBaseline().fit(self.dataset)
            except ImportError:
                results["SHAP-Trace"] = None

        # Compute evaluation metrics against ground truth
        eval_metrics: dict[str, dict[str, float]] = {}
        if self.true_attribution is not None:
            metrics = EvaluationMetrics()
            for method_name, attr in results.items():
                if attr is None:
                    continue
                eval_metrics[method_name] = {
                    "precision_at_1": metrics.precision_at_k(
                        self.true_attribution, attr, k=1
                    ),
                    "precision_at_3": metrics.precision_at_k(
                        self.true_attribution, attr, k=min(3, len(attr))
                    ),
                    "recall_at_3": metrics.recall_at_k(
                        self.true_attribution, attr, k=min(3, len(attr))
                    ),
                    "rank_correlation": metrics.rank_correlation(
                        self.true_attribution, attr
                    ),
                    "l1_distance": metrics.l1_distance(
                        self.true_attribution, attr
                    ),
                    "coverage": metrics.coverage(
                        self.true_attribution, attr
                    ),
                }

        return DiagnosticReport(
            pcda_result=pcda_result,
            all_attributions=results,
            evaluation_metrics=eval_metrics,
            dataset_summary={
                "n_traces": self.dataset.n_traces,
                "n_decisions": self.dataset.n_decisions,
                "n_layers": self.dataset.n_layers,
                "failure_rate": float(1 - self.dataset.outcome_vector.mean()),
            },
        )

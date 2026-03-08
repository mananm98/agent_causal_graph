"""Tests for evaluation pipeline."""

import numpy as np
import pytest

from pcda.evaluation.pipeline import EvaluationPipeline
from pcda.evaluation.metrics import EvaluationMetrics


class TestEvaluationPipeline:
    def test_full_pipeline(self, system_a_dataset):
        dataset, ground_truth = system_a_dataset
        pipeline = EvaluationPipeline(
            dataset=dataset,
            true_attribution=ground_truth,
            n_bootstrap=0,
            seed=42,
        )
        report = pipeline.run()

        assert report.pcda_result is not None
        assert "P-CDA" in report.all_attributions
        assert "Correlation" in report.all_attributions
        assert len(report.evaluation_metrics) > 0

    def test_report_text(self, system_a_dataset):
        dataset, ground_truth = system_a_dataset
        pipeline = EvaluationPipeline(
            dataset=dataset,
            true_attribution=ground_truth,
            n_bootstrap=0,
            seed=42,
        )
        report = pipeline.run()
        text = report.to_text()
        assert "P-CDA DIAGNOSTIC REPORT" in text
        assert "Root Cause" in text


class TestEvaluationMetrics:
    def test_precision_at_1(self):
        true_attr = np.array([0.1, 0.7, 0.2])
        est_attr = np.array([0.2, 0.6, 0.2])
        m = EvaluationMetrics()
        assert m.precision_at_k(true_attr, est_attr, k=1) == 1.0

    def test_precision_at_1_wrong(self):
        true_attr = np.array([0.1, 0.7, 0.2])
        est_attr = np.array([0.8, 0.1, 0.1])
        m = EvaluationMetrics()
        assert m.precision_at_k(true_attr, est_attr, k=1) == 0.0

    def test_l1_distance_identical(self):
        attr = np.array([0.5, 0.3, 0.2])
        m = EvaluationMetrics()
        assert m.l1_distance(attr, attr) == 0.0

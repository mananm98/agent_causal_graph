"""Tests for baseline methods."""

import numpy as np
import pytest

from pcda.baselines.correlation import CorrelationBaseline
from pcda.baselines.layer_accuracy import LayerAccuracyBaseline
from pcda.baselines.lime_trace import LIMETraceBaseline


class TestCorrelationBaseline:
    def test_normalized(self, system_a_dataset):
        dataset, _ = system_a_dataset
        baseline = CorrelationBaseline()
        attr = baseline.fit(dataset)
        assert abs(attr.sum() - 1.0) < 0.01

    def test_correct_shape(self, system_a_dataset):
        dataset, _ = system_a_dataset
        baseline = CorrelationBaseline()
        attr = baseline.fit(dataset)
        assert attr.shape == (4,)


class TestLayerAccuracyBaseline:
    def test_normalized(self, system_a_dataset):
        dataset, _ = system_a_dataset
        baseline = LayerAccuracyBaseline()
        attr = baseline.fit(dataset)
        assert abs(attr.sum() - 1.0) < 0.01

    def test_correct_shape(self, small_dataset):
        baseline = LayerAccuracyBaseline()
        attr = baseline.fit(small_dataset)
        assert attr.shape == (2,)


class TestLIMETraceBaseline:
    def test_normalized(self, small_dataset):
        baseline = LIMETraceBaseline(n_perturbations=50, seed=42)
        attr = baseline.fit(small_dataset)
        assert abs(attr.sum() - 1.0) < 0.05

    def test_correct_shape(self, small_dataset):
        baseline = LIMETraceBaseline(n_perturbations=50, seed=42)
        attr = baseline.fit(small_dataset)
        assert attr.shape == (2,)

"""Tests for synthetic trace generator."""

import numpy as np
import pytest

from pcda.synthetic.generator import SyntheticTraceGenerator, GeneratorConfig


class TestSyntheticGenerator:
    def test_correct_trace_count(self):
        config = GeneratorConfig(n_layers=3, n_traces=200, seed=42)
        gen = SyntheticTraceGenerator(config)
        dataset, _ = gen.generate()
        assert dataset.n_traces == 200

    def test_correct_variable_count(self):
        config = GeneratorConfig(n_layers=5, n_traces=100, seed=42)
        gen = SyntheticTraceGenerator(config)
        dataset, _ = gen.generate()
        assert dataset.n_decisions == 5
        assert dataset.n_layers == 5

    def test_binary_decisions(self):
        config = GeneratorConfig(n_layers=3, n_traces=100, seed=42)
        gen = SyntheticTraceGenerator(config)
        dataset, _ = gen.generate()
        data = dataset.decision_matrix
        assert set(np.unique(data)).issubset({0.0, 1.0})

    def test_binary_outcomes(self):
        config = GeneratorConfig(n_layers=3, n_traces=100, seed=42)
        gen = SyntheticTraceGenerator(config)
        dataset, _ = gen.generate()
        assert set(np.unique(dataset.outcome_vector)).issubset({0, 1})

    def test_ground_truth_normalized(self):
        config = GeneratorConfig(n_layers=4, n_traces=500, seed=42)
        gen = SyntheticTraceGenerator(config)
        _, ground_truth = gen.generate()
        assert abs(ground_truth.sum() - 1.0) < 0.01

    def test_reproducibility(self):
        config = GeneratorConfig(n_layers=3, n_traces=100, seed=42)
        gen1 = SyntheticTraceGenerator(config)
        gen2 = SyntheticTraceGenerator(config)
        ds1, gt1 = gen1.generate()
        ds2, gt2 = gen2.generate()
        np.testing.assert_array_equal(ds1.decision_matrix, ds2.decision_matrix)
        np.testing.assert_array_equal(gt1, gt2)

    def test_error_layer_increases_errors(self):
        config_no_target = GeneratorConfig(
            n_layers=4, n_traces=500, error_rate=0.1, seed=42
        )
        config_target = GeneratorConfig(
            n_layers=4, n_traces=500, error_rate=0.1, error_layer=1, seed=42
        )
        gen1 = SyntheticTraceGenerator(config_no_target)
        gen2 = SyntheticTraceGenerator(config_target)
        ds1, _ = gen1.generate()
        ds2, _ = gen2.generate()

        # Layer 1 should have more errors with error_layer=1
        error_rate_1 = 1 - ds1.decision_matrix[:, 1].mean()
        error_rate_2 = 1 - ds2.decision_matrix[:, 1].mean()
        assert error_rate_2 > error_rate_1

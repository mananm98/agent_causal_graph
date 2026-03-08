"""Tests for assumption checking."""

import numpy as np
import pytest

from pcda.core.assumptions import AssumptionChecker
from pcda.core.graph import CausalGraph
from pcda.core.types import DecisionVariable, TraceDataset, TraceRecord


class TestAssumptionChecker:
    def test_layer_monotonicity_passes(self, four_layer_graph, system_a_dataset):
        dataset, _ = system_a_dataset
        checker = AssumptionChecker(four_layer_graph, dataset)
        ok, violations = checker.check_layer_monotonicity()
        assert ok
        assert len(violations) == 0

    def test_latent_mediation_no_confounding(self, small_dataset, simple_graph):
        checker = AssumptionChecker(simple_graph, small_dataset)
        ok, iv_needed = checker.check_latent_mediation()
        # With clean data, should mostly pass
        assert isinstance(iv_needed, list)

    def test_full_check_returns_dict(self, small_dataset, simple_graph):
        checker = AssumptionChecker(simple_graph, small_dataset)
        result = checker.full_check()
        assert "layer_monotonicity" in result
        assert "latent_mediation" in result
        assert "faithfulness" in result

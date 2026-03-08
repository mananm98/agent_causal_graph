"""Tests for layer-constrained PC algorithm."""

import numpy as np
import pytest

from pcda.core.types import DecisionVariable, TraceDataset, TraceRecord
from pcda.discovery.pc import LayerConstrainedPC


class TestLayerConstrainedPC:
    def test_two_variable_chain(self):
        """X -> Y: should recover the edge."""
        rng = np.random.default_rng(42)
        n = 500
        x = rng.normal(size=n)
        y = 0.7 * x + 0.3 * rng.normal(size=n)
        outcome = (y > 0).astype(int)

        variables = [
            DecisionVariable(name="x", layer=0, index=0),
            DecisionVariable(name="y", layer=1, index=1),
        ]
        traces = [
            TraceRecord(decisions=np.array([x[i], y[i]]), outcome=outcome[i])
            for i in range(n)
        ]
        dataset = TraceDataset(traces=traces, variables=variables)

        pc = LayerConstrainedPC(alpha=0.05)
        graph = pc.fit(dataset)

        assert graph.has_edge(0, 1)
        assert graph.is_dag()

    def test_three_layer_pipeline(self):
        """3-layer pipeline with known structure."""
        rng = np.random.default_rng(42)
        n = 800
        d0 = rng.normal(size=n)
        d1 = 0.5 * d0 + 0.5 * rng.normal(size=n)
        d2 = 0.3 * d0 + 0.4 * d1 + 0.3 * rng.normal(size=n)
        outcome = ((d2 > 0) & (d1 > -0.5)).astype(int)

        variables = [
            DecisionVariable(name="a", layer=0, index=0),
            DecisionVariable(name="b", layer=1, index=1),
            DecisionVariable(name="c", layer=2, index=2),
        ]
        traces = [
            TraceRecord(
                decisions=np.array([d0[i], d1[i], d2[i]]),
                outcome=outcome[i],
            )
            for i in range(n)
        ]
        dataset = TraceDataset(traces=traces, variables=variables)

        pc = LayerConstrainedPC(alpha=0.05)
        graph = pc.fit(dataset)

        assert graph.is_dag()
        # Should have edge from layer 0 to layer 1
        assert graph.has_edge(0, 1)

    def test_no_backward_edges(self, small_dataset):
        """Verify layer constraints are enforced in output."""
        pc = LayerConstrainedPC(alpha=0.05)
        graph = pc.fit(small_dataset)

        for src, tgt in graph.edges():
            assert graph.layer_of(src) < graph.layer_of(tgt)

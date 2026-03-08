"""Shared test fixtures."""

import numpy as np
import pytest

from pcda.core.types import DecisionVariable, TraceDataset, TraceRecord
from pcda.core.graph import CausalGraph
from pcda.synthetic.generator import SyntheticTraceGenerator, GeneratorConfig


@pytest.fixture
def simple_variables():
    """Two-layer variables for basic tests."""
    return [
        DecisionVariable(name="routing", layer=0, index=0),
        DecisionVariable(name="tool_selection", layer=1, index=1),
    ]


@pytest.fixture
def four_layer_variables():
    """System A-like variables."""
    return [
        DecisionVariable(name="routing", layer=0, index=0),
        DecisionVariable(name="tool_selection", layer=1, index=1),
        DecisionVariable(name="parameterization", layer=2, index=2),
        DecisionVariable(name="synthesis", layer=3, index=3),
    ]


@pytest.fixture
def simple_graph(simple_variables):
    """Simple two-node chain graph."""
    graph = CausalGraph(simple_variables)
    graph.add_edge(0, 1)
    return graph


@pytest.fixture
def four_layer_graph(four_layer_variables):
    """Four-layer chain graph."""
    graph = CausalGraph(four_layer_variables)
    graph.add_edge(0, 1)
    graph.add_edge(1, 2)
    graph.add_edge(2, 3)
    graph.add_edge(0, 2)
    graph.add_edge(1, 3)
    return graph


@pytest.fixture
def small_dataset(simple_variables):
    """Small synthetic dataset with 100 traces, 2 variables."""
    rng = np.random.default_rng(42)
    traces = []
    for _ in range(100):
        d0 = 1.0 if rng.random() > 0.2 else 0.0
        d1 = 1.0 if (d0 == 1.0 and rng.random() > 0.1) or rng.random() > 0.5 else 0.0
        outcome = 1 if d0 == 1.0 and d1 == 1.0 else 0
        traces.append(TraceRecord(decisions=np.array([d0, d1]), outcome=outcome))
    return TraceDataset(traces=traces, variables=simple_variables)


@pytest.fixture
def system_a_dataset():
    """Synthetic dataset mimicking System A."""
    config = GeneratorConfig(
        n_layers=4, n_traces=500, error_rate=0.12,
        propagation_strength=0.5, error_layer=1, seed=42,
    )
    gen = SyntheticTraceGenerator(config)
    dataset, ground_truth = gen.generate()
    return dataset, ground_truth

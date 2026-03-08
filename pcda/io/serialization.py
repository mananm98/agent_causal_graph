"""Serialization utilities for graphs and results."""

from __future__ import annotations

import json

import numpy as np

from pcda.core.graph import CausalGraph
from pcda.core.types import AttributionResult, DecisionVariable


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types."""

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super().default(obj)


def graph_to_dict(graph: CausalGraph) -> dict:
    """Serialize a CausalGraph to a dictionary."""
    return {
        "nodes": [
            {"index": v.index, "name": v.name, "layer": v.layer}
            for v in graph.variables
        ],
        "edges": [
            {"source": s, "target": t} for s, t in graph.edges()
        ],
    }


def dict_to_graph(data: dict) -> CausalGraph:
    """Deserialize a CausalGraph from a dictionary."""
    variables = [
        DecisionVariable(
            name=node["name"],
            layer=node["layer"],
            index=node["index"],
        )
        for node in data["nodes"]
    ]
    graph = CausalGraph(variables)
    for edge in data["edges"]:
        graph.add_edge(edge["source"], edge["target"])
    return graph


def result_to_dict(result: AttributionResult) -> dict:
    """Serialize an AttributionResult to a dictionary."""
    d = {
        "attribution_vector": result.attribution_vector.tolist(),
        "confidence_intervals": result.confidence_intervals.tolist(),
        "raw_effects": result.raw_effects.tolist(),
        "iv_flags": result.iv_flags.tolist(),
        "root_cause": result.root_cause(),
    }
    if result.cas_scores is not None:
        d["cas_scores"] = result.cas_scores.tolist()
    if result.cc_scores is not None:
        d["cc_scores"] = result.cc_scores.tolist()
    if result.if_scores is not None:
        d["if_scores"] = result.if_scores.tolist()
    if result.causal_graph is not None:
        d["causal_graph"] = graph_to_dict(result.causal_graph)
    return d


def save_result(result: AttributionResult, path: str) -> None:
    """Save AttributionResult to JSON."""
    with open(path, "w") as f:
        json.dump(result_to_dict(result), f, indent=2, cls=NumpyEncoder)

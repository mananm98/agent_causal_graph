"""Visualization utilities for P-CDA results."""

from __future__ import annotations

import numpy as np

from pcda.core.graph import CausalGraph
from pcda.core.types import AttributionResult


def plot_causal_graph(graph: CausalGraph, ax=None, title: str = "Learned Causal Graph"):
    """Render the CausalGraph as a layered DAG.

    Requires matplotlib and networkx (install with pcda[viz]).
    """
    import matplotlib.pyplot as plt
    import networkx as nx

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    G = graph.to_networkx()

    # Layer-based layout
    pos = {}
    layers: dict[int, list[int]] = {}
    for v in graph.variables:
        layers.setdefault(v.layer, []).append(v.index)

    for layer, nodes in layers.items():
        for i, node in enumerate(nodes):
            x = i - (len(nodes) - 1) / 2
            y = -layer  # Higher layers lower on plot
            pos[node] = (x, y)

    # Draw
    labels = {v.index: v.name for v in graph.variables}
    nx.draw(
        G, pos, ax=ax,
        labels=labels,
        with_labels=True,
        node_color="lightblue",
        node_size=2000,
        font_size=9,
        arrows=True,
        arrowsize=20,
        edge_color="gray",
    )
    ax.set_title(title)
    return ax


def plot_attribution(
    result: AttributionResult,
    ax=None,
    title: str = "P-CDA Attribution Scores",
):
    """Bar chart of attribution scores with CI error bars."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    attr = result.attribution_vector
    cis = result.confidence_intervals
    M = len(attr)

    names = [v.name for v in result.variables] if result.variables else [f"D_{k}" for k in range(M)]
    x = np.arange(M)

    # Error bars from CIs
    yerr_lower = attr - cis[:, 0]
    yerr_upper = cis[:, 1] - attr
    yerr = np.array([yerr_lower, yerr_upper])
    yerr = np.clip(yerr, 0, None)

    colors = ["#e74c3c" if a == attr.max() else "#3498db" for a in attr]

    ax.bar(x, attr, yerr=yerr, color=colors, capsize=5, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylabel("Attribution Score")
    ax.set_title(title)
    ax.set_ylim(bottom=0)

    return ax


def plot_comparison(
    all_attributions: dict[str, np.ndarray | None],
    variable_names: list[str],
    ax=None,
    title: str = "Method Comparison",
):
    """Grouped bar chart comparing P-CDA vs baselines."""
    import matplotlib.pyplot as plt

    methods = {k: v for k, v in all_attributions.items() if v is not None}
    if not methods:
        return None

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    M = len(variable_names)
    n_methods = len(methods)
    bar_width = 0.8 / n_methods
    x = np.arange(M)

    for i, (name, attr) in enumerate(methods.items()):
        offset = (i - n_methods / 2 + 0.5) * bar_width
        ax.bar(x + offset, attr, bar_width, label=name, edgecolor="black", linewidth=0.3)

    ax.set_xticks(x)
    ax.set_xticklabels(variable_names, rotation=45, ha="right")
    ax.set_ylabel("Attribution Score")
    ax.set_title(title)
    ax.legend()
    ax.set_ylim(bottom=0)

    return ax

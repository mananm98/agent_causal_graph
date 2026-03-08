"""CSV trace loading and saving."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from pcda.core.types import DecisionVariable, TraceDataset, TraceRecord


class CSVTraceLoader:
    """Load and save decision traces from/to CSV files.

    Expected CSV format:
    - Columns: D_0, D_1, ..., D_{M-1}, outcome
    - Each row is one trace
    - Outcome column: binary (0 or 1)
    """

    def load(
        self,
        csv_path: str,
        variable_spec: list[dict] | None = None,
        outcome_column: str = "outcome",
    ) -> TraceDataset:
        """Load traces from CSV.

        Args:
            csv_path: Path to CSV file.
            variable_spec: Optional list of dicts with keys 'name', 'layer'.
                If None, infers from column order (one variable per layer).
            outcome_column: Name of the outcome column.

        Returns:
            TraceDataset.
        """
        path = Path(csv_path)

        with open(path) as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            rows = list(reader)

        # Identify decision columns (everything except outcome)
        decision_cols = [h for h in headers if h != outcome_column]

        # Build variable definitions
        if variable_spec is not None:
            variables = [
                DecisionVariable(
                    name=spec.get("name", decision_cols[i]),
                    layer=spec.get("layer", i),
                    index=i,
                )
                for i, spec in enumerate(variable_spec)
            ]
        else:
            variables = [
                DecisionVariable(name=col, layer=i, index=i)
                for i, col in enumerate(decision_cols)
            ]

        # Build traces
        traces = []
        for row in rows:
            decisions = np.array([float(row[col]) for col in decision_cols])
            outcome = int(float(row[outcome_column]))
            traces.append(TraceRecord(decisions=decisions, outcome=outcome))

        return TraceDataset(traces=traces, variables=variables)

    def save(
        self,
        dataset: TraceDataset,
        csv_path: str,
        outcome_column: str = "outcome",
    ) -> None:
        """Save TraceDataset to CSV.

        Args:
            dataset: TraceDataset to save.
            csv_path: Output path.
            outcome_column: Name for the outcome column.
        """
        path = Path(csv_path)
        headers = [v.name for v in dataset.variables] + [outcome_column]

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for trace in dataset.traces:
                row = list(trace.decisions) + [trace.outcome]
                writer.writerow(row)

    def load_variable_spec(self, json_path: str) -> list[dict]:
        """Load variable specification from JSON.

        Expected format:
        [
            {"name": "routing", "layer": 0},
            {"name": "tool_selection", "layer": 1},
            ...
        ]
        """
        with open(json_path) as f:
            return json.load(f)

"""Diagnostic report generation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from pcda.core.types import AttributionResult


@dataclass
class DiagnosticReport:
    """Complete diagnostic report from an evaluation run."""

    pcda_result: AttributionResult
    all_attributions: dict[str, np.ndarray | None] = field(default_factory=dict)
    evaluation_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    dataset_summary: dict = field(default_factory=dict)

    def to_text(self) -> str:
        """Generate human-readable text report."""
        lines = []
        lines.append("=" * 60)
        lines.append("P-CDA DIAGNOSTIC REPORT")
        lines.append("=" * 60)
        lines.append("")

        # Dataset summary
        lines.append("Dataset Summary:")
        for key, val in self.dataset_summary.items():
            lines.append(f"  {key}: {val}")
        lines.append("")

        # Attribution results
        lines.append("Attribution Scores (P-CDA):")
        attr = self.pcda_result.attribution_vector
        cis = self.pcda_result.confidence_intervals
        variables = self.pcda_result.variables

        for k in np.argsort(attr)[::-1]:
            name = variables[k].name if variables else f"D_{k}"
            ci_str = f"[{cis[k, 0]:.3f}, {cis[k, 1]:.3f}]"
            iv_str = " (IV)" if self.pcda_result.iv_flags[k] else ""
            lines.append(f"  {name}: {attr[k]:.4f}  CI: {ci_str}{iv_str}")

        # Root cause
        rc = self.pcda_result.root_cause()
        rc_name = variables[rc].name if variables else f"D_{rc}"
        lines.append(f"\nRoot Cause: {rc_name} (attribution = {attr[rc]:.4f})")
        lines.append("")

        # CAS scores
        if self.pcda_result.cas_scores is not None:
            lines.append("Causal Attribution Scores (CAS):")
            for k in np.argsort(self.pcda_result.cas_scores)[::-1]:
                name = variables[k].name if variables else f"D_{k}"
                lines.append(f"  {name}: {self.pcda_result.cas_scores[k]:.4f}")
            lines.append("")

        # IF scores
        if self.pcda_result.if_scores is not None:
            lines.append("Interventional Fragility (IF):")
            for k in range(len(self.pcda_result.if_scores)):
                name = variables[k].name if variables else f"D_{k}"
                lines.append(f"  {name}: {self.pcda_result.if_scores[k]:.4f}")
            lines.append("")

        # Method comparison
        if self.evaluation_metrics:
            lines.append("Method Comparison:")
            header = f"  {'Method':<20} {'Prec@1':>8} {'Rank Corr':>10} {'L1 Dist':>8}"
            lines.append(header)
            lines.append("  " + "-" * 48)
            for method, metrics in self.evaluation_metrics.items():
                lines.append(
                    f"  {method:<20} "
                    f"{metrics.get('precision_at_1', float('nan')):>8.3f} "
                    f"{metrics.get('rank_correlation', float('nan')):>10.3f} "
                    f"{metrics.get('l1_distance', float('nan')):>8.3f}"
                )
            lines.append("")

        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Serialize to dictionary."""
        result = {
            "attribution": self.pcda_result.attribution_vector.tolist(),
            "root_cause": self.pcda_result.root_cause(),
            "confidence_intervals": self.pcda_result.confidence_intervals.tolist(),
            "iv_flags": self.pcda_result.iv_flags.tolist(),
            "dataset_summary": self.dataset_summary,
        }

        if self.pcda_result.cas_scores is not None:
            result["cas_scores"] = self.pcda_result.cas_scores.tolist()
        if self.pcda_result.if_scores is not None:
            result["if_scores"] = self.pcda_result.if_scores.tolist()

        if self.all_attributions:
            result["all_methods"] = {
                name: attr.tolist() if attr is not None else None
                for name, attr in self.all_attributions.items()
            }

        if self.evaluation_metrics:
            result["evaluation_metrics"] = self.evaluation_metrics

        return result

    def to_json(self, path: str) -> None:
        """Save report as JSON."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

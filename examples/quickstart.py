"""Quickstart example: run P-CDA on synthetic data."""

from pcda.algorithm import PCDA
from pcda.synthetic.generator import SyntheticTraceGenerator, GeneratorConfig
from pcda.evaluation.report import DiagnosticReport


def main():
    # Generate synthetic traces mimicking a 4-layer agent
    config = GeneratorConfig(
        n_layers=4,
        n_traces=1000,
        error_rate=0.12,
        propagation_strength=0.5,
        error_layer=1,  # Root cause: tool selection
        seed=42,
    )
    gen = SyntheticTraceGenerator(config)
    dataset, ground_truth = gen.generate()

    print(f"Generated {dataset.n_traces} traces, {dataset.n_decisions} decisions")
    print(f"Failure rate: {1 - dataset.outcome_vector.mean():.1%}")
    print(f"Ground truth attribution: {ground_truth}")
    print()

    # Run P-CDA
    pcda = PCDA(alpha=0.05, n_bootstrap=50, seed=42)
    result = pcda.fit(dataset)

    # Generate report
    report = DiagnosticReport(
        pcda_result=result,
        dataset_summary={
            "n_traces": dataset.n_traces,
            "n_decisions": dataset.n_decisions,
            "failure_rate": float(1 - dataset.outcome_vector.mean()),
        },
    )
    print(report.to_text())


if __name__ == "__main__":
    main()

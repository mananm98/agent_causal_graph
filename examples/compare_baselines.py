"""Compare P-CDA against baselines on all three agent architectures."""

from pcda.agents.system_a import SYSTEM_A
from pcda.agents.system_b import SYSTEM_B
from pcda.agents.system_c import SYSTEM_C
from pcda.evaluation.pipeline import EvaluationPipeline
from pcda.synthetic.generator import SyntheticTraceGenerator, GeneratorConfig


def run_system(system, label):
    print(f"\n{'='*60}")
    print(f"  {label}: {system.name}")
    print(f"{'='*60}")

    config = system.default_generator_config
    gen = SyntheticTraceGenerator(config)
    dataset, ground_truth = gen.generate()

    print(f"  Traces: {dataset.n_traces}, Layers: {dataset.n_layers}")
    print(f"  Failure rate: {1 - dataset.outcome_vector.mean():.1%}")
    print(f"  Ground truth: {ground_truth}")

    pipeline = EvaluationPipeline(
        dataset=dataset,
        true_attribution=ground_truth,
        n_bootstrap=0,
        seed=42,
    )
    report = pipeline.run()

    # Print comparison table
    print(f"\n  {'Method':<20} {'Prec@1':>8} {'Rank Corr':>10} {'L1 Dist':>8}")
    print(f"  {'-'*48}")
    for method, metrics in report.evaluation_metrics.items():
        print(
            f"  {method:<20} "
            f"{metrics['precision_at_1']:>8.3f} "
            f"{metrics['rank_correlation']:>10.3f} "
            f"{metrics['l1_distance']:>8.3f}"
        )


def main():
    for label, system in [("System A", SYSTEM_A), ("System B", SYSTEM_B), ("System C", SYSTEM_C)]:
        run_system(system, label)

    print(f"\n{'='*60}")
    print("Done.")


if __name__ == "__main__":
    main()

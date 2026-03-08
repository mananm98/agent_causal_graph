"""Command-line interface for P-CDA."""

from __future__ import annotations

import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(
        prog="pcda",
        description="P-CDA: Probabilistic Causal Decomposition Analysis for AI Agent Failure Diagnosis",
    )
    subparsers = parser.add_subparsers(dest="command")

    # --- analyze ---
    analyze_p = subparsers.add_parser("analyze", help="Run P-CDA on trace data")
    analyze_p.add_argument("traces", help="Path to CSV trace file")
    analyze_p.add_argument("--variables", "-v", help="Path to variable spec JSON")
    analyze_p.add_argument("--alpha", type=float, default=0.05)
    analyze_p.add_argument("--bootstrap", "-B", type=int, default=100)
    analyze_p.add_argument("--output", "-o", help="Output JSON path")
    analyze_p.add_argument("--seed", type=int, default=42)

    # --- generate ---
    gen_p = subparsers.add_parser("generate", help="Generate synthetic traces")
    gen_p.add_argument("--layers", "-L", type=int, default=4)
    gen_p.add_argument("--traces", "-T", type=int, default=1000)
    gen_p.add_argument("--error-rate", type=float, default=0.15)
    gen_p.add_argument("--propagation", type=float, default=0.5)
    gen_p.add_argument("--confounding", type=float, default=0.0)
    gen_p.add_argument("--error-layer", type=int, default=None)
    gen_p.add_argument("--output", "-o", required=True, help="Output CSV path")
    gen_p.add_argument("--seed", type=int, default=42)

    # --- evaluate ---
    eval_p = subparsers.add_parser("evaluate", help="Run P-CDA + baselines comparison")
    eval_p.add_argument("traces", help="Path to CSV trace file")
    eval_p.add_argument("--variables", "-v", help="Path to variable spec JSON")
    eval_p.add_argument("--true-attribution", help="Path to ground-truth JSON")
    eval_p.add_argument("--output", "-o", help="Output report JSON path")
    eval_p.add_argument("--seed", type=int, default=42)

    # --- describe ---
    desc_p = subparsers.add_parser("describe", help="Describe an agent architecture")
    desc_p.add_argument("system", choices=["A", "B", "C"])

    args = parser.parse_args()

    if args.command == "analyze":
        _run_analyze(args)
    elif args.command == "generate":
        _run_generate(args)
    elif args.command == "evaluate":
        _run_evaluate(args)
    elif args.command == "describe":
        _run_describe(args)
    else:
        parser.print_help()


def _run_analyze(args):
    from pcda.algorithm import PCDA
    from pcda.io.csv_loader import CSVTraceLoader
    from pcda.io.serialization import save_result
    from pcda.evaluation.report import DiagnosticReport

    loader = CSVTraceLoader()
    var_spec = None
    if args.variables:
        var_spec = loader.load_variable_spec(args.variables)
    dataset = loader.load(args.traces, variable_spec=var_spec)

    pcda = PCDA(
        alpha=args.alpha,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
    )
    result = pcda.fit(dataset)

    report = DiagnosticReport(
        pcda_result=result,
        dataset_summary={
            "n_traces": dataset.n_traces,
            "n_decisions": dataset.n_decisions,
            "n_layers": dataset.n_layers,
            "failure_rate": float(1 - dataset.outcome_vector.mean()),
        },
    )
    print(report.to_text())

    if args.output:
        save_result(result, args.output)
        print(f"\nResults saved to {args.output}")


def _run_generate(args):
    from pcda.synthetic.generator import SyntheticTraceGenerator, GeneratorConfig
    from pcda.io.csv_loader import CSVTraceLoader

    config = GeneratorConfig(
        n_layers=args.layers,
        n_traces=args.traces,
        error_rate=args.error_rate,
        propagation_strength=args.propagation,
        confounding_strength=args.confounding,
        error_layer=args.error_layer,
        seed=args.seed,
    )

    gen = SyntheticTraceGenerator(config)
    dataset, ground_truth = gen.generate()

    loader = CSVTraceLoader()
    loader.save(dataset, args.output)
    print(f"Generated {args.traces} traces with {args.layers} layers")
    print(f"Saved to {args.output}")
    print(f"Ground truth attribution: {ground_truth}")
    print(f"Failure rate: {1 - dataset.outcome_vector.mean():.3f}")


def _run_evaluate(args):
    import numpy as np
    from pcda.io.csv_loader import CSVTraceLoader
    from pcda.evaluation.pipeline import EvaluationPipeline

    loader = CSVTraceLoader()
    var_spec = None
    if args.variables:
        var_spec = loader.load_variable_spec(args.variables)
    dataset = loader.load(args.traces, variable_spec=var_spec)

    true_attr = None
    if args.true_attribution:
        with open(args.true_attribution) as f:
            true_attr = np.array(json.load(f))

    pipeline = EvaluationPipeline(
        dataset=dataset,
        true_attribution=true_attr,
        seed=args.seed,
    )
    report = pipeline.run()
    print(report.to_text())

    if args.output:
        report.to_json(args.output)
        print(f"\nReport saved to {args.output}")


def _run_describe(args):
    from pcda.agents.system_a import SYSTEM_A
    from pcda.agents.system_b import SYSTEM_B
    from pcda.agents.system_c import SYSTEM_C

    systems = {"A": SYSTEM_A, "B": SYSTEM_B, "C": SYSTEM_C}
    system = systems[args.system]

    print(f"\n{system.name}")
    print("=" * len(system.name))
    print(f"\n{system.description}")
    print(f"\nLayers ({system.n_layers}):")
    for i, name in enumerate(system.layer_names):
        print(f"  {i}: {name}")

    tadp = system.create_tadp()
    print(f"\n{tadp.describe()}")


if __name__ == "__main__":
    main()

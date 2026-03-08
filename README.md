# P-CDA: Causal Root Cause Analysis for AI Agent Failures

When a compositional AI agent fails, **which decision caused it?** Standard benchmarks give you a single accuracy number. P-CDA uses causal inference to pinpoint the root cause — distinguishing upstream errors from downstream symptoms.

Based on: *"Why Did the Agent Fail? Causal Root Cause Analysis for Compositional AI Systems"* (Sharma, 2024)

## How It Works

```
Agent Execution          Correlation Says    P-CDA Says
─────────────────        ───────────────     ──────────────
ℓ1: Routing     ✓       r = 0.02            CAS = 0.03
ℓ2: Tool Select ✗ ←root r = 0.24            CAS = 0.81  ← correct
ℓ3: Params      ✗       r = 0.31            CAS < 0.05
ℓ4: Synthesis   ✗       r = 0.89 ← wrong    CAS < 0.05
```

Correlation blames synthesis (the symptom). P-CDA identifies tool selection (the cause).

## Install

```bash
pip install -e .            # core
pip install -e ".[baselines]"  # + SHAP/XGBoost baselines
pip install -e ".[all]"     # everything
```

## Quick Start

```python
from pcda import PCDA
from pcda.synthetic.generator import SyntheticTraceGenerator, GeneratorConfig

# Generate traces from a 4-layer agent with errors at layer 1
gen = SyntheticTraceGenerator(GeneratorConfig(
    n_layers=4, n_traces=1000, error_layer=1, seed=42
))
dataset, ground_truth = gen.generate()

# Run P-CDA
result = PCDA(n_bootstrap=50, seed=42).fit(dataset)

print(f"Root cause: {result.root_cause()}")  # → 1 (tool selection)
print(f"Attribution: {result.attribution_vector}")
```

## CLI

```bash
pcda generate -L 4 -T 1000 --error-layer 1 -o traces.csv
pcda analyze traces.csv -B 100
pcda evaluate traces.csv --true-attribution ground_truth.json
pcda describe A  # describe System A architecture
```

## Algorithm (P-CDA)

1. **Learn causal graph** via layer-constrained PC algorithm
2. **Estimate causal effects** via backdoor adjustment (or IV/Wald when confounded)
3. **Compute attribution**: `a_k = |β_k| · Var(D_k | Pa(D_k))`, L1-normalized
4. **Bootstrap CIs** (B=1000) for uncertainty quantification

Three diagnostic metrics:
- **CAS** (Causal Attribution Score) — how much does fixing this decision help?
- **CC** (Counterfactual Consistency) — is the agent stable under equivalent inputs?
- **IF** (Interventional Fragility) — how sensitive is this decision boundary?

## Supported Architectures

| System | Layers | Description |
|--------|--------|-------------|
| A | 4 | Production enterprise agent: routing → tool selection → params → synthesis |
| B | 3 | LangChain ReAct: reasoning → action selection → output parsing |
| C | 6 | Research agent: query decomp → source → retrieval → extraction → synthesis → citation |

## Project Structure

```
pcda/
├── core/          # Types, CausalGraph, T-ADP model, assumption checks
├── discovery/     # Layer-constrained PC algorithm, CI tests
├── estimation/    # Backdoor adjustment, Wald IV estimator, bootstrap
├── metrics/       # CAS, CC, Interventional Fragility
├── algorithm.py   # Main P-CDA (Algorithm 1)
├── synthetic/     # Configurable trace generator
├── baselines/     # Correlation, Layer Accuracy, LIME-Trace, SHAP-Trace
├── evaluation/    # Pipeline, metrics (Precision@k), reports
├── io/            # CSV loading, JSON serialization
├── cli.py         # Command-line interface
└── visualization.py
```

## Tests

```bash
pip install -e ".[dev]"
pytest
```

64 tests covering all modules. P-CDA achieves Precision@1 = 1.0 on all three synthetic architectures.

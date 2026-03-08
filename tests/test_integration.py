"""Integration tests: full pipeline end-to-end."""

import tempfile
import numpy as np
import pytest

from pcda.synthetic.generator import SyntheticTraceGenerator, GeneratorConfig
from pcda.algorithm import PCDA
from pcda.io.csv_loader import CSVTraceLoader
from pcda.evaluation.pipeline import EvaluationPipeline


class TestIntegration:
    def test_generate_analyze_roundtrip(self):
        """Generate -> save CSV -> load -> analyze."""
        config = GeneratorConfig(n_layers=3, n_traces=300, seed=42)
        gen = SyntheticTraceGenerator(config)
        dataset, ground_truth = gen.generate()

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            csv_path = f.name

        loader = CSVTraceLoader()
        loader.save(dataset, csv_path)
        loaded = loader.load(csv_path)

        assert loaded.n_traces == 300
        assert loaded.n_decisions == 3

        pcda = PCDA(alpha=0.05, n_bootstrap=0, seed=42)
        result = pcda.fit(loaded)
        assert result.attribution_vector.shape == (3,)
        assert abs(result.attribution_vector.sum() - 1.0) < 0.01

    def test_all_three_architectures(self):
        """Run P-CDA on all three agent architectures."""
        from pcda.agents.system_a import SYSTEM_A
        from pcda.agents.system_b import SYSTEM_B
        from pcda.agents.system_c import SYSTEM_C

        for system in [SYSTEM_A, SYSTEM_B, SYSTEM_C]:
            config = system.default_generator_config
            # Use fewer traces for speed
            config = GeneratorConfig(
                n_layers=config.n_layers,
                n_traces=200,
                error_rate=config.error_rate,
                propagation_strength=config.propagation_strength,
                confounding_strength=config.confounding_strength,
                error_layer=config.error_layer,
                seed=config.seed,
            )
            gen = SyntheticTraceGenerator(config)
            dataset, ground_truth = gen.generate()

            pcda = PCDA(alpha=0.05, n_bootstrap=0, seed=42)
            result = pcda.fit(dataset)

            assert result.attribution_vector.shape == (config.n_layers,)
            assert abs(result.attribution_vector.sum() - 1.0) < 0.02

    def test_evaluation_pipeline_end_to_end(self):
        """Full evaluation pipeline with all baselines."""
        config = GeneratorConfig(
            n_layers=3, n_traces=300, error_layer=0, seed=42
        )
        gen = SyntheticTraceGenerator(config)
        dataset, ground_truth = gen.generate()

        pipeline = EvaluationPipeline(
            dataset=dataset,
            true_attribution=ground_truth,
            n_bootstrap=0,
            seed=42,
        )
        report = pipeline.run()

        # P-CDA should be in results
        assert "P-CDA" in report.all_attributions
        assert "Correlation" in report.all_attributions
        assert "LIME-Trace" in report.all_attributions

        # Report should be serializable
        d = report.to_dict()
        assert "attribution" in d
        assert "root_cause" in d

"""Tests for scatter_plot.py — scatter plot generation + manifest validation.

CRITICAL: Do NOT import alphaapollo at module level — triggers ray.
"""
import json
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


class TestValidateManifests:
    def test_manifest_match_passes(self):
        """No error when all manifests have identical compared fields."""
        from scatter_plot import validate_manifests
        manifest = {
            "temperature": 0.6, "n_samples": 4, "seed": 0,
            "dataset_path": "data/test.parquet",
            "dataset_version_hash": "abc123",
            "prompt_template": "examples/configs/test_medical_oe_passk.yaml",
        }
        data_a = {"pass_at_k": {}, "manifest": dict(manifest)}
        data_b = {"pass_at_k": {}, "manifest": dict(manifest)}
        # Should not raise
        validate_manifests([("Model A", data_a), ("Model B", data_b)])

    def test_manifest_mismatch_temperature(self):
        """ManifestMismatchError raised when temperature differs."""
        from scatter_plot import validate_manifests, ManifestMismatchError
        base = {
            "temperature": 0.6, "n_samples": 4, "seed": 0,
            "dataset_path": "d", "dataset_version_hash": "h",
            "prompt_template": "p",
        }
        data_a = {"manifest": dict(base)}
        diff = dict(base)
        diff["temperature"] = 0.8
        data_b = {"manifest": diff}
        with pytest.raises(ManifestMismatchError, match="temperature"):
            validate_manifests([("A", data_a), ("B", data_b)])

    def test_manifest_mismatch_hash(self):
        """ManifestMismatchError raised when dataset_version_hash differs."""
        from scatter_plot import validate_manifests, ManifestMismatchError
        base = {
            "temperature": 0.6, "n_samples": 4, "seed": 0,
            "dataset_path": "d", "dataset_version_hash": "hash1",
            "prompt_template": "p",
        }
        data_a = {"manifest": dict(base)}
        diff = dict(base)
        diff["dataset_version_hash"] = "hash2"
        data_b = {"manifest": diff}
        with pytest.raises(ManifestMismatchError, match="dataset_version_hash"):
            validate_manifests([("A", data_a), ("B", data_b)])

    def test_manifest_missing_raises(self):
        """ManifestMismatchError when one JSON has no manifest key."""
        from scatter_plot import validate_manifests, ManifestMismatchError
        base = {
            "temperature": 0.6, "n_samples": 4, "seed": 0,
            "dataset_path": "d", "dataset_version_hash": "h",
            "prompt_template": "p",
        }
        data_a = {"manifest": dict(base)}
        data_b = {}  # no manifest
        with pytest.raises(ManifestMismatchError):
            validate_manifests([("A", data_a), ("B", data_b)])


class TestPlotScatter:
    def test_output_files_created(self, tmp_path):
        """plot_scatter creates scatter.png and scatter.pdf."""
        from scatter_plot import plot_scatter
        points = [
            {"label": "Model A", "oe_passk": 0.5, "agentic_acc": 0.6},
            {"label": "Model B", "oe_passk": 0.7, "agentic_acc": 0.8},
        ]
        plot_scatter(points, str(tmp_path), oe_k=64)
        assert (tmp_path / "scatter.png").exists()
        assert (tmp_path / "scatter.pdf").exists()


class TestLoadExperimentResults:
    def test_load_reads_json_pairs(self, tmp_path):
        """load_experiment_results reads {label}_oe.json and {label}_agentic.json pairs."""
        from scatter_plot import load_experiment_results
        import yaml
        # Write models config
        config = {
            "global": {"n_samples": 4},
            "models": [
                {"label": "Model A", "path": "checkpoints/a/"},
            ],
        }
        config_path = tmp_path / "models.yaml"
        config_path.write_text(yaml.dump(config))
        # Write result JSONs
        manifest = {
            "temperature": 0.6, "n_samples": 4, "seed": 0,
            "dataset_path": "d", "dataset_version_hash": "h", "prompt_template": "p",
        }
        oe = {
            "pass_at_k": {"64": 0.5},
            "manifest": manifest,
        }
        ag = {
            "agentic_accuracy": 0.6,
            "manifest": manifest,
        }
        (tmp_path / "Model_A_oe.json").write_text(json.dumps(oe))
        (tmp_path / "Model_A_agentic.json").write_text(json.dumps(ag))
        results = load_experiment_results(str(tmp_path), str(config_path))
        assert len(results) == 1
        assert results[0]["label"] == "Model A"
        assert results[0]["oe_passk"] == 0.5
        assert results[0]["agentic_acc"] == 0.6

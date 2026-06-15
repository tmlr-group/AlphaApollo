"""Tests for run_multi_model_exp.py — multi-model experiment harness.

CRITICAL: Do NOT import alphaapollo at module level — triggers ray.
Import run_multi_model_exp functions inside test functions.
"""
import json
import os
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


class TestLoadModelsConfig:
    def test_config_merge_overrides(self, sample_models_yaml):
        """Global defaults merged with per-model overrides; Model B gets n_samples=2."""
        from run_multi_model_exp import load_models_config
        global_cfg, models = load_models_config(sample_models_yaml)
        assert global_cfg["n_samples"] == 4
        assert models[0]["config"]["n_samples"] == 4  # Model A: global default
        assert models[1]["config"]["n_samples"] == 2  # Model B: override
        assert models[0]["label"] == "Model A"
        assert models[1]["path"] == "checkpoints/model_b/"

    def test_config_preserves_ks(self, sample_models_yaml):
        """ks list preserved through merge."""
        from run_multi_model_exp import load_models_config
        _, models = load_models_config(sample_models_yaml)
        assert models[0]["config"]["ks"] == [1, 4]


class TestSanitizeLabel:
    def test_spaces_to_underscores(self):
        from run_multi_model_exp import sanitize_label
        assert sanitize_label("Model A") == "Model_A"

    def test_slashes_to_dashes(self):
        from run_multi_model_exp import sanitize_label
        assert sanitize_label("RL/step-500") == "RL-step-500"


class TestShouldSkipModel:
    def test_resume_skip_both_exist(self, tmp_path):
        """Skip when both _oe.json and _agentic.json exist for eval_type=both."""
        from run_multi_model_exp import should_skip_model
        (tmp_path / "Model_A_oe.json").write_text("{}")
        (tmp_path / "Model_A_agentic.json").write_text("{}")
        assert should_skip_model(tmp_path, "Model A", "both") is True

    def test_resume_partial_not_skip(self, tmp_path):
        """Do NOT skip when only _oe.json exists for eval_type=both."""
        from run_multi_model_exp import should_skip_model
        (tmp_path / "Model_A_oe.json").write_text("{}")
        assert should_skip_model(tmp_path, "Model A", "both") is False

    def test_resume_skip_oe_only(self, tmp_path):
        """Skip when _oe.json exists for eval_type=oe."""
        from run_multi_model_exp import should_skip_model
        (tmp_path / "Model_A_oe.json").write_text("{}")
        assert should_skip_model(tmp_path, "Model A", "oe") is True


class TestBuildManifest:
    def test_manifest_fields(self, tmp_path):
        """Manifest contains all D-15 required fields."""
        from run_multi_model_exp import build_manifest
        # Create a small file to hash
        test_file = tmp_path / "test.parquet"
        test_file.write_bytes(b"fake parquet data")
        cfg = {
            "temperature": 0.6, "n_samples": 4, "seed": 0,
            "dataset_path": str(test_file),
            "prompt_template": "examples/configs/test_medical_oe_passk.yaml",
            "ks": [1, 4],
        }
        manifest = build_manifest(cfg, "checkpoints/model_a/", "oe")
        assert manifest["temperature"] == 0.6
        assert manifest["n_samples"] == 4
        assert manifest["eval_type"] == "oe"
        assert manifest["model_path"] == "checkpoints/model_a/"
        assert len(manifest["dataset_version_hash"]) == 32  # md5 hex digest

    def test_dataset_hash_deterministic(self, tmp_path):
        """Same file content produces same hash."""
        from run_multi_model_exp import build_manifest
        f1 = tmp_path / "a.parquet"
        f2 = tmp_path / "b.parquet"
        f1.write_bytes(b"identical content")
        f2.write_bytes(b"identical content")
        m1 = build_manifest({"dataset_path": str(f1)}, "", "oe")
        m2 = build_manifest({"dataset_path": str(f2)}, "", "oe")
        assert m1["dataset_version_hash"] == m2["dataset_version_hash"]


class TestSubprocessArgs:
    @patch("subprocess.run")
    def test_subprocess_oe_args(self, mock_run, tmp_path):
        """OE eval subprocess called with correct alphaapollo-test args."""
        from run_multi_model_exp import run_oe_eval
        mock_run.return_value = MagicMock(returncode=0)
        # Mock eval_oe_passk to avoid actual file read
        with patch("run_multi_model_exp.run_eval_oe_passk", return_value={"pass_at_k": {}}):
            cfg = {
                "oe_base_config": "examples/configs/test_medical_oe_passk.yaml",
                "n_samples": 4,
                "temperature": 0.6,
                "dataset_path": "data/test.parquet",
                "ks": [1, 4],
            }
            run_oe_eval("checkpoints/model_a/", tmp_path, "Model A", cfg)
        args = mock_run.call_args[0][0]
        assert args[0] == "alphaapollo-test"
        assert "--config" in args
        assert "model.path=checkpoints/model_a/" in args
        assert "data.n_samples=4" in args
        assert "data.save2json=false" in args

    @patch("subprocess.run")
    def test_subprocess_agentic_args(self, mock_run, tmp_path):
        """Agentic eval subprocess called with correct args."""
        from run_multi_model_exp import run_agentic_eval
        mock_run.return_value = MagicMock(returncode=0)
        with patch("run_multi_model_exp.compute_agentic_accuracy", return_value=0.5):
            cfg = {
                "agentic_base_config": "examples/configs/test_medical.yaml",
                "n_samples": 4,
                "temperature": 0.6,
                "dataset_path": "data/test.parquet",
                "ks": [],
            }
            run_agentic_eval("checkpoints/model_a/", tmp_path, "Model A", cfg)
        args = mock_run.call_args[0][0]
        assert args[0] == "alphaapollo-test"
        assert "model.path=checkpoints/model_a/" in args


class TestAgenticAccuracy:
    def test_agentic_accuracy_mixed(self, minimal_rewards_parquet):
        """Agentic accuracy = fraction of questions with any correct sample."""
        from run_multi_model_exp import compute_agentic_accuracy
        acc = compute_agentic_accuracy(minimal_rewards_parquet)
        # q001: 3/4 correct -> True; q002: 0/4 -> False; q003: 2/4 -> True
        assert acc == pytest.approx(2 / 3)

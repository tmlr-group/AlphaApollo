"""Canonical training CLI recipe contracts after retiring Apollo launch aliases."""

import os
import subprocess
import sys

import pytest
from omegaconf import OmegaConf


def _inspect(*arguments):
    env = dict(os.environ, HYDRA_FULL_ERROR="1")
    result = subprocess.run(
        [sys.executable, "-m", "alphacore_cli.off_policy", *arguments, "--cfg", "job"],
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    )
    assert result.returncode == 0, result.stderr
    return OmegaConf.create(result.stdout)


def test_packaged_dpo_recipe_uses_canonical_training_namespace():
    config = _inspect("--config-name", "dpo")
    assert config.alphahebe.off_policy_algo == "dpo"
    assert config.alphahebe.dpo.loss_type == "sigmoid"
    assert config.alphahebe.dpo.beta == pytest.approx(0.1)
    assert config.model.path is None
    assert config.data.train_files is None
    assert "dpo" not in config.data
    assert config.data.micro_batch_size_per_gpu % 2 == 0
    assert config.data.use_dynamic_bsz is False


@pytest.mark.parametrize("option", ["--config-path", "-cp", "--config-dir", "-cd"])
@pytest.mark.parametrize("joined", [False, True])
def test_custom_recipe_and_explicit_values_are_not_rewritten(option, joined, tmp_path):
    recipe = tmp_path / "custom.yaml"
    recipe.write_text(
        "alphahebe:\n  off_policy_algo: dpo\n  dpo:\n    beta: 0.7\n"
        "alphaapollo:\n  run_name: caller-owned\nmodel:\n  path: explicit-model\n",
        encoding="utf-8",
    )
    location = [f"{option}={tmp_path}"] if joined else [option, str(tmp_path)]
    config = _inspect(*location, "--config-name", "custom", "alphahebe.dpo.beta=0.2")
    assert config.alphahebe.off_policy_algo == "dpo"
    assert config.alphahebe.dpo.beta == pytest.approx(0.2)
    assert config.alphaapollo.run_name == "caller-owned"
    assert config.model.path == "explicit-model"


def test_packaged_recipe_honors_explicit_model_data_and_dpo_options():
    config = _inspect(
        "--config-name=dpo",
        "alphahebe.dpo.beta=0.2",
        "model.path=explicit-model",
        "data.train_files=[first.parquet,second.parquet]",
    )
    assert config.alphahebe.dpo.beta == pytest.approx(0.2)
    assert config.model.path == "explicit-model"
    assert list(config.data.train_files) == ["first.parquet", "second.parquet"]

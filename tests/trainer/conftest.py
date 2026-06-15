"""Shared pytest fixtures for Phase 14 trainer tests.

CRITICAL: Do NOT import alphaapollo.core, verl, ray, or torch at module level.
RayPPOTrainer imports ray/GPU deps. All trainer code is accessed via MagicMock stubs.
"""
import os
import pytest
from unittest.mock import MagicMock, patch
from omegaconf import OmegaConf


@pytest.fixture
def minimal_trainer_config(tmp_path):
    """Minimal OmegaConf DictConfig that satisfies RayPPOTrainer attribute lookups."""
    return OmegaConf.create({
        "trainer": {
            "test_freq": 100,
            "oe_freq": 200,
            "validate_log_path": str(tmp_path / "validate_log.csv"),
            "val_before_train": True,
            "val_only": False,
        },
        "data": {
            "oe_val_files": "data/medical/test_oe.parquet",
            "val_batch_size": 32,
            "dataloader_num_workers": 0,
        },
        "actor_rollout_ref": {
            "rollout": {
                "val_kwargs": {
                    "n": 4,
                    "do_sample": True,
                    "temperature": 0.7,
                }
            }
        },
    })


@pytest.fixture
def mock_trainer(minimal_trainer_config):
    """MagicMock RayPPOTrainer with the attributes _validate_oe() and fit() need.

    Does NOT instantiate the real RayPPOTrainer — avoids ray/GPU imports.
    Use this as `trainer` in unit tests that call _validate_oe() or _append_validate_csv() directly.
    """
    trainer = MagicMock()
    trainer.config = minimal_trainer_config
    trainer.global_steps = 0
    trainer.oe_val_dataloader = MagicMock()
    trainer.oe_val_envs = MagicMock()
    trainer.val_reward_fn = MagicMock()
    trainer.traj_collector = MagicMock()
    trainer.actor_rollout_wg = MagicMock()
    trainer.tokenizer = MagicMock()
    trainer.tokenizer.eos_token_id = 2
    trainer.tokenizer.pad_token_id = 0
    return trainer


@pytest.fixture
def fake_reward_tensor():
    """Minimal reward tensor shaped (8,) representing 2 questions x 4 samples."""
    import torch
    # 2 questions, 4 samples each: all correct for question 0, none correct for question 1
    return torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])


@pytest.fixture
def tmp_csv_path(tmp_path):
    """Absolute path to a temp CSV file that does not exist yet."""
    return str(tmp_path / "validate_log.csv")

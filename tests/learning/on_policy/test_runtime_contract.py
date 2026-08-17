"""Pinned-verl contracts for rollout generation, reward, and configuration."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
DataProto = pytest.importorskip("verl").DataProto

collector_module = import_module("alphaapollo.learning.on_policy.rollout.collector")
episode_module = import_module("alphaapollo.learning.on_policy.reward_manager.episode")
penalty_module = import_module("alphaapollo.learning.on_policy.reward_manager.penalty")

TrajectoryCollector = collector_module.TrajectoryCollector
EpisodeRewardManager = episode_module.EpisodeRewardManager


def _object_array(*values):
    array = np.empty(len(values), dtype=object)
    array[:] = values
    return array


def _rollout_output() -> DataProto:
    return DataProto.from_single_dict(
        {
            "prompts": torch.tensor([[0, 11]], dtype=torch.long),
            "responses": torch.tensor([[12, 0]], dtype=torch.long),
            "input_ids": torch.tensor([[0, 11, 12, 0]], dtype=torch.long),
            "attention_mask": torch.tensor([[0, 1, 1, 0]], dtype=torch.long),
            "position_ids": torch.tensor([[0, 0, 1, 0]], dtype=torch.long),
            "rollout_log_probs": torch.tensor([[-0.25, 0.0]]),
            "rm_scores": torch.zeros(1, 2),
            "uid": _object_array("group-1"),
            "traj_uid": _object_array("trajectory-1"),
            "data_source": _object_array("test"),
        }
    )


def test_assemble_step_dataproto_preserves_padding_contract() -> None:
    token = SimpleNamespace(token_ids=[12, 13], log_probs=[-0.25, -0.5])
    result = collector_module.assemble_step_dataproto(
        [[10, 11]],
        [token],
        uids=["group-1"],
        traj_uids=["trajectory-1"],
        data_sources=["test"],
        pad_id=0,
        max_prompt_len=3,
        max_resp_len=3,
    )

    assert result.batch["prompts"].tolist() == [[0, 10, 11]]
    assert result.batch["responses"].tolist() == [[12, 13, 0]]
    assert result.batch["attention_mask"].tolist() == [[0, 1, 1, 1, 1, 0]]
    assert result.batch["rollout_log_probs"].tolist() == [[-0.25, -0.5, 0.0]]


def test_rollout_without_recorder_returns_generated_batch() -> None:
    config = SimpleNamespace(
        actor_rollout_ref=SimpleNamespace(model=SimpleNamespace(path="test/model"))
    )

    class StubCollector(TrajectoryCollector):
        def _generate_step_uncaptured(self, batch, *, validate):
            assert validate is True
            return _rollout_output()

    collector = StubCollector(config, tokenizer=None)
    input_batch = DataProto.from_single_dict(
        {
            "dummy_tensor": torch.zeros(1, 1),
            "raw_prompt_ids": _object_array([10, 11]),
            "uid": _object_array("group-1"),
        }
    )

    output = collector.generate_step(input_batch, validate=True)

    assert output.batch["responses"].tolist() == [[12, 0]]
    assert "inference_capture_manifest" not in output.meta_info
    assert "inference_capture_manifest" not in output.non_tensor_batch


def test_episode_reward_and_invalid_action_penalty_handle_empty_response() -> None:
    data = DataProto.from_single_dict(
        {
            "prompts": torch.tensor([[1, 2], [1, 2]], dtype=torch.long),
            "responses": torch.tensor([[3, 0], [0, 0]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]]),
            "episode_rewards": np.array([2.0, 3.0]),
            "episode_lengths": np.array([4.0, 0.0]),
            "data_source": _object_array("test", "test"),
        }
    )
    manager = EpisodeRewardManager(
        tokenizer=SimpleNamespace(), num_examine=0, normalize_by_length=True
    )
    reward = manager(data)

    assert reward.tolist() == [[0.5, 0.0], [0.0, 0.0]]

    data.batch["token_level_scores"] = reward.clone()
    data.batch["step_rewards"] = torch.zeros(2, 1)
    data.non_tensor_batch["is_action_valid"] = np.array([False, False])
    penalized, result_metrics = penalty_module.apply_invalid_action_penalty(data, 0.1)

    assert penalized.batch["token_level_scores"][0, 0].item() == pytest.approx(0.4)
    assert penalized.batch["token_level_scores"][1].tolist() == [0.0, 0.0]
    assert penalized.batch["step_rewards"][:, 0].tolist() == pytest.approx([-0.1, 0.0])
    assert result_metrics == {"episode/valid_action_ratio": 0.0}


def test_sokoban_config_resolves_against_pinned_verl() -> None:
    repository = Path(__file__).parents[3]
    env = {
        **os.environ,
        "AA_MODEL_PATH": "Qwen/Qwen2.5-0.5B-Instruct",
        "AA_TRAIN_FILES": "/tmp/train.parquet",
        "AA_VAL_FILES": "/tmp/val.parquet",
    }
    verl_path = str(repository / "third_party" / "verl")
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (verl_path, env.get("PYTHONPATH")) if value
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphaapollo.learning.on_policy.main_on_policy",
            "--cfg",
            "job",
        ],
        cwd=repository,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined[:4000]
    assert "env_name: sokoban" in combined


@pytest.mark.parametrize(
    ("task", "train_batch_size", "val_batch_size", "rollout_n"),
    [
        ("alfworld", 8, 8, 4),
        ("search", 32, 64, 5),
        ("sokoban", 8, 8, 8),
        ("webshop", 4, 4, 4),
    ],
)
def test_environment_training_recipe_resolves_against_pinned_verl(
    task: str,
    train_batch_size: int,
    val_batch_size: int,
    rollout_n: int,
) -> None:
    repository = Path(__file__).parents[3]
    env = {
        **os.environ,
        "AA_MODEL_PATH": "Qwen/Qwen2.5-0.5B-Instruct",
        "AA_TRAIN_FILES": "/tmp/train.parquet",
        "AA_VAL_FILES": "/tmp/val.parquet",
    }
    verl_path = str(repository / "third_party" / "verl")
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (verl_path, env.get("PYTHONPATH")) if value
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alphaapollo.learning.on_policy.main_on_policy",
            "--config-dir",
            str(repository / "examples" / task / "configs"),
            "--config-name",
            "train",
            "--cfg",
            "job",
        ],
        cwd=repository,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined[:4000]
    config = yaml.safe_load(result.stdout)
    assert config["env"]["env_name"] == task
    assert config["env"]["rollout"]["n"] == rollout_n
    assert config["data"]["train_batch_size"] == train_batch_size
    assert config["data"]["val_batch_size"] == val_batch_size


def test_split_validity_signals_survive_rollout_collection() -> None:
    batch = SimpleNamespace(non_tensor_batch={})
    infos = [
        {
            "is_action_valid": 0,
            "is_response_format_valid": 0,
            "is_env_action_valid": 1,
        },
        {
            "is_action_valid": 0,
            "is_response_format_valid": 1,
            "is_env_action_valid": 0,
        },
    ]

    collector_module._attach_action_validity_signals(batch, infos, batch_size=2)

    np.testing.assert_array_equal(batch.non_tensor_batch["is_action_valid"], [0, 0])
    np.testing.assert_array_equal(batch.non_tensor_batch["is_response_format_valid"], [0, 1])
    np.testing.assert_array_equal(batch.non_tensor_batch["is_env_action_valid"], [1, 0])


def test_legacy_environment_keeps_combined_validity_default() -> None:
    batch = SimpleNamespace(non_tensor_batch={})

    collector_module._attach_action_validity_signals(batch, [{}, {}], batch_size=2)

    np.testing.assert_array_equal(batch.non_tensor_batch["is_action_valid"], [1, 1])
    assert "is_response_format_valid" not in batch.non_tensor_batch
    assert "is_env_action_valid" not in batch.non_tensor_batch


def _rollout_row(traj_uid: str) -> dict:
    return {
        "active_masks": True,
        "traj_uid": traj_uid,
        "prompts": torch.tensor([1, 2], dtype=torch.long),
        "attention_mask": torch.tensor([1, 1, 1], dtype=torch.long),
        "rm_scores": torch.zeros(1),
    }


def test_gather_preserves_per_trajectory_success_separately_from_batch_rate() -> None:
    collector = object.__new__(TrajectoryCollector)
    collector.config = {"alphaapollo": {"normalize_by_length": False}}
    trajectories = [
        [_rollout_row("success"), _rollout_row("success")],
        [_rollout_row("failure")],
    ]

    output = collector.gather_rollout_data(
        total_batch_list=trajectories,
        episode_rewards=np.array([1.0, 0.7]),
        episode_lengths=np.array([2.0, 1.0]),
        success={"success_rate": np.array([1.0, 0.0])},
        traj_uid=np.array(["success", "failure"], dtype=object),
        tool_callings=np.zeros(2),
    )

    np.testing.assert_array_equal(
        output.non_tensor_batch["is_success_terminal"],
        [1.0, 1.0, 0.0],
    )
    np.testing.assert_array_equal(
        output.non_tensor_batch["success_rate"],
        [0.5, 0.5, 0.5],
    )

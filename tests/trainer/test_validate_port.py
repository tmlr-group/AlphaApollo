"""GPU-free structural test for AlphaApolloRayPPOTrainer._validate() seam (TRAINER-05).

Two test functions:
  1. test_validate_seam_present: source-level inspection of _validate() — no instantiation,
     no Ray, no GPU. Asserts multi_turn_loop / is_train=False / self.val_envs are present,
     and that NotImplementedError / generate_sequences are absent.
  2. test_episode_metrics_merged: construct a small synthetic DataProto with traj_uid +
     tool_call_count + success, call compute_episode_metrics, assert the episode/* keys are
     returned correctly. Proves the aggregation helper the ported _validate() relies on works.

No GPU, no Ray, no live model required.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from verl import DataProto
from alphaapollo.learning.on_policy.metrics import compute_episode_metrics
from alphaapollo.learning.on_policy.trainer import AlphaApolloRayPPOTrainer


# ---------------------------------------------------------------------------
# Test 1: source-level inspection of _validate() seam
# ---------------------------------------------------------------------------

def test_validate_seam_present():
    """_validate() must call multi_turn_loop with is_train=False on self.val_envs.

    Inspects the source code of AlphaApolloRayPPOTrainer._validate directly
    (import-safe, no instantiation). Asserts:
      - 'multi_turn_loop' is present
      - 'is_train=False' is present
      - 'self.val_envs' is present
      - 'NotImplementedError' is absent (stub was removed)
      - 'actor_rollout_wg.generate_sequences' is absent (rollout seam was swapped)
    """
    src = inspect.getsource(AlphaApolloRayPPOTrainer._validate)

    assert "multi_turn_loop" in src, (
        "_validate() must call self.traj_collector.multi_turn_loop; seam not found"
    )
    assert "is_train=False" in src, (
        "_validate() must pass is_train=False to multi_turn_loop"
    )
    assert "self.val_envs" in src, (
        "_validate() must pass envs=self.val_envs to multi_turn_loop"
    )
    assert "NotImplementedError" not in src, (
        "_validate() stub was not removed; NotImplementedError still present"
    )
    assert "actor_rollout_wg.generate_sequences" not in src, (
        "_validate() still contains actor_rollout_wg.generate_sequences; rollout seam not swapped"
    )


# ---------------------------------------------------------------------------
# Test 2: compute_episode_metrics aggregation helper
# ---------------------------------------------------------------------------

def _build_episode_dataproto(
    n: int = 6,
    n_trajs: int = 3,
    tool_call_mean: float = 2.5,
    success_rate: float = 0.5,
) -> DataProto:
    """Build a minimal synthetic DataProto as multi_turn_loop would return it.

    Mirrors the DataProto construction style from test_dataproto_format.py.
    Each 'row' is one env step; multiple rows share the same traj_uid.
    """
    rng = np.random.default_rng(42)

    traj_uids = np.array(
        [f"traj-{i % n_trajs}" for i in range(n)], dtype=object
    )
    # tool_call_count: per-step scalar counts (same count per traj for simplicity)
    tool_call_count = np.array(
        [int(tool_call_mean) for _ in range(n)], dtype=np.int64
    ).astype(float)
    # success: boolean flags; first half True, second half False -> mean = 0.5
    success = np.array([i < n // 2 for i in range(n)], dtype=object)

    dummy_tensor = torch.zeros(n, 1)
    batch = DataProto(
        batch=TensorDict({"_dummy": dummy_tensor}, batch_size=[n]),
        non_tensor_batch={
            "traj_uid": traj_uids,
            "tool_call_count": tool_call_count,
            "success": success,
        },
    )
    return batch


def test_episode_metrics_merged():
    """compute_episode_metrics returns episode/num_trajectories, tool_call_count, success_rate.

    Constructs a small synthetic DataProto and calls compute_episode_metrics to verify:
      - episode/num_trajectories == number of distinct traj_uid values
      - episode/tool_call_count == mean of tool_call_count field
      - episode/success_rate == mean of success field (cast to float)
    This is the aggregation helper _validate() merges into its metric_dict (D-08).
    """
    n = 6
    n_trajs = 3
    tool_call_mean = 2.0
    batch = _build_episode_dataproto(
        n=n, n_trajs=n_trajs, tool_call_mean=tool_call_mean, success_rate=0.5
    )

    metrics = compute_episode_metrics(batch)

    assert "episode/num_trajectories" in metrics, (
        "compute_episode_metrics must emit episode/num_trajectories when traj_uid present"
    )
    assert "episode/tool_call_count" in metrics, (
        "compute_episode_metrics must emit episode/tool_call_count when tool_call_count present"
    )
    assert "episode/success_rate" in metrics, (
        "compute_episode_metrics must emit episode/success_rate when success present"
    )

    assert metrics["episode/num_trajectories"] == n_trajs, (
        f"Expected {n_trajs} distinct trajectories, got {metrics['episode/num_trajectories']}"
    )
    assert abs(metrics["episode/tool_call_count"] - tool_call_mean) < 1e-5, (
        f"Expected tool_call_count mean {tool_call_mean}, got {metrics['episode/tool_call_count']}"
    )
    # success: first 3 of 6 rows are True -> mean = 0.5
    assert abs(metrics["episode/success_rate"] - 0.5) < 1e-5, (
        f"Expected success_rate 0.5, got {metrics['episode/success_rate']}"
    )


def test_episode_metrics_live_rollout_keys():
    """compute_episode_metrics works on the LIVE rollout key spellings.

    Regression guard: the multi-turn rollout writes ``tool_callings`` and ``success_rate``
    into non_tensor_batch (rollout_loop.py / env_manager.py), NOT the legacy ``tool_call_count``
    / ``success`` spellings. The first real GPU baseline run produced null success_rate /
    tool_call_count because the helper only read the legacy keys. This locks in the
    both-spellings fix so a real training batch yields populated episode metrics.
    """
    n = 8
    batch = DataProto.from_single_dict(
        {
            "dummy": torch.zeros(n, 2),
            "traj_uid": np.array([f"t{i % 4}" for i in range(n)], dtype=object),
            "tool_callings": np.array(
                [1.0, 2.0, 0.0, 3.0, 1.0, 2.0, 0.0, 3.0], dtype=np.float32
            ),
            # success_rate is a batch-mean win rate broadcast to every row (rollout_loop.py)
            "success_rate": np.array([0.5] * n, dtype=np.float32),
            "DigitalLearningGmbH/MATH-lighteval_success_rate": np.array(
                [0.5] * n, dtype=np.float32
            ),
        }
    )

    metrics = compute_episode_metrics(batch)

    assert metrics["episode/num_trajectories"] == 4
    assert abs(metrics["episode/tool_call_count"] - 1.5) < 1e-5, (
        f"Expected mean tool_callings 1.5, got {metrics.get('episode/tool_call_count')}"
    )
    assert abs(metrics["episode/success_rate"] - 0.5) < 1e-5, (
        f"Expected success_rate 0.5 from live 'success_rate' key, got {metrics.get('episode/success_rate')}"
    )


def test_episode_metrics_absent_safe():
    """compute_episode_metrics returns empty dict when non_tensor_batch has no known keys.

    Single-turn proof: if traj_uid/tool_call_count/success are absent, no KeyError occurs
    and the returned dict is empty — guaranteeing the absent-safe contract (D-08).
    """
    dummy_tensor = torch.zeros(4, 1)
    batch = DataProto(
        batch=TensorDict({"_dummy": dummy_tensor}, batch_size=[4]),
        non_tensor_batch={"uid": np.array(["a", "b", "c", "d"], dtype=object)},
    )
    metrics = compute_episode_metrics(batch)
    assert metrics == {}, (
        "compute_episode_metrics must return empty dict when known keys are absent"
    )

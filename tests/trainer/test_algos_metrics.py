# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for alphaapollo.learning.on_policy.reward_manager.penalty and
alphaapollo.learning.on_policy.metrics.

Tests operate on synthetic in-memory DataProto (no GPU, no network, no file I/O).
DataProto construction follows the idiom from tests/poc-scaffold/test_dataproto_format.py.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from alphaapollo.learning.on_policy.reward_manager import penalty as algos
from alphaapollo.learning.on_policy import metrics
from verl import DataProto


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_penalty_batch(
    is_action_valid: list[int],
    prompt_len: int = 3,
    resp_len: int = 5,
    coef: float = 0.1,
    include_step_rewards: bool = False,
) -> DataProto:
    """Build a synthetic DataProto for apply_invalid_action_penalty tests.

    All attention_mask entries are 1 (full sequence valid), so valid_response_length
    == resp_len and the penalty lands on index resp_len - 1.
    """
    batch_size = len(is_action_valid)
    prompts = torch.zeros(batch_size, prompt_len, dtype=torch.long)
    attn = torch.ones(batch_size, prompt_len + resp_len, dtype=torch.long)
    scores = torch.zeros(batch_size, resp_len)

    tensors: dict = {
        "prompts": prompts,
        "attention_mask": attn,
        "token_level_scores": scores,
    }
    if include_step_rewards:
        tensors["step_rewards"] = torch.zeros(batch_size, 1)

    data = DataProto.from_single_dict({
        **tensors,
        "is_action_valid": np.array(is_action_valid, dtype=object),
    })
    return data


# ---------------------------------------------------------------------------
# apply_invalid_action_penalty tests
# ---------------------------------------------------------------------------

def test_penalty_subtracts_from_invalid_row_only():
    """Invalid action row gets penalty on last valid response token; valid row is unchanged."""
    data = _build_penalty_batch(is_action_valid=[1, 0])
    result, _ = algos.apply_invalid_action_penalty(data, invalid_action_penalty_coef=0.1)

    # Row 0 (valid): all scores should remain 0.0
    assert torch.allclose(
        result.batch["token_level_scores"][0],
        torch.zeros(5),
    ), "Valid-action row should not be modified"

    # Row 1 (invalid): last position should be -0.1
    last_pos = result.batch["token_level_scores"][1, -1].item()
    assert abs(last_pos - (-0.1)) < 1e-5, f"Expected -0.1 at last response pos, got {last_pos}"


def test_penalty_valid_action_ratio_half():
    """is_action_valid=[1, 0] returns valid_action_ratio == 0.5 in metrics."""
    data = _build_penalty_batch(is_action_valid=[1, 0])
    _, m = algos.apply_invalid_action_penalty(data, invalid_action_penalty_coef=0.1)

    assert m == {"episode/valid_action_ratio": 0.5}, f"Unexpected metrics: {m}"


def test_penalty_all_valid_leaves_scores_unchanged():
    """All-valid batch returns valid_action_ratio == 1.0 and leaves scores unchanged."""
    data = _build_penalty_batch(is_action_valid=[1, 1])
    result, m = algos.apply_invalid_action_penalty(data, invalid_action_penalty_coef=0.1)

    assert torch.allclose(result.batch["token_level_scores"], torch.zeros(2, 5)), (
        "All-valid batch: token_level_scores must not be modified"
    )
    assert m["episode/valid_action_ratio"] == 1.0


def test_penalty_step_rewards_decremented_when_present():
    """When step_rewards is in batch, invalid row's step_reward is decremented by coef."""
    data = _build_penalty_batch(is_action_valid=[1, 0], include_step_rewards=True)
    result, _ = algos.apply_invalid_action_penalty(data, invalid_action_penalty_coef=0.1)

    # Row 0 (valid): step_rewards[0] must be 0.0
    assert result.batch["step_rewards"][0].item() == pytest.approx(0.0, abs=1e-5), (
        "Valid row step_rewards should not be decremented"
    )
    # Row 1 (invalid): step_rewards[1] must be -0.1
    assert result.batch["step_rewards"][1].item() == pytest.approx(-0.1, abs=1e-5), (
        "Invalid row step_rewards should be decremented by coef"
    )


def test_penalty_no_step_rewards_no_error():
    """When step_rewards is absent from batch, function raises no error."""
    data = _build_penalty_batch(is_action_valid=[1, 0], include_step_rewards=False)
    # Must not raise
    result, m = algos.apply_invalid_action_penalty(data, invalid_action_penalty_coef=0.1)
    assert "step_rewards" not in result.batch.keys()


# ---------------------------------------------------------------------------
# compute_episode_metrics tests
# ---------------------------------------------------------------------------

def _build_metrics_batch(non_tensor: dict) -> DataProto:
    """Build a minimal DataProto with only non_tensor_batch fields set."""
    # DataProto.from_single_dict requires at least one tensor key, so add a dummy
    n = max((len(v) for v in non_tensor.values()), default=1)
    base = {"_dummy": torch.zeros(n)}
    for k, v in non_tensor.items():
        base[k] = np.asarray(v, dtype=object)
    return DataProto.from_single_dict(base)


def test_metrics_empty_on_single_turn_batch():
    """Single-turn batch with no episode fields returns empty dict (absent-safe, D-05)."""
    data = _build_metrics_batch({})
    result = metrics.compute_episode_metrics(data)
    assert result == {}, f"Expected empty dict, got {result}"


def test_metrics_traj_uid_num_trajectories():
    """traj_uid=['a','a','b'] yields num_trajectories == 2."""
    data = _build_metrics_batch({"traj_uid": np.array(["a", "a", "b"], dtype=object)})
    result = metrics.compute_episode_metrics(data)
    assert result == {"episode/num_trajectories": 2}, f"Unexpected: {result}"


def test_metrics_tool_call_count_mean():
    """tool_call_count=[1,3] yields tool_call_count == 2.0."""
    data = _build_metrics_batch({"tool_call_count": np.array([1, 3], dtype=object)})
    result = metrics.compute_episode_metrics(data)
    assert result == {"episode/tool_call_count": 2.0}, f"Unexpected: {result}"


def test_metrics_success_rate():
    """success=[True, False] yields success_rate == 0.5."""
    data = _build_metrics_batch({"success": np.array([True, False], dtype=object)})
    result = metrics.compute_episode_metrics(data)
    assert result == {"episode/success_rate": 0.5}, f"Unexpected: {result}"


def test_metrics_all_keys_present():
    """All three keys present: dict has all three; missing-key paths are skipped."""
    data = _build_metrics_batch({
        "traj_uid": np.array(["a", "b"], dtype=object),
        "tool_call_count": np.array([2, 4], dtype=object),
        "success": np.array([True, True], dtype=object),
    })
    result = metrics.compute_episode_metrics(data)
    assert "episode/num_trajectories" in result
    assert "episode/tool_call_count" in result
    assert "episode/success_rate" in result
    assert result["episode/num_trajectories"] == 2
    assert result["episode/tool_call_count"] == 3.0
    assert result["episode/success_rate"] == 1.0


def test_metrics_missing_key_is_skipped_no_keyerror():
    """Only present keys are emitted; absent keys produce no error and no default value."""
    data = _build_metrics_batch({"success": np.array([True, False], dtype=object)})
    result = metrics.compute_episode_metrics(data)
    assert "episode/num_trajectories" not in result
    assert "episode/tool_call_count" not in result
    assert "episode/success_rate" in result

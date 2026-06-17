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

"""Unit tests for alphaapollo.trainer.baseline_capture.dump_baseline_step (BASE-01).

CPU-only: builds small DataProto fixtures via DataProto.from_single_dict (mirrors
alphaapollo/trainer/tests/test_validate_port.py fixture style) — no GPU, no Ray,
no live training. Verifies the four <behavior> contracts from the 07-02 plan:
  1. metrics.json per-step entries contain step/reward_mean/success_rate/
     tool_call_count/num_trajectories.
  2. batch_{step}.pt is torch.load-able with response_mask/advantages/
     token_level_scores keys present verbatim when the batch has them.
  3. batch_{step}.pt records a schema dict (shape/dtype per field) plus
     traj_uid_count == len(set(non_tensor_batch["traj_uid"])).
  4. Absent-safe: a batch lacking response_mask/advantages/token_level_scores
     does not raise; the metrics entry simply omits the absent keys and the
     dump writes a schema-only payload (mirrors compute_episode_metrics).
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest
import torch

from verl import DataProto

from alphaapollo.trainer.baseline_capture import dump_baseline_step

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _build_full_batch(n: int = 8, n_trajs: int = 4, resp_len: int = 4) -> DataProto:
    """A post-compute_advantage-shaped batch: response_mask/advantages/token_level_scores
    present, plus traj_uid/tool_call_count/success non-tensor fields (multi-turn proof)."""
    response_mask = torch.ones(n, resp_len)
    advantages = torch.randn(n, resp_len)
    token_level_scores = torch.rand(n, resp_len)
    traj_uids = np.array([f"traj-{i % n_trajs}" for i in range(n)], dtype=object)
    tool_call_count = np.array([2.0 for _ in range(n)], dtype=np.float64)
    success = np.array([i < n // 2 for i in range(n)], dtype=object)

    return DataProto.from_single_dict(
        {
            "response_mask": response_mask,
            "advantages": advantages,
            "token_level_scores": token_level_scores,
            "traj_uid": traj_uids,
            "tool_call_count": tool_call_count,
            "success": success,
        }
    )


def _build_single_turn_batch(n: int = 4) -> DataProto:
    """A single-turn batch lacking response_mask/advantages/token_level_scores AND
    traj_uid/tool_call_count/success — mirrors compute_episode_metrics' absent-safe
    single-turn proof fixture (test_validate_port.test_episode_metrics_absent_safe)."""
    dummy = torch.zeros(n, 1)
    return DataProto.from_single_dict({"_dummy": dummy})


def test_dump_baseline_step_writes_metrics_entry(tmp_path):
    """metrics.json gets a per-step list entry with step/reward_mean/success_rate/
    tool_call_count/num_trajectories keys (behavior 1)."""
    out_dir = str(tmp_path / "baseline")
    batch = _build_full_batch()

    dump_baseline_step(batch, step_metrics={"actor/pg_loss": 0.5}, out_dir=out_dir, step=0)

    metrics_path = os.path.join(out_dir, "metrics.json")
    assert os.path.exists(metrics_path), "dump_baseline_step must create out_dir/metrics.json"

    with open(metrics_path, encoding="utf-8") as f:
        entries = json.load(f)

    assert isinstance(entries, list) and len(entries) == 1
    entry = entries[0]
    for key in ("step", "reward_mean", "success_rate", "tool_call_count", "num_trajectories"):
        assert key in entry, f"metrics.json entry missing key {key!r}: {entry}"

    assert entry["step"] == 0
    assert isinstance(entry["reward_mean"], float)
    assert entry["success_rate"] == pytest.approx(0.5)
    assert entry["tool_call_count"] == pytest.approx(2.0)
    assert entry["num_trajectories"] == 4


def test_dump_baseline_step_appends_across_steps(tmp_path):
    """Successive calls read-modify-write metrics.json as a growing list (not overwrite)."""
    out_dir = str(tmp_path / "baseline")
    batch = _build_full_batch()

    dump_baseline_step(batch, step_metrics={}, out_dir=out_dir, step=0)
    dump_baseline_step(batch, step_metrics={}, out_dir=out_dir, step=1)

    with open(os.path.join(out_dir, "metrics.json"), encoding="utf-8") as f:
        entries = json.load(f)

    assert [e["step"] for e in entries] == [0, 1]


def test_dump_baseline_step_writes_loadable_batch_pt_with_named_fields(tmp_path):
    """batch_{step}.pt is torch.load-able and its keys include response_mask/advantages/
    token_level_scores verbatim, plus a schema dict and traj_uid_count (behaviors 2 + 3)."""
    out_dir = str(tmp_path / "baseline")
    batch = _build_full_batch(n=8, n_trajs=4, resp_len=4)

    dump_baseline_step(batch, step_metrics={}, out_dir=out_dir, step=0)

    batch_path = os.path.join(out_dir, "batch_0.pt")
    assert os.path.exists(batch_path), "dump_baseline_step must create out_dir/batch_{step}.pt"

    payload = torch.load(batch_path)

    for field in ("response_mask", "advantages", "token_level_scores"):
        assert field in payload, f"batch_0.pt missing named tensor {field!r}"
        assert torch.is_tensor(payload[field])
        assert payload[field].shape == (8, 4)

    assert "schema" in payload, "batch_0.pt must record a schema dict"
    schema = payload["schema"]
    for field in ("response_mask", "advantages", "token_level_scores"):
        assert field in schema, f"schema missing field {field!r}"
        assert "shape" in schema[field] and "dtype" in schema[field]
        assert schema[field]["shape"] == [8, 4]

    assert payload["traj_uid_count"] == 4, "traj_uid_count must equal len(set(traj_uid))"


def test_dump_baseline_step_absent_safe_single_turn(tmp_path):
    """A single-turn batch lacking response_mask/advantages/token_level_scores/traj_uid
    does not raise; metrics entry omits the absent episode keys and batch_{step}.pt is
    schema-only (behavior 4 — mirrors compute_episode_metrics absent-safe contract)."""
    out_dir = str(tmp_path / "baseline")
    batch = _build_single_turn_batch()

    dump_baseline_step(batch, step_metrics={}, out_dir=out_dir, step=0)

    with open(os.path.join(out_dir, "metrics.json"), encoding="utf-8") as f:
        entries = json.load(f)
    entry = entries[0]
    assert entry["step"] == 0
    assert entry["success_rate"] is None
    assert entry["tool_call_count"] is None
    assert entry["num_trajectories"] is None

    payload = torch.load(os.path.join(out_dir, "batch_0.pt"))
    assert "schema" in payload
    for field in ("response_mask", "advantages", "token_level_scores"):
        assert field not in payload, f"absent field {field!r} must not be written to schema-only dump"
    assert "_dummy" in payload["schema"]

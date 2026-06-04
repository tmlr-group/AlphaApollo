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

"""AlphaApollo trainer episode metrics (stateless, absent-safe).

Emits episode/* metrics from DataProto non_tensor_batch fields.
Keys are only emitted when their source field is present (D-05: absent-safe).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from verl import DataProto


def compute_episode_metrics(batch: DataProto) -> dict[str, Any]:
    """Compute episode-level training metrics from a DataProto batch.

    Absent-safe: returns only keys present in non_tensor_batch.
    Single-turn proof (no traj_uid/tool_call_count/success) yields empty dict cleanly.

    Args:
        batch: DataProto whose non_tensor_batch may contain any subset of
            {traj_uid, tool_call_count, success}. Missing fields are silently
            skipped — no KeyError, no fill-in of absent keys.

    Returns:
        dict with a subset of:
            episode/num_trajectories: int — distinct traj_uid values.
            episode/tool_call_count: float — mean tool_call_count.
            episode/success_rate: float — mean success (cast to float).
    """
    metrics: dict[str, Any] = {}
    ntb = batch.non_tensor_batch
    if "traj_uid" in ntb:
        metrics["episode/num_trajectories"] = len(set(ntb["traj_uid"].tolist()))
    if "tool_call_count" in ntb:
        metrics["episode/tool_call_count"] = float(np.mean(ntb["tool_call_count"]))
    if "success" in ntb:
        metrics["episode/success_rate"] = float(np.mean(ntb["success"].astype(float)))
    return metrics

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

"""Unit tests for alphaapollo.trainer.drift_check.main (VERIFY-02 / D-02).

CPU-only: writes tiny fake baseline/ and rerun/ artifact dirs into tmp_path
(metrics.json + batch_0.pt via torch.save) and calls drift_check.main directly
— no GPU, no Ray, no live training. Verifies the four <behavior> contracts
from the 07-03 plan:
  1. Pass: rerun reward_mean/success_rate within +/-10% of baseline AND
     tool_call_count/num_trajectories identical (or within 1) -> main returns 0.
  2. Fail: |reward_mean_rerun - reward_mean_baseline| / |reward_mean_baseline| > 0.10
     -> main returns 1 (band breach).
  3. Fail: num_trajectories differs by more than 1 -> main returns 1
     (identical-aggregate / floor breach).
  4. Floor: a batch dump missing token_level_scores, or reward_mean NaN,
     fails regardless of the band -> main returns 1.
"""

from __future__ import annotations

import json
import os

import torch

from alphaapollo.trainer.drift_check import main

_SCHEMA_FIELDS = ("response_mask", "advantages", "token_level_scores")


def _write_metrics(out_dir: str, entries: list[dict]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(entries, f)


def _write_batch(out_dir: str, *, traj_uid_count: int = 64, omit: tuple[str, ...] = ()) -> None:
    os.makedirs(out_dir, exist_ok=True)
    payload = {"schema": {}, "traj_uid_count": traj_uid_count}
    for field in _SCHEMA_FIELDS:
        if field not in omit:
            payload[field] = torch.ones(4, 4)
    torch.save(payload, os.path.join(out_dir, "batch_0.pt"))


def _entry(*, step=0, reward_mean=0.5, success_rate=0.5, tool_call_count=2.0, num_trajectories=64):
    return {
        "step": step,
        "reward_mean": reward_mean,
        "success_rate": success_rate,
        "tool_call_count": tool_call_count,
        "num_trajectories": num_trajectories,
    }


def _build_artifact(root: str, name: str, *, entry: dict, traj_uid_count: int = 64, omit: tuple[str, ...] = ()) -> str:
    out_dir = os.path.join(root, name)
    _write_metrics(out_dir, [entry])
    _write_batch(out_dir, traj_uid_count=traj_uid_count, omit=omit)
    return out_dir


def test_drift_check_passes_within_band(tmp_path):
    """Behavior 1: rerun within +/-10% of baseline and identical aggregates -> exit 0."""
    baseline = _build_artifact(
        str(tmp_path), "baseline",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
    )
    rerun = _build_artifact(
        str(tmp_path), "rerun",
        # +6% reward delta, +4% success_rate delta -- both within the 10% band
        entry=_entry(reward_mean=0.53, success_rate=0.52, tool_call_count=2.0, num_trajectories=64),
    )

    assert main(baseline, rerun) == 0


def test_drift_check_passes_near_zero_reward_mean(tmp_path):
    """Regression: near-zero reward_mean passes on absolute closeness, not a meaningless ratio.

    The real GPU baseline/rerun produced reward_mean ~ -7e-5 / -4e-5 (mean token-level
    score over ~1k response tokens). A pure relative-delta band would judge this ~38%
    drift (false positive) because the denominator is ~0. The numpy.isclose-style
    abs_floor (DEFAULT_ABS_FLOOR=1e-3) makes tiny absolute jitter pass while
    success_rate (the meaningful signal, identical here) and aggregates still hold.
    """
    baseline = _build_artifact(
        str(tmp_path), "baseline",
        entry=_entry(reward_mean=-6.724e-05, success_rate=0.453125, tool_call_count=1.8646, num_trajectories=64),
    )
    rerun = _build_artifact(
        str(tmp_path), "rerun",
        entry=_entry(reward_mean=-4.171e-05, success_rate=0.453125, tool_call_count=1.7083, num_trajectories=64),
    )

    assert main(baseline, rerun) == 0


def test_drift_check_fails_on_reward_mean_band_breach(tmp_path):
    """Behavior 2: |delta reward_mean| / |baseline reward_mean| > 0.10 -> exit nonzero."""
    baseline = _build_artifact(
        str(tmp_path), "baseline",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
    )
    rerun = _build_artifact(
        str(tmp_path), "rerun",
        # 0.20 relative delta on reward_mean -- breaches the 10% band
        entry=_entry(reward_mean=0.60, success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
    )

    assert main(baseline, rerun) != 0


def test_drift_check_fails_on_num_trajectories_mismatch(tmp_path):
    """Behavior 3: num_trajectories differs (traj_uid aggregate must match the floor) -> exit nonzero."""
    baseline = _build_artifact(
        str(tmp_path), "baseline",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
        traj_uid_count=64,
    )
    rerun = _build_artifact(
        str(tmp_path), "rerun",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=2.0, num_trajectories=32),
        traj_uid_count=32,
    )

    assert main(baseline, rerun) != 0


def test_drift_check_fails_on_missing_token_level_scores(tmp_path):
    """Behavior 4 (floor): batch_0.pt missing token_level_scores fails regardless of band."""
    baseline = _build_artifact(
        str(tmp_path), "baseline",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
    )
    rerun = _build_artifact(
        str(tmp_path), "rerun",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
        omit=("token_level_scores",),
    )

    assert main(baseline, rerun) != 0


def test_drift_check_fails_on_nan_reward_mean(tmp_path):
    """Behavior 4 (floor): reward_mean NaN fails regardless of the band."""
    baseline = _build_artifact(
        str(tmp_path), "baseline",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
    )
    rerun = _build_artifact(
        str(tmp_path), "rerun",
        entry=_entry(reward_mean=float("nan"), success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
    )

    assert main(baseline, rerun) != 0


def test_drift_check_fails_on_success_rate_out_of_range(tmp_path):
    """Floor: success_rate outside [0, 1] fails regardless of the band."""
    baseline = _build_artifact(
        str(tmp_path), "baseline",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
    )
    rerun = _build_artifact(
        str(tmp_path), "rerun",
        entry=_entry(reward_mean=0.50, success_rate=1.5, tool_call_count=2.0, num_trajectories=64),
    )

    assert main(baseline, rerun) != 0


def test_drift_check_fails_on_traj_uid_count_floor_breach(tmp_path):
    """Floor: traj_uid_count != expected (default 64 = train_batch_size * group_size) fails."""
    baseline = _build_artifact(
        str(tmp_path), "baseline",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
        traj_uid_count=48,
    )
    rerun = _build_artifact(
        str(tmp_path), "rerun",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
        traj_uid_count=48,
    )

    assert main(baseline, rerun) != 0


def test_drift_check_fails_on_tool_call_count_band_breach(tmp_path):
    """Band: tool_call_count differing by more than 1 fails."""
    baseline = _build_artifact(
        str(tmp_path), "baseline",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=2.0, num_trajectories=64),
    )
    rerun = _build_artifact(
        str(tmp_path), "rerun",
        entry=_entry(reward_mean=0.50, success_rate=0.50, tool_call_count=5.0, num_trajectories=64),
    )

    assert main(baseline, rerun) != 0

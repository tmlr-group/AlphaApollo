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

"""AlphaApollo frozen-baseline capture hook (BASE-01 / D-01 self-baseline).

Thin, opt-in hook invoked from the fit loop (env-var-guarded, see trainer.py)
that freezes a single training step into the on-disk baseline/ reference dir:
  - out_dir/metrics.json: append-only per-step list of episode aggregates
    (reusing alphaapollo.trainer.metrics.compute_episode_metrics — no new
    metric code per CONTEXT) plus a reward_mean scalar.
  - out_dir/batch_{step}.pt: a schema dump of batch.batch (field -> shape/dtype)
    plus the named tensors response_mask/advantages/token_level_scores and the
    traj_uid count, proving the post-compute_advantage batch schema is complete
    (VERIFY-03 / SC3).

Absent-safe: a single-turn batch lacking response_mask/advantages/
token_level_scores logs a warning and writes only the schema dict (no named
tensors) — mirrors compute_episode_metrics' absent-safe contract (D-05/D-08).

Out of scope: this module does NOT recompute episode metrics, does NOT touch
verl internals, and does NOT run training — it only serializes what the fit
loop already produced.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

import torch

from verl import DataProto

from alphaapollo.trainer.metrics import compute_episode_metrics

logger = logging.getLogger(__name__)

# Field names that must be present on a post-compute_advantage batch for the
# schema-completeness check (VERIFY-03 / SC3). Kept as a module constant so
# the literal strings are easy to grep and to keep in sync with the test.
_SCHEMA_FIELDS = ("response_mask", "advantages", "token_level_scores")

# CoDaPO (CODA-06 / D-03 GPU evidence): absent-safe extra capture — codapo_weights
# is written by the registered "codapo" advantage estimator's R-02 side-channel
# (alphaapollo.trainer.codapo.compute_codapo_advantage_v3) and is ONLY present when
# adv_estimator==codapo. NOT added to _SCHEMA_FIELDS / the required `missing` check —
# non-codapo runs must keep dumping unaffected (absent-safe, mirrors D-05/D-08).
_CODAPO_FIELDS = ("codapo_weights",)


def _reward_mean(batch: DataProto, step_metrics: dict[str, Any]) -> float:
    """Derive a scalar reward_mean for this step.

    Prefers a scalar reward/loss key already present in the fit loop's metrics
    dict (step_metrics). Falls back to the mean of batch.batch["token_level_scores"]
    over response_mask > 0 — the per-token reward signal verl/AlphaApollo logs
    just before the advantage is computed (see trainer.py adv timer block).

    Args:
        batch: DataProto produced by the fit loop after compute_advantage.
        step_metrics: the fit loop's per-step metrics dict (already populated
            with verl-native + AlphaApollo keys at the dump call site).

    Returns:
        A finite python float. Returns float("nan") only if neither source
        is available (should not happen post-compute_advantage, but kept
        absent-safe rather than raising).
    """
    for key in ("critic/score/mean", "reward", "reward_mean", "critic/rewards/mean"):
        val = step_metrics.get(key)
        if val is not None:
            return float(val)

    if "token_level_scores" in batch.batch.keys():
        scores = batch.batch["token_level_scores"].float()
        if "response_mask" in batch.batch.keys():
            mask = batch.batch["response_mask"].float()
            denom = mask.sum()
            if denom > 0:
                return float((scores * mask).sum() / denom)
        return float(scores.mean())

    logger.warning("dump_baseline_step: no reward source found in step_metrics or batch.batch; "
                   "recording reward_mean as NaN")
    return float("nan")


def _append_metrics_entry(out_dir: str, entry: dict[str, Any]) -> None:
    """Read-modify-write out_dir/metrics.json as a JSON list, appending entry."""
    path = os.path.join(out_dir, "metrics.json")
    entries: list[dict[str, Any]] = []
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, list):
                entries = loaded
            else:
                logger.warning("dump_baseline_step: %s did not contain a JSON list; overwriting", path)
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("dump_baseline_step: failed to read existing %s (%s); overwriting", path, exc)

    entries.append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2)


def _build_schema(batch: DataProto) -> dict[str, dict[str, Any]]:
    """Build {field: {"shape": [...], "dtype": "..."}} for every batch.batch tensor."""
    schema: dict[str, dict[str, Any]] = {}
    for field, tensor in batch.batch.items():
        schema[field] = {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
    return schema


def dump_baseline_step(batch: DataProto, step_metrics: dict[str, Any], out_dir: str, step: int) -> None:
    """Freeze one training step into the baseline/ reference dir.

    Writes/append to out_dir/metrics.json (episode aggregates + reward_mean) and
    out_dir/batch_{step}.pt (schema dump + named tensors response_mask/advantages/
    token_level_scores + traj_uid_count), reusing compute_episode_metrics for the
    episode/* keys (no reimplementation per CONTEXT reusable assets).

    Args:
        batch: DataProto from the fit loop, post compute_advantage (so batch.batch
            contains advantages/response_mask/token_level_scores when multi-turn).
        step_metrics: the fit loop's per-step metrics dict (used to source reward_mean
            when a scalar reward/loss metric is already logged).
        out_dir: directory to write metrics.json / batch_{step}.pt into; created if absent.
        step: the global step counter (self.global_steps) for this capture.
    """
    os.makedirs(out_dir, exist_ok=True)

    episode_metrics = compute_episode_metrics(batch)
    entry: dict[str, Any] = {
        "step": int(step),
        "reward_mean": _reward_mean(batch, step_metrics),
        "success_rate": episode_metrics.get("episode/success_rate"),
        "tool_call_count": episode_metrics.get("episode/tool_call_count"),
        "num_trajectories": episode_metrics.get("episode/num_trajectories"),
    }
    _append_metrics_entry(out_dir, entry)

    schema = _build_schema(batch)
    payload: dict[str, Any] = {"schema": schema}

    missing = [field for field in _SCHEMA_FIELDS if field not in batch.batch.keys()]
    if missing:
        logger.warning("dump_baseline_step: batch missing schema fields %s at step %d; "
                       "writing schema-only dump (single-turn / absent-safe)", missing, step)
    else:
        for field in _SCHEMA_FIELDS:
            payload[field] = batch.batch[field].detach().cpu()
        if "traj_uid" in batch.non_tensor_batch:
            payload["traj_uid_count"] = int(len(set(batch.non_tensor_batch["traj_uid"].tolist())))
        else:
            payload["traj_uid_count"] = None

    # CoDaPO (CODA-06 / D-03): absent-safe extra capture — codapo_weights only
    # appears when adv_estimator==codapo (R-02 side-channel write). NOT part of
    # the required `missing` check above — non-codapo runs keep dumping unaffected.
    for field in _CODAPO_FIELDS:
        if field in batch.batch.keys():
            payload[field] = batch.batch[field].detach().cpu()

    torch.save(payload, os.path.join(out_dir, f"batch_{int(step)}.pt"))

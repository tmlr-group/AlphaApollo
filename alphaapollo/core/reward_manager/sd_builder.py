# Copyright 2026 TMLR Group
# Apache License 2.0
"""Build RLTF-SD (Self-Distillation) training batches from multi-turn rollout data.

Implements the self-distillation objective from
"Expanding the Capabilities of Reinforcement Learning via Text Feedback"
adapted for multi-turn agentic reasoning with tools.

Per-step distillation: for each step k where step k-1 was a tool call,
we construct a supervised training example:

  prompts   = x_{k-1}    (the prompt at step k-1, does NOT include c_{k-1})
  responses = y_k        (what the model generated at step k)

The SD loss is:  A * -log pi(y_k | x_{k-1})

where x_{k-1} is the prompt the model saw at step k-1 (BEFORE the tool call)
and y_k was generated at step k (AFTER seeing the tool response c_{k-1}).
SD distils the "with-tool" trace into a "without-tool" direct prediction.

Advantage uses GRPO group-normalized episode reward:
  A_i = (R_i - mean(R_group)) / (std(R_group) + eps)

This follows the AWR variant (no importance weighting) from the paper.

Output layout mirrors the PPO rollout batch (prompts / responses /
input_ids / attention_mask / position_ids / advantages) so the actor can
reuse _forward_micro_batch + rearrange_micro_batches and inherit the same
remove_padding + dynamic_bsz efficiency as GRPO.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch

LOG = logging.getLogger(__name__)


def build_sd_batch(
    batch,
    tokenizer,
    max_sd_seq_len: int = 4096,
) -> Optional[Dict[str, torch.Tensor]]:
    """Build per-step SD training examples from a flattened rollout batch.

    Args:
        batch:           DataProto from the rollout (after gather_rollout_data).
                         Each row is one (prompt, response) pair from one step
                         of one trajectory, flattened across all steps & envs.
        tokenizer:       HF tokenizer (unused in the GRPO-aligned layout; kept
                         for signature compatibility with callers).
        max_sd_seq_len:  Ignored in the current implementation — tensor sizes
                         are inherited from the rollout's prompt/response
                         dimensions (accepted only for backward compatibility).

    Returns:
        Dict with GRPO-compatible keys ``prompts``, ``responses``, ``input_ids``,
        ``attention_mask``, ``position_ids``, ``advantages``, or ``None`` if no
        valid (prev_idx, curr_idx) SD pair can be constructed.
    """
    del tokenizer, max_sd_seq_len  # unused with GRPO-aligned layout
    n_total = len(batch)
    if n_total == 0:
        return None

    # ---- Required fields ----
    traj_uids = batch.non_tensor_batch.get("traj_uid", None)
    uids = batch.non_tensor_batch.get("uid", None)
    step_idxs = batch.non_tensor_batch.get("step_idx", None)
    episode_rewards = batch.non_tensor_batch.get("episode_rewards", None)
    tool_calling_flags = batch.non_tensor_batch.get("tool_calling_flags", None)

    if any(x is None for x in [traj_uids, uids, step_idxs, episode_rewards, tool_calling_flags]):
        LOG.warning(
            "SD builder: missing required fields "
            "(traj_uid/uid/step_idx/episode_rewards/tool_calling_flags)"
        )
        return None

    prompts_tensor = batch.batch["prompts"]        # (N, prompt_len)
    responses_tensor = batch.batch["responses"]    # (N, resp_len)
    attn_mask = batch.batch["attention_mask"]      # (N, prompt_len + resp_len)
    prompt_len = prompts_tensor.shape[1]

    # ------------------------------------------------------------------
    # Phase 1: Group rows by trajectory, collect per-trajectory info
    # ------------------------------------------------------------------
    traj_info: Dict[str, Dict] = {}  # traj_uid -> {uid, episode_reward, indices}
    for i in range(n_total):
        tid = str(traj_uids[i])
        if tid not in traj_info:
            traj_info[tid] = {
                "uid": str(uids[i]),
                "episode_reward": float(episode_rewards[i]),
                "indices": [],
            }
        traj_info[tid]["indices"].append(i)

    # ------------------------------------------------------------------
    # Phase 2: Compute GRPO advantage per trajectory
    #   A_i = (R_i - mean(R_group)) / (std(R_group) + eps)
    # ------------------------------------------------------------------
    uid_rewards: Dict[str, List[float]] = defaultdict(list)
    uid_traj_ids: Dict[str, List[str]] = defaultdict(list)
    for tid, info in traj_info.items():
        uid_rewards[info["uid"]].append(info["episode_reward"])
        uid_traj_ids[info["uid"]].append(tid)

    traj_advantage: Dict[str, float] = {}
    for uid, rewards in uid_rewards.items():
        arr = np.array(rewards, dtype=np.float64)
        mean_r = arr.mean()
        std_r = arr.std()
        for tid, r in zip(uid_traj_ids[uid], rewards):
            traj_advantage[tid] = float((r - mean_r) / (std_r + 1e-8))

    # ------------------------------------------------------------------
    # Phase 3: Collect (prev_idx, curr_idx) pairs where step k-1 is a tool call
    # ------------------------------------------------------------------
    prev_indices: List[int] = []
    curr_indices: List[int] = []
    advantages_list: List[float] = []

    for tid, info in traj_info.items():
        indices_sorted = sorted(info["indices"], key=lambda i: int(step_idxs[i]))
        adv = traj_advantage.get(tid, 0.0)

        for pos in range(1, len(indices_sorted)):
            prev_idx = indices_sorted[pos - 1]
            curr_idx = indices_sorted[pos]

            if not bool(tool_calling_flags[prev_idx]):
                continue

            # Skip pairs where y_k (the supervision target) is empty.
            if int(attn_mask[curr_idx, prompt_len:].sum().item()) == 0:
                continue

            prev_indices.append(prev_idx)
            curr_indices.append(curr_idx)
            advantages_list.append(adv)

    if not prev_indices:
        LOG.debug("SD builder: no tool-call step pairs found for SD loss")
        return None

    # ------------------------------------------------------------------
    # Phase 4: Gather GRPO-format tensors via direct row indexing
    # ------------------------------------------------------------------
    prev_t = torch.as_tensor(prev_indices, dtype=torch.long)
    curr_t = torch.as_tensor(curr_indices, dtype=torch.long)

    sd_prompts   = prompts_tensor.index_select(0, prev_t).contiguous()    # x_{k-1}
    sd_responses = responses_tensor.index_select(0, curr_t).contiguous()  # y_k
    sd_input_ids = torch.cat([sd_prompts, sd_responses], dim=-1)

    attn_prompt_part   = attn_mask[:, :prompt_len].index_select(0, prev_t)
    attn_response_part = attn_mask[:, prompt_len:].index_select(0, curr_t)
    sd_attention_mask  = torch.cat([attn_prompt_part, attn_response_part], dim=-1).contiguous()

    # position_ids follow GRPO's convention: cumsum over attention mask minus 1,
    # clamped so padding positions stay at 0 and real tokens count from 0 upward.
    sd_position_ids = (sd_attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0)

    sd_advantages = torch.as_tensor(advantages_list, dtype=torch.float32)

    n = sd_input_ids.shape[0]
    LOG.debug(
        f"RLTF-SD: built {n} per-step SD examples from "
        f"{len(traj_info)} trajectories "
        f"(prompt_len={prompt_len}, resp_len={responses_tensor.shape[1]})"
    )

    return {
        "prompts":        sd_prompts,         # (n, prompt_len)
        "responses":      sd_responses,       # (n, resp_len)
        "input_ids":      sd_input_ids,       # (n, prompt_len + resp_len)
        "attention_mask": sd_attention_mask,  # (n, prompt_len + resp_len)
        "position_ids":   sd_position_ids,    # (n, prompt_len + resp_len)
        "advantages":     sd_advantages,      # (n,)
    }

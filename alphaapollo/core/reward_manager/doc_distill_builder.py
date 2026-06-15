# Copyright 2026 TMLR Group
# Apache License 2.0
"""Build Doc-Distill (Document Distillation) training batches from agentic RAG rollouts.

Implements the self-distillation objective from the Doc-Distill method:
  "Agentic RAG Self-Distillation via Retrieved Document KL Signals"

For each tool-calling step i in a trajectory, we construct a teacher/student pair
evaluated on the *next* reasoning step r_{i+1}:

  Teacher context:  [q, r1, a1, d1, ..., ri, ai, di]   ← sees document di
  Student context:  [q, r1, a1, d1, ..., ri, ai]        ← di masked from attention
  Target:           r_{i+1} tokens                       ← KL computed here
  Weight:           R (trajectory outcome reward)

The distillation loss for step i is:
  L_distill_i = R · KL( pi_theta(r_{i+1} | with di) || pi_theta(r_{i+1} | without di) )

Key properties:
  · Teacher and student are the SAME model pi_theta; the only difference is attention.
  · Student attention_mask zeros out di token positions (no change to input_ids).
  · di span is derived from prompt-length arithmetic, not from re-tokenizing the text.
  · R gates the distillation: no gradient flows from failed trajectories.
  · Zero extra rollout overhead — all tensors come from the existing rollout batch.

Output schema (stored in batch.meta_info["doc_distill_tensors"]):
  input_ids:         (n_pairs, seq_len)  left-padded, shared by teacher and student
  teacher_attn_mask: (n_pairs, seq_len)  1 on valid tokens
  student_attn_mask: (n_pairs, seq_len)  same as teacher but di positions set to 0
  target_mask:       (n_pairs, seq_len)  1 on r_{i+1} response tokens only
  rewards:           (n_pairs,)          trajectory outcome reward R
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import torch

LOG = logging.getLogger(__name__)


def build_doc_distill_batch(
    batch,
    max_seq_len: int = 4096,
) -> Optional[Dict[str, torch.Tensor]]:
    """Build teacher/student context pairs for Doc-Distill KL training.

    Args:
        batch:        DataProto from the rollout (after gather_rollout_data and
                      after the base reward manager has run, so episode_rewards
                      are populated).
        max_seq_len:  Max total sequence length (prompt + response tokens).
                      Sequences longer than this are skipped to avoid OOM.

    Returns:
        Dict with keys ``input_ids``, ``teacher_attn_mask``, ``student_attn_mask``,
        ``target_mask``, ``rewards`` as CPU tensors, or None if no valid pairs exist.
    """
    # ── Required fields ────────────────────────────────────────────────────────
    prompts_tensor   = batch.batch.get("prompts")         # (N, prompt_len)
    responses_tensor = batch.batch.get("responses")       # (N, resp_len)
    attn_mask        = batch.batch.get("attention_mask")  # (N, prompt_len + resp_len)

    tool_calling_flags = batch.non_tensor_batch.get("tool_calling_flags")
    traj_uids          = batch.non_tensor_batch.get("traj_uid")
    step_idxs          = batch.non_tensor_batch.get("step_idx")
    episode_rewards    = batch.non_tensor_batch.get("episode_rewards")

    if any(x is None for x in [
        prompts_tensor, responses_tensor, attn_mask,
        tool_calling_flags, traj_uids, step_idxs, episode_rewards,
    ]):
        LOG.warning("Doc-Distill builder: missing required batch fields, skipping.")
        return None

    n_total    = prompts_tensor.shape[0]
    prompt_len = prompts_tensor.shape[1]

    # ── Phase 1: Group batch rows by (traj_uid → sorted step indices) ─────────
    # Key: str(traj_uid) → list of (step_idx, batch_row_idx) sorted by step_idx
    traj_groups: Dict[str, List[tuple]] = defaultdict(list)
    for i in range(n_total):
        traj_groups[str(traj_uids[i])].append((int(step_idxs[i]), i))

    for tid in traj_groups:
        traj_groups[tid].sort(key=lambda x: x[0])

    # ── Phase 2: Find consecutive (tool_step_i, step_i+1) pairs ──────────────
    # For each trajectory, walk through steps in order.
    # If step s has tool_calling_flags=1, look for step s+1 in the same trajectory.
    pairs: List[Dict] = []  # list of {idx_i, idx_i1, reward}

    for tid, sorted_steps in traj_groups.items():
        step_to_batchidx = {s: bidx for s, bidx in sorted_steps}
        for s, bidx_i in sorted_steps:
            # Check this is a tool-calling step
            if not bool(tool_calling_flags[bidx_i]):
                continue
            # Check next step exists in the same trajectory
            bidx_i1 = step_to_batchidx.get(s + 1)
            if bidx_i1 is None:
                continue
            # Get trajectory reward R (episode_rewards is broadcast per trajectory)
            R = float(episode_rewards[bidx_i])
            pairs.append({"idx_i": bidx_i, "idx_i1": bidx_i1, "reward": R})

    if not pairs:
        LOG.debug("Doc-Distill builder: no valid (tool_step, next_step) pairs found.")
        return None

    # ── Phase 3: Build teacher/student context tensors ────────────────────────
    # For pair (i, i+1):
    #   Teacher input_ids  = [prompt_{i+1} | response_{i+1}]
    #   Teacher attn_mask  = valid tokens only
    #   Student attn_mask  = teacher mask with d_i positions zeroed out
    #   Target mask        = 1 on response_{i+1} positions (r_{i+1} = where KL lives)
    #
    # d_i span in prompt_{i+1} is derived from length arithmetic:
    #   len(d_i) = valid_prompt_len_{i+1} - valid_prompt_len_i - valid_resp_len_i
    # Because:  prompt_{i+1} = [prompt_i content | response_i | d_i]
    # Prompts are LEFT-padded, so d_i occupies the last len(d_i) valid prompt tokens.

    results: List[Dict] = []

    for pair in pairs:
        bidx_i  = pair["idx_i"]
        bidx_i1 = pair["idx_i1"]
        R       = pair["reward"]

        full_mask_i  = attn_mask[bidx_i]   # (prompt_len + resp_len,)
        full_mask_i1 = attn_mask[bidx_i1]

        valid_prompt_len_i  = int(full_mask_i[:prompt_len].sum().item())
        valid_resp_len_i    = int(full_mask_i[prompt_len:].sum().item())
        valid_prompt_len_i1 = int(full_mask_i1[:prompt_len].sum().item())
        valid_resp_len_i1   = int(full_mask_i1[prompt_len:].sum().item())

        if valid_resp_len_i1 == 0:
            # No response tokens at step i+1 — nothing to compute KL on
            continue

        # Compute d_i token length from length arithmetic
        d_i_len = valid_prompt_len_i1 - valid_prompt_len_i - valid_resp_len_i
        if d_i_len <= 0:
            # Prompt did not grow by more than response length → no document was added
            # (or data is inconsistent); skip this pair.
            LOG.debug(
                f"Doc-Distill: d_i_len={d_i_len} <= 0 for pair "
                f"(traj step {pair['idx_i']}→{pair['idx_i1']}), skipping."
            )
            continue

        # Full sequence for step i+1: prompt_{i+1} + response_{i+1} (both padded tensors)
        prompt_i1   = prompts_tensor[bidx_i1]    # (prompt_len,) left-padded
        response_i1 = responses_tensor[bidx_i1]  # (resp_len,) right-padded

        # Total valid tokens
        total_valid = valid_prompt_len_i1 + valid_resp_len_i1
        if total_valid > max_seq_len:
            LOG.debug(
                f"Doc-Distill: sequence length {total_valid} > max_seq_len {max_seq_len}, skipping pair."
            )
            continue

        # ── Concatenate into a single flat sequence, left-padded to max_seq_len ──
        # Structure (after concatenation):
        #   [PAD ... | valid_prompt_i1_tokens | valid_response_i1_tokens]
        #             └──────────────────────┘ └──────────────────────────┘
        #             left part of prompt_{i+1}  response_{i+1}
        # Left-pad to max_seq_len.
        seq_len = max_seq_len

        # Slice valid tokens out of padded tensors
        valid_prompt_ids = prompt_i1[-valid_prompt_len_i1:].tolist()     # valid suffix
        valid_resp_ids   = response_i1[:valid_resp_len_i1].tolist()       # valid prefix
        full_ids         = valid_prompt_ids + valid_resp_ids              # (total_valid,)

        pad_len = seq_len - total_valid
        pad_ids = [0] * pad_len

        input_ids_list = pad_ids + full_ids  # length = seq_len

        # Teacher attention mask: 0 on padding, 1 on valid tokens
        teacher_mask_list = [0] * pad_len + [1] * total_valid

        # Student attention mask: same as teacher, except d_i positions are 0
        # d_i occupies the LAST d_i_len tokens of the valid prompt region.
        # In the flat (left-padded) sequence:
        #   valid prompt starts at index pad_len
        #   d_i starts at index pad_len + (valid_prompt_len_i1 - d_i_len)
        student_mask_list = teacher_mask_list[:]
        d_i_start_flat = pad_len + valid_prompt_len_i1 - d_i_len
        d_i_end_flat   = pad_len + valid_prompt_len_i1
        for pos in range(d_i_start_flat, d_i_end_flat):
            student_mask_list[pos] = 0

        # Target mask: 1 on response_{i+1} token positions (r_{i+1})
        # Response tokens are at the END of the valid region.
        target_mask_list = [0] * (seq_len - valid_resp_len_i1) + [1] * valid_resp_len_i1

        results.append({
            "input_ids":         input_ids_list,
            "teacher_attn_mask": teacher_mask_list,
            "student_attn_mask": student_mask_list,
            "target_mask":       target_mask_list,
            "reward":            R,
        })

    if not results:
        LOG.debug("Doc-Distill builder: no valid context pairs after filtering.")
        return None

    # ── Phase 4: Tensorize ─────────────────────────────────────────────────────
    n = len(results)
    seq_len = max_seq_len

    input_ids_t      = torch.zeros(n, seq_len, dtype=torch.long)
    teacher_mask_t   = torch.zeros(n, seq_len, dtype=torch.long)
    student_mask_t   = torch.zeros(n, seq_len, dtype=torch.long)
    target_mask_t    = torch.zeros(n, seq_len, dtype=torch.float32)
    rewards_t        = torch.zeros(n, dtype=torch.float32)

    for i, ex in enumerate(results):
        input_ids_t[i]    = torch.tensor(ex["input_ids"],         dtype=torch.long)
        teacher_mask_t[i] = torch.tensor(ex["teacher_attn_mask"], dtype=torch.long)
        student_mask_t[i] = torch.tensor(ex["student_attn_mask"], dtype=torch.long)
        target_mask_t[i]  = torch.tensor(ex["target_mask"],       dtype=torch.float32)
        rewards_t[i]      = ex["reward"]

    LOG.debug(
        f"Doc-Distill builder: {n} teacher/student pairs "
        f"from {len(pairs)} (tool_step, next_step) candidates "
        f"(max_seq_len={max_seq_len})"
    )

    return {
        "input_ids":         input_ids_t,    # (n, seq_len)
        "teacher_attn_mask": teacher_mask_t,  # (n, seq_len)
        "student_attn_mask": student_mask_t,  # (n, seq_len)
        "target_mask":       target_mask_t,   # (n, seq_len)
        "rewards":           rewards_t,        # (n,)
    }

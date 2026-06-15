# Copyright 2026 TMLR Group
# Apache License 2.0
"""Build FM (Feedback Modeling) training batches from tool-calling rollout data.

For each step where the model made a tool call, we construct a supervised
training example directly from the rollout tokens — no extra FM prompt template:

  input_ids   = [x_t tokens,  y_t tokens,  c_t tokens]
  labels_mask = [0 (ignored), 0 (ignored), 1 (supervised)]

where:
  x_t  = the actual prompt the model received at step t
          (already encodes the full history x_0, y_0, c_0, …, c_{t-1})
  y_t  = what the model generated at step t (contains the tool-call tag)
  c_t  = the tool's response text (supervision target)

Loss: CE on c_t tokens only → L_FM = -log p_π(c_t | x_t, y_t)

This follows RLTF-FM §3.2 adapted for tool reasoning:
  · paper's "critique c" → our "tool response c_t"
  · paper's "f_FM(x, y_h)" → our [x_t, y_t] token sequence
  · no judge, no extra FM template
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import torch

LOG = logging.getLogger(__name__)


def build_fm_batch(
    batch,
    tokenizer,
    max_fm_seq_len: int = 512,
    max_n_fm: int = 64,
) -> Optional[Dict[str, torch.Tensor]]:
    """Build tokenised FM training examples from a rollout batch.

    Args:
        batch:           DataProto from the rollout (after gather_rollout_data).
        tokenizer:       HF tokenizer.
        max_fm_seq_len:  Max sequence length for FM examples
                         (x_t + y_t + c_t combined, left-padded).
        max_n_fm:        Maximum number of FM examples to include per update.
                         A random subset is sampled when the batch has more
                         tool-call steps than this limit.

    Returns:
        Dict with keys ``input_ids``, ``attention_mask``, ``labels_mask`` as
        (n_tool_steps, max_fm_seq_len) tensors on CPU, or None if no tool-call
        steps are found in this batch.
    """
    tool_calling_flags = batch.non_tensor_batch.get("tool_calling_flags", None)
    tool_responses     = batch.non_tensor_batch.get("tool_response", None)

    if tool_calling_flags is None or tool_responses is None:
        return None

    tool_indices = np.where(tool_calling_flags.astype(bool))[0]
    if len(tool_indices) == 0:
        return None

    # Cap the number of FM examples to avoid excessive per-step compute.
    if len(tool_indices) > max_n_fm:
        tool_indices = np.random.choice(tool_indices, size=max_n_fm, replace=False)

    prompts_tensor   = batch.batch["prompts"]        # (bs, prompt_len)
    responses_tensor = batch.batch["responses"]      # (bs, resp_len)
    attn_mask        = batch.batch["attention_mask"] # (bs, prompt_len + resp_len)
    prompt_len       = prompts_tensor.shape[1]

    fm_examples: List[Dict[str, List[int]]] = []

    for idx in tool_indices:
        # ── x_t: actual prompt token IDs (left-padded → take valid suffix) ──
        valid_prompt_len = int(attn_mask[idx, :prompt_len].sum().item())
        x_ids = prompts_tensor[idx, -valid_prompt_len:].tolist()

        # ── y_t: actual response token IDs (the model's action) ──
        valid_resp_len = int(attn_mask[idx, prompt_len:].sum().item())
        y_ids = responses_tensor[idx, :valid_resp_len].tolist()

        # ── c_t: tokenise the tool response string ──
        c_text = str(tool_responses[idx]) if tool_responses[idx] else ""
        if not c_text.strip():
            continue  # skip steps with empty tool response
        c_ids = tokenizer.encode(c_text, add_special_tokens=False)
        if not c_ids:
            continue

        # ── Truncate to fit within max_fm_seq_len ──
        # Priority: keep c_t (supervision target) as intact as possible.
        # If c_t itself exceeds budget, truncate c_t; then left-trim [x_t, y_t].
        max_c = max_fm_seq_len - 1          # at least 1 token for [x_t, y_t]
        if len(c_ids) > max_c:
            c_ids = c_ids[:max_c]

        max_xy = max_fm_seq_len - len(c_ids)
        xy_ids = x_ids + y_ids
        if len(xy_ids) > max_xy:
            # Left-trim to keep the most recent context (y_t is at the end)
            xy_ids = xy_ids[-max_xy:]

        input_ids   = xy_ids + c_ids
        labels_mask = [0] * len(xy_ids) + [1] * len(c_ids)

        fm_examples.append({"input_ids": input_ids, "labels_mask": labels_mask})

    if not fm_examples:
        return None

    # ── Left-pad all examples to max_fm_seq_len ──
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    n = len(fm_examples)
    input_ids_tensor      = torch.full((n, max_fm_seq_len), pad_id, dtype=torch.long)
    attention_mask_tensor = torch.zeros(n, max_fm_seq_len, dtype=torch.long)
    labels_mask_tensor    = torch.zeros(n, max_fm_seq_len, dtype=torch.float32)

    for i, ex in enumerate(fm_examples):
        seq_len = len(ex["input_ids"])
        offset  = max_fm_seq_len - seq_len
        input_ids_tensor[i, offset:]      = torch.tensor(ex["input_ids"],   dtype=torch.long)
        attention_mask_tensor[i, offset:] = 1
        labels_mask_tensor[i, offset:]    = torch.tensor(ex["labels_mask"], dtype=torch.float32)

    LOG.debug(
        f"Tool-FM: built {n} FM examples from {len(tool_indices)} tool-call steps "
        f"(max_fm_seq_len={max_fm_seq_len})"
    )

    return {
        "input_ids":      input_ids_tensor,       # (n, max_fm_seq_len)
        "attention_mask": attention_mask_tensor,   # (n, max_fm_seq_len)
        "labels_mask":    labels_mask_tensor,      # (n, max_fm_seq_len)
    }

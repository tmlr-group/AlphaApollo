# Copyright 2026 TMLR Group
# Apache License 2.0
"""RLTFEpisodeRewardManager: EpisodeRewardManager + Tool-FM tensor injection.

This reward manager wraps EpisodeRewardManager and, as a side-effect during
reward computation, builds FM training examples from the rollout batch and
stores them in ``batch.meta_info``. Because ``compute_reward()`` in
``ray_trainer`` passes the batch by reference (non-async path), the tensors
persist in the batch and are available to
``RLTFDataParallelPPOActor.update_policy()`` downstream.

SD injection is intentionally not handled here; it lives in
``rltf_sd.RLTFSDRewardManager``, which wraps whatever inner RM is in use.

Requirements:
  - reward_model.launch_reward_fn_async must be False (side-effects are lost
    when the batch is serialised for a Ray remote call).

Config keys (under reward_model.*):
  fm_weight      (float, default 0.0) — λ_FM, scale of L_FM relative to L_RL.
  fm_max_seq_len (int,   default 512) — max token length for FM sequences.
"""
from __future__ import annotations

import logging

LOG = logging.getLogger(__name__)


class RLTFEpisodeRewardManager:
    """EpisodeRewardManager wrapper that attaches FM tensors to batch.meta_info."""

    def __init__(
        self,
        tokenizer,
        num_examine: int,
        fm_weight: float = 0.0,
        fm_max_seq_len: int = 512,
        fm_max_n: int = 64,
    ):
        from alphaapollo.core.reward_manager.episode import EpisodeRewardManager
        self._rm = EpisodeRewardManager(tokenizer=tokenizer, num_examine=num_examine, normalize_by_length=False)
        self._tokenizer = tokenizer
        self._fm_weight = fm_weight
        self._fm_max_seq_len = fm_max_seq_len
        self._fm_max_n = fm_max_n

    def __call__(self, data, return_dict: bool = False):
        # 1. Compute RL reward (standard episode reward)
        result = self._rm(data, return_dict=return_dict)

        # 2. Build FM training examples as a side-effect on data.meta_info.
        if self._fm_weight > 0.0:
            from alphaapollo.core.reward_manager.tool_fm_builder import build_fm_batch
            fm_tensors = build_fm_batch(
                batch=data,
                tokenizer=self._tokenizer,
                max_fm_seq_len=self._fm_max_seq_len,
                max_n_fm=self._fm_max_n,
            )
            if fm_tensors is not None:
                data.meta_info["fm_tensors"] = {
                    "input_ids":      fm_tensors["input_ids"],
                    "attention_mask": fm_tensors["attention_mask"],
                    "labels_mask":    fm_tensors["labels_mask"],
                }
                data.meta_info["fm_weight"] = self._fm_weight
                LOG.debug(f"Tool-FM: attached {fm_tensors['input_ids'].shape[0]} FM examples to batch.meta_info")

        return result

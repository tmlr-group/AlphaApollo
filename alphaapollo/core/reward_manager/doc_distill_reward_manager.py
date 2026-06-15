# Copyright 2026 TMLR Group
# Apache License 2.0
"""DocDistillEpisodeRewardManager: EpisodeRewardManager + Doc-Distill tensor injection.

This reward manager wraps EpisodeRewardManager and, as a side-effect during
reward computation, builds Doc-Distill teacher/student context pairs from the
rollout batch and stores them in batch.meta_info.  Because compute_reward() in
ray_trainer passes the batch by reference (non-async path), the tensors persist
and are available to DocDistillDataParallelPPOActor.update_policy() downstream.

Requirements:
  - reward_model.launch_reward_fn_async must be False (side-effects are lost
    when the batch is serialised for a Ray remote call).
  - reward_model.doc_distill_weight > 0  (set to 0 to disable and fall back to
    pure RL, making main_doc_distill_ppo equivalent to main_ppo).

Config keys (under reward_model.*):
  doc_distill_weight      (float, default 0.0) — λ, scale of KL loss vs L_RL.
  doc_distill_max_seq_len (int,   default 4096) — max (prompt + response) token
                           length for each teacher/student sequence pair.
"""
from __future__ import annotations

import logging

LOG = logging.getLogger(__name__)


class DocDistillEpisodeRewardManager:
    """EpisodeRewardManager wrapper that attaches Doc-Distill tensors to batch.meta_info."""

    def __init__(
        self,
        tokenizer,
        num_examine: int,
        doc_distill_weight: float,
        doc_distill_max_seq_len: int = 4096,
    ):
        from alphaapollo.core.reward_manager.episode import EpisodeRewardManager
        self._rm = EpisodeRewardManager(
            tokenizer=tokenizer,
            num_examine=num_examine,
            normalize_by_length=False,
        )
        self._doc_distill_weight = doc_distill_weight
        self._doc_distill_max_seq_len = doc_distill_max_seq_len

    def __call__(self, data, return_dict: bool = False):
        # 1. Compute RL reward (standard episode reward).
        #    This also populates data.non_tensor_batch["episode_rewards"], which
        #    the Doc-Distill builder uses to weight the KL loss by trajectory reward R.
        result = self._rm(data, return_dict=return_dict)

        # 2. Build Doc-Distill teacher/student pairs as a side-effect.
        #    Batch is passed by reference in the non-async compute_reward() path,
        #    so these tensors will still be present when update_actor() is called.
        if self._doc_distill_weight > 0.0:
            from alphaapollo.core.reward_manager.doc_distill_builder import build_doc_distill_batch
            dd_tensors = build_doc_distill_batch(
                batch=data,
                max_seq_len=self._doc_distill_max_seq_len,
            )
            if dd_tensors is not None:
                data.meta_info["doc_distill_tensors"] = dd_tensors
                data.meta_info["doc_distill_weight"] = self._doc_distill_weight
                LOG.debug(
                    f"Doc-Distill: attached {dd_tensors['input_ids'].shape[0]} "
                    f"teacher/student pairs to batch.meta_info"
                )

        return result

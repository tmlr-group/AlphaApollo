# Copyright 2026 TMLR Group
# Apache License 2.0
"""RLTF-SD reward-manager wrapper.

Fully owns the Self-Distillation injection path:
  * holds all SD config (sd_weight / sd_max_seq_len),
  * wraps an arbitrary inner reward manager (EpisodeRewardManager, the FM
    variant, etc.) and delegates reward computation to it,
  * after the inner RM runs, builds per-step SD training tensors from the
    rollout and attaches them to ``data.meta_info`` as a side-effect.

Because ``compute_reward()`` in ``ray_trainer`` passes the batch by reference
(non-async path), the tensors persist in the batch and are consumed downstream
by ``RLTFDataParallelPPOActor.update_policy()``.

Requirements:
  - ``reward_model.launch_reward_fn_async`` must be ``False``: side-effects on
    ``meta_info`` are lost when the batch is serialised for a Ray remote call.

Composition examples:
    # SD on top of a plain episode reward:
    rm = RLTFSDRewardManager(
        inner_rm=EpisodeRewardManager(tokenizer, num_examine=0),
        tokenizer=tokenizer,
        sd_weight=0.1,
    )

    # SD on top of FM (both auxiliaries active):
    rm = RLTFSDRewardManager(
        inner_rm=RLTFEpisodeRewardManager(tokenizer, num_examine=0, fm_weight=0.1),
        tokenizer=tokenizer,
        sd_weight=0.1,
    )
"""
from __future__ import annotations

import logging

LOG = logging.getLogger(__name__)


class RLTFSDRewardManager:
    """Reward-manager wrapper that attaches SD tensors to ``batch.meta_info``."""

    def __init__(
        self,
        inner_rm,
        tokenizer,
        sd_weight: float = 0.0,
        sd_max_seq_len: int = 4096,
    ):
        self._inner_rm = inner_rm
        self._tokenizer = tokenizer
        self._sd_weight = sd_weight
        self._sd_max_seq_len = sd_max_seq_len

    def __call__(self, data, return_dict: bool = False):
        # 1. Delegate reward computation to the inner manager.
        result = self._inner_rm(data, return_dict=return_dict)

        # 2. Build SD training examples as a side-effect on data.meta_info.
        if self._sd_weight > 0.0:
            from alphaapollo.core.reward_manager.sd_builder import build_sd_batch

            sd_tensors = build_sd_batch(
                batch=data,
                tokenizer=self._tokenizer,
                max_sd_seq_len=self._sd_max_seq_len,
            )
            if sd_tensors is not None:
                data.meta_info["sd_tensors"] = {
                    "prompts":        sd_tensors["prompts"],
                    "responses":      sd_tensors["responses"],
                    "input_ids":      sd_tensors["input_ids"],
                    "attention_mask": sd_tensors["attention_mask"],
                    "position_ids":   sd_tensors["position_ids"],
                    "advantages":     sd_tensors["advantages"],
                }
                data.meta_info["sd_weight"] = self._sd_weight
                LOG.debug(
                    f"RLTF-SD: attached {sd_tensors['input_ids'].shape[0]} "
                    f"SD examples to batch.meta_info"
                )

        return result

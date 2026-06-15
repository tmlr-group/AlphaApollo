# Copyright 2026 TMLR Group
# Apache License 2.0
"""RLTFDataParallelPPOActor: extends DataParallelPPOActor with auxiliary losses.

Joint objective:
    L = L_RL  +  λ_FM · L_FM  +  λ_SD · L_SD

    L_FM = -log p_π(c_t | x_t, y_t)           (CE on tool-response tokens only)
    L_SD = A · (-log π(y_k | x_{k-1}))        (advantage-weighted CE, per-step distillation)

FM/SD tensors are built by RLTFEpisodeRewardManager as a side-effect during reward
computation and stored in batch.meta_info, making them available here.

Zero changes to the base DataParallelPPOActor — all auxiliary logic lives in this file.
"""
from __future__ import annotations

import logging
import os

import torch
from tensordict import TensorDict

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_torch_device
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import rearrange_micro_batches
from verl.workers.actor.dp_actor import DataParallelPPOActor

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class RLTFDataParallelPPOActor(DataParallelPPOActor):
    """Drop-in replacement for DataParallelPPOActor that adds FM and SD backward passes.

    The only public API difference: update_policy() also runs L_FM and/or L_SD if
    the corresponding tensors are present in data.meta_info (put there by
    RLTFEpisodeRewardManager).
    """

    @GPUMemoryLogger(role="dp actor (rltf)", logger=logger)
    def update_policy(self, data: DataProto):
        self.actor_module.train()

        temperature = data.meta_info["temperature"]
        multi_turn = data.meta_info.get("multi_turn", False)

        # ---- Extract auxiliary tensors BEFORE select() strips meta_info ----
        # FM
        fm_weight: float = float(data.meta_info.get("fm_weight", 0.0))
        has_fm = fm_weight > 0.0 and "fm_tensors" in data.meta_info
        if has_fm:
            _fm_t = data.meta_info["fm_tensors"]
            fm_input_ids_all   = _fm_t["input_ids"]
            fm_attn_mask_all   = _fm_t["attention_mask"]
            fm_labels_mask_all = _fm_t["labels_mask"]

        # SD — GRPO-format tensors built by sd_builder; consumed via
        # _forward_micro_batch + rearrange_micro_batches (same path as PPO).
        sd_weight: float = float(data.meta_info.get("sd_weight", 0.0))
        has_sd = sd_weight > 0.0 and "sd_tensors" in data.meta_info
        if has_sd:
            _sd_t = data.meta_info["sd_tensors"]
            sd_prompts_all       = _sd_t["prompts"]
            sd_responses_all     = _sd_t["responses"]
            sd_input_ids_all     = _sd_t["input_ids"]
            sd_attn_mask_all     = _sd_t["attention_mask"]
            sd_position_ids_all  = _sd_t["position_ids"]
            sd_advantages_all    = _sd_t["advantages"]

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
        if multi_turn:
            select_keys.append("loss_mask")
        if self.config.use_kl_loss:
            select_keys.append("ref_log_prob")
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ["multi_modal_inputs"]
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)
            num_mini_batches = len(dataloader)

        metrics = {}
        for _epoch in range(self.config.ppo_epochs):
            for _batch_idx, data in enumerate(dataloader):
                mini_batch = data
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_torch_device().current_device())
                    responses = data["responses"]
                    response_length = responses.size(1)
                    attention_mask = data["attention_mask"]
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    old_log_prob = data["old_log_probs"]
                    advantages = data["advantages"]

                    clip_ratio = self.config.clip_ratio
                    clip_ratio_low = self.config.clip_ratio_low if self.config.clip_ratio_low is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff = self.config.entropy_coeff
                    loss_agg_mode = self.config.loss_agg_mode

                    calculate_entropy = entropy_coeff != 0
                    entropy, log_prob = self._forward_micro_batch(micro_batch=data, temperature=temperature, calculate_entropy=calculate_entropy)

                    pg_loss, pg_clipfrac, ppo_kl, pg_clipfrac_lower = compute_policy_loss(
                        old_log_prob=old_log_prob,
                        log_prob=log_prob,
                        advantages=advantages,
                        response_mask=response_mask,
                        cliprange=clip_ratio,
                        cliprange_low=clip_ratio_low,
                        cliprange_high=clip_ratio_high,
                        clip_ratio_c=clip_ratio_c,
                        loss_agg_mode=loss_agg_mode,
                    )

                    if entropy_coeff != 0:
                        entropy_loss = agg_loss(loss_mat=entropy, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        policy_loss = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        kld = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    append_to_dict(metrics, {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac": pg_clipfrac.detach().item(),
                        "actor/ppo_kl": ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    })

                # ---- Tool-FM: auxiliary CE loss (RLTF-FM §3.2) ----
                # Runs ONCE on the last mini-batch of each epoch, with FM gradients
                # accumulated into the same .grad buffer as the final RL mini-batch.
                # A single _optimizer_step() then applies RL + FM jointly, matching
                # the reference library's "train_step_combined" pattern where both
                # losses share one Adam update.
                is_last_mini_batch = (_batch_idx == num_mini_batches - 1)
                if has_fm and is_last_mini_batch:
                    _device = get_torch_device().current_device()
                    fm_ce_loss = self._compute_fm_loss(
                        fm_input_ids=fm_input_ids_all.to(_device),
                        fm_attn_mask=fm_attn_mask_all.to(_device),
                        fm_labels_mask=fm_labels_mask_all.to(_device),
                        fm_weight=fm_weight,
                        fm_micro_batch_size=8,
                    )
                    if fm_ce_loss is not None:
                        append_to_dict(metrics, {"actor/fm_ce_loss": fm_ce_loss})

                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

            # ---- RLTF-SD: advantage-weighted distillation loss ----
            # Runs ONCE per ppo_epoch (after all PPO mini-batch updates).
            # Reuses _forward_micro_batch + rearrange_micro_batches so the
            # fwd/bwd path is identical to GRPO (remove_padding + dynamic_bsz).
            if has_sd:
                self.actor_optimizer.zero_grad()
                # SD uses raw log π (temperature=1.0), matching the paper and
                # the previous actor_module-based implementation.
                sd_loss_val = self._compute_sd_loss(
                    sd_prompts=sd_prompts_all,
                    sd_responses=sd_responses_all,
                    sd_input_ids=sd_input_ids_all,
                    sd_attn_mask=sd_attn_mask_all,
                    sd_position_ids=sd_position_ids_all,
                    sd_advantages=sd_advantages_all,
                    sd_weight=sd_weight,
                    temperature=1.0,
                )
                if sd_loss_val is not None:
                    append_to_dict(metrics, {"actor/sd_loss": sd_loss_val})
                    sd_grad_norm = self._optimizer_step()
                    append_to_dict(metrics, {"actor/sd_grad_norm": sd_grad_norm.detach().item()})

        self.actor_optimizer.zero_grad()
        return metrics

    # ------------------------------------------------------------------
    # FM loss computation
    # ------------------------------------------------------------------

    def _compute_fm_loss(
        self,
        fm_input_ids: torch.Tensor,
        fm_attn_mask: torch.Tensor,
        fm_labels_mask: torch.Tensor,
        fm_weight: float,
        fm_micro_batch_size: int = 2,
    ):
        """Compute Tool-FM auxiliary CE loss with micro-batching.

        Processes FM examples in micro-batches to avoid OOM from the large
        (n_fm, seq_len, vocab_size) logits tensor. Calls backward() per
        micro-batch so gradients accumulate without retaining the full graph.

        Args:
            fm_input_ids:        (n_fm, fm_seq_len) left-padded token IDs.
            fm_attn_mask:        (n_fm, fm_seq_len) attention mask.
            fm_labels_mask:      (n_fm, fm_seq_len) float; 1 on tool_response tokens.
            fm_weight:           Scalar multiplier λ_FM; applied once on the last mini-batch.
            fm_micro_batch_size: Number of FM examples per forward pass.

        Returns:
            Mean CE loss as a Python float for logging, or None if no target tokens.
        """
        n_fm = fm_input_ids.shape[0]

        with torch.no_grad():
            total_n_target = int(fm_labels_mask[:, 1:].sum().item())
        if total_n_target == 0:
            return None

        total_ce_sum = 0.0
        F = torch.nn.functional

        for start in range(0, n_fm, fm_micro_batch_size):
            end = min(start + fm_micro_batch_size, n_fm)
            chunk_ids  = fm_input_ids[start:end]
            chunk_attn = fm_attn_mask[start:end]
            chunk_mask = fm_labels_mask[start:end]

            output = self.actor_module(input_ids=chunk_ids, attention_mask=chunk_attn, use_cache=False)
            logits = output.logits

            shift_logits = logits[:, :-1, :]
            shift_labels = chunk_ids[:, 1:]
            shift_mask   = chunk_mask[:, 1:]

            if shift_mask.sum() == 0:
                del output, logits, shift_logits, shift_labels, shift_mask
                continue

            log_probs = F.log_softmax(shift_logits, dim=-1)
            token_nll = -log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
            chunk_ce  = (token_nll * shift_mask).sum()

            total_ce_sum += chunk_ce.item()

            scaled = fm_weight * chunk_ce / total_n_target
            scaled.backward()

            del output, logits, shift_logits, shift_labels, shift_mask
            del log_probs, token_nll, chunk_ce, scaled

        return total_ce_sum / total_n_target

    # ------------------------------------------------------------------
    # SD loss computation
    # ------------------------------------------------------------------

    def _compute_sd_loss(
        self,
        sd_prompts: torch.Tensor,
        sd_responses: torch.Tensor,
        sd_input_ids: torch.Tensor,
        sd_attn_mask: torch.Tensor,
        sd_position_ids: torch.Tensor,
        sd_advantages: torch.Tensor,
        sd_weight: float,
        temperature: float,
    ):
        """Compute RLTF-SD advantage-weighted distillation loss, GRPO-aligned.

        L_SD = A · mean_token -log π(y_k | x_{k-1})

        Reuses the PPO forward path (``_forward_micro_batch`` + dynamic
        token-budget packing via ``rearrange_micro_batches``) so SD inherits
        the same ``use_remove_padding`` and dynamic-bsz efficiency as GRPO.
        The only difference from GRPO's policy loss is the absence of the
        importance-ratio / clip term — SD is a pure advantage-weighted NLL.

        Args:
            sd_prompts:      (n_sd, prompt_len) x_{k-1} token IDs (left-padded).
            sd_responses:    (n_sd, resp_len)   y_k token IDs (right-padded).
            sd_input_ids:    (n_sd, prompt_len + resp_len) concat of the above.
            sd_attn_mask:    (n_sd, prompt_len + resp_len) combined attention mask.
            sd_position_ids: (n_sd, prompt_len + resp_len) cumsum-style positions.
            sd_advantages:   (n_sd,) per-sample GRPO advantage.
            sd_weight:       Scalar multiplier (full weight, no pre-scaling).
            temperature:     Softmax temperature (pass through from RL loop).

        Returns:
            Mean advantage-weighted NLL as a Python float for logging, or None.
        """
        n_sd = sd_input_ids.shape[0]
        if n_sd == 0:
            return None

        # Wrap the SD tensors as a TensorDict so rearrange_micro_batches can
        # slice them together with per-sample advantages.
        sd_batch = TensorDict(
            {
                "prompts":        sd_prompts,
                "responses":      sd_responses,
                "input_ids":      sd_input_ids,
                "attention_mask": sd_attn_mask,
                "position_ids":   sd_position_ids,
                "sd_advantages":  sd_advantages,
            },
            batch_size=[n_sd],
        )

        max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
        micro_batches, _ = rearrange_micro_batches(batch=sd_batch, max_token_len=max_token_len)

        total_loss_sum = 0.0

        for mb in micro_batches:
            mb_dict = {k: v.to(get_torch_device().current_device()) for k, v in mb.items()}

            # log_prob shape: (chunk, response_len) — per-token log π on y_k only.
            _, log_prob = self._forward_micro_batch(
                micro_batch=mb_dict,
                temperature=temperature,
                calculate_entropy=False,
            )

            response_length = mb_dict["responses"].size(-1)
            response_mask = mb_dict["attention_mask"][:, -response_length:].to(log_prob.dtype)

            # Per-sample mean NLL over valid y_k tokens.
            per_sample_n = response_mask.sum(dim=-1).clamp(min=1)           # (chunk,)
            per_sample_nll = -(log_prob * response_mask).sum(dim=-1) / per_sample_n  # (chunk,)

            advantages = mb_dict["sd_advantages"].to(log_prob.dtype)         # (chunk,)
            chunk_loss = (per_sample_nll * advantages).sum()                 # sum, not mean

            total_loss_sum += chunk_loss.item()

            # Divide by n_sd so the total gradient contribution across all
            # micro-batches equals sd_weight × mean_{i}(A_i · mean_nll_i).
            scaled = sd_weight * chunk_loss / n_sd
            scaled.backward()

            del log_prob, response_mask, per_sample_n, per_sample_nll
            del advantages, chunk_loss, scaled

        return total_loss_sum / n_sd

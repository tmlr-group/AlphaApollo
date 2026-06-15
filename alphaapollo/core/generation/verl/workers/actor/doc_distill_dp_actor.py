# Copyright 2026 TMLR Group
# Apache License 2.0
"""DocDistillDataParallelPPOActor: extends DataParallelPPOActor with Doc-Distill KL loss.

Joint objective (Doc-Distill method):
    L = L_RL  +  λ · Σ_i  R · KL( π_θ(r_{i+1} | with d_i) ‖ π_θ(r_{i+1} | without d_i) )

The KL loss uses *the same model weights* for both teacher (d_i in context) and
student (d_i attention-masked).  There is no external teacher model.

Doc-Distill tensors are built by DocDistillEpisodeRewardManager as a side-effect
during reward computation and stored in batch.meta_info, making them available here.

Zero changes to the base DataParallelPPOActor — all Doc-Distill logic lives here.
"""
from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F

from verl import DataProto
from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, kl_penalty
from verl.utils.debug import GPUMemoryLogger
from verl.utils.device import get_torch_device
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import rearrange_micro_batches
from verl.workers.actor.dp_actor import DataParallelPPOActor

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DocDistillDataParallelPPOActor(DataParallelPPOActor):
    """Drop-in replacement for DataParallelPPOActor that adds the Doc-Distill KL pass.

    The only public API difference: update_policy() also runs the Doc-Distill
    KL backward if doc_distill_tensors are present in data.meta_info (placed
    there by DocDistillEpisodeRewardManager).
    """

    @GPUMemoryLogger(role="dp actor (doc-distill)", logger=logger)
    def update_policy(self, data: DataProto):
        self.actor_module.train()

        temperature = data.meta_info["temperature"]
        multi_turn  = data.meta_info.get("multi_turn", False)

        # ── Extract Doc-Distill tensors BEFORE select() strips meta_info ────────
        doc_distill_weight: float = float(data.meta_info.get("doc_distill_weight", 0.0))
        has_dd = doc_distill_weight > 0.0 and "doc_distill_tensors" in data.meta_info
        if has_dd:
            _dd = data.meta_info["doc_distill_tensors"]
            dd_input_ids_all      = _dd["input_ids"]          # (n_pairs, seq_len)
            dd_teacher_mask_all   = _dd["teacher_attn_mask"]  # (n_pairs, seq_len)
            dd_student_mask_all   = _dd["student_attn_mask"]  # (n_pairs, seq_len)
            dd_target_mask_all    = _dd["target_mask"]        # (n_pairs, seq_len)
            dd_rewards_all        = _dd["rewards"]             # (n_pairs,)

        select_keys = ["responses", "input_ids", "attention_mask", "position_ids",
                       "old_log_probs", "advantages"]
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

                # ── RL micro-batch loop (identical to base DataParallelPPOActor) ──
                for data in micro_batches:
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_torch_device().current_device())
                    responses      = data["responses"]
                    response_length = responses.size(1)
                    attention_mask = data["attention_mask"]
                    if multi_turn:
                        response_mask = data["loss_mask"][:, -response_length:]
                    else:
                        response_mask = attention_mask[:, -response_length:]

                    old_log_prob = data["old_log_probs"]
                    advantages   = data["advantages"]

                    clip_ratio      = self.config.clip_ratio
                    clip_ratio_low  = self.config.clip_ratio_low  if self.config.clip_ratio_low  is not None else clip_ratio
                    clip_ratio_high = self.config.clip_ratio_high if self.config.clip_ratio_high is not None else clip_ratio
                    clip_ratio_c    = self.config.get("clip_ratio_c", 3.0)
                    entropy_coeff   = self.config.entropy_coeff
                    loss_agg_mode   = self.config.loss_agg_mode

                    calculate_entropy = entropy_coeff != 0
                    entropy, log_prob = self._forward_micro_batch(
                        micro_batch=data, temperature=temperature,
                        calculate_entropy=calculate_entropy,
                    )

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
                        policy_loss  = pg_loss - entropy_loss * entropy_coeff
                    else:
                        policy_loss  = pg_loss

                    if self.config.use_kl_loss:
                        ref_log_prob = data["ref_log_prob"]
                        kld      = kl_penalty(logprob=log_prob, ref_logprob=ref_log_prob, kl_penalty=self.config.kl_loss_type)
                        kl_loss  = agg_loss(loss_mat=kld, loss_mask=response_mask, loss_agg_mode=loss_agg_mode)
                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics["actor/kl_loss"] = kl_loss.detach().item()
                        metrics["actor/kl_coef"] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()  # ← first backward: RL gradient

                    append_to_dict(metrics, {
                        "actor/pg_loss":           pg_loss.detach().item(),
                        "actor/pg_clipfrac":       pg_clipfrac.detach().item(),
                        "actor/ppo_kl":            ppo_kl.detach().item(),
                        "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                    })

                # ── Doc-Distill: KL loss (last mini-batch per epoch only) ────────
                # Mirrors the FM pattern: runs once per epoch on the last mini-batch,
                # accumulating into the same .grad buffer as the final RL mini-batch.
                # A single _optimizer_step() applies RL + Doc-Distill jointly.
                is_last_mini_batch = (_batch_idx == num_mini_batches - 1)
                if has_dd and is_last_mini_batch:
                    _device = get_torch_device().current_device()
                    dd_micro_batch_size = self.config.get("doc_distill_micro_batch_size", 2)
                    dd_kl_scalar = self._compute_doc_distill_loss(
                        input_ids=dd_input_ids_all.to(_device),
                        teacher_attn_mask=dd_teacher_mask_all.to(_device),
                        student_attn_mask=dd_student_mask_all.to(_device),
                        target_mask=dd_target_mask_all.to(_device),
                        rewards=dd_rewards_all.to(_device),
                        weight=doc_distill_weight,
                        micro_batch_size=dd_micro_batch_size,
                    )
                    if dd_kl_scalar is not None:
                        append_to_dict(metrics, {"actor/doc_distill_kl": dd_kl_scalar})

                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})

        self.actor_optimizer.zero_grad()
        return metrics

    # ──────────────────────────────────────────────────────────────────────────
    # Doc-Distill KL loss
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_doc_distill_loss(
        self,
        input_ids: torch.Tensor,
        teacher_attn_mask: torch.Tensor,
        student_attn_mask: torch.Tensor,
        target_mask: torch.Tensor,
        rewards: torch.Tensor,
        weight: float,
        micro_batch_size: int = 2,
    ):
        """Compute the Doc-Distill KL loss with micro-batching and per-chunk backward.

        For each teacher/student pair (i), computes:
            loss_i = weight · R_i · KL( p_teacher_i ‖ p_student_i )

        where KL is summed over target (r_{i+1}) token positions and averaged
        over the vocabulary.

        Two forward passes per chunk:
          1. Teacher: actor_module(input_ids, teacher_attn_mask) → teacher logits
          2. Student: actor_module(input_ids, student_attn_mask) → student logits
        Backward is called per chunk so the full (n_pairs, seq_len, vocab) logit
        tensor is never held in memory for more than one chunk at a time.

        Args:
            input_ids:         (n_pairs, seq_len) shared token IDs.
            teacher_attn_mask: (n_pairs, seq_len) 1 on valid tokens.
            student_attn_mask: (n_pairs, seq_len) 1 on valid tokens, 0 on d_i span.
            target_mask:       (n_pairs, seq_len) 1 on r_{i+1} token positions.
            rewards:           (n_pairs,) trajectory outcome reward R.
            weight:            Scalar multiplier λ.
            micro_batch_size:  Number of pairs per forward chunk.

        Returns:
            Mean per-token KL as a Python float for logging, or None if no target tokens.
        """
        n_pairs = input_ids.shape[0]

        # Count total target tokens for normalisation
        with torch.no_grad():
            # target_mask is on the flat sequence; shift by 1 for next-token prediction
            # We compute KL at position t to predict token t+1, so target logits are at t
            # and target tokens are at t+1.  The mask is already aligned with positions.
            # Total KL targets = number of 1s in target_mask (each position = one KL term)
            total_targets = int(target_mask.sum().item())
        if total_targets == 0:
            return None

        total_kl_sum = 0.0

        for start in range(0, n_pairs, micro_batch_size):
            end = min(start + micro_batch_size, n_pairs)

            chunk_ids          = input_ids[start:end]          # (chunk, seq_len)
            chunk_teacher_mask = teacher_attn_mask[start:end]  # (chunk, seq_len)
            chunk_student_mask = student_attn_mask[start:end]  # (chunk, seq_len)
            chunk_target       = target_mask[start:end]         # (chunk, seq_len)
            chunk_rewards      = rewards[start:end]             # (chunk,)

            # Skip chunks with no target tokens
            if chunk_target.sum() == 0:
                continue

            # ── Teacher forward (stop-gradient) ──────────────────────────────
            # Teacher logits are used only as a fixed reference distribution.
            # Gradients must NOT flow through the teacher: if they did, the
            # teacher-side term ∂p_teacher/∂θ · log(p_teacher/p_student) would
            # push the teacher distribution away from the student, opposing the
            # distillation objective and causing training instability.
            with torch.no_grad():
                teacher_out    = self.actor_module(input_ids=chunk_ids, attention_mask=chunk_teacher_mask, use_cache=False)
                teacher_logits = teacher_out.logits.detach()  # (chunk, seq_len, vocab)

            # ── Student forward (with gradient) ──────────────────────────────
            # Only the student path contributes gradients.  The effective update is:
            #   -p_teacher · ∂log_p_student/∂θ  →  pulls student toward teacher.
            student_out    = self.actor_module(input_ids=chunk_ids, attention_mask=chunk_student_mask, use_cache=False)
            student_logits = student_out.logits  # (chunk, seq_len, vocab)

            # ── KL divergence on target positions ────────────────────────────
            # Next-token prediction convention:
            # logits[:, t, :] predicts the token at position t+1.
            # target_mask[:, t] = 1 means "position t contributes to KL."
            # Shift logits left by 1 and align with target_mask[:, 1:].
            shift_teacher = teacher_logits[:, :-1, :]   # (chunk, seq_len-1, vocab)
            shift_student = student_logits[:, :-1, :]   # (chunk, seq_len-1, vocab)
            shift_target  = chunk_target[:, 1:]          # (chunk, seq_len-1)

            if shift_target.sum() == 0:
                del teacher_out, teacher_logits, student_out, student_logits
                del shift_teacher, shift_student, shift_target
                continue

            # teacher_logprob has no grad (already detached); student_logprob has grad.
            teacher_logprob = F.log_softmax(shift_teacher, dim=-1)  # (chunk, L, vocab), no grad
            student_logprob = F.log_softmax(shift_student, dim=-1)  # (chunk, L, vocab), grad

            # KL(p_teacher || p_student) = sum_v p_teacher_v * (log p_teacher_v - log p_student_v)
            # The teacher term log p_teacher_v is a constant w.r.t. θ and contributes
            # no gradient; only -p_teacher_v · log p_student_v drives the update.
            kl_per_token_vocab = torch.exp(teacher_logprob) * (teacher_logprob - student_logprob)
            kl_per_position    = kl_per_token_vocab.sum(dim=-1)   # (chunk, seq_len-1)

            # Apply target mask and reward weighting: R_i · KL_i at each position
            # rewards shape: (chunk,) → broadcast to (chunk, 1)
            # Clamp to [0, ∞): failed trajectories (R < 0) contribute no signal per §4.3
            weighted_kl = chunk_rewards.clamp(min=0).unsqueeze(-1) * kl_per_position * shift_target  # (chunk, L)

            chunk_kl_sum = weighted_kl.sum()
            total_kl_sum += chunk_kl_sum.item()

            # Backward: normalise by total_targets so gradient scale is stable
            scaled = weight * chunk_kl_sum / total_targets
            scaled.backward()

            del teacher_out, teacher_logits, student_out, student_logits
            del shift_teacher, shift_student, shift_target
            del teacher_logprob, student_logprob, kl_per_token_vocab, kl_per_position
            del weighted_kl, chunk_kl_sum, scaled

        return total_kl_sum / total_targets  # mean per-target-token KL for logging

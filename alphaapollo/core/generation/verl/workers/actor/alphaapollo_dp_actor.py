# Copyright 2026 TMLR Group
# Apache License 2.0
"""AlphaApolloDataParallelPPOActor: unified actor for all AlphaApollo RL pipelines.

Replaces RLTFDataParallelPPOActor (rltf_dp_actor.py) and
DocDistillDataParallelPPOActor (doc_distill_dp_actor.py).

Joint objective (all terms optional, activated by weight > 0 and tensors present):
    L = L_RL
      + λ_FM  · L_FM          (CE on tool-response tokens c_t)
      + λ_SD  · L_SD          (advantage-weighted NLL on y_k | x_{k-1})
      + λ_DD  · L_DocDistill  (KL between teacher / student, document masked)

Update schedule:
    Per mini-batch : RL loss + FM (last mini-batch of epoch) + DocDistill → one optimizer step
    Per epoch      : SD → separate zero_grad + optimizer step

Tensors for each mode are built by the corresponding reward manager as a
side-effect during reward computation and stored in batch.meta_info.

Config keys:
    actor.use_kl_loss            bool  — whether to add KL-from-ref penalty
    actor.kl_loss_coef           float — coefficient for KL-from-ref
    actor.kl_loss_type           str   — "low_var_kl" etc.
    actor.entropy_coeff          float — entropy bonus coefficient (0 = disabled)
    actor.doc_distill_micro_batch_size  int — micro-batch size for Doc-Distill fwd passes
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager

import torch
import torch.nn.functional as F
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

# Wrap non-final micro-batch backward() in FSDP.no_sync() to skip their
# reduce-scatter; only the final micro-batch triggers the all-ranks sync.
# Trade-off: gradients stay unsharded between micro-batches (~2x grad memory
# per rank during the mini-batch). Disable with ALPHAAPOLLO_USE_FSDP_NO_SYNC=0
# if memory-pressured (e.g. when another process shares the GPU).
_USE_FSDP_NO_SYNC = os.getenv("ALPHAAPOLLO_USE_FSDP_NO_SYNC", "1") == "1"


@contextmanager
def _maybe_no_sync(module, skip: bool):
    if skip and _USE_FSDP_NO_SYNC and hasattr(module, "no_sync"):
        with module.no_sync():
            yield
    else:
        yield


class AlphaApolloDataParallelPPOActor(DataParallelPPOActor):
    """Unified drop-in replacement for DataParallelPPOActor.

    Activates FM, SD, and/or Doc-Distill auxiliary losses when the
    corresponding tensors are present in data.meta_info and the
    respective weight is > 0.  Modes that are not configured simply
    add zero overhead — no tensors, no loss, no backward pass.
    """

    @GPUMemoryLogger(role="dp actor (alphaapollo)", logger=logger)
    def update_policy(self, data: DataProto):
        self.actor_module.train()

        temperature = data.meta_info["temperature"]
        multi_turn  = data.meta_info.get("multi_turn", False)

        # ── Extract auxiliary tensors BEFORE select() strips meta_info ────────

        # FM (Tool Feedback Modelling): CE on tool-response tokens
        fm_weight: float = float(data.meta_info.get("fm_weight", 0.0))
        has_fm = fm_weight > 0.0 and "fm_tensors" in data.meta_info
        if has_fm:
            _fm = data.meta_info["fm_tensors"]
            fm_input_ids_all   = _fm["input_ids"]
            fm_attn_mask_all   = _fm["attention_mask"]
            fm_labels_mask_all = _fm["labels_mask"]

        # SD (Self-Distillation): advantage-weighted NLL on y_k | x_{k-1}
        sd_weight: float = float(data.meta_info.get("sd_weight", 0.0))
        has_sd = sd_weight > 0.0 and "sd_tensors" in data.meta_info
        if has_sd:
            _sd = data.meta_info["sd_tensors"]
            sd_prompts_all      = _sd["prompts"]
            sd_responses_all    = _sd["responses"]
            sd_input_ids_all    = _sd["input_ids"]
            sd_attn_mask_all    = _sd["attention_mask"]
            sd_position_ids_all = _sd["position_ids"]
            sd_advantages_all   = _sd["advantages"]

        # Doc-Distill: KL between teacher (doc visible) and student (doc masked)
        doc_distill_weight: float = float(data.meta_info.get("doc_distill_weight", 0.0))
        has_dd = doc_distill_weight > 0.0 and "doc_distill_tensors" in data.meta_info
        if has_dd:
            _dd = data.meta_info["doc_distill_tensors"]
            dd_input_ids_all    = _dd["input_ids"]
            dd_teacher_mask_all = _dd["teacher_attn_mask"]
            dd_student_mask_all = _dd["student_attn_mask"]
            dd_target_mask_all  = _dd["target_mask"]
            dd_rewards_all      = _dd["rewards"]

        # ── Build PPO dataloader ──────────────────────────────────────────────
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

                micro_batches = list(micro_batches)
                n_mb = len(micro_batches)

                self.actor_optimizer.zero_grad()

                # Accumulate micro-batch stats as GPU tensors and convert with a
                # single CPU sync after the loop — one .tolist() instead of
                # ~4-5 .item() calls per micro-batch.
                _pg_loss_buf = []
                _pg_clip_buf = []
                _ppo_kl_buf = []
                _pg_clip_lo_buf = []
                _kl_loss_buf = []

                # ── RL micro-batch loop ───────────────────────────────────────
                for _mb_idx, data in enumerate(micro_batches):
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(get_torch_device().current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(get_torch_device().current_device())
                    responses       = data["responses"]
                    response_length = responses.size(1)
                    attention_mask  = data["attention_mask"]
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
                        _kl_loss_buf.append(kl_loss.detach())

                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    with _maybe_no_sync(self.actor_module, skip=_mb_idx < n_mb - 1):
                        loss.backward()

                    _pg_loss_buf.append(pg_loss.detach())
                    _pg_clip_buf.append(pg_clipfrac.detach())
                    _ppo_kl_buf.append(ppo_kl.detach())
                    _pg_clip_lo_buf.append(pg_clipfrac_lower.detach())

                # Single CPU sync for all RL micro-batch stats.
                if _pg_loss_buf:
                    _stacked = torch.stack([
                        torch.stack(_pg_loss_buf).float(),
                        torch.stack(_pg_clip_buf).float(),
                        torch.stack(_ppo_kl_buf).float(),
                        torch.stack(_pg_clip_lo_buf).float(),
                    ]).cpu().tolist()
                    _pg_vals, _clip_vals, _kl_vals, _clip_lo_vals = _stacked
                    for _pg, _cl, _pk, _cl_lo in zip(_pg_vals, _clip_vals, _kl_vals, _clip_lo_vals):
                        append_to_dict(metrics, {
                            "actor/pg_loss":           _pg,
                            "actor/pg_clipfrac":       _cl,
                            "actor/ppo_kl":            _pk,
                            "actor/pg_clipfrac_lower": _cl_lo,
                        })
                if _kl_loss_buf:
                    # Preserve "last micro-batch wins" overwrite semantics for kl_loss.
                    metrics["actor/kl_loss"] = _kl_loss_buf[-1].item()
                    metrics["actor/kl_coef"] = self.config.kl_loss_coef

                # ── FM: CE loss on tool-response tokens (last mini-batch per epoch) ──
                # Gradients accumulate into the same .grad buffer as the final RL
                # mini-batch; one _optimizer_step() applies RL + FM jointly.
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

                # ── Doc-Distill: KL loss (last mini-batch per epoch only) ────────
                # Mirrors the FM pattern: runs once, gradients accumulate into the
                # last RL mini-batch's .grad buffer, applied in a single optimizer step.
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

            # ── SD: advantage-weighted distillation loss (once per epoch) ─────
            # Separate optimizer step so SD gradients don't mix with RL gradients.
            if has_sd:
                self.actor_optimizer.zero_grad()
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

    # ──────────────────────────────────────────────────────────────────────────
    # FM loss
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_fm_loss(
        self,
        fm_input_ids: torch.Tensor,
        fm_attn_mask: torch.Tensor,
        fm_labels_mask: torch.Tensor,
        fm_weight: float,
        fm_micro_batch_size: int = 2,
    ):
        """Compute Tool-FM auxiliary CE loss with micro-batching.

        Args:
            fm_input_ids:        (n_fm, fm_seq_len) left-padded token IDs.
            fm_attn_mask:        (n_fm, fm_seq_len) attention mask.
            fm_labels_mask:      (n_fm, fm_seq_len) float; 1 on tool_response tokens.
            fm_weight:           Scalar multiplier λ_FM.
            fm_micro_batch_size: Number of FM examples per forward pass.

        Returns:
            Mean CE loss as a Python float for logging, or None if no target tokens.
        """
        n_fm = fm_input_ids.shape[0]

        with torch.no_grad():
            total_n_target = int(fm_labels_mask[:, 1:].sum().item())
        if total_n_target == 0:
            return None

        _device = get_torch_device().current_device()
        total_ce_sum = torch.zeros((), device=_device, dtype=torch.float32)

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

            total_ce_sum = total_ce_sum + chunk_ce.detach().to(total_ce_sum.dtype)

            scaled = fm_weight * chunk_ce / total_n_target
            scaled.backward()

            del output, logits, shift_logits, shift_labels, shift_mask
            del log_probs, token_nll, chunk_ce, scaled

        return (total_ce_sum / total_n_target).item()

    # ──────────────────────────────────────────────────────────────────────────
    # SD loss
    # ──────────────────────────────────────────────────────────────────────────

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
        """Compute RLTF-SD advantage-weighted distillation loss.

        L_SD = A · mean_token -log π(y_k | x_{k-1})

        Args:
            sd_prompts:      (n_sd, prompt_len) x_{k-1} token IDs (left-padded).
            sd_responses:    (n_sd, resp_len)   y_k token IDs (right-padded).
            sd_input_ids:    (n_sd, prompt_len + resp_len) concat.
            sd_attn_mask:    (n_sd, prompt_len + resp_len) combined attention mask.
            sd_position_ids: (n_sd, prompt_len + resp_len) cumsum-style positions.
            sd_advantages:   (n_sd,) per-sample GRPO advantage.
            sd_weight:       Scalar multiplier.
            temperature:     Softmax temperature (use 1.0 for raw log π).

        Returns:
            Mean advantage-weighted NLL as a Python float for logging, or None.
        """
        n_sd = sd_input_ids.shape[0]
        if n_sd == 0:
            return None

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
        micro_batches = list(micro_batches)
        n_mb = len(micro_batches)

        _device = get_torch_device().current_device()
        total_loss_sum = torch.zeros((), device=_device, dtype=torch.float32)

        for _mb_idx, mb in enumerate(micro_batches):
            mb_dict = {k: v.to(_device) for k, v in mb.items()}

            _, log_prob = self._forward_micro_batch(
                micro_batch=mb_dict,
                temperature=temperature,
                calculate_entropy=False,
            )

            response_length = mb_dict["responses"].size(-1)
            response_mask = mb_dict["attention_mask"][:, -response_length:].to(log_prob.dtype)

            per_sample_n   = response_mask.sum(dim=-1).clamp(min=1)
            per_sample_nll = -(log_prob * response_mask).sum(dim=-1) / per_sample_n

            advantages = mb_dict["sd_advantages"].to(log_prob.dtype)
            chunk_loss = (per_sample_nll * advantages).sum()

            total_loss_sum = total_loss_sum + chunk_loss.detach().to(total_loss_sum.dtype)

            scaled = sd_weight * chunk_loss / n_sd
            with _maybe_no_sync(self.actor_module, skip=_mb_idx < n_mb - 1):
                scaled.backward()

            del log_prob, response_mask, per_sample_n, per_sample_nll
            del advantages, chunk_loss, scaled

        return (total_loss_sum / n_sd).item()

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
        """Compute Doc-Distill KL loss with micro-batching and per-chunk backward.

        L_DD = weight · Σ_i R_i · KL( π_θ(r_{i+1} | with d_i) ‖ π_θ(r_{i+1} | d_i masked) )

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

        with torch.no_grad():
            total_targets = int(target_mask.sum().item())
        if total_targets == 0:
            return None

        _device = get_torch_device().current_device()
        total_kl_sum = torch.zeros((), device=_device, dtype=torch.float32)

        for start in range(0, n_pairs, micro_batch_size):
            end = min(start + micro_batch_size, n_pairs)

            chunk_ids          = input_ids[start:end]
            chunk_teacher_mask = teacher_attn_mask[start:end]
            chunk_student_mask = student_attn_mask[start:end]
            chunk_target       = target_mask[start:end]
            chunk_rewards      = rewards[start:end]

            if chunk_target.sum() == 0:
                continue

            # Teacher forward (stop-gradient)
            with torch.no_grad():
                teacher_out    = self.actor_module(input_ids=chunk_ids, attention_mask=chunk_teacher_mask, use_cache=False)
                teacher_logits = teacher_out.logits.detach()

            # Student forward (with gradient)
            student_out    = self.actor_module(input_ids=chunk_ids, attention_mask=chunk_student_mask, use_cache=False)
            student_logits = student_out.logits

            shift_teacher = teacher_logits[:, :-1, :]
            shift_student = student_logits[:, :-1, :]
            shift_target  = chunk_target[:, 1:]

            if shift_target.sum() == 0:
                del teacher_out, teacher_logits, student_out, student_logits
                del shift_teacher, shift_student, shift_target
                continue

            teacher_logprob = F.log_softmax(shift_teacher, dim=-1)
            student_logprob = F.log_softmax(shift_student, dim=-1)

            kl_per_token_vocab = torch.exp(teacher_logprob) * (teacher_logprob - student_logprob)
            kl_per_position    = kl_per_token_vocab.sum(dim=-1)

            weighted_kl = chunk_rewards.clamp(min=0).unsqueeze(-1) * kl_per_position * shift_target
            chunk_kl_sum = weighted_kl.sum()
            total_kl_sum = total_kl_sum + chunk_kl_sum.detach().to(total_kl_sum.dtype)

            scaled = weight * chunk_kl_sum / total_targets
            scaled.backward()

            del teacher_out, teacher_logits, student_out, student_logits
            del shift_teacher, shift_student, shift_target
            del teacher_logprob, student_logprob, kl_per_token_vocab, kl_per_position
            del weighted_kl, chunk_kl_sum, scaled

        return (total_kl_sum / total_targets).item()

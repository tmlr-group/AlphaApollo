"""Causal-LM forward step, batch fetcher, and LM loss for pretrain (LEAN smoke cut).

Shapes adapted from Megatron-LM ``pretrain_gpt.py`` (megatron-core 0.19.0,
copyright NVIDIA, BSD-3). This is the **lean, single-parallel-degree** version:
it assumes ``tensor_model_parallel_size = pipeline_model_parallel_size =
context_parallel_size = 1`` (one GPU), which is all the de-risk smoke needs.

For real TP/PP/CP runs, REPLACE ``get_batch`` with the rank-aware version from
``pretrain_gpt.py`` (it does TP broadcast via ``get_batch_on_this_tp_rank``,
CP gather via ``get_batch_on_this_cp_rank``, packed-seq / VP / MTP handling).
The ``forward_step`` / ``loss_func`` shapes stay the same.

Runtime-verify in ``alphaapollo-v3`` once installed.
"""
from __future__ import annotations

from functools import partial

import torch


def get_batch(data_iterator):
    """Lean batch fetcher for TP=PP=CP=1: pull next batch, move tensors to cuda.

    ``GPTDataset`` / ``MockGPTDataset`` yield a dict with at least
    ``tokens``, ``position_ids``, ``attention_mask``, ``labels``, ``loss_mask``.
    """
    batch = next(data_iterator)
    out = {}
    for key, val in batch.items():
        out[key] = val.cuda(non_blocking=True) if torch.is_tensor(val) else val
    return out


def loss_func(loss_mask, output_tensor):
    """Standard causal-LM loss: sum(per-token loss * loss_mask) / num_tokens.

    Returns ``(loss_scalar, num_tokens, report)`` — the contract Megatron's
    forward-backward loop expects from a loss callable.
    """
    losses = output_tensor.float().view(-1)
    loss_mask = loss_mask.float().view(-1)
    loss = torch.sum(losses * loss_mask)
    num_tokens = loss_mask.sum().clone().detach().to(torch.int)
    report = {"lm loss": torch.cat([loss.clone().detach().view(1), num_tokens.view(1)])}

    # NaN guard (cheap; Megatron's full version also checks Inf / spiky loss via
    # the rerun state machine — add if needed).
    from megatron.training import get_args

    args = get_args()
    if getattr(args, "check_for_nan_in_loss_and_grad", False) and torch.isnan(loss):
        raise FloatingPointError("found NaN in local forward loss calculation")

    return loss, num_tokens, report


def forward_step(data_iterator, model):
    """One forward training step.

    Returns ``(output_tensor, loss_func_partial)`` where ``output_tensor`` is the
    per-token loss from the mcore GPTModel (it applies ``loss_mask`` internally
    when ``labels`` + ``loss_mask`` are passed) and ``loss_func_partial`` reduces
    it to a scalar for the backward pass.
    """
    batch = get_batch(data_iterator)
    output_tensor = model(
        batch["tokens"],
        batch["position_ids"],
        batch.get("attention_mask"),
        labels=batch.get("labels"),
        loss_mask=batch.get("loss_mask"),
    )
    return output_tensor, partial(loss_func, batch.get("loss_mask"))

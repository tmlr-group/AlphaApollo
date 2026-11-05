#!/usr/bin/env bash
# AlphaApollo Qwen-architecture pretrain smoke — Transformer Engine (single unified env).
#
# Pretrains a Qwen2.5-0.5B-arch model (GQA 14->2, SwiGLU, RoPE theta=1e6,
# RMSNorm, 28 layers x 896 hidden, ~0.55B params) FROM SCRATCH on mock data via
# `alphaapollo.learning.off_policy.pretrain.main_pretrain`, using mcore 0.18 + Transformer Engine
# fused kernels (--transformer-impl transformer_engine) + flash-attn attention.
# Produces a torch_dist checkpoint at $CKPT; `checkpoint_bridge.py` then exports
# it to HuggingFace Qwen2ForCausalLM for the RL env (alphaapollo-unify) to consume.
#
# ENV: runs in the unified env (alphaapollo-unify, torch 2.11 + TE 2.17 + mcore 0.18
# + bridge 0.5.0 — full-chain single-env flow validated 2026-08-25), or the optional
# alphaapollo-pretrain fast lane (torch 2.12). The same unified env also runs the RL
# side — the HF checkpoint is the artifact crossing, not an env boundary.
# See docs/archive/design/pretrain-extension.md.
#
# NOTE on attention: flash-attn 2.7.4.post1 (source-built in the env) provides
# the flash backend. TE's cuDNN *fused* attention hits CUDNN_STATUS_BAD_PARAM on
# this Qwen config, so flash is used (TE auto-engages it once flash-attn imports;
# --attention-backend flash makes it explicit). Do NOT use flash-attn 2.8.x — its
# FA4/cute path conflicts with modelopt's nvidia-cutlass-dsl in this env.
#
# The env's conda activate.d hooks already set LD_LIBRARY_PATH (nccl/cudnn) and
# PYTHONPATH (Megatron-LM-bridge clone root, for the full megatron namespace).
#
# NOTE on bias layout: --disable-bias-linear --add-qkv-bias reproduces Qwen2.5 exactly
# (q/k/v bias only). mcore's default add_bias_linear also trains o_proj/MLP biases, which
# HF Qwen2 has no slot for — the converter would have to DROP them, so the exported model
# would not be the trained one.
#
# USAGE:  CUDA_VISIBLE_DEVICES=1 bash examples/integrations/hebe/pretrain/run_pretrain_qwen_smoke.sh
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
TRAIN_ITERS="${TRAIN_ITERS:-3}"
CKPT="${CKPT:-/tmp/aa_qwen_smoke_ckpt}"
# Activate your training env: conda activate alphaapollo-unify (or alphaapollo-pretrain)

torchrun --nproc_per_node 1 --nnodes 1 --master_port 29540 \
  -m alphaapollo.learning.off_policy.pretrain.main_pretrain \
  --num-layers 28 --hidden-size 896 --num-attention-heads 14 --num-query-groups 2 --ffn-hidden-size 4864 \
  --seq-length 512 --max-position-embeddings 512 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --micro-batch-size 2 --global-batch-size 8 \
  --train-iters "$TRAIN_ITERS" --eval-iters 0 --eval-interval 5 \
  --mock-data --vocab-size 151936 \
  --tokenizer-type NullTokenizer --null-tokenizer-eod-id 151915 \
  --swiglu --normalization RMSNorm --position-embedding-type rope --rotary-base 1000000 \
  --use-rotary-position-embeddings --group-query-attention \
  --add-qkv-bias --disable-bias-linear \
  --transformer-impl transformer_engine --attention-backend flash --bf16 --distributed-backend nccl \
  --no-persist-layer-norm --no-gradient-accumulation-fusion \
  --lr 1.0e-4 --lr-decay-style constant --min-lr 1.0e-5 --weight-decay 0.01 --clip-grad 1.0 \
  --initial-loss-scale 65536 --log-interval 1 \
  --exit-interval "$TRAIN_ITERS" --save-interval "$TRAIN_ITERS" \
  --save "$CKPT" --load "$CKPT"

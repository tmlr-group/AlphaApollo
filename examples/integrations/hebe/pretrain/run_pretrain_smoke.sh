#!/usr/bin/env bash
# AlphaApollo pretrain SMOKE — Transformer Engine (single unified env).
#
# Drives `alphaapollo.learning.off_policy.pretrain.main_pretrain` end-to-end with --mock-data (no
# corpus) and Transformer Engine fused kernels + flash-attn attention. A tiny
# model (2 layers, hidden 128) — a fast pipeline check, NOT a real model. For the
# real Qwen2.5-0.5B-arch smoke see run_pretrain_qwen_smoke.sh.
#
# Runs in the unified env (alphaapollo-unify: torch 2.11 + TE 2.17 + mcore 0.18
# + bridge 0.5.0 + flash-attn 2.7.4.post1; single-env flow validated 2026-08-25), or
# the optional alphaapollo-pretrain fast lane (torch 2.12). The same unified env also
# runs the RL side — the HF checkpoint is the artifact crossing, not an env boundary.
# Conda activate.d hooks set LD_LIBRARY_PATH + PYTHONPATH.
#
# USAGE:  CUDA_VISIBLE_DEVICES=1 bash examples/integrations/hebe/pretrain/run_pretrain_smoke.sh
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
TRAIN_ITERS="${TRAIN_ITERS:-5}"
CKPT="${CKPT:-/tmp/aa_pretrain_smoke_ckpt}"

# Activate your pretrain env (adjust path or use: eval "$(conda shell.bash hook)")
conda activate "${AA_PRETRAIN_ENV:-alphaapollo-unify}"

torchrun --nproc_per_node 1 --nnodes 1 --master_port 29530 \
  -m alphaapollo.learning.off_policy.pretrain.main_pretrain \
  --num-layers 2 --hidden-size 128 --num-attention-heads 4 --ffn-hidden-size 512 \
  --seq-length 256 --max-position-embeddings 256 \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --micro-batch-size 2 --global-batch-size 8 \
  --train-iters "$TRAIN_ITERS" --eval-iters 0 --eval-interval 5 \
  --mock-data --vocab-size 8192 \
  --tokenizer-type NullTokenizer --null-tokenizer-eod-id 8191 \
  --transformer-impl transformer_engine --attention-backend flash --bf16 --distributed-backend nccl \
  --no-persist-layer-norm --no-gradient-accumulation-fusion \
  --lr 1.0e-4 --lr-decay-style constant --min-lr 1.0e-5 --weight-decay 0.01 --clip-grad 1.0 \
  --initial-loss-scale 65536 --log-interval 1 \
  --exit-interval "$TRAIN_ITERS" --save-interval "$TRAIN_ITERS" \
  --save "$CKPT" --load "$CKPT"

# ── Notes ────────────────────────────────────────────────────────────────────
# * flash-attn 2.7.4.post1 (NOT 2.8.x — FA4/cute conflicts with modelopt's
#   cutlass-dsl) provides the flash attention backend; TE auto-engages it.
# * NullTokenizer works with --mock-data. Real pretrain uses
#   --tokenizer-type HuggingFaceTokenizer --tokenizer-model <qwen-tokenizer>.
# * Real Qwen2.5-0.5B continued-pretrain: load HF weights via megatron-bridge
#   AutoBridge.from_hf_pretrained, then export via checkpoint_bridge → RL env.

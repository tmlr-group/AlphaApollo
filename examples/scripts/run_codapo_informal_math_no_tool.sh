#!/usr/bin/env bash
# =============================================================================
# CODA-06 / D-03 — GPU SHORT COdaPO RUN (cards 2,3)
#   Requires the 2x A800-80GB GPU box (cards 2,3 free), verl conda env
#   (vllm 0.12, flash-attn, tensordict 0.10). Do NOT run on a CPU-only machine.
#
# PURPOSE: A short (~4 effective / ~2 duplicated-pair) CoDaPO run through the
#   v3 extension layer (registered "codapo" advantage estimator + CoDaLearning
#   even/odd dual-update dispatch — see alphaapollo/trainer/trainer.py fit())
#   that produces metrics-observable evidence of:
#     (a) advantage reweighting — episode/codapo_weight_mean non-trivial
#         (i.e. NOT constantly == alphaapollo.codapo.weight_offset)
#     (b) resampling — episode/codapo_selected_count on even steps + the
#         "[CoDaPO] step reorganized N entities" log line on odd steps
#   AA_BASELINE_DIR=./baseline_codapo captures codapo_weights into
#   baseline_codapo/batch_*.pt for the CODAPO-RUN-VALIDATED.md evidence file.
#
# CONFIG: --config-name ppo_trainer_informal_math_codapo (the Wave-0 overlay;
#   alphaapollo.codapo.* is the LOCKED namespace — NOT algorithm.codapo.* —
#   AlgoConfig is a frozen structured dataclass with no codapo field).
#
# USAGE:
#   1. (Optional) override the three asset paths — defaults below point at the
#      same local Phase-2/Phase-4 smoke assets used throughout this migration:
#        export AA_MODEL_PATH=/path/to/small/instruct/model
#        export AA_TRAIN_FILES=/path/to/informal_math_or_gsm8k/train.parquet
#        export AA_VAL_FILES=/path/to/informal_math_or_gsm8k/val.parquet
#   2. Run: bash examples/scripts/run_codapo_informal_math_no_tool.sh
#   3. Gather evidence into CODAPO-RUN-VALIDATED.md (see Task 3 / 10-04-PLAN.md).
# =============================================================================
set -euo pipefail
set -x

# ---------------------------------------------------------------------------
# Required asset paths — bound via env vars (T-04-01: no hardcoded user path
# committed). Defaults reuse the local Phase-2/Phase-4 smoke assets.
# ---------------------------------------------------------------------------
export AA_MODEL_PATH="${AA_MODEL_PATH:-/data1/tangyu/models/Qwen/Qwen2.5-0.5B-Instruct}"
export AA_TRAIN_FILES="${AA_TRAIN_FILES:-$HOME/data/informal_math_gsm8k/train.parquet}"
export AA_VAL_FILES="${AA_VAL_FILES:-$HOME/data/informal_math_gsm8k/test.parquet}"

# ---------------------------------------------------------------------------
# GPU pin — D-03 GPU Short Run Recipe specifies cards 2,3.
# ---------------------------------------------------------------------------
export CUDA_VISIBLE_DEVICES=2,3
# vLLM 0.12 dropped XFORMERS; use FLASH_ATTN (mirrors run_rl_informal_math_no_tool.sh).
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export no_proxy=localhost,127.0.0.1
export NO_PROXY=localhost,127.0.0.1
export HF_DATASETS_CACHE="$HOME/.cache/datasets"

# ---------------------------------------------------------------------------
# Observability — captures codapo_weights into ./baseline_codapo/batch_*.pt
# (absent-safe extra field added to baseline_capture.py; see Task 2).
# ---------------------------------------------------------------------------
export AA_BASELINE_DIR="${AA_BASELINE_DIR:-./baseline_codapo}"

project_name='aa_phase10'
experiment_name='informal_math_codapo_gpu_short_run'

# verl conda env interpreter — `python3` on PATH may resolve elsewhere and
# fail with `ModuleNotFoundError: No module named 'verl'` (this repo's verl
# lives under third_party/verl, only importable from the verl conda env).
PYBIN="${AA_PYTHON:-/data1/xiao/envs/miniconda3/envs/verl/bin/python}"

"${PYBIN}" -m alphaapollo.trainer.main_ppo \
    --config-name ppo_trainer_informal_math_codapo \
    algorithm.adv_estimator=codapo \
    alphaapollo.codapo.percentile=0.75 \
    alphaapollo.codapo.repeat_count=4 \
    alphaapollo.codapo.weight_offset=0.1 \
    data.train_batch_size=16 \
    data.val_batch_size=8 \
    data.max_prompt_length=2048 \
    data.max_response_length=256 \
    env.rollout.n=8 \
    actor_rollout_ref.model.path="${AA_MODEL_PATH}" \
    data.train_files="${AA_TRAIN_FILES}" \
    data.val_files="${AA_VAL_FILES}" \
    actor_rollout_ref.actor.use_dynamic_bsz=false \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    trainer.critic_warmup=0 \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.total_training_steps=4 \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${experiment_name}" \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.val_before_train=false \
    "trainer.logger=['console']" \
    "$@"

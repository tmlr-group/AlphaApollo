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
#   1. (Optional) override the three asset paths — defaults below prepare and
#      point at DigitalLearningGmbH/MATH-lighteval (real HF dataset, no config):
#        export AA_MODEL_PATH=/path/to/small/instruct/model
#        export AA_TRAIN_FILES=/path/to/DigitalLearningGmbH/MATH-lighteval/train.parquet
#        export AA_VAL_FILES=/path/to/merged_validation_data/test.parquet
#   2. Run: bash examples/scripts/run_codapo_informal_math_no_tool.sh
#   3. Gather evidence into CODAPO-RUN-VALIDATED.md (see Task 3 / 10-04-PLAN.md).
# =============================================================================
set -euo pipefail
set -x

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

# ---------------------------------------------------------------------------
# Required asset paths — bound via env vars (no hardcoded user path
# committed). data_source selects the informal-math dataset prepared below;
# train/val files default to the prepare-script outputs under ~/data/.
# ---------------------------------------------------------------------------
data_source="${AA_DATA_SOURCE:-DigitalLearningGmbH/MATH-lighteval}"

# Snapshot caller overrides BEFORE the :- defaults below mask them, so the
# prepare calls can be skipped when the caller supplies their own parquet.
_AA_TRAIN_FILES_OVERRIDDEN="${AA_TRAIN_FILES:+1}"
_AA_VAL_FILES_OVERRIDDEN="${AA_VAL_FILES:+1}"

export AA_MODEL_PATH="${AA_MODEL_PATH:-/data1/tangyu/models/Qwen/Qwen2.5-0.5B-Instruct}"
export AA_TRAIN_FILES="${AA_TRAIN_FILES:-$HOME/data/${data_source}/train.parquet}"
export AA_VAL_FILES="${AA_VAL_FILES:-$HOME/data/merged_validation_data/test.parquet}"

project_name='aa_phase10'
experiment_name='informal_math_codapo_gpu_short_run'

# Interpreter — the caller MUST activate the verl conda env first (this
# repo's verl lives under third_party/verl and is only importable from that
# env). Override with `export AA_PYTHON=/path/to/verl/env/python` if `python3`
# on PATH is not the verl env.
PYBIN="${AA_PYTHON:-python3}"

# ---------------------------------------------------------------------------
# Data preparation — generate train/val parquet before training.
# Both prepare scripts already exist in-repo and write under ~/data/<source>/.
# Each prepare call is skipped when the caller explicitly exports the matching
# AA_TRAIN_FILES / AA_VAL_FILES (then bring-your-own-parquet, no HF download).
# ---------------------------------------------------------------------------
if [[ -z "${_AA_TRAIN_FILES_OVERRIDDEN}" ]]; then
    "${PYBIN}" -m alphaapollo.data_preprocess.prepare_rl_training_data \
        --data_source "${data_source}"
else
    echo "[codapo-example] AA_TRAIN_FILES overridden; skipping prepare_rl_training_data" >&2
fi
if [[ -z "${_AA_VAL_FILES_OVERRIDDEN}" ]]; then
    "${PYBIN}" -m alphaapollo.data_preprocess.prepare_merged_validation_data \
        --data_sources "${data_source}" --splits test --repeat 1
else
    echo "[codapo-example] AA_VAL_FILES overridden; skipping prepare_merged_validation_data" >&2
fi

"${PYBIN}" -m alphaapollo.learning.on_policy.main_on_policy \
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

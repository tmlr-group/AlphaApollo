#!/usr/bin/env bash
# scripts/smoke/run_ppo_smoke.sh
#
# Run the verl-native single-turn 2-step PPO smoke proof.
#
# Purpose: Prove the full PPO data path (rollout -> reward -> native
# compute_advantage -> actor update) wires end-to-end through the PARENT
# RayPPOTrainer.fit(). D-01: the proof runs through verl parent fit() this
# phase, not the AlphaApollo subclass.
#
# Usage:
#   bash scripts/smoke/run_ppo_smoke.sh
#   SMOKE_MODEL_PATH=/path/to/model bash scripts/smoke/run_ppo_smoke.sh
#
# Prerequisites: verl conda env active (or present at the path below).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOG_FILE="${REPO_ROOT}/scripts/smoke/smoke_run.log"

# ---------------------------------------------------------------------------
# 1. Activate the verl conda env (no-op if already active)
# ---------------------------------------------------------------------------
CONDA_SH="/data1/xiao/envs/miniconda3/etc/profile.d/conda.sh"
if [[ -f "${CONDA_SH}" ]]; then
    # shellcheck source=/dev/null
    source "${CONDA_SH}"
    conda activate verl || true
else
    echo "[smoke] WARNING: conda init script not found at ${CONDA_SH}"
    echo "[smoke] Proceeding with current Python environment."
fi

# ---------------------------------------------------------------------------
# 2. Bind dataset paths
# ---------------------------------------------------------------------------
export SMOKE_TRAIN_FILES="${SMOKE_TRAIN_FILES:-/home/xiaofeng/data/gsm8k/train.parquet}"
export SMOKE_VAL_FILES="${SMOKE_VAL_FILES:-/home/xiaofeng/data/gsm8k/test.parquet}"

# ---------------------------------------------------------------------------
# 3. Discover a small (<=1.5B) local instruct model
# ---------------------------------------------------------------------------
if [[ -z "${SMOKE_MODEL_PATH:-}" ]]; then
    echo "[smoke] Searching for a small local instruct model..."
    MODEL_CANDIDATES=(
        "Qwen2.5-0.5B-Instruct"
        "Qwen2-0.5B-Instruct"
        "Qwen2.5-1.5B-Instruct"
    )
    SEARCH_ROOTS=(
        "${HOME}/.cache/huggingface/hub"
        "/data1"
        "/data1/tangyu/models"
        "/data1/xiao"
        "/home/xiaofeng"
        "/home/xiaofeng/models"
    )

    FOUND=""
    for candidate in "${MODEL_CANDIDATES[@]}"; do
        for root in "${SEARCH_ROOTS[@]}"; do
            if [[ -d "${root}" ]]; then
                match=$(find "${root}" -maxdepth 5 -type d -name "*${candidate}*" 2>/dev/null | head -1)
                if [[ -n "${match}" ]]; then
                    FOUND="${match}"
                    echo "[smoke] Found model: ${FOUND}"
                    break 2
                fi
            fi
        done
    done

    if [[ -z "${FOUND}" ]]; then
        echo "[smoke] ERROR: No small local instruct model found."
        echo "[smoke] Searched for patterns: ${MODEL_CANDIDATES[*]}"
        echo "[smoke] Searched in:"
        for root in "${SEARCH_ROOTS[@]}"; do
            echo "[smoke]   ${root}"
        done
        echo "[smoke] Please set SMOKE_MODEL_PATH to the absolute path of a local"
        echo "[smoke] instruct model (e.g., Qwen2.5-0.5B-Instruct) and re-run:"
        echo "[smoke]   SMOKE_MODEL_PATH=/path/to/model bash scripts/smoke/run_ppo_smoke.sh"
        exit 1
    fi
    export SMOKE_MODEL_PATH="${FOUND}"
fi

echo "[smoke] SMOKE_MODEL_PATH=${SMOKE_MODEL_PATH}"
echo "[smoke] SMOKE_TRAIN_FILES=${SMOKE_TRAIN_FILES}"
echo "[smoke] SMOKE_VAL_FILES=${SMOKE_VAL_FILES}"

# ---------------------------------------------------------------------------
# GPU selection: prefer GPUs with most free memory (≥20 GB each)
# ---------------------------------------------------------------------------
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    # Auto-select 2 GPUs with sufficient free memory
    AVAILABLE_GPUS=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null \
        | awk -F', ' '$2 >= 20000 {print $1}' | head -2 | paste -sd ',')
    if [[ -n "${AVAILABLE_GPUS}" ]]; then
        export CUDA_VISIBLE_DEVICES="${AVAILABLE_GPUS}"
        echo "[smoke] Auto-selected GPUs: ${CUDA_VISIBLE_DEVICES}"
    else
        echo "[smoke] WARNING: Could not auto-select free GPUs; using default GPU assignment."
    fi
fi

# ---------------------------------------------------------------------------
# 4. Launch the PARENT verl-native trainer
#    NOT the AlphaApollo task_runner or subclass trainer entry (D-01: parent fit() this phase)
# ---------------------------------------------------------------------------
CONFIG_PATH="${REPO_ROOT}/alphaapollo/learning/on_policy/configs"

echo "[smoke] Launching verl.trainer.main_ppo with smoke config..."
echo "[smoke] Log: ${LOG_FILE}"
echo ""

# Note on config strategy:
# We use verl's own ppo_trainer config as base (--config-path config --config-name ppo_trainer)
# and pass all AlphaApollo smoke overrides as Hydra CLI overrides.
# This avoids Hydra search-path issues with defaults inheritance across two config directories.
# ppo_trainer_smoke.yaml documents the intended override set; this script enacts it.
python -m verl.trainer.main_ppo \
    "actor_rollout_ref.model.path=${SMOKE_MODEL_PATH}" \
    "actor_rollout_ref.rollout.name=vllm" \
    "actor_rollout_ref.rollout.n=1" \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=1" \
    "actor_rollout_ref.rollout.multi_turn.enable=false" \
    "actor_rollout_ref.rollout.max_num_batched_tokens=4096" \
    "actor_rollout_ref.rollout.max_num_seqs=256" \
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4" \
    "actor_rollout_ref.rollout.gpu_memory_utilization=0.2" \
    "actor_rollout_ref.rollout.enforce_eager=true" \
    "actor_rollout_ref.actor.use_dynamic_bsz=false" \
    "actor_rollout_ref.actor.ppo_mini_batch_size=8" \
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4" \
    "algorithm.adv_estimator=grpo" \
    "trainer.total_training_steps=2" \
    "trainer.n_gpus_per_node=2" \
    "trainer.nnodes=1" \
    "trainer.balance_batch=true" \
    "trainer.logger=[console]" \
    "trainer.project_name=aa_smoke" \
    "trainer.experiment_name=phase2_wiring" \
    "trainer.save_freq=-1" \
    "trainer.test_freq=-1" \
    "trainer.val_before_train=false" \
    "data.train_files=${SMOKE_TRAIN_FILES}" \
    "data.val_files=${SMOKE_VAL_FILES}" \
    "data.train_batch_size=8" \
    "data.max_prompt_length=512" \
    "data.max_response_length=256" \
    "+alphaapollo.multi_turn=false" \
    "+alphaapollo.use_invalid_action_penalty=false" \
    "+alphaapollo.normalize_by_length=false" \
    2>&1 | tee "${LOG_FILE}"

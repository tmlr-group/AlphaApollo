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
        "/home/xiaofeng"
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
# 4. Launch the PARENT verl-native trainer
#    NOT the AlphaApollo task_runner or subclass trainer entry (D-01: parent fit() this phase)
# ---------------------------------------------------------------------------
CONFIG_PATH="${REPO_ROOT}/alphaapollo/trainer/configs"

echo "[smoke] Launching verl.trainer.main_ppo with smoke config..."
echo "[smoke] Log: ${LOG_FILE}"
echo ""

python -m verl.trainer.main_ppo \
    --config-path "${CONFIG_PATH}" \
    --config-name ppo_trainer_smoke \
    "actor_rollout_ref.model.path=${SMOKE_MODEL_PATH}" \
    2>&1 | tee "${LOG_FILE}"

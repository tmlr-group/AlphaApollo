#!/bin/bash
# Medical Agentic RL Training with Feedback Modeling (RLTF-FM)
# Experiment: med_agent_r1_qwen2.5_3b (FM restart, fresh from base model)
#
# GPU layout:
#   GPU 4     — medical_o1_verifier_3B vLLM judge (port 8001)
#   GPU 5,6   — actor training (Qwen2.5-3B-Instruct, 2-GPU FSDP)
#
# Pipeline: main_rltf_ppo  (L = L_RL + 0.2 * L_FM)
# fm_weight=0.2 is correctly scaled by 1/num_mini_batches inside rltf_dp_actor.

set -e
set -x

# ------------------------------------------------------------------ #
# Paths / config
# ------------------------------------------------------------------ #
CONDA_ENV=alphaapollo
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

JUDGE_MODEL=/data0/models/hub/models--FreedomIntelligence--medical_o1_verifier_3B/snapshots/c285f67f186cebb61d70950af1576dc2d52e4cba
ACTOR_MODEL=/data0/models/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1

JUDGE_GPU=4
TRAIN_GPUS=5,6
JUDGE_PORT=8001

TRAIN_DATA=${PROJECT_ROOT}/data/GBaker/MedQA-USMLE-4-options/train.parquet
VAL_DATA=${PROJECT_ROOT}/data/MedXpertQA-Text/test.parquet
OE_VAL_DATA=${PROJECT_ROOT}/data/FreedomIntelligence/medical-o1-verifiable-problem/train.parquet

MED_SEARCH_INDEX=${PROJECT_ROOT}/data/medical/indexes/med_search
GUIDELINE_INDEX=${PROJECT_ROOT}/data/medical/indexes/guideline_search

LOG_DIR=${PROJECT_ROOT}/experiments/med_agent_r1_fm_$(date +%Y%m%d_%H%M%S)
mkdir -p "${LOG_DIR}"

# ------------------------------------------------------------------ #
# Environment
# ------------------------------------------------------------------ #
export VLLM_ATTENTION_BACKEND=XFORMERS
export no_proxy=localhost,127.0.0.1
export NO_PROXY=localhost,127.0.0.1
export HF_HOME=/data0/models/hub
export TRANSFORMERS_CACHE=/data0/models/hub
export HF_HUB_OFFLINE=1

# ------------------------------------------------------------------ #
# Step 1: start verifier_3B vLLM judge on GPU 4, port 8001
# ------------------------------------------------------------------ #
echo "=== Checking for stale judge on port ${JUDGE_PORT} ==="
OLD_PID=$(ss -tlnp 2>/dev/null | grep ":${JUDGE_PORT} " | grep -oP 'pid=\K[0-9]+' | head -1)
if [ -n "${OLD_PID}" ]; then
    echo "Killing stale judge PID ${OLD_PID} on port ${JUDGE_PORT}"
    kill "${OLD_PID}" 2>/dev/null || true
    sleep 5
fi

echo "=== Starting medical_o1_verifier_3B vLLM on GPU ${JUDGE_GPU}, port ${JUDGE_PORT} ==="
CUDA_VISIBLE_DEVICES=${JUDGE_GPU} \
conda run --no-capture-output -n ${CONDA_ENV} \
    vllm serve "${JUDGE_MODEL}" \
        --port ${JUDGE_PORT} \
        --tensor-parallel-size 1 \
        --gpu-memory-utilization 0.85 \
        --max-model-len 4096 \
        --served-model-name medical_o1_verifier_3B \
        --disable-log-requests \
    > "${LOG_DIR}/judge_vllm.log" 2>&1 &
JUDGE_PID=$!
echo "Judge PID: ${JUDGE_PID}"

trap "echo 'Killing judge (PID ${JUDGE_PID})'; kill ${JUDGE_PID} 2>/dev/null; exit" EXIT INT TERM

echo "Waiting for judge vLLM to be ready..."
for i in $(seq 1 60); do
    if curl -sf "http://localhost:${JUDGE_PORT}/health" > /dev/null 2>&1; then
        echo "Judge ready after ${i}x5s"
        break
    fi
    [ $i -eq 60 ] && echo "ERROR: Judge failed to start. Check ${LOG_DIR}/judge_vllm.log" && exit 1
    sleep 5
done

# ------------------------------------------------------------------ #
# Step 2: run RLTF-FM training on GPUs 5,6
# ------------------------------------------------------------------ #
echo "=== Starting Med-Agent-R1 FM training on GPUs ${TRAIN_GPUS} ==="
CUDA_VISIBLE_DEVICES=${TRAIN_GPUS} \
conda run --no-capture-output -n ${CONDA_ENV} \
python3 -m alphaapollo.workflows.rl \
    --config examples/configs/rl_medical_tool_fm.yaml \
    actor_rollout_ref.model.path="${ACTOR_MODEL}" \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    data.oe_val_files="${OE_VAL_DATA}" \
    data.train_batch_size=256 \
    data.val_batch_size=64 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    env.medical_training.enable_llm_judge=True \
    env.medical_training.vllm.host=localhost \
    env.medical_training.vllm.port=${JUDGE_PORT} \
    env.medical_training.vllm.model=medical_o1_verifier_3B \
    env.medical_training.med_search_index_path="${MED_SEARCH_INDEX}" \
    env.medical_training.guideline_search_index_path="${GUIDELINE_INDEX}" \
    reward_model.fm_weight=0.2 \
    reward_model.fm_max_seq_len=512 \
    ray_init.num_cpus=16 \
    trainer.n_gpus_per_node=2 \
    trainer.experiment_name=med_agent_r1_qwen2.5_3b \
    trainer.default_local_dir=/data3/tian/saves/alphaapollo_medical/med_agent_r1_qwen2.5_3b \
    trainer.save_freq=200 \
    trainer.test_freq=100 \
    trainer.oe_freq=200 \
    trainer.total_epochs=1 \
    2>&1 | tee "${LOG_DIR}/train.log"

echo "=== Training complete. Logs: ${LOG_DIR} ==="

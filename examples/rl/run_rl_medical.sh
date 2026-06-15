#!/bin/bash
# Medical Agentic RL Training (Med-Agent-R1)
# GPU layout:
#   GPU 4  — judge vLLM server (HuatuoGPT-o1-7B, port 8000)
#   GPU 5,6 — actor training  (Qwen2.5-7B-Instruct)
#
# Usage:
#   bash examples/rl/run_rl_medical.sh
#   (or inside tmux: tmux new -s medical_rl)

set -e
set -x

# ------------------------------------------------------------------ #
# Paths / config
# ------------------------------------------------------------------ #
CONDA_ENV=alphaapollo
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

JUDGE_MODEL=/data0/models/hub/models--FreedomIntelligence--HuatuoGPT-o1-7B/snapshots/6487c8071a3f87702a6816ba7a09f38921b685ed
ACTOR_MODEL=/data0/models/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1

JUDGE_GPU=4
TRAIN_GPUS=5,6
JUDGE_PORT=8000

TRAIN_DATA=${PROJECT_ROOT}/data/GBaker/MedQA-USMLE-4-options/train.parquet
VAL_DATA=${PROJECT_ROOT}/data/MedXpertQA-Text/test.parquet

LOG_DIR=${PROJECT_ROOT}/experiments/medical_rl_$(date +%Y%m%d_%H%M%S)
mkdir -p "${LOG_DIR}"

# ------------------------------------------------------------------ #
# Environment
# ------------------------------------------------------------------ #
export VLLM_ATTENTION_BACKEND=XFORMERS
export no_proxy=localhost,127.0.0.1
export NO_PROXY=localhost,127.0.0.1
export HF_DATASETS_CACHE=${HOME}/.cache/datasets
export TRANSFORMERS_CACHE=/data0/models/hub
export HF_HOME=/data0/models/hub
export HF_HUB_OFFLINE=1            # use local cache, skip network checks

# ------------------------------------------------------------------ #
# Step 1: start judge vLLM on GPU 4
# ------------------------------------------------------------------ #
echo "=== Starting judge vLLM (HuatuoGPT-o1-7B) on GPU ${JUDGE_GPU}, port ${JUDGE_PORT} ==="
CUDA_VISIBLE_DEVICES=${JUDGE_GPU} \
conda run --no-capture-output -n ${CONDA_ENV} \
    vllm serve "${JUDGE_MODEL}" \
        --port ${JUDGE_PORT} \
        --tensor-parallel-size 1 \
        --gpu-memory-utilization 0.85 \
        --max-model-len 4096 \
        --disable-log-requests \
    > "${LOG_DIR}/judge_vllm.log" 2>&1 &
JUDGE_PID=$!
echo "Judge PID: ${JUDGE_PID}"

trap "echo 'Killing judge (PID ${JUDGE_PID})'; kill ${JUDGE_PID} 2>/dev/null; exit" EXIT INT TERM

echo "Waiting for judge vLLM..."
for i in $(seq 1 60); do
    if curl -sf "http://localhost:${JUDGE_PORT}/health" > /dev/null 2>&1; then
        echo "Judge ready after ${i}x5s"
        break
    fi
    [ $i -eq 60 ] && echo "ERROR: Judge failed to start. Check ${LOG_DIR}/judge_vllm.log" && exit 1
    sleep 5
done

# ------------------------------------------------------------------ #
# Step 2: run Medical Agentic RL on GPUs 5,6
# ------------------------------------------------------------------ #
echo "=== Starting Medical RL training on GPUs ${TRAIN_GPUS} ==="
CUDA_VISIBLE_DEVICES=${TRAIN_GPUS} \
conda run --no-capture-output -n ${CONDA_ENV} \
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    data.train_batch_size=8 \
    data.val_batch_size=64 \
    data.max_prompt_length=4096 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation=right \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="${ACTOR_MODEL}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=medical_training \
    env.seed=0 \
    env.max_steps=5 \
    env.history_length=5 \
    env.rollout.n=8 \
    env.resources_per_worker.num_cpus=0.1 \
    env.medical_training.enable_llm_judge=True \
    env.medical_training.vllm.host=localhost \
    env.medical_training.vllm.port=${JUDGE_PORT} \
    env.medical_training.vllm.model="${JUDGE_MODEL}" \
    reward_model.reward_manager=episode \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name=alphaapollo_medical \
    trainer.experiment_name=med_agent_r1_qwen2.5_3b \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=200 \
    trainer.test_freq=100 \
    trainer.total_epochs=1 \
    trainer.val_before_train=False \
    2>&1 | tee "${LOG_DIR}/train.log"

echo "=== Training complete. Logs: ${LOG_DIR} ==="

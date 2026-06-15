#!/bin/bash
# RLTF-SD two-stage RL+SFT training for math
# GPU layout:
#   GPU 4  — judge vLLM server (HuatuoGPT-o1-7B)
#   GPU 5,6 — RLTF actor training (Qwen2.5-7B-Instruct)
#
# Usage:
#   bash examples/rl/run_rl_rltf_math.sh
#
# NOTE: medical_o1_verifier_3B cannot be used as judge — it is a
# LlamaForSequenceClassification (reward model), not a text generator.
# HuatuoGPT-o1-7B (Qwen2ForCausalLM) is used instead.

set -e
set -x

# ------------------------------------------------------------------ #
# Paths / config
# ------------------------------------------------------------------ #
CONDA_ENV=alphaapollo
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

JUDGE_MODEL=/data0/models/hub/models--FreedomIntelligence--HuatuoGPT-o1-7B/snapshots/6487c8071a3f87702a6816ba7a09f38921b685ed
ACTOR_MODEL=/data0/models/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28

JUDGE_GPU=4
TRAIN_GPUS=5,6
JUDGE_PORT=8001

DATA_SOURCE=DigitalLearningGmbH/MATH-lighteval
VAL_DATA_SOURCE=HuggingFaceH4/MATH-500
LOCAL_DATA_DIR=${PROJECT_ROOT}/data

LOG_DIR=${PROJECT_ROOT}/experiments/rltf_math_$(date +%Y%m%d_%H%M%S)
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

PYTHON="conda run --no-capture-output -n ${CONDA_ENV} python3"

# ------------------------------------------------------------------ #
# Step 1: start judge vLLM server on GPU 4
# ------------------------------------------------------------------ #
echo "=== Starting judge vLLM server (HuatuoGPT-o1-7B) on GPU ${JUDGE_GPU} ==="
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

# Kill judge on exit
trap "echo 'Killing judge server (PID ${JUDGE_PID})'; kill ${JUDGE_PID} 2>/dev/null; exit" EXIT INT TERM

# Wait until judge is healthy (up to 5 min)
echo "Waiting for judge vLLM to be ready..."
for i in $(seq 1 60); do
    if curl -sf "http://localhost:${JUDGE_PORT}/health" > /dev/null 2>&1; then
        echo "Judge ready after ${i}x5s"
        break
    fi
    if [ $i -eq 60 ]; then
        echo "ERROR: Judge vLLM failed to start. Check ${LOG_DIR}/judge_vllm.log"
        exit 1
    fi
    sleep 5
done

# ------------------------------------------------------------------ #
# Step 2: preprocess data
# ------------------------------------------------------------------ #
echo "=== Preprocessing training data ==="
${PYTHON} -m alphaapollo.data_preprocess.prepare_rl_training_data \
    --data_source "${DATA_SOURCE}" \
    --local_dir "${LOCAL_DATA_DIR}"

echo "=== Preprocessing validation data ==="
${PYTHON} -m alphaapollo.data_preprocess.prepare_rl_validation_data \
    --data_source "${VAL_DATA_SOURCE}" \
    --splits test \
    --local_dir "${LOCAL_DATA_DIR}"

# ------------------------------------------------------------------ #
# Step 3: run RLTF training on GPUs 5,6
# ------------------------------------------------------------------ #
echo "=== Starting RLTF training on GPUs ${TRAIN_GPUS} ==="
CUDA_VISIBLE_DEVICES=${TRAIN_GPUS} \
conda run --no-capture-output -n ${CONDA_ENV} \
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${LOCAL_DATA_DIR}/${DATA_SOURCE}/train.parquet" \
    data.val_files="${LOCAL_DATA_DIR}/${VAL_DATA_SOURCE}/test.parquet" \
    data.train_batch_size=8 \
    data.val_batch_size=64 \
    data.max_prompt_length=4096 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    data.truncation=right \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="${ACTOR_MODEL}" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=False \
    algorithm.use_kl_in_reward=False \
    env.env_name=rltf_math \
    env.seed=0 \
    env.max_steps=2 \
    env.rollout.n=8 \
    env.resources_per_worker.num_cpus=0.1 \
    env.rltf.domain=math \
    env.rltf.early_termination=True \
    env.rltf.enable_python_code=False \
    env.rltf.vllm.host=localhost \
    env.rltf.vllm.port=${JUDGE_PORT} \
    env.rltf.vllm.model="${JUDGE_MODEL}" \
    env.rltf.vllm.critique_max_tokens=512 \
    env.rltf.vllm.critique_temperature=0.0 \
    reward_model.reward_manager=rltf \
    reward_model.sft_weight=0.1 \
    reward_model.y1_rl_coef=0.0 \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name=alphaapollo_rltf_math \
    trainer.experiment_name=rltf_sd_huatuo_judge_qwen2.5_7b \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=200 \
    trainer.test_freq=50 \
    trainer.total_epochs=1 \
    trainer.val_before_train=False \
    2>&1 | tee "${LOG_DIR}/train.log"

echo "=== Training complete. Logs: ${LOG_DIR} ==="

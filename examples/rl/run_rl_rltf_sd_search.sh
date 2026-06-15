#!/bin/bash
# RLTF-SD (Self-Distillation) multi-turn agentic training for Search-R1 (NQ / HotpotQA)
#
# Joint objective: L = L_GRPO + sd_weight * L_SD
#   L_SD:   A * -log pi(y_k | x_{k-1}), per-step distillation (AWR, GRPO advantage)
#   L_GRPO: standard per-step GRPO policy gradient
#
# GPU layout:
#   GPU 0     - E5 + FAISS retrieval_server (port 9017, Wikipedia 2018 corpus)
#               uvicorn --workers 4 for 3-4x server throughput, E5 on GPU 0
#   GPU 0,1   - Qwen2.5-3B-Instruct actor training (FSDP + colocated vLLM rollout)
#               vLLM: enforce_eager=False + free_cache_engine=False (CUDA graphs,
#               persistent engine) for ~30% faster rollout
#
# Tools:
#   search  - E5 dense retrieval over Wikipedia 2018 via retrieval_server on GPU 0
#
# Usage:
#   bash examples/rl/run_rl_rltf_sd_search.sh

set -e
set -x

CONDA_ENV=alphaapollo
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

ACTOR_MODEL=/data0/models/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1

# Retrieval server (E5 + FAISS over Wikipedia 2018)
RETRIEVAL_GPU=0
RETRIEVAL_PORT=9017
RETRIEVAL_SERVER_SCRIPT=/data3/hangfan/retrieval_server.py
E5_INDEX_PATH=/data3/hangfan/hf/search_r1_data/wiki-18-e5-index/e5_Flat.index
E5_CORPUS_PATH=/data3/hangfan/hf/search_r1_data/wiki-18-corpus/wiki-18.jsonl
E5_MODEL=intfloat/e5-base-v2

TRAIN_GPUS=0,1

# Preprocessed parquet (output of alphaapollo.data_preprocess.prepare_search_r1)
TRAIN_DATA=/data3/hangfan/hf/search_r1_data/nq_hotpotqa_train_processed/train.parquet
VAL_DATA=/data3/hangfan/hf/search_r1_data/nq_hotpotqa_train_processed/test.parquet
SAVE_DIR=/data3/hangfan/saves/alphaapollo_search_r1/rltf_sd_search_r1_qwen2.5_3b

LOG_DIR=${PROJECT_ROOT}/experiments/rltf_sd_search_r1_$(date +%Y%m%d_%H%M%S)
mkdir -p "${LOG_DIR}"

export VLLM_ATTENTION_BACKEND=XFORMERS
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export no_proxy=localhost,127.0.0.1
export NO_PROXY=localhost,127.0.0.1
export HF_HOME=/data0/models
export TRANSFORMERS_CACHE=/data0/models/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

# Resolve E5 model name -> local snapshot path so transformers skips HF lookup.
E5_CACHE_DIR=/data0/models/hub/models--intfloat--e5-base-v2
if [ -d "${E5_CACHE_DIR}/snapshots" ]; then
    E5_LOCAL=$(ls -d "${E5_CACHE_DIR}"/snapshots/*/ 2>/dev/null | head -1)
    E5_LOCAL="${E5_LOCAL%/}"
    if [ -n "${E5_LOCAL}" ] && [ -f "${E5_LOCAL}/config.json" ]; then
        echo "Using local E5 snapshot: ${E5_LOCAL}"
        E5_MODEL="${E5_LOCAL}"
    fi
fi

# ------------------------------------------------------------------ #
# Step 1: start E5 + FAISS retrieval_server on GPU 0, port 9017
# ------------------------------------------------------------------ #
echo "=== Checking for stale retrieval server on port ${RETRIEVAL_PORT} ==="
OLD_PID=$(ss -tlnp 2>/dev/null | grep ":${RETRIEVAL_PORT} " | grep -oP 'pid=\K[0-9]+' | head -1)
if [ -n "${OLD_PID}" ]; then
    echo "Killing stale retrieval server PID ${OLD_PID}"
    kill "${OLD_PID}" 2>/dev/null || true
    sleep 3
fi

echo "=== Starting E5 + FAISS retrieval_server on GPU ${RETRIEVAL_GPU}, port ${RETRIEVAL_PORT}, 4 workers ==="
RETRIEVAL_WORKERS=4
CUDA_VISIBLE_DEVICES=${RETRIEVAL_GPU} \
RETRIEVAL_INDEX_PATH="${E5_INDEX_PATH}" \
RETRIEVAL_CORPUS_PATH="${E5_CORPUS_PATH}" \
RETRIEVAL_MODEL="${E5_MODEL}" \
RETRIEVAL_DEVICE=cuda:0 \
RETRIEVAL_ENCODE_BATCH=64 \
conda run --no-capture-output -n ${CONDA_ENV} \
    uvicorn retrieval_server:app \
        --host 0.0.0.0 \
        --port ${RETRIEVAL_PORT} \
        --workers ${RETRIEVAL_WORKERS} \
        --app-dir "$(dirname ${RETRIEVAL_SERVER_SCRIPT})" \
    > "${LOG_DIR}/retrieval_server.log" 2>&1 &
RETRIEVAL_PID=$!
echo "Retrieval server PID: ${RETRIEVAL_PID} (master; workers will fork)"

trap 'echo "Killing retrieval server (PID ${RETRIEVAL_PID})"; kill ${RETRIEVAL_PID} 2>/dev/null; pkill -f "uvicorn retrieval_server:app" 2>/dev/null; exit' EXIT INT TERM

# 4 workers each load 64GB FAISS + E5; page cache warms across them so total
# startup is ~5-10 min, not 4x single-worker. Allow 20 min safety margin.
echo "Waiting for retrieval server to be ready (can take ~5-10 min with 4 workers)..."
for i in $(seq 1 240); do
    if curl -sf -X POST "http://localhost:${RETRIEVAL_PORT}/retrieve" \
            -H 'Content-Type: application/json' \
            -d '{"queries":["ping"],"topk":1}' > /dev/null 2>&1; then
        echo "Retrieval server ready after ${i}x5s"
        break
    fi
    [ $i -eq 240 ] && echo "ERROR: Retrieval server failed to start. Check ${LOG_DIR}/retrieval_server.log" && exit 1
    sleep 5
done

# ------------------------------------------------------------------ #
# Step 2: run RLTF-SD Search-R1 training on GPUs 0,1
# ------------------------------------------------------------------ #
echo "=== Starting RLTF-SD Search-R1 training on GPUs ${TRAIN_GPUS} ==="
  CUDA_VISIBLE_DEVICES=${TRAIN_GPUS} \
  conda run --no-capture-output -n ${CONDA_ENV} \
  python3 -m alphaapollo.workflows.rl \
      --config examples/configs/rl_rltf_sd_search_tool.yaml \
      actor_rollout_ref.model.path="${ACTOR_MODEL}" \
      data.train_files="${TRAIN_DATA}" \
      data.val_files="${VAL_DATA}" \
      data.train_batch_size=256 \
      data.val_batch_size=64 \
      data.max_prompt_length=4096 \
      data.max_response_length=512 \
      data.filter_overlong_prompts=True \
      data.truncation=left \
      data.return_raw_chat=True \
      actor_rollout_ref.actor.optim.lr=1e-6 \
      actor_rollout_ref.model.use_remove_padding=True \
      actor_rollout_ref.actor.ppo_mini_batch_size=5120 \
      actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
      actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
      actor_rollout_ref.actor.use_dynamic_bsz=True \
      actor_rollout_ref.actor.use_kl_loss=True \
      actor_rollout_ref.actor.kl_loss_coef=0.001 \
      actor_rollout_ref.actor.kl_loss_type=low_var_kl \
      actor_rollout_ref.model.enable_gradient_checkpointing=True \
      actor_rollout_ref.actor.fsdp_config.param_offload=True \
      actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
      actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
      actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=65536 \
      actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
      actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
      actor_rollout_ref.rollout.name=vllm \
      actor_rollout_ref.rollout.gpu_memory_utilization=0.3 \
      actor_rollout_ref.rollout.val_kwargs.do_sample=True \
      actor_rollout_ref.rollout.enable_chunked_prefill=True \
      actor_rollout_ref.rollout.free_cache_engine=False \
      actor_rollout_ref.rollout.enforce_eager=False \
      actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
      actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=65536 \
      actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
      actor_rollout_ref.ref.fsdp_config.param_offload=True \
      actor_rollout_ref.actor.use_invalid_action_penalty=True \
      actor_rollout_ref.actor.invalid_action_penalty_coef=0.01 \
      algorithm.use_kl_in_reward=False \
      env.env_name=search_r1 \
      env.seed=0 \
      env.max_steps=4 \
      env.history_length=5 \
      env.rollout.n=5 \
      env.resources_per_worker.num_cpus=0.1 \
      env.search_r1.retrieval_service_url="http://localhost:${RETRIEVAL_PORT}/retrieve" \
      env.search_r1.topk=3 \
      env.search_r1.timeout=300 \
      reward_model.reward_manager=sd \
      reward_model.sd_weight=0.1 \
      ray_init.num_cpus=16 \
      trainer.critic_warmup=0 \
      trainer.logger=['wandb','console'] \
      trainer.project_name=alphaapollo_search_r1 \
      trainer.experiment_name=rltf_sd_search_r1_qwen2.5_3b \
      trainer.n_gpus_per_node=2 \
      trainer.nnodes=1 \
      trainer.save_freq=10 \
      trainer.test_freq=10 \
      trainer.max_actor_ckpt_to_keep=5 \
      trainer.default_local_dir="${SAVE_DIR}" \
      trainer.total_epochs=1 \
      trainer.val_before_train=False \
      2>&1 | tee "${LOG_DIR}/train.log"

echo "=== Training complete. Logs: ${LOG_DIR} ==="

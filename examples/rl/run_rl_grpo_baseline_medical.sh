#!/bin/bash
# Plain GRPO baseline — multi-turn agentic training for medical QA.
#
# Objective: L = L_GRPO only   (no SD, no FM)
#   L_GRPO: standard per-step GRPO policy gradient over step-level
#           (prompt, response) pairs, with GRPO group-normalized advantage
#           derived from the episode reward.
#
# Hyperparameters are aligned 1:1 with run_rl_rltf_sd_medical.sh so this
# script serves as a fair baseline for the RLTF-SD experiment.
#
# GPU layout (same as run_rl_rltf_sd_medical.sh):
#   GPU 7     — medical_o1_verifier_3B HTTP server (port 9017, binary reward classifier)
#   GPU 0,1   — Qwen2.5-3B-Instruct actor training (FSDP + colocated vLLM rollout)
#   GPU 4     — RAG HTTP server (port 9018: med_search / guideline_search / drug_kb)
#
# Tools:
#   med_search / guideline_search — BM25+FAISS via RAG server on GPU 4
#   drug_kb                       — JSON lookup via RAG server
#   verifier                      — medical_o1_verifier_3B HTTP server on GPU 7
#
# Usage:
#   bash examples/rl/run_rl_grpo_baseline_medical.sh
export WANDB_MODE=offline
set -e
set -x

CONDA_ENV=alphaapollo
PROJECT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

VERIFIER_MODEL=/data0/models/hub/models--FreedomIntelligence--medical_o1_verifier_3B/snapshots/c285f67f186cebb61d70950af1576dc2d52e4cba
ACTOR_MODEL=/data0/models/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1

VERIFIER_GPU=4
RAG_GPU=5
TRAIN_GPUS=6,7
VERIFIER_PORT=9017
RAG_PORT=9018

TRAIN_DATA=${PROJECT_ROOT}/data/FreedomIntelligence/medical-o1-verifiable-problem/train.parquet
VAL_DATA=${PROJECT_ROOT}/data/TsinghuaC3I/MedXpertQA/test.parquet
SAVE_DIR=/data3/hangfan/saves/alphaapollo_medical/grpo_baseline_med_agent_qwen2.5_3b

MED_SEARCH_INDEX=${PROJECT_ROOT}/data/medical/indexes/med_search
GUIDELINE_INDEX=${PROJECT_ROOT}/data/medical/indexes/guideline_search

LOG_DIR=${PROJECT_ROOT}/experiments/grpo_baseline_medical_$(date +%Y%m%d_%H%M%S)
mkdir -p "${LOG_DIR}"

export VLLM_ATTENTION_BACKEND=XFORMERS
export no_proxy=localhost,127.0.0.1
export NO_PROXY=localhost,127.0.0.1
export HF_HOME=/data0/models/hub
export TRANSFORMERS_CACHE=/data0/models/hub
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

# ------------------------------------------------------------------ #
# Step 1: start verifier_3B server on GPU 7, port 9017
# ------------------------------------------------------------------ #
echo "=== Checking for stale verifier on port ${VERIFIER_PORT} ==="
OLD_PID=$(ss -tlnp 2>/dev/null | grep ":${VERIFIER_PORT} " | grep -oP 'pid=\K[0-9]+' | head -1)
if [ -n "${OLD_PID}" ]; then
    echo "Killing stale verifier PID ${OLD_PID}"
    kill "${OLD_PID}" 2>/dev/null || true
    sleep 3
fi

echo "=== Starting medical_o1_verifier_3B on GPU ${VERIFIER_GPU}, port ${VERIFIER_PORT} ==="
CUDA_VISIBLE_DEVICES=${VERIFIER_GPU} \
conda run --no-capture-output -n ${CONDA_ENV} \
    python3 -m alphaapollo.core.environments.medical_training.verifier_server \
        --model_path "${VERIFIER_MODEL}" \
        --port ${VERIFIER_PORT} \
    > "${LOG_DIR}/verifier_server.log" 2>&1 &
VERIFIER_PID=$!
echo "Verifier PID: ${VERIFIER_PID}"

echo "Waiting for verifier_3B server to be ready..."
for i in $(seq 1 60); do
    if curl -sf "http://localhost:${VERIFIER_PORT}/health" > /dev/null 2>&1; then
        echo "Verifier ready after ${i}x5s"
        break
    fi
    [ $i -eq 60 ] && echo "ERROR: Verifier failed to start. Check ${LOG_DIR}/verifier_server.log" && exit 1
    sleep 5
done

# ------------------------------------------------------------------ #
# Step 1.5: start RAG server on GPU ${RAG_GPU}, port ${RAG_PORT}
# ------------------------------------------------------------------ #
echo "=== Checking for stale RAG server on port ${RAG_PORT} ==="
OLD_RAG_PID=$(ss -tlnp 2>/dev/null | grep ":${RAG_PORT} " | grep -oP 'pid=\K[0-9]+' | head -1)
if [ -n "${OLD_RAG_PID}" ]; then
    echo "Killing stale RAG server PID ${OLD_RAG_PID}"
    kill "${OLD_RAG_PID}" 2>/dev/null || true
    sleep 2
fi

echo "=== Starting RAG server on GPU ${RAG_GPU}, port ${RAG_PORT} ==="
CUDA_VISIBLE_DEVICES=${RAG_GPU} \
conda run --no-capture-output -n ${CONDA_ENV} \
    python3 -m alphaapollo.core.tools.medical.rag_server \
        --med_search_index_path "${MED_SEARCH_INDEX}" \
        --guideline_index_path  "${GUIDELINE_INDEX}" \
        --drug_kb_path          "data/medical/sample_drugbank.json" \
        --port ${RAG_PORT} \
    > "${LOG_DIR}/rag_server.log" 2>&1 &
RAG_PID=$!
echo "RAG server PID: ${RAG_PID}"

trap 'echo "Killing verifier (PID ${VERIFIER_PID}) and RAG server (PID ${RAG_PID})"; kill ${VERIFIER_PID} ${RAG_PID} 2>/dev/null; exit' EXIT INT TERM

echo "Waiting for RAG server to be ready..."
for i in $(seq 1 60); do
    if curl -sf "http://localhost:${RAG_PORT}/health" > /dev/null 2>&1; then
        echo "RAG server ready after ${i}x5s"
        break
    fi
    [ $i -eq 60 ] && echo "ERROR: RAG server failed to start. Check ${LOG_DIR}/rag_server.log" && exit 1
    sleep 5
done

# ------------------------------------------------------------------ #
# Step 2: run plain GRPO baseline training on GPUs ${TRAIN_GPUS}
# ------------------------------------------------------------------ #
# Uses examples/configs/rl_medical_tool.yaml, which points runner.module at
# alphaapollo.core.generation.verl.trainer.main_ppo (base verl, no RLTF
# extensions). reward_manager=episode resolves to the plain EpisodeRewardManager
# (no SD/FM tensor injection).
echo "=== Starting plain GRPO baseline training on GPUs ${TRAIN_GPUS} ==="
CUDA_VISIBLE_DEVICES=${TRAIN_GPUS} \
conda run --no-capture-output -n ${CONDA_ENV} \
python3 -m alphaapollo.workflows.rl \
    --config examples/configs/rl_medical_tool.yaml \
    actor_rollout_ref.model.path="${ACTOR_MODEL}" \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    ~data.oe_val_files \
    data.train_batch_size=256 \
    data.val_batch_size=64 \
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
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=65536 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=65536 \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.use_kl_in_reward=False \
    env.env_name=medical_training \
    env.seed=0 \
    env.max_steps=4 \
    env.history_length=5 \
    env.rollout.n=5 \
    env.resources_per_worker.num_cpus=0.1 \
    env.medical_training.enable_llm_judge=False \
    env.medical_training.enable_local_verifier=True \
    env.medical_training.verifier.host=localhost \
    env.medical_training.verifier.port=${VERIFIER_PORT} \
    env.medical_training.rag_server_url="http://localhost:${RAG_PORT}" \
    env.medical_training.med_search_index_path="${MED_SEARCH_INDEX}" \
    env.medical_training.guideline_search_index_path="${GUIDELINE_INDEX}" \
    reward_model.reward_manager=episode \
    ray_init.num_cpus=16 \
    trainer.critic_warmup=0 \
    trainer.logger=['wandb','console'] \
    trainer.project_name=alphaapollo_medical \
    trainer.experiment_name=grpo_baseline_med_agent_qwen2.5_3b \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=10 \
    trainer.oe_freq=0 \
    trainer.validate_log_path=data/medical/eval_outputs/grpo_baseline_validate_log.csv \
    trainer.default_local_dir="${SAVE_DIR}" \
    trainer.total_epochs=1 \
    trainer.val_before_train=False \
    2>&1 | tee "${LOG_DIR}/train.log"

echo "=== Training complete. Logs: ${LOG_DIR} ==="

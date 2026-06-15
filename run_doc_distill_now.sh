#!/bin/bash
set -e
cd /home/tiancheng/AlphaApollo-v3-dev
eval "$(grep -E '^export (WANDB_API_KEY|HF_HOME|TRANSFORMERS_CACHE)' /home/tiancheng/.bashrc)" 2>/dev/null || true
export NO_PROXY=localhost,127.0.0.1
export no_proxy=localhost,127.0.0.1
export RAY_memory_monitor_refresh_ms=0
LOG_DIR=experiments/med_agent_r1_doc_distill_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOG_DIR"
echo "Logging to $LOG_DIR/train.log"

echo "$LOG_DIR/train.log" > experiments/.current_train_log

if [[ -n "${WANDB_API_KEY:-}" ]]; then
    LOGGER="['console','wandb']"
    echo "[run_doc_distill] wandb enabled (key set)"
else
    LOGGER="['console']"
    echo "[run_doc_distill] wandb disabled (WANDB_API_KEY not set)"
fi

CUDA_VISIBLE_DEVICES=0,1 conda run --no-capture-output -n alphaapollo \
python3 -m alphaapollo.workflows.rl \
    --config examples/configs/rl_medical_doc_distill.yaml \
    actor_rollout_ref.model.path=/data0/models/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1 \
    trainer.default_local_dir=/data3/tian/saves/alphaapollo_medical/med_agent_r1_doc_distill \
    "trainer.logger=${LOGGER}" \
    2>&1 | tee "$LOG_DIR/train.log"

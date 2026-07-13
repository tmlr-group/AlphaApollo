#!/usr/bin/env bash
# =============================================================================
# WR-01 / ENTRY-04 — GPU SHORT DAPO RUN (cards 2,3)
#   Proves the dynamic-sampling (DAPO) path through dynamic_multi_turn_loop:
#     (1) NO WR-01 crash at rollout_loop.py:633 when filter_groups.enable=true
#         AND max_num_gen_batches is set (the WR-01-safe condition)
#     (2) dynamic resampling actually fires — "Keep generating... (i/max)"
#         retry logs + try_count>1 + finite training metrics across 2 steps
#   GPU short-run harness (mirrors run_codapo_informal_math_no_tool.sh).
#   Requires the A800 box (cards 2,3 free) + verl conda env. Not a CPU test.
# =============================================================================
set -euo pipefail
set -x

export AA_MODEL_PATH="${AA_MODEL_PATH:-/data1/tangyu/models/Qwen/Qwen2.5-0.5B-Instruct}"
export AA_TRAIN_FILES="${AA_TRAIN_FILES:-$HOME/data/informal_math_gsm8k/train.parquet}"
export AA_VAL_FILES="${AA_VAL_FILES:-$HOME/data/informal_math_gsm8k/test.parquet}"

export CUDA_VISIBLE_DEVICES=2,3
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export no_proxy=localhost,127.0.0.1
export NO_PROXY=localhost,127.0.0.1
export HF_DATASETS_CACHE="$HOME/.cache/datasets"

PYBIN="${AA_PYTHON:-/data1/xiao/envs/miniconda3/envs/verl/bin/python}"

"${PYBIN}" -m alphaapollo.learning.on_policy.main_on_policy \
    --config-name ppo_trainer_informal_math \
    algorithm.adv_estimator=grpo \
    algorithm.filter_groups.enable=true \
    algorithm.filter_groups.max_num_gen_batches=3 \
    data.train_batch_size=8 \
    data.val_batch_size=8 \
    data.max_prompt_length=2048 \
    data.max_response_length=256 \
    env.rollout.n=8 \
    actor_rollout_ref.model.path="${AA_MODEL_PATH}" \
    data.train_files="${AA_TRAIN_FILES}" \
    data.val_files="${AA_VAL_FILES}" \
    actor_rollout_ref.actor.use_dynamic_bsz=false \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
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
    trainer.total_training_steps=2 \
    trainer.project_name=aa_wr01_check \
    trainer.experiment_name=dapo_filter_groups_gpu_short_run \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.val_before_train=false \
    "trainer.logger=['console']" \
    "$@"

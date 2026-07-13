#!/usr/bin/env bash
# =============================================================================
# HARDWARE-GATED: Requires the 8x A800 GPU box, verl conda env
#   (vllm 0.12, flash-attn, tensordict 0.10).
#   Do NOT run this on a CPU-only or non-GPU machine.
#
# PASS BAR (D-02 — thin live smoke):
#   "Reaches the first fit() rollout step + _validate() emits a non-empty
#   metrics dict, NO error. NOT a reward-curve / multi-step / parity gate
#   (Phase 7)."
#   Concretely:
#     (a) AlphaApolloRayPPOTrainer instantiates via AlphaApolloTaskRunner.run()
#         with no error / no ConfigKeyError.
#     (b) The first fit() rollout step executes (live multi_turn_loop over real
#         envs with the injected llm_client).
#     (c) _validate() runs once (val_before_train=true at step 0) and prints a
#         NON-EMPTY metrics dict (e.g. val/<ds>/test_score, episode/*).
#     (d) NO traceback.
#
# PURPOSE: Catches real wiring breaks (llm_client injection, env reset/step
#   tensor shapes, config plumbing) instead of deferring them to Phase 7.
#
# USAGE:
#   1. Export the three required path variables (or edit the defaults below):
#        export AA_MODEL_PATH=/path/to/small/instruct/model
#        export AA_TRAIN_FILES=/path/to/informal_math_or_gsm8k/train.parquet
#        export AA_VAL_FILES=/path/to/informal_math_or_gsm8k/val.parquet
#      These are the same local cached assets used in the Phase-2 smoke
#      (see .planning/phases/02-trainer-extension-skeleton/SMOKE-PROOF.md).
#   2. (Optional) Pick which physical GPUs to use — defaults to cards 6,7:
#        export CUDA_VISIBLE_DEVICES=6,7
#      trainer.n_gpus_per_node is auto-derived from the count of visible cards.
#   3. Run: bash examples/rl/run_phase4_live_smoke.sh
#   4. Any extra Hydra overrides can be appended: bash ... key=val
#
# RESULT: Record the _validate() metrics dict (proves non-empty, no error)
#   and paste it as the resume-signal for the Plan-04 Task-2 checkpoint.
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------------------
# Required paths — bound via environment variables; no hardcoded user path.
# Operator must export these before running (or the run fails with ???).
# They point to the Phase-2 smoke's local small model + parquet assets.
# ---------------------------------------------------------------------------
: "${AA_MODEL_PATH:?AA_MODEL_PATH must be exported (path to local instruct model)}"
: "${AA_TRAIN_FILES:?AA_TRAIN_FILES must be exported (path to train .parquet)}"
: "${AA_VAL_FILES:?AA_VAL_FILES must be exported (path to val .parquet)}"

export AA_MODEL_PATH
export AA_TRAIN_FILES
export AA_VAL_FILES

# ---------------------------------------------------------------------------
# GPU selection — pin to specific physical cards. Default 6,7 (two cards);
# override by exporting CUDA_VISIBLE_DEVICES before launch. n_gpus_per_node
# below must match the COUNT of visible devices.
# ---------------------------------------------------------------------------
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6,7}"
# Derive the visible-device count so n_gpus_per_node always matches the pin.
N_GPUS_PER_NODE="$(awk -F',' '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}")"

# Dataset under $HOME/data/<source>/ — gsm8k is the local Phase-2 smoke asset.
data_source="${data_source:-gsm8k}"
test_data_source="${test_data_source:-gsm8k}"

# ---------------------------------------------------------------------------
# vLLM / proxy settings (mirror run_rl_informal_math_no_tool.sh)
# ---------------------------------------------------------------------------
# vLLM 0.12 dropped XFORMERS; use FLASH_ATTN (model loads with Flash-Attention 2).
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export no_proxy=localhost,127.0.0.1
export NO_PROXY=localhost,127.0.0.1

# ---------------------------------------------------------------------------
# Thin live smoke — one training step, val_before_train so _validate() fires
# at step 0 before any weight update.
# ---------------------------------------------------------------------------
python3 -m alphaapollo.learning.on_policy.main_on_policy \
    trainer.total_training_steps=1 \
    trainer.val_before_train=true \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    "trainer.logger=['console']" \
    trainer.n_gpus_per_node="${N_GPUS_PER_NODE}" \
    trainer.nnodes=1 \
    data.train_files=$HOME/data/$data_source/train.parquet \
    data.val_files=$HOME/data/$test_data_source/test.parquet \
    data.train_batch_size=4 \
    data.val_batch_size=4 \
    data.max_prompt_length=4096 \
    data.max_response_length=1024 \
    data.return_raw_chat=True \
    "env.rollout.n=2" \
    env.env_name=informal_math_training \
    env.seed=0 \
    env.max_steps=4 \
    env.history_length=4 \
    env.resources_per_worker.num_cpus=0.1 \
    env.informal_math_training.memory_type=simple \
    env.informal_math_training.log_requests=false \
    env.informal_math_training.python_code_timeout=30 \
    env.informal_math_training.enable_python_code=false \
    env.informal_math_training.enable_local_rag=false \
    actor_rollout_ref.model.path="${AA_MODEL_PATH}" \
    actor_rollout_ref.rollout.n=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_dynamic_bsz=false \
    algorithm.adv_estimator=grpo \
    alphaapollo.use_invalid_action_penalty=true \
    alphaapollo.invalid_action_penalty_coef=0.1 \
    alphaapollo.normalize_by_length=false \
    alphaapollo.multi_turn=true \
    alphaapollo.reward_manager=episode \
    "$@"

#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$repo_root"

# Edit these defaults or set the corresponding AA_* environment variable.
python_bin="${AA_PYTHON:-python3}"
config_dir="$repo_root/examples/software/alfworld/configs"
model_path="${AA_MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
train_files="${AA_TRAIN_FILES:-$HOME/data/verl-agent/text/train.parquet}"
val_files="${AA_VAL_FILES:-$HOME/data/verl-agent/text/test.parquet}"
train_batch_size="${AA_TRAIN_BATCH_SIZE:-8}"
val_batch_size="${AA_VAL_BATCH_SIZE:-8}"
max_prompt_length="${AA_MAX_PROMPT_LENGTH:-4096}"
max_response_length="${AA_MAX_RESPONSE_LENGTH:-1024}"
filter_overlong_prompts="${AA_FILTER_OVERLONG_PROMPTS:-False}"
truncation="${AA_TRUNCATION:-error}"
adv_estimator="${AA_ADV_ESTIMATOR:-grpo}"
learning_rate="${AA_LEARNING_RATE:-1e-6}"
use_remove_padding="${AA_USE_REMOVE_PADDING:-False}"
ppo_mini_batch_size="${AA_PPO_MINI_BATCH_SIZE:-8}"
ppo_micro_batch_size="${AA_PPO_MICRO_BATCH_SIZE:-4}"
use_kl_loss="${AA_USE_KL_LOSS:-False}"
kl_loss_coef="${AA_KL_LOSS_COEF:-0.001}"
kl_loss_type="${AA_KL_LOSS_TYPE:-low_var_kl}"
gradient_checkpointing="${AA_GRADIENT_CHECKPOINTING:-True}"
actor_param_offload="${AA_ACTOR_PARAM_OFFLOAD:-False}"
optimizer_offload="${AA_OPTIMIZER_OFFLOAD:-False}"
rollout_log_prob_micro_batch_size="${AA_ROLLOUT_LOG_PROB_MICRO_BATCH_SIZE:-null}"
tensor_model_parallel_size="${AA_TENSOR_MODEL_PARALLEL_SIZE:-1}"
rollout_engine="${AA_ROLLOUT_ENGINE:-vllm}"
gpu_memory_utilization="${AA_GPU_MEMORY_UTILIZATION:-0.5}"
enable_chunked_prefill="${AA_ENABLE_CHUNKED_PREFILL:-True}"
enforce_eager="${AA_ENFORCE_EAGER:-True}"
free_cache_engine="${AA_FREE_CACHE_ENGINE:-True}"
validation_temperature="${AA_VALIDATION_TEMPERATURE:-0}"
validation_do_sample="${AA_VALIDATION_DO_SAMPLE:-True}"
ref_log_prob_micro_batch_size="${AA_REF_LOG_PROB_MICRO_BATCH_SIZE:-null}"
ref_param_offload="${AA_REF_PARAM_OFFLOAD:-False}"
use_invalid_action_penalty="${AA_USE_INVALID_ACTION_PENALTY:-True}"
invalid_action_penalty_coef="${AA_INVALID_ACTION_PENALTY_COEF:-0.1}"
use_kl_in_reward="${AA_USE_KL_IN_REWARD:-False}"
seed="${AA_SEED:-1}"
max_steps="${AA_MAX_STEPS:-50}"
history_length="${AA_HISTORY_LENGTH:-2}"
group_size="${AA_GROUP_SIZE:-4}"
num_cpus_per_env_worker="${AA_NUM_CPUS_PER_ENV_WORKER:-1}"
trainer_logger="${AA_TRAINER_LOGGER:-[console]}"
project_name="${AA_PROJECT_NAME:-alphaapollo_alfworld}"
experiment_name="${AA_EXPERIMENT_NAME:-alfworld_grpo}"
n_gpus_per_node="${AA_N_GPUS_PER_NODE:-2}"
nnodes="${AA_NNODES:-1}"
save_freq="${AA_SAVE_FREQ:--1}"
test_freq="${AA_TEST_FREQ:--1}"
total_training_steps="${AA_TOTAL_TRAINING_STEPS:-2}"
total_epochs="${AA_TOTAL_EPOCHS:-1}"
val_before_train="${AA_VAL_BEFORE_TRAIN:-False}"
task_overrides=(
  env.alfworld.config_path="${AA_ALFWORLD_CONFIG_PATH:-./examples/software/alfworld/configs/alfworld_textworld.yaml}"
)

"$python_bin" -m alphaapollo.learning.on_policy.main_on_policy \
  --config-dir "$config_dir" \
  --config-name train \
  algorithm.adv_estimator="$adv_estimator" \
  data.train_files="$train_files" \
  data.val_files="$val_files" \
  data.train_batch_size="$train_batch_size" \
  data.val_batch_size="$val_batch_size" \
  data.max_prompt_length="$max_prompt_length" \
  data.max_response_length="$max_response_length" \
  data.filter_overlong_prompts="$filter_overlong_prompts" \
  data.truncation="$truncation" \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path="$model_path" \
  actor_rollout_ref.actor.optim.lr="$learning_rate" \
  actor_rollout_ref.model.use_remove_padding="$use_remove_padding" \
  actor_rollout_ref.actor.ppo_mini_batch_size="$ppo_mini_batch_size" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$ppo_micro_batch_size" \
  actor_rollout_ref.actor.use_kl_loss="$use_kl_loss" \
  actor_rollout_ref.actor.kl_loss_coef="$kl_loss_coef" \
  actor_rollout_ref.actor.kl_loss_type="$kl_loss_type" \
  actor_rollout_ref.model.enable_gradient_checkpointing="$gradient_checkpointing" \
  actor_rollout_ref.actor.fsdp_config.param_offload="$actor_param_offload" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="$optimizer_offload" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$rollout_log_prob_micro_batch_size" \
  actor_rollout_ref.rollout.tensor_model_parallel_size="$tensor_model_parallel_size" \
  actor_rollout_ref.rollout.name="$rollout_engine" \
  actor_rollout_ref.rollout.gpu_memory_utilization="$gpu_memory_utilization" \
  actor_rollout_ref.rollout.enable_chunked_prefill="$enable_chunked_prefill" \
  actor_rollout_ref.rollout.enforce_eager="$enforce_eager" \
  actor_rollout_ref.rollout.free_cache_engine="$free_cache_engine" \
  actor_rollout_ref.rollout.val_kwargs.temperature="$validation_temperature" \
  actor_rollout_ref.rollout.val_kwargs.do_sample="$validation_do_sample" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$ref_log_prob_micro_batch_size" \
  actor_rollout_ref.ref.fsdp_config.param_offload="$ref_param_offload" \
  alphaapollo.use_invalid_action_penalty="$use_invalid_action_penalty" \
  alphaapollo.invalid_action_penalty_coef="$invalid_action_penalty_coef" \
  algorithm.use_kl_in_reward="$use_kl_in_reward" \
  env.env_name=alfworld \
  env.seed="$seed" \
  env.max_steps="$max_steps" \
  env.history_length="$history_length" \
  env.rollout.n="$group_size" \
  env.resources_per_worker.num_cpus="$num_cpus_per_env_worker" \
  trainer.critic_warmup=0 \
  trainer.logger="$trainer_logger" \
  trainer.project_name="$project_name" \
  trainer.experiment_name="$experiment_name" \
  trainer.n_gpus_per_node="$n_gpus_per_node" \
  trainer.nnodes="$nnodes" \
  trainer.save_freq="$save_freq" \
  trainer.test_freq="$test_freq" \
  trainer.total_training_steps="$total_training_steps" \
  trainer.total_epochs="$total_epochs" \
  trainer.val_before_train="$val_before_train" \
  "${task_overrides[@]}" \
  "$@"

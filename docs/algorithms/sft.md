---
id: sft
title: Supervised Fine-Tuning (SFT)
description: SFT pipeline in AlphaApollo — config reference, LoRA support, multi-turn data format, and the SFT-to-RL handoff.
sidebar_label: "Supervised Fine-Tuning"
sidebar_position: 2
---

# Supervised Fine-Tuning (SFT)

Supervised Fine-Tuning (SFT) is typically the first stage of LLM post-training. The model learns from curated instruction-response pairs using standard cross-entropy loss. AlphaApollo's SFT trainer is built on PyTorch FSDP and supports sequence parallelism, LoRA, and multi-turn conversation data.

## Overview

The SFT pipeline:

1. Loads a pretrained model and instruction-response dataset
2. Fine-tunes the model using standard cross-entropy loss
3. Supports both single-turn and multi-turn conversation formats
4. Outputs a checkpoint compatible with the RL training pipeline

Entry point:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=<N_GPUS> \
    -m alphaapollo.trainer.main_sft \
    model.path=<MODEL_PATH> \
    data.train_files=<TRAIN_DATA> \
    data.messages_key=messages \
    ...
```

## Config Reference

The SFT config is defined in `alphaapollo/trainer/configs/sft_trainer_informal_math.yaml` (AlphaApollo-specific) which extends the verl-0.9 base at `verl/trainer/config/sft_trainer_engine.yaml`.

### Data

```yaml
data:
  train_batch_size: 256
  micro_batch_size_per_gpu: 4
  train_files: ~/data/gsm8k/train.parquet
  val_files: ~/data/gsm8k/test.parquet
  messages_key: messages
  max_length: 1024
  truncation: error
  balance_dp_token: False
  chat_template: null
  custom_cls:
    path: null
    name: null
```

| Parameter               | Type   | Default        | Description                                                                      |
| ----------------------- | ------ | -------------- | -------------------------------------------------------------------------------- |
| `train_batch_size`      | int    | `256`          | Global training batch size.                                                      |
| `micro_batch_size_per_gpu` | int | `4`           | Per-GPU batch size for forward/backward pass (gradient accumulation).            |
| `train_files`           | str    | —              | Path to training data (parquet format).                                          |
| `val_files`             | str    | —              | Path to validation data (parquet format).                                        |
| `messages_key`          | str    | `messages`     | Column name for the chat-messages list (verl-0.9 single key).                   |
| `max_length`            | int    | `1024`         | Maximum sequence length (prompt + response).                                     |
| `truncation`            | str    | `error`        | Truncation strategy: `error`, `left`, `right`.                                   |
| `balance_dp_token`      | bool   | `False`        | Balance tokens across data-parallel ranks.                                       |
| `chat_template`         | str    | `null`         | Custom chat template. `null` uses the model's default.                           |

### Model

```yaml
model:
  path: ~/models/gemma-1.1-7b-it
  external_lib: null
  enable_gradient_checkpointing: True
  trust_remote_code: False
  lora_rank: 0
  lora_alpha: 16
  target_modules: all-linear
  use_liger: False
```

| Parameter                        | Type       | Default       | Description                                                   |
| -------------------------------- | ---------- | ------------- | ------------------------------------------------------------- |
| `path`                           | str        | —             | Path to pretrained model (HuggingFace format).                |
| `enable_gradient_checkpointing`  | bool       | `True`        | Enable gradient checkpointing to reduce memory.               |
| `trust_remote_code`              | bool       | `False`       | Allow loading remote code models.                             |
| `lora_rank`                      | int        | `0`           | LoRA rank. Set > 0 to enable LoRA fine-tuning.                |
| `lora_alpha`                     | int        | `16`          | LoRA scaling factor.                                          |
| `target_modules`                 | str / list | `all-linear`  | LoRA target modules.                                          |
| `use_liger`                      | bool       | `False`       | Use Liger kernel for memory-efficient computation.            |

### Engine

```yaml
engine:
  strategy: fsdp          # "fsdp" or "fsdp2"
  param_offload: False    # offload model params to CPU
  optimizer_offload: False # offload optimizer state to CPU
  wrap_policy:
    min_num_params: 0
```

| Parameter                     | Type | Default | Description                                                       |
| ----------------------------- | ---- | ------- | ----------------------------------------------------------------- |
| `strategy`                    | str  | `fsdp`  | FSDP strategy: `fsdp` or `fsdp2`.                                 |
| `param_offload`               | bool | `False` | Offload model parameters to CPU (trades speed for memory).        |
| `optimizer_offload`           | bool | `False` | Offload optimizer state to CPU.                                   |
| `wrap_policy.min_num_params`  | int  | `0`     | Minimum parameter count to trigger FSDP layer wrapping.           |

### Optimizer

```yaml
optim:
  lr: 1e-5
  betas: [0.9, 0.999]
  weight_decay: 0.01
  lr_warmup_steps_ratio: 0.0
  clip_grad: 1.0
  lr_scheduler_type: constant   # "constant" or "cosine"
```

| Parameter               | Type  | Default        | Description                                                                            |
| ----------------------- | ----- | -------------- | -------------------------------------------------------------------------------------- |
| `lr`                    | float | `1e-5`         | Learning rate.                                                                         |
| `betas`                 | list  | `[0.9, 0.999]` | Adam optimizer beta parameters.                                                        |
| `weight_decay`          | float | `0.01`         | Weight decay coefficient.                                                              |
| `lr_warmup_steps_ratio` | float | `0.0`          | Fraction of total steps used for learning rate warmup.                                 |
| `clip_grad`             | float | `1.0`          | Gradient clipping norm.                                                                |
| `lr_scheduler_type`     | str   | `constant`     | LR scheduler: `constant` or `cosine`.                                                 |

### Trainer

```yaml
trainer:
  default_local_dir: /tmp/sft_model
  project_name: gsm8k-sft
  experiment_name: test
  total_epochs: 4
  total_training_steps: null
  logger: ['console']
  seed: 1
```

| Parameter              | Type | Default | Description                                                     |
| ---------------------- | ---- | ------- | --------------------------------------------------------------- |
| `default_local_dir`    | str  | —       | Directory to save checkpoints.                                  |
| `project_name`         | str  | —       | Project name for logging.                                       |
| `total_epochs`         | int  | `4`     | Number of training epochs.                                      |
| `total_training_steps` | int  | `null`  | Alternative: stop after N steps (overrides `total_epochs`).     |
| `logger`               | list | `['console']` | Logging backends.                                         |
| `seed`                 | int  | `1`     | Random seed for reproducibility.                                |

### Sequence Parallelism

```yaml
ulysses_sequence_parallel_size: 1
use_remove_padding: False
```

- `ulysses_sequence_parallel_size`: Degree of Ulysses sequence parallelism. Set to `2` or more to split long sequences across GPUs.
- `use_remove_padding`: Remove padding tokens before computation for better efficiency.

## Examples

### Basic SFT on GSM8K

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
    -m alphaapollo.trainer.main_sft \
    data.train_files=$HOME/data/gsm8k/train.parquet \
    data.val_files=$HOME/data/gsm8k/test.parquet \
    data.messages_key=messages \
    data.micro_batch_size_per_gpu=4 \
    optim.lr=1e-4 \
    model.path=Qwen/Qwen2.5-0.5B-Instruct \
    trainer.default_local_dir=/tmp/sft_output \
    trainer.project_name=gsm8k-sft \
    trainer.experiment_name=qwen-0.5b-sft \
    trainer.logger=['console'] \
    trainer.total_epochs=4 \
    ulysses_sequence_parallel_size=2 \
    use_remove_padding=true
```

### SFT with LoRA

For parameter-efficient fine-tuning:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
    -m alphaapollo.trainer.main_sft \
    model.path=Qwen/Qwen2.5-7B-Instruct \
    model.lora_rank=32 \
    model.lora_alpha=16 \
    model.target_modules=all-linear \
    optim.lr=1e-4 \
    data.train_files=$HOME/data/train.parquet \
    data.val_files=$HOME/data/test.parquet \
    trainer.total_epochs=3
```

### Multi-Turn SFT

For training on conversation data:

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=2 \
    -m alphaapollo.trainer.main_sft \
    data.train_files=$HOME/data/conversations/train.parquet \
    data.val_files=$HOME/data/conversations/test.parquet \
    data.messages_key=messages \
    data.max_length=2048 \
    model.path=Qwen/Qwen2.5-0.5B-Instruct \
    trainer.total_epochs=4
```

## Data Format

### Single-Turn Data

The training data should be in parquet format. For verl-0.9's `MultiTurnSFTDataset`, the primary column is a `messages` list (same as the multi-turn format below). The legacy single-turn flat columns (`question`, `answer`) are no longer read by the SFT trainer.

### Multi-Turn Data

For multi-turn format, provide a `messages` column with a list of role-content pairs:

```json
{
  "messages": [
    {"role": "user", "content": "What is 2+3?"},
    {"role": "assistant", "content": "2+3 = 5"},
    {"role": "user", "content": "And 5+7?"},
    {"role": "assistant", "content": "5+7 = 12"}
  ]
}
```

## Data Preparation

Use the provided preprocessing scripts to prepare datasets:

```bash
# GSM8K
python3 -m examples.data_preprocess.gsm8k

# Informal Math
python3 -m examples.data_preprocess.prepare_informal_math \
    --data_source DigitalLearningGmbH/MATH-lighteval

# Multi-turn / conversation data
python3 -m alphaapollo.data_preprocess.prepare_sft_no_tool
```

## SFT → RL Pipeline

The SFT checkpoint can be directly used as the starting point for RL training:

```bash
# Step 1: SFT
torchrun ... -m alphaapollo.trainer.main_sft \
    model.path=Qwen/Qwen2.5-1.5B-Instruct \
    trainer.default_local_dir=/tmp/sft_ckpt \
    ...

# Step 2: RL Training (using SFT checkpoint)
python3 -m alphaapollo.trainer.main_ppo \
    actor_rollout_ref.model.path=/tmp/sft_ckpt \
    algorithm.adv_estimator=grpo \
    ...
```

:::info
The SFT checkpoint directory can be passed directly to `actor_rollout_ref.model.path` — no format conversion needed.
:::

## Related Pages

- [RL Training](./rl-training.md) — RL algorithms for post-training
- [Evolving Pipeline](./evolving-pipeline.md) — Inference-time self-improvement via policy-verifier loops
- [RL Training Config](../configuration/rl_config.md) — Detailed RL parameter reference
- [Configuration Overview](../configuration/index.md) — Hydra basics and CLI overrides

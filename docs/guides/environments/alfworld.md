---
id: environment-alfworld
title: ALFWorld
description: Install ALFWorld and its game data, configure the TextWorld backend, and verify it through AlphaApollo.
sidebar_position: 1
---

# ALFWorld

> Historical reference: This guide records the former grouped training-environment integration. The removed `make_envs` API is not a current Apollo entry point. Commands, paths, environment claims, and test
> counts below describe that earlier state, not acceptance of the current release.
> Use [current installation](../../INSTALL.md) and [canonical ownership](../../architecture/layout.md)
> for the supported package boundaries.

## Overview

ALFWorld is a text-based embodied-agent environment. Given a natural-language task, an agent interacts with household scenes such as kitchens and bedrooms to find, pick up, place, heat, cool, and clean objects.

Unlike the visual ALFRED environment, AlphaApollo currently integrates ALFWorld through its `AlfredTWEnv` TextWorld backend. The model receives a text observation and a list of currently admissible actions, then produces one text action. This backend does not require Unity or AI2-THOR, which makes it suitable for multi-turn agent reinforcement learning and CPU-only environment tests.

Representative task types include:

- `pick_and_place`: Pick up an object and put it in a target receptacle.
- `pick_two_obj_and_place`: Pick up two objects of the same type and place them.
- `look_at_obj_in_light`: Pick up an object and examine it under a light.
- `pick_heat_then_place_in_recep`: Heat an object before placing it.
- `pick_cool_then_place_in_recep`: Cool an object before placing it.
- `pick_clean_then_place_in_recep`: Clean an object before placing it.

## AlphaApollo integration

ALFWorld runs through the following AlphaApollo components:

| Component | Responsibility |
| --- | --- |
| `make_envs` | Creates training and validation environments when `env.env_name` contains `alfworld`. |
| `AlfWorldVectorEnv` | Runs one `AlfredTWEnv` instance per Ray actor. Workers in the same rollout group share a seed. |
| `AlfWorldEnvironmentManager` | Builds model prompts from observations, tasks, action history, and admissible actions. |
| `alfworld_projection` | Parses `<think>` and `<action>` blocks and validates actions against `admissible_commands`. |
| Reward adapter | Returns `reward_scale` on task success and `0` otherwise. The default success reward is `1`. |

Only the `textworld`/`AlfredTWEnv` backend is currently registered. `AlfredThorEnv` and `AlfredHybrid` are not registered yet.

## Recommended environment

ALFWorld can be installed directly in AlphaApollo's default environment. The following combination has been validated:

| Dependency | Version or requirement |
| --- | --- |
| Python | 3.12 |
| AlphaApollo | Editable installation from the current workspace |
| ALFWorld | `0.4.2` |
| Gym | `0.26.2` |
| PyYAML | `6.x` |
| Ray | The version installed by AlphaApollo |

The environment itself only requires CPUs. Whether model rollout or training requires GPUs depends on the selected AlphaApollo model backend.

## Installation

The commands below assume that the current directory is the AlphaApollo repository root.

### 1. Activate the AlphaApollo environment

If AlphaApollo is already installed, activate its environment:

```bash
conda activate alphaapollo
```

For a new environment, follow the [installation guide](../../INSTALL.md) first. The pinned verl package must come from `third_party/verl`; do not install the unrelated package with the same name from PyPI.

```bash
git submodule update --init --recursive
pip install -e third_party/verl --no-deps
pip install -e .
```

GPU training additionally requires the PyTorch, CUDA, vLLM, or SGLang setup described by the main installation guide. Those components are not requirements of ALFWorld TextWorld itself.

### 2. Install the ALFWorld extra

```bash
pip install -e '.[alfworld]'
```

This extra currently pins `alfworld==0.4.2` and installs PyYAML for reading the environment configuration.

### 3. Download ALFWorld game data

```bash
alfworld-download
```

The default data directory is normally:

```text
~/.cache/alfworld/
├── json_2.1.1/
│   ├── train/
│   ├── valid_seen/
│   └── valid_unseen/
└── logic/
    ├── alfred.pddl
    └── alfred.twl2
```

ALFWorld sets `ALFWORLD_DATA` to `~/.cache/alfworld` by default. Check the required files and directories after the download:

```bash
test -d "$HOME/.cache/alfworld/json_2.1.1/train"
test -d "$HOME/.cache/alfworld/json_2.1.1/valid_seen"
test -d "$HOME/.cache/alfworld/json_2.1.1/valid_unseen"
test -f "$HOME/.cache/alfworld/logic/alfred.pddl"
test -f "$HOME/.cache/alfworld/logic/alfred.twl2"
```

To keep the data elsewhere, set `ALFWORLD_DATA` before downloading and whenever AlphaApollo is launched:

```bash
export ALFWORLD_DATA=/path/to/alfworld
alfworld-download
```

### 4. Review the AlfredTWEnv configuration

The repository includes a portable [ALFWorld TextWorld configuration example](../../../examples/software/alfworld/configs/alfworld_textworld.yaml). Like `verl-agent`, it uses `$ALFWORLD_DATA` instead of embedding a user-specific absolute path.

The essential configuration is:

```yaml
dataset:
  data_path: '$ALFWORLD_DATA/json_2.1.1/train'
  eval_id_data_path: '$ALFWORLD_DATA/json_2.1.1/valid_seen'
  eval_ood_data_path: '$ALFWORLD_DATA/json_2.1.1/valid_unseen'
  num_train_games: -1
  num_eval_games: -1

logic:
  domain: '$ALFWORLD_DATA/logic/alfred.pddl'
  grammar: '$ALFWORLD_DATA/logic/alfred.twl2'

env:
  type: AlfredTWEnv
  domain_randomization: false
  task_types: [1, 2, 3, 4, 5, 6]
  expert_type: handcoded
  goal_desc_human_anns_prob: 0.0

general:
  training_method: dagger

dagger:
  training:
    max_nb_steps_per_episode: 50
```

> `AlfredTWEnv` expands `$ALFWORLD_DATA` when it reads the dataset and logic paths. Importing ALFWorld sets the variable to `~/.cache/alfworld` when it is not already defined.

## AlphaApollo configuration

Merge the following settings into a PPO or GRPO training configuration. The repository-relative `config_path` below assumes that AlphaApollo is launched from the repository root.

```yaml
data:
  train_batch_size: 8
  val_batch_size: 8

env:
  env_name: alfworld
  seed: 1
  max_steps: 50
  history_length: 2
  rollout:
    n: 4
  resources_per_worker:
    num_cpus: 1
  alfworld:
    backend: textworld
    config_path: ./examples/software/alfworld/configs/alfworld_textworld.yaml
    eval_dataset: eval_in_distribution
    reward_scale: 1.0
    require_think: true
```

Key settings:

| Setting | Default or accepted values | Description |
| --- | --- | --- |
| `env.alfworld.backend` | `textworld` | Currently accepts `textworld`, `tw`, or `alfredtwenv`. |
| `env.alfworld.config_path` | Required | Path to an `AlfredTWEnv` YAML configuration. |
| `env.alfworld.eval_dataset` | `eval_in_distribution` | Use `eval_in_distribution` or `eval_out_of_distribution`. |
| `env.max_steps` | `50` recommended | AlphaApollo-side episode limit. |
| `env.alfworld.reward_scale` | `1.0` | Non-negative binary reward returned on success. Set `0.0` explicitly to disable task reward for an ablation. |
| `env.alfworld.require_think` | `true` | Whether output must include `<think>...</think>`. |
| `env.history_length` | `0` or a positive integer | Number of recent interactions included in the prompt. |
| `env.rollout.n` | Positive integer | Number of rollouts per logical task and the training group size. |
| `env.resources_per_worker.num_cpus` | `1` | CPU resources requested by each Ray environment actor. |

The approximate number of training actors is:

```text
data.train_batch_size × env.rollout.n
```

Set both values to `1` for initial debugging. Increase parallelism only after the data and action paths work correctly.

## Minimal smoke test

The following script uses AlphaApollo's unified `make_envs` registration, performs a real reset, selects an admissible action, and executes one step:

```bash
python - <<'PY'
from omegaconf import OmegaConf

from alphaapollo.learning.environments import make_envs

config = OmegaConf.create({
    "data": {"train_batch_size": 1, "val_batch_size": 1},
    "env": {
        "env_name": "alfworld",
        "seed": 1,
        "max_steps": 50,
        "history_length": 0,
        "rollout": {"n": 1},
        "resources_per_worker": {"num_cpus": 1},
        "alfworld": {
            "backend": "textworld",
            "config_path": "./examples/software/alfworld/configs/alfworld_textworld.yaml",
            "eval_dataset": "eval_in_distribution",
            "reward_scale": 1.0,
            "require_think": True,
        },
    },
})

train_env, val_env = make_envs(config)
try:
    observations, infos = val_env.reset()
    legal_action = val_env.envs.admissible_commands[0][0]
    _, rewards, dones, step_infos = val_env.step([
        f"<think>execute one legal action</think><action>{legal_action}</action>"
    ])
    print("reset prompt chars:", len(observations["text"][0]))
    print("action:", legal_action)
    print("action valid:", int(step_infos[0]["is_action_valid"]))
    print("reward:", float(rewards[0]), "done:", bool(dones[0]))
finally:
    train_env.close()
    val_env.close()
    import ray
    ray.shutdown()
PY
```

A successful run prints a non-empty prompt, one legal action, and `action valid: 1`. The first-step reward is normally `0`; the success reward is produced only after the full task is completed.

## Action format

With the default configuration, model output must follow this form:

```text
<think>analyze the observation and admissible actions</think><action>open fridge 1</action>
```

The content of `<action>` must be one of the environment's `admissible_commands`. AlphaApollo performs case normalization but does not treat an unavailable action as valid. Validity is reported separately as `is_response_format_valid` and `is_env_action_valid`; the backward-compatible `is_action_valid` is their conjunction and remains the signal used by the existing format penalty.

## Troubleshooting

### `ALFWorld config file not found`

`env.alfworld.config_path` does not exist relative to the process working directory. Run AlphaApollo from the repository root when using `./examples/software/alfworld/configs/alfworld_textworld.yaml`; when launching elsewhere, use an absolute path instead.

### Game `.z8` files or logic files cannot be found

Run `alfworld-download`, then verify that `$ALFWORLD_DATA` points to the ALFWorld data root. If it is unset, ALFWorld uses `~/.cache/alfworld`.

### `config requested 'AlfredThorEnv'`

AlphaApollo currently supports only `AlfredTWEnv`. Change `env.type` in the ALFWorld YAML file to `AlfredTWEnv`.

### Too many Ray actors are started

The actor count is controlled by `train_batch_size × rollout.n`. Set both values to `1` while debugging, then increase them gradually according to available CPU and memory.

### Model actions are always invalid

Make sure the model emits both `<think>` and exactly one `<action>` block, and that the action text appears in the prompt's admissible-action list. Set `env.alfworld.require_think: false` if an explicit reasoning block is not required.

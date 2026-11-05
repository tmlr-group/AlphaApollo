---
id: environment-sokoban
title: Sokoban
description: Install gym-sokoban and run grouped text or visual Sokoban rollouts through AlphaApollo.
sidebar_position: 4
---

# Sokoban

> Historical reference: This guide records the former grouped training-environment integration. The removed `make_envs` API is not a current Apollo entry point. Commands, paths, environment claims, and test
> counts below describe that earlier state, not acceptance of the current release.
> Use [current installation](../../../INSTALL.md) and [canonical ownership](../../architecture/layout.md)
> for the supported package boundaries.

## Overview

Sokoban is a grid puzzle in which the player pushes boxes onto target squares.
Boxes cannot be pulled, so an apparently legal move can make a puzzle
irrecoverable. This makes Sokoban useful for multi-step planning and sparse
reward learning.

AlphaApollo ports the grouped Ray environment, prompt format, and action mapping
from `verl-agent`. The agent emits one of:

```text
<action>up</action>
<action>down</action>
<action>left</action>
<action>right</action>
```

By default a `<think>...</think>` block is also required.

## Observation modes

| Mode | AlphaApollo model input | Description |
| --- | --- | --- |
| `tiny_rgb_array` | Text | Compact symbolic grid. This name is retained for `verl-agent` compatibility. |
| `list` | Text | A list of symbolic grid rows. |
| `state` | Text | Integer board state; mainly useful for debugging. |
| `rgb_array` | Image/VLM | Rendered Gym Sokoban image plus a visual instruction prompt. |

Text symbols are `#` wall, `_` floor, `O` target, `X` box, `P` player,
`√` box on target, and `S` player on target.

## Installation

Sokoban can run in the normal AlphaApollo environment:

```bash
conda activate alphaapollo
pip install -e third_party/verl --no-deps
pip install -e '.[sokoban]'
```

The extra installs `gym-sokoban==0.0.6`, Matplotlib, and `setuptools<81`.
The setuptools upper bound is required because gym-sokoban still imports the
legacy `pkg_resources` module. Ray comes from the base AlphaApollo installation.
CPU workers run the puzzle; GPUs are needed only by the selected
training/rollout model.

## Configuration

Start from [the Sokoban environment fragment](../../../examples/software/sokoban/configs/sokoban.yaml):

```yaml
data:
  train_batch_size: 8
  val_batch_size: 8

env:
  env_name: sokoban
  seed: 0
  max_steps: 15
  history_length: 2
  rollout:
    n: 8
  resources_per_worker:
    num_cpus: 0.1
  sokoban:
    dim_room: [6, 6]
    num_boxes: 1
    search_depth: 30
    mode: tiny_rgb_array
    require_think: true
```

Key settings:

| Setting | Default | Description |
| --- | --- | --- |
| `env.sokoban.dim_room` | `[6, 6]` | Board height and width. |
| `env.sokoban.num_boxes` | `1` | Number of boxes and targets. |
| `env.sokoban.search_depth` | `30` | Room-generation steps passed to gym-sokoban. |
| `env.sokoban.mode` | `tiny_rgb_array` | Text/state/image observation mode. |
| `env.sokoban.require_think` | `true` | Require a complete reasoning block. |
| `env.rollout.n` | `1` | Number of identically seeded rollouts in each training group. |

Training environments sample seeds below `2^16`; validation environments use a
separate seed range. Every rollout within a group receives the same seed and
therefore the same initial board.

Each step exposes the combined `is_action_valid` flag as well as separate
`is_response_format_valid` and `is_env_action_valid` flags. This distinguishes,
for example, a legal move missing its required `<think>` block from a correctly
formatted but unknown move.

## Minimal smoke test

```bash
python - <<'PY'
from omegaconf import OmegaConf
from alphaapollo.learning.environments import make_envs

config = OmegaConf.create({
    "data": {"train_batch_size": 1, "val_batch_size": 1},
    "env": {
        "env_name": "sokoban",
        "seed": 0,
        "max_steps": 15,
        "history_length": 0,
        "rollout": {"n": 1},
        "resources_per_worker": {"num_cpus": 1},
        "sokoban": {
            "dim_room": [6, 6],
            "num_boxes": 1,
            "search_depth": 30,
            "mode": "tiny_rgb_array",
            "require_think": True,
        },
    },
})

train_env, val_env = make_envs(config)
try:
    observations, _ = val_env.reset()
    print(observations["anchor"][0])
    _, rewards, dones, infos = val_env.step([
        "<think>try moving up</think><action>up</action>"
    ])
    print(rewards, dones, infos[0])
finally:
    train_env.close()
    val_env.close()
PY
```

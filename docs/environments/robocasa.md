---
id: environment-robocasa
title: RoboCasa
description: Install RoboCasa365 and run grouped skill-primitive kitchen rollouts through AlphaApollo.
sidebar_position: 6
---

# RoboCasa

## Overview

RoboCasa is a large-scale household-robotics simulation framework centered on
kitchen scenes (RoboCasa365: 365 tasks, 2500+ scenes, built on robosuite and
MuJoCo). AlphaApollo wraps it as a task environment in which an agent solves
manipulation tasks by emitting skill primitives rather than low-level control:

```text
<think>the bowl is on the counter, move it into the cabinet</think>
<action>pick_place(object="bowl", location="cabinet")</action>
```

Admissible first-cut skills cover the pick-and-place family:
`pick_place(object, location)`, `grasp(object)`, `place(location)`.
Each skill executes a scripted motion segment in the simulator; correctness is
decided by the environment's own success predicate, so the reward is the
simulator's success signal (sparse), not a text match.

The evaluation protocol follows ENPIRE (arXiv 2606.19980): matched evaluation
on fixed `(scene_seed, layout_id, style_id)` triplets generated with generator
seed 42.

## Observation modes

| Mode | AlphaApollo model input | Description |
| --- | --- | --- |
| `text` | Text | Task instruction plus a low-dim scene summary (end-effector pose, gripper state). Cheapest; use for CPU tests and text-only agents. |
| `rgb_array` | Image/VLM | Stacked `agentview_image` + `robot0_eye_image` frames with a visual instruction prompt. Requires offscreen rendering. |

## Installation

RoboCasa365 is not on PyPI; install from source (see
`alphaapollo/common/environment/robocasa/UPSTREAM.md` for the pinned versions):

```bash
conda create -n alphaapollo-robocasa python=3.11 -y
conda activate alphaapollo-robocasa
# source tree (codeload tarball works where the git endpoint is blocked):
curl -sL -o robocasa.tar.gz \
  https://codeload.github.com/robocasa/robocasa/tar.gz/refs/heads/main
pip install -e robocasa-1.0.1   # robosuite 1.5.2 + mujoco 3.3.1 + numpy 2.2.5
pip install -e '.[robocasa]'   # PyPI-side stack (gymnasium, egl-probe)
python -m robocasa.scripts.setup_macros
```

### Kitchen assets (~10 GB)

The stock downloader (`python -m robocasa.scripts.download_kitchen_assets`)
pulls from `utexas.box.com`, which redirects to a host that is unreachable on
this network. Use the official HuggingFace mirror instead (reachable via
`hf-mirror.com`):

```bash
for f in textures.zip generative_textures.zip fixtures.zip objaverse.zip aigen_objs.zip; do
  curl -L -C - -o "$f" "https://hf-mirror.com/datasets/robocasa/robocasa-assets/resolve/main/$f"
done
# objects_lightwheel is not on the official mirror; a community copy:
curl -L -C - -o lightwheel.zip \
  "https://hf-mirror.com/datasets/trislee02/robocasa-assets/resolve/main/lightwheel.zip"

ASSETS=$(python -c "import robocasa, os; print(os.path.join(robocasa.__path__[0], 'models/assets'))")
unzip -q textures.zip            -d "$ASSETS"              # -> $ASSETS/textures
unzip -q generative_textures.zip -d "$ASSETS"              # -> $ASSETS/generative_textures
unzip -q fixtures.zip            -d "$ASSETS"              # -> $ASSETS/fixtures
unzip -q objaverse.zip           -d "$ASSETS/objects"      # -> $ASSETS/objects/objaverse
unzip -q aigen_objs.zip          -d "$ASSETS/objects"      # -> $ASSETS/objects/aigen_objs
unzip -q lightwheel.zip          -d "$ASSETS/objects"      # -> $ASSETS/objects/lightwheel
```

Keep the source tree and assets on durable storage (`/data/...` on this
machine), never `/tmp`.

Headless rendering on GPU servers runs with `MUJOCO_GL=egl`; the environment
sets it via `env.robocasa.render_backend` (default `egl`). On shared GPUs,
pick a free device with `CUDA_VISIBLE_DEVICES` before starting the rollout.

## Dataset

The task suite is a deterministic snapshot committed to the repo, prepared
through the shared `data_preprocess` API:

```bash
# regenerate (requires the robocasa runtime; deterministic, generator seed 42)
python -m alphaapollo.data_preprocess.generate_robocasa_snapshot

# prepare the prepared dataset (public/private rows + manifest)
python -m alphaapollo.data_preprocess.prepare_robocasa
```

Each parquet row's `env_kwargs` carries `task_name`, `layout_id`, `style_id`,
and `scene_seed`; a pinned `scene_seed` replays that exact scene (matched
evaluation), while rows without it use grouped rollout seeding for GRPO.

## Training

```bash
AA_MODEL_PATH=... AA_TRAIN_FILES=... AA_VAL_FILES=... \
python -m alphaapollo.learning.on_policy.main_on_policy \
  --config-name ppo_trainer_robocasa
```

`env.robocasa.*` knobs: `mode` (text/rgb_array), `render_backend`
(egl/glfw/osmesa), `max_internal_steps` (budget of low-level control steps per
skill so a stuck primitive cannot monopolize a Ray actor), `require_think`.
`env.max_steps` bounds the number of agent turns per episode.

## Status

The environment package, projection, dataset adapter, and learning wiring are
CPU-testable and fake-backed; the on-GPU primitive runtime and the real-task
smoke are tracked in the RoboCasa integration plan (M2).

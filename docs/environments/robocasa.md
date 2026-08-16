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
| `rgb_array` | Image/VLM | Stacked `robot0_agentview_left/right_image` + `robot0_eye_in_hand_image` frames with a visual instruction prompt. Requires offscreen rendering. |

## Installation

RoboCasa365 is not on PyPI; install from source (see
`alphaapollo/common/environment/robocasa/UPSTREAM.md` for the pinned versions):

```bash
conda create -n alphaapollo-robocasa python=3.11 -y
conda activate alphaapollo-robocasa
# source tree (the codeload tarball endpoint works where the git endpoint is
# unreachable):
curl -sL -o robocasa.tar.gz \
  https://codeload.github.com/robocasa/robocasa/tar.gz/refs/heads/main
tar xzf robocasa.tar.gz && mv robocasa-main robocasa-src
pip install -e robocasa-src
# robosuite MASTER is required (robocasa 1.0.1 calls master-only kwargs such
# as load_model_on_init; the 1.5.2 PyPI wheel fails at env construction).
# Where GitHub is unreachable, assemble the tree from the jsDelivr CDN plus
# the GitHub blobs API for oversized binaries, then:
pip install -e <robosuite-master-tree>
pip install -e '.[robocasa]'   # PyPI-side stack (gymnasium, mujoco, egl-probe)
python -m robocasa.scripts.setup_macros
```

### Kitchen assets (~10 GB)

The stock downloader (`python -m robocasa.scripts.download_kitchen_assets`)
pulls from `utexas.box.com`, which redirects to a host some networks cannot
reach. The official HuggingFace mirror carries the asset packs instead
(usable directly or through `HF_ENDPOINT=https://hf-mirror.com`):

```bash
for f in textures.zip generative_textures.zip fixtures.zip objaverse.zip aigen_objs.zip; do
  curl -L -C - -o "$f" "https://huggingface.co/datasets/robocasa/robocasa-assets/resolve/main/$f"
done
# objects_lightwheel is not on the official mirror; a community copy:
curl -L -C - -o lightwheel.zip \
  "https://huggingface.co/datasets/trislee02/robocasa-assets/resolve/main/lightwheel.zip"

ASSETS=$(python -c "import robocasa, os; print(os.path.join(robocasa.__path__[0], 'models/assets'))")
unzip -q textures.zip            -d "$ASSETS"              # -> $ASSETS/textures
unzip -q generative_textures.zip -d "$ASSETS"              # -> $ASSETS/generative_textures
unzip -q fixtures.zip            -d "$ASSETS"              # -> $ASSETS/fixtures
unzip -q objaverse.zip           -d "$ASSETS/objects"      # -> $ASSETS/objects/objaverse
unzip -q aigen_objs.zip          -d "$ASSETS/objects"      # -> $ASSETS/objects/aigen_objs
unzip -q lightwheel.zip          -d "$ASSETS/objects"      # -> $ASSETS/objects/lightwheel
```

The source tree that ships `fixtures/fixture_registry/*.yaml` already carries
the RoboCasa365 registry; do not let an older asset pack overwrite it (extract
packs, then restore the registry from the source tree if an extraction
clobbers it).

Keep the source tree and assets on durable storage, never a
wiped-on-reboot temp directory.

Headless rendering on GPU servers runs with `MUJOCO_GL=egl`; the environment
sets it via `env.robocasa.render_backend` (default `egl`). On shared GPUs,
pick a free device with `CUDA_VISIBLE_DEVICES` before starting the rollout.

## Dataset

The task suite is a deterministic snapshot committed to the repo, prepared
through the shared `data_preprocess` API:

```bash
# regenerate (requires the robocasa runtime; deterministic, generator seed 42)
python -m alphaapollo.data_preprocess.generate_robocasa_snapshot

# build the prepared dataset (public/private rows + manifest)
python -m alphaapollo.data_preprocess.prepare_robocasa
```

The scene triplet (`task_name`, `layout_id`, `style_id`, `scene_seed`)
travels in the **private `env_payload` column** of the prepared build — the
model-visible public rows carry only the instruction. Feeding that payload
into a Learning rollout as `env_kwargs` still needs a prepared→verl bridge;
`prepare_robocasa` is the first preparer to write `env_payload`, and the
bridge is the follow-up that consumes it.

## Training

```bash
AA_MODEL_PATH=... AA_TRAIN_FILES=<verl-shaped parquet> AA_VAL_FILES=<...> \
python -m alphaapollo.learning.on_policy.main_on_policy \
  --config-name ppo_trainer_robocasa
```

The training stack consumes a verl-shaped parquet whose `env_kwargs` column
carries the scene triplet (a pinned `scene_seed` replays that exact scene
for matched evaluation; rows without one use grouped rollout seeding for
GRPO). Building that parquet from the prepared dataset is the
prepared→verl bridge noted above — until it lands, construct the rows from
the snapshot's triplet fields directly.

`env.robocasa.*` knobs: `mode` (text/rgb_array), `render_backend`
(egl/glfw/osmesa), `max_internal_steps` (budget of low-level control steps per
skill so a stuck primitive cannot monopolize a Ray actor), `require_think`.
`env.max_steps` bounds the number of agent turns per episode.

## Status

Verified on GPU (headless EGL): scene construction from a snapshot triplet,
language instructions embedding the sampled object, three-camera
observations, 12-dim action stepping, and `_check_success`. The scripted
skill primitives are a first cut: the grasp segment lifts the object on 4 of
5 smoke seeds, and the place segment reaches the task cabinet but does not
yet reliably land the object inside it. Refining the primitives (or
replacing them with learned/MimicGen-style policies behind the same
`_execute_skill` seam) and the prepared→verl `env_payload` bridge are the
follow-up work.

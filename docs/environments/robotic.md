---
id: environment-robotic
title: Robotics
description: Run robot episodes through the robotics environment, RobotBackend contract, and benchmark backends (RoboCasa today).
sidebar_position: 6
---

# Robotics

## Overview

The robotics vertical (issue #252) is one generic episode environment over
interchangeable execution backends:

```text
RoboticsEnvironment (episode lifecycle, budgets, authoritative termination)
        │ projection: model turn → RobotAction
        ▼
RobotBackend (reset / observe / execute / close)
   ├── FakeRobotBackend   — deterministic, CI without a simulator
   └── RoboCasaBackend    — RoboCasa365 kitchen episodes
```

The agent emits one skill call per turn:

```text
<think>the bowl is on the counter, move it into the cabinet</think>
<action>pick_place(object="bowl", location="cabinet")</action>
```

Admissible commands come from the backend's declared `action_signatures`;
today's RoboCasa vocabulary is the pick-and-place family:
`pick_place(object, location)`, `grasp(object)`, `place(location)`.

The environment owns both budgets — `max_primitive_calls` (agent turns) and
`max_simulator_steps` (backend low-level steps, reported per transition) —
and the authoritative outcome: a model's prose or claimed success is never
the oracle; success comes from the backend's environment-derived signal.
Each episode assembles a complete trajectory (actions, validity, outcomes,
budget accounting) for later evaluation and learning.

Data flows through the standard prepared-dataset pipeline: the scene
triplet `(task_name, layout_id, style_id, scene_seed)` travels in the
private `env_payload` column written by
`data_preprocess/robotics/prepare_robocasa.py` (the first preparer to fill
the reserved `env_payload` field); feeding it into a runtime
`EnvironmentContext.task_payload` is the consuming bridge.

## Installation (RoboCasa backend)

RoboCasa365 is not on PyPI; install from source (see
`alphaapollo/common/execution/robotics/backends/UPSTREAM.md` for the
pinned versions):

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

The source tree that ships `fixtures/fixture_registry/*.yaml` already
carries the RoboCasa365 registry; do not let an older asset pack overwrite
it (extract packs, then restore the registry from the source tree if an
extraction clobbers it).

Keep the source tree and assets on durable storage, never a
wiped-on-reboot temp directory. Headless rendering runs with
`MUJOCO_GL=egl` (set automatically from the backend's `render_backend`
option); on shared GPUs pick a free device with `CUDA_VISIBLE_DEVICES`.

## Dataset

The task suite is a deterministic snapshot committed to the repo, built
through the shared `data_preprocess` API:

```bash
# regenerate (requires the robocasa runtime; deterministic, generator seed 42)
python -m alphaapollo.data_preprocess.robotics.generate_robocasa_snapshot

# build the prepared dataset (public/private rows + manifest)
python -m alphaapollo.data_preprocess.robotics.prepare_robocasa
```

The scene triplet travels in the **private `env_payload` column** — the
model-visible public rows carry only the instruction. A runtime bridge
that maps a prepared row into `EnvironmentContext.task_payload` is the
named follow-up that consumes it.

## Running an episode

```python
from alphaapollo.common.environment.base import EnvironmentContext
from alphaapollo.common.environment.robotics import RoboticsEnvironment
from alphaapollo.common.execution.robotics.backends.robocasa import RoboCasaBackend

environment = RoboticsEnvironment(
    RoboCasaBackend({"render_backend": "egl"}),
    max_primitive_calls=8,
    max_simulator_steps=2000,
)
environment.init(
    EnvironmentContext(
        session_id="demo",
        actor="solver",
        task_payload={"task_name": "PickPlaceCounterToCabinet",
                      "layout_id": 6, "style_id": 22, "scene_seed": 42},
    )
)
transition = environment.step(
    '<think>plan</think><action>pick_place(object="tupperware", '
    'location="cabinet")</action>'
)
print(transition.done, transition.success, environment.trajectory())
environment.close()
```

The `FakeRobotBackend` runs the same episode flow deterministically without
any simulator installed (see the environment and backend tests).

## Status

Verified on GPU (headless EGL): scene construction from a snapshot triplet,
language instructions embedding the sampled object, three-camera
observations, 12-dim action stepping, and `_check_success`. The scripted
skill primitives are a first cut: the grasp segment lifts the object on 4
of 5 smoke seeds, and the place segment reaches the task cabinet but does
not yet reliably land the object inside it. Refining the primitives (or
replacing them with learned/MimicGen-style policies behind the same
backend seam), the LIBERO backend, the prepared→runtime `env_payload`
bridge, and the coding-agent runtime loop over this environment are the
follow-up work.

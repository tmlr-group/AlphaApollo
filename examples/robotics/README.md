# Robotics demo

Two runnable Workflow recipes for the robotics environment, kept together with
the data and services they need:

- `configs/libero_demo.yaml` — validated VLA-only LIBERO recipe; it declares
  Streamable HTTP MCP providers for VLA and perception because the robotics
  environment requires both provider slots, but grants only `vla_act` and
  `finish` to the planner;
- `configs/robocasa_demo.yaml` — in-process RoboCasa simulator with offline
  `fake` providers;
- `data/` — one prepared row per demo (`*_public.jsonl` holds the instruction,
  `*_env.jsonl` the `env_payload` JSON string the environment rebuilds the
  scene from);
- `services/` — the MCP services the LIBERO demo talks to, in two tiers.

All commands below are written to run from the repository root. That matters,
because the two path families anchor differently: `dataset.path` and
`output.directory` resolve against the config file (so the demos write to the
repository-root `runs/` directory via `../../../runs/<demo>`, as the other
examples do), while `environment.options.artifact_root` is a resource option
and resolves against the working directory. From the repository root both land
under `runs/<demo>/`; started elsewhere the outputs stay put and only the
artifacts follow the working directory.

## Fixture tier: a dependency-free protocol demo

`services/vla_server.py` and `services/sam3_server.py` need only the `mcp`
extra and no GPU. `serve_local.sh` starts both, waits until each process is
alive and its `/mcp` endpoint answers, and fails loudly with the log tail if
either does not come up.

```bash
python -m pip install -e ".[mcp]"
./examples/robotics/services/serve_local.sh
python examples/robotics/run_libero_demo.py
./examples/robotics/services/stop_local.sh
```

`serve_local.sh` records each PID and the script it belongs to under
`.alphaapollo-robotics/` (override with `ALPHAAPOLLO_ROBOTICS_STATE_DIR`);
`stop_local.sh` signals a recorded PID only while it is still running that
script, so it never kills an unrelated process that inherited the number.
Ports come from `ALPHAAPOLLO_VLA_PORT` (8002) and
`ALPHAAPOLLO_PERCEPTION_PORT` (8003) and must match the `endpoint` values in
the config.

What this tier does and does not exercise:

- **Does**: the MCP transport and `vla_act` request/response contract, the
  environment's turn and step accounting, the artifact and trajectory
  plumbing, and the planner's tool-calling loop. The perception fixture is
  started to satisfy the environment's required provider slot, but the
  VLA-only recipe does not grant its tools to the planner.
- **Does not**: any perception or control. The VLA returns `max_actions` zero
  actions and the perception service returns an empty `items` list, so the arm
  never moves, nothing is ever detected, and no episode can reach
  `task_success`. The fixtures are deliberately incapable of confirming a
  planner's guess; use the real-model tier below to measure anything.

Run the LIBERO demo through the Workflow CLI directly, or through
`run_libero_demo.py`, which only resolves the config path so the demo can be
started from anywhere and forwards every other flag (`--set`, `--workdir`,
`--no-resume`, `--quiet`, `--shard`, `--reverse`) unchanged:

```bash
python examples/robotics/run_libero_demo.py --config examples/robotics/configs/robocasa_demo.yaml --quiet
python -m alphaapollo.workflows.main --config examples/robotics/configs/libero_demo.yaml
```

## Real-model tier: Pi0.5 and optional SAM3

`services/pi05_vla_server.py` and `services/sam3_hf_server.py` serve the same
wire contracts from real checkpoints. They are not started by `serve_local.sh`:
each takes required flags and loads weights, so launch them by hand. The shipped
LIBERO recipe is VLA-only and needs Pi0.5; SAM3 is available for custom hybrid
recipes, but that path is not the validated default.

```bash
python -m pip install -e ".[mcp,robotics-services]"
# RLinf is not on PyPI; add a local checkout to PYTHONPATH for the Pi0.5 service:
#   git clone https://github.com/RLinf/RLinf && export PYTHONPATH="$PWD/RLinf:$PYTHONPATH"

python examples/robotics/services/pi05_vla_server.py \
  --host 127.0.0.1 --port 8002 \
  --model-path /path/to/RLinf-Pi05-LIBERO-130-fullshot-SFT \
  --artifact-root runs/libero_demo/artifacts \
  --stored-orientation upright

python examples/robotics/services/sam3_hf_server.py \
  --host 127.0.0.1 --port 8003 \
  --model-path /path/to/facebook/sam3 \
  --artifact-root runs/libero_demo/artifacts \
  --device cuda
```

Three flags must mirror `configs/libero_demo.yaml`, and only one of the three
fails loudly when it does not:

| Flag | Config key it must match | Symptom of a mismatch |
| --- | --- | --- |
| `--port` | `environment.options.providers.<vla\|perception>.options.endpoint` | the provider cannot connect |
| `--artifact-root` | `environment.options.artifact_root` | `artifact <id> not found under <root>` |
| `--stored-orientation` (Pi0.5 only) | `environment.options.backend.options.image_orientation` | none — frames reach the policy mirrored and it silently underperforms |

Both services run on the same host as the workflow and read frames straight out
of the shared artifact store (`root/<digest[:2]>/<digest>`), so `--artifact-root`
and `artifact_root` must resolve to the same directory; run both sides from the
repository root or pass absolute paths on both sides. Neither service
authenticates its callers: keep `--host` on the loopback interface. Requested
artifact ids are accepted only in the store's own form, a lowercase 64-character
sha256 digest, so a request body cannot address a file outside the root.

## LIBERO backend

The LIBERO backend opens the official simulator directly from the prepared task
payload (`benchmark`, `environment_version`, and the suite/BDDL task spec
produced by `alphaapollo.data_preprocess.robotics.prepare_libero`); no
environment service or RPC transport is involved. AlphaApollo pins the official
source and benchmark assets as `third_party/libero`; initialize it before
starting a dedicated LIBERO robotics process:

```bash
git submodule update --init --depth 1 third_party/libero

export ALPHAAPOLLO_ROOT="$(git rev-parse --show-toplevel)"
export PYTHONPATH="${ALPHAAPOLLO_ROOT}/third_party/libero${PYTHONPATH:+:${PYTHONPATH}}"
export LIBERO_CONFIG_PATH="${TMPDIR:-/tmp}/alphaapollo-libero-config"
mkdir -p "${LIBERO_CONFIG_PATH}"
cat > "${LIBERO_CONFIG_PATH}/config.yaml" <<EOF
benchmark_root: ${ALPHAAPOLLO_ROOT}/third_party/libero/libero/libero
bddl_files: ${ALPHAAPOLLO_ROOT}/third_party/libero/libero/libero/bddl_files
init_states: ${ALPHAAPOLLO_ROOT}/third_party/libero/libero/libero/init_files
datasets: ${ALPHAAPOLLO_ROOT}/third_party/libero/libero/datasets
assets: ${ALPHAAPOLLO_ROOT}/third_party/libero/libero/libero/assets
EOF
```

Install the MuJoCo/robosuite stack in that environment. An editable
`python -m pip install -e third_party/libero --no-deps` is optional because the
explicit `PYTHONPATH` already selects the pinned checkout. `LiberoBackend`
retains its existing lazy imports, so ordinary AlphaApollo imports and fake
Backend tests do not require the simulator stack. Expose an OpenAI-compatible
planner model on port `8001` before running the demo.

Backend options in `configs/libero_demo.yaml` control the simulator directly:
`camera_height`/`camera_width` size the offscreen render, `max_episode_steps`
bounds an episode when the prepared task does not carry its own limit,
`image_orientation` selects `raw`, `upright` (default), or `rotate_180` frame
orientation for providers with a fixed training convention, and
`environment_version` (optional) makes the backend refuse tasks prepared
against a different LIBERO checkout. The packaged demo binds both the Backend
and prepared Task to revision
`8f1084e3132a39270c3a13ebe37270a43ece2a01`.

## RoboCasa demo

`configs/robocasa_demo.yaml` is the RoboCasa counterpart. The in-process backend
rebuilds the exact prepared scene from the task's
`(task_name, layout_id, style_id, scene_seed)` triplet and takes no backend
options; install RoboCasa (robosuite master + `robocasa` source + downloaded
kitchen assets) in the workflow environment. The bundled demo row was re-derived
on `robocasa-921c9a5+robosuite-5ce6643` — prepared instructions are
version-specific because the environment refuses a scene whose sampled
instruction differs from the prepared one. The demo ships offline `fake`
providers (PandaOmron actions are 12-dim); swap in MCP providers once a
RoboCasa-capable policy service exists.

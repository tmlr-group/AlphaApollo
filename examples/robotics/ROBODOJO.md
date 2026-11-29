# RoboDojo in AlphaApollo

How AlphaApollo prepares RoboDojo datasets, wires the simulator worker and policy server, and launches evaluation runs. For tool contracts, default-toolset variants, and limitations, see [robodojo-default-toolset.md](../../docs/domains/robotics/robodojo-default-toolset.md). Full documentation index: [docs/domains/robotics/README.md](../../docs/domains/robotics/README.md).

## Start Here

All recipes live under `examples/robotics/configs/runs/`. Pick one by what you want to run and what you have installed:

| Recipe | What it runs | Needs |
|---|---|---|
| `robodojo_fast10_direct.yaml` | Quick smoke: Direct π0.5 on the 10 Fast-10 scenes, no LLM | Worker launcher, policy launcher and checkpoint, Fast-10 dataset |
| `robodojo_default_toolset_gpt.yaml` | Default agent: GPT via Pi Coding Agent with the default program toolset | Worker launcher, Pi, workspace image, Fast-10 dataset |
| `robodojo_default_toolset.yaml` | Same agent with a self-hosted Qwen model via Pi | As above, plus a Pi provider for your Qwen endpoint and `ALPHAAPOLLO_PI_AUDIT_DIR` |
| `robodojo_default_toolset_programs_single_view_vla_gpt.yaml` | Default program toolset + MoGe-2 single-view `locate` + shared π0.5 `vla_act` | As the GPT default, plus both [sidecars](#2-start-optional-sidecars) |
| `robodojo_default_toolset_programs_single_view_vla_skills_gpt.yaml` | Single-view + VLA plus opt-in inline rigid skills (`rigid_skills`) in the episode workspace | As the single-view VLA recipe |
| `robodojo_default_toolset_programs_single_view_vla_workflow_gpt.yaml` | Single-view + VLA plus the closed-loop workflow (capability-level VLA escalation and handback) | As the single-view VLA recipe |
| `robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml` | Full composed recipe: default program toolset + MoGe-2 single-view `locate` + shared π0.5 `vla_act` + inline `rigid_skills` + the closed-loop workflow (GPT via Pi) | As the single-view VLA recipe |
| `robodojo_default_toolset_base_gpt.yaml`, `robodojo_default_toolset_base.yaml` | Base toolset controls (GPT and Qwen); the default recipes inherit from them | As the matching default |
| `robodojo_pi05_direct.yaml` | Direct π0.5 baseline on the 60-episode diagnostic panel | Worker launcher, policy launcher and checkpoint, panel dataset |
| `robodojo_pi05_agentic.yaml` | Agentic π0.5 baseline with the native AlphaApollo runtime | As `robodojo_pi05_direct.yaml`, plus an OpenAI-compatible endpoint |
| `robodojo_official_harness.yaml` | Direct π0.5 under the official protocol through the pinned harness executor | As `robodojo_pi05_direct.yaml`, with an official-panel dataset |

Start with `robodojo_fast10_direct.yaml` to check the simulator worker, policy server, and dataset wiring without any model API, then run `robodojo_default_toolset_gpt.yaml`.

## Runtime Layout

AlphaApollo drives the pinned `vla-evaluation-harness` RoboDojo benchmark inside an isolated task worker process (one per native task):

```mermaid
flowchart TD
  Dataset[Prepared tasks and frozen asset manifest] --> Evaluator[Apollo evaluator]
  Evaluator --> Method[Direct VLA or Agent]
  Method --> Tools[Default toolset / vla_act / control_arm]
  Tools --> Backend[Apollo RobotBackend]
  Backend --> RPC[Serial loopback RPC]
  RPC --> Worker[Isolated task worker]
  Worker --> Benchmark[Native RoboDojoBenchmark]
  Benchmark --> Isaac[RoboDojo / Isaac Sim]
  Tools --> Policy[Native RoboDojoPi05ModelServer]
  Policy --> OpenPI[OpenPI checkpoint and normalization]
  Worker --> Evidence[Actual layout / success / partial score / actions]
  Evidence --> Report[Apollo episode and aggregate report]
```

Environment creation, `reset`, `make_obs`, `step`, reward evaluation, and termination stay inside the native benchmark. Consecutive episodes of the same task reuse the worker and layout cursor; switching tasks starts a new worker.

The worker runs synchronously on its main thread, serves serial loopback RPC, records per-episode evidence, provides robot-only IK (`control_arm` / `move`), enables Isaac's conveyor extension when required, and reuses camera views across soft resets (`capture_lifecycle=soft_reset_reuse_v1`) to avoid Vulkan descriptor/VRAM growth. Agents only see three upright `640x480` RGB cameras (`fixed_camera`, `left_wrist_camera`, `right_wrist_camera`), measured dual-arm state, and camera calibration when enabled. Ground-truth object poses, layouts, and scorer internals are never exposed.

## Prerequisites

Pinned upstream revisions (AlphaCore `alphacore.environments.robotics.sources.VERSIONS`):

- `vla-evaluation-harness`: `5cf77e86884d3efa2a398c55343338dd6701c748`
- `robodojo`: `ee67a1468510da7624a089164402359f2afc72c8`
- `robodojo-openpi`: `432f82b1758c5b1202e42a3dfe014546dbc50871`
- OpenPI checkpoint: `pi05_base_aloha_full_sim_arx-x5_seed_0`, `RoboDojo-sim-arx_x5-joint-0/59999` with `assets/arx_x5_sim/norm_stats.json`

Keep three Python environments separate:

1. The Apollo client: AlphaApollo with the `robodojo-client` extra (it includes the MCP server that Pi's robot bridge starts in this interpreter, and `pyarrow<26`), plus `openpi-client` for VLA recipes. Install them in one command, for example `pip install -e ".[robodojo-client]" openpi-client`: `openpi-client` pins `numpy<2`, so the resolver must pick NumPy-1-compatible `pandas` and `pyarrow` at the same time. Recipes with `execution.engine: harness` (the Direct π0.5 recipes) also import the pinned harness here: `pip install --no-deps -e third_party/vla-evaluation-harness`.
2. The simulator worker environment: Isaac Sim and RoboDojo installed by RoboDojo's own instructions, plus AlphaApollo and the pinned `vla-evaluation-harness` (see [Simulator worker environment](#simulator-worker-environment)).
3. The OpenPI policy environment: the pinned `robodojo-openpi` checkout with JAX on a GPU, plus AlphaApollo, AlphaCore and the pinned harness (the server command forwards to `alphacore_cli.robodojo_server`; see [Policy launcher](#policy-launcher)).

Every environment that imports `vla_eval` must take it from AlphaApollo's own submodule, `third_party/vla-evaluation-harness` (`git submodule update --init third_party/vla-evaluation-harness`), installed with `pip install --no-deps -e` so that its generated `vla_eval/_version.py` exists. A clean checkout at the pinned revision in another directory is refused unless `ALPHACORE_ROBOTICS_SOURCES` names the directory that contains it.

### Simulator worker environment

RoboDojo's native installer (`bash scripts/install.sh -i` in a RoboDojo checkout at the pinned revision; [RoboDojo install guide](https://robodojo-benchmark.com/doc/usage/install-and-download/)) creates the conda environment `RoboDojo` (Python 3.11) with pip `isaacsim[all,extscache]==5.1.0`, Isaac Lab and CuRobo. There is no `/opt/isaac-sim/python.sh` in this layout: the worker interpreter is that environment's `python`. Points to know before you run it:

- The installer's `system` step calls `sudo apt-get` when `cmake`, `build-essential` or `ffmpeg` are missing. Without root, resume with `bash scripts/install.sh --from conda`; that skips the compiler and `ffmpeg` checks, so make sure a C/C++ compiler is present. Isaac Lab's `isaaclab.sh` then stops at `sudo apt-get` if `cmake` is not on `PATH`: install it into the environment (`conda run -n RoboDojo pip install cmake`) and resume with `bash scripts/install.sh --from isaaclab`.
- The `submodules` step runs `git submodule update --remote`, so `third_party/IsaacLab`, `third_party/curobo` and `XPolicyLab` end on their branch heads, not on the commits RoboDojo records. The worker checks only RoboDojo's own revision. Check out `XPolicyLab` at the `robodojo-openpi` pin (`git -C XPolicyLab checkout 432f82b1758c5b1202e42a3dfe014546dbc50871`) so that the simulator side and the policy side use the same XPolicyLab.
- Then fetch the assets (`bash scripts/init_assets.sh`, needs `git-lfs`) and run `python utils/update_embodiment_config_path.py` from the checkout, as RoboDojo's guide describes.

Add AlphaApollo and its siblings to that environment without letting pip replace Isaac Sim's pinned packages (`numpy==1.26.0`, `websockets==12.0` and others), then check the import:

```bash
RD_PY=$(conda run -n RoboDojo which python)
"$RD_PY" -m pip install --no-deps /path/to/AlphaCore /path/to/AlphaDiana /path/to/AlphaDiana/extensions/robotics \
  -e /path/to/AlphaApollo -e /path/to/AlphaApollo/third_party/vla-evaluation-harness
"$RD_PY" -c "import alphaapollo.domains.robotics.runtime.backends.robodojo.worker"
```

Kit 107.3 (Isaac Sim 5.1) can segfault in `librtx.scenedb` right after `app ready` when the driver reports `maxMemoryAllocationSize` as `UINT64_MAX` (seen on RTX 3090 with driver 595, and on other GPUs with newer drivers). The Vulkan layer in [`vulkan_clamp_layer/`](vulkan_clamp_layer/) lowers only that reported limit, to `0xffe00000` bytes (`ALPHAAPOLLO_VK_MAX_ALLOC` overrides it with a plain byte count, decimal or `0x` hexadecimal; a value such as `4G` is ignored); extensions, features and device creation pass through unchanged. Build it and register it once as a per-user implicit layer (needs a C compiler — `CC`, default `gcc` — and the Vulkan headers; set `VULKAN_INCLUDE=<Vulkan-Headers>/include` if they are not installed system-wide). It is active only in processes that set `ALPHAAPOLLO_VK_CLAMP_MAX_ALLOC=1`, as the worker launcher below does. The manifest goes to `${XDG_DATA_HOME:-$HOME/.local/share}/vulkan/implicit_layer.d`, and the Vulkan loader looks there with the worker's own `HOME` and `XDG_DATA_HOME`, so install it with the same values the worker runs with. `--uninstall` removes the library and its manifest again:

```bash
bash examples/robotics/vulkan_clamp_layer/install.sh             # build and register
bash examples/robotics/vulkan_clamp_layer/install.sh --uninstall # remove
```

Isaac Sim's renderer also loads `libGLU.so.1` and `libxml2.so.2` from the host; install them (`libglu1-mesa`, `libxml2`) if the worker log shows `cannot open shared object file` for either.

Default-toolset agent recipes additionally need rootless Podman 4.3 or later (the episode workspace uses `--userns=keep-id:uid=…,gid=…`; Podman 3.x fails at workspace setup with `rootless workspace engine operation failed`), Node.js, and Pi Coding Agent (`@earendil-works/pi-coding-agent`) on the host that runs the evaluator. Apollo runs the first `podman` on the evaluator's `PATH`.

For Qwen recipes, define the Pi provider named by `ALPHAAPOLLO_PI_PROVIDER` (default `harness-qwen`) in `models.json` under `PI_CODING_AGENT_DIR` (default `~/.pi/agent`), for example:

```json
{"providers": {"harness-qwen": {
  "baseUrl": "http://127.0.0.1:8000/v1", "api": "openai-completions",
  "apiKey": "!cat /path/to/private/key-file", "authHeader": true,
  "models": [{"id": "qwen3.8-27b-fp8", "reasoning": true, "input": ["text", "image"],
              "contextWindow": 131072, "maxTokens": 131072,
              "compat": {"supportsDeveloperRole": false, "supportsReasoningEffort": true,
                         "supportsStore": false, "maxTokensField": "max_tokens"}}]}}}
```

Keep the key file private (mode `0600`); the `!command` form keeps the key itself out of `models.json`.

For GPT configs via Pi Coding Agent, sign in on the host before launching (credentials stay in host `auth.json` and are never mounted into episode containers):

```bash
pi
# Inside Pi: /login openai
pi auth check --provider openai --json
```

Agent recipes declare Pi compaction `{enabled: true, reserveTokens: 16384, keepRecentTokens: 20000}`, which equals Pi's defaults. If your Pi `settings.json` (under `PI_CODING_AGENT_DIR`, default `~/.pi/agent`) overrides `compaction`, it must match, or the run fails before the first model request; `examples/robotics/configs/pi/p0-settings.json` is a matching settings file.

## Environment Variables

Recipes read these variables through `${oc.env:...}`. A variable without a default must be set before the config is loaded.

| Name | Required by | Meaning | Example |
|---|---|---|---|
| `APOLLO_ROBODOJO_CHECKOUT` | All RoboDojo recipes (`environment/robodojo.yaml`) | Clean RoboDojo checkout at the pinned revision; passed to the worker as `--native-checkout` and checked against the frozen panel | `/opt/RoboDojo` |
| `ALPHAAPOLLO_ROBODOJO_DATASET` | All RoboDojo recipes | Prepared dataset version directory holding `public/test.parquet`, `private/test.parquet`, and `private/robodojo_panel.json` | `/data/robodojo/prepared/robodojo_panel60/v1` |
| `APOLLO_ROBODOJO_WORKER_LAUNCHER` | All RoboDojo recipes (`environment/robodojo.yaml`) | Absolute path of an executable that starts the simulator worker ([contract](#worker-launcher)) | `/opt/robodojo/bin/rd-worker` |
| `ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT` | All RoboDojo recipes | Directory for episode artifacts (frames, worker evidence) | `/data/runs/artifacts` |
| `ALPHAAPOLLO_ROBOTICS_RUN_DIR` | All RoboDojo recipes | Run output directory; agent recipes also keep `agent-workspaces/` and `workspace-archive/` there | `/data/runs/robodojo-gpt` |
| `APOLLO_ROBODOJO_POLICY_LAUNCHER` | Recipes with the `robodojo_native` deployment: `robodojo_pi05_*`, `robodojo_official_harness.yaml`, `robodojo_fast10_*` | Absolute path of an executable that starts the π0.5 policy server ([contract](#policy-launcher)) | `/opt/robodojo/bin/rd-policy` |
| `APOLLO_ROBODOJO_CHECKPOINT` | Same as the policy launcher | OpenPI checkpoint directory with `params/` and `assets/arx_x5_sim/norm_stats.json` | `/models/RoboDojo-sim-arx_x5-joint-0/59999` |
| `APOLLO_ROBODOJO_CHECKPOINT_SHA256` | `robodojo_native` and `robodojo_shared` deployments (π0.5 recipes and VLA agent recipes) | Content digest of that checkpoint; the policy client rejects a server reporting another digest ([how to compute](#policy-launcher)) | 64 hex characters |
| `ALPHAAPOLLO_WORKSPACE_IMAGE` | Default-toolset agent recipes | Local Podman image ID for the episode workspace; build a local image and set this variable to its `sha256:` digest ([requirements](#episode-workspace-image)) | `sha256:` + 64 hex characters |
| `ALPHAAPOLLO_WORKSPACE_NODE` | Default-toolset agent recipes | Absolute path of the host `node` that runs Pi's file tools for the workspace | `/usr/bin/node` |
| `ALPHAAPOLLO_WORKSPACE_PI_PACKAGE` | Default-toolset agent recipes | Absolute path of the installed `@earendil-works/pi-coding-agent` package directory | `$(npm root -g)/@earendil-works/pi-coding-agent` |
| `ALPHAAPOLLO_PI_CLI` | Pi agent recipes (default `pi`) | Pi Coding Agent executable | `/usr/local/bin/pi` |
| `ALPHAAPOLLO_AGENT_MODEL` | Agent recipes; default `gpt-6.1-terra` (GPT) or `qwen3.8-27b-fp8` (Qwen); no default in `robodojo_pi05_agentic.yaml` | Model name sent to the provider | `qwen3.8-27b-fp8` |
| `ALPHAAPOLLO_AGENT_EFFORT` | GPT recipes (default `low`) | Pi thinking level for the GPT model | `low` |
| `ALPHAAPOLLO_PI_PROVIDER` | Qwen recipes (default `harness-qwen`) | Name of the Pi provider that serves the Qwen model; define a provider with this name in your Pi model configuration, pointing at your OpenAI-compatible endpoint | `my-qwen` |
| `ALPHAAPOLLO_PI_AUDIT_DIR` | Qwen recipes | Existing private directory (owned by you, mode `0700`, no symlinks) where each model request is audited | `/data/runs/pi-audit` |
| `ALPHAAPOLLO_AGENT_BASE_URL` | `robodojo_pi05_agentic.yaml` | OpenAI-compatible base URL for the native agent runtime | `http://127.0.0.1:8000/v1` |
| `ALPHAAPOLLO_AGENT_API_KEY` | `robodojo_pi05_agentic.yaml` (default `EMPTY`) | API key for that endpoint | `EMPTY` |
| `ALPHAAPOLLO_LOCATE_SERVICE_URL` | Single-view recipes (default `http://127.0.0.1:18990`) | MoGe-2 `locate` sidecar URL | `http://127.0.0.1:18990` |
| `APOLLO_ROBODOJO_POLICY_PORT` | VLA agent recipes with the shared server (default `18830`) | Loopback port of the operator-owned shared π0.5 server | `18830` |

`ALPHACORE_ROBOTICS_SOURCES` (optional) overrides the directory where AlphaCore looks for pinned robotics source checkouts.

## Worker Launcher

`environment.options.backend.options.worker_command` is `["${oc.env:APOLLO_ROBODOJO_WORKER_LAUNCHER}"]`, so the variable names one executable; put any fixed arguments inside the launcher. For each task, Apollo runs the launcher with these arguments appended, in this order:

```text
[--enable-depth] [--enable-calibration]
[--monocular-depth-code DIR --monocular-depth-weights FILE --monocular-depth-encoder NAME]
--task <runtime task> --native-checkout <APOLLO_ROBODOJO_CHECKOUT> --eval-seed <layout group>
--port <backend port> --output <episode dir>/worker --eval-manifest <episode dir>/panel.json
--case-file <episode dir>/case.json
```

The launcher must run `python -m alphaapollo.domains.robotics.runtime.backends.robodojo.worker` with those arguments, in the simulator worker environment:

```bash
#!/usr/bin/env bash
# rd-worker: start the RoboDojo task worker in RoboDojo's conda environment.
export OMNI_KIT_ACCEPT_EULA=YES
# Lower maxMemoryAllocationSize (see Simulator worker environment); harmless where it is not needed.
export ALPHAAPOLLO_VK_CLAMP_MAX_ALLOC=1
# The worker blocks Kit's main loop while the agent waits for its model; without this, Kit's
# 120 s hang detector opens a "Kit appears to be hanging ... terminate?" dialog (zenity) every turn.
exec /path/to/miniconda3/envs/RoboDojo/bin/python -m alphaapollo.domains.robotics.runtime.backends.robodojo.worker \
  --kit-args=--/app/hangDetector/enabled=false "$@"
```

Contract:

- The interpreter imports Isaac Sim and Isaac Lab, `numpy`, AlphaApollo, and its `alphacore` and `alphadiana` dependencies (the worker reads the frozen panel protocols from `alphadiana`).
- `vla_eval` must import from AlphaApollo's `third_party/vla-evaluation-harness` Git checkout (or `$ALPHACORE_ROBOTICS_SOURCES/vla-evaluation-harness`) at the pinned revision with a clean working tree, and `git` must be on `PATH`; the worker refuses any other source.
- The worker binds `127.0.0.1:<port>` (`backend.options.port`, `19113` by default; parallel engines use `port` to `port + concurrency - 1`), accepts one connection, and serves serial RPC. Apollo waits up to `startup_timeout_s` (300 s) for the port and fails if the launcher process exits first.
- Stay in the foreground and `exec` the worker: Apollo watches the launcher process, sends it `SIGTERM` on teardown, and writes its output to `worker.log` in the episode directory. The child environment is the evaluator's plus `NO_PROXY` for loopback.
- Host-only Isaac Kit settings may be added inside the launcher as `--kit-args=--/setting=value`; they must not change rendering, cameras, or physics.

## Policy Launcher

The `robodojo_native` deployment runs `${oc.env:APOLLO_ROBODOJO_POLICY_LAUNCHER}` with these arguments appended:

```text
--checkpoint <APOLLO_ROBODOJO_CHECKPOINT> --host 127.0.0.1 --port <deployment port> --identity-output <file>
```

Managed shared deployments (`shared: true`, used by `robodojo_pi05_harness.yaml` and the recipes built on it) also append `--server-id`, `--max-batch`, `--window-ms`, `--max-pending`, `--request-timeout-s` and `--stats-output`, plus `--harness-port` when one is configured. The launcher must forward all of them:

```bash
#!/usr/bin/env bash
# rd-policy: start the RoboDojo pi0.5 policy server in the OpenPI environment.
# JAX preallocates 75% of the GPU by default; allocate on demand so simulators fit on the same GPU.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec /path/to/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python -m alphaapollo.domains.robotics.policy.serving.robodojo_server "$@"
```

The OpenPI environment is XPolicyLab (`robodojo-openpi`) at the pinned commit: `bash policy/Pi_05/install.sh` there (needs `uv`) creates `policy/Pi_05/openpi/.venv`. Add Apollo's packages and the pinned harness to it without dependencies, as for the worker:

```bash
uv pip install -p /path/to/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python --no-deps \
  /path/to/AlphaCore /path/to/AlphaCore/alphacore/interfaces/cli \
  /path/to/AlphaDiana /path/to/AlphaDiana/extensions/robotics \
  -e /path/to/AlphaApollo -e /path/to/AlphaApollo/third_party/vla-evaluation-harness
```

The deployment port (`18830` by default) must be free before startup; the server must answer on loopback within `startup_timeout_s` and report a fresh seed-0 policy. Compute `APOLLO_ROBODOJO_CHECKPOINT_SHA256` once in the policy environment:

```bash
python -c 'import sys; from alphaapollo.domains.robotics.policy.serving.robodojo_server import checkpoint_identity; print(checkpoint_identity(sys.argv[1])["checkpoint_sha256"])' "$APOLLO_ROBODOJO_CHECKPOINT"
```

## Episode Workspace Image

Default-toolset agent recipes run the agent's `read`, `bash`, `edit`, and `write` tools in a per-episode rootless Podman container (see [episode-workspace.md](../../docs/domains/robotics/episode-workspace.md)). Build a local Podman image (for example, Ubuntu 22.04 or `python:3.11-slim` with Python 3.11 at `/usr/local/bin/python` and `numpy`, `scipy`, `Pillow`, `opencv-python-headless`) and set `ALPHAAPOLLO_WORKSPACE_IMAGE` to its `sha256:` digest.

Requirements, enforced at startup:

- The image is in the local store of a rootless Podman engine (Apollo never pulls) and is named by its full ID, `sha256:` plus 64 hex characters; tags are rejected.
- Python is at `/usr/local/bin/python` (the recipes' `workspace.python`; `/usr/bin/python3` is the other accepted path) and runs as an arbitrary non-root user (UID 65532) with a read-only root filesystem, no network, and no writable directory besides the mounted workspace and a `noexec` `/tmp`.
- `/bin/bash` or `/bin/sh` exists for the shell tool.
- Agent programs expect `numpy`, `scipy`, `Pillow`, and `opencv-python-headless` importable by that Python.

For example:

```bash
cat > Containerfile <<'EOF'
FROM docker.io/library/python:3.11-slim
RUN pip install --no-cache-dir numpy scipy pillow opencv-python-headless
EOF
podman build -t robodojo-workspace .
export ALPHAAPOLLO_WORKSPACE_IMAGE="sha256:$(podman image inspect --format '{{.Id}}' robodojo-workspace | sed 's/^sha256://')"
```

The image ID is part of the method identity, so results from different images are recorded as different methods.

## Preparation and Launch

### 1. Prepare the dataset

Each recipe needs a dataset prepared for its evaluation profile: public/private Parquet splits plus the frozen `private/robodojo_panel.json` manifest, generated from a clean RoboDojo checkout by AlphaDiana's RoboDojo provider. A dataset prepared for another panel or layout group fails before any episode starts.

| Dataset | Used by | Selection |
|---|---|---|
| Fast-10 (group 1, layouts `0–1`) | Default agent recipes (`robodojo_default_toolset*.yaml`), `robodojo_fast10_direct.yaml`, `robodojo_fast10_agentic.yaml` | `fast=True` |
| Fast 5×50 (group 1, official rollouts `0–49`) | The same recipes on the `robodojo_fast50_v1` (layouts `0–9`) and `robodojo_fast100_v1` (layouts `0–19`) profiles, which produced the [published results](../../docs/domains/robotics/results.md) | `official_loop=True` |
| Official panel (all 42 tasks) | `robodojo_official_harness.yaml` | `official_full=True` |
| Diagnostic panel60 | `robodojo_pi05_direct.yaml`, `robodojo_pi05_agentic.yaml` | default (CLI below) |

```bash
export APOLLO_ROBODOJO_CHECKOUT=/path/to/clean/RoboDojo
python - <<'PY'
import os
from alphadiana.data_preprocess.robotics.prepare_robodojo import prepare

checkout = os.environ["APOLLO_ROBODOJO_CHECKOUT"]
# Fast-10: the default for every agent recipe.
print(prepare(native_checkout=checkout, eval_seed=1, fast=True,
              output_root="/path/to/prepared", dataset_name="robodojo_fast10").root)
# Fast 5x50: run Fast-50 / Fast-100 profiles against this one.
print(prepare(native_checkout=checkout, eval_seed=1, official_loop=True,
              output_root="/path/to/prepared", dataset_name="robodojo_fast5x50").root)
PY
export ALPHAAPOLLO_ROBODOJO_DATASET=/path/to/prepared/robodojo_fast10/v1
```

Each call prints the dataset version directory; point `ALPHAAPOLLO_ROBODOJO_DATASET` at the one matching the profile you run. The diagnostic panel60 also has a CLI:

```bash
python -m alphacore_cli.evaluation.data_robotics_prepare_robodojo \
  --native-checkout "$APOLLO_ROBODOJO_CHECKOUT" \
  --eval-seed 0 \
  --output-root /path/to/prepared
# Optional: --memory (4-task memory60 panel)
# Optional: --extra-episode-steps 1000 (write to a separate output version/dir)
```

The Fast-50 and Fast-100 profiles (`alphaapollo/configs/domains/robotics/profiles/robodojo/fast{50,100}_v1.yaml`) keep the Fast tasks (T3, T5, T6, T8, T10), the 50/10 decoding and the 6,000 s episode clock; Fast-100 reserves layouts `10–19` as an unseen confirmation split. On the Fast 5×50 dataset, also pass `--set environment.options.backend.options.require_exact_layout=true` so a replacement layout fails instead of silently substituting.

`simulator_seed` selects layout group `0`, `1`, or `2` (physics startup always uses seed `0`). Coverage runs consecutively from layout slot `0`; reset failures advance to the next reserve layout unless `environment.options.backend.options.require_exact_layout: true` is set. For interrupted diagnostic runs, `--resume-layout-cursor N` starts at layout `N` (`last_actual_layout_id + 1`) and marks `policy_stream_restarted=true`.

### 2. Start optional sidecars

Default program-toolset runs need no external services. For the single-view + VLA recipe (`robodojo_default_toolset_programs_single_view_vla_gpt.yaml`) and the composed rigid-skills / closed-loop workflow recipes built on it (including `robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml`), start both loopback sidecars first:

**MoGe-2 single-view `locate` (`ALPHAAPOLLO_LOCATE_SERVICE_URL`, default `http://127.0.0.1:18990`):**

The service runs in its own Python environment with PyTorch (CUDA) and MoGe's requirements: clone [microsoft/MoGe](https://github.com/microsoft/MoGe), install `torch` and `torchvision` for your CUDA and then `pip install -r MoGe/requirements.txt`, and download `model.pt` from the Hugging Face model `Ruicheng/moge-2-vitl-normal`. `GET /health` reports the SHA-256 of the weights file, which v1-family runs record in their method identity.

```bash
python examples/robotics/services/single_view_locate.py \
  --moge-code /path/to/MoGe \
  --weights /path/to/moge-2-vitl/model.pt \
  --port 18990
```

**Shared π0.5 VLA server (`APOLLO_ROBODOJO_POLICY_PORT`, default `18830`):**

Run one operator-owned server in the OpenPI policy environment and attach serial runs (`execution.concurrency: 1`) with `lifecycle: external` (the `robodojo_shared` deployment):

```bash
python - <<'PY'
import os
from pathlib import Path
from alphaapollo.domains.robotics.policy.serving.robodojo_server import serve

directory = Path(os.environ["SERVICE_DIR"])
serve(
    checkpoint=os.environ["APOLLO_ROBODOJO_CHECKPOINT"],
    identity_output=directory / "identity.json",
    stats_output=directory / "stats.json",
    shared=True,
    port=18830,
    harness_port=18831,
    max_batch=2,
    max_pending=8,
    request_timeout_s=300,
)
PY
```

Both ports bind loopback (`GET /healthz` reports readiness and instance identity). Pass `fixed_max_batch=True` to pad every call to `max_batch` instead of using power-of-two sampler buckets (treat changing the sampler bucket policy as a separate experiment config). Use a fresh `identity.json` per server instance; `memory60` profiles require managed per-task deployment (`reuse_for_task: true`) rather than `lifecycle: external`.

### 3. Launch a run

Apollo invokes two loopback modules through your [worker](#worker-launcher) and [policy](#policy-launcher) launchers:

| Role | Module | Arguments supplied by Apollo |
|---|---|---|
| Worker | `alphaapollo.domains.robotics.runtime.backends.robodojo.worker` | task, native-checkout, eval-seed, output, port, eval-manifest, case-file |
| Policy | `alphaapollo.domains.robotics.policy.serving.robodojo_server` | checkpoint, host, port, identity-output |

Run an evaluation with `alphaapollo.workflows.robotics`:

```bash
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/path/to/run-out
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/path/to/run-artifacts

# Smoke (Direct pi0.5, Fast-10)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_fast10_direct.yaml

# Baseline (default program toolset, GPT)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml

# Default program toolset + MoGe-2 + VLA (GPT)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_gpt.yaml

# Full composed recipe: default program toolset + MoGe-2 + shared pi0.5 VLA + rigid_skills + closed-loop workflow (GPT)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml

# Optional: run the full composed recipe on the opt-in robodojo_fast100_v1 confirmation profile
# (requires the group-1 Fast 5x50 dataset, see step 1)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast100_v1 \
  --set evaluation_profile.rollouts_per_task=20 \
  --set environment.options.backend.options.require_exact_layout=true
```

You can also select `robodojo_fast100_v1` in a derived YAML config via `override /domains/robotics/profiles@evaluation_profile: robodojo/fast100_v1` (see `alphaapollo/configs/domains/robotics/profiles/robodojo/fast100_v1.yaml`).

## Run Configs

[Start Here](#start-here) lists the main recipes. The remaining ones:

- `robodojo_pi05_harness.yaml`: Direct π0.5 through the pinned harness executor (`robodojo_official_harness.yaml` builds on it).
- `robodojo_fast10_agentic.yaml`: the agentic π0.5 baseline (`control_arm` + `vla_act`) on Fast-10 with the Pi runtime.
- `robodojo_default_toolset_programs_single_view_gpt.yaml`: default program toolset + MoGe-2 single-view `locate` without VLA (the single-view control).

Toolset IDs, composed layers and the full recipe table are in [robodojo-default-toolset.md](../../docs/domains/robotics/robodojo-default-toolset.md#run-configs). Evaluation profiles live under `alphaapollo/configs/domains/robotics/profiles/robodojo/`: `fast10_v1.yaml` (default for agent recipes), `fast50_v1.yaml` (layouts `0–9`) and `fast100_v1.yaml` (layouts `0–19`).

## Action Contracts & Evidence

- `vla_act` executes 50×14 action chunks (left 6 joints + opening, right 6 joints + opening) with gripper openings clipped to `[0, 1]` (`0` = closed).
- Direct arm/primitive tools (`control_arm`, `move_to`, `retreat`, `rotate_wrist`, `set_gripper`) work in `environment_origin` using robot-only DLS IK and preserve boolean gripper intent (pass `hold_gripper_closed` / `other_grippers_closed` after a continuous VLA call).
- Each episode writes reset metadata, actual layout ID, observation fingerprints, executed actions, and `evaluation_outcome.json` (binary success and tiered `native_score`). Use [robodojo-inspector](../../docs/domains/robotics/robodojo-inspector/README.md) to browse trajectories.
- Smoke runs and fixed-seed replays verify runtime wiring, reset stability, and accounting, not statistical equivalence to published success rates. Compare methods paired on identical scenes and simulator pins (see [eval_setting.md](../../docs/domains/robotics/eval_setting.md)).

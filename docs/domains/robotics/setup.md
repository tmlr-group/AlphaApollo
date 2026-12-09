# Setup & Running Guide (RoboDojo)

Quick setup, sidecar configuration, canonical run recipes, and launch guide for running **Robokit** on [RoboDojo](https://robodojo-benchmark.com/).

- **Overview & principles**: [README.md](README.md)
- **Tools, workspace, skills & workflow**: [guide.md](guide.md)
- **Evaluation protocol & results**: [eval_setting.md](eval_setting.md) · [results.md](results.md)

---

## Start Here & Canonical Recipes

Run configs live under `examples/robotics/configs/runs/`. Recipes ending in `_gpt.yaml` use GPT via Pi; the others use self-hosted Qwen. Most users only need these four:

| Recipe | Toolset ID | Sidecars | Role |
|---|---|---|---|
| `robodojo_fast10_direct.yaml` | Direct π0.5 | none (uses policy launcher) | **Smoke test**: Direct π0.5 on 10 scenes, no LLM |
| `robodojo_default_toolset_gpt.yaml` | `robodojo_programs` | none | **Standalone core (GPT)**: zero external models |
| `robodojo_default_toolset_programs_single_view_vla_gpt.yaml` | `robodojo_programs_single_view_vla` | MoGe-2, π0.5 | **Robokit (Base)**: + single-view `locate` + `vla_act` |
| `robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml` | `robodojo_programs_single_view_vla` | MoGe-2, π0.5 | **Robokit (Full, recommended)**: + inline `rigid_skills` + closed-loop workflow |

Start with `robodojo_fast10_direct.yaml` to verify the simulator, policy server, and dataset without any LLM API, then move to the GPT or Qwen agent recipes. All recipes run **Fast-10** by default; override `evaluation_profile.profile_id` for Fast-50 or Fast-100 (see [3. Launch a run](#3-launch-a-run) and [eval_setting.md](eval_setting.md)).

<details>
<summary>Complete recipe matrix (Qwen, ablations, base controls, diagnostic &amp; official panels)</summary>

| Recipe | Toolset / Mode | Sidecars | Role |
|---|---|---|---|
| `robodojo_default_toolset.yaml` | `robodojo_programs` | none | Standalone core (Qwen via Pi; requires `ALPHAAPOLLO_PI_AUDIT_DIR`) |
| `robodojo_default_toolset_programs_single_view_gpt.yaml` | `robodojo_programs_single_view` | MoGe-2 | Single-view `locate` without VLA (GPT) |
| `robodojo_default_toolset_programs_single_view_vla_skills_gpt.yaml` | `robodojo_programs_single_view_vla` | MoGe-2, π0.5 | Single-view + VLA + inline `rigid_skills` (w/o workflow, GPT) |
| `robodojo_default_toolset_programs_single_view_vla_workflow_gpt.yaml` | `robodojo_programs_single_view_vla` | MoGe-2, π0.5 | Single-view + VLA + closed-loop workflow (w/o skills, GPT) |
| `robodojo_default_toolset_programs_single_view_vla_skills_workflow.yaml` | `robodojo_programs_single_view_vla` | MoGe-2, π0.5 | Full Robokit (Qwen; matching ablation recipes omit `_gpt`) |
| `robodojo_default_toolset_base_gpt.yaml` / `robodojo_default_toolset_base.yaml` | `robodojo_base` | none | Base toolset controls (GPT / Qwen); inherited by all default recipes |
| `robodojo_fast10_agentic.yaml` | Agentic π0.5 | π0.5 | Agentic π0.5 baseline (`control_arm` + `vla_act`) on Fast-10 |
| `robodojo_pi05_direct.yaml` / `robodojo_pi05_agentic.yaml` | Direct / Agentic π0.5 | π0.5 | Direct and native-agentic π0.5 baselines on the 60-episode diagnostic panel |
| `robodojo_pi05_harness.yaml` / `robodojo_official_harness.yaml` | Direct π0.5 | π0.5 | Direct π0.5 through the pinned harness executor (official 42-task protocol) |

</details>

---

## Runtime Layout

![RoboDojo runtime layout: client evaluator and robot tools talk over serial loopback RPC to an isolated RoboDojo/Isaac Sim worker, and optionally call shared pi0.5 VLA and MoGe-2 locate sidecars.](assets/robodojo-runtime.svg)

- **Process isolation**: Each native task runs in its own synchronous simulator worker (`127.0.0.1:19113`); consecutive episodes of the same task reuse the worker and camera views (`soft_reset_reuse_v1`) to avoid VRAM growth.
- **Strict observation boundary**: Agents see only three upright `640×480` RGB views (`fixed_camera`, `left_wrist_camera`, `right_wrist_camera`), measured dual-arm state, and camera calibration—never simulator depth, ground-truth poses, or scorer internals.
- **Separate Python environments**: Keep the client, RoboDojo/Isaac Sim worker, and OpenPI JAX server in separate environments so pinned dependencies (`numpy`, `isaacsim`, `jax`) never conflict.

---

## Prerequisites

Initialize the pinned harness submodule once before installing into any environment:

```bash
git submodule update --init third_party/vla-evaluation-harness
```

| Environment | Purpose | Core install command |
|---|---|---|
| **1. Client** | Runs evaluator, MCP robot bridge, Pi agent | `pip install -e ".[robodojo-client]" openpi-client` (plus `pip install --no-deps -e third_party/vla-evaluation-harness` for Direct π0.5) |
| **2. Simulator worker** | Runs Isaac Sim 5.1 + RoboDojo (`rd-worker`) | RoboDojo conda env `RoboDojo` (Python 3.11) + `--no-deps` sibling packages (see below) |
| **3. OpenPI policy** | Runs π0.5 JAX server (`rd-policy`) | Pinned `robodojo-openpi` (`XPolicyLab`) `.venv` + `--no-deps` sibling packages (see [Policy Launcher](#policy-launcher)) |
| **4. Agent host tools** | Default-toolset agent recipes only | Rootless Podman `>= 4.3`, Node.js, `@earendil-works/pi-coding-agent` (`pi`) |

> Install `.[robodojo-client]` and `openpi-client` in **one** `pip install` command (`openpi-client` pins `numpy<2`). Every environment that imports `vla_eval` must install it editable (`pip install --no-deps -e`) from `third_party/vla-evaluation-harness` (or `$ALPHACORE_ROBOTICS_SOURCES/vla-evaluation-harness`).

<details>
<summary>Pinned upstream revisions &amp; checkpoint identity</summary>

Checked against `alphacore.environments.robotics.sources.VERSIONS`:

- `vla-evaluation-harness`: `5cf77e86884d3efa2a398c55343338dd6701c748`
- `robodojo`: `c614365b5d13815da9666e0667c6989f7d11c138` (`v1.1` / RoboDojo Verified; Assets `7289160`)
- `robodojo-openpi`: `432f82b1758c5b1202e42a3dfe014546dbc50871`
- OpenPI checkpoint: `pi05_base_aloha_full_sim_arx-x5_seed_0`, `RoboDojo-sim-arx_x5-joint-0/59999` with `assets/arx_x5_sim/norm_stats.json`

</details>

### Simulator worker environment

Follow the [RoboDojo install guide](https://robodojo-benchmark.com/doc/usage/install-and-download/) at the pinned commit (`bash scripts/install.sh -i`, `bash scripts/init_assets.sh`, `python utils/update_embodiment_config_path.py`), pin `XPolicyLab` to `432f82b1758c5b1202e42a3dfe014546dbc50871`, then install sibling packages without overwriting Isaac Sim's pinned versions:

```bash
RD_PY=$(conda run -n RoboDojo which python)
"$RD_PY" -m pip install --no-deps /path/to/AlphaCore /path/to/AlphaDiana /path/to/AlphaDiana/extensions/robotics \
  -e /path/to/AlphaApollo -e /path/to/AlphaApollo/third_party/vla-evaluation-harness
"$RD_PY" -c "import alphaapollo.domains.robotics.runtime.backends.robodojo.worker"
```

If Isaac Sim 5.1 segfaults in `librtx.scenedb` right after `app ready` on newer NVIDIA drivers (e.g., driver 595 reporting `UINT64_MAX` for `maxMemoryAllocationSize`), register the included per-user Vulkan clamp layer once (activated only when `ALPHAAPOLLO_VK_CLAMP_MAX_ALLOC=1`):

```bash
bash examples/robotics/vulkan_clamp_layer/install.sh             # build and register
bash examples/robotics/vulkan_clamp_layer/install.sh --uninstall # remove
```

<details>
<summary>Non-root install tips, host libs, and Pi model auth (GPT &amp; Qwen)</summary>

- **Without root (`sudo`)**: resume RoboDojo's installer with `bash scripts/install.sh --from conda` (ensure a C/C++ compiler is on `PATH`). If `isaaclab.sh` stops on missing `cmake`, run `conda run -n RoboDojo pip install cmake` and resume with `--from isaaclab`.
- **Host graphics libraries**: Isaac Sim's renderer loads `libGLU.so.1` and `libxml2.so.2` (`libglu1-mesa`, `libxml2`).
- **Vulkan layer overrides**: clamps `maxMemoryAllocationSize` to `0xffe00000` bytes (`ALPHAAPOLLO_VK_MAX_ALLOC` accepts decimal or `0x` hex); set `VULKAN_INCLUDE=<Vulkan-Headers>/include` if Vulkan headers are not system-wide, and install under the same `HOME`/`XDG_DATA_HOME` the worker uses.
- **GPT via Pi**: sign in on the host before running (credentials stay in host `auth.json` and are never mounted into episode containers):
  ```bash
  pi                      # inside Pi: /login openai
  pi auth check --provider openai --json
  ```
- **Qwen via Pi**: define `ALPHAAPOLLO_PI_PROVIDER` (default `harness-qwen`) in `${PI_CODING_AGENT_DIR:-~/.pi/agent}/models.json` (keep the key file mode `0600`):
  ```json
  {"providers": {"harness-qwen": {
    "baseUrl": "http://127.0.0.1:8000/v1", "api": "openai-completions",
    "apiKey": "!cat /path/to/private/key-file", "authHeader": true,
    "models": [{"id": "qwen3.8-27b-fp8", "reasoning": true, "input": ["text", "image"],
                "contextWindow": 131072, "maxTokens": 131072,
                "compat": {"supportsDeveloperRole": false, "supportsReasoningEffort": true,
                           "supportsStore": false, "maxTokensField": "max_tokens"}}]}}}
  ```
- **Pi compaction match**: agent recipes require `{enabled: true, reserveTokens: 16384, keepRecentTokens: 20000}` (Pi's defaults); `examples/robotics/configs/pi/p0-settings.json` provides a matching `settings.json`.

</details>

---

## Launchers & Workspace

### Worker Launcher

Create an executable `rd-worker` script and point `APOLLO_ROBODOJO_WORKER_LAUNCHER` at it. Stay in the foreground and `exec` the worker so lifecycle management and `worker.log` capture work cleanly:

```bash
#!/usr/bin/env bash
export OMNI_KIT_ACCEPT_EULA=YES
export ALPHAAPOLLO_VK_CLAMP_MAX_ALLOC=1
# Disable Kit's 120 s hang dialog while waiting for LLM turns.
exec /path/to/miniconda3/envs/RoboDojo/bin/python -m alphaapollo.domains.robotics.runtime.backends.robodojo.worker \
  --kit-args=--/app/hangDetector/enabled=false "$@"
```

<details>
<summary>Worker launcher argument &amp; RPC contract</summary>

The evaluator appends `--task`, `--native-checkout`, `--eval-seed`, `--port` (`19113` by default; `port..port+concurrency-1` in parallel), `--output`, `--eval-manifest`, and `--case-file` (plus optional `--enable-depth`, `--enable-calibration`, `--monocular-depth-*`). The worker binds `127.0.0.1:<port>` within `startup_timeout_s` (300 s), requires `git` on `PATH` to verify the clean pinned `vla-evaluation-harness` checkout, and receives `SIGTERM` on teardown. Host-only `--kit-args=--/setting=value` flags must not alter rendering, cameras, or physics.

</details>

### Policy Launcher

Install `robodojo-openpi` (`bash policy/Pi_05/install.sh` using `uv`), install sibling packages with `--no-deps`, and compute `APOLLO_ROBODOJO_CHECKPOINT_SHA256` once:

```bash
uv pip install -p /path/to/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python --no-deps \
  /path/to/AlphaCore /path/to/AlphaCore/alphacore/interfaces/cli \
  /path/to/AlphaDiana /path/to/AlphaDiana/extensions/robotics \
  -e /path/to/AlphaApollo -e /path/to/AlphaApollo/third_party/vla-evaluation-harness

# Compute checkpoint content digest once (used by all VLA & Direct pi0.5 recipes)
/path/to/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python -c \
  'import sys; from alphaapollo.domains.robotics.policy.serving.robodojo_server import checkpoint_identity; print(checkpoint_identity(sys.argv[1])["checkpoint_sha256"])' \
  "$APOLLO_ROBODOJO_CHECKPOINT"
```

Create an executable `rd-policy` script and point `APOLLO_ROBODOJO_POLICY_LAUNCHER` at it:

```bash
#!/usr/bin/env bash
# Allocate GPU memory on demand so simulators fit on the same GPU.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec /path/to/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python -m alphaapollo.domains.robotics.policy.serving.robodojo_server "$@"
```

### Episode Workspace Image

Default-toolset agent recipes execute `read`, `bash`, `edit`, and `write` inside a per-episode rootless Podman container (read-only rootfs, no network, UID 65532; see [guide.md#3-episode-workspace--programmatic-relay](guide.md#3-episode-workspace--programmatic-relay)). Build the local image once and export its full `sha256:` ID (tags are rejected; images are never pulled):

```bash
cat > Containerfile <<'EOF'
FROM docker.io/library/python:3.11-slim
RUN pip install --no-cache-dir numpy scipy pillow opencv-python-headless
EOF
podman build -t robodojo-workspace .
export ALPHAAPOLLO_WORKSPACE_IMAGE="sha256:$(podman image inspect --format '{{.Id}}' robodojo-workspace | sed 's/^sha256://')"
```

---

## Environment Variables

Core variables required by **every** RoboDojo recipe:

| Variable | Meaning | Example |
|---|---|---|
| `APOLLO_ROBODOJO_CHECKOUT` | Clean RoboDojo checkout at pinned revision | `/opt/RoboDojo` |
| `ALPHAAPOLLO_ROBODOJO_DATASET` | Prepared dataset version directory (`.../v1`) | `/data/robodojo/prepared/robodojo_fast10/v1` |
| `APOLLO_ROBODOJO_WORKER_LAUNCHER` | Executable path for [`rd-worker`](#worker-launcher) | `/opt/robodojo/bin/rd-worker` |
| `ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT` | Output directory for frames and worker evidence | `/data/runs/artifacts` |
| `ALPHAAPOLLO_ROBOTICS_RUN_DIR` | Run output directory (reports & workspaces) | `/data/runs/robodojo-gpt` |

<details>
<summary>Additional variables (Policy, Podman workspace, Model / Pi, Sidecars)</summary>

| Variable | Used by | Meaning / Default |
|---|---|---|
| `APOLLO_ROBODOJO_POLICY_LAUNCHER` | Direct π0.5 & `robodojo_pi05_*` | Executable path for [`rd-policy`](#policy-launcher) |
| `APOLLO_ROBODOJO_CHECKPOINT` | Direct π0.5 & shared VLA server | OpenPI checkpoint dir (`params/` + `norm_stats.json`) |
| `APOLLO_ROBODOJO_CHECKPOINT_SHA256` | All VLA & π0.5 recipes | 64-hex content digest of checkpoint |
| `ALPHAAPOLLO_WORKSPACE_IMAGE` | Default-toolset agent recipes | Local Podman image ID (`sha256:<64-hex>`) |
| `ALPHAAPOLLO_WORKSPACE_NODE` | Default-toolset agent recipes | Host `node` absolute path (e.g. `/usr/bin/node`) |
| `ALPHAAPOLLO_WORKSPACE_PI_PACKAGE` | Default-toolset agent recipes | Path to `@earendil-works/pi-coding-agent` dir |
| `ALPHAAPOLLO_PI_CLI` | Pi agent recipes | Pi executable (default `pi`) |
| `ALPHAAPOLLO_AGENT_MODEL` | Agent recipes | Default `gpt-6.1-terra` (GPT) / `qwen3.8-27b-fp8` (Qwen) |
| `ALPHAAPOLLO_AGENT_EFFORT` | GPT recipes | Thinking level (default `low`) |
| `ALPHAAPOLLO_PI_PROVIDER` | Qwen recipes | Pi provider name (default `harness-qwen`) |
| `ALPHAAPOLLO_PI_AUDIT_DIR` | Qwen recipes | Existing private dir (`0700`, no symlinks) for request logs |
| `ALPHAAPOLLO_AGENT_BASE_URL` / `_API_KEY` | `robodojo_pi05_agentic.yaml` | OpenAI-compatible endpoint URL / key (`EMPTY`) |
| `ALPHAAPOLLO_LOCATE_SERVICE_URL` | Single-view recipes | MoGe-2 sidecar URL (default `http://127.0.0.1:18990`) |
| `APOLLO_ROBODOJO_POLICY_PORT` | Shared VLA recipes | Shared π0.5 loopback port (default `18830`) |
| `ALPHACORE_ROBOTICS_SOURCES` | Optional | Directory containing pinned robotics checkouts |

</details>

---

## Preparation and Launch

### 1. Prepare the dataset

Generate the dataset matching your target profile (`fast=True` for Fast-10 smoke/dev; `official_loop=True` for the published Fast-50 / Fast-100 results):

```bash
export APOLLO_ROBODOJO_CHECKOUT=/path/to/clean/RoboDojo
python - <<'PY'
import os
from alphadiana.data_preprocess.robotics.prepare_robodojo import prepare

checkout = os.environ["APOLLO_ROBODOJO_CHECKOUT"]
# Fast-10 (layouts 0-1): quick smoke and default agent recipes
print(prepare(native_checkout=checkout, eval_seed=1, fast=True,
              output_root="/path/to/prepared", dataset_name="robodojo_fast10").root)
# Fast 5x50 (layouts 0-49): required for robodojo_fast50_v1 (l0-9) and robodojo_fast100_v1 (l0-19)
print(prepare(native_checkout=checkout, eval_seed=1, official_loop=True,
              output_root="/path/to/prepared", dataset_name="robodojo_fast5x50").root)
PY
export ALPHAAPOLLO_ROBODOJO_DATASET=/path/to/prepared/robodojo_fast10/v1
```

<details>
<summary>Other dataset profiles (diagnostic panel60, official 42-task panel, layout cursor)</summary>

- **Official 42-task panel** (`robodojo_official_harness.yaml`): call `prepare(..., official_full=True)`.
- **Diagnostic panel60** (`robodojo_pi05_direct.yaml`, `robodojo_pi05_agentic.yaml`):
  ```bash
  python -m alphacore_cli.evaluation.data_robotics_prepare_robodojo \
    --native-checkout "$APOLLO_ROBODOJO_CHECKOUT" --eval-seed 0 --output-root /path/to/prepared
  ```
- **Layout cursor & strict layouts**: pass `--set environment.options.backend.options.require_exact_layout=true` on Fast-50 / Fast-100 runs so reset failures abort instead of substituting a reserve layout. Use `--resume-layout-cursor N` to resume interrupted diagnostic runs.

</details>

### 2. Start optional sidecars

Needed only for single-view (`MoGe-2`) and VLA (`vla_act`) agent recipes, including the full Robokit recipe. Skip this step when running the standalone core (`robodojo_default_toolset_gpt.yaml`).

**MoGe-2 single-view `locate` (`:18990`)** — run in a CUDA PyTorch env with [microsoft/MoGe](https://github.com/microsoft/MoGe) and `Ruicheng/moge-2-vitl-normal` (`model.pt`):

```bash
python examples/robotics/services/single_view_locate.py \
  --moge-code /path/to/MoGe \
  --weights /path/to/moge-2-vitl/model.pt \
  --port 18990
```

**Shared π0.5 VLA server (`:18830`)** — run in the OpenPI policy env (attach serial runs with `lifecycle: external`; check readiness via `GET /healthz`):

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

### 3. Launch a run

```bash
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/path/to/run-out
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/path/to/run-artifacts

# 1) Smoke test (Direct pi0.5, Fast-10, no LLM)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_fast10_direct.yaml

# 2) Standalone Robokit core (no MoGe-2, no VLA)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_gpt.yaml

# 3) Full Robokit recipe (core + MoGe-2 + shared pi0.5 + rigid_skills + workflow)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml

# 4) Optional: Fast-100 held-out confirmation profile (requires Fast 5x50 dataset)
python -m alphaapollo.workflows.robotics \
  --config examples/robotics/configs/runs/robodojo_default_toolset_programs_single_view_vla_skills_workflow_gpt.yaml \
  --set evaluation_profile.profile_id=robodojo_fast100_v1 \
  --set evaluation_profile.rollouts_per_task=20 \
  --set environment.options.backend.options.require_exact_layout=true
```

### Representative subset

The [representative subset](evaluation/representative-subset/README.md) runs any recipe on 68 fixed
cells of the official set, two per scored task, one fresh process per cell, and estimates the official
RoboDojo average.
Start the sidecars of step 2 if the recipe uses them; `run_cells.py` sets the run and artifact
directories of each cell itself. Prepare the official 42-task dataset of layout group 1, then run,
collect and score:

```bash
python - <<'PY'
import os
from alphadiana.data_preprocess.robotics.prepare_robodojo import prepare

print(prepare(native_checkout=os.environ["APOLLO_ROBODOJO_CHECKOUT"], eval_seed=1, official_full=True,
              output_root="/path/to/prepared", dataset_name="robodojo_official_g1").root)
PY
export ALPHAAPOLLO_ROBODOJO_DATASET=/path/to/prepared/robodojo_official_g1/v1
# One shard per GPU, each with its own worker port. Select the GPU the way your rd-worker launcher
# expects (CUDA_VISIBLE_DEVICES here; ROBODOJO_GPU for the rd-sim launcher).
CUDA_VISIBLE_DEVICES=0 python examples/robotics/robodojo_rep/run_cells.py robodojo_default_toolset_gpt runs/rep \
  --shard 0/2 --worker-port 19113 &
CUDA_VISIBLE_DEVICES=1 python examples/robotics/robodojo_rep/run_cells.py robodojo_default_toolset_gpt runs/rep \
  --shard 1/2 --worker-port 19123 &
wait
python examples/robotics/robodojo_rep/collect.py runs/rep > episodes.csv
python docs/domains/robotics/evaluation/representative-subset/subset_stats.py report \
  --manifest examples/robotics/robodojo_rep/cells-68.csv --episodes episodes.csv \
  --tier 2 --passes 1 --invalid-as-failure
```

For the 136-episode version (four layouts per task: half the variance at twice the cost) add
`--cells examples/robotics/robodojo_rep/cells-136.csv` to `run_cells.py` and score with
`--manifest examples/robotics/robodojo_rep/cells-136.csv --tier 4`. Pass `--invalid-as-failure`
when comparing baselines so crashed or agent-invalid cells count as 0 over a fixed denominator
(after rerunning any audited infrastructure failures), and `--passes 1` so every row uses the same
pass count. External recipes that inherit AlphaApollo's run recipes (such as AlphaDiana's
`robodojo_general_vanilla_gpt.yaml` and `robodojo_general_pi_coding_gpt.yaml`) can be passed by
file path directly. For sharded `robodojo_pi05_direct` runs on one host, pass a distinct
`-- --set deployment.options.port=<port>` per shard (or attach to a shared π0.5 sidecar) so shards
do not collide on port `18830`; add `--profile robodojo/rep_officialloop_v1` for the official
50-step Direct VLA control. `run_cells.py` skips cells that already finished, re-runs cells stopped
by `SIGINT`/`SIGTERM`, and never retries other failures so they stay in `episodes.csv`.
`make_cells.py` regenerates the cell lists and can write the other designs of the report
(`--design 4`, `--design balanced`, `--include-open`).

---

## Action Contracts, Evidence & Inspection

- **`vla_act`** executes `50×14` action chunks (left 6 joints + opening, right 6 joints + opening) with gripper openings clipped to `[0, 1]` (`0` = closed).
- **Arm primitives** (`control_arm`, `move_to`, `retreat`, `rotate_wrist`, `set_gripper`) operate in `environment_origin` via robot-only DLS IK and preserve boolean gripper intent (`hold_gripper_closed` / `other_grippers_closed`).
- **Evidence & inspection**: every episode writes reset metadata, actual layout ID, observation fingerprints, executed actions, and `evaluation_outcome.json` (binary success + tiered `native_score`). Inspect trajectories locally with [robodojo-inspector](robodojo-inspector/README.md).
- **VLM Rubric 3-view export**: export synchronized `cam_head`, `cam_left_wrist`, and `cam_right_wrist` MP4 streams plus `_result.json` into RoboDojo v1.1's `scripts/vlm_rubric.sh` layout:
  ```bash
  python -m alphaapollo.domains.robotics.runtime.backends.robodojo.rubric_export \
    --run-dir "$ALPHAAPOLLO_ROBOTICS_RUN_DIR" \
    --artifact-root "$ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT" \
    --output /path/to/rubric_eval_root \
    --only-rubric-tasks
  ```
- **Evaluation**: compare methods in paired runs on identical layouts and GPU classes (see [eval_setting.md](eval_setting.md)); short smoke runs verify wiring only.

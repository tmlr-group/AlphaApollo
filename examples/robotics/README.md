# Robotics demo

## Canonical OpenPI evaluation runs

The two leaves under `configs/runs/` exercise the shared evaluator through its
one canonical CLI:

- `libero_openpi_pi05_direct.yaml` calls OpenPI directly and lets the evaluator
  execute five actions from every native ten-action prediction;
- `libero_openpi_pi05_agentic.yaml` adds an AlphaApollo Agent that can use only
  `vla_act` and `finish`. The Agent attaches to the already-reset Episode and
  cannot reset, close, or step the raw Backend outside the controller ledger.

The Agent's tool grant is `runtimes.<name>.options.tools`. Both shipped leaves
grant `[vla_act, finish]`; an evaluation Agent may additionally be granted
`move_to`, `set_gripper`, `retreat`, `rotate_wrist`, and `view_env_state`.
`vla_act` and `finish` are mandatory — the run measures a policy, and the
method needs a typed STOP. Note that the primitives execute through the same
controller ledger as `vla_act`, so their steps count against the Profile's
`policy_horizon`; `view_env_state` is read-only and consumes no step. The
perception tools and the depth-based inspection tools are rejected: evaluation
resolves no perception provider, and the controller's attach-only Backend view
does not expose the inspection capability.

Configuration has three owners. The packaged evaluation Profile owns benchmark
semantics (suite sizes, seeds, camera shape, settling, horizons, and retry
policy). The run leaf owns scope, coverage, dataset selection, method, and
output. `alphaapollo/configs/deployment/openpi/{local,remote}.yaml` owns how the
OpenPI service is reached or launched. Duplicating a Profile-owned field in a
run, deployment, runtime, or Backend config is a preflight error.

Both runnable leaves select the managed `local` deployment. To use an
operator-owned service, copy the desired run leaf and change only its deployment
default from `local` to `remote`, then fill the host, port, and expected public
checkpoint identity in that deployment selection. The external recipe contains
no launcher, checkpoint locator, or shutdown option, so AlphaApollo never owns
or signals that service.

From the repository root, use a dedicated AlphaApollo evaluation environment
with the pinned LIBERO checkout, its simulator dependencies, and no unrelated
regular `libero` package that could override the checkout's namespace package.
Parquet preparation and loading require the `data` extra:

```bash
git submodule update --init --depth 1 third_party/libero
python -m pip install -e ".[data]"
export ALPHAAPOLLO_REPO_ROOT="$(pwd -P)"
export PYTHONPATH="$ALPHAAPOLLO_REPO_ROOT/third_party/libero${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH=/absolute/path/to/libero-config

python - <<'PY'
import json
import os
from pathlib import Path

repo = Path(os.environ["ALPHAAPOLLO_REPO_ROOT"])
config_root = Path(os.environ["LIBERO_CONFIG_PATH"]).expanduser()
if not config_root.is_absolute():
    raise SystemExit("LIBERO_CONFIG_PATH must be absolute")
package_root = repo / "third_party/libero/libero/libero"
if not package_root.is_dir():
    raise SystemExit(f"pinned LIBERO source is missing: {package_root}")
datasets_root = config_root / "datasets"
datasets_root.mkdir(parents=True, exist_ok=True)
config = {
    "benchmark_root": str(package_root),
    "bddl_files": str(package_root / "bddl_files"),
    "init_states": str(package_root / "init_files"),
    "datasets": str(datasets_root),
    "assets": str(package_root / "assets"),
}
config_path = config_root / "config.yaml"
content = json.dumps(config) + "\n"
if config_path.exists() and config_path.read_text(encoding="utf-8") != content:
    raise SystemExit(f"refusing to overwrite a different LIBERO config: {config_path}")
config_path.write_text(content, encoding="utf-8")
PY
```

The external `datasets` directory may remain empty because evaluation does not
read demonstrations. The other paths are pinned runtime inputs. The evaluation
preflight resolves every imported module and resource path and rejects a copied
or site-packages LIBERO runtime. Verify the import before a long run:

```bash
python - <<'PY'
import os
from pathlib import Path

import libero.libero

repo = Path(os.environ["ALPHAAPOLLO_REPO_ROOT"])
expected = (repo / "third_party/libero/libero/libero").resolve()
actual = Path(libero.libero.__file__).resolve().parent
if actual != expected:
    raise SystemExit(f"foreign LIBERO import: {actual} != {expected}")
print(actual)
PY
```

PyTorch 2.6 changed `torch.load` to use its restricted weights-only loader by
default, while the pinned trusted LIBERO Initial State files contain NumPy
arrays. Until the runtime loader carries a scoped NumPy allowlist, run the
dedicated evaluation process with the compatibility override below. It disables
the safer loader process-wide, so do not use it for untrusted checkpoints or
state files:

```bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
```

Prepare one integrity-checked suite build first:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_libero \
  --suite libero_spatial \
  --environment-version libero-runtime-v1 \
  --output-root /absolute/path/to/prepared-data
```

Then provide operator-owned locations and the public checkpoint label. The
dataset variable names the concrete build directory containing
`manifest.json`, not the parent output root:

```bash
export ALPHAAPOLLO_LIBERO_DATASET=/absolute/path/to/prepared-data/libero_spatial/v1
export ALPHAAPOLLO_ROBOTICS_ARTIFACT_ROOT=/absolute/path/to/run/artifacts
export ALPHAAPOLLO_OPENPI_CHECKPOINT=gs://openpi-assets/checkpoints/pi05_libero
export ALPHAAPOLLO_OPENPI_CHECKPOINT_IDENTITY=openpi-assets/pi05_libero
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/direct

python -m alphaapollo.workflows.main \
  --config examples/robotics/configs/runs/libero_openpi_pi05_direct.yaml
```

For Agentic evaluation, also point the reasoning Runtime at an
OpenAI-compatible model and use a fresh run directory:

```bash
export ALPHAAPOLLO_AGENT_BASE_URL=http://127.0.0.1:8001/v1
export ALPHAAPOLLO_AGENT_API_KEY=EMPTY
export ALPHAAPOLLO_AGENT_MODEL=served-model
export ALPHAAPOLLO_ROBOTICS_RUN_DIR=/absolute/path/to/run/agentic

python -m alphaapollo.workflows.main \
  --config examples/robotics/configs/runs/libero_openpi_pi05_agentic.yaml
```

Both shipped leaves are deliberately `diagnostic`. The current OpenPI server
reports the operator-provided checkpoint label but explicitly reports
`checkpoint_identity_verified: false`; asking for `formal` therefore fails
before the first simulator reset instead of silently downgrading the score.
Every accepted run writes a location- and credential-free `run_manifest.json`
after the OpenPI handshake and before constructing the LIBERO Backend. Real
runs are sequential (`concurrency: 1`), non-resumable, and abort after the first
uncertain OpenPI inference failure.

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
- `services/` — fixture and real-model MCP adapters plus the pinned official
  OpenPI WebSocket server setup and launcher.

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

## Official OpenPI policy server

The Direct VLA policy layer is designed to use Physical Intelligence's official
WebSocket protocol. AlphaApollo pins the matching server source under
`third_party/openpi`, but deliberately keeps its Python 3.11/JAX/CUDA runtime
separate from AlphaApollo's own environment. This is the same process boundary
used for an externally launched model server; the scripts below make its source
and command reproducible from this checkout.

On the GPU host, install `uv`, Git/Git LFS, compiler headers, and the NVIDIA
runtime first. The pinned upstream release supports Ubuntu 22.04 and documents
more than 8 GB of GPU memory for inference. Then run the one-time setup from the
AlphaApollo repository root:

```bash
./examples/robotics/services/setup_openpi_server.sh
```

The setup command initializes only the pinned top-level OpenPI submodule and
runs its locked `uv sync --frozen --no-dev`. It does not install OpenPI into
AlphaApollo's environment and does not initialize OpenPI's nested ALOHA or
LIBERO evaluator submodules. Set `ALPHAAPOLLO_OPENPI_VENV` to an absolute path
before setup and launch if the default `third_party/openpi/.venv` is unsuitable.
The launcher ignores ambient Python import overrides and verifies in the server
process that `openpi` resolves to this checkout's pinned source before importing
JAX or loading a checkpoint. A custom virtual environment must therefore be
created by this checkout's setup command; an environment containing another
OpenPI installation is rejected.

Install only the lightweight protocol client in the AlphaApollo evaluation
environment. At this OpenPI pin, `openpi-client` requires NumPy `<2`, so use
Python 3.10–3.12 (Python 3.11 is recommended); it is not installable in
AlphaApollo's Python 3.13 profile:

```bash
python -m pip install -e third_party/openpi/packages/openpi-client
```

Start the model server in a separate terminal. The foreground process refuses
to load the checkpoint unless JAX reports a GPU, owns the loaded model, and
exits on Ctrl-C:

```bash
export OPENPI_DATA_HOME=/absolute/writable/openpi-cache
./examples/robotics/services/serve_openpi_server.sh \
  --checkpoint gs://openpi-assets/checkpoints/pi05_libero \
  --checkpoint-identity openpi-assets/pi05_libero \
  --host 127.0.0.1 \
  --port 8000
```

The first remote-checkpoint launch downloads the checkpoint and tokenizer into
`OPENPI_DATA_HOME` before the port becomes ready; allow time and disk space for
that download. The launcher supports JAX checkpoints only and rejects converted
PyTorch checkpoints rather than reporting JAX provenance for a different
inference framework. Readiness is available at
`http://127.0.0.1:8000/healthz` once model loading is complete. The WebSocket
handshake reports the verified OpenPI source revision, fixed policy config,
operator-supplied public checkpoint label, inference framework, and actual JAX
backend/devices. It also reports `checkpoint_identity_verified: false` so the
label cannot be mistaken for a content attestation. The real download locator
is not included in the handshake or AlphaApollo's launch summary. Remote URIs
with embedded userinfo, query strings, or fragments are rejected, so use
ambient credentials. A remote URI is not a content fingerprint: formal runs
must use a controlled local snapshot, independently verify its fingerprint,
and record that evidence outside this runtime-only handshake.

From the Python 3.10–3.12 client environment, run the opt-in real GPU smoke. It
waits for `/healthz`, verifies the handshake provenance and GPU, sends exactly
one valid synthetic LIBERO observation, and requires finite floating actions of
shape `(10, 7)` with policy and server timings:

```bash
python examples/robotics/services/smoke_openpi_server.py \
  --host 127.0.0.1 \
  --port 8000 \
  --expected-checkpoint-identity openpi-assets/pi05_libero \
  --ready-timeout-s 1800 \
  --infer-timeout-s 600
```

Inference is never retried. A timeout, CPU-only server, provenance mismatch,
server traceback, malformed action tensor, or NaN/Inf exits non-zero. This is a
manual GPU-host check: ordinary pull-request CI remains checkpoint-free and
tests only source pinning, the lightweight client, and offline launcher/smoke
contracts.

This endpoint is WebSocket OpenPI, not MCP. It is intended for the Direct VLA
policy layer's lightweight client; it cannot be placed directly into a config
that expects an `/mcp` VLA provider. The shared evaluator still owns observation
preparation, calls to the policy, action execution, and result recording. The
launcher only owns the isolated model-serving process.

The launcher binds `127.0.0.1` by default because upstream OpenPI provides no
authentication or TLS. A client on another host requires an explicit bind such
as `--host 0.0.0.0`; expose that port only behind a firewall or on a trusted
private network.

## MCP adapter tier: RLInf Pi0.5 and optional SAM3

`services/pi05_vla_server.py` and `services/sam3_hf_server.py` serve the existing
MCP wire contracts from real checkpoints. `pi05_vla_server.py` is an RLInf
adapter that reads AlphaApollo artifact ids and returns MCP `vla_act` actions;
it is not the official OpenPI WebSocket server above. They are not started by
`serve_local.sh`: each takes required flags and loads weights, so launch them by
hand. The shipped LIBERO MCP recipe is VLA-only and needs Pi0.5; SAM3 is
available for custom hybrid recipes, but that path is not the validated
default.

```bash
python -m pip install -e ".[mcp,robotics-services]"
# RLinf is not on PyPI; add a local checkout to PYTHONPATH for the Pi0.5 service:
#   git clone https://github.com/RLinf/RLinf && export PYTHONPATH="$PWD/RLinf:$PYTHONPATH"

python examples/robotics/services/pi05_vla_server.py \
  --host 127.0.0.1 --port 8002 \
  --model-path /path/to/RLinf-Pi05-LIBERO-130-fullshot-SFT \
  --artifact-root runs/libero_demo/artifacts \
  --stored-orientation raw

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
| `--stored-orientation` (Pi0.5 only) | the Backend raw-image contract; use `raw` for new runs | none — frames reach the policy mirrored and it silently underperforms |

Both services run on the same host as the workflow and read frames straight out
of the shared artifact store (`root/<digest[:2]>/<digest>`), so `--artifact-root`
and `artifact_root` must resolve to the same directory; run both sides from the
repository root or pass absolute paths on both sides. Neither service
authenticates its callers: keep `--host` on the loopback interface. Requested
artifact ids are accepted only in the store's own form, a lowercase 64-character
sha256 digest, so a request body cannot address a file outside the root.

## LIBERO backend

The LIBERO backend opens the pinned official simulator directly from the
prepared task payload (`benchmark`, `environment_version`, `source_revision`,
and the suite/BDDL task spec produced by
`alphaapollo.data_preprocess.robotics.prepare_libero`); no environment service
or RPC transport is involved. Initialize the required checkout from the
repository root before preparing data or running the Backend:

```bash
git submodule update --init --depth 1 third_party/libero
```

Formal runs do not fall back to a separately pip-installed LIBERO. If a prepared
row predates the `source_revision` field, rebuild it from the pinned checkout:

```bash
python -m alphaapollo.data_preprocess.robotics.prepare_libero \
  --suite libero_spatial \
  --environment-version libero-runtime-v1 \
  --output-root ./data
```

The Backend verifies that the prepared `source_revision` equals the actual
`third_party/libero` Git revision. `environment_version` remains a separate
runtime-compatibility label and is not a Git revision. The evaluator-owned
`environment.options.simulator_seed` selects the LIBERO Simulator RNG and is
independent of `runtimes.<role>.options.sampling.seed`, which controls model
generation only. A prepared row may instead carry `simulator_seed`; conflicting
prepared and configured values are rejected. Camera dimensions size the raw
offscreen render; policy-specific orientation, resize, normalization, and other
model transforms belong to the VLA adapter. Existing Pi0.5 services must
therefore be relaunched with `--stored-orientation raw`.

## RoboCasa demo

`configs/robocasa_demo.yaml` is the RoboCasa counterpart. The in-process backend
rebuilds the exact prepared scene from the task's
`(task_name, layout_id, style_id, scene_seed)` triplet and uses that row's
`scene_seed` as the Simulator seed. It is not replaced by a global execution or
model sampling seed, so a multi-task run can reproduce distinct prepared
scenes. The backend takes no options; install RoboCasa (robosuite master +
`robocasa` source + downloaded kitchen assets) in the workflow environment. The
bundled demo row was re-derived on
`robocasa-921c9a5+robosuite-5ce6643` — prepared instructions are
version-specific because the environment refuses a scene whose sampled
instruction differs from the prepared one. The demo ships offline `fake`
providers (PandaOmron actions are 12-dim); swap in MCP providers once a
RoboCasa-capable policy service exists.

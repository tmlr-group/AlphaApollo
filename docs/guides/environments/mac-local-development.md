# Lightweight development and real local inference

The local inference profile uses Apollo's public workflow API and canonical
Core runtime mechanisms. Core distributes the independent command and browser
applications; Diana owns formal evaluation and Hebe owns optimization and
training. Python support remains `>=3.10`; full CPU CI (Python 3.10 and 3.13)
and domain validation requirements remain in [INSTALL.md](../../INSTALL.md).

## Development setup

Run from the intended Apollo checkout or isolated worktree. Select an installed
native Python satisfying `pyproject.toml`. Obtain the approved Core, CLI, and
GUI wheels from the selected combination manifest and verify their SHA-256
values before running the installer. Private first-party distributions must not
be replaced with same-named index packages.

```bash
PYTHON="$(command -v python3)"  # inspect this choice; override if it is too old
"$PYTHON" -c 'import sys,platform; print(sys.executable,sys.version,platform.machine())'
CORE_WHEEL=/absolute/approved/wheels/alphacore-0.1.1-py3-none-any.whl
CLI_WHEEL=/absolute/approved/wheels/alphacore_cli-0.2.0-py3-none-any.whl
GUI_WHEEL=/absolute/approved/wheels/alphacore_gui-0.2.0-py3-none-any.whl
shasum -a 256 "$CORE_WHEEL" "$CLI_WHEEL" "$GUI_WHEEL"
# Compare every printed hash with the approved manifest before continuing.
bash install/setup.sh --python "$PYTHON" --venv .venv --extras dev-light --verify-fast \
  --alpha-wheel "$CORE_WHEEL" --alpha-wheel "$CLI_WHEEL" --alpha-wheel "$GUI_WHEEL"
source .venv/bin/activate
python scripts/check_dev.py
```

`dev-light` adds the API client, Core CLI and GUI, pytest, Ruff, and the wheel
build frontend. It does not install Torch, simulators, Bio, SciPy, PyArrow, or
standalone Hebe. The local serving binary has no Python dependency and stays
separate.

A directory containing one approved wheel per provider can be passed with
`--alpha-wheelhouse /absolute/approved/wheels` instead of individual
`--alpha-wheel` flags (duplicate providers are refused). Extras determine which
providers are required: `api` needs Core; `dev-light` also needs CLI and GUI;
full `dev`/`test` also need Diana and Hebe. Missing required providers fail
against an absent local sentinel without index fallback.

Rerunning `install/setup.sh` reuses a healthy environment with the same Python
minor version and architecture only when already installed private providers
record the supplied wheel hashes. Otherwise the existing path is refused and
preserved; choose a fresh `--venv` path. To capture a reproducible dependency
snapshot outside Git:

```bash
EVIDENCE="$(mktemp -d /tmp/apollo-development-XXXXXX)"
python -m pip freeze --exclude-editable > "$EVIDENCE/dependencies.txt"
PIP_CONSTRAINT="$EVIDENCE/dependencies.txt" bash install/setup.sh \
  --python "$PYTHON" --venv "$EVIDENCE/fresh-env" --extras dev-light --verify-fast \
  --alpha-wheel "$CORE_WHEEL" --alpha-wheel "$CLI_WHEEL" --alpha-wheel "$GUI_WHEEL"
"$EVIDENCE/fresh-env/bin/python" -m pip check
```

Reinstall after changing package metadata and restart Python workers after
source edits.

## Machine and import diagnostics

```bash
python scripts/doctor.py --repo "$PWD" --projects /path/to/projects --expect-apollo "$PWD"
python scripts/doctor.py --repo "$PWD" --projects /path/to/projects \
  --expect-apollo "$PWD" --json > "$EVIDENCE/doctor.json"
```

`scripts/doctor.py` is stdlib-only and reports OS, architecture, chip, RAM,
free disk, Rosetta state, Python candidates, selected interpreter, Git
revision/status, tool versions, bounded sibling discovery, and common loopback
model ports. It also checks imported package origins, distribution ownership,
and VCS pins, flagging conflicting or shadowed installs. Keep raw JSON reports
local outside Git.

Apollo distributes only `alphaapollo`; `alphahebe`, `alphadiana`, `alphacore`,
`alphacore-cli`, and `alphacore-gui` are separate distributions. Use a tested
package combination rather than mixing wheels by version number alone, and do
not bypass provenance checks with `PYTHONPATH` or `sys.path` shortcuts.

## Fast offline feedback

`python scripts/check_dev.py` runs `pip check`, scoped Ruff lint/format, public
CLI help, import/resource and fake-workflow smoke tests, prompt/config/cleanup
contracts, and `git diff --check`. It needs no model download, server, paid
API, simulator, or GPU. It stops on the first failure and prints total wall
time.

This fast command does not replace the full CPU suite (which covers
Diana-scored end-to-end workflows, Bio grading config, and Hebe prompt sampler
integration) or the Learning/Robotics/Bio integration suites.

## Robotics CPU checks on Mac

Use the [CPU development environment](../../INSTALL.md#cpu-development-and-validation)
with the pinned VLA harness and a verified Core wheel providing process-group
API v3. These fixtures exercise owned Python processes and constructed RoboDojo
peers without a simulator, checkpoint, or remote policy service:

```bash
python -c 'from alphacore.execution import owned_process; assert owned_process.PROCESS_GROUP_API_VERSION >= 3'
python -m pytest -q -ra \
  tests/unit/common/execution/robotics/test_managed_processes.py \
  tests/unit/common/execution/robotics/test_robodojo_backend.py \
  tests/unit/common/generation/vla/test_robodojo_policy_lifecycle.py
```

Native scheduler and Managed OpenPI startup fixtures additionally require POSIX
process groups and `os.waitid` with `os.WNOWAIT` (present on Apple Silicon
CPython 3.13+, absent on some 3.10 builds):

```bash
if python -c 'import os; raise SystemExit(not (os.name == "posix" and callable(getattr(os, "waitid", None)) and hasattr(os, "WNOWAIT")))'; then
  python -m pytest -q -ra \
    tests/unit/common/execution/robotics/test_native_setup.py \
    tests/integration/workflows/test_robotics_parallel.py \
    tests/integration/workflows/test_robotics_episode_parallel.py
else
  printf '%s\n' 'This interpreter lacks the native parallel process capability.'
fi
```

Run `test_rdsim_launcher.py` and `test_rdsync.py` on Linux (or a Linux guest
container). See the [RoboDojo simulator guide](../../domains/robotics/robodojo-sim-env.md)
for production launcher, simulator, and NVIDIA qualification.

## Local model profiles

Two pinned official Qwen GGUF profiles are supported with `llama.cpp` release
[b11960](https://github.com/ggml-org/llama.cpp/releases/tag/b11960)
([server docs](https://github.com/ggml-org/llama.cpp/tree/b11960/tools/server)).
Keep downloaded binaries, weights, logs, and evidence outside Git. Select the
official archive matching your OS/architecture rather than running under
Rosetta.

### Install `llama.cpp` and Qwen2.5-0.5B-Instruct (smoke profile)

Official model card:
[Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF)
(`qwen2.5-0.5b-instruct-q4_k_m.gguf`, Q4_K_M, 491,400,032 bytes).

```bash
LOCAL_ROOT="$HOME/Library/Caches/alphaapollo-local"
mkdir -p "$LOCAL_ROOT/backend" "$LOCAL_ROOT/models" "$LOCAL_ROOT/evidence"
curl -fL --retry 2 \
  https://github.com/ggml-org/llama.cpp/releases/download/b11960/llama-b11960-bin-macos-arm64.tar.gz \
  -o "$LOCAL_ROOT/backend/llama.tar.gz"
echo '58e5a5e1d7c2bf66cedd9c29e0323f3e570660a70a1e2156d32eed08f4cc1e3c' \
  " $LOCAL_ROOT/backend/llama.tar.gz" | shasum -a 256 -c -
tar -xzf "$LOCAL_ROOT/backend/llama.tar.gz" -C "$LOCAL_ROOT/backend"
curl -fL --retry 2 \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  -o "$LOCAL_ROOT/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
echo '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db' \
  " $LOCAL_ROOT/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" | shasum -a 256 -c -
```

Verify port 8080 is free, then start the loopback server and wait for readiness:

```bash
SERVER="$LOCAL_ROOT/backend/llama-b11960/llama-server"
"$SERVER" --version
"$SERVER" --model "$LOCAL_ROOT/models/qwen2.5-0.5b-instruct-q4_k_m.gguf" \
  --alias qwen2.5-0.5b-instruct --host 127.0.0.1 --port 8080 \
  --ctx-size 2048 --parallel 1 --n-gpu-layers 99 --threads 4 --predict 64 \
  --seed 0 --timeout 60 --no-webui --verbosity 4 --offline \
  > "$LOCAL_ROOT/evidence/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; wait "$SERVER_PID" 2>/dev/null || true' EXIT
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
python - <<'PY'
import json, time, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for attempt in range(60):
    try:
        health = json.load(opener.open('http://127.0.0.1:8080/health', timeout=1))
        models = json.load(opener.open('http://127.0.0.1:8080/v1/models', timeout=1))
        assert health['status'] == 'ok'
        assert any(m['id'] == 'qwen2.5-0.5b-instruct' for m in models['data'])
        print(json.dumps(models, indent=2))
        break
    except OSError:
        time.sleep(0.5)
else:
    raise SystemExit('Server not ready; inspect server.log before running Apollo')
PY
```

Inspect `server.log` to confirm Metal offload rather than assuming
`--n-gpu-layers` succeeded. The server binds to loopback only, disables the web
UI, and runs offline after download.

### Qwen3-4B profile (interactive workbench and tool use)

For interactive chats, tool calls, and scoped edits in the
[Alpha local workbench](alpha-workbench.md), use the pinned official
[Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf)
artifact with the same `llama.cpp` b11960 binary:

- Source: `Qwen/Qwen3-4B-GGUF`, revision `bc640142c66e1fdd12af0bd68f40445458f3869b`
- File: `Qwen3-4B-Q4_K_M.gguf` (2,497,280,256 bytes, Q4_K_M)
- SHA-256: `7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`
- Served identifier: `qwen3-4b`

Start on a separate loopback port (for example 8081) with Qwen's non-thinking
sampling defaults. In `llama.cpp` b11960, `--reasoning off` disables thinking
in the embedded chat template (`--reasoning-format none` alone does not):

```bash
"$SERVER" --model "$MODEL_FILE" --alias qwen3-4b \
  --host 127.0.0.1 --port 8081 --ctx-size 4096 --parallel 1 \
  --n-gpu-layers 99 --threads 4 --jinja --reasoning off \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5 \
  --predict 256 --seed 0 --timeout 60 --no-context-shift --offline \
  --no-webui --verbosity 4 > "$EVIDENCE/server.log" 2>&1 &
MODEL_PID=$!
curl --fail http://127.0.0.1:8081/health
curl --fail http://127.0.0.1:8081/props > "$EVIDENCE/server-props.json"
```

Packaged recipes in `examples/basic/local_inference/`:

- `qwen3_4b_readonly.yaml` for read-only tools and multi-turn conversations
- `qwen3_4b_scoped.yaml` for approved edit/test tasks
- `qwen3_4b_model.yaml` (runtime overlay composed by the two wrappers above,
  not a standalone workflow)

Create disposable test workspaces outside Git before registering a profile:

```bash
python examples/basic/local_inference/prepare_workspace.py "$EVIDENCE/read" --filtered-csv
python examples/basic/local_inference/prepare_edit_workspace.py "$EVIDENCE/edit"
```

The Qwen3-4B profiles enforce 1 active client request, 4 model turns, 3 tool
calls, 256 output tokens per request, 60-second request timeout, zero transport
retries, and a 180-second task bound. For bounded conversation context, set the
budget to 4,096 in the workbench UI. You can also register `qwen3-4b` as a
managed model in `registry.json` so the workbench handles load, idle sleep, and
restart automatically (see [Local model controls](alpha-workbench.md#local-model-controls)).

## Real runs and installed-wheel validation

Run the [local inference examples](../../../examples/basic/local_inference/README.md)
against the active loopback server. Record `doctor.json`, `git status --short`,
model checksum, server arguments/log, and constraints alongside results and
trajectories outside Git.

Wheel validation builds Apollo with setuptools, installs it into a disposable
venv outside Git checkouts using explicit approved Core and CLI wheels, runs
`pip check`, CLI help, public imports (under `python -I`), packaged resource
reads, and an offline fake workflow, and verifies base-only isolation:

```bash
python scripts/check_wheel.py --core-wheel "$CORE_WHEEL" --cli-wheel "$CLI_WHEEL"
# Optional live inference against a running loopback server and recorded manifest:
python scripts/check_wheel.py --live \
  --core-wheel "$CORE_WHEEL" --cli-wheel "$CLI_WHEEL" \
  --constraints "$EVIDENCE/dependencies.txt" \
  --artifact-path "$MODEL" --server-manifest "$EVIDENCE/server.json"
```

Inspect `wheel-manifest.json`, `offline/package-report.json`, and
`live/run/trajectories.jsonl` in the printed temporary directory. Stop only
processes started by your shell when finished:

```bash
kill "$SERVER_PID"
wait "$SERVER_PID" || true
trap - EXIT
```

This lightweight local profile validates execution, tool contracts, and
packaging on a developer machine. It does not substitute for full CPU CI,
Learning, Robotics simulator, Bio, or formal benchmark qualification.

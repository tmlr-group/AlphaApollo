# Lightweight development and real local inference

The local inference profile uses Apollo's public workflow API and the canonical
Core runtime mechanisms. Core also distributes the independent command and
browser applications; Diana owns formal evaluation and Hebe owns optimization
and training. The migration is tracked in
[#626](https://github.com/tmlr-group/AlphaApollo/issues/626).
Python support remains `>=3.10`; full CPU CI's 3.10/3.13 matrix and domain
validation requirements remain in [INSTALL.md](../../INSTALL.md).

## Development setup

Run from the intended Apollo checkout or isolated worktree. Select an installed
native Python satisfying `pyproject.toml`. The original local-inference evidence
below used Python 3.14.6 arm64; that historical measurement does not replace the
current full CPU matrix or certify a different dependency combination.

Obtain the exact approved Core, CLI and GUI wheels from the selected combination
manifest and compare their SHA256 values before running the installer. These
private distributions must not be replaced with same-named index packages. The
paths below are explicit inputs; the installer does not discover sibling
checkouts, use a globally installed provider, or choose a release for you.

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

The installer remains the setup entry point. `dev-light` adds the API client,
Core CLI and GUI, pytest, Ruff 0.15.6, and the wheel build frontend. Base and
capability dependencies continue to come from `pyproject.toml`.
There was no project-wide lock/constraints mechanism to extend. This path keeps
the existing dependency bounds instead of introducing a competing lock manager.
It does not install Torch, simulators, Bio, SciPy, PyArrow, or standalone Hebe.
The serving binary has no Python dependency and remains separate. A directory
containing one approved wheel per provider can instead be passed with
`--alpha-wheelhouse /absolute/approved/wheels`. Supply each provider once; a
duplicate is refused. A full release wheelhouse may include Apollo and ordinary
dependency wheels, but the installer selects only the five private provider
distributions from it and installs Apollo from this checkout. Extras determine
which providers are needed: `api` needs Core; `dev-light` also needs CLI and GUI;
full `dev`/`test` also need Diana and Hebe. An omitted provider needed by a selected
extra fails against an absent local path, without an index fallback. Ordinary
dependencies still use the configured package index. The script's computed hashes
bind the install to the supplied bytes; they do not approve those bytes.

Rerunning reuses a healthy environment with the selected Python minor version
and architecture only when already installed private providers record the
supplied wheel hashes. Pip can otherwise retain a different wheel with the same
version. A mismatch, unverifiable source install, incompatible interpreter, or
broken existing path is refused and preserved; select a fresh `--venv` path.
This origin check is not a package-tampering audit. To reproduce the exact
measured resolution on a compatible platform,
keep the constraints outside Git and supply them on a fresh install:

```bash
EVIDENCE="$(mktemp -d /tmp/apollo-development-XXXXXX)"
python -m pip freeze --exclude-editable > "$EVIDENCE/dependencies.txt"
PIP_CONSTRAINT="$EVIDENCE/dependencies.txt" bash install/setup.sh \
  --python "$PYTHON" --venv "$EVIDENCE/fresh-env" --extras dev-light --verify-fast \
  --alpha-wheel "$CORE_WHEEL" --alpha-wheel "$CLI_WHEEL" --alpha-wheel "$GUI_WHEEL"
"$EVIDENCE/fresh-env/bin/python" -m pip check
```

Dependency resolution requires package-index access. The frozen constraints are
a measured environment snapshot, not a promise of cross-platform binary identity.
Retain interpreter/platform and wheel checksums alongside them. Reinstall after
changing package metadata; restart Python workers after source changes.

## Machine and import diagnostics

```bash
python scripts/doctor.py --repo "$PWD" --projects /path/to/projects --expect-apollo "$PWD"
python scripts/doctor.py --repo "$PWD" --projects /path/to/projects \
  --expect-apollo "$PWD" --json > "$EVIDENCE/doctor.json"
```

The stdlib-only diagnostic reports OS, architecture, chip, RAM, free disk,
Rosetta state, Python candidates, selected interpreter, Git revision/status,
tool versions, bounded sibling discovery, and common loopback model ports.
Python, venv, pip, Git and Apollo package origins are required; missing optional
runtimes/tools/siblings are reported without failing setup. A listening port
does not certify model identity. Restricted hardware probes report `null` rather
than invented measurements. Run outside restrictive sandboxes for full hardware
visibility. No serial numbers, UUIDs or environment values are queried.

The same command reports resolved/imported paths, distribution ownership,
version, editable source location and available VCS pin. It detects conflicting
owners and unexpected source origins. Keep raw reports local: paths and working
tree filenames are machine-specific.

Apollo now distributes only `alphaapollo`; the standalone Hebe distribution is
the unique owner of `alphahebe`. Core is a base dependency. Diana and Hebe remain
optional for inference and are installed when their integrations are selected.
CLI/GUI are separate distributions, selected by the corresponding extras.
Use a tested combination rather than mixing artifacts that happen to share a
version number. Hebe verifies Diana's exact trusted runtime: the accepted wheel
and the pinned clean source checkout are distinct installation modes. A later
documentation-only Diana delivery revision does not automatically satisfy that
source pin. Do not bypass provenance checks or add `PYTHONPATH`/`sys.path`
shortcuts. The historical local-model measurements below are not evidence for
all four repositories; current combination evidence records its own exact
artifacts, installation orders, consumer checks and remaining platform limits.

## Fast offline feedback

`python scripts/check_dev.py` runs pip consistency, scoped Ruff lint/format,
public CLI help, import/resource and fake-workflow smoke, explicit generation,
prompt/configuration/composition/cleanup contracts, development-command failure
tests, and `git diff --check`. The test selection lives in
`scripts/check_dev.py`. Any failed constituent stops the command with a nonzero
status and its command printed. It measures total wall time.

The full CPU suite covers the Diana-scored end-to-end workflows, Bio
grading configuration and the Hebe prompt sampler integration.

The default requires no model download/server, paid API, training, simulator or
GPU. Existing fake providers supply deterministic responses. This is separate
from the full CPU suite, Learning/Robotics/Bio integration suites, and real model
validation below; those requirements have not been weakened.

## Robotics CPU checks on Mac

Use the [CPU development environment](../../INSTALL.md#cpu-development-and-validation)
with the pinned VLA harness and a verified Core wheel that provides process-group
API v3. Run these checks from the Apollo checkout with the environment active.
The selected fixtures exercise owned Python processes and constructed RoboDojo
peers without a simulator, checkpoint, or remote policy service.

```bash
python -c 'from alphacore.execution import owned_process; assert owned_process.PROCESS_GROUP_API_VERSION >= 3'
python -m pytest -q -ra \
  tests/unit/common/execution/robotics/test_managed_processes.py \
  tests/unit/common/execution/robotics/test_robodojo_backend.py \
  tests/unit/common/generation/vla/test_robodojo_policy_lifecycle.py
```

The native scheduler and Managed OpenPI startup fixtures additionally require
POSIX process groups and `os.waitid` with `os.WNOWAIT`. Check the installed
interpreter. For example, Apple Silicon CPython 3.10.22 lacked `os.waitid`, while
3.13.18 exposed it. The OpenPI startup tests below use local fixtures.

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

Run `test_rdsim_launcher.py` and `test_rdsync.py` with Linux GNU tools. Record
results from Docker Desktop as Linux guest evidence. The `rd-sim` supervisor
checks also depend on Linux process behavior. The
[RoboDojo simulator guide](../../domains/robotics/robodojo-sim-env.md) covers
production launcher, simulator, and NVIDIA qualification.

## Pinned small model and server

Official documentation checked on 2026-10-29:
[Qwen's model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF),
[llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases/tag/b11960),
and [server usage](https://github.com/ggml-org/llama.cpp/tree/b11960/tools/server).
The official Qwen artifact avoids a third-party conversion. Its publisher calls
the model 0.49B parameters; the GGUF loader reports 630.17M stored tensor
parameters. These two reported counts are preserved without substituting a
different model. Quantization is Q4_K_M, file size 491,400,032 bytes.

Check disk and RAM before download. The measured 16-GiB M4 had approximately
128 GiB available before setup. This profile is not a universal minimum.
The following arm64 archive is for Apple Silicon; select the corresponding
official artifact on another architecture instead of running through Rosetta.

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

Check that port 8080 is free. If occupied, inspect its owner/model rather than
stopping it; select a different free port in both server and recipe if needed.
Start this task's server in a shell, recording its PID and logs:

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

The measured log shows `Apple M4`, MTL0 KV/compute buffers and `offloaded 25/25
layers to GPU`. Merely passing `--n-gpu-layers` is not acceleration evidence.
The server is loopback-only, has no web UI and runs offline after download.
Readiness/model-list HTTP requests are not Apollo inference acceptance.

## Real runs and installed-wheel validation

Run the [single and 20-input commands](../../../examples/basic/local_inference/README.md)
with this server active. Record `doctor.json`, `git status --short`, the source
revision, model checksum, server arguments/version/log, constraints, CLI exit
status and wall time alongside the normal results and trajectories.

Wheel validation takes explicit Core and CLI artifacts from the validated
combination manifest; verify their SHA256 values first. Model access is opt-in:

```bash
python scripts/check_wheel.py --core-wheel "$CORE_WHEEL" --cli-wheel "$CLI_WHEEL"
python scripts/check_wheel.py --live \
  --core-wheel "$CORE_WHEEL" --cli-wheel "$CLI_WHEEL" \
  --constraints "$EVIDENCE/dependencies.txt" \
  --artifact-path "$MODEL" --server-manifest "$EVIDENCE/server.json"
```

For the current opt-in profile, define `MODEL` and create the retained server
manifest using the [tasks 07–11 guide](mac-local-profiles.md). The original
single-slot startup above remains sufficient for the original short smoke;
the measured profile guide provides the fixed four-slot benchmark startup.

It builds with the existing setuptools configuration, records filename/SHA-256
and source revision/dirty state, creates a disposable venv outside Git checkouts,
installs the wheel's `api` extra, and runs `pip check`, CLI help, public imports,
packaged config/prompt reads, and the existing fake provider. It copies only the
standalone smoke script and YAML into that directory. Python `-I` excludes cwd,
user site and inherited Python path overrides; every checked public import must
resolve beneath the new venv's site-packages and belong to the Apollo
distribution. `--live` then uses the same public `run_workflow` path with the
production adapter and records real text plus normal trajectories separately.
No repository Python code is imported by either installed-wheel smoke.

The command prints the retained temporary directory. Inspect
`wheel-manifest.json`, `offline/package-report.json`, `live/package-report.json`
and `live/run/trajectories.jsonl`. A failed stage leaves evidence with
`checks_passed: false`. Model weights, environments, logs and wheels stay out of
Git. When finished, stop only this shell's task-owned process:

```bash
kill "$SERVER_PID"
wait "$SERVER_PID" || true
trap - EXIT
```

## Measured validation profile

Initial implementation validation on 2026-10-29 used macOS 26.5.2, native arm64,
Apple M4, 16 GiB RAM, Python 3.14.6, and llama.cpp build 11960 / commit
`8642541b2` (`0.8.0-dev`). The implementation baseline was Apollo `b7d7644a`;
execution manifests retain the exact candidate and dirty state. The PR records
final-candidate timings and wheel checksum.

- Existing focused contracts: 209 passed before new command tests were added.
- Complete fast command: 223 tests plus lint/format, CLI, resources, fake workflow
  and dependency checks passed in 2.72 seconds. A fresh disposable development
  environment reproduced the same checks in 4.12 seconds. Failure propagation
  was tested with a child command exiting 7; optional-executable absence,
  ambiguous/shadowed imports and non-destructive installer refusal are covered.
- Real single: `2 + 3` produced `5`, completed normally, finish reason `stop`.
- Real batch: 20/20 completed with nonempty responses and trajectories; 18/20
  exact text matches. `4` was incorrectly classified as `odd`; `rose` as `animal`.
  There were no formatting-only failures, truncations, or transport/runner errors.
  The initial batch took 1.27 seconds wall time, after model loading.
- Warm restart readiness took 0.27 seconds; the server log records model loaded
  at 0.25 seconds. Initial cold-process startup was approximately 4.69 seconds.
  These include different cache states and are not a throughput benchmark.
- The backend warns about a control-looking `</s>` token and overrides its type.
  This did not prevent normal responses. No generation-adapter compatibility
  change was required.
- The clean installed wheel completed both the fake smoke and a real local
  request returning `5`; the real workflow took 0.36 seconds, excluding server
  startup. All checked imports came from its separate site-packages, with
  `editable: false`. Exact wheel identity is recorded by `check_wheel.py`.
- Whole-repository Ruff lint passed. Whole-repository formatting found four
  unchanged baseline files: `alphaapollo/domains/robotics/runtime/backends/robodojo/capture.py`,
  `tests/unit/common/execution/robotics/test_robodojo_capture.py`,
  `tests/unit/common/execution/robotics/test_robodojo_worker.py`, and
  `tests/integration/workflows/test_robodojo_evaluation.py`. They remain outside this change;
  the scoped fast format check passes. Compilation passed. No schema changed.

Full CPU (Bio/harness/Node), Learning, robotics simulators, training, cross-device
performance, and Diana/Hebe/Core interoperability are not certified by this
lightweight profile. Tiny-model quality is visibly limited; this validates the
execution and packaging foundation, not research-task quality.

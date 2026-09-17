# RoboMME simulator and MME policy setup

## Simulator: shared harness container manager

RoboMME simulator installation is now part of the same manager as LIBERO,
LIBERO-Pro, CALVIN and RoboCasa365. The old simulator uv environment and worker
dependency overlay are retired. Existing operator environments are left intact.

```bash
export ROBOTICS_ROOT=/your/data/tmp/robotics
bash requirements/install.sh robotics --env robomme \
  --engine podman --root "$ROBOTICS_ROOT"
python -m alphaapollo.common.execution.robotics.containers run \
  --env robomme --engine podman --root "$ROBOTICS_ROOT" \
  --gpu "$SIMULATOR_GPU" --port 8766 \
  --artifacts "$ROBOTICS_ROOT/runs/robomme-001/artifacts"
```

The manager reuses the pinned harness Dockerfile with a thin compatibility
layer retaining AlphaApollo's existing RoboMME source revision and Python
compatibility. It is not an unchanged upstream image. Source resolution inside
the container uses `/opt/alphaapollo/sources`; simulator source checkouts on the
host are not mounted over the image.

Use a fresh simulator worker for every evaluation run. Multiple episodes within
a run use reset; final close permanently closes that worker's backend. A still
reachable HTTP port after close does not make the worker reusable. The
evaluator uses the base URL, for example `http://127.0.0.1:8766`, with remote
protocol version 2; the transport appends `/call`.

For an explicit real reset and one action, with no policy loaded:

```bash
mkdir -p "$ROBOTICS_ROOT/verify"
python -m alphaapollo.common.execution.robotics.containers exec \
  --env robomme --engine podman --root "$ROBOTICS_ROOT" --gpu "$SIMULATOR_GPU" -- \
  env CUDA_VISIBLE_DEVICES=0 SAPIEN_RENDER_DEVICE=cuda:0 \
  python /opt/alphaapollo/requirements/robotics-robomme/verify.py \
    --source /opt/alphaapollo/sources/robomme_benchmark \
    --output "$ROBOTICS_ROOT/verify/robomme.json"
```

The engine must expose only the selected physical GPU; `cuda:0` names the sole
container-visible device. Confirm this restriction with the selected engine
before a real GPU run. The explicit renderer setting also makes the standalone
verifier GPU choice unambiguous; its default without this setting is CPU.
The output must be new. The verifier checks the source pin, Python compatibility,
official dependency versions and ManiSkill Git provenance (VCS metadata, or
exact clean Git HEAD plus import origin for an image-local editable checkout);
it records real
history lengths and RGB/state fingerprints and rejects empty/uniform rendered
images. Rendering and asset failures remain failures. A passing dependency
check or a generated command is not a real reset/step result.

See [container prerequisites and storage](../../docs/environments/robotics.md).
No readiness check establishes a formal score or policy quality.

## MME policy: separate frozen environment

The policy keeps its official Python environment and is not installed in the
simulator image. Initialize the unchanged pinned source:

```bash
git submodule update --init third_party/robomme_policy_learning
export POLICY_ENV=/your/data/tmp/mme-policy
export POLICY_CACHE=/your/data/tmp/mme-cache
export UV_CACHE_DIR="$POLICY_CACHE/uv"
export TMPDIR="$POLICY_CACHE/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$POLICY_CACHE/runtime"
export CUDA_CACHE_PATH="$POLICY_CACHE/cuda"
export TORCH_HOME="$POLICY_CACHE/torch"
export JAX_COMPILATION_CACHE_DIR="$POLICY_CACHE/jax"
export PYTHONPYCACHEPREFIX="$POLICY_CACHE/pycache"
export OPENPI_DATA_HOME="$POLICY_CACHE/openpi"
export HF_HOME="$POLICY_CACHE/huggingface"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$TORCH_HOME" \
  "$JAX_COMPILATION_CACHE_DIR" "$PYTHONPYCACHEPREFIX" "$OPENPI_DATA_HOME" "$HF_HOME"
bash requirements/install.sh robotics --env robomme --component policy \
  --venv "$POLICY_ENV" --python python3.11
```

Linux x86_64, Python 3.11, Git and `uv` are required. The installer uses the
official policy `uv.lock` at `ecf086c3be7c2223167d9bb2f6ef1f0a6e24353b` with
`--frozen`, including dev dependencies because the pinned runtime imports
`pytest`. It verifies the clean source tree, rejects unsafe/unowned environment
paths, runs `uv pip check` and records policy dependency verification. A custom
`--source` must be the same clean Git revision. `--skip-verify` skips only the
final verifier; it does not skip source or dependency checks. No checkpoint or
training dataset is downloaded.

`--root` and `--engine` belong to simulator containers and are rejected for
policy installs. `--venv`, `--source` and `--skip-verify` remain supported for
the policy component. The installer does not start GPU jobs.

Run the MME service with the policy Python, AlphaApollo on its module path, an
explicit authorized GPU and verified official assets as described in
[RoboMME evaluation](../../docs/environments/robotics-robomme.md). Keep model
weights, tokenizer, runtime caches and receipts in operator-owned storage.
The policy verifier checks dependencies only: it does not load weights or
claim that policy inference passed.

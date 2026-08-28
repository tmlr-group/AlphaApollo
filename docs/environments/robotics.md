# Robotics environment installation

AlphaApollo installs each domain through `requirements/install.sh`, while the
domain directory owns its manifest, lockfile, and verification. Robotics is the
first implementation of that contract.

This document covers environment installation and validation only. Running the
canonical Direct and Agentic evaluation flows is a separate integration step.

## Supported target

```text
Operating system: Ubuntu 22.04, Linux x86_64
Python:           3.11
Domain:           robotics
Environment:      libero
Virtual env:      .venv-robotics
```

The supported command is:

```bash
bash requirements/install.sh robotics --env libero
```

`--env` selects a simulator/runtime compatibility target. It does not select or
download a dataset. `robocasa` and `all` fail explicitly until their Python,
robosuite, MuJoCo, and rendering stacks have independent compatibility evidence.

## System prerequisites

Install Git, Python 3.11, [uv](https://docs.astral.sh/uv/), a compiler toolchain,
FFmpeg, and the native libraries required by the selected MuJoCo rendering
backend before running the repository installer. These packages are
administrator-owned; the installer never invokes `sudo`.

For an Ubuntu OSMesa host, the CI profile uses:

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential \
  ffmpeg \
  libgl1-mesa-dev \
  libglew-dev \
  libglfw3-dev \
  libosmesa6-dev \
  patchelf
```

The installation itself does not require an NVIDIA GPU. A host using NVIDIA
EGL can set `MUJOCO_GL=egl` and `PYOPENGL_PLATFORM=egl` for verification.

## Clean installation

From the AlphaApollo repository root:

```bash
bash requirements/install.sh robotics --env libero
```

The installer performs the following bounded operations:

```text
validate domain and --env before side effects
        │
initialize pinned third_party/libero and third_party/openpi sources
        │
verify source revisions, sentinel files, and clean worktrees
        │
sync requirements/robotics/uv.lock into .venv-robotics
        │
write .venv-robotics/libero/config.yaml
        │
register the pinned LIBERO source in the venv's site-packages
        │
run uv dependency checks
        │
verify package origins and one LIBERO reset/observe/step
```

The OpenPI submodule is initialized only because its lightweight client is a
local pinned dependency. The installer does not initialize OpenPI's nested
training/evaluator submodules and does not create `third_party/openpi/.venv`.
The pinned LIBERO release has a nested source tree that its package metadata
does not expose, so the installer writes one environment-local `.pth` file. The
verifier requires that file to contain only this checkout's pinned LIBERO path.

Use a different environment path or Python executable when needed:

```bash
bash requirements/install.sh robotics --env libero \
  --venv /absolute/path/to/robotics-venv \
  --python /absolute/path/to/python3.11
```

An existing directory without AlphaApollo's environment marker is never
overwritten. Re-running against an environment created for the same repository
and target is idempotent. `--skip-verify` skips dependency and simulator checks;
it is intended only for diagnosing a host that cannot render yet.

## Activate and re-verify

The LIBERO configuration is stored inside the selected virtual environment, not
under `~/.libero`. Set its location before importing LIBERO:

```bash
source .venv-robotics/bin/activate
export LIBERO_CONFIG_PATH="$PWD/.venv-robotics/libero"
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export MPLBACKEND=Agg

python -I requirements/robotics/verify.py
```

On an NVIDIA EGL host, replace the two `osmesa` values with `egl`.

The verification refuses:

- Python or compatibility-defining package version drift;
- a GPU-enabled Torch build in the evaluator environment;
- LIBERO, AlphaApollo, or OpenPI client imports from foreign sources;
- changed or incorrectly pinned submodule checkouts;
- a home-directory or foreign LIBERO configuration;
- a simulator that cannot reset, publish an observation, execute one action,
  and close cleanly.

## Separate data and server setup

Environment installation does not download or prepare any of the following:

```text
LIBERO demonstration datasets
RoboCasa assets
OpenPI checkpoints
model or dataset caches
```

The real OpenPI server continues to use its independent upstream environment:

```bash
./examples/robotics/services/setup_openpi_server.sh
```

That command resolves `third_party/openpi/uv.lock` into
`third_party/openpi/.venv`. JAX, CUDA, checkpoint loading, and real policy
inference do not enter `.venv-robotics` or `requirements/robotics/uv.lock`.

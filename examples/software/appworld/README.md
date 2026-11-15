# AppWorld

AlphaApollo runs AppWorld in an isolated Python environment so its dependencies
and mutable REPL/database state remain outside the AlphaApollo process. This
adapter is tested against the upstream `0.2.0.dev0` development version and
records the version reported by the actual sidecar; it rejects an untested
version rather than publishing misleading provenance. AppWorld is never
imported by the AlphaApollo process.

The live integration was verified with upstream commit
[`42b5bcf3cd334fee33f0c37c02070a9f5807add5`](https://github.com/StonyBrookNLP/appworld/commit/42b5bcf3cd334fee33f0c37c02070a9f5807add5)
and official data version `0.2.0`. Pin that checkout, including its Git LFS
bundles, when reproducing the setup. The runtime version check does not pin an
upstream Git revision. Data version `0.1.0` is incompatible with this checkout.

Create the sidecar environment and install the official data outside this
repository. The pinned AppWorld source relies on the Pydantic schema and
FastAPI parameter APIs available in the versions below. Use these dependency
pins for the reproduced Mac sidecar. They apply only to its isolated virtual
environment.

```bash
python3.12 -m venv /absolute/path/appworld-venv
# Use the pinned upstream checkout above, with its Git LFS bundles fetched.
/absolute/path/appworld-venv/bin/pip install /absolute/path/appworld-source \
  'pydantic==2.12.5' 'fastapi==0.128.0' 'starlette==0.50.0'
/absolute/path/appworld-venv/bin/appworld install
/absolute/path/appworld-venv/bin/appworld download data \
  --version 0.2.0 --root /absolute/path/appworld-root
/absolute/path/appworld-venv/bin/appworld verify tests \
  --root /absolute/path/appworld-root
/absolute/path/appworld-venv/bin/appworld verify tasks \
  --root /absolute/path/appworld-root
```

Pass `--root` explicitly: these CLI commands default to the current directory
and override `APPWORLD_ROOT`. The data download replaces any existing `data`
directory under the selected root; use a fresh root for a new data version.

When HTTP proxies are configured, exclude the sidecar's loopback address before
running a workflow or the live integration tests:

```bash
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="127.0.0.1,localhost${no_proxy:+,$no_proxy}"
```

Prepare public AlphaApollo datasets and their checksum manifest:

```bash
python -m examples.software.appworld.prepare_manifests \
  --python-executable /absolute/path/appworld-venv/bin/python \
  --root /absolute/path/appworld-root \
  --output runs/appworld-data
```

The output contains only task IDs, public instructions, split names, and
provenance. Do not commit downloaded AppWorld data, decrypted bundles, task
state, or experiment outputs.

`environment.type: appworld` starts one official loopback-only environment
server per episode. Each episode has its own process and a unique experiment
directory, so independent episodes may run concurrently. Reusing a task ID,
session ID, or seed does not reuse an earlier episode's output directory.
Initialization and terminal metadata expose `appworld_experiment_name` to locate
the official outputs under `<root>/experiments/outputs/<experiment_name>`.

## Native runtime step budget

Set the runtime and environment limits explicitly. Include this fragment
alongside the runtime's model and generation backend configuration:

```yaml
environment:
  type: appworld
  options:
    root: /absolute/path/appworld-root
    python_executable: /absolute/path/appworld-venv/bin/python
    experiment_prefix: appworld
    max_steps: 40
runtimes:
  solver:
    type: alphaapollo
    options:
      max_turns: 40
```

Workflow composition requires every referenced native runtime's `max_turns`
to be at least the environment's `max_steps`. A smaller limit fails before
resources are created, with both configuration paths and values in the error.
Defaults remain `max_turns: 6` and `max_steps: 40`; neither silently overrides
the other. A runtime limit above 40 is also valid: the environment ends and
evaluates the episode at its own step limit.

Callers constructing a runtime and environment directly must align these
budgets themselves. Cancellation and runtime errors release the sidecar without
inventing an official failure score.

## Optional live integration check

With an existing installation and data, run:

```bash
APOLLO_APPWORLD_TEST_ROOT=/absolute/path/appworld-root \
APOLLO_APPWORLD_TEST_PYTHON=/absolute/path/appworld-venv/bin/python \
  python -m pytest -q tests/unit/common/environment/test_appworld_live.py
```

This checks two official train/dev tasks, cross-turn REPL state, completion,
official scoring, overlapping episodes with repeated session IDs, and cleanup
after normal completion or failed initialization. It uses scripted public actions,
not a model or reference solution, so passing checks certify the integration, not task-solving
accuracy. Mutable experiment outputs live in fresh test directories; existing
data is reused without downloading or overwriting another experiment.

## Optimization ownership

GEPA/ComBEE methods already belong to AlphaHebe and do not require AppWorld.
[AlphaHebe PR #25](https://github.com/tmlr-group/AlphaHebe/pull/25)
clarifies their method ownership and configuration; it does not implement an
AppWorld experiment. The old Apollo-dependent optimization runner is no longer
exposed here. Its sources remain available at commit
`7cbf3a097bc130300b68c50bb8133903e85e509f`.

AppWorld optimization integration is deferred, not an acceptance prerequisite
for the methods. Apollo retains the Environment, workflow composition and public
dataset preparation. Its integration acceptance does not imply completion of
the optimization experiment in issue #423.

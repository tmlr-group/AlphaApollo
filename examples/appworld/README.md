# AppWorld

AlphaApollo runs AppWorld in an isolated Python environment so its dependencies
and mutable REPL/database state remain outside the AlphaApollo process. This
adapter is tested against the upstream `0.2.0.dev0` development version and
records the version reported by the actual sidecar; it rejects an untested
version rather than publishing misleading provenance. AppWorld is never
imported by the AlphaApollo process.

Create the sidecar environment and install the official data outside this
repository:

```bash
python3.12 -m venv /absolute/path/appworld-venv
# Use the upstream 0.2 development checkout tested with this adapter.
# Install that checkout into the isolated environment (not Apollo's environment).
/absolute/path/appworld-venv/bin/pip install /absolute/path/appworld-source
APPWORLD_ROOT=/absolute/path/appworld-root \
  /absolute/path/appworld-venv/bin/appworld install
APPWORLD_ROOT=/absolute/path/appworld-root \
  /absolute/path/appworld-venv/bin/appworld download data
APPWORLD_ROOT=/absolute/path/appworld-root \
  /absolute/path/appworld-venv/bin/appworld verify tests
APPWORLD_ROOT=/absolute/path/appworld-root \
  /absolute/path/appworld-venv/bin/appworld verify tasks
```

Prepare public AlphaApollo datasets and their checksum manifest:

```bash
python -m examples.appworld.prepare_manifests \
  --python-executable /absolute/path/appworld-venv/bin/python \
  --root /absolute/path/appworld-root \
  --output runs/appworld-data
```

The output contains only task IDs, public instructions, split names, and
provenance. Do not commit downloaded AppWorld data, decrypted bundles, task
state, or experiment outputs.

`environment.type: appworld` starts one official loopback-only environment
server per episode. The isolation is intentional: AppWorld owns mutable global
database and Python-REPL state, so AlphaApollo keeps episode concurrency at one.

## Optional live integration check

With an existing installation and data, run:

```bash
APOLLO_APPWORLD_TEST_ROOT=/absolute/path/appworld-root \
APOLLO_APPWORLD_TEST_PYTHON=/absolute/path/appworld-venv/bin/python \
  python -m pytest -q tests/common/environment/test_appworld_live.py
```

This checks two official train/dev tasks, cross-turn REPL state, completion,
official scoring, and cleanup. It uses scripted public actions, not a model or
reference solution, so passing checks certify the integration, not task-solving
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

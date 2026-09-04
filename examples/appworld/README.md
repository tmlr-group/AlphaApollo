# AppWorld

AlphaApollo runs AppWorld in an isolated Python environment because the supported
AppWorld release and AlphaApollo require incompatible Pydantic majors. AppWorld
is never imported by the AlphaApollo process.

Create the sidecar environment and install the official data outside this
repository:

```bash
python3.12 -m venv /absolute/path/appworld-venv
/absolute/path/appworld-venv/bin/pip install 'appworld==0.1.3.post1'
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

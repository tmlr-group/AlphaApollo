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

## Issue #423 matched experiment

After both verification commands pass, generate the frozen eight-arm protocol:

```bash
python -m examples.appworld.gepa_combee_protocol \
  --root /absolute/protocol \
  --data-dir /absolute/prepared-data \
  --appworld-root /absolute/appworld-root \
  --python-executable /absolute/appworld-venv/bin/python
```

Run one matched seed serially and then generate the machine-readable results and report:

```bash
python -m examples.appworld.run_protocol /absolute/protocol/run-sequence.tsv --seed 0
python -m examples.appworld.analyze_results /absolute/protocol/run-sequence.tsv \
  --output /absolute/protocol/report
```

The runner resumes only from persisted boundaries and returns exit code 75 for a detected
subscription quota pause. AppWorld rollout/evaluation stays serial; only the six independent
ComBEE Map calls in one proposal may run concurrently. No API key or local GPU is required.

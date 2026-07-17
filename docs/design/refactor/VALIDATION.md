# Architecture Foundation Validation

## Current implementation evidence

The minimum data foundation was validated at implementation head `98627b9`.

### Local CPU

```text
Python 3.13.13

python -m pytest -q
46 passed in 0.32s

python -m alphaapollo.schema.export
python -m compileall -q alphaapollo tests
git diff --check
```

Coverage includes:

- historical Schema JSON compatibility and additive event fields;
- seven semantic JSON Schema drift snapshots;
- ArtifactStore hashing, relative references, tamper/missing/path checks;
- JSONL append, replay order, duplicate/sequence/version checks;
- incomplete-tail repair and append-error resynchronization;
- neutral trajectory filtering and explicit auditable redaction;
- blob reference round trips;
- Environment and Generation contracts;
- Schema/Common dependency and optional-runtime import guards.

### A800 CPU / Python 3.10

The identical implementation was validated without reserving or touching a
GPU:

```text
Python 3.10.20
Pydantic 2.13.4

python -m pytest -q
46 passed in 0.46s

python -m alphaapollo.schema.export
python -m compileall -q alphaapollo tests
python -m pip wheel --no-deps --no-build-isolation .

alphaapollo-3.1.0.dev0-py3-none-any.whl (23 entries)
```

The wheel check confirmed the Schema, ArtifactStore, and TrajectoryStore are
packaged and no Reasoning, Learning, or Evolving implementation is accidentally
included. Temporary files/caches were removed and the server worktree remained
clean. The A800 run initially exposed a filesystem timestamp assumption in one
test; the test now reattaches a store for external-file changes, matching the
documented single-writer contract, and passed on both systems.

## Claude Code reviews

### Clean-branch pruning and RFC

Claude reviewed the retained tree, packaging, Issue #100 traceability,
ownership/Common/registry boundaries, v2 DataProto separation, and migration
workflow. The final pruning/RFC reviews reported no blocker, high, or medium
finding and marked the branch `READY` for human review.

### Schema and three-plane data foundation

The first implementation review found durability/compatibility issues:

- append-error and incomplete-tail recovery;
- absolute artifact locations;
- additive TrajectoryEvent compatibility and schema-major handling;
- historical events without provenance;
- over-broad silent ground-truth stripping;
- Common deriving Learning eligibility/contamination policy;
- verifier semantic policy in Schema;
- raw-text snapshot drift and digest canonicalization;
- repeated JSONL parsing and current-tree drift.

All findings were addressed. The focused re-review verified the fixes and
reported no blocker or high finding, then marked the implementation `READY`.
The remaining concurrency note is explicit: the local JSONL store is
single-writer. Multi-process locking or a database backend requires a separate
owner-reviewed implementation.

## Pending human evidence

- Weikai and Chentao Architecture review;
- Reasoning review of Candidate/Verification/Solution records and event use;
- Learning review of neutral export and the event-to-DataProto adapter boundary;
- Tool/Sandbox owners' review of ArtifactRef and future execution integration.

No GPU validation is required for this foundation because it contains no GPU
runtime. Learning owners add GPU evidence with rollout/trainer migrations.

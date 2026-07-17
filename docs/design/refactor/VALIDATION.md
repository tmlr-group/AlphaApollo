# Architecture Foundation Validation

## Current implementation evidence

The original minimum data foundation was validated at `98627b9`. The inference
capture/DataProto bridge evidence below reflects the current implementation
series and supersedes the older test counts.

### Local CPU

```text
Python 3.13.13

python -m pytest -q
59 passed, 1 skipped in 0.38s

python -m alphaapollo.schema.export
python -m compileall -q alphaapollo tests
git diff --check
```

Coverage includes:

- historical Schema JSON compatibility and additive event fields;
- eight semantic JSON Schema drift snapshots;
- ArtifactStore hashing, relative references, tamper/missing/path checks;
- JSONL append, replay order, duplicate/sequence/version checks;
- incomplete-tail repair and append-error resynchronization;
- neutral trajectory filtering and explicit auditable redaction;
- blob reference round trips;
- Environment and Generation contracts;
- safe input/output inference capture, object-array and manifest round trips;
- required v2 tensor completeness and explicit B-to-B*n row mapping;
- failure-path retention of the pre-mutation input manifest;
- save policy, raw allowlist, secret rejection, and typed generation records;
- Schema/Common dependency and optional-runtime import guards.

### A800 CPU / Python 3.10

The identical implementation was validated without reserving or touching a
GPU:

```text
Python 3.10.20
Pydantic 2.13.4

python -m pytest -q
59 passed, 1 skipped in 0.87s

python -m alphaapollo.schema.export
python -m compileall -q alphaapollo tests
python -m pip wheel --no-deps --no-build-isolation .
alphaapollo-3.1.0.dev0-py3-none-any.whl (28 entries)

CUDA_VISIBLE_DEVICES="" ... torch CPU int64+bfloat16 capture/restore
torch CPU int64+bfloat16 round-trip OK; CUDA initialized: False
```

The torch check used an existing environment, reserved no GPU, forced devices
off, and removed its scratch directory. The optional torch pytest is skipped in
the light CPU environment; the same path was executed directly with torch 2.10
and preserved both int64 and bfloat16 exactly.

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

### Inference capture and DataProto bridge

Claude's implementation review initially returned NOT READY with three HIGH
findings: a failed rollout could orphan its input manifest, B-to-B*n had no
durable row mapping, and list-valued object arrays could restore with the wrong
shape. The implementation now persists the input manifest before rollout,
raises `RolloutExecutionError` carrying that reference on failure, requires an
explicit output-to-input mapping when batch sizes differ, and reconstructs
object arrays against the declared manifest shape. Regression tests cover all
three cases.

A focused automated re-review was requested after the fixes, but Claude Code
reported its session limit before reviewing. This is recorded honestly rather
than treating the earlier NOT READY as a final approval. Human Learning and
Architecture review remains blocking.

## Pending human evidence

- Weikai and Chentao Architecture review;
- Reasoning review of Candidate/Verification/Solution records and event use;
- Learning review of inference capture, vLLM row mapping/raw normalization, and
  the capture-record-to-DataProto adapter boundary;
- Tool/Sandbox owners' review of ArtifactRef and future execution integration.

No GPU was reserved because this branch contains no concrete GPU rollout
runtime. Learning owners add vLLM/SGLang and GPU evidence with their migration.

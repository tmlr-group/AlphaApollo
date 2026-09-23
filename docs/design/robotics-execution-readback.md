# Robotics execution evidence and accounting

The existing schema-v5 Episode evidence gains an optional execution extension
version 2. Version 1 and absent extensions retain the same result/cache semantics.
`common/execution/robotics/evidence.py` owns a context-local journal collected by
existing Environment and controller snapshots; it creates no separate log/store.
The immutable context is explicitly captured across inference and LIBERO worker
threads. Snapshots are detached from later completion of timed-out workers.

`reasoning/robotics/accounting.py` validates occurrence identity, parent chains,
action ranges and optional service receipts independently of the controller
verdict. The evaluation report consumes the actual persisted Episode bytes.
Reports keep the historical `rounds` and `solver_tool_calls` interpretation.

Counts distinguish handler entry, provider dispatch, policy/client invocation,
service-reported completed inference, local backend entry and confirmed native
steps. Missing model receipts mean unavailable, never zero. A completed OpenPI
server policy receipt includes its input/output transforms; SAM3 reports its
model-forward boundary. Receipts are service reports, not model attestation.
Durations use local monotonic clocks; reported remote times are not subtracted
from local timestamps. Malformed optional accounting rejects statistics only.

The scope is the final persisted retry. Earlier retries and current-run model
cost remain unavailable; a cache hit refers to historical execution. Direct has
no tool request. Built-in handlers are instrumented; third-party overrides have
partial coverage. A pre-handler refusal is not a handler entry. A policy return
followed by decode failure retains the returned client occurrence.

Reviewed actions retain their generating inference plus proposal ID and the
consuming request ancestry. LIBERO recorder start metadata carries the same
execution ID, rollout, retry, seed and profile identity. Other recorder backends
remain an integration boundary for the recorder/exporter owner.

Tests use constructed backends/providers through production invocation and
persistence. Real simulator, remote checkpoint and GPU validation are separate.
Action capability activation depends on #573 and authoritative native facts;
this change does not infer native semantics from benchmark names.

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

## Offline report and viewer handoff

New evaluations persist `episode_plan.json` before the first reset. The existing
RunManifest binds its complete Episode specifications and schedule. Report
coverage therefore includes whole missing tasks, invalid/rejected evidence and
unplanned or duplicate record files. `workflows.records.read_episode`
(exposed from `workflows.robotics`) is the shared validated readback contract for
the report and viewer exporter. It checks the Episode semantics, exact evidence
digest and RunRecord projection; it never resolves legacy absolute paths.

Run:

```bash
python -m alphaapollo.workflows.report RUN_DIRECTORY --output REPORT_DIRECTORY
```

The existing `workflows.report` module owns the command-line entry point,
`build_report_from_directory`, and the shared `format_report_markdown` renderer.
`records.read_robotics_episode_plan` lives beside `read_episode` so exporters can
validate stored files without importing report rendering. `load_run_record` and
`read_episode` share one reader: each result and evidence file is read once,
the original evidence bytes supply both the digest and decoded value, and its
validated projection is reused for the RunRecord consistency check. Resume keeps
strict path matching and maps rejections to cache misses. Episode readback
explicitly enables relocation and returns rejection details.

The unmerged `workflows.robotics_report`, `_robotics.report`, and
`_robotics.readback` modules are removed. Use the existing `records` and `report`
modules above; the `workflows.robotics` Episode readback exports remain supported.

Optional `--artifact-root ARTIFACT_DIRECTORY` verifies content-addressed references
in a relocated ArtifactStore. The command neither starts model/simulator resources
nor constructs a memory session. Inputs are read-only. A report with no validated
valid Episode exits 1 and renders an unavailable rate; malformed/missing plans
exit 2. A zero-success run with valid failures remains a defined zero success rate.
Partial coverage remains explicit and existing formal-scope rejection is retained.

Memory diagnostics are interpreted in `memory.episode` beside their writer,
using the existing `memory._journal.read_journal_records`. A torn final UTF-8
append retains complete records; malformed complete records reject journal diagnostics. No recovery or
settlement occurs. Successful writes must join existing intent/commit records;
returned context is not a retrieval hit, staging is not learning, and an
unconfirmed write is not zero writes. Memory-off reports do not read the journal.

Compatibility: new schedule identity includes `episode_specs_sha256`, deliberately
preventing reuse under an older incomplete plan identity. Old schema-v5 Episode
records remain readable by the existing semantic validator. Invalid, non-finite,
or negative recorded wall durations are rejected by the shared reader; cache
callers receive a miss and reports retain an `invalid_duration` rejection. Old runs with
no saved plan cannot supply authoritative complete offline coverage: the offline
command refuses reconstruction instead of inferring a plan from files present.
Frozen/adaptive protocols remain unsupported, and formal memory remains refused.

`tests/workflows/test_robotics_report.py::_run` generates the shared two
rollout fixture through the real evaluator and persistence code with a constructed
backend. Exporter tests can reuse it with
`read_robotics_episode_plan`/`read_episode`; it includes no model-quality claim. Multi-stage causal linkage is generated by the existing
Workflow regression in `tests/workflows/test_robotics_workflow.py`.

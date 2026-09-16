# Apollo Math information flow

This document records the current implemented path from a Math benchmark task
to an Agent, tools, Verifier feedback, and a retained multi-round result. It
describes current code rather than a proposed architecture. Benchmark-specific
examples use ALE-Bench; HorizonMath and the other Math packages enter through
the same Workflow contracts.

## End-to-end path

1. **Task loading.** A benchmark loader converts official public data into an
   immutable `WorkflowInput`. For ALE-Bench this is
   `examples/math/ale_bench/problem.py::load_catalog`; the statement becomes
   `problem`, while task identity, score direction, provenance hashes, public
   examples, and public assets become `metadata`. Private seeds and judge data
   are deliberately absent.
2. **Selection and configuration.** A task-owned entry point selects exactly
   one input before a solver is created. ALE-Bench uses
   `examples/math/ale_bench/main.py` for one-shot runs and
   `run_iterative.py` for bounded public-feedback runs. Both feed a strict
   `RunConfig` parsed by `alphaapollo/workflows/config.py`; neither launches a
   hidden benchmark-owned model loop.
3. **Registration and resource composition.** `examples/math/registry.py`
   registers `math.ale_bench`. `alphaapollo/workflows/resources.py::compose_resources`
   resolves configured Runtime and Verifier instances, applies tool grants,
   validates the tool/runtime/environment combination, and builds the native
   `Workflow`.
4. **Agent input.** `WorkflowExecutor._agent_task` renders the configured step
   or role template using the public `problem`, `metadata`, previous
   `candidate`, and `feedback`. It creates an `AgentTask` with stable input,
   branch, round, role, and routing metadata. If Workflow memory is configured,
   `WorkflowMemorySession.render_context` appends only adapter-selected,
   source-attributed prior evidence and branch scratchpad state.
5. **Tool discovery and invocation.** Tool IDs declared by a role or Runtime
   are resolved through the canonical catalog in
   `resources.py::_runtime_tool_schemas`. Native runtimes receive the schemas
   directly. Supported external runtimes receive the same grants through the
   AlphaApollo MCP bridge created by `_external_session_options`; returned tool
   observations remain in the Agent runtime's turn record and can influence its
   candidate. Tool availability does not come from benchmark metadata.
6. **Candidate submission.** At a Verifier step,
   `WorkflowExecutor._verification_request` binds the latest Agent text and its
   `candidate_ref` to the original problem and provenance metadata in a
   `VerificationRequest`. The benchmark Verifier—not the Agent—owns scoring.
7. **Authoritative feedback.** The Verifier returns `VerificationResult` with a
   verdict, feedback, normalized score, official metrics, provenance, and trust
   fields. `_record_and_advance` appends that result to ordered branch history;
   transition conditions select the next configured step. A later Agent step
   receives `{feedback}` only because the Workflow explicitly includes it.
8. **History, incumbent, and output.** Every step is retained in
   `WorkflowResult.steps` with branch and iteration coordinates. Optional
   Workflow memory observes outputs after they are recorded. Final selection is
   performed by the configured Workflow ensemble policy, and persisted results
   include trajectory references rather than silently replacing history.
   Independently, the native runner atomically writes each completed step and
   its producing Agent trajectory before the next step begins. These
   `workflow-step-NNNNNN.json` checkpoints survive evaluator failure; canonical
   result and trajectory aggregates are written only after completion. A
   non-empty output directory is rejected unless a Workflow-memory run is
   explicitly resuming.

## ALE-Bench verification routing

`math.ale_bench` is the canonical registry name. Its internal factory in
`examples/math/ale_bench/unified_verifier.py` has two explicit modes:

- `official` (the default) builds one `AleBenchVerifier`. It routes public and
  final-only private evaluation through the official ALE-Bench session while
  preserving the task's minimize/maximize semantics. The reported common score
  is always higher-is-better, but the official absolute score and direction are
  retained.
- `iterative` builds `AleBenchFeedbackVerifier`, which owns separate public and
  private official Verifiers. Public results may drive bounded revisions; only
  the retained public champion can receive one private-final evaluation.

The legacy `math.ale_bench_feedback` name remains a strict compatibility alias
for iterative mode. Batch and reactive task mechanics are not reimplemented in
Apollo: the official ALE-Bench toolkit routes them internally. Apollo owns the
common task, lifecycle, provenance, feedback, and result contracts.

In the iterative recipe, `solution.cpp` is the cross-round candidate carrier.
The feedback Verifier binds the returned source to that file, snapshots each
version, writes public-only `last_evaluation.json`, and retains each new champion
separately without overwriting a later invalid, tied, or regressing experiment.
The Agent sees the latest source, champion, snapshots, and feedback and decides
whether to continue or roll back. At `finish`, the Verifier selects the retained
champion's producing `AgentResult.task_id`; `WorkflowExecutor` resolves that
reference only from the current branch history and constructs a candidate-bound
final request before the optional private call. This is the current incumbent
transmission mechanism; generic Workflow memory is not enabled by the recipe.

The ALE iterative recipe enables the generic external Runtime's opt-in
`reuse_session` together with `reuse_workspace`. Codex then persists the first
thread and uses `codex exec resume` for later Agent steps on the same Workflow
branch; other branches remain isolated. Every revision still repeats the
official problem and public metadata so its durable step record is independently
understandable. Providers without verified continuation support are rejected.

## Tool boundary and current gaps

The common path already supports tool grants through `RoleConfig.tools` or a
Runtime's `tools` option. The shared catalog currently exposes Python and the
integrated Math tools through runtime-specific validated paths, including CGAL,
MATLAB, SageMath, and Regina support.

The current ALE-Bench recipes intentionally declare no professional Math tool:
the coding Agent uses its workspace to edit C++ and the official judge supplies
feedback. Therefore the existing ALE-Bench diagnostics prove the Workflow and
Verifier loop, not cross-harness use of every professional tool. The harness
workstream must consume Jinbo's unified tool contracts and add only combinations
that pass `resources.py::_validate_tool_composition` and real multi-round tests.

Other current gaps are explicit:

- an official ALE-Bench session is recreated for each score, so safe cache or
  session reuse remains follow-up work;
- conversation continuation currently has a verified provider implementation
  for native Codex; other external harnesses remain unsupported until their
  resume identity and lifecycle are tested;
- live setup depends on a pinned evaluator checkout, the separate official
  dataset, ALE-Bench 1.6.1, Docker, and judge images, which ordinary CI does not
  provision;
- public feedback is an optimization signal, not proof of mathematical or
  leaderboard superiority, and private feedback must never return to revision;
- Workflow history records tool-bearing Agent turns through Runtime trajectory
  references, but a benchmark Verifier does not parse those turns to infer that
  a tool caused an improvement;
- supported harness × evolving × tool combinations require separate execution
  evidence; interface availability alone is insufficient.

## Code-entry-point checklist

| Concern | Current code authority |
| --- | --- |
| Task and public metadata | `examples/math/<benchmark>/problem.py` |
| Explicit ALE-Bench selection | `examples/math/ale_bench/main.py`, `run_iterative.py` |
| Workflow topology | `workflow.yaml`, `workflow_iterative.yaml` |
| Strict run configuration | `alphaapollo/workflows/config.py` |
| Verifier registration | `examples/math/registry.py` |
| Runtime, Verifier, and tool composition | `alphaapollo/workflows/resources.py` |
| Agent and Verifier request construction | `alphaapollo/workflows/executor.py` |
| Optional history recall and persistence | `alphaapollo/workflows/memory/` |
| ALE official scoring | `examples/math/ale_bench/verifier.py` |
| ALE public revision and incumbent retention | `feedback_verifier.py` |
| Durable result and trajectory records | `alphaapollo/workflows/records.py`, `run.py` |

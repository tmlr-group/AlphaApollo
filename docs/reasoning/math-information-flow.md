# Apollo Math information flow

This document records the current implemented path from a Math benchmark task
to an Agent, tools, Verifier feedback, and a retained multi-round result. It
describes current code rather than a proposed architecture. Benchmark-specific
examples use ALE-Bench; HorizonMath and the other Math packages enter through
the same Workflow contracts.

## End-to-end path

```mermaid
flowchart TD
    A[Official benchmark task] --> B[Benchmark loader]
    B --> C[WorkflowInput<br/>public problem and metadata only]
    C --> D[Workflow configuration<br/>roles, runtime, tools, verifier]
    D --> E[AgentTask: first round<br/>system + problem + public metadata]
    E --> F[Agent edits candidate<br/>and may call granted tools]
    F --> G[Public Verifier]
    G --> H[Record candidate, result,<br/>feedback, and trajectory]
    H --> I{Valid and better?}
    I -- Yes --> J[Update retained incumbent]
    I -- No --> K[Keep existing incumbent]
    J --> L{Another public round?}
    K --> L
    L -- Yes --> M[AgentTask: next round<br/>task + latest public feedback]
    M --> F
    L -- No --> N[Select retained incumbent]
    N --> O[Final-only private Verifier]
    O --> P[Persist final result<br/>private feedback is not returned to Agent]

    Q[Optional Workflow memory] -. selected prior evidence .-> E
    Q -. selected prior evidence .-> M
    R[Continued Codex session<br/>and shared workspace] -. provider history and files .-> M
```

The solid path is the benchmark-owned information flow. The dotted paths are
optional context channels: Workflow memory is disabled in the ALE iterative
recipe, while its Codex configuration keeps a branch-scoped conversation and
workspace. Only public Verifier feedback can drive another Agent round; the
private result is final-only.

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
   AlphaApollo MCP bridge configured by
   `alphaapollo/workflows/_resources/runtime.py::_external_session_options`;
   returned tool observations remain in the Agent runtime's turn record and can
   influence its candidate. Tool availability does not come from benchmark metadata.
   For external agents, the provider's tool call and result are first retained
   as normalized `ExternalEvent` records. `workflows/data.py::_external_tool_event_payloads`
   interprets the structured AlphaApollo result envelope only for explicitly
   namespaced `alphaapollo.*` / `mcp__alphaapollo__*` calls. Native shell output
   and third-party MCP output—including JSON containing `tool_id`, `ok`, or
   `error`—remain opaque content and use the provider's own execution status.
   This prevents ordinary application data from becoming a false `ToolFailed`
   event or changing the candidate outcome.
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

## What the Agent actually receives

`WorkflowExecutor._agent_task` renders one instruction from the step's
`input_template`, falling back to the role template and then `{problem}`.
`_render_template` offers named values such as `{problem}`, `{metadata}`,
`{candidate}`, and `{feedback}`, but **only values named in that template enter
the template-rendered prompt**; optional Workflow memory can append more context
afterward. The ALE iterative recipe names `problem` and `metadata` on its
first Agent step, then additionally names `feedback` on each `revise` step. It
does not interpolate `{candidate}` or the full Workflow history. The role's
system text and empty Apollo tool grant are separate `AgentTask` fields.

The examples below are excerpts from the **executed deterministic fixture** in
`tests/examples/math/math_benchmark/test_ale_bench_feedback.py::test_native_workflow_runs_four_public_rounds_then_one_private_round`.
They are not a live model run or real ALE-Bench scores. The fixture uses task
`ahc017`, problem `Optimize the fixture.`, scripted official-style public scores
100, 80, 90, 95 (lower is better), and a private-final stub. The test captures
the `AgentTask`s emitted by the production Workflow executor and asserts the
shown prompt content.

First Agent call (`propose`):

```text
system: You are the algorithm engineer in an AlphaApollo ALE-Bench feedback loop.
        Later rounds resume the same Codex conversation and reuse one working
        directory. ...
tools:  []
prompt: Public optimization round 1. Read the workspace instructions and implement
        a simple valid baseline before attempting sophisticated optimization.

        Optimize the fixture.

        Public-only official metadata and assets:
        {"task_id": "ahc017"}
```

The first prompt has no judge feedback. After the first `evaluate`, the next
`AgentTask.prompt` (`revise`) includes the same task and public metadata followed
by the Verifier's latest feedback, for example:

```text
The official public judge evaluated the previous solution.

Official task statement:
Optimize the fixture.

Public-only official metadata and assets:
{"task_id": "ahc017"}

ALE-Bench public evaluation round 1:
Judge: ACCEPTED; accepted 3/3 cases.
... public case-score details ...
Current official raw score: 100.
This candidate is the new retained champion.
Inspect last_evaluation.json, evaluation_history.json, solution.cpp,
best_solution.cpp, and history/. ...

Continue from the latest solution.cpp. The retained public champion is kept
separately in best_solution.cpp. ...
```

Workflow iteration coordinates count invocations of each **step**, not global
Agent calls. Thus `propose:iteration-1` and `revise:iteration-1` are the first and
second Agent calls respectively. Use ordered Workflow steps and the Verifier's
`optimization_round` to interpret the public evaluation sequence.

The fourth Agent call contains **round 3's** feedback, including that its score
90 did not beat retained round 2 (score 80); it does not have round 1's feedback
repeated in the newly rendered prompt. The older feedback remains in the
continued Codex conversation and workspace history. `finish` is a Verifier step,
so no Agent receives the private-final result.

| Context source | Selection and transfer to the next Agent call | Retention and bounds in this recipe |
| --- | --- | --- |
| Public task and instructions | `load_catalog` creates `WorkflowInput`; `propose`/`revise` templates render the statement and JSON-sorted public metadata. The role system text is in `AgentTask.system`. | Repeated in every rendered prompt. No template-level shortening. No private seeds in the input. |
| Apollo tools and executions | `RoleConfig.tools` and Runtime grants resolve through `resources.py` and `_resources/runtime.py`. `AgentTask.tools` carries the role grant; runtime/provider turn records carry calls and observations. | ALE grants none (`tools: []`), although Codex may still have its own workspace tools. Tool results are **not** automatically copied into `{feedback}`; Codex's continued conversation may retain its own tool history. |
| Latest candidate | `_candidate_result` selects `candidate_from` when configured, otherwise the most recent `AgentResult` in this branch. The ALE Verifier binds the returned source to `solution.cpp`. | Every Agent/Verifier output is in ordered `WorkflowResult.steps`; `history/round-NN.cpp` stores every public source. The ALE prompt does not interpolate `{candidate}`; source is accessible through the shared workspace and Codex session. |
| Public Verifier feedback | `_latest_feedback` searches branch history backward for one latest `VerificationResult`; `{feedback}` inserts its text into `revise`. | Only latest feedback enters the newly rendered prompt. `last_evaluation.json` is the latest compact public record; `evaluation_history.json` retains all compact public records and feedback. No private result is fed back. |
| Incumbent | `AleBenchFeedbackVerifier` updates the champion only for a valid, strictly better normalized score. It stores source in `best_solution.cpp` and the producing `AgentResult.task_id`. | Regressing or invalid `solution.cpp` does not erase the champion. At `finish`, `select_candidate_ref` resolves that task ID against **current-branch** Agent history before one optional private evaluation. |
| Optional Workflow memory | When configured, `WorkflowMemorySession.render_context` appends adapter-selected, same-task/branch evidence and branch scratchpad after the template; environment-backed runtimes carry it in metadata for the observation path. | **Disabled here.** Other recipes bound retrieval with `top_k` (default 3); the scratchpad render keeps its last 6,000 characters and marks truncation. MathMemory's separate search context instead rejects text above its configured cap. Neither mechanism silently summarizes ALE history in this recipe. |

For the configured Codex runtime, `reuse_workspace` and `reuse_session` are
both true. `ExternalAgentRuntime` keys the session by Workflow branch, and the
Codex adapter starts with `codex exec`, then calls `codex exec resume` with the
recorded thread ID. The configured sandbox is passed on every invocation, using
`codex exec -s <mode> resume ...` for continuation. CLI 0.151.0 otherwise resumes
a workspace-write conversation as read-only; a retained conversation alone does
not retain its execution permissions. Codex has no dedicated system-prompt flag:
the adapter
prepends `AgentTask.system` to the **first** CLI input and omits it on resume,
requiring the system text to stay unchanged. Apollo does not select, truncate,
or assert the exact provider-internal conversation window. Thus the rendered
`AgentTask.prompt`, the retained workspace, and Codex's own conversation are
three distinct context channels; a prompt excerpt is not a claim to enumerate
every token the model ultimately sees.

A [real two-round Codex/official-judge audit](../research/math-context-20260918/README.md)
captures CLI inputs and provider turn records in addition to the deterministic
fixture above. It identified the resume sandbox regression, verifies the fix,
and includes actual prompt sizes, source changes, scores, and final-only
evaluation evidence.

## External result, feedback, and lifecycle boundaries

The external-agent path has three deliberately separate information channels:

1. The MCP result contains the canonical tool execution fields. In `guided`
   mode it may add bounded deterministic recovery guidance; `raw` removes only
   that supplementary field. Neither mode changes stdout, stderr, exit status,
   artifacts, or the authoritative Verifier result.
2. The provider conversation receives the tool observation through its native
   continuation mechanism. With `reuse_session=true`, Codex resumes the same
   provider conversation; with `reuse_workspace=true`, later rounds reuse the
   same task workspace. The Workflow does not synthesize a second Verifier
   message from ordinary tool output.
3. The durable trajectory projection records one model interaction and one
   matched `ToolCalled`/`ToolFailed` event per external call. Environment-owned
   transitions take precedence over direct external evidence, so a candidate's
   authoritative evaluation remains separate from tool observations. Duplicate,
   orphaned, or missing call/result pairs are reported as evidence errors.

The MCP bridge owns the lifetime of its child executors. Normal EOF and SIGTERM
unwind through `bridge.close()`; Python sandboxes are started with auto-removal.
Workspace/session reuse therefore preserves state only for the configured scope,
and does not turn a terminated bridge or a stale container into a later-round
observation. Regression coverage is in
`tests/workflows/test_external_result_envelopes.py`,
`tests/reasoning/runtime/test_external_mcp_lifecycle.py`,
`tests/reasoning/runtime/test_external_agent_runtime.py`, and
`tests/workflows/test_repeated_run.py`.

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
| Runtime, Verifier, and tool composition | `alphaapollo/workflows/resources.py`; external Runtime options: `alphaapollo/workflows/_resources/runtime.py` |
| Agent and Verifier request construction | `alphaapollo/workflows/executor.py` |
| External session and Codex continuation | `alphaapollo/reasoning/runtime/external_agent_runtime.py`; `alphaapollo/reasoning/runtime/external/agents/codex.py` |
| Optional history recall and persistence | `alphaapollo/workflows/memory/` |
| ALE official scoring | `examples/math/ale_bench/verifier.py` |
| ALE public revision and incumbent retention | `feedback_verifier.py` |
| Durable result and trajectory records | `alphaapollo/workflows/records.py`, `run.py` |

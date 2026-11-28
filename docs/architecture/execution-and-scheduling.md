# Execution, Resource Binding, and Parallel Scheduling

AlphaApollo exposes four opt-in concurrency capabilities backed by AlphaCore's
shared `ResourceOwner`, `GenerationDispatcher`, and `OwnedWork` contracts:

| Capability | What it does | Opt in with |
| --- | --- | --- |
| [Explicit generation resource binding](#explicit-generation-resource-binding) | Routes workflow model generation through a shared Core resource owner | `WorkflowGenerationBinding(owner, {...})` |
| [Independent Native trajectory scheduling](#independent-native-trajectory-scheduling) | Removes per-turn batch barriers so each Native trajectory advances on its own | `NativeSchedulingOptions(mode="independent", ...)` |
| [Native parallel tool turns](#native-parallel-tool-turns) | Executes several structured tool calls from one model response under Core capacity and conflict claims | `ParallelToolEnvironment(tool_bridge=ParallelToolBridge(...))` |
| [Parallel workflow roles and named joins](#parallel-workflow-roles-and-named-joins) | Runs independent Native roles in a DAG; joins run only after every declared input has settled | `workflow.parallel` plus a role resource binding |

- All four require an AlphaCore build that provides the managed-dispatch and
  concurrency primitives.
- Without opting in, nothing changes: unbound workflows, default `batch_rounds`
  Native scheduling, single-tool bridges, ordinary ordered workflows, existing
  YAML recipes, and older Core wheels keep their behavior.

## Explicit Generation Resource Binding

Explicit generation resource binding connects ordinary Workflow generation to
Core's shared admission, cancellation, and physical-settlement mechanism.

### Programmatic API

```python
from pathlib import Path

from alphacore.execution.concurrency import ResourceLimits, ResourceOwner
from alphaapollo.execution import execute_problem
from alphaapollo.workflows import WorkflowGenerationBinding, load_run_config

config = load_run_config("recipe.yaml")
owner = ResourceOwner({"policy": ResourceLimits(max_running=8, max_pending=64)})
binding = WorkflowGenerationBinding(owner, {"solver": "policy"})
result = execute_problem(
    config,
    task_id="public-task",
    problem="A public instruction",
    output_dir=Path("new-run"),
    generation_binding=binding,
)
```

`compose_resources`, `validate_composition_config`, `run_workflow`, and
`execute_problem` accept the optional binding. Ordinary Native generation and
agent-backed verifier generation use the composed managed backend; Core's facade
routes sync, async, and batch calls through the same resource owner once.

Requirements:

- The recipe must name the mapped Native runtimes.
- OpenAI backend options must explicitly set `max_retries: 0`, and
  `transient_retries`, if set, must also be zero; managed dispatch performs no
  automatic replay.
- Multiple invocations share admission only when callers inject the same owner;
  endpoint equality never implies sharing.
- Callers keep the owner and must inspect its close/settlement report after all
  consumers finish, without discarding unresolved work or killing an external
  shared service to make cleanup appear successful.

The binding is programmatic only: there is no YAML field, configuration
version, CLI flag, or default behavior for it. Unknown YAML keys still fail
validation; a future declarative concurrency schema must be versioned
separately.

### Admission, ownership, and cancellation

- Bindings must cover exactly all referenced Native runtimes, including agent
  verifiers. Unknown resource or runtime names fail before model clients or
  Environments are acquired.
- Supported composition backends are canonical OpenAI-compatible generation and
  Apollo's deterministic fake. Core also provides a verl adapter for callers
  that inject their generation backend programmatically.
- Retrying transports, Codex-subscription backends, external-agent runtime
  bindings, and local profiles are refused explicitly. An external Agent's own
  tool/model loop is never silently intercepted.
- Persistent Workflow memory is refused until its resource declaration
  participates in a versioned recovery manifest. Private-input, environment, and
  workspace restrictions remain unchanged.
- Requesting this binding without Core's managed-dispatch interfaces fails with
  an explicit capability error rather than falling back.
- Composition owns each managed backend/client and its cancellation scope while
  borrowing the supplied owner. Stopping one Workflow never cancels sibling
  Workflows sharing that owner.
- `RunControl` cancellation subscribes into a Core operation-control scope
  carrying the original absolute deadline. It wakes queued generation without
  sharing conversation cursors with Core, and Core cancellation translates back
  to Apollo's `StopRequested` at the runtime boundary.

### Evidence and settlement boundaries

Generation responses preserve token/provenance facts and record Core's
`backend_metadata.generation_dispatch` resource/operation evidence in the normal
trajectory without reconstructing token IDs, logprobs, or training eligibility.

- Physical settlement is distinct from stopping a result wait. A local HTTP
  timeout or closed connection cannot prove remote inference stopped: unknown
  work keeps its resource permit and client until completion acknowledgement or
  explicit operator reconciliation.
- Cleanup failures and unresolved IDs are appended to `RunControl` cleanup
  fields without replacing a primary execution error.
- Package version numbers alone do not qualify a deployment: record exact wheel
  hashes, installed identities, consumer checks, and the provider environment
  before live rollout. Source and installed consumer checks do not qualify a
  live model service.

## Independent Native Trajectory Scheduling

Apollo's opt-in `independent` Native scheduling mode advances each admitted
trajectory through its own init, generation, environment step, turn record, and
close. A completed generation can enter its Environment while another generation
is blocked, and a completed tool turn can generate again while another
Environment is still working. Turns within one trajectory remain strictly
sequential, and model capacity stays governed by Core's shared resource owner.

### Direct Native API and Workflow binding

```python
from alphaapollo.native_runtime import AlphaApolloAgentRuntime, NativeSchedulingOptions

# dispatcher is an explicitly owned Core GenerationDispatcher; environment_factory
# creates a fresh, independently owned Environment for each admitted AgentTask.
runtime = AlphaApolloAgentRuntime(
    dispatcher.backend,
    model="served-model",
    environment_factory=environment_factory,
    generation_dispatcher=dispatcher,
    scheduling=NativeSchedulingOptions(
        mode="independent",
        max_active_trajectories=8,
        cleanup_timeout_s=1.0,
    ),
)
results = runtime.run_batch(tasks)
# Inside an event loop: results = await runtime.arun_batch(tasks)
```

`run(task)` and `run_batch(tasks)` preserve input order and cardinality even
when completion order differs. Sync `run_batch` refuses an active caller event
loop; await `arun_batch` instead. Default `batch_rounds` retains full-batch
validation and masked steps and never silently opts in when a backend supports
concurrency.

Independent mode requires the exact dispatcher's bound facade (or Apollo's
composition wrapper for it). Unbound backends, mismatched dispatchers, shared
batch Environment factories, and shared projectors are refused before work
begins. Custom batched environments stay on the default path until an
independently owned slot adapter exists.

In workflows, opt in per bound runtime through `WorkflowGenerationBinding`:

```python
from alphaapollo.workflows import WorkflowGenerationBinding

binding = WorkflowGenerationBinding(
    owner,
    {"solver": "policy"},
    scheduling={"solver": NativeSchedulingOptions("independent", 8)},
)
# execute_problem(..., generation_binding=binding)
# run_workflow(..., generation_binding=binding)
```

Only named runtimes opt in, and scheduling keys must reference bound runtimes.
Independent mode accepts fresh trajectories only; global conversation history,
answer-only recovery continuations, and persistent Workflow memory are refused.

### Admission, affinity, and completion

- `max_active_trajectories` caps active trajectories per runtime. Waiting inputs
  hold no environment, worker, or generation coroutine; a replacement is
  admitted only after the departing trajectory's Environment has physically
  closed.
- Overlapping batches on one runtime are refused, including while a prior
  batch's work or cleanup remains unresolved. Distinct runtimes may share the
  same process-local Core owner and resource ID.
- Each active Environment has one dedicated worker. Creation, init, projector
  access, action validation, step, continuation, terminate, and close all run on
  that worker. Core `ThreadWork` and a bounded local stage owner track
  completion, without claiming authority over shared remote services or detached
  workers.
- Each turn is validated and committed via the application commit hook before
  continuation generation is admitted. Normal done/max-turn termination ends
  only its own trajectory; an infrastructure failure stops new dispatch for the
  batch.
- Task IDs are validated upfront, generation identities on submission, and
  responses on completion. Because sibling trajectories run independently,
  another trajectory may execute tools before a late invalid response is
  discovered; independent mode does not guarantee batch-wide absence of side
  effects.
- Seeds, task grants, image-history trimming, model options, native token spans,
  logprobs, and provenance stay with existing owners. Weight versions are
  checked before generation and on responses; completed Environment turns are
  recorded before checking the next generation's policy version. Scheduling
  never switches weights or reconstructs token evidence; Hebe remains
  responsible for synchronized weight changes and training admission.

### Stop, cleanup, and evidence

The first observed infrastructure error keeps its original exception object and
type. The batch requests scoped cancellation without affecting sibling runtimes
or closing injected dispatchers, backends, or owners. Non-cooperative Python
Environment functions cannot be force-killed; queued terminate/close calls wait
on that slot's worker, and late completions settle ownership without restarting
a failed trajectory.

Cleanup:

- `cleanup_timeout_s` bounds how long the caller waits for cleanup, not work
  lifetime. Unacknowledged generation keeps Core's model permit/client until
  acknowledgement or explicit reconciliation.
- Apollo keeps its batch/session, workers, and admission slots while owned
  cleanup is unresolved; deferred drain runs outside the caller's asyncio loop.
- If an Environment `close()` raises, its Core operation stays unacknowledged
  and blocks reuse. After externally verifying release, an operator can call
  `runtime.reconcile_environment_cleanup(Settlement(...))` for that failed close
  ID (refused for active ordinary stages); ownership is released while the
  original cleanup failure stays in the report.

| Surface | Purpose |
| --- | --- |
| `runtime.cleanup_report` | Core-shaped `CloseReport` |
| `runtime.close(timeout=...)`, `await runtime.aclose(...)` | Bounded wait; raise `NativeCleanupError` on incomplete or failed cleanup while borrowing generation |
| `RunControl` cleanup fields, the primary error's `native_cleanup_report` | Unresolved IDs and errors (deduplicated across composition) |
| `last_rollout_turns`, `native_rollout_turns` | Observed turn facts after failure; successful results require owned cleanup |

Evidence:

- Independent completion events include rollout/task/slot/turn identity and
  scheduling mode. Final result metadata records the effective scheduling
  policy.
- Timing observers receive singleton task stages whose elapsed times overlap;
  do not sum them as exclusive wall time.
- Constructed-provider CPU tests verify ordering and lifecycle contracts, not
  live GPU throughput, external abort acknowledgements, simulator thread
  compatibility, or Hebe training stability.

## Native Parallel Tool Turns

`ParallelToolEnvironment` (from
`alphaapollo.tool_execution.environments.default.parallel`) executes multiple
structured function calls returned in a single Native model response. Each
trajectory requires its own environment and bridge. It works with both
`batch_rounds` and `independent` scheduling; only `independent` removes the
barrier between trajectories.

```mermaid
flowchart TD
    G[Native generation response: calls A and B] --> P[Whole-turn preflight]
    P --> C[Catalog, actor policy, explicit grants and request budget]
    C --> O[Shared Core ResourceOwner]
    O --> A[OwnedWork A]
    O --> B[OwnedWork B]
    A --> S[Result identity validation and physical settlement]
    B --> S
    S --> R[Ordered plural evidence and redacted observations]
    R --> N[Assistant with both calls, then tool A and tool B messages]
    N --> G2[Next generation for this trajectory]
```

### Trusted execution binding

Construct `ParallelToolBridge(owner=..., bindings=..., catalog=...,
allowed_tool_ids=..., max_tool_calls=...)` and pass it to
`ParallelToolEnvironment(tool_bridge=bridge)` in the Native environment factory.
The catalog and allowed IDs are trusted application inputs. Each tool ID maps to
`ToolInvocationBinding(resource, start, claims=(), concurrent_safe=False,
session_key=...)`:

- `resource` names a resource configured on the shared Core owner; its running
  and pending limits apply across every bridge sharing that owner.
- `start(request, context, control, operation_id)` runs on the owner loop and
  must return promptly with Core `OwnedWork[ToolBridgeResult]` retaining the
  matching canonical request, response, and actual `ToolCallRecord`. Pre-execution
  rejections produce no audit record and are not attempted calls.
- `claims` are trusted Core shared/exclusive conflict keys. Every binding
  accessing a shared workspace or sandbox must share its conflict keys. Claims
  coordinate only callers sharing the same process-local owner.
- Unless `concurrent_safe=True`, the binding automatically adds an exclusive
  session claim. Reuse the binding or `session_key` across tool names sharing a
  session, and set `concurrent_safe=True` only after verifying reentrancy and
  isolation.

The bridge borrows its owner, executor, and tool-session lifetimes; the caller
closes them after physical settlement. Existing `GatewayToolBridge` and
`ToolGatewaySession` instances are not implicitly thread safe, so a binding must
own gateway/session validation, audit capture, and cleanup. For local work,
Core `ThreadWork` proves only that the local function returned; remote work
requires provider acknowledgement that execution and owned cleanup ended.

### Admission and budget

The entire turn is parsed and validated before any call starts:

- call IDs must be present and unique;
- every tool must resolve in the catalog, satisfy its argument schema and
  `ExecutionPolicy`, be model-visible, and be explicitly granted;
- only structured calls are accepted; mixed Python compatibility ingress is
  rejected.

Any preflight rejection blocks all calls in the turn. Calls with usable
identities receive ordered error observations; unsafe identities raise
`ToolTurnExecutionError` and forbid continuation.

`max_tool_calls` caps cumulative requested invocations per trajectory rather
than turns, including malformed and rejected requests:

- `requested_calls` records calls requested in the turn.
- `charged_calls` records units charged while cumulative requests remain within
  budget (including preflight rejections). An over-limit turn charges zero,
  starts nothing, and cannot bypass the exhausted ledger on subsequent turns.
- `attempted_calls` derives solely from retained audit records and is distinct
  from provider billing.

Core admits individual operations under capacity and conflict checks without
atomic multi-resource reservation. If admission or execution fails mid-turn,
accepted siblings are cancelled and stay owned until settlement. Completed audit
facts remain available via `bridge.retained_results()`, including late results
after the caller stops waiting. Infrastructure errors carry a snapshot in
`completed_results` plus a `cleanup_report`; the bridge remains the live source
for subsequent completions.

### Cancellation, deadlines, and cleanup

Native per-trajectory environment initialization binds execution control to the
environment (independent rollout supplies the trajectory scope; legacy per-slot
batch supplies its run control when configured; custom batch factories must bind
control before first dispatch). The earliest parent deadline or turn timeout
governs the whole turn, including queue wait.

Cancelling a wait requests cancellation of accepted siblings without releasing
permits, closing sessions, or authorizing another generation. Normal
continuation requires every result and successful physical settlement. Canonical
tool execution failures may be returned as model observations; protocol,
admission, and cleanup failures stop the trajectory.

Cleanup:

- `close()` requests cancellation and raises while work stays unacknowledged or
  cleanup errors persist. Inspect `cleanup_report()` and keep the bridge,
  owner, and sessions until resolved.
- Unknown remote settlements require Core's explicit reconciliation contract
  with real completion proof; never fabricate proof to free capacity.
- If a binding factory raises after entry, the owner keeps its permit and
  claims until the operator establishes what ran.
- When a parallel Environment still owns unsettled tools, `close()` raises
  `EnvironmentCleanupPending` before session/workspace teardown. Native resumes
  teardown on the slot's worker after settlement; direct callers can retry
  `close()` or invoke `pending.finish(env.close)` on the owning thread.

### Evidence and compatibility

Parallel transitions emit `tool_invocations_schema_version=2` and ordered
`tool_invocations` rows (call identity, canonical request, response/error, audit
record, and sanitized observation) with outer singular tool fields absent. Model
continuation preserves the full assistant call list and appends one tool message
per original call ID in declaration order, applying standard redaction, artifact
flags, injection-safe formatting, and stream/aggregate observation limits
(oversized aggregate feedback stops continuation without dropping identities).

Consumers inspecting singular tool fields must explicitly support version 2
before enabling this mode. Constructed-provider CPU contract tests do not
claim learning/reward adapter compatibility, production remote tool adapters, or
GPU throughput improvements.

## Parallel Workflow Roles and Named Joins

The explicit `workflow.parallel` topology runs independent Native roles in a DAG
and executes each join only after every declared producer has completed and
settled. Ordered `entry_step`/transition workflows remain the default.

```yaml
workflow:
  version: 1
  name: parallel_roles
  roles:
    - {id: research, target: research, system_prompt: Research the task.}
    - {id: code, target: code, system_prompt: Develop the solution.}
    - {id: analysis, target: analysis, system_prompt: Analyze the solution.}
    - {id: synthesis, target: synthesis, system_prompt: Combine all required inputs.}
  steps:
    - {id: research, kind: agent, role: research}
    - {id: code, kind: agent, role: code}
    - {id: analysis, kind: agent, role: analysis}
    - {id: synthesis, kind: agent, role: synthesis, output: true}
  parallel:
    max_parallel_roles: 3
    inputs:
      research: {}
      code: {}
      analysis: {}
      synthesis: {research: research, code: code, analysis: analysis}
```

Rules:

- No `entry_step`, ordered transitions, or ensemble may accompany
  `workflow.parallel`; clear inherited Hydra fields when layering an ordered
  recipe.
- Every configured step requires an `inputs` mapping (empty `{}` for roots).
  Keys are join input names; values reference producer step IDs.
- The graph must be acyclic and every node must contribute to the single output
  node.
- Only agent nodes are admitted; verifier routing and cyclic retries stay on
  ordered workflows.
- Declaration order, not physical completion order, breaks ties in topology and
  result assembly.

`max_parallel_roles` defaults to 1 and bounds admitted/pending node operations
across all inputs in one executor invocation. Ready successors advance as soon
as their own dependencies settle, independent of unrelated blocked branches. The
shared Core owner's role resource bounds all workflows using it separately from
generation and tool resource limits.

### Entry point and ownership

Invoke via `run_workflow(config, inputs=..., generation_binding=...)` or
`WorkflowExecutor(..., role_binding=..., execution_control=...)`. See the
executable [CPU example](../../examples/workflows/parallel_roles.py) for a
fake-response coordinated binding.

- DAG composition requires `WorkflowGenerationBinding(role_resource="roles", ...)`
  on the shared Core owner and `independent` Native scheduling for every bound
  runtime.
- The role resource must differ from every generation resource, so holding a
  role permit while waiting for generation cannot deadlock; configuration
  rejects overlapping resources.

Composition creates a `RunControl` when none is supplied; direct executor
callers must pass the same `RunControl` bound to their Native runtimes and wire
shared generation dispatchers/owners themselves. The executor borrows the owner
and runtimes while the application retains their lifetime and cleanup duties.
Only independent Native runtimes are admitted because they provide the required
cancellation, non-reentrancy, and cleanup-report contract.

Nodes sharing the exact same runtime object serialize under an exclusive Core
claim, including aliases and separate workflow inputs. Declare distinct runtime
instances/targets to run roles concurrently while still sharing one generation
resource across their dispatchers. Limits remain process-local; deployment-wide
GPU or endpoint admission requires separate coordination.

### Inputs, isolation, and evidence

The default non-root prompt combines the original problem with required producer
outputs as JSON. Custom join templates must contain `{inputs}`, which renders
only that node's explicitly named direct inputs; `_omitted_producers` is
reserved for producers omitted when a join exceeds its size limit. Request
metadata records each input's producer task ID and final text under
`workflow_join_inputs`. Role/tool grants come strictly from configuration and
cannot be expanded by another agent's output.

Each task receives a distinct input/step invocation ID, authoritative session
ID, and `role-<step-id>` branch ID. Environments stay fresh per trajectory on
their Native worker; environment factories must return distinct instances and
preserve real workspace/session isolation (identity strings do not isolate
shared mutable state). Tools must use a resource distinct from the enclosing
role permit on the same owner, and a conflicting tool turn fails before any call
starts.

Restrictions:

- Shared persistent memory/scratchpad adapters and reuse of a live Environment
  instance across roles are rejected before execution (identity checks cannot
  prove arbitrary wrappers isolate external mutable state).
- Only public inputs are accepted, without a private `task_payload` split.
  External-agent workspace sharing and stateful Robotics concurrency are not
  enabled.
- Required producer outputs must be nonempty, untruncated, and terminate as
  `final`, `completed`, or `model_output`; budget-exhausted or failed roles
  cannot satisfy a join.
- Execution completion does not certify scientific or answer correctness.

Existing `StepResult`, complete Agent trajectories, and `WorkflowResult` wire
records are reused in input order and stable topological step order. Only the
coordinator publishes completed step checkpoints (a late cleanup thread may
publish remaining observed records after the caller stops), and observer
failures stop admission without automatic retry. `parallel_step_results` exposes
actual retained completion facts including unsuccessful outcomes without
fabricating results for interrupted work.

### Failure, cancellation, and recovery

The first observed failure stops new admission, cancels the run, and prevents
required joins from starting. Pending Core operations cancel without starting;
running Native work holds its role permit until local return and Native
generation/environment cleanup both acknowledge completion. Unknown provider
work keeps both generation and role capacity occupied until explicit Core
reconciliation with real provider completion proof.

Callers may receive an error while owned cleanup is still draining. Inspect
`parallel_cleanup_report` and call `close(timeout)` for a bounded wait; neither
cancelling a waiter nor a close timeout force-releases capacity. The executor
refuses re-entry while its prior session is unresolved, retaining runtime,
owner, and session objects until settlement. Do not close a shared owner merely
because one workflow stopped.

Public `run_workflow` writes the exclusive run marker and per-step checkpoints
into a fresh output directory and rejects existing directories even when
`execution.resume` is true, so completed or uncertain side-effecting work is
never replayed automatically.

- Selective DAG checkpoint resume is not supported. Keep failed directories,
  journals, and provider evidence for explicit recovery, and treat a new output
  directory as a new caller-authorized run.
- Not covered: persistent memory/recovery, external roles, Diana/Hebe
  integration, live-service qualification, and performance claims.

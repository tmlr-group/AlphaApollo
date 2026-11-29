# AlphaApollo cross-repository interfaces

Apollo owns task execution, workflow policy, task grants, and recovery.
Core supplies the shared mechanisms and interaction applications. Diana owns
formal evaluation, and Hebe owns improvement and training.

| Provider | Consumer | Entry point |
| --- | --- | --- |
| Apollo execution | Core CLI and Diana Apollo harness | [`alphaapollo.execution` v1](#public-single-problem-execution) |
| Apollo workflow | Core CLI and callers embedding a workflow | [`alphaapollo.workflows`](#configured-workflows-and-core-resources) |
| Apollo task service | Core GUI | [`alphaapollo.task_service.api` v1](#workbench-service) |
| Core generation and execution | Apollo workflows and native runtime | [`WorkflowGenerationBinding`](#configured-workflows-and-core-resources) |
| Diana prepared data and formal scorers | Apollo preparation examples and scored workflows | [Diana providers](#optional-diana-and-hebe-providers) |
| Apollo native runtime | Callers embedding the Apollo agent runtime | [`alphaapollo.native_runtime` v1](#native-rollouts) |
| Hebe optimization | Apollo optional optimization binding | [Hebe providers](#optional-diana-and-hebe-providers) |

Use the [installation profiles](../INSTALL.md) to select compatible package
versions. An API version is a contract check; use it alongside compatible
AlphaCore, AlphaDiana and AlphaHebe versions.

## Public single-problem execution

Use the [Quickstart recipe](../guides/quickstart.md) with its scripted response
backend to try the interface without a model endpoint. Run from the released
source root with the wheel installed.

```python
from pathlib import Path

from alphaapollo.execution import EXECUTION_API_VERSION, execute_problem
from alphaapollo.workflows.run import load_configured_workflow

assert EXECUTION_API_VERSION == 1
config = load_configured_workflow(
    "examples/basic/local_inference/workflow.yaml",
    overrides=('runtimes.solver.options.backend={type: fake, options: {text: "5"}}',),
)
result = execute_problem(
    config,
    task_id="arithmetic-001",
    problem="What is 2 + 3?",
    output_dir=Path("new-run"),
)
assert result.status == "completed"
assert result.final_answer == "5"
print(result.final_answer, result.trajectory_path)
```

The recipe resolves relative configuration paths from its own location.

Inputs:

- `execute_problem` accepts exactly one public text problem and ignores dataset
  bindings. It rejects grading, scoring, private task payloads, memory, and
  repeated execution.
- Diana owns private answers, scoring, and attempt evidence. Its in-process
  Apollo harness sends the public ID and problem and treats incomplete execution
  as an invalid attempt. Protected evaluations require an appropriate
  independent isolation boundary.
- Tool-capable callers can pass `workspace_binding=WorkflowWorkspaceBinding(...)`
  to stage public files before an external agent starts. The binding must match
  the selected runtime's declared `workspace_binding_identity`; ordinary
  workspace restrictions and Runtime cleanup apply. This optional argument
  preserves execution API version 1 and text-only calls.
- Callers can supply public tools with
  `environment_binding=tool_environment_binding(executor, tool_specs=..., identity=...)`
  (or any `WorkflowEnvironmentBinding`). The recipe must declare
  `environment.type: provided` with the same `identity`; provided environments
  currently require native AlphaApollo runtimes and refuse scoring, grading and
  private payloads. Each acquisition gets a fresh tool Environment that offers
  only the tools granted to the role; `max_tool_calls` and
  `max_observation_stream_bytes` bound the calls and the model-visible output
  per stream. The tools run in the caller's `ToolExecutor`, in the caller's
  process and under the caller's isolation, outside Apollo's sandboxes; Apollo
  neither inspects nor closes that executor. `EXECUTION_API_VERSION` stays 1 and
  calls without the binding are unchanged. See
  [`diana_solver.yaml`](../../examples/bio/configs/diana_solver.yaml) for a
  solver-only recipe whose caller must supply this binding. AlphaDiana's
  task-owned MCP adapter supplies it when both `tool_session` and the task's
  tool grants are configured; Diana retains call admission and scoring receipts.
  This route requires coordinated wheels containing that adapter.

Results and failures:

- `ExecutionResult` contains status, the selected solver answer, reason, wall
  time, call counts, usage when recorded, and the complete `WorkflowResult`.
  `workflow_result_record` serializes the latter in the normal workflow format.
- Apollo writes trajectories into the output directory; the caller keeps the
  run directory.
- Failures keep their exception types, and an incomplete workflow may return a
  partial result.
- `RunControl.cancel()` requests a cooperative stop. Provider work may continue
  until its physical completion.
- Existing output is kept for diagnosis. Another attempt needs its own absent or
  empty output directory.

## Configured workflows and Core resources

Core's `alpha-workflow` command uses Apollo to load and validate a recipe, run
one configured workflow or a repeated matrix, and render the resulting report.
Use [the workflow reference](../../alphaapollo/workflows/README.md) for recipe
inputs, output records and the repeated-run resume behavior.

- An unbound workflow creates and closes its own runtime resources, using
  Core's shared generation, environment, storage, identity, and memory
  mechanisms.
- For process-local admission across workflows, inject a Core `ResourceOwner`
  via `WorkflowGenerationBinding(owner, {"solver": "policy"})`. The
  [generation binding guide](execution-and-scheduling.md#explicit-generation-resource-binding)
  has the complete example, validation, failure, and cleanup behavior.
- Apollo owns each composed backend and per-run operation scope. The caller owns
  the shared capacity and must inspect the Core settlement report after its
  consumers finish.
- This opt-in interface requires Core's managed-dispatch capability. Unbound
  workflows can keep using their supported Core versions.

## Workbench service

| Owner | Responsibilities |
| --- | --- |
| Core GUI | HTTP server, authentication, static assets; checks `WORKBENCH_API_VERSION == 1` before loading Apollo's `TaskService`, `read_resource`, `mutate_resource`, and `validate_mutation_route` |
| Caller | An authorized configuration registry and state directory |
| Apollo task service | Task and conversation records, approvals, workers, artifact projections |

- Workbench routes use `/api/v1`. Successful reads and mutations return
  `ResourceResponse` with status, body, and MIME type; request failures carry a
  `RequestError` code and status.
- State migrations and resumptions must use the service's explicit recovery
  paths.

Follow the [workbench setup](../guides/environments/alpha-workbench.md) to run
`alpha-workbench`. Its bootstrap resource, `GET /api/v1/bootstrap`, returns
the registered projects and profiles, the asset digest, and advertised
capabilities. The [Workbench guide](../guides/environments/alpha-workbench.md)
explains when to resume, restart or retain an interrupted task's evidence.

## Native rollouts

Callers can check `NATIVE_RUNTIME_API_VERSION == 1` before using the public
runtime. Create `AgentTask` records with stable IDs, a prompt, and tool grants.
`AlphaApolloAgentRuntime.run_batch(tasks)` returns one ordered `AgentResult`
per task. When using the async interface, await `runtime.arun_batch(tasks)`.
Result turns carry environment transitions, generation requests and responses,
and measured model provenance. Failures retain stage attribution.

Apollo owns runtime and episode cleanup, and callers supply the generation
backend and environment provider. The [independent scheduling guide](execution-and-scheduling.md#independent-native-trajectory-scheduling)
covers batch semantics, cancellation and unresolved cleanup.

Isolated managed RoboDojo workers and policy services require an AlphaCore
build with `alphacore.execution.owned_process.PROCESS_GROUP_API_VERSION >= 3`,
installed in the same Python environment as Apollo.

- Apollo's supervisor owns the service group from launch through final cleanup.
  An observed launcher exit stops further readiness or reuse checks
  immediately.
- Closing the service or losing its Apollo controller requests bounded group
  shutdown.
- External services remain attach-only.
- When a scheduler supplies an owned group, the scheduler settles the group and
  Apollo closes its own launcher.

## Optional Diana and Hebe providers

- **Diana Direct VLA.** The Robotics companion calls
  `alphaapollo.domains.robotics.execution.execute_batch` and checks
  `DIRECT_VLA_API_VERSION == 1`. The worker keeps the same module entrypoint.
  The workflow layer loads the configured schedule, checks it against the
  requested batch, and projects finalized episodes. A failed batch exposes
  finalized evidence through `DirectVLABatchError.batch` and `batch.json`
  when the worker had partial results to write.
- **Diana data and scoring.** Apollo consumes prepared public rows and manifests
  from Diana, then uses the formal scorer selected by a scored recipe. Diana
  owns prepared split identity, private inputs and scoring results. Resolve a
  research builder with
  `alphadiana.data_preprocess.command_api.get_builder("prepare_deep_search")`
  and use its documented `prepare` arguments. The version 1 catalog preserves
  the public builder name when the implementation module moves. Required domain
  providers and their failures are explicit in the applicable setup. See the
  [prepared and scored AIME example](../../alphaapollo/workflows/README.md#aime-2026-scored-runs)
  or the [DeepSearch example](../../examples/basic/deep_search/README.md).
- **Hebe optimization.** `alphaapollo.integrations.hebe` composes the Hebe
  controls with Apollo's prompt and workflow adapters. Candidate specifications
  enter Apollo for validation and execution. Hebe receives bounded
  `SearchTrialFeedback` and separately collected `ExecutionEvidence` for
  comparison. Hebe owns the optimization run repository, candidate identity
  and promotion records. Follow the [composition
  guide](../guides/integrations/hebe/architecture.md) and
  [installed integration examples](../../examples/integrations/README.md)
  for configuration, failure modes and evidence handling.

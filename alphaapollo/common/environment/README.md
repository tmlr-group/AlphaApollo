# Shared Environment and Trajectory

`alphaapollo.common.environment` is the policy-free interaction layer between an
already configured `AgentRuntime` and an already configured tool-execution path.

```text
AgentRuntime
  -> AgentEnvironment
  -> injected GatewayToolBridge
  -> resolved ToolGateway
  -> ExecutionRuntime / rootless Podman
```

The package owns:

- episode lifecycle (`init`, `step`, `terminate`, `close`);
- actor, branch, round, step, execution-mode, and workspace-reference state;
- adaptation of one model action through the canonical Tool ingress/Gateway;
- conversion of canonical tool outcomes into runtime observations;
- governed capture of model inputs/outputs, tool requests/responses, observations,
  final outputs, provider usage, failures, artifacts, and termination;
- stable, reasoning-independent trajectory read-back;
- lifecycle seams for an injected workspace lease.

It does **not** own:

- task, model, budget, retry, or workflow configuration;
- tool enablement or permission configuration;
- tool descriptions, special-token definitions, or protocol selection;
- sandbox kinds, profiles, images, network policy, or resource policy;
- concrete ToolGateway, ToolExecutor, Sandbox, or Workspace implementations;
- experiment run-ID policy, answer scoring, or evaluator ground truth.

Those values are resolved by AgentRuntime and Tool/Sandbox composition before an
Environment is created. Environment receives only narrow runtime dependencies:

```python
bridge = GatewayToolBridge(resolved_tool_gateway)
env = AgentEnvironment(
    tool_bridge=bridge,
    workspace_provider=resolved_workspace_provider,
    event_sink=trajectory_sink,
    max_steps=resolved_episode_limits.max_steps,
    tool_timeout_s=resolved_episode_limits.tool_timeout_s,
    execution_mode=resolved_execution_mode,
)
```

The names above are illustrative resolved values, not Environment-owned config
types. `GatewayToolBridge` uses the Tool-owned `normalize`, `ToolGateway.invoke`,
and canonical response formatter. It never constructs the Gateway or selects a
catalog, policy, tool set, sandbox profile, or backend.

Every attempted call must carry a `ToolCallRecord`; `attempted` is derived from
record presence. The response capture persists that record alongside the canonical
`ToolResponse`, including actor/branch/sandbox metadata, output, artifacts, costs,
timeout, cancellation, and non-zero exit evidence.

## Workspace lifecycle

Callers may pass an existing `workspace_snapshot_ref`, or inject a
`WorkspaceProvider`. A provider returns a distinct `WorkspaceLease` for a session.
Environment threads the opaque reference into `ExecutionContext` and releases the
lease on close. It never interprets the reference or manipulates workspace files.

The current per-call Podman runtime records `workspace_snapshot_ref` but does not
materialize it into the container. Persistent cross-call file state therefore
remains a Tool/Sandbox composition contract; Environment must not implement a
volume mount or snapshot restore itself.

Solver and Verifier should use separate Environment instances, branch IDs, and
workspace leases.

## Trajectory and safety

Runtime-owned snapshots and metadata may be passed as opaque `episode_context`.
Environment captures them without defining their schema.

`TrajectoryEnvironmentEventSink` writes ordered metadata to the existing
`TrajectoryStore` and stores complete interaction captures as hash-bound artifacts.
`EnvironmentTrajectoryReader` provides replayable Common/Schema-only read-back.

Evaluator-only ground truth and credential-shaped values are rejected at init or
redacted and marked contaminated before observations or durable artifacts are
written. Ground truth remains exclusively in the out-of-loop evaluator.

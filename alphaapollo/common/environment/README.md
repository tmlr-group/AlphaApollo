# Shared Environment and Trajectory

`alphaapollo.common.environment` is the policy-free interaction layer between an
`AgentRuntime` and the canonical execution contracts.

```text
AgentRuntime
  -> AgentEnvironment
  -> CanonicalToolBridge
  -> ToolCatalog / ExecutionPolicy
  -> injected ToolExecutor
  -> execution runtime / sandbox
```

The package owns:

- episode lifecycle (`init`/`reset`, `step`, `terminate`, `close`);
- actor, branch, round, step, execution mode, and workspace-reference state;
- conversion of canonical tool outcomes into runtime observations;
- governed capture of full model inputs/outputs, tool requests/responses,
  observations, final outputs, usage-bearing provider responses, and termination;
- stable read-back for Learning and Evolving;
- configuration and dependency-injection seams.

It does not implement model inference, workflow retry/revision policy, concrete
tools, sandbox backends, answer scoring, or evaluator ground truth.

## Configured composition

```yaml
environment:
  version: 1
  execution_mode: isolated
  max_steps: 20
  tool_timeout_s: 30
  sandbox:
    kind: podman
    profile: podman_default
    options:
      network: false
  tools:
    - id: python
    - id: bash
      sandbox:
        kind: cli
```

Loading a name from YAML does not dynamically execute an unknown implementation.
The tool must first be registered with a canonical `ToolSpec` and an injected
`ToolExecutorFactory`. `EnvironmentFactory` enables only configured tools,
constructs a restricted `ToolCatalog`, binds each executor to the selected opaque
sandbox settings, and injects the resulting bridge into `AgentEnvironment`.

Concrete production executor and sandbox factories remain owned by the Tool
Execution and Sandbox layer. Tests use toy factories to prove that Environment is
not coupled to those implementations.

## Workspace isolation

Callers may pass an existing `workspace_snapshot_ref`, or inject a
`WorkspaceProvider`. A provider returns a distinct `WorkspaceLease` for a session.
Environment threads the opaque reference into `ExecutionContext` and releases the
lease on close. It never manipulates workspace files directly.

Solver and Verifier should use separate Environment instances, branch IDs, and
workspace leases.

## Trajectory and safety

`TrajectoryEnvironmentEventSink` writes ordered metadata to the existing
`TrajectoryStore` and stores complete interaction captures as hash-bound artifacts.
`EnvironmentTrajectoryReader` provides replayable, reasoning-independent read-back.

Evaluator-only ground truth and credential-shaped values are rejected at init or
redacted and marked contaminated before observations or durable artifacts are
written. Ground truth must remain exclusively in the out-of-loop evaluator.

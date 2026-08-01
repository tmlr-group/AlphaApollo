# Environment Standalone Completion Audit

This audit maps Environment-owned requirements in `reasoning_branch.md` to the
implementation and separates them from contracts still owned by AgentRuntime and
Tool/Sandbox.

## Environment-owned requirements

| Requirement | Implementation | Evidence |
|---|---|---|
| Shared lifecycle | Frozen `Env.init/step/close`; explicit CREATED/ACTIVE/TERMINATED/FAILED/CLOSED states | `tests/common/test_environment.py`, `test_agent_environment.py` |
| Episode state and observations | `EnvironmentSession`, `EnvironmentObservation`, actor/branch/round/step and termination state | Environment unit tests |
| Resolved execution context | Runtime-supplied mode, timeout, actor, branch, and opaque workspace reference are threaded into canonical `ExecutionContext` | `test_execution_mode_and_timeout_are_resolved_inputs_not_env_config` |
| Solver/Verifier workspace lifecycle | Injected `WorkspaceProvider` and distinct, idempotently released `WorkspaceLease` objects | `test_workspace_lifecycle.py` |
| Tool coordination boundary | Production `GatewayToolBridge` calls Tool-owned `normalize` and an injected `ToolGateway`; Environment does not construct Gateway/runtime/sandbox configuration | `test_gateway_tool_bridge.py` |
| Tool outcome to observation | Stable tagged success/failure/timeout observations with attempted status, stdout/stderr, exit code, artifacts and typed stage/code | `test_agent_environment.py` |
| AgentRuntime contract | `AgentRuntimeEnvironmentAdapter` maps resolved identity to `init(system, prompt)`, exposes canonical tool metadata, and fails loud on non-final termination | `test_runtime_adapter.py` |
| Tool budget | Resolved `max_tool_calls` counts malformed calls, refuses excess calls without execution/failure accounting, and asks the model to finalize | Gateway bridge and Agent Environment tests |
| Full interaction trajectory | Model input/output, raw provider response and usage, tool request/response/error, full `ToolCallRecord`, observation, final output, actor, round, step, termination and artifacts | `test_trajectory_capture.py` |
| Opaque upstream snapshots | Runtime/tool snapshots can be supplied in `episode_context` and are captured without Environment defining their schema | Full-capture and real sandbox integration tests |
| Persistence and read-back | Existing `TrajectoryStore`, `TrajectoryEnvironmentEventSink`, and `EnvironmentTrajectoryReader` | trajectory, revision and Learning read-back tests |
| Learning independence | Read-back imports Common/Schema only, not Reasoning internals | `tests/learning/test_environment_trajectory_readback.py` |
| Ground-truth/credential boundary | Init rejection plus recursive sanitization, redaction and contamination flags | trajectory safety tests |
| Real isolated path | `Environment -> GatewayToolBridge -> ToolGateway -> ExecutionRuntime -> rootless Podman -> observation -> trajectory` | `test_environment_sandbox_bridge.py` |

## Explicitly not owned by Environment

The following previously added items were removed after the ownership decision:

- Environment YAML/JSON config;
- Environment-owned tool enablement and permissions;
- Environment-owned executor registry or sandbox selector;
- Environment-owned sandbox profile, image, network, and resource fields;
- Environment-owned special-token definition;
- Environment-owned experiment run-ID policy;
- the additional PyYAML dependency.

Environment accepts resolved dependencies and opaque snapshots only.

## Remaining upstream contract waitlist

The Stage 1 Tool contract was frozen and integrated at `c3846320`. Environment now
uses its production boundary directly. The remaining owners must freeze:

1. **AgentRuntime / Workflow**
   - task/model/budget/tool-permission config types;
   - stable run/sample ID and resume policy;
   - final composition of resolved values into `GatewayToolBridge`,
     `AgentEnvironment`, and `AgentRuntimeEnvironmentAdapter`;
   - whether runtime snapshots remain in `episode_context` or move to shared schema.
2. **Tool / Sandbox workspace composition**
   - materialization of `ExecutionContext.workspace_snapshot_ref` into a sandbox;
   - persistent session or snapshot restore/export behavior across tool calls.

Gateway construction, catalog/policy selection, tool permissions, special-token
configuration, and sandbox profiles remain outside `common.environment` even after
the final AgentRuntime adapter lands.

## Standalone development stop line

Production Environment-to-Tool adaptation is complete. Final workflow composition
still waits for AgentRuntime types, while cross-call file persistence waits for the
workspace contract above. Placeholder config models, registries, sandbox selectors,
or Environment-owned mount logic must not be added to unblock either integration.

## Verification

The branch is accepted only after:

```text
Environment/frozen-contract tests
real resolved isolated-container smoke
full Python 3.11 repository suite
Ruff for Environment and changed tests
git diff --check
dependency-direction scan
```

The real sandbox smoke is opt-in with `ALPHAAPOLLO_RUN_REAL_PODMAN=1`. On A800,
`python:3.11-slim` can be imported from the existing Docker image into rootless
Podman when Docker Hub pulling is unavailable.

Latest A800 evidence:

- Environment/trajectory/Learning target suite: 40 passed, 1 skipped;
- real Environment/Gateway/rootless-Podman smoke: passed;
- Stage 1 real Gateway/rootless-Podman regression: passed;
- full Python 3.11 repository suite: 574 passed, 9 skipped;
- Ruff and `git diff --check`: passed;
- dependency scan: production Environment contains no AgentRuntime config,
  tool-registry, special-token parser, or sandbox-backend selector.

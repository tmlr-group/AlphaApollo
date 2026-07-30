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
| Tool coordination boundary | `ToolBridge` protocol accepts a downstream-resolved action/result adapter; Environment does not parse special tokens or construct a gateway | Agent Environment tests and test-only canonical fixture |
| Tool outcome to observation | Stable tagged success/failure/timeout observations with attempted status, stdout/stderr, exit code, artifacts and typed stage/code | `test_agent_environment.py` |
| Full interaction trajectory | Model input/output, raw provider response and usage, tool request/response/error, observation, final output, actor, round, step, termination and artifacts | `test_trajectory_capture.py` |
| Opaque upstream snapshots | Runtime/tool snapshots can be supplied in `episode_context` and are captured without Environment defining their schema | Full-capture and real sandbox integration tests |
| Persistence and read-back | Existing `TrajectoryStore`, `TrajectoryEnvironmentEventSink`, and `EnvironmentTrajectoryReader` | trajectory, revision and Learning read-back tests |
| Learning independence | Read-back imports Common/Schema only, not Reasoning internals | `tests/learning/test_environment_trajectory_readback.py` |
| Ground-truth/credential boundary | Init rejection plus recursive sanitization, redaction and contamination flags | trajectory safety tests |
| Backend independence | Toy `python`/`cli`/`podman` labels and a real resolved Docker/CLI sandbox are injected through the same bridge; Environment contains no backend selection | `test_environment_sandbox_bridge.py` |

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

## Upstream/downstream contract waitlist

No further production adapter can be implemented correctly until these owners
freeze their contracts:

1. **AgentRuntime / Workflow**
   - episode creation and Environment factory/composition location;
   - task/model/budget/tool-permission config types;
   - stable run/sample ID and resume policy;
   - whether runtime snapshots are passed via `episode_context` or a shared schema;
   - final `AgentRuntime -> Env.init/step/close` adapter.
2. **Tool / Sandbox**
   - production `ToolGateway` construction and ownership;
   - tool catalog/description and special-token configuration;
   - mapping from tool permissions to a resolved bridge;
   - sandbox profile/session acquisition and workspace binding;
   - typed acquire-vs-execute failure contract from the production executor;
   - Python compatibility executor and artifact export behavior.

When those contracts are available, integration should be a thin composition
adapter. It must not add configuration parsing or backend dispatch to
`common.environment`.

## Standalone development stop line

Environment can continue to evolve independently only for defects inside its
own lifecycle, session, observation, trajectory, sanitization, and workspace
lease semantics. Production composition must now wait for the two contracts
listed above. In particular, placeholder config models, registries, special
token parsers, sandbox selectors, or guessed gateway adapters must not be added
to unblock integration.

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

The real sandbox smoke is opt-in. On A800, Docker/CLI uses the existing
`python:3.11-slim` image because pulling a new Podman image from Docker Hub times
out on the host network.

Latest A800 evidence:

- Environment target suite: 35 passed, 1 skipped;
- real injected CLI/Docker sandbox smoke: 4 passed;
- full Python 3.11 repository suite: 499 passed, 4 skipped;
- Ruff and `git diff --check`: passed;
- dependency scan: production Environment contains no AgentRuntime config,
  tool-registry, special-token parser, or sandbox-backend selector.

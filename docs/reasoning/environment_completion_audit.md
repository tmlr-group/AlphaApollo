# Environment and Trajectory Completion Audit

This audit maps the Environment-owned requirements in `reasoning_branch.md` to
the implementation and executable evidence on `reasoning/environment`.

| Requirement | Implementation | Evidence |
|---|---|---|
| Shared lifecycle protocol | Legacy `Env.init/step/close`; `AgentEnvironment.reset` compatibility alias; explicit CREATED/ACTIVE/TERMINATED/FAILED/CLOSED states | `tests/common/test_environment.py`, `tests/common/environment/test_agent_environment.py` |
| Episode state, observations, history, tool steps, termination | `EnvironmentSession`, `EnvironmentObservation`, ordered Environment events and capture records | Environment unit and trajectory capture tests |
| Separate Solver/Verifier workspace state | Separate Environment sessions plus injected, independently released `WorkspaceLease` objects | `test_factory_acquires_distinct_solver_and_verifier_workspace_leases` and existing isolation tests |
| Agent action to lower-level tool coordination | `CanonicalToolBridge` reuses canonical ingress, catalog, policy, preflight, `ToolRequest`, `ToolResponse`, and injected `ToolExecutor` | Tool success, structured-call, parse/catalog/policy/acquire/timeout/non-zero tests |
| Tool response to observation conversion | Stable tagged response with attempted status, stdout/stderr, exit code, typed stage/code, artifacts, and contamination metadata | Agent Environment and configured toy-tool tests |
| Configurable tools and sandbox selection | Versioned `EnvironmentConfig`, JSON/YAML loader, restricted catalog construction, `EnvironmentComponentRegistry`, executor factories, global/per-tool opaque `SandboxSelection` | `test_configuration.py`; toy selections for `python`, `cli`, and `podman` |
| Config snapshots | Factory-owned immutable snapshot added to the initial model-input capture | `test_factory_config_snapshot_is_persisted_and_readable` |
| Stable resumable run IDs | SHA-256-derived ID keyed by condition, problem ID, and seed | `test_run_id_is_stable_and_keyed_by_condition_problem_and_seed` |
| Full trajectory | Model input/output, raw provider response and usage, tool request/response/error, observation, final output, actor, round, step, termination, artifacts | `test_trajectory_capture.py` and revision trajectory integration test |
| Persistence and reasoning-independent read-back | Existing `TrajectoryStore` plus `TrajectoryEnvironmentEventSink` and `EnvironmentTrajectoryReader` | Environment trajectory tests and Learning read-back smoke |
| Learning does not import Reasoning internals | Reader depends only on Common/Schema contracts | `tests/learning/test_environment_trajectory_readback.py` |
| Ground-truth and credential boundary | Init rejection plus recursive sanitization/redaction and contamination flags before observation or persistence | Ground-truth/credential capture tests |
| Real isolated execution integration | Configured Environment → canonical Python request → existing CLI/Docker sandbox → response → final → trajectory | `test_real_isolated_python_round_trip_is_captured` |

## Ownership boundary

Production concrete tools, execution runtimes, sandbox backends, sandbox profile
catalogs, and workspace implementations remain injected dependencies owned by the
Tool Execution and Sandbox layer. Environment owns their configuration references,
composition seam, lifecycle coordination, observations, and trajectory evidence.
The configurable tests use toy implementations so Environment can be developed and
validated independently.

## Verification

Executed on A800:

```text
Environment/frozen-contract suite: 37 passed, 1 skipped
Real Docker/CLI isolated smoke:    1 passed
Full Python 3.11 repository suite: 497 passed, 4 skipped
Ruff (Environment + new tests):    passed
git diff --check:                  passed
```

The four default skips include opt-in/external integration tests. The isolated
sandbox smoke was run separately with its opt-in environment variable enabled.
Rootless Podman was installed and healthy, but pulling a new Python image from
Docker Hub timed out on the host network; the equivalent existing Docker image was
used for the required real isolated-container evidence.

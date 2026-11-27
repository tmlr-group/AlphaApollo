# Robotics Planning and Evaluation

Profile-resolved robotics episode planning, single-episode execution control,
method adapters, evidence manifests, accounting, and metric aggregation.

## Module map

### Episode controller (`controller.py` facade)

`controller.py` is the stable public facade for executing one profile-resolved
robot evaluation Episode. It owns no YAML, Suite scheduling, persistence, or
reporting. Its implementation lives in the sibling private package
`_controller/`:

| Module | Owns |
| --- | --- |
| `controller.py` | Stable re-export facade and `__all__` surface for callers and tests (also exposes `iterate_robot_episode` and monkeypatch-compatible `signal`, `uuid4`, and `_project_policy_evidence` hooks). |
| `_controller/__init__.py` | Package overview and `resolve_override` hook resolution for facade-compatible test patches. |
| `_controller/schemas.py` | Public enums (`EpisodeValidity`, `EpisodeOutcome`, `EpisodeFailureStage`, `DriverStopReason`, `ActionPhase`), immutable contracts (`EpisodeSpec`, `DriverRequest`, `DriverDecision`, `ActionEvidence`, `ActionAttemptEvidence`, `DriverAttemptEvidence`, `EpisodeResult`), method protocols, and internal fault/phase state types. |
| `_controller/deadline.py` | POSIX wall-clock deadline arming/disarming (`run_with_episode_deadline`), model-call clock pausing (`_pausing_model_call_clock`), and wall-time budget evidence. |
| `_controller/validation.py` | Formal reset provenance auditing, backend step/observation/terminal invariant checks, public `DriverRequest` projection, auditable method-budget validation, and shared backend terminal classification. |
| `_controller/phases.py` | Interactive (`_run_interactive_phase`) and decision-mode (`_run_decision_phase`) execution loops, agent outcome/stop-reason mapping, and policy ledger projection (`_project_policy_evidence`). |
| `_controller/runner.py` | `run_robot_episode`, `iterate_robot_episode`, reset validation, settling action execution, and post-settling action-capability preflight. |

### Other modules in this package

| Module | Owns |
| --- | --- |
| `__init__.py` | Canonical robotics inference and evaluation re-export surface. |
| `interaction.py` | Post-settling `EpisodeInteraction` policy ledger and attach-only `ControllerBackendProxy`. |
| `evaluator.py` | Multi-episode `RoboticsEvaluator` execution loop, retry policy, and `RunScopedVLAAdapter`. |
| `manifests.py` | Episode evidence payload construction, validation, projection, and run manifests. |
| `accounting.py` | Execution boundary and resource accounting projections over persisted episode evidence. |
| `metrics.py` | Schedule-level robotics metric aggregation (`RoboticsMetrics`, `aggregate_robotics_metrics`). |
| `planning.py` | Prepared dataset row loading and deterministic `EpisodeSpec` plan generation. |
| `profile.py` | Canonical `RobotEvaluationProfile` / `RobotSuiteProfile` definitions and digests. |
| `robodojo.py` | RoboDojo native finalization and episode verification helpers. |
| `verification.py` | Online stop-review verification state and checks. |
| `methods/` | Evaluation method adapters (`direct.py`, `replay.py`, and `agentic.py` facade over `_agentic/`). |

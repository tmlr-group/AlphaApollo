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
| `controller.py` | Stable re-export facade and `__all__` surface for callers and tests (also exposes `iterate_robot_episode`). |
| `_controller/__init__.py` | Package overview. |
| `_controller/schemas.py` | Public enums (`EpisodeValidity`, `EpisodeOutcome`, `EpisodeFailureStage`, `DriverStopReason`, `ActionPhase`), immutable contracts (`EpisodeSpec`, `DriverRequest`, `DriverDecision`, `ActionEvidence`, `ActionAttemptEvidence`, `DriverAttemptEvidence`, `EpisodeResult`), method protocols, and internal fault/phase state types. |
| `_controller/deadline.py` | POSIX wall-clock deadline arming/disarming (`run_with_episode_deadline`), model-call clock pausing (`_pausing_model_call_clock`), and wall-time budget evidence. |
| `_controller/validation.py` | Formal reset provenance auditing, backend step/observation/terminal invariant checks, public `DriverRequest` projection, auditable method-budget validation, and shared backend terminal classification. |
| `_controller/phases.py` | Interactive (`_run_interactive_phase`) and decision-mode (`_run_decision_phase`) execution loops, agent outcome/stop-reason mapping, and policy ledger projection (`_project_policy_evidence`). |
| `_controller/runner.py` | `run_robot_episode`, `iterate_robot_episode`, reset validation, settling action execution, and post-settling action-capability preflight. |

### Manifests and episode evidence (`manifests.py` facade)

`manifests.py` is the stable public facade for immutable run manifests, schema-v5
episode evidence serialization, and pure resume validation. Its implementation lives
in `_manifests/`:

| Module | Owns |
| --- | --- |
| `manifests.py` | Stable re-export facade for manifest and episode-evidence contracts. |
| `_manifests/schema.py` | Schema version constants, canonical JSON encoding, and scalar predicates. |
| `_manifests/models.py` | Immutable contracts (`EvaluationEvidence`, `EpisodeProjection`, `EpisodeEvidenceRejection`). |
| `_manifests/identity.py` | Location-free `RoboticsRunManifest` and episode/plan digest helpers. |
| `_manifests/payload.py` | Live `EpisodeResult` serialization (schema-v5 payload) and in-memory projection. |
| `_manifests/ledgers.py` | Action/driver ledger verification and observation replay consistency checks. |
| `_manifests/stop_semantics.py` | Wall-time budget accounting and driver/interactive stop-semantics validation. |
| `_manifests/validation.py` | Persisted schema-v5 episode evidence validation and cache projection. |

### Evaluation methods (`methods/` and `_agentic/_session/`)

| Module | Owns |
| --- | --- |
| `methods/direct.py` | Direct VLA policy evaluation method adapter. |
| `methods/replay.py` | Deterministic recorded-action replay method adapter. |
| `methods/agentic.py` | Stable public facade for runtime-neutral Agentic robotics evaluation methods, backed by `methods/_agentic/`. |
| `methods/_agentic/grants.py` | Evaluation tool grant vocabulary and validation. |
| `methods/_agentic/vla_provider.py` | Episode-scoped VLA inference with timeout and fatal quarantine. |
| `methods/_agentic/finish_environment.py` | Typed `finish` STOP boundary for evaluation Agents. |
| `methods/_agentic/outcome.py` | `AgenticRunOutcome`, `AgenticRunFailure`, and context-exhaustion stop helpers. |
| `methods/_agentic/idle_fallback.py` | Opt-in harness handoff from an idle Agent to VLA for the remainder of an Episode. |
| `methods/_agentic/session.py` | Thin facade over `methods/_agentic/_session/` (`session.py`, `specs.py`, `services.py`, `environment.py`, `episode.py`, `memory.py`, `workspace.py`) for run/episode lifecycle, tool specs, external service detachment, memory keying, and per-episode Podman workspaces. |
| `methods/_agentic/workflow_session.py` | Episode-local tools and budget shared by sequential Workflow stages. |
| `methods/_agentic/runner.py` | Execution adapters that run one Agent trajectory per controller interaction (`AgentEpisodeRunner`, `RuntimeAgentEpisodeRunner`, `AgenticEvaluationMethod`). |

### Other modules in this package

| Module | Owns |
| --- | --- |
| `__init__.py` | Canonical robotics inference and evaluation re-export surface. |
| `interaction.py` | Post-settling `EpisodeInteraction` policy ledger and attach-only `ControllerBackendProxy`. |
| `evaluator.py` | Multi-episode `RoboticsEvaluator` execution loop, retry policy, and `RunScopedVLAAdapter`. |
| `accounting.py` | Execution boundary and resource accounting projections over persisted episode evidence. |
| `metrics.py` | Schedule-level robotics metric aggregation (`RoboticsMetrics`, `aggregate_robotics_metrics`). |
| `planning.py` | Prepared dataset row loading and deterministic `EpisodeSpec` plan generation. |
| `profile.py` | Canonical `RobotEvaluationProfile` / `RobotSuiteProfile` definitions and digests. |
| `robodojo.py` | RoboDojo native finalization and episode verification helpers. |
| `verification.py` | Online stop-review verification state and checks. |

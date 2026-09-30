# Independent Robotics application

PR #583 follows [the application-boundary proposal](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5886551761). Robotics owns its CLI/API, configuration, composition, records, reporting, and episode memory handoff. The general Workflow runner no longer selects a Robotics execution mode.

## Execution and ownership

`python -m alphaapollo.workflows.robotics` loads a `RoboticsRunConfig`, validates resources before acquisition, and calls the Robotics evaluator. The evaluator and controller own scheduling, reset, settling, action budgets, authoritative outcomes, and episode evidence.

The method is Direct, single Agent, or a configured Workflow. A Workflow calls the shared `WorkflowExecutor`, which invokes shared `AgentRuntime` instances with stage environments borrowing the same controller-owned episode. Stage transitions do not reset the simulator or acquire another policy. Verifiers inspect evidence; neither a verifier nor an agent's success claim replaces the backend outcome. Ensemble replicas each own separate resources and episodes.

There is no AgentRuntime wrapping an entire Workflow. Runtime, verifier, tool-grant and cleanup builders remain shared with Math and Bio in `workflows/_resources/`; graph execution stays in `workflows/executor.py`. Simulator and provider implementations remain in Common, evaluation methods in Reasoning. This migration does not change Math/Bio defaults, the shared Workflow topology schema, training, or the pinned VERL revision.

## CLI and Python API

```bash
python -m alphaapollo.workflows.robotics --config examples/robotics/configs/runs/libero_openpi_pi05_agentic.yaml --set execution.coverage.rollouts='[0]'
python -m alphaapollo.workflows.robotics report RUN_DIRECTORY --output REPORT_DIRECTORY
```

The CLI retains repeatable `--set A.B=VALUE`, `--workdir`, `--no-resume`, and `--quiet`. Configuration/input errors exit 2, cancellation exits 130, and unavailable measurements or ensemble abstentions exit 1. A valid zero-success measurement is distinct from absent/invalid evidence.

```python
from alphaapollo.workflows.robotics import load_robotics_run_config, run_robotics_evaluation

config = load_robotics_run_config("run.yaml")
report = run_robotics_evaluation(config)
```

`workflows.robotics` also exposes `RoboticsRunConfig`, `RoboticsRecord`, composition, planning, verified episode readback, and offline reporting. Private implementation owners are `_robotics/config.py`, `resources.py`, `run.py`, `records.py`, `report.py`, and `memory.py`.

## Configuration and migration

| Previous configuration/API | Current contract |
| --- | --- |
| General runner with `execution.mode: robotics_evaluation` | Dedicated Robotics CLI/API; top-level `version: 2`; remove `execution.mode` |
| General `mode: workflow` with `environment.type: robotics` | Dedicated Robotics configuration with an optional `workflow` graph and `driver.type: agent` |
| Task-owned robot Environment factory in general resources | Controller owns each episode; stages borrow its Environment |
| `environment.options.providers.vla` | Top-level `policy` for operator-owned diagnostic services, or `deployment` for the managed/verified deployment protocol |
| Environment-owned model/action budgets | `driver.options.max_turns`, `max_vla_actions`, `tool_timeout_s`; physical rules remain in `evaluation_profile` |
| General records/report helpers for Robotics | Public `workflows.robotics` API; domain implementation in `_robotics` |
| `python -m alphaapollo.workflows.report` | `python -m alphaapollo.workflows.robotics report` |

The old runners reject Robotics configuration; they do not forward execution. Full run recipes use configuration version 2; embedded/shared Workflow graphs remain version 1. Scope and coverage are explicit, independent of generic sample/seed loops. Native task streams require freshly prepared harness-compatible datasets, including #585's split between public instructions and private reset payloads.

`policy` and `deployment` are mutually exclusive. `policy` supports MCP, scripted test providers, and native RoboDojo OpenPI. Operator-owned services and generic remote backends are diagnostic-only; a configuration label cannot establish checkpoint or simulator provenance. MCP native action layouts must be declared and checked against live backend capabilities before inference/actions. Synchronous MCP prediction failures permit another model request; timeouts or uncertain asynchronous failures quarantine the run-owned adapter and never replay an action. Direct methods still require their profile's complete fixed action chunk; agent methods can consume bounded partial operator-policy chunks.

A Workflow without `vla_act` needs no policy/deployment. Perception is selected through `driver.options.perception` and validated against tool grants. `control_arm` and VLA can share the same native RoboDojo episode. The migrated `robodojo_gpt_hybrid.yaml` additionally requires `APOLLO_ROBODOJO_TASK_ID`; `APOLLO_ROBODOJO_ROLLOUT_INDEX` defaults to zero.

## Persistence and compatibility

Robotics emits its own `RoboticsRecord` envelope at result schema version 8. Its reader also accepts historical version 7 Robotics records with valid manifests, evidence and projections. Older envelopes cannot be used to bypass evidence validation. General `RunRecord` remains version 7 and retains historical ordinary-result reads. Configuration/digest changes invalidate incompatible resume identity rather than silently reusing a previous run.

Episode readback can relocate evidence only through its explicit read-only relocation contract; resume remains strict. Reports retain rejected/missing evidence and undefined rates. Memory learns only from the durable episode outcome after persistence, and read-only diagnostics never settle pending writes. Partial construction, cancellation and normal completion unwind run-owned resources; stages cannot close shared policy/backend ownership.

Live benchmark quality and checkpoint qualification are separate from regression success. Native LIBERO smoke tests exercise reset/actions/cleanup; mocked policy and external-agent fixtures do not establish RoboCasa/RoboDojo or model performance.

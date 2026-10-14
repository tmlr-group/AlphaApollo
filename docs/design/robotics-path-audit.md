# Robotics execution paths after the application migration

The governing boundary is [the independent Robotics application](robotics-application.md), implementing [lsy818's PR #583 proposal](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5886551761).

| Path or capability | Current owner and disposition |
| --- | --- |
| General `robotics_evaluation` dispatch | Removed from `workflows/run.py`; use `workflows.robotics` CLI/API |
| General Workflow with a task-owned Robotics Environment | Removed from `workflows/resources.py`; `_robotics/environment.py` deleted; config is rejected before acquisition |
| Robotics config | Independent `RoboticsRunConfig`, version 2, in `_robotics/config.py` |
| Episode execution | Existing Reasoning evaluator/controller; one physical episode shared by its method's stages |
| Direct VLA | Existing direct-policy method; no Workflow is constructed |
| Agent VLA and Agent-only control | Shared `WorkflowExecutor` calls shared AgentRuntime implementations; `_robotics/workflow.py` binds every Agent method to the live episode |
| Default Agent configuration | `workflow: null` plus driver runtime/prompt is normalized to one Agent node before composition; preserves episode-ending `finish`, Agent budget, tools and prompts |
| Explicit multi-stage Workflow | Same executor and runtime composition, with shared stage resources, stage-ending `finish` and a total Environment-interaction budget |
| MCP VLA and perception | `_robotics/providers.py`; top-level diagnostic `policy` and driver perception; native action capability checks retained |
| No-VLA Workflow | Supported with provider-free grants through the dedicated composer |
| Generic remote backend | `_robotics/backends.py`; diagnostic-only, with controller-owned reset and cleanup |
| LIBERO/Pro and RoboCasa | Harness task streams and prepared private payloads from #585; old fixed-scene/task-owned routes stay retired |
| RoboDojo | Managed Agent diagnostic execution retains the default single-node configuration and rejects explicit graphs; operator-owned hybrid policy/worker recipe retains native dual-arm action semantics |
| Records, offline reports and memory handoff | `_robotics/records.py`, `report.py`, `memory.py`; public entry points in `workflows.robotics` |
| Common RobotEnvironment/tool executors | Retained reusable stage interfaces; no general-runner Robotics composition branch |
| Shared runtime, verifier and lifecycle builders | `_resources/`; retained for Math, Bio and Robotics without domain dispatch |
| Shared memory projections | `memory/robotics.py` and `memory/unified.py`; episode persistence belongs to `_robotics/memory.py` |

No compatibility shim executes an old Robotics route. Migrate configurations and imports using the [migration table](robotics-application.md#configuration-and-migration). Historical documents describe their original checkpoints, not additional supported entry points.

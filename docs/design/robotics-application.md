# Independent Robotics application

PR #583 follows [the application-boundary proposal](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5886551761). Robotics owns its CLI/API, configuration, composition, records, reporting, and episode memory handoff. The general Workflow runner no longer selects a Robotics execution mode.

## Execution and ownership

`python -m alphaapollo.workflows.robotics` loads a `RoboticsRunConfig`, validates resources before acquisition, and calls the Robotics evaluator. The evaluator and controller own scheduling, reset, settling, action budgets, authoritative outcomes, and episode evidence.

Direct VLA keeps its existing direct-policy method. Every Agent method, including Agent VLA and Agent-only control, calls the shared `WorkflowExecutor` through `RoboticsWorkflowMethod`. The default is one Agent node; an explicit graph adds stages through the same executor and runtime builder. Shared `AgentRuntime` instances receive environments attached to the controller-owned episode. Stage transitions do not reset the simulator or acquire another policy. Verifiers inspect evidence; neither a verifier nor an agent's success claim replaces the backend outcome. Ensemble replicas each own separate resources and episodes.

Existing Agent recipes may retain `workflow: null`, `driver.options.runtime`, and `driver.options.system_prompt`. Composition normalizes that shorthand to the `robotics_agent` Workflow, with one `agent` role and output node, before building resources. It is not a Runtime-only execution path. This default preserves the existing prompt, tool grant, Agent turn budget, reviewed VLA controls, image frame, and episode-ending `finish` behavior. Explicit multi-stage graphs retain their stage-ending `finish` and total Environment-interaction budget. Direct VLA uses `workflow: null` without constructing a Workflow.

`RuntimeAgentEpisodeRunner` remains a public low-level compatibility API and diagnostic helper. The Robotics application composer does not use it; all configured Agent runs use `RoboticsWorkflowMethod`.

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
| General `mode: workflow` with `environment.type: robotics` | Dedicated Robotics configuration with `driver.type: agent`; one-node Workflow by default, or an explicit `workflow` graph |
| Task-owned robot Environment factory in general resources | Controller owns each episode; stages borrow its Environment |
| `environment.options.providers.vla` | Top-level `policy` for operator-owned diagnostic services, or `deployment` for the managed/verified deployment protocol |
| Environment-owned model/action budgets | `driver.options.max_turns`, `max_vla_actions`, `tool_timeout_s`; physical rules remain in `evaluation_profile` |
| General records/report helpers for Robotics | Public `workflows.robotics` API; domain implementation in `_robotics` |
| `python -m alphaapollo.workflows.report` | `python -m alphaapollo.workflows.robotics report` |

The old runners reject Robotics configuration; they do not forward execution. Full run recipes use configuration version 2; embedded/shared Workflow graphs remain version 1. Scope and coverage are explicit, independent of generic sample/seed loops. Native task streams require freshly prepared harness-compatible datasets, including #585's split between public instructions and private reset payloads.

`policy` and `deployment` are mutually exclusive. `policy` supports MCP, scripted test providers, and native RoboDojo OpenPI. Operator-owned services and generic remote backends are diagnostic-only; a configuration label cannot establish checkpoint or simulator provenance. MCP native action layouts must be declared and checked against live backend capabilities before inference/actions. Synchronous MCP prediction failures permit another model request; timeouts or uncertain asynchronous failures quarantine the run-owned adapter and never replay an action. Direct methods still require their profile's complete fixed action chunk; agent methods can consume bounded partial operator-policy chunks.

A Workflow without `vla_act` needs no policy/deployment. Perception is selected through `driver.options.perception` and validated against tool grants. `control_arm` and VLA can share the same native RoboDojo episode. The migrated `robodojo_gpt_hybrid.yaml` additionally requires `APOLLO_ROBODOJO_TASK_ID`; `APOLLO_ROBODOJO_ROLLOUT_INDEX` defaults to zero.

All Agent recipes resolve robot capabilities through
`_resolve_agent_capabilities` in `_robotics/methods.py` and use one Workflow
composition path. Validation checks effective grants, benchmark restrictions and
provider dependencies before resource acquisition. The default single-node
Workflow uses the existing `AgentEpisodeSession`; explicit graphs use
`WorkflowEpisodeSession` to share tools and budgets across stages. Roles retain
their individual tool subsets; changing orchestration does not grant a robot new
capabilities. Reviewed-control and image-frame options remain contracts of the
default single-node configuration. Managed RoboDojo accepts that default but
continues to reject explicit Workflow graphs; this change does not add managed
RoboDojo multi-stage support.

## Persistence and compatibility

Robotics emits its own `RoboticsRecord` envelope at result schema version 8. Its reader also accepts historical version 7 Robotics records with valid manifests, evidence and projections. Older envelopes cannot be used to bypass evidence validation. General `RunRecord` independently uses version 8 to preserve selected Math verification evidence and retains historical ordinary-result reads from versions 4–7, including main's version 5 verification field. Missing historical verification remains unknown and produces no official benchmark score. Configuration/digest changes invalidate incompatible resume identity rather than silently reusing a previous run. Default Agent method identities now record Workflow orchestration and the normalized graph digest, distinguishing their execution architecture from historical Runtime-only records. Historical records remain readable under the existing evidence contract; Agent evaluation still rejects `execution.resume: true`.

Episode readback can relocate evidence only through its explicit read-only relocation contract; resume remains strict. Reports retain rejected/missing evidence and undefined rates. Memory learns only from the durable episode outcome after persistence, and read-only diagnostics never settle pending writes. Partial construction, cancellation and normal completion unwind run-owned resources; stages cannot close shared policy/backend ownership.

Live benchmark quality and checkpoint qualification are separate from regression success. Native LIBERO smoke tests exercise reset/actions/cleanup; mocked policy and external-agent fixtures do not establish RoboCasa/RoboDojo or model performance.

## Validation of the application migration (2026-10-01)

Production code is `48793d5e`; full CPU candidate `ac30cfd7` additionally scopes a fake-backend bridge fixture to supported tools. Merge `c11db31e` preserves concurrent PR update `c1c8bdbd` and adds its body-control regression; production code and examples are identical to the full-suite candidate. Latest integrated main is `d10ccafb`, demo/robotics is `4d8f0c80`. The VERL pin and other gitlinks are unchanged by this follow-up.

Manual checks used macOS Python 3.14.6 locally and the existing Python 3.11.14 dev/Bio/harness and native environments on A100. The server snapshot matched all 1,470 candidate source files by SHA-256; pinned harness/OpenPI dependencies were verified. CPU tests disabled CUDA. Native tests used LIBERO/EGL and a local MCP service with scripted model/policy output.

| Check | Result |
| --- | --- |
| `python -m pytest -q -ra --tb=short -p no:cacheprovider --ignore=tests/learning tests` | 5,534 passed, 86 skipped; 245.48 s, A100 |
| `ALPHAAPOLLO_RUN_LIBERO_WORKFLOW_SMOKE=1 ALPHAAPOLLO_RUN_LIBERO_MCP_SMOKE=1 python -m pytest -q -ra tests/workflows/test_robotics_mcp_actions.py tests/workflows/test_robotics_workflow_libero.py tests/common/execution/robotics/test_libero_protocol.py` | 18 passed; 128.81 s, A100 native |
| `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=third_party/vla-evaluation-harness/src python -m pytest -q --tb=short -p no:cacheprovider --import-mode=importlib tests/workflows tests/examples/robotics tests/reasoning/robotics tests/common/execution/robotics tests/common/execution/tools tests/common/environment tests/common/generation/vla --ignore=tests/common/execution/tools/bio` | 2,796 passed, 233 skipped; 67.93 s, local |
| `python -m pytest -q --tb=short -p no:cacheprovider --import-mode=importlib tests/reasoning/runtime/test_external_bridge.py tests/reasoning/runtime/test_gpt6_review_episode.py` | 50 passed, 4 skipped; 5.61 s, local |
| `python -m pytest -q tests/common/execution/robotics/test_control_body.py` after concurrent merge | 14 passed; 0.41 s, local |
| `ruff check alphaapollo tests examples/robotics` and `ruff format --check alphaapollo tests examples/robotics` | Passed; 835 Python files |
| `python -m alphaapollo._schema_export` | Passed; no generated changes |
| `python -m compileall -q alphaapollo tests` | Passed |
| `python -m pip wheel --no-deps --no-build-isolation .` and isolated extracted-wheel CLI/config/result/profile smoke | Passed |
| `git diff --check origin/main HEAD`; main/demo ancestry and gitlink checks | Passed |

Counts from overlapping suites must not be added. CPU skips require optional packages/data, live external agents/services, containers or native integrations; the four opt-in LIBERO/MCP cases passed in the native run. Local socket tests required execution outside the network-restricted sandbox. Earlier failures in `--set` migration, reviewed-body session ownership and stale bridge-fixture grants were corrected before the final results above.

Not rerun: Learning/distributed training, real RoboCasa/RoboDojo simulation, live model quality or formal checkpoint qualification. Native smoke validates transport, reset, actions, evidence and cleanup rather than benchmark performance. Historical checkpoint counts apply only to their documented revisions.

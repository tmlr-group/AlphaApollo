# Robotics path decisions for PR #583

Scope: main `a3be42c14780a252b15e3eb492ad4f03c52eab6c` compared with PR head
`405b5c00d68e3041bc9eb74be5d4218d03e4778d`, plus the review fixes described below.
The inventory is updated through the direct Workflow refactor and its final
integration/retirement pass and the latest `demo/robotics` integration (#585 and
#578). Ordinary Math Workflows, public result schemas,
and the single shared Episode contract are preserved.

## The two retained execution contracts

| Path | Current consumer and behavior | Decision |
| --- | --- | --- |
| Ordinary Workflow with `environment.type: robotics` | `workflows.resources.compose_resources` binds its task-owned Environment factory to native/external runtimes. `_robotics/environment.py` acquires only providers granted by that task; supports operator-owned MCP policy/perception services, direct semantic tools without a VLA deployment, and the generic remote backend. | Retain as the generic task-owned Environment integration. It does not require an evaluation profile or the OpenPI deployment protocol, and is not an evaluator implementation. The native/external runtime consumers and ordinary resource-composition regressions remain active. |
| `execution.mode: robotics_evaluation` | `workflows.main` dispatches to `workflows.robotics`; `_robotics/resources.py` assembles `RoboticsEvaluator`, controller, and Direct/Agentic/Workflow methods. Current runnable LIBERO/RoboCasa configurations use this path. | Retain as the canonical scored robotics run. Controller owns reset/settling, authority, action budgets, evidence, and stage-shared Episode lifetime. |

LIBERO/Pro's #585 migration replaces legacy episode rows with v2 task streams.
Their resets are now scheduled by the evaluator, and the ordinary task composer
rejects those stream rows before resource acquisition. Regenerate prepared data
and use the evaluation presets. The generic remote/custom MCP route remains;
real LIBERO/MCP integration is tested with an explicit Controller-owned session.
RoboDojo #578 adds fresh worker/policy ownership per evaluated episode, plus a
separate single-task diagnostic recipe; a budget cutoff is censored evidence,
not native task failure. Its dual-arm tool catalog is preserved in both routes.

The first path cannot stand in for the second: creating an Environment for each
Agent task does not establish a shared physical Episode across stages. Conversely,
requiring evaluation composition for all Environment users would remove the
operator-owned generic MCP/remote integration or require a new adapter for it.
The old ordinary-demo files are no longer present; tests alone are not evidence
of deployed external users. The retention decision is based on these distinct
current production entry-point contracts, not a claim about unknown users.
The [MCP binding recipe](robotics-action-capabilities.md#ordinary-workflow-mcp-policy-binding)
and composition tests cover the retained ordinary path. Future consolidation must
explicitly migrate these capabilities before retiring its composition entry.

## Main implementation inventory

The rows cover the main-side robotics packages, workflow binding, data producers,
and example entry points. Retained library primitives each have a named current
consumer rather than a second evaluator merely kept for compatibility.

| Main surface | Current consumer / replacement | Decision and migration |
| --- | --- | --- |
| `common/environment/robotics/{environment,projection}.py` | Ordinary task factory; controller-owned Agentic/Workflow stage Environment; observation/tool feedback and finalization. | Retain the common Environment and projection contract. Evaluation stages borrow an existing Episode; ordinary tasks own their Episode. |
| `common/execution/robotics/{protocol,schemas,geometry}.py` | All backends, `BackendRobotEpisode`, controller/interaction, semantic tools and observation projection. Geometry is consumed by live LIBERO and RoboCasa grounding. | Retain canonical records/protocols and geometry, shared by both execution paths. |
| `backends/fake.py` | Offline config composition and deterministic controller, tool, cleanup and failure-path regressions. | Retain a deliberately constructed backend; do not report its results as native validation. |
| `backends/libero/` | Ordinary `_libero_robot_backend` and evaluation backend factories; current LIBERO/LIBERO-Pro run presets. | Retain one harness-backed adapter, including native reset identity, live controller facts, and recorded action evidence. Source/task binding, protocol checks and observation projection have separate owners within the package. |
| `backends/remote.py` | `_remote_robot_backend` ordinary Environment composition constructs `RemoteBackend` with `HttpRobotRpcTransport`. | Retain generic RPC/backend boundary; it is not replaced by the harness-specific session protocol. Generic remote backends do not yet publish the optional native capability contract. |
| `backends/recording.py` | LIBERO and RoboCasa backends create `EpisodeRecorder`; inspection and video workflows consume its files. | Retain per-native-step recording. Agent transcripts cannot reconstruct all steps inside one tool call. |
| Ordinary Workflow `backend.type: robocasa` constructor branch | Prepared OpenPI task streams require instructions sampled at reset, which the ordinary task-owned Environment cannot bind. The evaluation composer already supplies the supported lifecycle. | Removed during final cleanup. Ordinary validation and construction reject this built-in route before acquisition with migration guidance: use `execution.mode: robotics_evaluation` and regenerate old fixed-scene data. Evaluation retains `_robocasa_robot_backend` and `RoboCasaBackend`; generic fake/remote benchmark metadata is not retired. |
| Old monolithic `backends/robocasa.py` | Replaced by `backends/robocasa/`, which implements the pinned harness task-stream protocol and keeps `RoboCasaBackend` as the canonical public name. | Old implementation already removed. Reprepare fixed-scene data for the harness and use `robotics_evaluation`; old fixed-scene rows and ordinary OpenPI task-stream execution are explicitly rejected. See [harness migration](../environments/robotics-harness.md). |
| `common/execution/tools/robotics/{vla,perception,inspection,primitives}.py` and exports | Common `build_robotics_tool_executors` serves ordinary Environment and Agentic evaluation tools; VLA, perception, geometry and direct primitives have active grants/config consumers. | Retain tool semantics under one builder. Do not replace world-frame primitives with a same-width but differently framed action layout. |
| `common/execution/tools/robotics/mcp.py` | Ordinary VLA and perception factories; evaluation perception binding. | Retain provider adapters and owned transport. MCP VLA now accepts explicit validated action semantics. Built-in backend compositions with a VLA grant require them; live matching remains before the handler. |
| `_shared.py` private `proprio_view` / `proprio_value` | No callers remain. Tools consume `PublicRobotProprioception` from the canonical observation projection. | Removed in these review fixes; no public package export or stored schema changes. |
| Main robotics blocks in `workflows/resources.py` | Now owned by `_robotics/{backends,providers,environment}.py`; public resources API delegates to them. | Retain one ordinary resource implementation, not an old parallel block. Evaluation reuses backend/provider/tool owners where the contracts match. |
| `workflows/memory/robotics.py` | The memory adapter registry selects `RoboticsMemoryAdapter`; evaluation adds episode handoff/persistence through `workflows/memory/episode.py`. | Retain memory preparation/projection. These are different evidence entry points, not competing robot controllers. |
| `data_preprocess/robotics/{prepare_libero,prepare_liberopro}.py` | Prepared-data commands, evaluation input loaders, examples, and provenance checks. | Retain producer APIs; LIBERO checkout/provenance/row internals now share `_prepare_libero`. |
| `prepare_robocasa.py`, snapshot generator, old full-scene snapshot | Current preparation emits official task-stream metadata; pinned target snapshot scopes the supported task set. | Retain current producers. Old fixed-scene snapshot is already removed; regenerate rather than reuse its rows. |
| `examples/robotics/run_libero_demo.py`, `configs/{libero_demo,robocasa_demo}.yaml`, demo input pairs | `run_libero.py`, `run_libero.sh`, `configs/runs/*`, and prepared datasets. | Already removed; migrate to evaluation presets and prepared data. No fallback launches the retired demos. |
| `services/{vla_server,pi05_vla_server,serve_local,stop_local}` | Packaged OpenPI service and managed/external deployment; SAM3 has a separate perception service. | Already removed. Use the supported OpenPI WebSocket deployment, not an emulation of the old VLA MCP launcher. Retained generic MCP VLA is for separately supplied services. |
| `services/{sam3_server,sam3_hf_server}.py` | `sam3_hf_server.py` delegates to the packaged SAM3 service; `sam3_server.py` is a documented transport-only fixture with no detections. Evaluation/ordinary perception consumers remain. | Retain distinct launch modes; perception is not replaced by the VLA deployment. |
| `demo/adapters/vla_view.py` and bundled VLA cases | Demo content/visualization consumers. | Retain presentation artifacts; they do not execute a second robotics pipeline. |

## Retired branch-local APIs and unused scoring

`WorkflowAgentEpisodeRunner` was introduced by this PR, not inherited from main.
After direct Workflow composition replaced its whole-graph binding, only stage
tests and facade exports referenced it. The final cleanup removes that class,
its `_agentic/workflow_runner.py` module and the obsolete exports. The tests use
`WorkflowEpisodeSession` directly; `RuntimeAgentEpisodeRunner` remains the active
single-Agent adapter. Branch-local Python callers must migrate to an explicit
`with session.episode(interaction) as episode:` scope and complete the resulting
trajectory with `episode.complete(result)`, or use configured Workflow composition.
No serialized record or configuration field changes with this retirement.

`reasoning/robotics/chain_metrics.py` was also added by this PR. Only its own
unit tests imported it; no current CALVIN backend, evaluator, CLI or report
produced/consumed `ChainOutcome` or its scoring records. The unused module and
its isolated tests are removed rather than presenting a second, unconnected
scoring API. CALVIN evaluation remains deferred under the existing roadmap;
there is no substitute scorer to migrate to. The data preparation CLI, private
preparer, provenance, and pinned sources remain supported independently.

The subsequent [direct Workflow method refactor](robotics-workflow-method.md)
removes the whole-graph `AgentRuntime` wrapper. It preserves phase evidence,
budget distinctions, early success, failure latches, thread-affine cleanup, and
memory finalization. Its focused commits also extract controller phases and
feedback image projection, reuse resolved composition records, and resolve the
episode tool catalog once. The validation below records the earlier review-fix
baseline; final refactor and cleanup results are recorded in the linked design and PR.

## Regression baseline

`tests/workflows/test_robotics_mcp_actions.py` tests the public ordinary resource
composition, missing/malformed declarations before acquisition, compatible VLA
calls, same-width semantic mismatches before prediction, and resource closure.
An explicitly enabled native LIBERO/local MCP smoke covers the same positive and
negative path with scripted policy actions. Native Workflow/controller baselines
remain in `test_robotics_workflow_libero.py` and the Workflow, controller, tools,
and Agentic tests. Run summaries must distinguish executed checks, optional skips,
constructed fixtures, real transport/simulator, and real model inference.

## Validation record (2026-09-29)

The review fixes were tested from an isolated Linux checkout whose 29 changed
files matched the locally committed content by SHA-256. The harness was built
from its pinned checkout; native LIBERO configuration pointed at the pinned
sources. No third-party revision was changed.

| Check | Result |
| --- | --- |
| `python -m pytest -q -ra --import-mode=importlib --ignore=tests/learning` | 5,756 passed, 52 skipped on Python 3.11. |
| `python -m pytest -q tests/learning` in the existing learning environment | 157 passed, 1 skipped on Python 3.12; the installed verl revision matches the repository pin. |
| `ALPHAAPOLLO_RUN_LIBERO_MCP_SMOKE=1 ALPHAAPOLLO_RUN_LIBERO_WORKFLOW_SMOKE=1 python -m pytest -q -s --import-mode=importlib tests/workflows/test_robotics_mcp_actions.py tests/workflows/test_robotics_workflow_libero.py` | 14 passed in each of the existing and freshly installed locked environments, including four native LIBERO cases using EGL and two real loopback MCP cases. |
| `uv lock --project requirements/robotics --check` | Passed after refreshing project metadata; all 103 locked package versions and sources are unchanged. |
| Documented `bash requirements/install.sh robotics --env libero` into a fresh Python 3.11 virtual environment, with verification enabled | Passed: frozen dependency installation, compatibility check for 99 installed packages, pinned source/module-origin checks, and real LIBERO reset/observe/step under EGL. |
| Ruff lint/format, schema export, compileall, and `git diff --check` | Passed in the local fix worktree. |

The compatible MCP action produced one service call and one simulator step.
Changing only its declared coordinate frame produced zero service calls and zero
simulator steps. Both Workflow cases shared one reset across two stages, enforced
the policy/agent budgets, and closed the backend and stage Environment.

The native tests use scripted generation/policy actions: they validate actual
simulator and transport behavior, not model quality or a live external CLI/model
service. Optional live service, Podman, external data, and missing optional-package
tests remain skipped; `megatron.bridge` accounts for the learning skip. This was
not a GPU training validation.

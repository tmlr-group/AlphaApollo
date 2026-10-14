# PR #583 review resolution audit

Audited on 2026-10-01 against code/test candidate `a7fab575b7e8e05c64af8d41e6b1b94260435af2`, including all issue comments through [CatWongCoi's tool-grant report](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5924658699). GitHub returned no inline review comments; the only formal review was a Copilot quota notice. This is an implementation/evidence audit, not a claim that every optional integration or benchmark is qualified.

## Latest defect: role-scoped Codex grants

A shared runtime collects the union of its roles' capabilities. Previously `CodexAppServerSession.run()` required every task to have that whole union, so a valid second role with fewer tools failed before process startup.

The constructor now stores allowed capabilities. Each task must grant a subset, and only that subset is published as `dynamicTools`, checked against the Environment catalog, and accepted at dispatch. A role cannot call another role's tool even if the runtime permits it. An out-of-capability grant fails before transport startup; empty task grants are supported.

Evidence:

- [Session implementation](../../alphaapollo/reasoning/runtime/external/agents/codex_app_server.py) and [session regressions](../../tests/reasoning/runtime/test_codex_app_server.py): subset/empty grants, advertised tools, attempted unauthorized calls, and rejection before startup.
- [Real composition/session/socket regressions](../../tests/workflows/test_robotics_codex_grants.py): shared runtime/different grants, shared runtime/identical grants, separate runtimes/different grants, and an unauthorized call from the restricted role. Only the physical backend and Codex process transport are scripted. Tests assert both-stage execution, one episode reset/close, transport cleanup and published grants. `post_termination_grace_s=0` bounds scripted post-finish waiting; this does not change production defaults.
- Before the fix: the new integration file produced 2 failures and 2 passing controls. After the fix: session/integration/example composition tests produced 73 passes. These are execution-contract tests; scripted `finish(status="failure")` does not claim benchmark success.

## Aboriginer's original 13 items

Source: [original numbered review](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5868404999). Paths below are repository-relative; “resolved” means the current code addresses the requested behavior or refactor.

| Item | Disposition | Implementation and regression evidence |
| --- | --- | --- |
| 1. Outdated Robotics lockfile | Superseded installation contract | #585 replaced the old host lock/install path with the pinned harness/container installation flow in `requirements/robotics/install.sh`. `tests/installation` checks the current flow. A fresh container build is outside this audit; the removed lockfile's old command is no longer an acceptance check. |
| 2. MCP VLA action capabilities | Resolved | `_robotics/providers.py` validates `action_layout`; `tests/workflows/test_robotics_policy.py` and `test_robotics_mcp_actions.py` cover provider/session compatibility. Native LIBERO/MCP is checked separately below. |
| 3. Owned Environment catalog forwarding | Resolved | `_resources/environment.py` forwards `tool_specs()`. `tests/workflows/resources/test_environment_catalog.py` exercises real composition and preserves absent, empty and dynamic catalogs. |
| 4. Initial image lifetime | Resolved | `external/agents/codex.py` clears initial attachments after each retry loop in `finally`. `test_external_codex.py` covers consecutive runs, retries and failures. |
| 5. Bounded app-server cleanup | Resolved | The transport reader owns stdout and uses nonblocking reads; shutdown bounds process waits and reader joins. `test_codex_app_server.py` includes real detached descendants retaining stdout (including partial lines) and stdin. |
| 6. Ordinary result resume compatibility | Resolved | Ordinary records retain compatible historical versions independently of Robotics schema 8. `tests/workflows/core/test_record_compatibility.py` covers schema-4 resume without model execution and rejects invalid identities/evidence. Robotics readers retain strict historical schema-7 validation. |
| 7. Repeated configuration resolution | Resolved | `_resources/runtime.py` requires a resolved specification for construction and branches on its resource type; Robotics construction/identity reuse resolved method specs. `test_runtime_resolution.py` and `test_robotics_resolution.py` cover shared defaults and resolution. |
| 8. Multiple catalog authorities | Resolved | `external/bridge/mcp_server.py` selects once in `_resolve_tools`; `ResolvedMCPTools` carries the selection to builders. An Environment's empty catalog stays authoritative; Math legacy defaults apply only when a catalog is absent. Environment-catalog, Math compatibility and external-bridge tests cover these distinctions. |
| 9. Controller phases | Resolved | `reasoning/robotics/controller.py` separates `_run_interactive_phase` and `_run_decision_phase`; the outer controller retains finalization. `tests/reasoning/robotics/test_controller.py` covers failure/evidence/cleanup behavior. |
| 10. Record projection/context | Resolved | `_robotics/records.py` shares `_robot_episode_record_fields` between writing and validation, and uses validated `_EpisodeRecordContext`. `test_robotics_records.py` covers independent evidence checks and historical readback. |
| 11. Presentation ownership | Resolved | `common/environment/robotics/projection.py` owns review-proposal image selection and overlay interpretation; Environment retains execution timing/budgets. `test_robot_projection.py` and RobotEnvironment tests cover feedback and review behavior. |
| 12. Backend/imaging reuse | Resolved | `_robotics/resources.py` shares `_native_backend_binding`; both episode owners use `implements_robot_backend` from the protocol module. Backend imaging helpers consolidate PNG/depth/camera handling. Backend-binding, protocol, imaging and lifecycle tests cover acquisition/cleanup and image semantics. |
| 13. Unused helpers/metrics | Resolved | Unused `proprio_view`/`proprio_value` and consumer-free CALVIN metrics are absent. CALVIN data preparation remains a separate supported consumer. The [path audit](robotics-path-audit.md) identifies retained capabilities. |

## Other comments and architecture acceptance

| Comment | Disposition and evidence |
| --- | --- |
| [Thread-affine factory cleanup](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5818474965) | Resolved. `_PerSlotEnvironmentBatch` retains slot indices, drains creation futures and closes each successful Environment on its owning worker. `test_alphaapollo_agent_runtime.py::test_factory_failure_closes_every_environment_on_its_owner_thread` covers partial factory failure. |
| [Workflow data-flow simplification](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5866599763) | Resolved. RoboticsWorkflowMethod directly invokes WorkflowExecutor. Stages borrow one controller-owned episode and budgets; backend outcomes remain authoritative. Evidence/fatal-state wrappers and deferred cleanup retain their behavioral responsibilities. Workflow/controller/memory tests cover these contracts. |
| [Math MCP and historical resume](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5883127925) | Resolved. Math Python/Regina catalog compatibility, actual external bridge behavior and ordinary schema-4 resume have regression coverage in `test_math_tool_compatibility.py`, runtime bridge tests and `test_record_compatibility.py`. Full non-training regression includes Bio and memory. |
| [Retired paths and capability inventory](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5883198822) | Resolved. General `robotics_evaluation` dispatch and task-owned Robotics composition are removed. The [path inventory](robotics-path-audit.md) records retained MCP, provider-free, remote diagnostic and RoboDojo capabilities. |
| [Request for additional reviewers](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5883255096) | Coordination request, no additional code requirement. |
| [Architecture discussion](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5884356989) and [lsy818's proposal](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5886551761) | Implemented according to the user's selected proposal: independent Robotics CLI/API, version-2 config, schema-8 results/report/memory, shared engines/builders and fully retired old routes. See [ownership/migration](robotics-application.md). MCP VLA, provider-free Workflow and diagnostic remote capabilities were migrated. |
| [Later maintainability follow-up](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5909701976) | Required resolved-only runtime construction is implemented. Suggested LIBERO decomposition is included via #585 with validation/contracts/runtime/adapter/control ownership. The earlier alternative Q1/Q2 architecture is not the selected requirement; the comment itself was edited/retracted in part. |
| [Role-grant integration failure](https://github.com/tmlr-group/AlphaApollo/pull/583#issuecomment-5924658699) | Fixed by this audit's candidate; details and negative authorization tests above. |

No additional actionable defect from these comments remains open in the inspected code. This statement excludes withdrawn/superseded proposals and does not turn skipped optional checks into passes.

## Validation of this candidate

Runs overlap and must not be summed into a unique test count. This follow-up changes only the shared Codex session grant contract, its tests and documentation; it adds no dependency or serialized-schema change.

The A100 snapshot matched all 1,471 tracked source files by SHA-256 and reused verified pinned harness/OpenPI dependencies. Local Python: macOS 3.14.6. A100 CPU/native Python: Linux 3.11.14, existing dev/Bio or LIBERO environments respectively. CPU checks disable CUDA; native checks use EGL. These are manual runs.

| Command/check | Observed result |
| --- | --- |
| `python -m pytest -q -ra --tb=short -p no:cacheprovider --ignore=tests/learning tests` | 5,543 passed, 86 skipped, 5 warnings, 316.29 s, A100 CPU; includes Math, Bio, Robotics and shared memory/runtime. |
| `python -m pytest -q --tb=short -p no:cacheprovider --import-mode=importlib tests/reasoning/runtime/test_codex_app_server.py tests/workflows/test_robotics_codex_grants.py tests/examples/robotics/test_agent_control_config.py` | 73 passed, 3.07 s, local. |
| `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=third_party/vla-evaluation-harness/src python -m pytest -q --tb=short -p no:cacheprovider --import-mode=importlib tests/reasoning/runtime tests/workflows tests/reasoning/robotics tests/common/environment tests/common/execution/robotics tests/common/execution/tools tests/common/generation/vla tests/examples/robotics tests/installation --ignore=tests/common/execution/tools/bio` | 3,283 passed, 241 skipped, 96.25 s, local. |
| `ALPHAAPOLLO_RUN_LIBERO_WORKFLOW_SMOKE=1 ALPHAAPOLLO_RUN_LIBERO_MCP_SMOKE=1 python -m pytest -q -ra --tb=short -p no:cacheprovider tests/workflows/test_robotics_mcp_actions.py tests/workflows/test_robotics_workflow_libero.py tests/common/execution/robotics/test_libero_protocol.py` | 18 passed, 12 upstream Torch load warnings, 162.01 s, A100 native LIBERO/EGL and MCP. |
| `python -m ruff check alphaapollo tests`; `python -m ruff format --check alphaapollo tests` | Passed; 829 Python files already formatted. |
| `python -m alphaapollo._schema_export`; `python -m compileall -q alphaapollo tests` | Passed; no schema changes. Bytecode written outside the checkout. |
| `git diff --check origin/main HEAD`; current main/demo ancestry checks | Passed. No new submodule revision changes. |

The initial broad local run exposed two tests reading the renamed private session field. Both assertions were updated before the successful broad rerun above. The initial grant reproduction failures are intentional pre-fix evidence, not unresolved final failures.

Not run in this follow-up: a fresh simulator image build, wheel build (no packaging changes), distributed learning/training, real RoboCasa/RoboDojo simulation, physical robots, or live model/benchmark qualification. Native LIBERO uses scripted model/policy responses with the real simulator and transport. Optional dependencies/data/services account for skipped tests; they are not reported as passed.

CPU skips include optional Regina execution, opt-in real Podman/Math MCP containers, external CLIs/models, unavailable datasets/Node tooling, five OpenPI launcher revision-gated tests, and four native LIBERO/MCP tests. Those four native tests passed in the separate native run. Catalog/bridge contract coverage is distinct from real Regina or live-model execution.

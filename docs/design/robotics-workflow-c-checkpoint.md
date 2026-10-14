# Robotics Workflow C boundary checkpoint

> Historical design/checkpoint. The [independent Robotics application](robotics-application.md) supersedes its entry-point, config and persistence ownership; historical validation below applies only to the original revision.

This checkpoint covers the Workflow/composition responsibilities in
[#513](https://github.com/tmlr-group/AlphaApollo/issues/513), against
`demo/robotics` at `55d994cf` plus the bounded cleanup change described below.
It records implementation boundaries and existing regression coverage, not
completion of all WS3 work or a new benchmark qualification. At this checkpoint,
#565 is merged and #550 is not merged.

## Scope and disposition

| Review item | Status within C | Boundary retained |
| --- | --- | --- |
| Q09 — Environment turn flow | Completed | Dispatch, observation, termination and recording have explicit responsibilities; recording failures do not change the simulator verdict. |
| Q17/Q24 — service scope and distribution | Completed | Installed OpenPI resources live in `common/generation/vla/serving/openpi`; Workflow owns managed startup/shutdown. The service support matrix limits the managed policy to LIBERO. SAM3 resources are also packaged by #565. |
| Q18 — LIBERO launch entry | Completed | `examples/robotics/run_libero.sh` delegates to the adjacent Python command; recipes remain the configuration source. |
| Q22 — tool/provider binding | Completed | Both Workflow routes use the common tool-family builder; grants determine required providers and acquired resources have explicit close owners. |
| Q08/Q10 — shared Runtime and Episode binding | Partial; shared-interface follow-up deferred until `demo/robotics` is integrated into `main` | Resource ownership and resolved method/provider specifications are separated, and finish uses the accepted request. Runtime defaults and identity still have separate consumers; construction still uses two-stage binding and the runner carries the active Episode interaction in mutable state. |
| Q07 — perception capability binding | Partial; follow-up requires the provider contract | Camera selection and source-frame checks exist, but the runner still removes point prompts based on the shipped service. SAM3 relocation does not replace that inference with a capability declaration. |
| Q11 / execution-evidence handoff | Partial foundation; full chain not delivered | B produces handler/model facts; A supplies native backend progress. C owns execution/request context and budgets, and preserves tool/inference/Episode associations. D owns validated persistence, statistical projection and export; existing logs alone do not complete that contract. |
| Q16 — accepted outcomes and memory | Partial; C/D follow-up | Configured Workflows project the persisted controller outcome. Legacy single-Agent projection and per-Episode memory failure status remain to converge; frozen/adaptive evaluation policy is not supplied by storage mode or `cross_run`. |

Closed follow-up issues or unmerged proposals do not establish implementation
completion or automatically reactivate an earlier schedule. B/C/D must agree
the remaining evidence and memory contracts before adding consumers.

The cleanup in this change only puts memory recall and task preparation inside
the runner's existing failure/cleanup boundary. A failed call must release its
active interaction so a later Episode can use the runner. It does not redesign
Runtime construction, remove mutable Episode binding, change memory policy, or
introduce a second evidence schema.

`EpisodeMemory` implementations are expected to handle their own ordinary
failures. The built-in memory implementation already does this. This defensive
cleanup also covers a custom implementation that lets an exception escape:
ordinary preparation errors carry `AgenticRunFailure` evidence and their cause;
interrupts propagate unchanged. It does not clear a fatal condition, authorize
a retry, or change the evaluator's stop policy.

## Acceptance map

The tests below map each boundary to executable checks; observed results are
recorded in the validation section. Most use constructed backends/runtimes and
do not measure model or simulator quality.

| Path / invariant | Implementation owner | Existing regression anchors |
| --- | --- | --- |
| Ordinary Workflow remains supported; absent or unused providers are not acquired, missing required providers fail before acquisition | `workflows/_robotics/environment.py`, common tool executor | [test_robotics_provider_grants.py](../../tests/workflows/test_robotics_provider_grants.py): `test_provider_free_grants_validate_and_construct_without_providers`, `test_missing_granted_provider_fails_before_resource_acquisition`, `test_partial_provider_failure_closes_acquired_provider_and_episode` |
| Direct VLA returns the native chunk; the controller owns execution/replanning | `reasoning/robotics/methods/direct.py`, controller | [test_direct.py](../../tests/reasoning/robotics/methods/test_direct.py): `test_direct_method_returns_the_complete_native_chunk_and_evidence`; [test_controller.py](../../tests/reasoning/robotics/test_controller.py): `test_direct_driver_keeps_the_complete_chunk_while_controller_replans` |
| Single Agent borrows the controller-owned Episode; finish is a stop request, not a success oracle | Agent runner and finish adapter | [test_agentic.py](../../tests/reasoning/robotics/methods/test_agentic.py): `test_runtime_agent_runner_composes_the_controller_owned_episode`, `test_runtime_agent_finish_stops_the_canonical_runtime_before_further_work`; [test_robot_environment.py](../../tests/common/environment/test_robot_environment.py): `test_finish_cannot_fabricate_success` |
| Multiple stages and verifier feedback retain one Episode/reset and pass stage output; simulator success stops further stages | Workflow adapter and stage environments | [test_robotics_workflow.py](../../tests/workflows/test_robotics_workflow.py): `test_configured_workflow_preserves_episode_and_passes_stage_output`, `test_verifier_feedback_loop_keeps_same_episode`, `test_oracle_success_stops_before_review_and_final` |
| Role permissions and total budgets hold across stages; external calls respect the actual interaction budget | Common grants, Workflow stage wrapper, external bridge | [test_workflow_session.py](../../tests/reasoning/robotics/methods/test_workflow_session.py): `test_stage_grants_restrict_executed_and_local_tools`, `test_total_turn_budget_counts_prose_across_stages_and_has_exact_evidence`; [test_workflow_session.py](../../tests/reasoning/robotics/methods/test_workflow_session.py): `test_external_parallel_calls_respect_actual_interaction_budget_and_oracle` |
| Partial failures retain completed evidence; acquired services unwind; in-flight external execution finishes before borrowed Episode cleanup | Resource lifecycle and external bridge | [test_robotics_workflow.py](../../tests/workflows/test_robotics_workflow.py): `test_workflow_failure_retains_completed_stage_evidence`; [test_robotics_resources.py](../../tests/workflows/test_robotics_resources.py): `test_managed_handshake_failure_rolls_back_policy_and_owned_process`; [test_workflow_session.py](../../tests/reasoning/robotics/methods/test_workflow_session.py): `test_external_timeout_defers_episode_cleanup_until_pending_call_finishes` |
| Memory settles only after persistence and an accepted controller verdict; persistence/fatal failure drops staged memory | Reasoning evaluator and Workflow memory adapter | [test_workflow_episode.py](../../tests/workflows/memory/test_workflow_episode.py): `test_workflow_stores_one_controller_outcome_only_after_persistence`, `test_workflow_drops_staged_memory_when_persistence_or_run_fails` |

Public entry points remain `compose_resources`,
`compose_robotics_evaluation_resources` and `run_robotics_evaluation`. Ordinary
Workflow task ownership and evaluation's borrowed Episode lifecycle differ;
sharing constructors does not erase that distinction. Backend success remains
authoritative, private reset data stays outside Agent-visible context, and
source/evidence identity is not weakened to preserve old cache hits.

## Validation for this change

The commands below record the original validation. The former
`test_external_workflow_runner.py` and `test_runner_binding.py` checks now live
in `test_workflow_session.py`, exercising the direct session after the superseded
Workflow runner was retired. Historical commands below retain their original paths.

Validated on 2026-09-20 with Python 3.14.6 and Ruff 0.15.6. Code and regression
revision: `c4cd8722046e809350784392787915d00c39233d`, based on
`demo/robotics@55d994cf`. The documentation checkpoint is committed separately;
no production code or tests changed after these checks. Local sockets were
enabled for offline external-runtime/service fixtures. No weights were downloaded.

| Check | Result |
| --- | --- |
| Regression before the fix: `PYTHONPATH=. python -m pytest -q tests/reasoning/robotics/methods/test_runner_binding.py --tb=short` | 4 failed, reproducing escaped recall errors or a later call rejected as single-consumer. |
| `PYTHONPATH=. python -m pytest -q tests/reasoning/robotics/methods/test_runner_binding.py tests/reasoning/robotics/methods/test_agentic.py tests/reasoning/robotics/methods/test_workflow_runner.py --tb=short -rs` | 54 passed, 1 skipped (opt-in live model probe). The four new cases cover both runner types and ordinary exceptions/interrupts; reentry is refused and only the next Episode executes actions. |
| `PYTHONPATH=. python -m pytest -q tests/common/execution/tools tests/common/environment tests/common/generation/vla tests/reasoning/robotics tests/workflows tests/examples/robotics --ignore=tests/common/execution/tools/bio --tb=short -rs` | 2,116 passed, 11 skipped. This includes the acceptance-map suites and new regression. |
| `python -m ruff check alphaapollo tests`; `python -m ruff format --check alphaapollo tests` | Passed; 696 files already formatted. |
| `PYTHONPATH=. python -m alphaapollo._schema_export` | Passed; no schema artifact changes. |
| `python -m compileall -q alphaapollo tests`; `git diff --check` | Passed. |
| Full repository suite, Python 3.10/3.13, real OpenPI/SAM3, GPU or benchmark execution | Not run. Validation used the available Python 3.14 environment and relevant offline suites; optional pandas and model/training dependencies are absent. This is not the final multi-benchmark or cross-domain qualification. |

The 11 expanded-suite skips are two optional OpenPI-client checks, one opt-in
live CLI/model probe, one Linux-only TIME_WAIT check on macOS, two real LIBERO
simulator cases, and five checks requiring an initialized OpenPI submodule.
Bio tool tests were excluded because their optional pandas dependency is absent.

The new [binding regression](../../tests/reasoning/robotics/methods/test_workflow_session.py)
uses constructed memory failures with the real `AlphaApolloAgentRuntime`,
Environment factory and tool dispatch. It checks zero model/action/staging work
before recall succeeds, preserves the exception cause or original interrupt,
and executes the following Episode without advancing the failed one.

Validation of this cleanup does not close the deferred Q08/Q10 interface work
or the Q07, evidence and memory handoffs above. The final cross-workstream
acceptance still requires the supported routes and their failure boundaries to
be reviewed together on an agreed revision.

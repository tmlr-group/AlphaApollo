# Robotics execution evidence: C producer handoff

This is the robotics-local producer slice of the counting agreement in
[#519](https://github.com/tmlr-group/AlphaApollo/issues/519), following
C's boundaries in [#513](https://github.com/tmlr-group/AlphaApollo/issues/513)
and [#528](https://github.com/tmlr-group/AlphaApollo/issues/528).
Those closed design/implementation issues are references, not evidence that their
full handoff was delivered. The closed, unmerged B proposal
[#539](https://github.com/tmlr-group/AlphaApollo/pull/539) is not a runtime
capability of this branch.

## Produced facts and durable paths

The existing Episode JSON document remains the export. No second event stream,
shared Runtime schema, or new storage callback is required.

| Boundary | Producer and exported evidence |
| --- | --- |
| Controller invocation, including reset failure | `run_robot_episode` creates `episode_execution_id` before reset; the evaluator supplies the zero-based actual `retry_ordinal`. Both are exported in top-level `execution`, with local `schema_version: 1`. Cached Episodes do not invoke the controller. |
| Direct driver invocation, including no decision | The in-memory `DriverRequest` receives the execution ID. Each existing `driver_attempts` entry exports an adjacent `execution` containing the ID and `driver_call_id`. The serialized `request` keys remain unchanged. |
| Native action attempt | Existing `action_attempts` add `backend_entered`, `failure_stage`, and an execution-scoped `action_attempt_id`. Policy pre-dispatch drift is `false`; reaching `backend.execute` is `true`; legacy/uninstrumented records use `null`. Settling is covered too. |
| Environment invocation | `RobotEnvironment` retains one ledger, exposed as a copied `execution_evidence` snapshot. `environment_turn` counts actual invocations; `session_step_before` separately reports the legacy session cursor. Prose, malformed input, normalization failure, and normalized requests remain distinct. |
| Normalized request | The first successful normalization allocates `request_sequence`/`request_id` before budget, catalog, or role-grant rejection. The original `call_id` is retained and may repeat. The existing normalized request and transition error/response payloads are reused. |
| C-owned local handler / finish | Observation-tool entry and returned success/failure are recorded separately from an accepted advisory finish claim. A tool bridge dispatch is only a dispatch boundary; it does not prove any B handler/model entry. |
| Workflow stage | Each wrapper `step` supplies the actual invocation task ID, step ID, role, and iteration. Single-Agent and ordinary Environment calls have no invented Workflow stage. |

Each returned Environment transition has a `robotics_execution` metadata projection
of its one ledger occurrence. Evaluation runners copy the same ledger into
`driver_attempts[].decision.evidence.agent.robotics_execution`, including exceptions
before an `AgentResult` exists. These are two projections of the same occurrences:
consumers must not add their counts together. Metadata does not enter the
model-facing observation or continuation messages. Ordinary Workflow runs retain
the per-turn projection in their existing trajectory records; they do not acquire
an evaluation-controller execution ID.

The Environment permits one initialization and rejects reuse after initialization
or close. A new Episode gets a new Environment identity. Snapshots are copies: a
late worker completing after a snapshot cannot alter the already exported facts.
A pending call remains `completion: pending` with only the boundaries observed at
snapshot time. No worker result or confirmed progress is inferred from dispatch.

## Compatibility and remaining handoffs

The main Episode document remains schema v5. Its existing scoring/cache reader
accepts extra top-level/action/driver-attempt fields but requires an exact set of
keys inside `driver_attempts[].request`; that request shape is unchanged. The
optional `execution` and `robotics_execution` envelopes are locally versioned.
Tests establish that the current v5 reader ignores these extensions, including an
unknown extension revision. This is additive read compatibility, **not** completed
D validation or compatibility with every downstream consumer.

`EpisodeSpec`, its fingerprint, `RunRecord.rounds`, native action accounting,
budgets, success rules, retry decisions, and persist-before-settle order stay the
same. Only the last retry result is persisted, as before. Earlier retry facts are
not newly retained. `steps_after: null` remains unknown progress; `backend_entered`
does not imply a simulator step. Failures retain their original exception cause
and already observed facts. Errors before the existing action-attempt ledger can
be opened still have only the controller failure evidence.

Both envelopes declare `coverage: partial` and explicitly list unavailable facts:

- B-owned handler entries and immutable inference snapshots. Adapter/provider
  calls and existing `vla_inferences` are not promoted into those facts.
- External-agent rejections that occur before an Environment invocation.
- Pending Backend entries. Action attempts are appended only after a call returns
  or raises (or a pre-dispatch check rejects it). An in-flight call may therefore
  have no action row at snapshot time; missing rows are not evidence of zero
  entries or zero steps. Pending dispatch does not prove whether the Backend
  was entered.
- Exact request-to-action parent links. Action IDs are positions in the existing
  per-execution attempt ledger; they do not identify which tool request caused an
  action. A Direct `driver_call_id` is a driver scope, not a tool request.

B's recorder integration, A's authoritative partial/unknown progress, D's versioned
validation/accounting/readback projection, and their precise joins still require
follow-up. Shared `ExecutionContext`, execution-reference propagation, `RunRecord`,
and shared memory schema changes remain deferred to the main-branch work. This
slice does not fabricate their interfaces or claim the full counting contract is
complete. A D accounting rejection must not rewrite the benchmark verdict.

## Acceptance evidence

Focused regression coverage lives alongside the producers:

- `test_execution_identity_exists_before_reset_and_survives_reset_failure` and
  `test_direct_driver_failure_exports_scope_without_a_decision`.
- `test_invalid_episode_retries_until_valid_then_persists_only_final_result` and
  `test_complete_cache_is_loaded_before_any_backend_activation_or_reset`.
- `test_pre_dispatch_refusal_does_not_claim_backend_entry`,
  `test_backend_entry_does_not_infer_progress_when_counter_is_unavailable`, and
  `test_backend_observation_failure_keeps_confirmed_step_and_original_error`.
- `test_execution_requests_are_unique_before_grant_catalog_and_budget_rejection`,
  `test_malformed_prose_finish_and_local_handlers_have_distinct_evidence`, and
  `test_in_flight_snapshot_stays_partial_when_late_dispatch_returns`.
- `test_stages_share_reset_state_history_and_do_not_fabricate_failure` and
  `test_single_agent_failure_keeps_original_evidence_cause_and_c_requests`.
- `test_optional_execution_extension_does_not_change_v5_scoring_projection` and
  the persisted failure/resume check
  `test_driver_failure_is_persisted_as_an_attempt_and_counted_as_a_round`.
  `test_withheld_finish_cannot_stop_before_environment_or_budget` also reads the
  actual persisted Agent ledger at the `decision.evidence.agent` path.

Validation results are recorded in the contribution description after the checks
run. These tests use constructed backends/providers; no real GPU service is claimed.

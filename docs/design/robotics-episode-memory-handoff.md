# Robotics Episode memory handoff

This implements the C-side outcome and diagnostic slice of Q16 in
[#513](https://github.com/tmlr-group/AlphaApollo/issues/513), on
`demo/robotics`. D can consume the existing memory journal described below.
It does not complete the frozen/adaptive memory policy or introduce a new
shared memory API.

## Accepted outcomes

Both single-Agent and configured Workflow evaluation use the existing typed
`EpisodeResult` projector. The evaluator remains the acceptance authority:
`persist` must return normally, the final Episode must be valid, and the run
must not be fatal. A valid task failure is useful experience. Stage completion
does not write an entry; invalid retries replace the staged Agent trajectory.
Persistence failures and fatal results discard it.

The controller verdict wins over an Agent's success claim or missing terminal
turn. The stored controller record remains schema version 2. Its optional Agent
summary remains untrusted. Old records remain readable, and the explicit
low-level `settle(episode_id, accepted)` API and `controller_outcomes=False`
constructor retain their AgentResult projection. Ordinary Workflow memory is
unaffected.

Memory-enabled method identities now include
`memory.outcome_projection: controller_v1`. This intentionally changes their
method digest, including configured Workflows which already projected typed
outcomes, so the projection contract is visible in published manifests.
Memory-off identities and recipe defaults do not change.

## Supported evaluation configuration

There is one enablement switch: the existing `memory` block. Omit it to disable
memory. `build_robotics_episode_memory` returns before constructing a session or
reading/recovering a journal, including an existing journal at the run location.
The Agent's normal context still has its existing Episode-local lifetime.

| Configuration | Supported meaning |
| --- | --- |
| No `memory` block | No shared working or persistent memory between Episodes |
| Diagnostic Agent evaluation with `mode: working` | Existing run-local memory; later Episodes may recall earlier accepted outcomes |
| Diagnostic Agent evaluation with `mode: persistent` | Existing configured storage and `cross_run` rules |
| Formal evaluation with any memory block | Rejected before resource creation |
| Frozen/adaptive evaluation protocol | Not implemented; no configuration declares or enables these protocols |

`working`, `persistent`, `cross_run` and `profile` describe storage/lifetime or
content choices; none certifies frozen/adaptive evaluation. There is no separate
`execution.memory_policy` switch. Unsupported configuration keys/values remain
errors under the existing strict parser. Defaults and configuration identities
are unchanged.

## Journal diagnostics

The existing `workflow-memory.jsonl` journal gains records with
`kind: robotics_episode_memory`. They use its existing `version: 1`, `run_id`
and monotonically increasing `sequence`. Each also contains `episode_id`,
`task_key`, `operation`, `status`, `entry_id`, and `error_type`. `task_key`,
`entry_id`, and `error_type` may be null where unavailable; no new diagnostic contains raw
prompts, rendered memory, or exception messages.

| Operation | Status | Meaning |
| --- | --- | --- |
| `recall` | `empty_context` | Rendering returned an empty string without an exception. |
| `recall` | `context_returned` | Rendering returned context; it may contain only a scratchpad. This does not establish a retrieval hit. |
| `recall` | `failed` | Rendering raised; the caller received an empty string. `error_type` identifies the exception class. |
| `stage` | `staged` | The trajectory is held in memory awaiting acceptance. No memory entry has been written. |
| `settle` | `not_staged` | No pending trajectory exists; `task_key` is unavailable. Includes a duplicate settlement. |
| `settle` | `rejected` | Acceptance was refused; the pending trajectory was discarded. |
| `settle` | `projection_skipped` | The adapter produced no entry. |
| `settle` | `write_completed` | `observe_output` returned a canonical entry ID after the existing write and commit-journal operations completed. `entry_id` joins those records. |
| `settle` | `write_unconfirmed` | `observe_output` raised. Storage may already contain the entry; this is neither a rollback nor proof of zero writes. |

These diagnostics are informational. They do not change validity, success,
budgets, retry policy or report denominators. Failure to append a diagnostic
is logged and does not prevent recall/staging/settlement. Consequently, a
missing record means unavailable evidence, not a successful operation or zero
operations. If the entire journal is unavailable, a durable diagnostic cannot
be promised either.

Recovery continues to use only the existing `write_intent` / `write_committed`
protocol. New diagnostic kinds are ignored by recovery. An unconfirmed write
can later be recovered and committed; the historical diagnostic is not rewritten.

## D integration and remaining boundaries

`workflows._robotics.memory.read_episode_memory_diagnostics` interprets diagnostics
beside the Episode memory writer; `workflows._robotics.report` consumes the projection.
It reuses `memory._journal.read_journal_records`
for JSONL framing: it preserves complete records before a torn final append,
including a partial UTF-8 character, and rejects malformed complete records.
Reading must not construct `WorkflowMemorySession`, because construction can
recover writes. Keep reporting read-only; do not settle memory or rewrite digested
Episode evidence to add later journal outcomes.

D should correlate diagnostics by run/Episode and journal sequence, and join
successful writes by the canonical entry ID. These are logical Episode IDs:
they do not distinguish every retry or Workflow stage. A future execution
reference must come from the agreed execution-evidence interface, not from
invented IDs or a count of journal lines. Error stages here identify the
wrapper operation only; detailed projection/storage/commit failure attribution
is unavailable through the unchanged shared memory API.

An empty rendered context is not a retrieval count, a staged event is not a
learned entry, and an unconfirmed write must not be added to a zero-write total.
Shared memory mode, persistent storage, `cross_run`, scratchpad and top-k rules
are unchanged. Memory remains refused in formal evaluation. Frozen/adaptive
evaluation policy and shared Runtime/memory interfaces remain separate follow-ups.

Regression coverage includes controller success contradicting an Agent claim,
valid controller failure without an Agent terminal, empty versus failed recall,
scratchpad-only context, rejection and missing stages, skipped projection,
backend write followed by failed commit logging, journal recovery, and diagnostic
append failure. Existing constructed evaluator tests verify persistence/fatal
gating and retry settlement. This does not measure real model or simulator quality.

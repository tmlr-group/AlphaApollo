# Sequential rollout execution contract

This document defines the F1–F4 baseline from issue #342. It describes the
existing synchronous path; it does not introduce asynchronous queues, overlap,
packing, preemption, stale-policy training, or recovery.

| Stage | Owner | Input → output | Permitted failure scope | Cancellation and cleanup |
| --- | --- | --- | --- | --- |
| admission | Learning | batch rows → immutable jobs/attempts/groups | group, batch, run | Reject before Runtime allocation. |
| init | Reasoning | tasks → initialized Environment slots | batch fatal unless the Environment batch proves isolation | Runtime terminates initialized slots and closes the batch. |
| generate | Reasoning | active requests → ordered responses | batch fatal | Cardinality, order, identity, and provenance failures reject the batch; Runtime terminates active slots and closes Environments. |
| environment_step | Reasoning | projected actions → ordered transitions | job local only at an execution boundary that proves isolation; otherwise batch fatal | Runtime terminates active slots once and closes Environments. |
| evaluate | Learning | `AgentResult` → canonical trajectories/outcomes | group or batch fatal | No partial group is admitted. Missing/mixed provenance fails closed. |
| eligibility | Learning | outcomes + expected membership → train/retry/drop | group local | Superseded, duplicate, missing, exhausted, or policy-mismatched groups are not collated. |
| collate | Learning | eligible trajectories → deterministic rows/`DataProto` | batch or run fatal | No trainer input is emitted from a rejected batch. |

`SequentialRolloutScheduler` is the default explicit scheduler and calls the
existing Reasoning `run_batch` once. Reasoning remains the sole owner of the
multi-turn Generation/Environment loop. Shared failures raise `RolloutBatchError`;
its cancellation outcomes are accounting records, never fabricated trajectories.

The optional observer emits raw, stable-identity events. Metrics are absent when
their source is unavailable. In particular, the sequential baseline has no queue,
so it does not invent queue wait, queue size, backpressure, trainer-idle, or
worker-idle values. Observer exceptions are always isolated from rollout,
eligibility, collation, and training behavior.
This includes `asyncio.CancelledError` raised by the observer itself; actual
Runtime cancellation still terminates and closes the Environment batch.
Runtime exceptions preserve their original type and carry a `RuntimeStage`
attribution for Learning's typed terminal failure and events. Eligibility events
retain each concrete rejection reason rather than just `group_ineligible`.

Algorithm trajectory postprocessing runs inside the evaluation boundary, before
expected membership, identity, and policy eligibility are finalized. A missing
evaluated trajectory becomes a job-local terminal failure and drops its group;
unrelated complete groups remain trainable. Duplicate, unknown, or inconsistent
trajectory identities still fail the batch. `last_scheduled_rollout` records the
postprocessed, eligible trajectories that proceed to collation.
Dynamic reward filtering uses the actual retained group identities and preserves
row order, so rejecting a group does not leave configured-batch index holes.

For a reproducible raw baseline, install `JsonlRolloutObserver(path)` on the
`TrajectoryCollector` with `set_rollout_observer(...)` before setting the
Generation backend, then run the unchanged training/validation rollout recipe.
Each JSONL row contains the stable job, attempt, trajectory, group, sample,
requested-policy and stage identity plus only the measurements that were
actually available. The file itself is the raw baseline artifact; aggregate it
with `RolloutMetricsObserver` when an in-memory summary is sufficient. That
observer retains at most 10,000 raw events by default while keeping accumulated
metrics; it reports `rollout/observer_dropped_events` if the raw window rolls
over.
The constructed F1 baseline and its limitations are recorded in
[`artifacts/sequential-baseline-20260901.md`](artifacts/sequential-baseline-20260901.md).

The compatibility oracle compares request/result identity, token IDs, rollout
log-probabilities, Environment transitions, termination, reward, provenance,
eligibility, and trainer-visible collation. It intentionally ignores wall-clock
timing and completion order.
It also compares complete canonical trajectories retained only in rejected
outcomes. Trainer-visible collation remains order-sensitive.

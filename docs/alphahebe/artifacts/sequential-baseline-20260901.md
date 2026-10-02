# Sequential rollout baseline — 2026-09-01

This is a constructed, CPU-only compatibility baseline for F1–F4. It exercises
the real `TrajectoryCollector → ReasoningRolloutConsumer →
AlphaApolloAgentRuntime → Learning collation` seam with the deterministic fake
Generation backend and Environment from
`tests/learning/on_policy/test_reasoning_rollout_consumer.py`.

It is evidence for event identity, stage coverage, absent-safe metrics, ordered
multi-turn execution, and collation integration. It is **not** a production
throughput or GPU benchmark.

- Base commit: `a9b6c92b`
- Runtime: CPU-only Python 3.12 environment with the repository's pinned dependencies
- Batch: 2 trajectories in one expected group, samples 0 and 1
- Turns: one trajectory terminates after one turn; one after two turns
- Requested and observed weights version: `step-3`
- Raw artifact: `sequential-baseline-20260901.jsonl`
- Raw events: 18
- Stage counts: admission 2, init 2, generate 3, environment_step 3,
  evaluate 2, collate 2, complete 4
- Stable `(job, attempt, group, sample)` identities: 2
- Queue, idle, and policy-age fields: unavailable and therefore absent

On untouched `a9b6c92b`, the same integration test fails before Generation with
`environment_user_prompt metadata must be a non-empty string`: the existing
consumer supplied an empty `AgentTask.prompt` to the stricter Environment
lifecycle. This change supplies a non-empty lifecycle context while leaving the
Environment payload as the task authority; the baseline above therefore also
pins that compatibility repair.

Reproduce the behavioral harness with:

```bash
PYTHONPATH="$PWD:$PWD/third_party/verl" python -m pytest -q \
  tests/learning/on_policy/test_reasoning_rollout_consumer.py \
  tests/learning/on_policy/test_runtime_contract.py
```

To capture JSONL during any unchanged rollout recipe, install
`JsonlRolloutObserver(path)` through
`TrajectoryCollector.set_rollout_observer(...)` before setting the Generation
backend. The committed JSONL was captured by doing that with the same test
backend, Environment provider, two-row batch, and `gather_rollout_data` path.

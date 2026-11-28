# CPU-side evaluation adapters

Supply an independently operated evaluator through the configured queue.
Apollo submits frozen candidates and consumes the returned feedback.

## Workflow wiring

In the CPU orchestration sandbox, mount the queue inbox writable at
`/scoring-queue/inbox` and outbox read-only at `/scoring-queue/outbox`. Put
`queue_client.py`, `queue_state.py`, `evolving_feedback.py`, and `failure_policy.py`
on the trusted orchestrator's Python path. Mount an empty `/history` for a new
run; historical replay is not part of the new Pi1.5.0 protocol.

Before the standard `run(config)` entry point, invoke:

```python
import queue_client
import evolving_feedback
queue_client.install()
evolving_feedback.install()
from alphaapollo.workflows.run import run
run(config)  # Prepared execution.limit selects independent per-task workflows.
```

Keep these modules, queue files, workloads and credentials outside the inner Pi
sandbox. Each queued payload includes frozen code and task identity. Waiting for
the scorer does not consume a generation turn. Feedback accepts complete candidate
failures as zero search reward, while leaving official invalid/null scores intact.
Reference failures and missing/mismatched coverage block rather than becoming zero.

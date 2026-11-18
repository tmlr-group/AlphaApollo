# Optional qpool evaluation queue

These are experiment adapters for the KDA five-definition protocol, not default
Apollo verifier behavior. Linux, Bubblewrap, NVIDIA tooling, an installed qpool
client and the pinned Diana/FlashInfer environment are required. Copy this directory
to an owned data-disk run directory before starting it. Never run it from a shared
checkout or put credentials, provider captures or generated results in Git.

## Worker

Create `inbox/`, `outbox/`, and `attempts/` in that copy. Supply `assets.json` with
absolute, read-only source/runtime locations for `python` (Python3.11 prefix),
`envlibs` (evaluation dependencies), `modellibs` (Torch/Triton), `diana`, `core`,
`official` (pinned flashinfer-bench) and `dataset` (complete pinned contest inputs).
The dataset contains the reviewed `inventory-kda5.json` manifest. Do not reuse
an inventory from a different dataset revision. `runtime/score_one.py` verifies
the frozen task binding before execution and records a seeded CUDA witness.

```sh
export FLASHINFER_QPOOL_HOST=YOUR_QPOOL_HOST_NAME
export FLASHINFER_QPOOL_REASON=YOUR_UNIQUE_EXPERIMENT_REASON
python -u qpool_worker.py
```

Run under an owned persistent supervisor. The file lock prevents overlapping
workers in the same queue; after a crash a live recorded scorer blocks another
launch. Reconcile outstanding request intent before reissuing. Use exactly one
worker for the queue, with the one selected host and one unique reason.

The worker requests one GPU only after a candidate arrives. It recognizes only
its username **and** experiment reason, requires the target A10040GB model,
checks physical process ownership and scores one candidate at a time. GPU
contention interrupts only the owned scorer; the identical frozen candidate is
requeued. Engineering failures produce a visible blocked result. In-flight and
ambiguous requests are not immediately repeated. Other requests from the same
account are not overwritten.

**An empty queue never triggers release.** Generation may still be running.
Keep the owned hold, let qpool expire idle allocations and request again only
when needed. The adapter has no proactive `qpool release` call.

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

Scorer children use isolated PID/network namespaces and only the assigned CUDA
device. `runtime/evaluation_policy.py` records the explicit60s per-workload
candidate deadline. Reference preparation is outside this cap. The allocator
adapter releases workload-owned cache outside official timed regions; it does
not alter the reference, candidate, tolerances or workload denominator.

## Validation and limits

```sh
python test_qpool_policy.py
```

The policy checks use constructed scheduler observations. They cover empty queues,
reuse, pending/ambiguous requests and foreign/reserved holds; they do not certify
qpool service availability or successful GPU scoring. Actual runs must retain
`events.jsonl`, `pool-observation.json`, per-attempt assignments/logs/witnesses,
provider trajectories and official reports. Report partial coverage explicitly.

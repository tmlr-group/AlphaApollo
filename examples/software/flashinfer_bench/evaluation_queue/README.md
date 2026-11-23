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

## Reference timing cache

Scoring is restricted to full NVIDIA A100-PCIE-40GB devices (including a physical
memory capacity check); A800, 80GB and MIG devices are rejected. Equivalent A100
40GB cards share reference timings. GPU UUID is recorded as measurement provenance,
not a cache key. This deliberately trades fresh same-card reference timing for a
stable historical A100 denominator; card/clock/load variation can affect speedups.

Before candidate execution, `runtime/prepare_reference.py` runs official reference
code only. It populates a staged latency cache. The host promotes entries only
after the preparation process succeeds without detected GPU contention. Candidate
sandboxes mount the persistent cache read-only. Entries bind the full definition,
workload, configuration, dataset content, official source content, CUDA/driver,
Torch/FlashInfer/Triton versions, device model/capability/memory and seed. Missing
or changed identities require fresh preparation; corrupt entries fail closed.

Every candidate round regenerates reference inputs/outputs with the original trial
count, checks correctness, and times the candidate using the official evaluator.
Only reference **timing** is skipped on a cache hit. Neither correctness verdicts
nor candidate timings are cached. Results disclose `reference_timing_policy` and
per-workload cache events. The first preparation still incurs the full reference
profiling cost. Historical scores retain their original timing policy.

Run CPU contracts with:

```sh
python -m unittest discover -s . -p 'test_*.py'
```

These test cache misses/corruption, input invalidation, fresh reference outputs,
read-only candidate mounts, equivalent-card reuse, and scheduler ownership. They
are not a GPU speedup measurement. Validate the pinned official environment and
retain real preparation/candidate logs before claiming a measured improvement.

## Two independent scoring workers

Use one ingress directory, separate worker roots (each with its own `inbox/`,
`attempts/`, state, log and lock), a shared `outbox/`, and a shared
`reference-cache/`. Each worker obtains its own qpool hold/reason and runs only one
candidate on one eligible GPU. The router does not obtain or release resources.

```sh
python -u route_queue.py --ingress /owned/ingress --outbox /owned/outbox \
  --workers /owned/worker-1 /owned/worker-2
```

Keep a single persistent router. It gives at most one outstanding candidate to
each worker; atomic worker-inbox files are durable claims across restarts.
Duplicate/corrupt claims fail closed. Candidates of the same definition wait
while that definition is active elsewhere, avoiding simultaneous cold reference
preparation. Other definitions continue independently. Completed and blocked
results retain their original identities; the router does not retry them.
Producers must write to ingress, never directly to a worker inbox. A live
migration must preserve existing producer bind mounts and seed the active job's
claim before starting the router; do not stop an in-flight scorer to repartition.

## Optional queue coordination

Set `FLASHINFER_QUEUE_GROUP` to an operator-owned JSON file, identical for each
worker on the same host. Example (replace paths):

```json
{"directory":"/path/to/owned/locks","members":[
  {"queue":"/path/to/direct/eval","reason":"Direct evaluation","priority":10},
  {"queue":"/path/to/audit/eval","reason":"Correctness audit","priority":0}
]}
```

The worker's existing `FLASHINFER_QPOOL_REASON` must match its member entry.
Only this user's explicitly listed holds are shared. Allocation requests and
per-GPU execution are locked. A higher-priority queue with pending work and no
confirmed live scorer gets the first available card; an already running score
is never preempted. Equal priorities do not establish a fairness guarantee.
Use a separate queue directory/worker per card, and roll all group members over
at idle boundaries before enabling coordination. No worker proactively releases
an idle hold. Without this option, the original single-worker policy remains.

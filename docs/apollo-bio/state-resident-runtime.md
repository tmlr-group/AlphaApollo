# Resident STATE execution

The Agent versus Agent+STATE experiment keeps one worker per cell/model binding.
Several workers can remain resident on the same operator-bound GPU. This removes
repeated container startup, runtime imports and checkpoint loading across episodes.
The packaged native TSV padding also expands
observation metadata with one concatenation instead of inserting every row.

The scientific recipe continues to use four episode workers, four LLM requests
and one active STATE operation per GPU. Each call runs inference again. Each
request gets freshly staged inputs, predictions, artifact hashes and a sandbox
receipt. The TRAIN-only readout and call budget continue to consume the same
prediction contract. All native sampling, candidate order, B=1 windows, clipping
and gene-axis restoration stay in the canonical STATE path.

## Enable it

1. Build the VC image with `examples/bio/build_vc_image.sh` or
   `examples/bio/build_vc_image_a100.sh`. Both package the worker and native patch.
2. Review the new image and update the immutable runtime binding to its digest.
   Keep the checkpoint and model spec unchanged. Complete the usual eligibility
   and asset checks for the chosen cell line.
3. Set the operator runtime YAML:

   ```yaml
   state_execution:
     mode: resident
     gpu_memory_limit_gib: 12
     min_free_gib: 12
   ```

4. Run the existing experiment preflight. Resident preflight starts and verifies
   the actual worker, records `state-runtime.json` and tears it down. An execution
   run keeps its workers until all active episodes finish, then tears them down.

Omitting `state_execution`, or selecting `native`, retains per-call execution.
A resident worker requires one visible GPU and admission free memory of at least
`gpu_memory_limit_gib + min_free_gib`. PyTorch allocations have the stated cap;
the worker checks free device memory before each forward and after each request.
The GPU budget and the free-memory threshold are distinct quantities.

Assign the same `gpu` in multiple cell sections of `unit_assets.yaml` to share a
card. The runner selects workers by task unit identity, keeping model identities,
containers and request workspaces separate. Its existing per-GPU lock serializes
inference across all models on that card. Model loading happens sequentially before
LLM requests, and a startup failure tears down workers already started.

`gpu_memory_limit_gib` is a per-worker allocator ceiling, not reserved memory.
Workers retain their actual model/Graph allocations while idle. Every additional
worker must pass the admission check using the remaining free device memory;
runtime free-memory checks continue to protect the shared card's headroom.
The runtime manifest has `schema_version: 2`. It records each task unit's GPU and
worker manifest rather than using the GPU as a unique worker key. Consumers of
the earlier GPU-keyed file must read `workers[unit_id].gpu` and `.manifest`.

`resident_graph` captures native B=1 forward passes for 8-cell target windows and
64-cell control windows. It keeps FP32 arithmetic and disables TF32. Every first
capture checks its predictions bit for bit against eager execution; a mismatch
fails the worker. The model retains its trained `cell_sentence_len=64`. Shapes
outside the validated 8/64 windows are rejected. Enable this mode for each reviewed
model only after its paired engineering benchmark passes.

## Lifecycle and evidence

The host owns the container and serialized request lease. Network access and host
mounts remain disabled; the image is digest-pinned, the root is read-only and the
worker runs as the unprivileged Bio user. Only STATE can use the resident lease.
The resident path streams files through fixed, allowlisted worker argv over
Podman exec stdin/stdout, avoiding rootless Podman cp overhead. Binary transfer
uses bounded buffers, per-call deadlines and container teardown on timeout.
Every request clears the fixed input/output/request/result paths before staging
and after verified publication. The socket and frozen model remain resident.

The existing sandbox checks request identity, input hashes, output hashes, schema,
image digest and artifact publication. Its policy digest additionally binds the
worker manifest, actual worker entrypoint, binary transport and persistent-container lifecycle.
Evidence provenance `backend_revision` records the manifest digest. The manifest
records the model/checkpoint, Torch version, mode, FP32/TF32 settings, memory guards,
CPU threads and absence of prediction caching. The preflight receipt binds the
runtime manifest file hash. Existing evidence schemas need no migration.

Check the actual container monitor with `podman info --format '{{.Host.Conmon}}'`.
Our validation environment uses Podman 5.8.3 with conmon 2.2.1. Podman 5.8.3
selected the system's conmon 2.0.25 until we explicitly configured the matching
binary. That combination truncated binary exec downloads; output hash checks
rejected them. With conmon 2.2.1, three consecutive 8 MiB transfers were byte-exact.
Configure the Podman installation's conmon through `containers.conf` or the
global `--conmon` option, then run the engineering benchmark on that environment.

On one 40 GiB A100, two independent workers using the released K562 checkpoint
(one eager, one Graph) passed eight native comparisons: scout 100, append five,
reordered append with a new seed and singleton in each mode. Prediction matrices,
observation metadata, gene axes and effects were bit-exact. Minimum observed free
memory was 38,103 MiB; after teardown it returned to 40,465 MiB. Four different
cell models still need their own real-image and aggregate-memory validation.

The resident process receives a cumulative CPU limit of 86,400 seconds, recorded
in the sandbox profile. Per-call wall timeouts retain the VC profile limit and
honor shorter execution-context deadlines. A timeout kills the container, including
the persistent process. Any execution, validation or cleanup failure invalidates
the worker; later calls fail rather than reusing its outputs. Cleanup failures are
observable. The experiment cancels queued episodes after failure and allows active
episodes to record their actual consumption.

## Reproduce the engineering benchmark

Use reviewed public/released engineering inputs. The candidate TSV must have at
least 100 unique rows with `num_cells=8`; basal AnnData should have 64 controls on
the checkpoint's gene axis. The native binding may identify the previous image;
the optimized image must contain the same model and a freshly reviewed runtime.

```bash
python examples/bio/benchmark_state_runtime.py \
  --binding state-binding.yaml \
  --optimized-image 'registry/state-resident@sha256:REPLACE_WITH_DIGEST' \
  --basal basal.h5ad --candidates candidates.tsv \
  --gpus GPU_UUID_1 GPU_UUID_2 --agents 4 --repeats 3 \
  --out state-runtime-benchmark
```

The benchmark records four cold native oracle requests, followed by eager and
Graph execution. The oracles cover a 100-candidate scout, a five-candidate append,
a reordered append with a new seed and a singleton. Both resident modes run 100
serial singleton calls, one 100-candidate bulk call, and concurrent
simulated agents. Calls within each simulated agent share one artifact store and session, as
in the formal runner. Call IDs and receipts remain distinct. Each agent runs three dependent rounds: scout 100 candidates,
then select five candidates from the returned effects twice. It compares the
actual prediction matrix, observation metadata, gene axis and effects across
paired requests, and fails on any difference. The three-round load test is a
bounded engineering workload, independent of the formal eleven-call recipe.

`summary.json` records startup time separately from call latency, serial/bulk
elapsed time, target-cell throughput and concurrent-call latency. It includes
image and input digests. The full sandbox path is timed, including staging,
verification, artifact publication and queue wait. Direct worker-only timing is
a different measurement. The command uses no LLM API or protected TEST grader.

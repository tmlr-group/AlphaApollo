# FlashInfer experiment tools

These optional tools consolidate the three-task, three-seed experiment without
changing Apollo's shared runtime or other domains. Existing `config.json`,
shared Pi APIs, scoring thresholds and qpool ownership policy stay unchanged.
Do not hot-upgrade an active run: freeze code, dependencies, dataset, prompts and
configuration under a new run identity first.

## Independent evolution chains

`diana_pipeline/config.official-three-seed.json` selects three tasks, seeds
0/1/2, ten rounds per chain and concurrency nine. Supply an inventory for
`fused_add_rmsnorm_h2048`, `gemm_n128_k2048` and
`gqa_paged_decode_h32_kv8_d128_ps1` at the configured manifest path. Dataset,
output, queue and bridge paths are deployment inputs, not bundled assets.

Each chain advances after its own evaluation result; no all-task round barrier.
A round starts a fresh Pi session and restores the prior frozen `main.py`.
The opt-in official prompt profile supplies all previous source/feedback pairs,
including workload latencies and correctness. It preserves the 128-turn budget
and remaining-context output policy. The example retains the experiment's
131072 context, temperature 1, top_p 0.95, top_k 20 and medium reasoning.
The relay must call `transport.prepare(..., allowed_seeds=config["seeds"])`;
its default remains seed zero for existing callers. Provider credentials must
remain outside the Pi sandbox.

Prompt provenance and adaptations are in `diana_pipeline/prompts/SOURCE.md`.
The profile requires **3 warmups / 100 iterations / 5 trials**. The runner
includes this explicit protocol in each immutable queue payload. Both reference
preparation and candidate scoring apply it; the reference-cache identity already
includes the effective config, so older timing entries do not match. Omitting
`timing_protocol` preserves the existing evaluator timing settings.

`evidence_encoding: ieee754_nonfinite_strings_v1` selects a local scorer subclass
that labels nonfinite values in saved artifacts and writes a sidecar listing
encoded paths. Numerical trace objects passed to official scoring are unchanged.
It neither marks invalid kernels correct nor turns infrastructure errors into
zero scores. The shared Diana class is never monkey-patched. Old jobs without
this field use the original scorer class.

Deploy the whole `evaluation_queue/runtime/` directory together so both scoring
entrypoints and `nonfinite_evidence.py` are present. Keep the existing bounded
launcher: generation/scoring process trees require the established memory
limits (scorer 32 GiB unless explicitly raised), isolated mounts and audit logs.
These tools do not install dependencies or launch GPU jobs themselves.

## One remote evaluator

`evaluation_queue/remote_queue.py` has `serve CONFIG` and `pull CONFIG` commands.
Use them within the deployment's bounded supervisor. Run **one bridge and one
consumer**, with the existing single qpool worker consuming the puller's inbox.
Stop competing consumers/routes before a deliberate migration. Local file locks
prevent duplicate processes using the same state directory; they are not a
multi-host distributed lease. This transport never requests or releases GPUs.
The existing qpool worker retains its hold when idle.

Server configuration (replace placeholders with owned data-disk paths):

```json
{
  "state_directory": "<data-root>/bridge",
  "inboxes": ["<data-root>/queue-ingress", "<data-root>/old-worker/inbox"],
  "outbox": "<data-root>/queue/outbox",
  "token_file": "<data-root>/secrets/queue-token",
  "certificate": "<data-root>/secrets/server.crt",
  "private_key": "<data-root>/secrets/server.key",
  "bind_host": "127.0.0.1",
  "port": 19483
}
```

The `inboxes` entries are the directories **containing job JSON files**, not
parents to which another `/inbox` is appended. On a remote deployment choose the
intended interface explicitly. Consumer configuration:

```json
{
  "state_directory": "<data-root>/worker",
  "token_file": "<data-root>/secrets/queue-token",
  "ca_file": "<data-root>/secrets/ca.crt",
  "url": "https://scoring-host.example:19483"
}
```

The certificate must authenticate the endpoint hostname; verification is not
disabled. Use a dedicated random transport token, not a model API key. Provision
environment assets separately: no archive download/extraction endpoint is exposed.
Jobs retain `queue_state.digest` identities. Repeated identical deliveries are
idempotent; conflicting results, unknown jobs and malformed keys fail closed.
Blocked results remain blocked. Transport errors are visible in
`transport-state.json` and retried without resampling the model.

## Baseline replay and snapshots

`analysis/baseline.py enqueue SPEC OUTPUT INBOX` prepares all baseline jobs before
publishing them to the existing inbox. Re-running an identical spec is safe;
a changed manifest requires a new output directory. The JSON spec contains:

```json
{
  "run_id": "baseline-comparison-v1",
  "dataset_revision": "<pinned dataset commit>",
  "timing_protocol": {"warmup_runs": 3, "iterations": 100, "num_trials": 5},
  "solutions": [{
    "solution_file": "<pinned upstream solution JSON>",
    "solution_sha256": "<SHA256 of that file>",
    "queue_request": "<existing candidate round>/queue-request.json"
  }]
}
```

The solution must contain one source, a matching definition, and `main.py::run`.
Only source, request identity and generation wall time change; the original task
binding/workloads and timing protocol are retained. This runs no model generation.
Use the same frozen evaluator, dependencies and A100 40GB class. Verify actual
resource-assignment and timing evidence before treating measurements as comparable.
`analysis/baseline.py collect MANIFEST OUTBOX SNAPSHOT` retains pending/blocked
statuses rather than fabricating scores. Name each baseline honestly: the
upstream GEMM baseline is PyTorch linear; not every upstream baseline is FlashInfer.

`analysis/snapshot.py CHAINS OUTPUT` collects completed `round-*/result.json`
files. CHAINS is a JSON list of `{task, seed, directory}` objects. Supply one
explicit authoritative directory per chain, including a repaired chain if used;
duplicate task/seed entries are rejected. Old failure evidence remains on disk.
There is no model retry or automatic selection of the best attempt.

## Best-so-far curves

```sh
python analysis/curves.py rounds.json baselines.json anchors.json figures/evolving
```

Run from this directory with matplotlib installed in an analysis environment.
The command writes CSV, PNG, PDF and SVG. No arrows or explanatory grey captions
are added to figures. Each task/seed has a best-so-far curve, starting at round
zero. Only all-workload-correct valid results may improve it; incomplete rounds
are not extrapolated. UUID sets, positive finite latencies and recorded rewards
are checked before drawing.

Seed colors, markers and line styles are shared across tasks. The figure legend
includes every displayed seed, even when some tasks have no completed rounds
for that seed; missing curves are not synthesized.

Supply a **frozen** anchor file; the plotter never silently recomputes it after a
new successful round. Its schema is:

```json
{"anchors": {"<task>/seed-0": {
  "reference_latency_ms": {"<workload UUID>": 0.123},
  "source": "<original reference measurement evidence>"
}}}
```

Retain the original measurement provenance. Round zero is the original PyTorch
reference in both panels; relative to a separately measured baseline its value
need not equal one. A reference incumbent above one is **not** a model-generated
improvement. Curves are a retrospective comparison using existing candidate
latencies, not a fresh candidate retest or evolution trained against the new
baseline. Timing noise and hardware/software compatibility require separate audit.

## Scope of this consolidation

Machine-specific deployment, credentials, environment bundles, historical outputs,
old ad-hoc launchers and one-off repair/resume scripts are intentionally excluded.
Their reusable behavior is represented by the configuration, scorer artifact
adapter, remote queue, baseline tools and curve tools above. Running experiments
continue using their frozen copies. No tests or generated figures are published
with this change; validation evidence is recorded in `DELIVERY_VALIDATION.md`.

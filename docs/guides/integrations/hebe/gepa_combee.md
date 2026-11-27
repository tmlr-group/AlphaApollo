# GEPA + ComBEE in AlphaApollo

AlphaApollo keeps `gepa==0.1.4` pinned and implements the newer ComBEE behavior
behind that release's `ReflectionLM` and `BatchSampler` extension points. Standard
GEPA remains the default. ComBEE changes reflection and feedback sampling only; it
does not change evaluator, scorer, or AlphaHebe promotion semantics.

The compatibility source is the ComBEE implementation at
`gepa-ai/gepa@67da814e33328e6714c3636428d03c86adb66cd7`. The dynamic controller is
grounded in ComBEE arXiv:2604.04247 §3.3: profile candidate batch sizes, estimate
`T_epoch(bs) = d(bs) * N_train / bs`, fit `A * bs^(-alpha)`, and choose the
plateau where the fitted slope reaches 1.6% of its peak magnitude.

## Capability matrix

| Capability | Status | AlphaApollo behavior |
| --- | --- | --- |
| Feedback duplication and seeded augmented shuffle | Equivalent | `p` copies, seeded shuffle, RNG rollback on failure |
| `k=floor(sqrt(n))` and balanced shards | Equivalent | Difference between largest and smallest shard is at most one |
| `n<4` fallback | Equivalent | One standard reflection call |
| Single- and multi-job Map/Reduce | Equivalent | All Map/fallback calls form wave 1; completed plans reduce in wave 2 |
| Map and Reduce templates | Intentionally adapted | Both are configurable; AlphaApollo always binds objective/background ahead of each custom Map body |
| Cost/token delegation | Equivalent when provided | Delegated through the wrapped LM; AlphaApollo call caps remain authoritative |
| Retry completion IDs and prompt fingerprints | Equivalent | IDs include job, component occurrence, phase, and call occurrence |
| Failure atomicity and RNG rollback | Equivalent | No candidate is published before its Reduce succeeds |
| Real batch execution | Intentionally adapted | Common generation reports sequential, client-concurrent, or server-batched execution |
| OpenAI-compatible Map concurrency | Added | Bounded thread fan-out; exact output order and identity are retained |
| verl Map concurrency | Added | Bounded async semaphore; all submitted work settles before batch failure returns |
| Logical/physical accounting | Added | Logical calls, outcomes, undispatched reservations, known attempts, and `UNKNOWN` attempts are separate |
| Dynamic batch controller | Paper-grounded addition | Real queue/service/makespan/overlap measurements drive the §3.3 fit |
| Adaptive feedback sampling | AlphaApollo addition | Selected size changes independently evaluated record IDs; records are never padded by duplication |
| Controller persistence/resume | AlphaApollo addition | Source, config, backend identity, successful timing observations, failed attempts, fit, and decision must match |
| Evaluator concurrency | Optional configuration | Serial by default; independent from ComBEE Map concurrency |

The OpenAI SDK and injected verl client do not expose a stable count of their own
internal retries. AlphaApollo records those physical-attempt counts as `UNKNOWN`
instead of claiming one request. The audit field
`calls_with_unknown_physical_attempts` counts affected logical calls, not an
invented number of HTTP attempts. Logical dispatches and hard call caps remain exact.
Resume identity binds a hash of the endpoint and provider options plus SDK retry,
timeout, model, sampling, tokenizer, and concurrency settings without persisting
API keys or raw endpoint URLs.

## Python integration

Apollo's adapters use the canonical interfaces provided by Hebe 0.2:

| Responsibility | Python package |
| --- | --- |
| Candidate lifecycle and promotion | `alphahebe.optimization.control` |
| Search budgets, sampling and scoring | `alphahebe.optimization.search` |
| Text optimization methods | `alphahebe.optimization.methods.text` |
| Model optimization methods | `alphahebe.optimization.methods.model` |
| Training service entry points | `alphahebe.api` |

Workflow adapters, verification scripts and examples use these same owners.

## Configuration

Bounded transport concurrency is owned by the generation endpoint:

```yaml
reflection_endpoint:
  base_url: http://127.0.0.1:8001/v1
  model: reflection-model
  temperature: 0.7
  request_timeout_s: 1200
  max_concurrency: 4
```

Adaptive ComBEE is opt-in:

```yaml
optimizer_config:
  run_dir: /durable/path/to/gepa-run
  reflection_strategy: combee
  reflection_minibatch_size: 16
  evaluation:
    parallel: false
    max_workers: 1
  combee:
    duplication_factor: 2
    batch_reflection: true
    require_concurrent_transport: true
    # Optional string or per-component mapping (the prompt optimizer's component
    # is current_candidate). AlphaApollo prepends the objective/background; the
    # body must retain <curr_param>/<side_info>.
    map_prompt_template: null
    aggregation_prompt_template: null
    retry:
      cache_completed_calls: true
      restore_rng_on_failure: true
    batch_controller:
      mode: adaptive
      candidate_sizes: [4, 9, 16, 25]
      warmup_repeats: 1
      plateau_fraction: 0.016
```

`warmup_repeats: 1` follows the paper's one-trial profiling procedure. Fixed,
reproducible control uses the same sampler without fitting:

```yaml
optimizer_config:
  reflection_strategy: combee
  reflection_minibatch_size: 16
  combee:
    duplication_factor: 2
    batch_reflection: true
    batch_controller:
      mode: fixed
      fixed_size: 16
```

Unknown fields and bool-as-int values are rejected. Adaptive mode requires a
durable `run_dir` and fails closed before execution if the declared backend is
not concurrent or batch reflection is disabled. During execution it also fails if
the backend is sequential, Map requests do not actually overlap, timing fields are
unavailable, independent examples are insufficient, hard call caps cannot afford
a candidate size, or resume identity changes. Failed profiling attempts are
persisted with unavailable timing fields recorded as `UNKNOWN`.

The run manifest is schema version 2 because it now binds full call budgets and
transport/controller identity. Schema-1 optimizer state from earlier
implementations is intentionally not resumable; start a fresh run directory.

Parallel evaluation additionally requires both the supplied task sampler and score
function to explicitly declare `thread_safe = True`; otherwise configuration fails
before GEPA starts. This declaration is separate from reflection transport
concurrency and is not needed for concurrent ComBEE Map calls.

## Evidence boundary

The earlier Circle Packing GEPA versus GEPA+ComBEE run used fixed `N=4`, physical
request concurrency 1, and the pre-full-integration implementation. It remains a
valid baseline for that commit only. It is not evidence for the concurrent
transport, retry transaction, adaptive sampler, or dynamic controller described
here. Its matched configuration, launch sequence, and independent reevaluation
procedure are documented below under
[Circle Packing Protocol](#circle-packing-protocol).

## Circle Packing Protocol

This fail-closed protocol compares GEPA against GEPA + ComBEE on Circle Packing
across 16 matched search arms executed in frozen AB/BA order, followed by
independent reevaluation of three checkpoints five times per arm (240 total
evaluations).

Earlier baseline numbers came from algorithm commit `37d84042` plus an
experiment-only observability commit `738d2775`, archived outside repository
history. Running the protocol below replicates the scientific design on the
current checkout rather than reproducing archived files byte-for-byte; report
outputs as a new experiment and never pool them with earlier results. The helper
accepts any OpenAI-compatible `/v1/chat/completions` endpoint exposing
`gpt-5.6-luna` and `gpt-5.6-terra` (historical runs used a loopback Codex CLI
adapter; record any alternative endpoint and model identity as a protocol
deviation).

### Frozen design

| Item | Value |
| --- | --- |
| Task and evaluator | AlphaApollo built-in `circle-packing-26` |
| Task / reflection model | `gpt-5.6-luna` / `gpt-5.6-terra` |
| Matched pairs | 4 per experiment, seeds 0–3, order AB/BA/AB/BA |
| Search | 20 proposals, Pareto selection, no cache or resume |
| Feedback / validation | 4 independent executions / 1 row |
| Task / verifier caps | 181 / 181 calls |
| Timeouts | 5,000 s model request; 600 s candidate; 57,600 s arm |
| AlphaApollo SDK retries | 0 for task and reflection requests |
| Concurrency | task, evaluation, and reflection transport all 1 |
| Checkpoints | selected final incumbent; last completed proposal; best in search |
| Final repeats | 5 paired attempts per checkpoint, 240 total |

Resource regimes test distinct questions:

| Experiment | GEPA Terra cap | ComBEE Terra cap | Interpretation |
| --- | ---: | ---: | --- |
| `equal-resource` | 20 | 20 | Same reflection ceiling; ComBEE may complete fewer proposals. |
| `equal-opportunity` | 20 | 60 | Both can complete 20 proposals; ComBEE funds 2 Map + 1 Reduce per proposal. |

ComBEE is fixed at `N=4`, duplication factor 2, two `[4, 4]` Map shards, and one
Reduce call, matching the reported baseline rather than testing adaptive
batching or concurrent Map execution.

### 1. Checkout and endpoint check

```bash
git rev-parse HEAD
python -m pip install -e '.[alphahebe-gepa]'
podman build -t alphaapollo-circle-packing:py311 \
  -f examples/math/circle_packing/Containerfile .

export MODEL_BASE_URL=http://127.0.0.1:18081/v1
export ALPHAAPOLLO_API_KEY='replace-with-endpoint-credential'
curl --fail --silent "$MODEL_BASE_URL/models"
```

Send one small `/chat/completions` request to each model before launching.
Record the commit, Python and GEPA versions, `pip freeze`, container image ID,
endpoint implementation, and exact model identifiers. Never write API keys into
YAML, logs, or Git.

### 2. Generate configurations

Use a fresh directory; generation refuses to overwrite existing evidence.

```bash
export EXPERIMENT_ROOT="$PWD/runs/gepa-combee-circle-packing-$(date -u +%Y%m%dT%H%M%SZ)"
python -m examples.math.circle_packing.gepa_combee_protocol generate \
  --root "$EXPERIMENT_ROOT" \
  --base-url "$MODEL_BASE_URL" \
  --sandbox-image alphaapollo-circle-packing:py311
```

This writes `protocol.json`, `run-sequence.tsv`, and 16 self-contained YAML
files under `configs/{equal-resource,equal-opportunity}/pair-{1..4}/{gepa,combee}.yaml`.
Each YAML binds unique AlphaHebe and GEPA output directories and freezes:

```yaml
alphaapollo:
  learning:
    prompt_search:
      optimizer: gepa
      steps: 20
      batch_size: 4
      budget:
        task_calls: 181
        reflection_calls: 20  # 60 only for equal-opportunity ComBEE
        verify_calls: 181
        max_tokens: 32768
        wall_time_s: 57600
      optimizer_config:
        reflection_strategy: standard  # combee in the ComBEE arm
        reflection_minibatch_size: 4
        candidate_selection_strategy: pareto
        cache_evaluation: false
        evaluation: {parallel: false, max_workers: 1}
        resume: false
```

ComBEE arms additionally freeze:

```yaml
combee:
  duplication_factor: 2
  batch_reflection: true
  require_concurrent_transport: false
  retry: {cache_completed_calls: true, restore_rng_on_failure: true}
  batch_controller: {mode: fixed, fixed_size: 4}
```

Review and archive the manifest, YAML files, and checksums before any formal
model call.

### 3. Launch searches and independent reevaluations

```bash
python -m examples.math.circle_packing.gepa_combee_protocol run \
  "$EXPERIMENT_ROOT/run-sequence.tsv" --dry-run
python -m examples.math.circle_packing.gepa_combee_protocol run \
  "$EXPERIMENT_ROOT/run-sequence.tsv"
```

The launcher executes serially, writes start/completion/failure markers and
driver logs, sets `ALPHAAPOLLO_BASE_URL` from each resolved YAML so shell
overrides cannot redirect reflection calls, stops on first failure, and refuses
to overwrite started arms. Do not selectively rerun a single failed arm under
the same experiment ID.

Search acceptance requires:

- 16 completed markers and zero failed markers;
- two Maps, one Reduce, and no fallback for every completed ComBEE proposal;
- four distinct stochastic Workflow executions per reflection;
- budget truncation preserved on equal-resource ComBEE without extra calls;
- full visibility of model failures, retries, and `UNKNOWN` physical-attempt
  counts.

Then run the 240 independent reevaluations:

```bash
python -m examples.math.circle_packing.gepa_combee_protocol reevaluate \
  "$EXPERIMENT_ROOT/run-sequence.tsv" --dry-run
python -m examples.math.circle_packing.gepa_combee_protocol reevaluate \
  "$EXPERIMENT_ROOT/run-sequence.tsv"
```

This extracts the selected final incumbent from AlphaHebe plus the last and best
candidates from persisted GEPA state. Each paired attempt shares the
request-side seed:

```text
100000 + experiment_index*10000 + pair*1000 + repeat*10 + checkpoint_index
```

Records append to `reevaluation/records.jsonl`. Invalid or exceptional attempts
remain in the dataset with `sum_radii=0` and are never dropped or retried.
Provider enforcement of seed, temperature, and top-p remains `UNKNOWN` unless
separately proven.

### 4. Analysis contract and adaptive follow-up

Evaluate direct evaluator `sum_radii`, not normalized in-search reward. For each
experiment and checkpoint, report all-attempt GEPA and ComBEE means,
`ComBEE − GEPA` over four matched-pair mean differences with paired bootstrap
CI, valid-only quality and valid/exception/zero-score rates, completed/partial
rounds, Luna/Terra calls and tokens, reflection and total time, and
byte-identical prompt comparisons. The five repeats are repeated measurements
within each pair, not 20 independent units; a CI crossing zero indicates an
unresolved direction rather than equivalence.

Treat adaptive/concurrent ComBEE as a separate preregistered experiment rather
than modifying the fixed-`N=4` baseline in place:

```yaml
reflection_endpoint:
  max_concurrency: 4
optimizer_config:
  run_dir: /fresh/durable/run-dir
  reflection_strategy: combee
  reflection_minibatch_size: 16
  combee:
    require_concurrent_transport: true
    batch_controller:
      mode: adaptive
      candidate_sizes: [4, 9, 16, 25]
      warmup_repeats: 1
      plateau_fraction: 0.016
```

Fix GEPA's comparison budget before observing results, verify real Map overlap,
and report controller observations.

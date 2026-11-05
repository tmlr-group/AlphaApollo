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
transport/controller identity. Schema-1 optimizer state from the earlier PR
implementation is intentionally not resumable; start a fresh run directory.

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
procedure are documented in
[`gepa_combee_circle_packing_protocol.md`](gepa_combee_circle_packing_protocol.md).

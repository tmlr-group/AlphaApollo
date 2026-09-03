# Circle Packing GEPA versus GEPA + ComBEE protocol

This protocol turns the experiment summarized in PR #335 into a repeatable,
fail-closed run on the current PR branch. It generates 16 matched search arms,
runs them in a frozen AB/BA order, and independently reevaluates three checkpoints
five times per arm (240 evaluations total).

## Evidence boundary

The numbers in PR #335 came from algorithm commit `37d84042` plus an
experiment-only observability commit `738d2775`. The latter and its Codex CLI bridge
are archived in the experiment bundle, not in the public PR history. The commands
below therefore replicate the same scientific design on the current PR head; they
do not reproduce the old files byte-for-byte. Report the output as a new experiment
and never pool it silently with the earlier result.

The helper accepts any OpenAI-compatible `/v1/chat/completions` endpoint exposing
`gpt-5.6-luna` and `gpt-5.6-terra`. The historical run used a loopback Codex CLI
adapter. If another endpoint is used, record its implementation and model identity
as a protocol deviation.

## Frozen design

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
| Concurrency | task, evaluation and reflection transport all 1 |
| Checkpoints | selected final incumbent; last completed proposal; best in search |
| Final repeats | 5 paired attempts per checkpoint, 240 total |

The resource regimes answer different questions:

| Experiment | GEPA Terra cap | ComBEE Terra cap | Interpretation |
| --- | ---: | ---: | --- |
| `equal-resource` | 20 | 20 | Same reflection ceiling; ComBEE may complete fewer proposals. |
| `equal-opportunity` | 20 | 60 | Both can complete 20 proposals; ComBEE funds 2 Map + 1 Reduce per proposal. |

ComBEE is fixed at `N=4`, duplication factor 2, two `[4, 4]` Map shards and one
Reduce call. This intentionally reproduces the reported baseline design rather
than testing adaptive batching or concurrent Map execution.

## 1. Checkout and validate the endpoint

```bash
gh pr checkout 335
git rev-parse HEAD
python -m pip install -e '.[alphahebe-gepa]'
podman build -t alphaapollo-circle-packing:py311 \
  -f examples/circle_packing/Containerfile .

export MODEL_BASE_URL=http://127.0.0.1:18081/v1
export ALPHAAPOLLO_API_KEY='replace-with-endpoint-credential'
curl --fail --silent "$MODEL_BASE_URL/models"
```

Before formal execution, make one small `/chat/completions` request to each model.
Record the commit, Python and GEPA versions, `pip freeze`, container image ID,
endpoint implementation and exact model identifiers. Never write the API key into
YAML, logs or Git.

## 2. Generate all configurations

Choose a fresh directory; generation refuses to overwrite existing evidence.

```bash
export EXPERIMENT_ROOT="$PWD/runs/gepa-combee-circle-packing-$(date -u +%Y%m%dT%H%M%SZ)"
python -m examples.circle_packing.gepa_combee_protocol generate \
  --root "$EXPERIMENT_ROOT" \
  --base-url "$MODEL_BASE_URL" \
  --sandbox-image alphaapollo-circle-packing:py311
```

The command writes `protocol.json`, `run-sequence.tsv`, and 16 self-contained YAML
files under:

```text
configs/{equal-resource,equal-opportunity}/pair-{1..4}/{gepa,combee}.yaml
```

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

Review and archive the manifest, YAML files and checksums before any formal model
call.

## 3. Launch the 16 searches

```bash
python -m examples.circle_packing.gepa_combee_protocol run \
  "$EXPERIMENT_ROOT/run-sequence.tsv" --dry-run
python -m examples.circle_packing.gepa_combee_protocol run \
  "$EXPERIMENT_ROOT/run-sequence.tsv"
```

The launcher runs serially, writes start/completion/failure markers and driver logs,
sets `ALPHAAPOLLO_BASE_URL` from each resolved YAML so an unrelated shell override
cannot redirect reflection calls, stops at the first failure, and refuses to
overwrite a started arm. Do not selectively rerun one failed arm under the same
experiment ID.

Acceptance checks after search:

- exactly 16 completed markers and no failed marker;
- every completed ComBEE proposal has two Maps, one Reduce and no fallback;
- every reflection uses four distinct stochastic Workflow executions;
- equal-resource ComBEE retains budget truncation rather than receiving extra calls;
- model failures, retries and unknown physical-attempt counts remain visible.

## 4. Run 240 independent reevaluations

```bash
python -m examples.circle_packing.gepa_combee_protocol reevaluate \
  "$EXPERIMENT_ROOT/run-sequence.tsv" --dry-run
python -m examples.circle_packing.gepa_combee_protocol reevaluate \
  "$EXPERIMENT_ROOT/run-sequence.tsv"
```

The command extracts the selected final incumbent from AlphaHebe and the last and
best candidates from persisted GEPA state. Each paired attempt uses the same
request-side seed:

```text
100000 + experiment_index*10000 + pair*1000 + repeat*10 + checkpoint_index
```

Results are appended to `reevaluation/records.jsonl`. Invalid or exceptional
attempts remain outcomes with `sum_radii=0`; they are never dropped or retried.
Provider enforcement of seed, temperature and top-p is `UNKNOWN` unless separately
proven by the endpoint.

## 5. Analysis contract

The primary value is direct evaluator `sum_radii`, not normalized in-search reward.
For each experiment and checkpoint, report:

- all-attempt GEPA and ComBEE means;
- `ComBEE − GEPA` over four matched-pair mean differences and its paired bootstrap CI;
- valid-only quality, valid, exception and zero-score rates;
- completed/partial rounds, Luna/Terra calls and tokens, reflection and total time;
- byte-identical prompts as negative-control-like comparisons.

The five repeats are repeated measurements within each pair, not 20 independent
experimental units. An interval crossing zero means the direction is unresolved,
not that the methods are equivalent.

## 6. Adaptive/concurrent PR-head follow-up

Treat adaptive/concurrent ComBEE as a new preregistered experiment. Do not edit the
baseline design in place. Its ComBEE configuration should include at least:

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

That study must choose GEPA's comparison budget before observing results, verify
real Map overlap, and report controller observations. It tests PR #335's new systems
path and is not a continuation of the fixed-`N=4` baseline.

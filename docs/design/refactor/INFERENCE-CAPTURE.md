# Inference Capture and DataProto Bridge

Status: **implemented draft; Learning and Architecture review required**.

This document defines what Group 0 supplies so a rollout is not lost before
Learning consumes it. It does not copy verl's `DataProto` implementation or
move vLLM ownership into Common.

## The storage result

One inference is represented by an immutable `InferenceCaptureRecord` manifest:

```text
InferenceCaptureRecord JSON manifest (ArtifactStore)
├── semantic request/response
├── batch_size and model/session/request identity
├── tensor_batch
│   └── field → ArrayArtifact → content-addressed bytes
├── non_tensor_batch
│   └── field → ArrayArtifact → safe NumPy or per-element JSON
├── meta_info and backend_metadata
├── explicitly allowlisted raw_backend fields
└── dispositions[]
    └── every observed field: captured | unavailable | omitted | rejected
```

The manifest and every array are stored through `ArtifactStore`; hashes are
checked again when read. A trajectory event should include the manifest's
`ArtifactRef` in `artifact_refs`. JSONL remains the audit index and semantic
history; ArtifactStore holds large token/tensor payloads.

```text
vLLM/SGLang/API generation
          │
          ├─ runtime view ───────────────→ DataProto → reward/advantage/trainer
          │
          └─ InferenceRecorder
                ├─ arrays/manifests ─────→ ArtifactStore
                └─ manifest ArtifactRef ─→ TrajectoryEvent JSONL
```

DataProto is not the database. v2's `DataProto.save_to_disk()` calls `pickle`,
which binds files to Python classes and can execute code while loading. The
durable format uses safe JSON, NumPy with `allow_pickle=False`, and raw tensor
bytes with explicit dtype/shape/device.

## Exact v2-compatible rollout fields

TRAINING and FULL require the six fields returned by the v2 vLLM rollout:

| Tensor field | Meaning | Typical shape |
|---|---|---|
| `prompts` | padded prompt token IDs | `[B, prompt_len]` |
| `responses` | padded generated token IDs | `[B, response_len]` |
| `input_ids` | prompt and response concatenated | `[B, total_len]` |
| `rollout_log_probs` | sampling-time log probability per response token | `[B, response_len]` |
| `attention_mask` | valid-token mask | `[B, total_len]` |
| `position_ids` | model position IDs, possibly higher-rank for multimodal models | leading dimension `B` |

All additional tensor keys presented by a backend are also captured in
TRAINING/FULL. All aligned `non_tensor_batch` arrays and JSON-safe `meta_info`
and backend metadata are retained. Object-dtype arrays such as v2
`raw_prompt` are encoded element-by-element as JSON instead of pickled.

Some values exist only before v2 mutates its input. In particular, v2 may
`pop("raw_prompt_ids")` while preparing vLLM inputs. The implemented
`run_rollout_and_capture` serializes the input batch before invoking the backend,
and persists that input manifest before invoking the backend. If rollout fails,
`RolloutExecutionError.input_capture` still points to the recoverable input.
After success it stores the output batch and an explicit `output_to_input`
index for every output row. Input and output have separate batch sizes. When
vLLM uses `n > 1`, its adapter must supply the actual repeat order through
`sample_mapping_factory`; the recorder refuses to guess. Recording only the
returned DataProto cannot recover values that rollout code already discarded.
The unaligned output manifest is also persisted before mapping validation; a
`RolloutAlignmentError` carries both input and output references if adapter
configuration is wrong.

These useful values are usually **not inference outputs** and must not be
fabricated:

| Later Learning field | Producer |
|---|---|
| `token_level_scores`, `token_level_rewards` | reward computation |
| `old_log_probs`, `ref_log_prob` | actor/reference-policy computation |
| `advantages`, `returns` | advantage estimator |

`InferenceCaptureRevision` currently reserves a sidecar schema for later fields;
its writer/chain validation is not implemented yet. Until Learning adds that
reviewed writer, it may construct a runtime-only view but must not mutate the
content-addressed base inference manifest.

## Save switches

| Preset | Stored by default | Intended use |
|---|---|---|
| `none` | nothing observed | capture disabled |
| `semantic` | normalized request/response and backend metadata | API audit without token tensors |
| `training` | semantic plus all tensor/non-tensor/meta fields | default replayable rollout capture |
| `full` | training set plus eligible raw fields | explicit deep debugging |

Rules are deterministic:

1. the preset chooses the base field set;
2. `include_fields` may add a field or namespace such as `tensor.*`;
3. `exclude_fields` always wins;
4. raw fields also require `capture_raw_backend=True` and an exact
   `raw_backend_allowlist` entry;
5. raw fields have a per-field byte limit;
6. credential-like keys and non-JSON executable objects are rejected;
7. TRAINING/FULL fails if a required v2 tensor is absent, rejected, or excluded.

"Full" means every field supplied to the recorder that is safely encodable and
allowed by policy. It cannot include hidden provider state that the backend
never exposes. `dispositions` makes this boundary auditable with disjoint
statuses and machine-readable reason codes.

## How Learning uses it

The seed adapter is `alphaapollo.learning.adapters.DataProtoAdapter` because
DataProto remains Learning-owned. It lazily imports verl/torch, reloads and
hash-checks every artifact, validates dtype/shape/batch size, and calls:

```python
DataProto.from_dict(
    tensors=restored_tensors,
    non_tensors=restored_numpy_arrays,
    meta_info=record.meta_info,
)
```

Restored tensors intentionally start on CPU; the Learning runtime decides when
and where to call `DataProto.to(device)`.

Learning may replace or extend the adapter for a trainer, but should keep the
durable record readable and document algorithm-specific field mappings.

```python
rollout_output, stored = recorder.run_rollout_and_capture(
    rollout.generate_sequences,
    prompt_dataproto,
    model=model_name,
    request=semantic_request,
    response_factory=normalize_semantic_response,
    raw_factory=normalize_allowlisted_vllm_fields,
    sample_mapping_factory=vllm_output_to_input_rows,
    session_id=session_id,
)
trajectory_sink.append(event_with(stored.manifest_ref))
```

The concrete wrapper must normalize native vLLM objects into JSON-safe values;
the recorder never pickles arbitrary `RequestOutput` objects.

## Required reviewer decisions

Learning and Architecture reviewers should confirm:

1. whether the six required keys match the chosen verl revision;
2. the exact vLLM raw allowlist and normalization code;
3. the concrete vLLM `sample_mapping_factory` for `n > 1` repeat order;
4. multimodal payload retention and privacy limits;
5. which later reward/advantage fields use `InferenceCaptureRevision`;
6. retention/encryption/access policy for prompts, completions, tool output,
   ground truth, and verifier feedback;
7. GPU integration evidence on the Learning owner's branch.

Until reviewed, this is an implemented draft, not a frozen Learning protocol.

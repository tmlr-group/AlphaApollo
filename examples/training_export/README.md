# Authorized Apollo export and a fixed asynchronous SFT job

This opt-in Mac engineering profile:

1. runs two real Apollo calls on a caller-supplied, immutable, tiny Hugging Face
   checkpoint;
2. exports their native tokens with an explicit permitted use;
3. hands the export to Hebe's existing Apple Metal (MPS) SFT API.

It does not create a campaign, search or optimizer controller. The authored
color labels are synthetic integration inputs, not an independent benchmark or
evidence of model quality.

## Setup

Follow the [cross-repository guide](../../docs/guides/integrations/hebe/trajectory-to-sft.md)
for the Core, Diana and Hebe installation, the editable Apollo installation and
a synthetic checkpoint generator. Use that environment's Python and a fresh
output directory for every step. `checkpoint.json` serializes Hebe's checkpoint
identity.

## 1. Collect

```sh
python examples/training_export/collect.py checkpoint.json fresh-collection
```

The collector uses local model files and accepts checkpoints of up to 100,000
parameters. It writes `trajectories.jsonl`, `model-calls.json` (the native
capture) and `authorization.json`.

## 2. Export

Call `alphaapollo.integrations.hebe.training_export.export_authorized_sft` with
`trajectories`, `capture`, `authorization` (the three collection files), the
verified Hebe `ModelCheckpoint` as `checkpoint`, and a fresh `output`. The
returned bundle binds its read-only authorization, native projection, selected
batch and manifest.

The authorization must state the exact source SHA-256, selected task IDs,
native-capture SHA-256, checkpoint policy, explicit `offline-sft` use, label
provenance, authority and purpose.

- Possession of a trajectory never implies training permission. The caller is
  responsible for truthful authorization; the declaration is not an ACL or a
  cryptographic proof of consent.
- The projection excludes arbitrary runtime metadata and tool observations.
- Exact native token IDs must agree with Apollo's visible output, the captured
  messages and the verified checkpoint tokenizer. Missing native capture is
  rejected, never replaced with re-tokenized output.
- Diana's existing exact-match scorer supplies training verdicts. Valid wrong
  responses remain zero-score training rows under the explicit all-valid
  selection.

## 3. Train with the fixed job

Write a request JSON for `fixed_job.py` with:

| Field | Value |
| --- | --- |
| `export` | Path of the export directory from step 2. |
| `manifest_sha256` | Exact hash of the export manifest. |
| `worker_sha256` | SHA-256 of the exact `fixed_job.py` bytes. |
| `training` | Hebe's existing SFT request: `checkpoint`, `batch_path`, `batch_sha256`, `output_dir`, `total_steps: 2`, `learning_rate: 0.001`, `max_sequence_length: 64`, `seed: 23`, `lora: null`. `batch_path` must be `<export>/batch.json` and `output_dir` must be `<job-directory>/training`. |

```sh
python examples/training_export/fixed_job.py submit fresh-job --request fixed-request.json
# The submitting process exits. A separate bounded supervisor owns the worker.
python examples/training_export/fixed_job.py status fresh-job
# Only after the supervisor is lost:
python examples/training_export/fixed_job.py recover fresh-job
```

Job guarantees:

- Submission reserves a new directory before launching. Every later reader and
  worker checks the exact reserved request and export bytes.
- Training also requires a single-use launch token, the recorded worker and
  supervisor process identities, and the live supervisor lease. Invoking the
  internal worker directly cannot start training.
- Repeating a submission never dispatches again.
- Missing completion reports `pending-or-uncertain`; it is neither success nor
  permission to retry.
- Core owns the worker process group with a 180-second execution bound plus a
  10-second cleanup bound.
- `recover` uses exact PID and creation-time records. It stops only recorded
  owned processes, never replays training, and refuses while the original owner
  holds its lease.
- Success verifies the retained training receipt and published checkpoint.
  Transparent crash resumption is not promised.

## Reference run and evidence

The reference end-to-end run is limited to two collection calls of one output
token each, two MPS training updates and one bounded checkpoint-consumer
generation. A fixture or import check does not substitute for it. When
reproducing it:

- keep failed or partial attempts under their original identities;
- record the source commits, wheel/package hashes, model files, protocol and
  request digests, training losses, weight delta, native token receipts, process
  absence and the checkpoint actually loaded.

## Scope and limits

- This export targets the existing MPS SFT consumer only.
- DPO needs chosen/rejected pairs and a frozen reference-cache identity, which
  these single trajectories do not supply.
- Online GRPO and related consumers need complete policy groups and actual
  behavior log probabilities, which these records do not supply.
- Neither trainer is silently substituted, and this profile accepts neither.
- Linux/NVIDIA and broader independent evaluator/UI acceptance are not covered
  by the reference run.

# Authorized Apollo export and a fixed asynchronous SFT job

This opt-in Mac engineering profile continues Apollo #694. It runs two real Apollo
calls on a caller-supplied immutable tiny Hugging Face checkpoint, exports their
native tokens with explicit permitted use, and hands the export to Hebe's existing
Apple Metal SFT API. It does not create a campaign, search, or optimizer controller.
The authored color labels are synthetic integration inputs, not an independent
benchmark or evidence of model quality.

The exporter requires an exact source SHA-256, selected task IDs, native-capture
SHA-256, checkpoint policy, explicit `offline-sft` use, label provenance, authority,
and purpose. Possession of a trajectory never implies training permission. The
caller is responsible for truthful authorization; this declaration is not an ACL
or a cryptographic proof of consent. The selected projection excludes arbitrary
runtime metadata and tool observations. Exact native token IDs must agree with
Apollo's visible output, captured messages, and the verified checkpoint tokenizer.
Missing native capture is rejected rather than replaced with re-tokenized output.
Diana's existing exact-match scorer supplies training verdicts. Valid wrong
responses remain zero-score training rows under the explicit all-valid selection.

Follow the [cross-repository guide](../../docs/guides/integrations/hebe/trajectory-to-sft.md)
for the exact Core, Diana and Hebe profile, the editable Apollo installation and
a synthetic checkpoint generator. The Apollo wheel in `mac-metal-20261113`
predates this exporter. Use a fresh output directory and the selected
environment's Python. `checkpoint.json` serializes Hebe's checkpoint identity.
The collector accepts up to 100,000 parameters and uses local model files.

```sh
python examples/training_export/collect.py checkpoint.json fresh-collection
```

Call `alphaapollo.integrations.hebe.training_export.export_authorized_sft` with
`trajectories`, `capture`, `authorization`, the verified Hebe `ModelCheckpoint`,
and a fresh `output`. Collection writes the three source paths as
`trajectories.jsonl`, `model-calls.json`, and `authorization.json`.
The returned bundle binds its read-only authorization, native projection, selected
batch and manifest. Pin the exact manifest hash in the fixed request.

The request for `fixed_job.py` contains `export`, `manifest_sha256`,
`worker_sha256` (the exact script bytes), and `training`. The latter is Hebe's
existing SFT request: `checkpoint`, `batch_path`, `batch_sha256`, `output_dir`,
`total_steps: 2`, `learning_rate: 0.001`, `max_sequence_length: 64`, `seed: 23`,
and `lora: null`. Output must be `<job-directory>/training`.

```sh
python examples/training_export/fixed_job.py submit fresh-job --request fixed-request.json
# The submitting process exits. A separate bounded supervisor owns the worker.
python examples/training_export/fixed_job.py status fresh-job
```

Submission reserves a new directory before launching. Every later reader/worker
checks the exact reserved request and export bytes. Training additionally requires
a single-use launch token, the recorded worker and supervisor process identities,
and the live supervisor lease; directly invoking the internal worker cannot
start training. Repeating a submission never
dispatches again. Missing completion remains `pending-or-uncertain`; it is not a
success or permission to retry. Core owns the worker process group with a
180-second execution bound and an additional 10-second cleanup bound. Exact
PID/creation-time records permit `recover` after loss of the supervisor; recovery
stops only recorded owned processes, never replays training, and refuses while the
original owner holds its lease. Success verifies the retained training receipt and
published checkpoint. This example does not promise transparent crash resumption.

The frozen real witness is limited to two collection calls of one output token
each, two MPS training updates, and one bounded checkpoint-consumer generation.
Preserve failed or partial attempts under their original identities. Record the
source commits, wheel/package hashes, model files, protocol/request digests,
training losses, weight delta, native token receipts, process absence, and the
checkpoint actually loaded. A fixture or import check is not this real witness.

Applicability: this export is for the existing MPS SFT consumer. DPO requires
chosen/rejected pairs and a frozen reference-cache identity, which these single
trajectories do not supply. Online GRPO and related consumers require complete
policy groups and actual behavior log probabilities; these records do not supply
them. Neither trainer is silently substituted, and neither is accepted by this
profile. Linux/NVIDIA and broader independent evaluator/UI acceptance remain
outside this witness.

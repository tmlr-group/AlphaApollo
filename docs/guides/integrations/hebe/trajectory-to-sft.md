# Debug Apollo trajectory capture, Diana scoring and Hebe training

Run this exercise on an Apple Silicon Mac to follow two self-authored color
tasks from Apollo inference through Diana exact-match scoring and two Hebe
supervised fine-tuning (SFT) updates. It uses a tiny local model and a loopback
HTTP endpoint. The scores measure agreement with the exercise's frozen labels.

## Prepare the environment

The [approved Apple Silicon bundle](https://github.com/tmlr-group/AlphaSystems-artifacts/releases/tag/wheel-bundle-cef5e2ef1d22) contains an Apollo wheel that
includes the exporter. Use the example files from the Apollo and Hebe revisions
named in its manifest. The earlier `mac-metal-20261113` profile requires the
editable Apollo step described below.

Use Bash, uv and Python 3.11+ with venv support and a working PyTorch MPS
backend. Use the current Apollo checkout for all commands. Set
`ALPHA_HEBE_CHECKOUT` to the absolute path to the Hebe checkout for its tiny
checkpoint fixture. Resolve ordinary dependencies from your package index or
from a populated uv cache with `UV_OFFLINE=1`. Collection and training use
local files and require loopback access to `127.0.0.1`.

| Distribution | Requirement | Role |
| --- | --- | --- |
| Core | `alphacore[process]` | The fixed worker's process supervision and ownership checks. |
| Apollo | `alphaapollo[api]` | Local OpenAI-compatible transport, trajectory capture and export. |
| Diana | `alphadiana` | The library's `ExactMatchScorer`, called by Apollo during export. |
| Hebe | `alphahebe[apple-metal-sft]` | Verified checkpoint loading and the Apple Metal SFT backend. |

Use the approved manifest and its matching wheelhouse. Set
`ALPHA_CORE_CHECKOUT` to the reviewed AlphaCore checkout, select the profile
below, and run **Install the selected profile** from its `docs/getting-started.md`
in the same shell from the AlphaApollo checkout. The block sets `quick_root`
and activates the environment.

```bash
alpha_packages=alphacore,alphaapollo,alphadiana,alphahebe
alpha_requirements=('alphacore[process]' 'alphaapollo[api]' alphadiana 'alphahebe[apple-metal-sft]')
```

If you selected `mac-metal-20261113`, its Apollo wheel predates
`training_export`. Install the Apollo source from the checkout in the active
environment and record the Git revision.

```bash
uv pip install --python "$VIRTUAL_ENV/bin/python" --no-deps -e . &&
python -m pip check
```

Check the installed runtime before collecting trajectories.

```bash
python -I - <<'PY'
import torch

from alphaapollo.integrations.hebe.training_export import export_authorized_sft
from alphadiana.scorer.exact_match import ExactMatchScorer
from alphahebe.improvement_service.api import run_apple_metal_sft

assert torch.backends.mps.is_available(), "PyTorch MPS is unavailable"
PY
```

## Capture two Apollo trajectories

Create the synthetic checkpoint with Hebe's fixture generator, then pass the
serialized checkpoint identity to Apollo. The collector writes the protocol
before its two generation requests. Each request is limited to one output
token. The fixture supplies a model and tokenizer that work with these prompts.

```bash
python -I - "$quick_root" "$ALPHA_HEBE_CHECKOUT" <<'PY' &&
import json
import sys
from dataclasses import asdict
from pathlib import Path

root = Path(sys.argv[1]).resolve()
hebe = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(hebe / "examples/model_opt_methods"))
from verify_sampling import create_tiny_checkpoint

checkpoint = create_tiny_checkpoint(root / "baseline")
(root / "checkpoint.json").write_text(json.dumps(asdict(checkpoint)), encoding="utf-8")
PY
NO_PROXY=127.0.0.1,localhost,::1 no_proxy=127.0.0.1,localhost,::1 \
  python -I examples/training_export/collect.py "$quick_root/checkpoint.json" "$quick_root/collection"
```

| File | What to check |
| --- | --- |
| `checkpoint.json` | Verified model weights, tokenizer and chat-template identity. Keep the referenced checkpoint files in place for the entire run. |
| `collection/protocol.json` | Frozen prompts, labels, checkpoint and call budget. |
| `collection/trajectories.jsonl` | Two completed Apollo records, each with a single final assistant text turn. |
| `collection/model-calls.json` | Two actual requests with native prompt and response token IDs. The collector also writes this file after partial failure, so check the command status and trajectory count. |
| `collection/authorization.json` | Selected trajectory IDs, source and capture SHA-256, checkpoint policy, labels and their provenance, declared authority and purpose, and `permitted_use: ["offline-sft"]`. |

The collector issues this authorization for its own synthetic inputs. For other
data, obtain authority covering offline SFT for the exact trajectories and
captured tokens, and preserve who granted it, the purpose and how the labels
were established. Treat the JSON as a provenance record bound to the exact
input bytes and rely on the actual grant for authority. Keep the original
capture and authorization together in restricted storage.

## Score with Diana and publish the Hebe batch

Apollo checks input hashes, task IDs, checkpoint identity and native tokens
before publishing a read-only export. It calls Diana's `ExactMatchScorer` against
the frozen labels as part of this step. Read the verdicts in `export/batch.json`.
Valid wrong answers receive zero and remain in the `all_valid` batch.

```bash
python -I - "$quick_root" <<'PY'
import json
import sys
from dataclasses import asdict
from pathlib import Path

from alphaapollo.integrations.hebe.training_export import canonical, export_authorized_sft, sha256
from alphahebe.artifacts.model import ModelCheckpoint

root = Path(sys.argv[1]).resolve()
collection = root / "collection"
export = root / "export"
worker = Path("examples/training_export/fixed_job.py")
checkpoint = ModelCheckpoint.from_dict(json.loads((root / "checkpoint.json").read_bytes()))

manifest = export_authorized_sft(
    trajectories=collection / "trajectories.jsonl",
    capture=collection / "model-calls.json",
    authorization=collection / "authorization.json",
    checkpoint=checkpoint,
    output=export,
)
batch_path = export / "batch.json"
batch = json.loads(batch_path.read_bytes())
selection = batch["manifest"]
assert manifest["scoring"]["rule"] == "alphadiana.exact_match"
assert selection["selection"]["policy"] == "all_valid"
assert selection["status"] == "ready" and selection["selected_count"] == 2
for decision in selection["decisions"]:
    print(decision["task_id"], decision["score"], decision["success"])

request = {
    "export": str(export),
    "manifest_sha256": sha256((export / "manifest.json").read_bytes()),
    "worker_sha256": sha256(worker.read_bytes()),
    "training": {
        "checkpoint": asdict(checkpoint),
        "batch_path": str(batch_path),
        "batch_sha256": manifest["batch_sha256"],
        "output_dir": str(root / "job" / "training"),
        "total_steps": 2,
        "learning_rate": 0.001,
        "max_sequence_length": 64,
        "seed": 23,
        "lora": None,
    },
}
(root / "fixed-request.json").write_bytes(canonical(request))
PY
```

| File | What crosses the boundary |
| --- | --- |
| `export/authorization.json` and `export/capture.json` | The retained authorization and the validated native-token projection. The original capture hash is `source_capture_sha256` in the manifest. |
| `export/batch.json` | The Hebe `SFTDataset` with source token rows, Diana scores and selection decisions. Look under `manifest.decisions` for the per-trajectory score and verdict. |
| `export/manifest.json` | Hashes that bind the source, export, authorization and Hebe batch. The `scoring` entry binds the Diana rule, the frozen labels and their provenance. |
| `fixed-request.json` | Pins the exact export manifest and worker script bytes, and references the original checkpoint, exact batch hash and fresh output path. |

This handoff uses the Diana scorer directly. For workloads that use Hebe's
native Diana evaluator or sampler, follow
[AlphaHebe's verified evaluation provider contract](https://github.com/tmlr-group/AlphaHebe/blob/main/docs/development/package-provenance.md#verified-evaluation).
Semantics of this batch are limited to SFT. Preference pairs for DPO and
behavior log probabilities for on-policy GRPO are absent.

## Submit and verify Hebe training

Submit once. This reserves `job/` and returns `submitted`. Run the documented
status command again if it reports `pending-or-uncertain`. The supervisor has
a 180-second execution bound and a further 10-second cleanup bound.

```bash
python -I examples/training_export/fixed_job.py submit "$quick_root/job" --request "$quick_root/fixed-request.json" &&
python -I examples/training_export/fixed_job.py status "$quick_root/job"
```

Run the verification after status reports `state: succeeded`. The status
reader checks that the training receipt and published checkpoint still match
the recorded bytes.

```bash
python -I - "$quick_root" <<'PY'
import json
import math
import sys
from pathlib import Path

from alphahebe.artifacts.model import ModelCheckpoint
from alphahebe.integrations.bindings.huggingface import load_checkpoint

root = Path(sys.argv[1])
job = root / "job"
result = json.loads((job / "result.json").read_bytes())
trained = json.loads((job / "trained.json").read_bytes())
manifest = json.loads((root / "export/manifest.json").read_bytes())
before = ModelCheckpoint.from_dict(json.loads((root / "checkpoint.json").read_bytes()))
after = ModelCheckpoint.from_dict(trained["checkpoint"])
assert result["state"] == "succeeded"
assert trained["batch_sha256"] == manifest["batch_sha256"]
assert trained["runtime"]["device"] == "mps"
assert trained["completed_steps"] == len(trained["losses"]) == 2
assert all(math.isfinite(loss) for loss in trained["losses"])
assert after.policy.weights_digest != before.policy.weights_digest
assert after.policy.tokenizer_digest == before.policy.tokenizer_digest
assert after.policy.chat_template_digest == before.policy.chat_template_digest
load_checkpoint(after)
print(json.dumps({"steps": 2, "losses": trained["losses"], "checkpoint": after.directory}))
PY
```

Keep `job/result.json`, `job/trained.json`, and
`job/training/{result.json,checkpoint/}`. They record the job state, losses and
the checkpoint consumed by the reload check. The
[recorded Mac run](../../../validation/2026-11-14-authorized-sft-export.md)
also verifies a generation from the reloaded checkpoint.

## Troubleshoot by the last verified stage

| Symptom | Where to look |
| --- | --- |
| Wheel missing, digest mismatch or dependency resolution fails | Inspect Core's `wheel-verification.json` if produced. Check the manifest, wheelhouse, selected providers and your uv index/cache. If `training_export` cannot be imported, check which Apollo installation is active. |
| MPS assertion fails | Inspect `torch.backends.mps.is_built()` and `torch.backends.mps.is_available()` in the active environment. Check the host architecture and Torch version against the selected MPS profile. |
| Collection fails or capture is partial | Check the collector traceback and the `train-red/` and `train-blue/` run directories. Check local checkpoint files, the parameter limit, loopback access and proxy exclusions. Keep the partial run and use a fresh collection directory for a new capture. |
| Export rejects the input | Compare the original file hashes, trajectory IDs and checkpoint policy with `collection/authorization.json`. Check the native capture for matching messages and token IDs. Missing native IDs require a new capture with an endpoint that records them. |
| A score differs from what you expected | Compare the assistant text in the trajectory with the frozen label in `export/manifest.json` and the corresponding decision in `export/batch.json`. A completed zero-score decision is a valid result. |
| Submission rejects the request | Check the exact manifest and worker hashes, the batch digest and path, and `output_dir`. The destination must be a fresh job directory. Keep the exported files at their original paths. |
| Status is failed or remains unresolved | Read `job/supervisor.log`, `job/worker.log`, `job/result.json` if present, and the owner/process records in `job/worker.json` and `job/processes/`. After supervisor loss, `python -I examples/training_export/fixed_job.py recover "$quick_root/job"` checks the lease and cleans up recorded processes. `uncertain-no-replay` leaves the training outcome unresolved and starts no new job. |
| Status or the checkpoint reload fails after training | Check `job/trained.json`, the batch and checkpoint digests, and the files under `job/training/checkpoint/` before accepting the output. |

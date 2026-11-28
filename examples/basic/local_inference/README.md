# Small local inference

The smallest live Apollo run: one solver, one step, one turn, no tools and no
verifier, against a local OpenAI-compatible server (llama.cpp serving
Qwen2.5-0.5B-Instruct).

## Set up

Follow the [local development and model profile guide](../../../docs/guides/environments/mac-local-development.md)
for setup, server commands, cleanup, and the Qwen2.5-0.5B and optional
Qwen3-4B profiles. The `qwen3_4b_*.yaml` recipes are separate; the 0.5B
defaults below do not change when you use them.

## Run

With the verified local server listening, run from the checkout:

```bash
source .venv/bin/activate
export RUN_EVIDENCE="$(mktemp -d /tmp/apollo-local-XXXXXX)"
export NO_PROXY=127.0.0.1,localhost,::1
export no_proxy="$NO_PROXY"
python -m alphaapollo.workflows.main --config examples/basic/local_inference/workflow.yaml \
  --set "output.directory=$RUN_EVIDENCE/single"
python -m alphaapollo.workflows.main --config examples/basic/local_inference/workflow.yaml \
  --set "dataset.path=$PWD/examples/basic/local_inference/batch.jsonl" \
  --set "output.directory=$RUN_EVIDENCE/batch"
python examples/basic/local_inference/inspect_results.py "$RUN_EVIDENCE/batch" \
  --inputs examples/basic/local_inference/batch.jsonl > "$RUN_EVIDENCE/batch-summary.json"
python -m json.tool "$RUN_EVIDENCE/batch-summary.json"
```

Use a fresh output directory for each run. Stop only the server process you
started after validation.

## What the recipe fixes

- Runtime: Apollo's `openai_compatible` generation adapter with the
  `text_only` environment. The model's text is the output; no answer parsing
  is applied.
- Prompt: `roles.model_default` from the installed prompt resources, which
  sends no system message.
- Transport: loopback (`127.0.0.1:8080`), a dummy API key, zero retries, a
  60-second request timeout.
- Sampling: 128 output tokens, greedy (temperature 0), seed 0, one turn,
  concurrency 1.
- The server sets the 2,048-token context. No hosted fallback or model-based
  judge is configured.
- The expected answers in `single.jsonl` and `batch.jsonl` are read only by
  the inspection script, never sent to the model.

## Outputs and inspection

| File | Contents |
| --- | --- |
| `workflow_results.jsonl` | Completion status and final text |
| `trajectories.jsonl` | Requests, raw responses, usage, served model IDs, finish reasons, truncation, service times |

Step checkpoints retain completed work if a later step fails.

`inspect_results.py` exits non-zero on missing or empty execution evidence and
reports exact-text matches separately. Review mismatches to tell wrong answers
from formatting failures. Missing usage stays `null`, never zero. This tiny
smoke set is not a benchmark or evidence of scientific capability.

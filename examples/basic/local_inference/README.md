# Small local inference

This is one solver, one step, one turn, and no tools or verifier. It uses
Apollo's existing production `openai_compatible` generation adapter and
`text_only` environment. The model's text is the output contract; no parsing
requirement is disabled. `roles.model_default` comes from the installed prompt
resources. Expected answers in the synthetic fixtures are only read by the
inspection script, not supplied to the model.

Follow the [development setup guide](../../../docs/guides/environments/mac-local-development.md)
and [validated profile, server and benchmark guide](../../../docs/guides/environments/mac-local-profiles.md).
An explicitly selected [Qwen3-4B tool profile](../../../docs/guides/environments/mac-qwen3-workbench.md)
is available for the later workbench acceptance; the 0.5B defaults below remain unchanged.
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

Use a fresh output directory for each run. `workflow_results.jsonl` records
normal completion and final text; `trajectories.jsonl` records requests, raw
responses, usage, served model IDs, finish reasons, truncation, and service
times. Step checkpoints retain completed work on later failures.

The inspector rejects missing/empty execution evidence and reports exact-text
matches separately. Review mismatches for wrong answers versus formatting
failures. This tiny smoke set is not an independent benchmark or evidence of
scientific capability. Empty/unavailable usage stays `null`, never zero.

The recipe fixes loopback, a dummy API key, zero transport retries, a 60-second
request timeout, 128 output tokens, greedy sampling, seed 0, one turn, and
concurrency 1. The server sets the 2,048-token context. No hosted fallback or
model-based judge is configured. Stop only the server process you started
after validation; the setup guide includes cleanup commands.

# Scientific tool bundle review validation

Reviewed PR: #590, source head `cd8bb19ae548b9710c11bb1b2354af796e37656b`.
Target Bio revision: `c137b528596c8828989834c838684b76930717f1`.
Validation date: 2026-10-01. These are engineering checks, not biological admission.

## Repairs

- Model acceptance now checks all retained Environment steps when an external
  model groups multiple tool calls into one turn. Before the fix, a real six-tool
  DeepSeek run was incorrectly marked incomplete because only three final steps
  were counted. Regression coverage also rejects truncation in an earlier call.
- File verification, bounded reads and matrix snapshot staging share one streaming
  reader. Every consumer exhausts it before publishing bytes, so regular-file,
  size and digest validation stay in one place. Matrix decoding remains sandboxed.

## Executed evidence

A registered Pi session using `deepseek-flash` through the DeepSeek API completed
all six scientific tools in 24.17 seconds. It used constructed inputs, the checked-in
prompt and only the granted tools. Pathway enrichment consumed the DE artifact
returned in that episode. The CLI reported `model_execution_passed` after checking
complete model-visible scientific JSON for every retained tool step.

The real container suite passed both tests in 32.71 seconds: two-run replay/native
comparison and malformed-input policy/cleanup. Images were built from this PR:

- Analysis: `sha256:61deca13fddef63b19efe693e1e83f973879363782d4e7b512b130651911f752`.
- Retrieval: `sha256:75cf0762737b1fb185a9fa63c522c8a2b717b0329701091327fc550ffa9e070e`.

Replay retains original artifacts and receipts. Native numeric comparisons use
`rtol=1e-6`, `atol=1e-8`; failure checks verify unchanged sandbox restrictions.
Raw inputs and model trajectories are operator-retained, not committed.

## Remaining admission boundary

Existing real K562 STATE captures were inspected without reading protected outcomes.
One manifest matches its H5AD bytes, but the historical H5AD has numeric feature IDs.
Later captures have named genes; a matching complete manifest and pathway reference
were not established. None is promoted to an admitted six-tool bundle. The captured
release gate and per-tool release statuses remain pending/Not ready.

The successful DeepSeek run validates the registered Pi route. It does not certify
Claude availability, the earlier experimental Codex transport, formal evaluation,
scientific understanding, or production readiness of every dataset/reference.

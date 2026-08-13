# Reasoning Runtime and Workflows

The refactored stack has one dependency direction:

```text
alphaapollo.workflows -> alphaapollo.reasoning -> alphaapollo.common
```

Reasoning owns complete agent trajectories and semantic verification. Workflows
owns the strict versioned topology, generic batched executor, resource
composition, prepared-input loading, and result persistence. New workflow modes
are presets interpreted by the generic executor; there is no dedicated
`VanillaWorkflow` class.

The pre-refactor evaluation, scoring, resume, report, and interactive consumers
remain available while their durable trajectory projections are migrated. They
are outside the new Runtime and WorkflowExecutor contracts and are not deleted
as part of this vertical slice.

## Runtime contract

`AgentRuntime.run_batch()` is the primary operation. Each active slot owns its
messages, Environment state, and result. Every recorded turn keeps the exact
Generation request, Generation response, and following Environment transition.
The Generation response is the sole owner of provider usage, native token ids,
log probabilities, and provenance; Runtime does not copy those facts into a
second usage record. The AlphaApollo runtime batches the active requests, steps
one homogeneous Environment batch with an active mask, and terminates and closes
all owned slots on normal completion, truncation, failure, or cancellation.

The Generation-facing seam follows PR #189: one request maps to one response,
`generate_batch()` preserves cardinality and identity, and responses do not
contain nested candidates. Issue #186 has no implementation PR yet, so the
Environment batching/projection adapter remains narrow and replaceable. Runtime
does not decode tool calls; the injected Environment projection owns conversion
of Generation responses to actions and continuation messages.

The application composition root does not resolve named Workflow tools until
#186 supplies the Common tool-schema/EnvironmentBatch registry. It therefore
rejects `sampling.tool_choice` before allocating a backend instead of silently
running a tool-configured recipe without schemas. Programmatic Runtime callers
may still inject concrete schemas and an Environment-owned projector directly.

## Workflow and verification contracts

`WorkflowExecutor` interprets `agent` and `verifier` steps from validated YAML.
Slots at the same step and target are dispatched through one `run_batch()` or
`verify_batch()` call. Ordered transitions provide branching and explicitly
bounded revision loops; ensemble selection is deterministic.

`AgentVerifier` only renders configured input, calls its injected
`AgentRuntime.run_batch()`, and normalizes configured structured output.
`Lean4Verifier` implements the same `Verifier` result contract without using a
model runtime.

## Migration and schema boundary

This refactor intentionally removes the old top-level
`alphaapollo.reasoning.ReasoningWorkflow` protocol and the independent
`scripts/run_vanilla_workflow.py` / `scripts/run_workflow.py` entrypoints. These
are breaking removals: internal callers must use `Workflow`,
`WorkflowExecutor`, or the package entrypoint shown below. Evaluation and
interactive consumers that still require durable events, resume/reporting, or
certification remain on the legacy implementation until those semantics can be
migrated without loss.

The top-level `alphaapollo.reasoning` namespace now exports only the canonical
singular Runtime and Verification contracts. Legacy solver/session/telemetry and
certification names are no longer lazy aliases there; retained applications use
their explicit legacy module paths. This prevents `AgentVerifier`, `Verifier`,
and Runtime names from silently resolving to the superseded implementation.
Answer extraction, run-directory layout, and the legacy usage-to-cost reducer
now live under `alphaapollo.reasoning.eval`, their actual application owner,
rather than appearing as core Reasoning contracts.

New Runtime, Verification, and Workflow records live only in their semantic
packages. This change neither adds records to nor depends on the centralized
`alphaapollo.schema` package. Existing centralized models remain untouched for
Common consumers and are explicitly left to the #186/#183 schema-owner
migration.

## Running the offline example

From the repository root:

```bash
bash examples/reasoning/run_aime24_vanilla.sh
```

This delegates directly to:

```bash
python -m alphaapollo.workflows.main \
  --config examples/reasoning/configs/aime24_vanilla.yaml
```

The example intentionally uses the fake backend and a text-only Environment, so
it requires neither a GPU nor an external service. Its run config points to a
PR-#191-compatible `public.jsonl` shape; ground truth, grading, and lineage fields
are absent rather than filtered at prompt time. Results are written to
`runs/aime24_vanilla/workflow_results.jsonl`, and complete child trajectories to
`runs/aime24_vanilla/trajectories.jsonl`.

For a real OpenAI-compatible endpoint, select `openai_compatible` in each
runtime's backend options and provide `base_url` plus the resolved model. Dataset
preprocessing and evaluation scoring remain separate commands owned by their
respective workstreams.

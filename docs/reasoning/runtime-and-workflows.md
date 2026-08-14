# Reasoning Runtime and Workflows

The refactored stack has one dependency direction:

```text
alphaapollo.workflows -> alphaapollo.reasoning -> alphaapollo.common
```

Reasoning owns complete agent trajectories and semantic verification. Workflows
owns the strict versioned topology, generic batched executor, resource
composition, prepared-input loading, and result persistence. New workflow modes
are presets interpreted by the generic executor; there is no dedicated
per-preset Workflow engine.

Evaluation scoring, resume, and reporting remain application-owned, but all new
cells execute through the canonical `run_workflow` composition root. The old
interactive engine and compatibility launchers have been removed.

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
contain nested candidates. Until that sibling PR lands, the current-main build
keeps a pre-#189 request/backend adapter behind feature discovery. A committed
stacked-contract test exercises PR #189's concrete records and backend base; on
the combined tree the canonical path is selected and the adapter is not used.

PR #195 supplies the #186 Common registry, gateway, Environment projection, and
isolated execution contracts. Per-slot batching and the active-mask scheduler
remain Reasoning-owned; Runtime passes provider tool calls through unchanged,
and the injected Environment owns normalization, execution, and continuation
messages.

The application composition root resolves `role.tools` through Common's
canonical `ToolCatalog`, supplies the corresponding OpenAI-compatible schemas to
the Runtime, and grants each Environment only the current task's tools. Unknown
or internal-only native tools fail before backend allocation. The compatibility
`<python_code>` ingress is separately opt-in through
`environment.options.enable_python_code`; it is never advertised as a native
provider tool.

## Workflow and verification contracts

`WorkflowExecutor` interprets `agent` and `verifier` steps from validated YAML.
Slots at the same step and target are dispatched through one `run_batch()` or
`verify_batch()` call. Ordered transitions provide branching and explicitly
bounded revision loops. Validation explores ordered routing together with its
finite edge budgets, so a fallback is accepted only when execution can actually
return to the source enough times to exhaust earlier matching routes. Validation
fails closed above 100 uses per edge or 100,000 explored routing states rather
than allowing adversarial configuration to make parsing unbounded. Ensemble
selection is deterministic. An ensemble must
declare whether it groups exact output text or an explicitly declared answer;
empty/unparseable branches abstain instead of winning a vote. A terminal
verifier branch is eligible only when its verdict is `pass`, and the shipped
declared-answer preset requires an explicit `Final answer: <answer>` marker.

`AgentVerifier` only renders configured input, calls its injected
`AgentRuntime.run_batch()`, and normalizes configured structured output.
`Lean4Verifier` implements the same `Verifier` result contract without using a
model runtime. Role fields are validated against their consumer: agent steps
cannot declare `output_format`, agent-backed verifier roles require a prompt,
input template, and `json` or `verdict-line` output, and Lean4 roles must leave
those AgentVerifier-only fields unset, including omitting `system_prompt`.
Changing the verifier role/resource does not change the Workflow step or
transition graph. Lean4's trusted source template must contain exactly one active
`{{proof}}` hole as the complete body of a theorem, lemma, or example; only
closing `end` commands for surrounding namespaces/sections may follow. Comments,
strings, quotations, and metaprogramming declarations cannot host the hole. Every
verification result retains the exact candidate, its digest, and its producing
result reference, so a verdict or witness cannot be reassigned to a different
final answer.

## Migration and schema boundary

This refactor removes the old top-level `ReasoningWorkflow` protocol, plural
`reasoning.runtimes` / `reasoning.workflows` implementations,
the preset-specific Workflow class, the solver/session loop, and their duplicate script
entrypoints. Internal callers must use `Workflow`, `WorkflowExecutor`, or the
package entrypoint shown below. Evaluation runs through that configured Workflow
entrypoint, with out-of-loop scoring owned by `alphaapollo.workflows.evaluation`.

The top-level `alphaapollo.reasoning` namespace now exports only the canonical
singular Runtime and Verification contracts. No solver/session or certification
compatibility aliases remain. This prevents `AgentVerifier`,
`Verifier`, and Runtime names from silently resolving to a superseded
implementation.
Answer extraction and scoring live under `alphaapollo.workflows.evaluation` rather
than appearing as core Reasoning contracts.

The remaining sibling-owned seams are explicit:

- rebase onto #189 and remove the pre-#189 private request records and backend
  adapter after that PR lands;
- replace bare trajectory ids and add a partial-run recorder when the durable
  Workflow persistence contract is extended. Failed evaluation cells currently
  mark metric evidence `unavailable` and rerun instead of claiming a false
  complete zero-cost trace. Provider-omitted or invalid usage is likewise
  reported as `partial`; an explicit provider-reported zero remains a complete
  zero.

Runtime, Verification, and Workflow records live only in their semantic
packages. Persistent Common records are likewise owned by component-level
`schemas.py` modules under artifacts, execution/tools, and trajectory; Learning
adapter records live with that adapter. There is no centralized schema package.

## Running the AIME 2026 examples

From the repository root:

```bash
bash examples/workflows/run_aime26_vanilla.sh
```

This delegates directly to:

```bash
python -m alphaapollo.workflows.main \
  --config examples/workflows/configs/aime26_vanilla.yaml
```

The vanilla example is the no-tool baseline. Its run config points to a
PR-#191-compatible prepared `public.jsonl`; ground truth, grading, and lineage
fields are absent rather than filtered at prompt time. Results are written to
`runs/aime26_vanilla/workflow_results.jsonl` as versioned summaries and trajectory
references. Complete Generation/Environment turns have a single persistence owner
in `runs/aime26_vanilla/trajectories.jsonl`.

For a real OpenAI-compatible endpoint, select `openai_compatible` in each
runtime's backend options and provide `base_url` plus the resolved model. Dataset
preprocessing and evaluation scoring remain separate commands owned by their
respective workstreams.

The native `bash` and compatibility `<python_code>` examples are available as
`run_aime26_tool.sh` and `run_aime26_cli.sh`. They use the same prepared AIME
boundary, vanilla solver-and-verifier Workflow, prompts, and persistence path.
Only their tool grants and tool-capable Environment settings differ.

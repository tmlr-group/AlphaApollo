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

PR #195 is the pending implementation of the #186 Common contracts. Until it
lands, Environment projection and transition records remain narrow, replaceable
seams on this branch. Per-slot batching and the active-mask scheduler remain
Reasoning-owned; Runtime does not decode tool calls, and the injected Environment
projection owns conversion of Generation responses to actions and continuation
messages. The canonical transition and sandbox shapes from #195 are covered by
stack-oriented adapters without eagerly importing Common execution dependencies.

The application composition root does not resolve named Workflow tools until
#186 supplies the Common tool registry, gateway, and projection contracts. It
therefore rejects non-empty `role.tools` and `sampling.tool_choice` before
allocating a backend instead of silently running a tool-configured recipe
without schemas. Programmatic Runtime callers may inject concrete schemas and
an Environment-owned projector directly; each `AgentTask.tools` grant is then
enforced as a schema subset, and an unknown grant fails before Environment or
backend work.

## External agent runtimes

`ExternalAgentRuntime` implements the same `AgentRuntime` contract for agents
that own their own model-to-tool loop (issue #197). `WorkflowExecutor`, the
presets, and `AgentVerifier` are unchanged; only the composition root learned
`runtime.type: external` and `environment.type: none`.

Because an external agent never calls a Generation backend and never steps an
Environment, both halves of a turn are reconstructed rather than driven:

- one turn per assistant output, closed by the tool results that answered it,
  so parallel tool calls collapse into a single turn instead of inventing
  generations;
- the transition is a canonical Common `EnvironmentTransition` whose
  `metadata["external"]` self-reports that it was synthesized, carrying an
  `EnvironmentObservation` for the tool results and zero reward;
- the request messages are a transcript reconstructed from observed events,
  flagged `provider_options["messages_reconstructed"]`, never presented as the
  context the external agent actually sent.

Trainability is settled by construction, not convention. External responses
carry no token ids, no logprobs, and no `Provenance`, so
`GenerationResponse.is_trainable` is `False`, and every `AgentResult.metadata`
records `policy_source="external_agent"` with `trainable=False`. A Learning-side
consumer must reject those records on a PPO/GRPO path rather than silently
mixing external text into an on-policy batch.

`run_batch()` here is bounded concurrency plus order-preserving return — one
session per task, no shared forward pass. Failures propagate as they do in the
AlphaApollo runtime; sessions and workspaces are released on success, failure,
and cancellation, and a cleanup failure never masks the error that caused it.

Three agents ship, each on its vendor's own documented headless seam, plus a
scripted `fake` for offline runs:

| `agent` | Command | System prompt | Exclusive tool surface |
|---|---|---|---|
| `claude_code` | `claude -p --output-format stream-json` | `--system-prompt` replaces | yes — `--tools ""` |
| `codex` | `codex exec - --json` | none; inlined into the prompt | no — its shell cannot be disabled |
| `pi` | `pi -p --mode json` | `--system-prompt` | yes — `--no-builtin-tools` |

The differences are contract-visible, not cosmetic. Codex records
`system_prompt_inlined` so no reader assumes it received a separate system
message, and it cannot be made a matched condition against the other two while
its own shell stays reachable. pi's seven built-in tool ids are exactly this
repository's `PUBLIC_TOOL_IDS` — they were vendored from it — so a bridged pi
run presents a byte-identical model-facing tool surface to the native path.

Isolation is on by default and load-bearing: Claude Code runs with
`--safe-mode` and `--no-session-persistence`, Codex with `--ephemeral`,
`--ignore-user-config`, and `--ignore-rules`, pi with `--no-session` and
`--no-approve`. Without them a run inherits whatever the operator's machine has
configured. Codex is only partly isolable — `--ignore-user-config` still loads
`$CODEX_HOME/agents/*.toml`, whose parse failures arrive as non-fatal `error`
items; those are counted in the trajectory metadata rather than turned into
observations, because startup noise must not invent turns.

Two pi quirks are handled explicitly because both are silent otherwise. It
announces one tool call twice — as a `toolCall` block inside the assistant
message and again as `tool_execution_start` — so calls are de-duplicated by id;
without that every tool-using run would report twice the calls it made. And it
exits zero with an empty assistant message when a provider rejects the request,
which is recorded as `external_error` with `empty_response` rather than as a
successful empty answer.
Unknown event types are recorded in `unhandled_event_types` instead of being
dropped, so a CLI upgrade shows up as visible drift rather than a shorter
trajectory, while a malformed line still fails loudly.

By default each agent uses its own native tools. Declaring `mcp_servers` on a
session instead serves AlphaApollo's catalog over MCP, so an external agent runs
the same tools, policy, and sandbox as the native path — see
[external-agent-tool-bridge.md](external-agent-tool-bridge.md) for the pipeline,
the per-agent costs, and runnable recipes. That is a runtime-resource setting;
`role.tools` stays rejected for every runtime until the #186 tool-schema
registry lands, so the composition root is unchanged.

Runnable recipes:

```bash
# Offline: scripted external agent, no CLI, credentials, or network.
python -m alphaapollo.workflows.main \
  --config examples/reasoning/configs/external_fake_vanilla.yaml

# Live workflows: one problem, four CLI invocations each.
python -m alphaapollo.workflows.main \
  --config examples/reasoning/configs/external_claude_smoke.yaml
python -m alphaapollo.workflows.main \
  --config examples/reasoning/configs/external_codex_smoke.yaml

# Live comparison: the same task through several agents, side by side.
python scripts/run_external_agent_smoke.py --agents claude_code,codex --out runs/smoke

# Bridged: the agent solves with AlphaApollo's tools instead of its own.
python -m alphaapollo.workflows.main \
  --config examples/reasoning/configs/external_claude_bridged_smoke.yaml
python scripts/run_external_agent_smoke.py --agents claude_code,codex,pi --bridged
```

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
package entrypoint shown below. `reasoning.eval.main` is retained only as the
evaluation application: it owns matrix scheduling, out-of-band scoring, resume,
and reports while delegating execution to `run_workflow`.

The top-level `alphaapollo.reasoning` namespace now exports only the canonical
singular Runtime and Verification contracts. No solver/session or certification
compatibility aliases remain. This prevents `AgentVerifier`,
`Verifier`, and Runtime names from silently resolving to a superseded
implementation.
Answer extraction, run-directory layout, and the legacy usage-to-cost reducer
now live under `alphaapollo.reasoning.eval`, their actual application owner,
rather than appearing as core Reasoning contracts.

The remaining sibling-owned seams are explicit:

- rebase onto #189 and remove the pre-#189 private request records and backend
  adapter after that PR lands;
- replace local Environment projection/transition records, bare trajectory ids,
  and the missing partial-run recorder when PR #195's canonical contracts land;
- enable configuration-driven real tools only after PR #195 supplies the registry
  and gateway. Failed evaluation cells currently mark metric evidence
  `unavailable` and rerun instead of claiming a false complete zero-cost trace.
  Provider-omitted or invalid usage is likewise reported as `partial`; an explicit
  provider-reported zero remains a complete zero.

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
`runs/aime24_vanilla/workflow_results.jsonl` as versioned summaries and trajectory
references. Complete Generation/Environment turns have a single persistence owner
in `runs/aime24_vanilla/trajectories.jsonl`.

For a real OpenAI-compatible endpoint, select `openai_compatible` in each
runtime's backend options and provide `base_url` plus the resolved model. Dataset
preprocessing and evaluation scoring remain separate commands owned by their
respective workstreams.

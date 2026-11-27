# Reasoning Runtime and Workflows

The refactored stack has one dependency direction:

```text
alphaapollo.task_service -> alphaapollo.workflows -> alphaapollo.reasoning
alphaapollo.workflows.setup -> domain implementations and tool bindings
alphaapollo.tool_execution -> alphacore execution mechanisms
```

Reasoning owns complete agent trajectories and semantic verification. Workflows
owns the strict versioned topology, generic batched executor, resource
composition and prepared-input loading. Apollo record schemas and persistence
live in `alphaapollo.records`. New workflow modes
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

The Generation-facing seam maps one request to one response:
`generate_batch()` preserves cardinality and identity, and responses do not
contain nested candidates. The canonical path uses the concrete Generation
records and backend base.

Execution contracts have explicit owners: reusable execution
mechanisms in Core, Apollo grants and message bindings in `tool_execution`, and
trajectory semantics in `records`. Per-slot batching and the active-mask scheduler
remain Reasoning-owned; Runtime passes provider tool calls through unchanged,
and the injected Environment owns normalization, execution, and continuation
messages.

The application composition root resolves `role.tools` through the
canonical Core `ToolCatalog` with Apollo tool grants, supplies the corresponding OpenAI-compatible schemas to
the Runtime, and grants each Environment only the current task's tools. Unknown
or internal-only native tools fail before backend allocation. The compatibility
`<python_code>` ingress is separately opt-in through
`environment.options.enable_python_code`; it is never advertised as a native
provider tool.

### Python tool error feedback

The `<python_code>` compatibility path returns a standardized, non-terminal
model-facing failure payload (production default `differentiated`) from a shared
serializer used by both production and offline Python Environments:

```json
{
  "ok": false,
  "status": "failed",
  "call_id": "call-1",
  "tool_id": "python",
  "stdout": "",
  "stderr": "Traceback ...",
  "exit_code": 1,
  "error": {
    "stage": "execute",
    "code": "nonzero_exit",
    "attempted": true
  }
}
```

| Stage | Code | Meaning |
| --- | --- | --- |
| `execute` | `nonzero_exit` | Python ran and returned a non-zero exit code |
| `timeout` | `execution_timeout` | Configured execution limit was reached |
| `execute` | `execution_cancelled` | Process was cancelled |
| `parse` / `policy` / `acquire` | typed error code | Call was rejected before execution (`attempted: false`) |

Host exception details stay sanitized by the Environment capture boundary, while
audit metadata keeps the full canonical response. `tools.max_tool_calls` bounds
per-role, per-episode attempts (counting valid and malformed calls, not
over-budget refusals). Failed calls are never auto-retried; the model must emit
revised code on the next turn.

For controlled feedback ablations, `python_code_generic_feedback` (fixed message
`Python execution failed`) and `python_code_missing_feedback` (failure identity
without details) project only internal `python_code` failures and leave other
public tools in `differentiated` mode. Configuration rejects either redacted mode
unless an effective solver or LLM-verifier role is granted `python_code`.

Python repair success counts only a subsequent successful Python call within the
same branch, role, round, and tool stream; answering correctly after abandoning
the tool is tracked separately as task correctness. Result ledgers re-reduce
tool calls, failures, repairs, and token costs from digest-bound `traj.jsonl`
and report `metrics_evidence_status` (`complete`, `partial`, or `unavailable`),
so lost trajectory events or corrupt execute-stage failures without a canonical
`tool_id` are never published as zeros.

## External agent runtimes

`ExternalAgentRuntime` implements the same `AgentRuntime` contract for agents
that own their own model-to-tool loop. `WorkflowExecutor`, the
presets, and `AgentVerifier` are unchanged. `environment.type: none` preserves
the vendor-owned loop, while a real Environment routes the exclusive external
tool surface back through the Runtime.

An external agent never calls a Generation backend, so the generation half is
always reconstructed. The Environment half has two explicit modes:

- one turn per assistant output, closed by the tool results that answered it,
  so parallel tool calls collapse into a single turn instead of inventing
  generations;
- without an Environment, the canonical transition self-reports synthesis in
  `metadata["external"]` and carries zero reward;
- with an Environment, MCP calls cross an authenticated per-task loopback
  socket into the Runtime-owned Environment. Its real transitions, reward,
  limits, timeout, and termination reason are retained; an unbridged/native
  tool event makes the run fail instead of being mislabeled as Environment-owned;
- native and external runtimes initialize through the same `EnvironmentContext`
  and seed resolver. A non-empty text observation becomes the external session's
  prompt. Rich observations use an explicit session attachment hook; pi and
  `codex_via_pi` preserve text/image blocks, while a session without that
  capability fails before launch instead of stringifying or dropping media.
  Init metadata is retained on the result;
- a terminal transition closes the Environment action boundary: later MCP calls
  receive a non-retryable `environment_terminated` without another step. Once
  the terminal reply is sent, the Runtime grants `post_termination_grace_s`
  (default 30 seconds) for a final answer, then cancels a still-running external
  process tree. The episode keeps the Environment's termination reason while
  process cancellation remains explicit in external metadata;
- the request messages are a transcript reconstructed from observed events,
  flagged `provider_options["messages_reconstructed"]`, never presented as the
  context the external agent actually sent.

Trainability is settled by construction, not convention. External responses
carry no token ids, no logprobs, and no `Provenance`, so
`GenerationResponse.is_trainable` is `False`, and every `AgentResult.metadata`
records `policy_source="external_agent"` with `trainable=False`. A Hebe training
consumer must reject those records on a PPO/GRPO path rather than silently
mixing external text into an on-policy batch.

`run_batch()` here is bounded concurrency plus order-preserving return, with no
shared forward pass. The default remains one isolated session per task. An
external Runtime may opt into `reuse_workspace: true` and `reuse_session: true`;
session reuse requires workspace reuse and is supported for Codex and Pi.
Codex continues its native thread with `codex exec resume <thread-id> -`.
Pi reopens one Runtime-owned transcript for each task branch. Different Workflow
inputs and branches have separate conversations. Each Pi invocation starts a
new turn counter when `session.max_turns` is configured. Failures propagate as they do in the AlphaApollo runtime;
sessions and workspaces are released on success, failure, and cancellation, and
a cleanup failure never masks the error that caused it.

Native Workflow runs reject a non-empty output directory unless an enabled
Workflow-memory run is explicitly resuming. Before the next Workflow step can
start, every completed step is atomically stored as
`workflow-step-NNNNNN.json`, including its full output and any producing Agent
trajectory. The canonical aggregate files are still written on successful
completion. If a later evaluator times out or crashes, the last candidate and
trajectory therefore remain available without claiming a completed result.

Three native agent runners ship, plus an explicit Codex-through-pi runner and a
scripted `fake` for offline runs:

| `agent` | Command | System prompt | Exclusive tool surface |
|---|---|---|---|
| `claude_code` | `claude -p --output-format stream-json` | `--system-prompt` replaces | yes — `--tools ""` |
| `codex` | `codex exec - --json` | none; inlined into the prompt | no — `apply_patch` remains independently registered when `shell_tool=false` |
| `codex_via_pi` | `pi -p --mode json --provider openai-codex` | `--system-prompt` | yes — `--no-builtin-tools` |
| `pi` | `pi -p --mode json` | `--system-prompt` | yes — `--no-builtin-tools` |
| `agy` | `agy --input-format stream-json --output-format stream-json`, in `bwrap` | body of a per-run custom agent | yes — custom agent whose only built-in tool reads agy's saved images, see [agy](external-agent-tool-bridge.md#using-agy-antigravity-cli) |

The differences are contract-visible, not cosmetic. Native Codex records
`system_prompt_inlined` so no reader assumes it received a separate system
message, and it cannot be made a matched condition while its own shell stays
reachable. `codex_via_pi` selects pi's `openai-codex` provider but keeps pi as
the agent loop, so its metadata records both that logical agent and
`runner="pi"`; it is not a claim that `codex exec` itself became exclusive.
pi's seven built-in tool ids are exactly this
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

By default each agent uses its own native tools. `role.tools` and
`runtime.options.tools` mean the same thing here as for an AlphaApollo runtime —
these tools, through the same catalog, policy, and sandbox — and the composition
root delivers them over MCP instead of through an Environment. See
[external-agent-tool-bridge.md](external-agent-tool-bridge.md) for the pipeline,
the per-agent costs, and runnable recipes.

Two safety properties are shared with the native path rather than reimplemented:
`ensure_safe_environment_input()` gates every task before it reaches an external
process, and each agent is spawned in its own process group so a timeout takes
down the shell commands and MCP servers it started rather than orphaning them.

Runnable recipes:

```bash
# Offline: scripted external agent, no CLI, credentials, or network.
python -m alphaapollo.workflows.main \
  --config examples/math/aime/configs/external_fake_vanilla.yaml

# Live workflows: one problem, four CLI invocations each.
python -m alphaapollo.workflows.main \
  --config examples/math/aime/configs/external_claude_smoke.yaml
python -m alphaapollo.workflows.main \
  --config examples/math/aime/configs/external_codex_smoke.yaml

# Live comparison: the same task through several agents, side by side.
python -m alphaapollo.reasoning.agents.external.smoke --agents claude_code,codex --out runs/smoke

# Bridged: the agent solves with AlphaApollo's tools instead of its own.
python -m alphaapollo.workflows.main \
  --config examples/math/aime/configs/external_claude_bridged_smoke.yaml
python -m alphaapollo.reasoning.agents.external.smoke --agents claude_code,codex,pi --bridged
```

## Workflow metadata and resource ownership

The executor and agent-backed verifier write execution identity fields after
copying the caller's metadata, so their identity values take precedence.
Runtime controls have field-specific rules.

| Key | Owner | Values and consumer |
| --- | --- | --- |
| `actor` | Workflow executor or `AgentVerifier` | Fixed to `solver` for agent steps and `verifier` for agent-backed verification. The Runtime and Environment lifecycle use it to identify the execution actor. |
| `role` | Workflow executor or `AgentVerifier` | The configured role ID for the current step. It is configurable and may be renamed; it is not the resource name. |
| `workflow_input_id`, `workflow_name`, `workflow_step_id`, `branch_index`, `iteration` | Workflow executor | Stable invocation coordinates used by trajectory, memory, and persistence consumers. |
| `verification_request_id` | `AgentVerifier` | The verification request identity used to correlate the verifier task and result. |
| `environment_config` | Environment lifecycle | Reads the supplied mapping (default `{}`) when building the environment context. |
| `environment_user_prompt` | Workflow executor | Supplies the rendered prompt before memory context is appended. The lifecycle uses it as the environment prompt. |
| `agent_memory_context` | Workflow memory and runtime | When workflow memory renders nonempty context, the executor replaces any caller value. Otherwise the caller value survives. When the environment supplies an initial observation, the runtime appends nonblank context to the first model message. The lifecycle removes this key from the environment's public metadata. |

Caller and memory metadata may add descriptive keys, but they cannot replace
executor-owned coordinates. Memory metadata that collides with executor fields
fails before the Runtime is called. The Environment lifecycle consumes
`actor` first and falls back to `role` only for legacy tasks that have no actor;
the resulting value is stored as `EnvironmentContext.actor`. This keeps the
fixed actor contract separate from configurable role IDs.

Runtime and verifier resource names are configuration identifiers. An agent
role resolves its `target` in `RunConfig.runtimes`; a verifier role resolves
its `target` in `RunConfig.verifiers`, and an agent-backed verifier may then
reference a runtime through its own options. Names such as `solver` and
`verifier_runtime` are conventional identifiers, not reserved semantic names,
so renaming them is supported as long as all references are updated together.

## Configuration, plans, records, and persistence

Configuration records and their loading facade remain in `workflows.config`, so
Hydra path resolution, unknown-key rejection, defaults, and configuration
digests keep one compatibility owner. Route conditions and graph validation live
in `workflows.graph`; both config validation and the executor call its typed
condition matcher. `workflows.plans.WorkflowPlan` owns the immutable topology
and lookup indexes. `records.Workflow` remains an alias for that plan for
existing callers, while `records` owns step, result, and historical run
records.

Durable `workflow_results` and incremental step checkpoints are owned by
`workflows.persistence`. The established `data.persist_results` and
`data.IncrementalWorkflowRecorder` names delegate to that boundary, preserving
imports and wire formats while keeping input loading and private-gold alignment
separate from writes. Live execution and resume use the same plan traversal and
transition conditions; persistence records the effects without becoming a second
executor.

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
declared-answer preset asks its solver roles for the answer inside
`<answer>...</answer>` as `\boxed{...}`, keeping the explicit
`Final answer: <answer>` marker as a fallback for a truncated branch. Vote-key
extraction resolves the same span the scorer does — after the last `</think>`,
then the last closed `<answer>` block — and widens to the whole text only when
that span declares nothing, so branches are grouped by what they stand behind
rather than by rejected scratch work.

`AgentVerifier` only renders configured input, calls its injected
`AgentRuntime.run_batch()`, and normalizes configured structured output.
Shared role and Environment prompt resources resolve through
`alphaapollo.prompts`; Workflow roles select them with `prompt_ref`.
The reference owns both the system and user template: inline role prompts and
step-level user-template overrides remain a compatibility path but cannot be
combined with it. `roles.model_default` deliberately resolves to an empty system
instruction, which Runtime omits rather than sending as an empty system message;
it does not assert that the provider adds a semantic default instruction.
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

That binding is why the three single-branch solver presets end on a terminal
`certify` verifier step rather than on the finalizer. A judgment is scored only
when it is bound to the selected output, and an agent finalizer rewrites the
text an earlier verifier saw, so a preset ending on `final` records
`inconclusive` regardless of what its verifier said. Judging the finalizer's own
output makes the binding hold by construction. `vanilla_ensemble` deliberately
still ends on `final`: `selection._output_key` abstains for any terminal
verification whose verdict is not `pass`, which would silently shrink the
electorate and fail the run outright when every branch abstains. Two
consequences of the terminal step are worth knowing: a run's verifier-round
count now includes the certification call, so a first-try pass reports two
rounds, and `certified` stays `false` — `VerificationResult` accepts a
certificate only with `trust_level >= 2`, zero false-positive risk, and a
witness, none of which `AgentVerifier` supplies. Passing is not certifying.

The shipped verifier role asks for `verdict-line` output rather than JSON.
Its candidates are mathematics, so its feedback is too, and JSON requires the
model to escape every backslash inside a free-text string: on three AIME 2026
problems across two tool arms, 6 of 11 verifier replies were discarded at
`json.loads`, five of them on `\le`, `\sqrt`, or `\rho`. Verdict lines need no
escaping, and putting the verdict on the first line keeps it readable when a
reply is cut off at the sampling limit. The prompt and the parser must agree —
a prompt demanding JSON under a `verdict-line` parser discards 100% of
judgments — so a test pins that every shipped verifier role's prompt names the
format its `output_format` selects. `verdict-line` carries no structured
`details` object; nothing consumed the JSON `details` field, which was never
persisted in `canonical/workflow_results.jsonl`.

A reply that could not be read is recorded as `inconclusive`, because that is
the only verdict the contract allows, and counted separately in the report as
`unreadable verifier outputs` so it does not read as a verifier that
deliberated and declined to decide.

## Migration and schema boundary

This refactor removes the old top-level `ReasoningWorkflow` protocol, plural
`reasoning.runtimes` / `reasoning.workflows` implementations,
the preset-specific Workflow class, the solver/session loop, and their duplicate script
entrypoints. Internal callers must use `Workflow`, `WorkflowExecutor`, or the
package entrypoint shown below. Evaluation runs through that configured Workflow
entrypoint, with out-of-loop scoring owned by `alphaapollo.workflows.scoring`.

The top-level `alphaapollo.reasoning` namespace now exports only the canonical
singular Runtime and Verification contracts. No solver/session or certification
compatibility aliases remain. This prevents `AgentVerifier`,
`Verifier`, and Runtime names from silently resolving to a superseded
implementation.
Online answer extraction belongs to `alphaapollo.domains.math.answers` and
`alphaapollo.reasoning.verification.answers`. Workflow scoring invokes the
Diana-owned formal grader through the configured evaluation boundary.

The remaining sibling-owned persistence seam is explicit: replace bare
trajectory ids and add a partial-run recorder when the durable Workflow
persistence contract is extended. Failed evaluation cells currently mark metric
evidence `unavailable` and rerun instead of claiming a false complete zero-cost
trace. Provider-omitted or invalid usage is likewise reported as `partial`; an
explicit provider-reported zero remains a complete zero.

Runtime, Verification, and Workflow records live only in their semantic
packages. Core artifacts and execution tools own their reusable `schemas.py` contracts;
Apollo trajectory schemas live under `records.trajectory`. Hebe integration
records live with the integration. There is no centralized schema package.

## Running the AIME 2026 examples

From the repository root:

```bash
bash examples/math/aime/run_aime26_vanilla.sh
```

This delegates directly to:

```bash
python -m alphaapollo.workflows.main \
  --config examples/math/aime/configs/aime26_vanilla.yaml
```

The vanilla example is the no-tool baseline. Its run config points to a
prepared `public.jsonl`; ground truth, grading, and lineage
fields are absent rather than filtered at prompt time. The established resumable
evaluator writes each cell beneath
`runs/aime26_vanilla/no_tool/pNNNN/sample-SSS/`, including `result.json`,
`traj.jsonl`, and canonical Workflow persistence. Aggregate results are written
to `evaluation.json` and `report.md`.

For a real OpenAI-compatible endpoint, select `openai_compatible` in each
runtime's backend options and provide `base_url` plus the resolved model. Dataset
preprocessing remains an offline step; the Workflow command delegates configured
scoring, resumption, trajectory metrics, and reporting to the evaluation package.

The compatibility `<python_code>` and native `bash` examples are available as
`run_aime26_tool.sh` and `run_aime26_cli.sh`, respectively. They use the same prepared AIME
boundary, solver-and-verifier topology, and persistence path. Their tool grants,
tool-capable Environment settings, and solver role prompts differ.

The prompts differ because they have to. A grant reaches the API without
reaching the model's instructions: measured on a 27B server over three AIME 2026
problems, `aime26_cli.yaml` offered `bash` on every solver turn and drew zero
calls, because no packaged role prompt named a tool. Each tool arm now selects
the preset whose solver prompts state the tool, what it runs, and when it is
worth a call -- `preset/bash_reasoning.yaml` and
`preset/python_code_reasoning.yaml`. The vanilla arm keeps the packaged
`roles.*` prompts unchanged, so it remains the baseline the tool arms are
compared against.

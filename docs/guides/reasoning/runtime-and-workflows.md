# Reasoning Runtime and Workflows

This guide describes the agent Runtime contract, external agent runtimes, and
how configured Workflows drive them. Recipe syntax, commands, and output
records are in the [workflow reference](../../../alphaapollo/workflows/README.md).

The stack has one dependency direction:

```text
alphaapollo.task_service -> alphaapollo.workflows -> alphaapollo.reasoning
alphaapollo.workflows.setup -> domain implementations and tool bindings
alphaapollo.tool_execution -> alphacore execution mechanisms
```

| Package | Owns |
| --- | --- |
| `alphaapollo.reasoning` | Complete agent trajectories, semantic verification, per-slot batching and the active-mask scheduler |
| `alphaapollo.workflows` | Strict versioned topology, the generic batched executor, resource composition, prepared-input loading, and application-owned scoring, resume, and reporting |
| `alphaapollo.records` | Apollo record schemas and persistence, including trajectory semantics |
| `alphaapollo.tool_execution` | Apollo tool grants and message bindings |
| AlphaCore | Reusable execution mechanisms |

Workflow modes are presets interpreted by the generic executor; there is no
per-preset Workflow engine. Every cell executes through the canonical
`run_workflow` composition root.

## Running the AIME 2026 examples

From the repository root:

```bash
bash examples/math/aime/run_aime26_vanilla.sh
```

This delegates to:

```bash
python -m alphaapollo.workflows.main \
  --config examples/math/aime/configs/aime26_vanilla.yaml
```

- The vanilla example is the no-tool baseline. Its run config points to a
  prepared public split (`data/aime2026_30/v1/public/train.parquet`); ground
  truth, grading, and lineage fields are absent rather than filtered at prompt
  time.
- The resumable evaluator writes each cell beneath
  `runs/aime26_vanilla/no_tool/pNNNN/sample-SSS/`, including `result.json`,
  `traj.jsonl`, and canonical Workflow persistence. Aggregate results go to
  `evaluation.json` and `report.md`.
- For a real OpenAI-compatible endpoint, select `openai_compatible` in each
  runtime's backend options and provide `base_url` plus the resolved model.
- Dataset preprocessing is an offline step; the Workflow command delegates
  configured scoring, resumption, trajectory metrics, and reporting to the
  evaluation package.

The tool arms `run_aime26_tool.sh` (`<python_code>` compatibility path) and
`run_aime26_cli.sh` (native `bash`) use the same prepared AIME boundary,
solver-and-verifier topology, and persistence path. Their tool grants,
tool-capable Environment settings, and solver role prompts differ:

- A grant reaches the API but not the model's instructions; with no role prompt
  naming the tool, a solver offered `bash` did not call it.
- Each tool arm therefore selects a preset whose solver prompts state the tool,
  what it runs, and when it is worth a call: `preset/bash_reasoning.yaml` and
  `preset/python_code_reasoning.yaml`.
- The vanilla arm keeps the packaged `roles.*` prompts unchanged, so it remains
  the baseline the tool arms are compared against.

## Runtime contract

`AgentRuntime.run_batch()` is the primary operation.

- Each active slot owns its messages, Environment state, and result.
- Every recorded turn keeps the exact Generation request, Generation response,
  and following Environment transition.
- The Generation response is the sole owner of provider usage, native token
  ids, log probabilities, and provenance; Runtime does not copy them into a
  second usage record.
- The AlphaApollo runtime batches the active requests, steps one homogeneous
  Environment batch with an active mask, and terminates and closes all owned
  slots on normal completion, truncation, failure, or cancellation.
- The Generation seam maps one request to one response: `generate_batch()`
  preserves cardinality and identity, and responses contain no nested
  candidates. The canonical path uses the concrete Generation records and
  backend base.
- Runtime passes provider tool calls through unchanged; the injected
  Environment owns normalization, execution, and continuation messages.

### Tool grants

The application composition root resolves `role.tools` through the canonical
Core `ToolCatalog` with Apollo tool grants, supplies the corresponding
OpenAI-compatible schemas to the Runtime, and grants each Environment only the
current task's tools.

- Unknown or internal-only native tools fail before backend allocation.
- The `<python_code>` compatibility ingress is separately opt-in through
  `environment.options.enable_python_code`. It is never advertised as a native
  provider tool.

### Python tool error feedback

The `<python_code>` compatibility path returns a standardized, non-terminal
model-facing failure payload from a shared serializer used by both production
and offline Python Environments:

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

- Host exception details stay sanitized by the Environment capture boundary;
  audit metadata keeps the full canonical response.
- `environment.options.max_tool_calls` bounds per-role, per-episode attempts,
  counting valid and malformed calls but not over-budget refusals.
- Failed calls are never auto-retried; the model must emit revised code on the
  next turn.

`environment.options.feedback_mode` selects the payload detail:

| Mode | Model sees |
| --- | --- |
| `differentiated` (default) | The full payload above |
| `generic` | Fixed message `Python execution failed` |
| `missing` | Failure identity without details |

The redacted modes project only internal `python_code` failures and leave other
public tools in `differentiated` mode. The runner labels every Python run's
condition `python_code` whatever its `feedback_mode`; the
`python_code_generic_feedback` / `python_code_missing_feedback` names are only
condition names that `report.py` recognises, not labels derived from this option.
`feedback_mode` also has no effect unless `enable_python_code` is on.

Metrics:

- Python repair success counts only a subsequent successful Python call within
  the same branch, role, round, and tool stream. Answering correctly after
  abandoning the tool is tracked separately as task correctness.
- Result ledgers re-reduce tool calls, failures, repairs, and token costs from
  digest-bound `traj.jsonl` and report `metrics_evidence_status` (`complete`,
  `partial`, or `unavailable`). Lost trajectory events or corrupt
  execute-stage failures without a canonical `tool_id` are never published as
  zeros.

## External agent runtimes

`ExternalAgentRuntime` implements the same `AgentRuntime` contract for agents
that own their model-to-tool loop. `WorkflowExecutor`, the presets, and
`AgentVerifier` are unchanged.

- `environment.type: none` keeps the vendor-owned loop.
- A real Environment routes the exclusive external tool surface back through
  the Runtime.
- By default each agent uses its own native tools. `role.tools` and
  `runtime.options.tools` mean the same as for an AlphaApollo runtime (same
  catalog, policy, and sandbox); the composition root delivers them over MCP
  instead of through an Environment. See the
  [external-agent tool bridge](external-agent-tool-bridge.md) for the pipeline,
  per-agent costs, and runnable recipes.

### Agents

| `agent` | Command | System prompt | Exclusive tool surface |
|---|---|---|---|
| `claude_code` | `claude -p --output-format stream-json` | `--system-prompt` replaces | yes — `--tools ""` |
| `codex` | `codex exec - --json` | none; inlined into the prompt | no — `apply_patch` remains independently registered when `shell_tool=false` |
| `codex_app_server` | Codex app-server conversation with dynamic tool RPC | — | — |
| `codex_via_pi` | `pi -p --mode json --provider openai-codex` | `--system-prompt` | yes — `--no-builtin-tools` |
| `pi` | `pi -p --mode json` | `--system-prompt` | yes — `--no-builtin-tools` |
| `agy` | `agy --input-format stream-json --output-format stream-json`, in `bwrap` | body of a per-run custom agent | yes — custom agent whose only built-in tool reads agy's saved images, see [agy](external-agent-tool-bridge.md#using-agy-antigravity-cli) |
| `served` | none; an outside evaluator runs the agent and reaches the Runtime-owned Environment through `bridge.served_relay` | — | — |
| `fake` | none; scripted, offline (no CLI, credentials, or network) | — | — |

The differences are contract-visible:

- Native Codex records `system_prompt_inlined`, so no reader assumes it
  received a separate system message. It cannot be a matched condition while
  its own shell stays reachable.
- `codex_via_pi` selects pi's `openai-codex` provider but keeps pi as the agent
  loop. Its metadata records both that logical agent and `runner="pi"`; it does
  not make `codex exec` itself exclusive.
- pi's seven built-in tool ids are exactly this repository's `PUBLIC_TOOL_IDS`
  (they were vendored from it), so a bridged pi run presents a byte-identical
  model-facing tool surface to the native path.

### Trajectory reconstruction

An external agent never calls a Generation backend, so the generation half of
each turn is always reconstructed:

- One turn per assistant output, closed by the tool results that answered it.
  Parallel tool calls collapse into a single turn instead of inventing
  generations.
- The request messages are a transcript reconstructed from observed events,
  flagged `provider_options["messages_reconstructed"]`, never presented as the
  context the agent actually sent.

The Environment half has two modes:

- **Without an Environment**, the canonical transition self-reports synthesis
  in `metadata["external"]` and carries zero reward.
- **With an Environment**, MCP calls cross an authenticated per-task loopback
  socket into the Runtime-owned Environment. Its real transitions, reward,
  limits, timeout, and termination reason are kept. An unbridged/native tool
  event fails the run instead of being mislabeled as Environment-owned.

Environment rules:

- Native and external runtimes initialize through the same
  `EnvironmentContext` and seed resolver. A non-empty text observation becomes
  the external session's prompt; init metadata is kept on the result.
- Rich observations use an explicit session attachment hook. pi and
  `codex_via_pi` preserve text/image blocks; a session without that capability
  fails before launch instead of stringifying or dropping media.
- A terminal transition closes the Environment action boundary: later MCP calls
  receive a non-retryable `environment_terminated` without another step. After
  the terminal reply, the Runtime grants `post_termination_grace_s` (default 30
  seconds) for a final answer, then cancels a still-running external process
  tree. The episode keeps the Environment's termination reason; process
  cancellation stays explicit in external metadata.

### Trainability

External responses carry no token ids, no logprobs, and no `Provenance`, so
`GenerationResponse.is_trainable` is `False`, and every `AgentResult.metadata`
records `policy_source="external_agent"` with `trainable=False`. A Hebe training
consumer must reject those records on a PPO/GRPO path rather than mix external
text into an on-policy batch.

### Sessions, workspaces, and checkpoints

`run_batch()` here is bounded concurrency plus order-preserving return, with no
shared forward pass.

- The default is one isolated session per task.
- An external Runtime may opt into `reuse_workspace: true` and
  `reuse_session: true`. Session reuse requires workspace reuse and is
  supported for Codex and Pi:
  - Codex continues its native thread with `codex exec resume <thread-id> -`.
  - Pi reopens one Runtime-owned transcript for each task branch. Different
    Workflow inputs and branches have separate conversations. Each Pi
    invocation starts a new turn counter when `session.max_turns` is set.
- Failures propagate as in the AlphaApollo runtime. Sessions and workspaces are
  released on success, failure, and cancellation, and a cleanup failure never
  masks the error that caused it.

Native Workflow runs reject a non-empty output directory unless an enabled
Workflow-memory run is explicitly resuming. Before the next Workflow step
starts, every completed step is atomically stored as
`workflow-step-NNNNNN.json`, including its full output and any producing Agent
trajectory. The canonical aggregate files are written on successful
completion. If a later evaluator times out or crashes, the last candidate and
trajectory remain available without claiming a completed result.

### Isolation and event parsing

Isolation is on by default and load-bearing; without it a run inherits the
operator machine's configuration:

| Agent | Isolation flags |
| --- | --- |
| Claude Code | `--safe-mode`, `--no-session-persistence` |
| Codex | `--ephemeral`, `--ignore-user-config`, `--ignore-rules` |
| pi | `--no-session`, `--no-approve` |

Codex is only partly isolable: `--ignore-user-config` still loads
`$CODEX_HOME/agents/*.toml`. Their parse failures arrive as non-fatal `error`
items, which are counted in the trajectory metadata rather than turned into
observations, because startup noise must not invent turns.

Event-stream handling:

- pi announces one tool call twice (a `toolCall` block in the assistant message
  and again as `tool_execution_start`), so calls are de-duplicated by id.
- pi exits zero with an empty assistant message when a provider rejects the
  request; this is recorded as `external_error` with `empty_response`, not as a
  successful empty answer.
- Unknown event types are recorded in `unhandled_event_types` instead of being
  dropped, so a CLI upgrade shows up as visible drift. A malformed line still
  fails loudly.

Two safety properties are shared with the native path:

- `ensure_safe_environment_input()` gates every task before it reaches an
  external process.
- Each agent is spawned in its own process group, so a timeout takes down the
  shell commands and MCP servers it started instead of orphaning them.

### Recipes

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

- Caller and memory metadata may add descriptive keys but cannot replace
  executor-owned coordinates. Memory metadata that collides with executor
  fields fails before the Runtime is called.
- The Environment lifecycle reads `actor` first and falls back to `role` only
  for tasks that have no actor; the result is stored as
  `EnvironmentContext.actor`. This keeps the fixed actor contract separate from
  configurable role IDs.

Runtime and verifier resource names are configuration identifiers:

- An agent role resolves its `target` in `RunConfig.runtimes`; a verifier role
  resolves its `target` in `RunConfig.verifiers`. An agent-backed verifier may
  then reference a runtime through its own options.
- Names such as `solver` and `verifier_runtime` are conventions, not reserved
  semantic names. Renaming them is supported as long as all references change
  together.

## Configuration, plans, records, and persistence

| Concern | Owner |
| --- | --- |
| Configuration records and loading facade (Hydra path resolution, unknown-key rejection, defaults, configuration digests) | `alphaapollo.workflows.config` |
| Route conditions and graph validation (typed condition matcher used by config validation and the executor) | `alphaapollo.workflows.graph` |
| Immutable topology and lookup indexes | `alphaapollo.workflows.plans.WorkflowPlan` (also exported as `alphaapollo.workflows.Workflow`) |
| Step, result, and run records | `alphaapollo.records.workflow` |
| Durable `workflow_results` and incremental step checkpoints | `alphaapollo.records.workflow.storage` and `.checkpoints` |

The established `alphaapollo.workflows.data.persist_results` and
`data.IncrementalWorkflowRecorder` names re-export those owners, preserving
imports and wire formats while keeping input loading and private-gold alignment
separate from writes. Live execution and resume use the same plan traversal and
transition conditions; persistence records the effects without becoming a
second executor.

## Workflow and verification contracts

### Routing and ensembles

`WorkflowExecutor` interprets `agent` and `verifier` steps from validated YAML.
Slots at the same step and target are dispatched through one `run_batch()` or
`verify_batch()` call.

- Ordered transitions provide branching and explicitly bounded revision loops.
- Validation explores ordered routing together with its finite edge budgets, so
  a fallback is accepted only when execution can actually return to the source
  enough times to exhaust earlier matching routes.
- Validation fails closed above 100 uses per edge or 100,000 explored routing
  states, so adversarial configuration cannot make parsing unbounded.

Ensemble selection is deterministic:

- An ensemble must declare whether it groups exact output text or an explicitly
  declared answer. Empty or unparseable branches abstain instead of winning a
  vote.
- A terminal verifier branch is eligible only when its verdict is `pass`.
- The shipped declared-answer preset asks its solver roles for the answer
  inside `<answer>...</answer>` as `\boxed{...}`, keeping the explicit
  `Final answer: <answer>` marker as a fallback for a truncated branch.
- Vote-key extraction resolves the same span the scorer does (after the last
  `</think>`, then the last closed `<answer>` block) and widens to the whole
  text only when that span declares nothing. Branches are grouped by what they
  stand behind, not by rejected scratch work.

### Verifier roles

`AgentVerifier` only renders configured input, calls its injected
`AgentRuntime.run_batch()`, and normalizes configured structured output.
`Lean4Verifier` implements the same `Verifier` result contract without a model
runtime.

- Shared role and Environment prompt resources resolve through
  `alphaapollo.prompts`; Workflow roles select them with `prompt_ref`. The
  reference owns both the system and user template. Inline role prompts and
  step-level user-template overrides remain supported but cannot be combined
  with it.
- `roles.model_default` resolves to an empty system instruction, which Runtime
  omits rather than sending an empty system message. It does not assert that
  the provider adds a semantic default instruction.
- Role fields are validated against their consumer:
  - agent steps cannot declare `output_format`;
  - agent-backed verifier roles require a prompt, input template, and `json` or
    `verdict-line` output;
  - Lean4 roles must leave those AgentVerifier-only fields unset, including
    `system_prompt`.
- Changing the verifier role/resource does not change the Workflow step or
  transition graph.
- Lean4's trusted source template must contain exactly one active `{{proof}}`
  hole as the complete body of a theorem, lemma, or example; only closing `end`
  commands for surrounding namespaces/sections may follow. Comments, strings,
  quotations, and metaprogramming declarations cannot host the hole.
- Every verification result keeps the exact candidate, its digest, and its
  producing result reference, so a verdict or witness cannot be reassigned to a
  different final answer.

### Terminal `certify` step

Because of that binding, the three single-branch solver presets end on a
terminal `certify` verifier step rather than on the finalizer:

- A judgment is scored only when it is bound to the selected output. An agent
  finalizer rewrites the text an earlier verifier saw, so a preset ending on
  `final` would record `inconclusive` regardless of its verifier. Judging the
  finalizer's own output makes the binding hold by construction.
- `vanilla_ensemble` deliberately ends on `final`: `selection._output_key`
  abstains for any terminal verification whose verdict is not `pass`, which
  would shrink the electorate and fail the run outright when every branch
  abstains.
- A run's verifier-round count includes the certification call, so a first-try
  pass reports two rounds.
- `certified` stays `false`: `VerificationResult` accepts a certificate only
  with `trust_level >= 2`, zero false-positive risk, and a witness, none of
  which `AgentVerifier` supplies. Passing is not certifying.

### Verifier output format

The shipped verifier role asks for `verdict-line` output rather than JSON:

- Candidates are mathematics, so feedback is too. JSON requires the model to
  escape every backslash inside a free-text string, and replies containing
  unescaped LaTeX such as `\le` or `\sqrt` fail `json.loads`. Verdict lines
  need no escaping.
- Putting the verdict on the first line keeps it readable when a reply is cut
  off at the sampling limit.
- The prompt and the parser must agree (a prompt demanding JSON under a
  `verdict-line` parser discards every judgment), so a test pins that every
  shipped verifier role's prompt names the format its `output_format` selects.
- `verdict-line` carries no structured `details` object; the JSON `details`
  field was never persisted in `canonical/workflow_results.jsonl`.
- A reply that cannot be read is recorded as `inconclusive`, the only verdict
  the contract allows, and counted separately in the report as
  `unreadable verifier outputs`, so it does not read as a verifier that
  deliberated and declined to decide.

## Package boundaries

- There is no top-level `ReasoningWorkflow` protocol, no plural
  `reasoning.runtimes` / `reasoning.workflows` implementations, no
  preset-specific Workflow class or solver/session loop, and no duplicate
  script entrypoints. Use `Workflow`, `WorkflowExecutor`, or
  `python -m alphaapollo.workflows.main`; out-of-loop scoring is owned by
  `alphaapollo.workflows.scoring`.
- The top-level `alphaapollo.reasoning` namespace exports only the canonical
  singular Runtime and Verification contracts, with no solver/session or
  certification compatibility aliases. `AgentVerifier`, `Verifier`, and Runtime
  names therefore cannot resolve to a superseded implementation.
- Online answer extraction belongs to `alphaapollo.domains.math.answers` and
  `alphaapollo.reasoning.verification.answers`. Workflow scoring invokes the
  Diana-owned formal grader through the configured evaluation boundary.
- Runtime, Verification, and Workflow records live only in their semantic
  packages. Core artifacts and execution tools own their `schemas.py`
  contracts; Apollo trajectory schemas live under `records.trajectory`; Hebe
  integration records live with the integration. There is no centralized schema
  package.

Metric evidence:

- Failed evaluation cells mark metric evidence `unavailable` and rerun instead
  of claiming a complete zero-cost trace.
- Provider-omitted or invalid usage is reported as `partial`; an explicit
  provider-reported zero stays a complete zero.
- Extending the durable persistence contract (replacing bare trajectory ids and
  adding a partial-run recorder) remains open.

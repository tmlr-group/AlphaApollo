# Reasoning

Three focused packages, plus the private record helpers they share:

- `agents/`: the batch-first Generation-to-Environment loop and complete
  per-task trajectories;
- `robotics/`: Profile-resolved inference and evaluation, including Episode
  planning, controllers, Direct/Agentic methods, manifests, and metrics;
- `verification/`: one shared batch interface for agent-backed and
  deterministic verification.

Workflow topology, prepared-input loading, persistence, and resource
composition live in `alphaapollo.workflows`. Reasoning does not import that
package and does not depend on Torch, Ray, TensorDict, DataProto, or trainer
state. Use canonical `reasoning.agents` and `reasoning.verification` imports.
The historical `reasoning.runtime` paths are explicit aliases/package forwards,
including old worker/bridge entries; they do not define another loop.

## Module map

```text
reasoning/
├── _immutable.py                   # recursive JSON freezing shared by every record
├── agents/
│   ├── agent_runtime.py            # AgentTask/AgentTurn/AgentResult and the AgentRuntime ABC
│   ├── alphaapollo_agent_runtime.py# the batched model-to-Environment loop
│   ├── evidence.py                 # canonical runtime trajectory projection
│   ├── trajectory_slot.py          # per-task mutable state that loop drives
│   ├── external_agent_runtime.py   # third-party agents behind the same contract
│   ├── environment_episode.py      # per-invocation continuation policy and public feedback
│   ├── observation_history.py      # exact public text/image recall in Runtime workspaces
│   └── external/                   # one module per agent vendor; see below
├── robotics/
│   ├── profile.py                  # immutable benchmark evaluation authority
│   ├── planning.py                 # prepared-row validation and Episode scheduling
│   ├── controller.py               # one Episode's evaluation state machine
│   ├── interaction.py              # policy horizon, action ledger, Agent Backend view
│   ├── verification.py             # typed stop reviews checked against controller facts
│   ├── evaluator.py                # ordered run, retry, cache, and fatal semantics
│   ├── methods/                    # implementations of the evaluation-method protocol
│   │   ├── direct.py               # Direct VLA evaluation method
│   │   ├── agentic.py              # facade: the supported Agentic import surface
│   │   └── _agentic/               # split Agentic implementation, one boundary per module
│   │       ├── grants.py           # the tool vocabulary an evaluation Agent may be given
│   │       ├── vla_provider.py     # episode-scoped inference, timeout, fatal quarantine
│   │       ├── finish_environment.py  # the typed STOP boundary
│   │       ├── outcome.py          # the run outcome contract and its validation
│   │       ├── session.py          # shared task, memory, tool ownership and episode evidence
│   │       ├── workflow_session.py # per-episode stage views and total Environment turn budget
│   │       └── runner.py           # single-Agent execution adapter and evaluation method
│   ├── manifests.py                # run manifests and Episode resume validation
│   └── metrics.py                  # task/Suite/formal score aggregation
└── verification/
    ├── base.py                     # VerificationRequest/Result and the Verifier ABC
    ├── agent.py                    # agent-backed verification over an AgentRuntime
    ├── deterministic.py            # recomputation and the sole certification policy
    ├── witness.py                  # durable, candidate-bound recomputation evidence
    └── lean4.py                    # the Lean4 kernel checker over that gate
```

`robotics` imports Common capabilities but never Workflows. Workflows loads
YAML and prepared data, selects concrete resources, supplies persistence
callbacks, and calls the Reasoning evaluator.

`agents/external/` is the registry the composition root selects a vendor
through: `cli.py` owns spawning, timeouts, and process groups for print-mode
agents; `agents/` holds their protocol adapters, including the bidirectional
Codex app-server transport. `bridge/` serves AlphaApollo's tools to external
agents, and only `bridge/mcp_server.py` needs the optional `mcp` extra.

`ExternalAgentRuntime` creates a fresh `EnvironmentEpisode` for a session that
declares `episode_options` and accepts `episode` in `run()`. This shared owner
decides whether an unfinished Environment needs another model turn, bounds
recovery of definitively failed model streams, and archives public feedback
using `ObservationHistory`. It does not retry ambiguous tool execution or
interpret model text as Environment success. Tool-free Workflow stages return
their text normally. Providers classify their own wire errors and carry out
the requested continuation on the same conversation; deadlines, cancellation,
RPC identity checks and process cleanup remain transport responsibilities.
Episode metadata is a reporting snapshot: changing it cannot alter recovery
budgets. Terminal status is reported only after tool acknowledgement and the
uncertain-progress check.

The capability requires a fresh invocation workspace. Observation files keep
the existing `observations/history.jsonl` layout and exact delivered text/image
bytes; Runtime workspace retention and cleanup govern their lifetime. These
files are public model input, not a ledger of model conclusions. Robotics'
structured execution facts and model hypotheses remain separately represented
by its Workflow history. The old `external.agents._codex_observations` import
re-exports the shared `ObservationHistory` as `CodexObservationHistory`.

Both `agent: codex` (CLI with MCP) and `agent: codex_app_server` (dynamic tool RPC)
remain available. App-server's existing `session.max_continuations` and
`session.network_retries` options map to the shared policy without changing
defaults. Its direct `Session.run()` entry point delegates to the same policy
for compatibility. Runtime checks the actual `run()` signature before injecting
episode state, so subclasses retaining the old signature can still delegate to
that entry point. CLI invocation, eventless transport retries, image attachments
and explicit resume retain their existing semantics; they do not implicitly opt
into Environment continuation or file history. No recipe or default transport
changes are required.

### Robotics evidence rejection diagnostics

`robotics.manifests.project_episode_evidence` keeps its projection-or-`None`
cache contract. Enable DEBUG on the
`alphaapollo.reasoning.robotics.manifests` logger to inspect the first rejected
boundary. Log records carry `evidence_rejection_code` and
`evidence_rejection_path`; messages contain only those safe identifiers, never
payload values. A valid payload emits no rejection message.

For example, `projection_mismatch` at `$.result.policy_steps` means the saved
count disagrees with the action ledger. Nested validators report
`invalid_action_ledger`, `invalid_driver_ledger`, `inconsistent_observations`,
or `inconsistent_stop` at the owning boundary rather than guessing a leaf.
The other categories cover malformed shape/fields, unsupported schema,
identity mismatch, missing result fields, and inconsistent scope/outcome.
These diagnostics do not change the controller's outcome or the evaluator's
retry, persistence, or memory-acceptance policies. File-loading and digest
failures rejected by Workflows before this validator remain outside this
logger's scope; these messages are not a complete storage-status protocol.

Call `robotics.manifests.validate_episode_evidence` when a consumer needs the
rejection reason directly. It returns `EpisodeProjection` or
`EpisodeEvidenceRejection(code, path)` without logging. The existing
`project_episode_evidence` cache wrapper calls this same validator, logs the safe
reason at DEBUG and maps a rejection to `None`.

File I/O, JSON decoding and digest checks remain Workflow responsibilities.
Live result serialization does not call the storage validator, so an invalid
execution's diagnostic trace can still be saved. Episode v5, manifest identity,
scoring and cache behavior are unchanged.

## Multimodal request history

Native runtimes may set
`runtimes.<name>.options.image_history_messages` to a positive integer. Before
each Generation request, AlphaApollo keeps image blocks only in the newest N
image-bearing messages; older messages retain their text and receive a neutral
omission placeholder. The complete trajectory remains unchanged. `null` keeps
the historical unbounded behavior.

The unit is deliberately a message, not an Environment turn: multiple image
blocks inside one message count once, while multiple image-bearing messages
returned by one continuation count separately. Chat-style `image_url` blocks,
Responses-style `input_image` blocks, and generic `image` blocks are recognized;
the replacement text block preserves the Chat or Responses content dialect.

## The invariant that matters

Passing is not certifying. `VerificationResult.certified` requires a `pass`
verdict, `trust_level >= 2`, `false_positive_risk == 0`, and a witness, and
`__post_init__` refuses any other combination. `DeterministicVerifier` grants
it only after re-reading the persisted witness through the checker that owns
the store, so evidence that no longer matches its content fails closed.
`AgentVerifier` never certifies. A certified answer that is nonetheless wrong
is a verifier false positive and is counted separately, because otherwise it
reads as ordinary model error.

`robotics/accounting.py` validates optional execution statistics independently
of the controller verdict. The evaluation report consumes its projection from
persisted Episode evidence; old records keep unavailable values for new boundaries.

`agents/external/bridge/local_tools.py` owns catalog resolution and executor
routing shared by direct MCP and the Runtime-owned tool endpoint.
`tool_socket.py` owns the latter's execution and cleanup; `_action_socket.py`
provides the authenticated serial transport shared with `environment_socket.py`.
Only candidate responses reach the evaluator in `final_response_with_tools` mode.

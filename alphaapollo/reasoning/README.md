# Reasoning

Reasoning owns agent loops, generic task-solving search, online verification,
and answer selection.

- Workflow composition lives in `alphaapollo.workflows.setup`; domain-specific
  behavior lives in `alphaapollo.domains`.
- Reasoning does not import workflow orchestration and does not depend on
  training or GPU runtimes.
- Robotics planning and control live in `alphaapollo.domains.robotics.planning`.
  Math checks and answer semantics live in `alphaapollo.domains.math`.
  Reusable execution and generation mechanisms are owned by Core.
- There is no `reasoning.runtime` or `reasoning.robotics` forwarding package.

See [canonical ownership](../../docs/architecture/layout.md),
[cross-repository interfaces](../../docs/architecture/interfaces.md), and the
[Runtime and Workflows guide](../../docs/guides/reasoning/runtime-and-workflows.md).

## Layout

```text
reasoning/
├── _immutable.py                 # Immutable reasoning record payloads
├── model_call_clock.py           # Excludes model-call time from a wall-clock budget
├── agents/                       # AgentTask, AgentResult, runtimes and external agents
│   ├── agent_runtime.py
│   ├── alphaapollo_agent_runtime.py  # Stable facade for native agent runtime
│   ├── _alphaapollo_agent_runtime/   # Split native runtime implementation
│   │   ├── contracts.py              # Protocols, transitions, and boundary validators
│   │   ├── observations.py           # Image-history windowing and tool schema indexing
│   │   ├── generation.py             # Request/response validation, group hashing, termination
│   │   ├── environment_batch.py      # Thread-affine per-slot Environment batch adapter
│   │   ├── turns.py                  # Batch-round execution, history, and turn recording
│   │   └── runtime.py                # AlphaApolloAgentRuntime scheduling and lifecycle
│   ├── native_scheduling.py       # Explicit batch_rounds/independent policy
│   ├── independent_rollout.py     # Bounded per-trajectory progression and drain
│   ├── slot_environment.py        # Core-owned operations on per-slot workers
│   ├── trajectory_slot.py         # Per-task mutable state for the batched loop
│   ├── environment_lifecycle.py   # Shared single-task Environment initialization
│   ├── events.py, evidence.py     # Timing events and canonical JSON evidence projections
│   ├── external_agent_runtime.py  # Stable facade for external agent runtimes
│   ├── _external_agent_runtime/   # Split external runtime implementation
│   │   ├── contracts.py           # Records, protocols, constants, and encoding
│   │   ├── validation.py          # Runtime config and batch-entry validation
│   │   ├── transitions.py         # Turn splitting and Environment transition binding
│   │   ├── projection.py          # Pure AgentResult trajectory projection
│   │   ├── workspace.py           # Workspace paths, allocation, and candidate snapshots
│   │   ├── cleanup.py             # Deferred socket/Environment/workspace cleanup
│   │   ├── session.py             # Session invocation, prompts, and grace timer
│   │   ├── execution.py           # Per-task Environment/tool bridging and execution
│   │   ├── auxiliary.py           # Auxiliary planning and local JSON/schema checks
│   │   └── runtime.py             # ExternalAgentRuntime batch orchestration and lifecycle
│   ├── _external_environment.py   # Owner-thread calls and retirement for external bridges
│   ├── environment_episode.py     # Runtime-owned continuation and observation recall
│   ├── observation_history.py     # Recall of public observations already delivered
│   ├── model/                     # Lazy generation facade, OpenAI-compatible backend, local profile
│   └── external/                  # Vendor protocols and tool bridges
├── search/
│   └── population.py             # Shared task-solving population policy
└── verification/
    ├── base.py                   # VerificationRequest/Result and Verifier
    ├── agent.py                  # Agent-backed verification
    ├── deterministic.py          # Certification policy
    ├── witness.py                # Candidate-bound recomputation evidence
    ├── artifact_claims.py        # Bounded textual assertions over exact artifact bytes
    ├── registry.py
    └── answers/                  # Declared-answer orchestration
```

## The invariant that matters

Passing is not certifying.

- `VerificationResult.certified` requires a `pass` verdict, `trust_level >= 2`,
  `false_positive_risk == 0`, and a witness; `__post_init__` refuses any other
  combination.
- `DeterministicVerifier` grants it only after re-reading the persisted witness
  through the checker that owns the store, so evidence that no longer matches
  its content fails closed.
- `AgentVerifier` never certifies.
- A certified answer that is nonetheless wrong is a verifier false positive and
  is counted separately; otherwise it would read as ordinary model error.

## Native runtime scheduling

- Native defaults remain batch rounds. Explicit `NativeSchedulingOptions` and a
  Core `GenerationDispatcher` enable independent trajectory advancement,
  including an asynchronous `arun_batch` entry point. See
  [independent Native scheduling](../../docs/architecture/execution-and-scheduling.md#independent-native-trajectory-scheduling)
  for affinity, lifecycle, evidence, and recovery limits.
- Native environments can opt into
  [parallel tool turns](../../docs/architecture/execution-and-scheduling.md#native-parallel-tool-turns)
  through explicit trusted execution bindings. This composes with independent
  trajectory scheduling and keeps per-call audit and physical-settlement
  checks.

## Multimodal request history

Native runtimes may set `runtimes.<name>.options.image_history_messages` to a
positive integer. Before each Generation request, AlphaApollo keeps image blocks
only in the newest N image-bearing messages; older messages keep their text and
receive a neutral omission placeholder. The complete trajectory is unchanged.
`null` (unbounded) is the default.

- The unit is a message, not an Environment turn: several image blocks inside
  one message count once, while several image-bearing messages returned by one
  continuation count separately.
- Chat-style `image_url`, Responses-style `input_image`, and generic `image`
  blocks are recognized; the replacement text block preserves the Chat or
  Responses content dialect.

The external Pi session takes the same window as
`session.image_history_messages`, plus an optional `session.image_history_slack`
(a non-negative integer, default 0):

- With slack S, the window may hold up to N+S image-bearing messages. Once a
  newer one would make it N+S+1, it drops back to the newest N at once, and a
  dropped message never regains its images. Between drops, each request only
  appends to the previous one.
- Why: OpenAI's prompt cache reuses a request only as a whole earlier request.
  With S = 0 every call strips one older message, so from the third call on
  only the system prompt and tool definitions are cached. A slack trades a few
  more images per request for cache hits on all but one call in S+1.

## External agents

`agents/external/` is the registry through which the composition root selects
a vendor.

| Path | Owns |
| --- | --- |
| `cli.py` | Spawning, timeouts, and process groups for print-mode agents |
| `agents/` | Protocol adapters, including the bidirectional Codex app-server transport |
| `agents/pi.py` | Thin stable facade over `agents/_pi/` (below) |
| `bridge/` | Serves AlphaApollo's tools to external agents; only `bridge/mcp_server.py` needs the optional `mcp` extra |
| `bridge/local_tools.py` | Catalog resolution and executor routing shared by direct MCP and the Runtime-owned tool endpoint |
| `bridge/tool_socket.py` | Execution and cleanup for the Runtime-owned tool endpoint |
| `bridge/_action_socket.py` | Its authenticated serial transport |
| `bridge/_socket_json.py` | Bounded JSON-line framing shared with `environment_socket.py` |

`agents/_pi/` modules:

| Module | Owns |
| --- | --- |
| `config.py` | Constants, normalization, and error types |
| `options.py` | Session option validation, env assembly, and argv building |
| `events.py` | Assistant/tool event projection and usage aggregation |
| `stream.py` | JSONL stream parsing, identity, and image-isolation checks |
| `probes.py` | CLI/RPC preflight probes |
| `observation.py` | Initial multimodal sidecar staging |
| `postprocess.py` | Audit capture and stderr budget/compaction/sampling checks |
| `session.py` | `PiSession`/`CodexViaPiSession` lifecycle and continuation |

Only candidate responses reach the evaluator in `final_response_with_tools`
mode.

### Environment-episode continuation

`ExternalAgentRuntime` creates a fresh `EnvironmentEpisode` for a session that
declares `episode_options` and accepts `episode` in `run()`. This shared owner:

- decides whether an unfinished Environment needs another model turn;
- bounds recovery of definitively failed model streams;
- archives public feedback using `ObservationHistory`
  (`alphaapollo.reasoning.agents.observation_history`).

It does not retry ambiguous tool execution or interpret model text as
Environment success. Tool-free Workflow stages return their text normally.

Responsibilities:

- Providers classify their own wire errors and carry out the requested
  continuation on the same conversation.
- Deadlines, cancellation, RPC identity checks, and process cleanup remain
  transport responsibilities.
- Episode metadata is a reporting snapshot: changing it cannot alter recovery
  budgets. Terminal status is reported only after tool acknowledgement and the
  uncertain-progress check.

Observation files:

- The capability requires a fresh invocation workspace.
- Files keep the `observations/history.jsonl` layout and the exact delivered
  text/image bytes; Runtime workspace retention and cleanup govern their
  lifetime.
- These files are public model input, not a ledger of model conclusions.
  Robotics' structured execution facts and model hypotheses stay separately
  represented by its Workflow history.

Codex transports:

- Both `agent: codex` (CLI with MCP) and `agent: codex_app_server` (dynamic
  tool RPC) are available.
- App-server's `session.max_continuations` and `session.network_retries` map to
  the shared policy without changing defaults. Its direct `Session.run()` entry
  point delegates to the same policy.
- Runtime checks the actual `run()` signature before injecting episode state,
  so subclasses with the older signature can still delegate to that entry
  point.
- CLI invocation, eventless transport retries, image attachments, and explicit
  resume keep their semantics; they do not implicitly opt into Environment
  continuation or file history. No recipe or default transport changes are
  required.

## Robotics notes

### Execution statistics

`alphaapollo/domains/robotics/planning/accounting.py` validates optional
execution statistics independently of the controller verdict. The evaluation
report consumes its projection from persisted Episode evidence; old records
keep unavailable values for new boundaries.

### Evidence rejection diagnostics

Both functions live in `alphaapollo.domains.robotics.planning.manifests`:

| Function | Returns | Logging |
| --- | --- | --- |
| `validate_episode_evidence` | `EpisodeProjection` or `EpisodeEvidenceRejection(code, path)` | None |
| `project_episode_evidence` | Projection or `None` (cache contract) | Logs the safe rejection reason at DEBUG |

Enable DEBUG on the `alphaapollo.domains.robotics.planning.manifests` logger to
inspect the first rejected boundary.

- Log records carry `evidence_rejection_code` and `evidence_rejection_path`.
  Messages contain only those safe identifiers, never payload values. A valid
  payload emits no message.
- Example: `projection_mismatch` at `$.result.policy_steps` means the saved
  count disagrees with the action ledger.
- Nested validators report `invalid_action_ledger`, `invalid_driver_ledger`,
  `inconsistent_observations`, or `inconsistent_stop` at the owning boundary
  rather than guessing a leaf. Other categories cover malformed shape/fields,
  unsupported schema, identity mismatch, missing result fields, and
  inconsistent scope/outcome.

Scope:

- These diagnostics do not change the controller's outcome or the evaluator's
  retry, persistence, or memory-acceptance policies. Episode v5, manifest
  identity, scoring, and cache behavior are unchanged.
- File I/O, JSON decoding, and digest checks remain Workflow responsibilities;
  failures rejected there are outside this logger's scope. These messages are
  not a complete storage-status protocol.
- Live result serialization does not call the storage validator, so an invalid
  execution's diagnostic trace can still be saved.

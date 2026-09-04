# Reasoning

Three focused packages, plus the private record helpers they share:

- `runtime/`: the batch-first Generation-to-Environment loop and complete
  per-task trajectories;
- `robotics/`: Profile-resolved inference and evaluation, including Episode
  planning, controllers, Direct/Agentic methods, manifests, and metrics;
- `verification/`: one shared batch interface for agent-backed and
  deterministic verification.

Workflow topology, prepared-input loading, persistence, and resource
composition live in `alphaapollo.workflows`. Reasoning does not import that
package and does not depend on Torch, Ray, TensorDict, DataProto, or trainer
state. There is no legacy compatibility import surface: use the singular
`reasoning.runtime` and `reasoning.verification` packages.

## Module map

```text
reasoning/
├── _immutable.py                   # recursive JSON freezing shared by every record
├── runtime/
│   ├── agent_runtime.py            # AgentTask/AgentTurn/AgentResult and the AgentRuntime ABC
│   ├── alphaapollo_agent_runtime.py# the batched model-to-Environment loop
│   ├── evidence.py                 # canonical runtime trajectory projection
│   ├── trajectory_slot.py          # per-task mutable state that loop drives
│   ├── external_agent_runtime.py   # third-party agents behind the same contract
│   └── external/                   # one module per agent vendor; see below
├── robotics/
│   ├── profile.py                  # immutable benchmark evaluation authority
│   ├── planning.py                 # prepared-row validation and Episode scheduling
│   ├── controller.py               # one Episode's evaluation state machine
│   ├── interaction.py              # policy horizon, action ledger, Agent Backend view
│   ├── evaluator.py                # ordered run, retry, cache, and fatal semantics
│   ├── methods/                    # implementations of the evaluation-method protocol
│   │   ├── direct.py               # Direct VLA evaluation method
│   │   ├── agentic.py              # facade: the supported Agentic import surface
│   │   └── _agentic/               # split Agentic implementation, one boundary per module
│   │       ├── grants.py           # the tool vocabulary an evaluation Agent may be given
│   │       ├── vla_provider.py     # episode-scoped inference, timeout, fatal quarantine
│   │       ├── finish_environment.py  # the typed STOP boundary
│   │       ├── outcome.py          # the run outcome contract and its validation
│   │       └── runner.py           # the episode runner, its memory seam, tool wiring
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

`runtime/external/` keeps each external-agent boundary at one discoverable
owner:

```text
external/
├── __init__.py                  # closed agent registry selected by composition
├── cli.py                       # one-shot and bidirectional process lifecycle
├── agents/                      # vendor protocol adapters; agents do not import each other
├── launchers/
│   ├── __init__.py              # closed launcher selection
│   └── bubblewrap.py            # filesystem, namespace, environment, and network isolation
└── bridge/
    ├── task_socket.py           # authenticated per-Episode UDS and bounded framing
    ├── environment_socket.py    # Environment dispatch, transitions, and terminal latch
    ├── mcp_config.py            # MCP declarations and schema identity
    ├── mcp_server.py            # MCP endpoint and task-socket relay
    ├── model_proxy.py           # host-owned provider/credential authority
    └── content.py               # protocol-neutral text/image conversion
```

`cli.py` is the only module that spawns, signals, drains, and reaps an external
process. `bubblewrap.py` only builds and verifies the isolation plan. The task
socket carries standard MCP messages after authentication; the Environment
remains the sole tool-catalog and state-transition authority. The model proxy
keeps provider credentials on the trusted host. Only `bridge/mcp_server.py`
needs the optional `mcp` extra for the legacy stdio endpoint; importing the
registry or composing a run does not load it.

The older external-agent Podman launcher remains temporarily for the still
open Pi migration. It is not a second owner of the new isolation contract and
is removed only after both agent migrations stop depending on it. Podman used
by Common execution sandboxes is unrelated and remains supported.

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

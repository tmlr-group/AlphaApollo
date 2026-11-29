# Established AlphaApollo Patterns

Worked examples for [write-clear-code.md](write-clear-code.md). Prefer an existing pattern
here over inventing a new shape. Verify the cited paths still exist before
copying one; when the repository has moved on, follow the pattern, not the path.

## Stable facade over a private implementation package

Used when a module has grown several responsibilities but its import path is
established. The public path stays; the implementations move.

```text
alphaapollo/tool_execution/
├── workspace.py             # facade: imports + __all__, nothing else
└── _workspace/
    ├── export.py            # completed-run export bundles and retention
    └── verifier.py          # disposable verifier staging
```

The facade also re-exports the shared mechanisms that now live in AlphaCore
(artifact store, workspace lease and snapshot), so callers keep one import path.

Rules that make it work:

- The facade contains only re-exports, `__all__`, and a docstring saying where
  the implementations live and that this module is the supported import surface.
- The private package is named `_<facade>` and sits beside the facade, so the
  ownership is obvious from the directory listing.
- Each implementation module owns one lifecycle or security boundary. Do not
  split one boundary across two modules to hit a line target.
- Implementations move intact. The commit is mechanical; the existing suite is
  the evidence that it was.
- Concrete classes now report a different `__module__`. Search for serialized or
  reflection-based consumers before moving them.

The same shape is applied at `tool_execution/session.py` → `_session/` and
`tool_execution/tools/builtins/shell.py` → `_shell/`.

### The identity test that pins it

An identity test asserts the public name *is* the split implementation, so a
later edit cannot leave a second definition behind the facade. See
`tests/unit/common/execution/sandbox/test_session_layout.py` (and
`tests/unit/reasoning/robotics/test_controller_layout.py` for AST-level facade
purity and README checks):

```python
from alphaapollo.tool_execution._session.gateway import ToolGateway as SplitGateway
from alphaapollo.tool_execution._session.legacy import SandboxSession as SplitSandboxSession
from alphaapollo.tool_execution._session.runtime import ExecutionRuntime as SplitRuntime
from alphaapollo.tool_execution.session import ExecutionRuntime, SandboxSession, ToolGateway


def test_session_facade_reexports_split_implementations() -> None:
    assert ExecutionRuntime is SplitRuntime
    assert ToolGateway is SplitGateway
    assert SandboxSession is SplitSandboxSession
```

### The README entry that makes it findable

Record every facade in the owning package's README, stating which module is the
facade and what each internal module owns.

## Domain layering for answers

Answer handling separates what a layer is allowed to know:

- `alphaapollo/domains/math/answers/` holds everything that assumes an answer is
  a number or an expression: LaTeX normalization (`latex.py`), extraction
  (`extract.py`) and equivalence (`equivalence.py`).
- `alphaapollo/reasoning/verification/answers/declared.py` stays a separate
  extractor on purpose: voting groups branches by the answer each one declares,
  so it has its own acceptance rules while sharing the scanning approach. The
  reason is recorded at the code. Merging them would change how branches group,
  which has to be its own change.

## Package layout documented at the owner

`alphaapollo/workflows/README.md` is the reference form: a layout block with one
line per module saying what it owns, followed by the main dependency paths and
the invariant that matters (public input reaches the executor; private gold joins
only after execution returns). A reader answers "where does this happen" and
"what must not flow where" without opening a file.

## Registry-shaped extension

`alphaapollo/reasoning/agents/external/` shows the shape to reach for when a
concept genuinely has several vendors:

```text
external/
├── __init__.py       # the registry the composition root talks to
├── cli.py            # spawning, timeouts, process groups — shared by all agents
├── smoke.py          # the live comparison harness
├── agents/           # one module per vendor, each an ExternalAgentSession
└── bridge/           # serving our own tools to an agent that would use its own
```

The shared skeleton—argument validation, spawning with the prompt on stdin,
timeout handling, exit-code folding—lives once in `cli.py`. A vendor module
supplies only what genuinely differs: its argument vector and its stream parser.
Adding a vendor is one file plus one registry entry.

`bridge/` also draws a dependency line the code already had: only `mcp_server.py`
needs the optional `mcp` extra, so composition can name and validate a bridge
without it installed.

## Honest projection of a foreign source

When adapting an external tool's output into a canonical record, the divergences
are represented, not smoothed:

- A vendor with no separate system-prompt channel gets its role text prepended,
  and the outcome records `system_prompt_inlined`, so no reader assumes it
  received a system message.
- A vendor that reports an action and its result as one record has it split into
  a tool call and a tool result, because a trajectory needs the request and the
  observation separately.
- Non-fatal parse errors from the vendor's own config are counted in metadata
  rather than becoming observations, which would invent turns that never happened.
- Duplicate announcements of one event are de-duplicated by id, first
  announcement wins, so the behavior survives a vendor emitting only one of them.
- Text from an external agent carries `trainable=false` and null token fields by
  construction, so it cannot enter an on-policy batch by oversight.

## Reserved versus dead fields

Three states, each with a required treatment:

| State | Treatment |
| --- | --- |
| Written and read | Ordinary field. |
| Written, unread, no named future | Remove it, and bump the record's schema version so no earlier build is reused against the new shape. |
| Written, unread, named future or forensic value | Keep it, state at the definition and in the README who would fill and read it or how it is used by hand, and pin both halves with a test so the next sweep of unread fields does not delete it. |

When a kept field is never verified (for example a digest recorded only for
manual diffing), say so at its definition, next to the fields that *are*
enforced, so readers do not assume a guarantee that does not exist.

## Where a configuration is refused

Refusals happen as early as the information exists, and each names the conflict:

- The composition root cross-validates runtime and Environment types, so
  declaring an Environment that every referenced runtime ignores is an error
  rather than a silently unused block.
- `parse_run_config` refuses in-loop grading (`environment.options.grader_id`)
  whenever the config carries a `scoring` block, because evaluation's guarantee
  is that only the public projection reaches the process running the model.
  Accepting the key and quietly withholding gold would read as honoured.
- Granting tools *and* declaring the bridge server by hand is refused rather than
  resolved by precedence.
- A capability probe runs where the grants are finally known, so an agent that
  cannot serve the tools it was granted is a `ConfigError` instead of a paid run
  whose tools silently never worked.
- Two schemas once both claimed the `evaluation:` key—one CLI read it as the
  prepared build that owns the private gold, the other popped it as a sweep
  policy—so the two entry points scored against different gold. The fix separated
  the keys and raised an error naming the new home for the moved one, rather than
  dropping it. Prefer refusing a key you no longer own to accepting it silently.

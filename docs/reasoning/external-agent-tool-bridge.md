# Giving an External Agent AlphaApollo's Tools

An external coding agent normally solves with its own tools: Claude Code's
`Bash`, Codex's `shell`, pi's `bash`. That makes any comparison against the
AlphaApollo runtime a comparison of two different tool surfaces at once. The
tool bridge removes that confound by serving *our* catalog to the agent over
MCP, so the only difference left is the agent itself.

This document covers how the bridge works, which file owns each step, and how to
run it. For the surrounding runtime contract see
[runtime-and-workflows.md](runtime-and-workflows.md).

## Requirements

```bash
pip install -e ".[mcp]"   # the official MCP SDK; nothing else needs it
```

Plus rootless podman, because bridged tool calls execute in the same sandbox the
native path uses. Without the extra installed, the bridge module does not
import and its tests skip; nothing else in the package is affected.

## How one bridged call travels

```
agent CLI  ──spawn──▶  bridge process  ──▶ ToolBridge ──▶ ToolGateway ──▶ podman
    ▲                        │
    └────── MCP result ◀─────┘
```

| # | What happens | Where it lives |
|---|---|---|
| 1 | A run declares MCP servers, either in YAML under `runtime.options.session.mcp_servers` or programmatically with `alphaapollo_bridge()`. The declaration is validated immediately, so a typo is a `ConfigError` rather than a crash at the first subprocess. | `alphaapollo/reasoning/runtime/external/mcp_servers.py` |
| 2 | The session renders that declaration into its CLI's own dialect — a JSON document for `--mcp-config`, dotted `-c mcp_servers.*` overrides for Codex — and adds the flags that keep the run pinned to it. | `external/claude_code.py`, `external/codex.py` |
| 3 | The agent CLI starts and spawns the declared server as a subprocess: `python -m alphaapollo.reasoning.runtime.external.tool_bridge --tools bash`. One process serves one agent run. | `external/tool_bridge.py` (`main`) |
| 4 | The bridge answers `tools/list` from the canonical `ToolCatalog`, so the model sees the same names, descriptions, and JSON schemas the native path exports. | `common/execution/tools/base.py`, `registry.py` |
| 5 | The model calls a tool. The bridge turns the MCP request into the same function-call action a model would emit and hands it to a `ToolBridge` — the identical seam `DefaultEnvironment` uses. | `external/tool_bridge.py` (`build_server`) |
| 6 | `GatewayToolBridge` applies the allowlist and the tool-call budget, then `ToolGateway` re-checks catalog and policy and runs the call in rootless podman at `/workspace`. | `common/environment/default/environment.py`, `common/execution/session.py` |
| 7 | The result becomes the canonical observation payload and goes back as an MCP result: the JSON in `structuredContent`, the same JSON serialized in a text block. | `common/environment/default/projection.py` |
| 8 | The agent's stream reports the call and its result, which `ExternalAgentRuntime` projects into `AgentTurn` records exactly as it does a native tool call. | `external_agent_runtime.py` |

Two properties follow from step 5 and are the point of the design.

**The bridge adds no tool semantics.** Catalog, policy, sandbox, allowlist,
budget, and observation payload are one implementation, not two kept in
agreement. MCP's own input validation is switched off for the same reason: a
second validator could accept or reject differently, quietly turning "the same
tools" into "similar tools". A bridged call and a native call to the same tool
with the same arguments produce the same bytes.

**The sandbox is not the agent's working directory.** Tool calls run in the
podman workspace at `/workspace`, isolated from wherever the CLI was launched.
Files written through the bridge are invisible to the agent's own native shell,
and the workspace persists for the life of the bridge process, so a `write`
followed by a `read` sees the file.

## What bridging costs, per agent

| | Claude Code | Codex | pi |
|---|---|---|---|
| MCP client | yes | yes | **none** |
| Can its native tools be switched off? | yes, `tools: []` | **no** | n/a |
| Price of admission | `safe_mode: false` — `--safe-mode` disables MCP servers, including ones named on the command line | `sandbox: null` — `codex exec` auto-denies MCP calls unless `--approve-for-me` answers them, and that flag cannot be combined with `-s` | n/a |
| Isolation retained | `--strict-mcp-config`, `--setting-sources ""`, `--no-session-persistence` | `--ephemeral`, `--ignore-user-config`, `--ignore-rules` | n/a |

Both costs are enforced, not documented-and-hoped: asking for `safe_mode: true`
with MCP servers, or a `sandbox` with them on Codex, raises at session
construction. Both combinations would otherwise produce a full paid run whose
tools silently never worked — Codex answers "user cancelled MCP tool call" and
then answers from its own head.

**Codex is not a matched condition.** Its shell cannot be disabled, so a bridged
Codex has *both* tool surfaces, and left to itself it usually prefers its own:

```
agent         status          turns  tools  correct    sec  via
claude_code   ok                  4      3     True   30.4  mcp__alphaapollo__bash
codex         ok                  2      1     True   23.3  shell
```

Under `--approve-for-me` its own shell also runs with workspace-write rather
than the read-only policy a non-bridged run uses. Read the `via` column before
treating a bridged Codex number as evidence about our tools.

pi's built-in tool ids are exactly `PUBLIC_TOOL_IDS` — they were vendored from
this repository — so a bridged pi would have the most faithful surface of the
three. It has no MCP client, so that path needs a TypeScript extension instead
and is not implemented here.

## Using it

### From YAML

`examples/reasoning/configs/external_claude_bridged_smoke.yaml` is a complete
runnable recipe:

```bash
python -m alphaapollo.workflows.main \
  --config examples/reasoning/configs/external_claude_bridged_smoke.yaml
```

The part that matters:

```yaml
runtimes:
  solver:
    type: external
    options:
      agent: claude_code
      model: sonnet
      session:
        tools: []                      # no Claude built-ins remain
        permission_mode: bypassPermissions   # grants the mcp__alphaapollo__* tools
        safe_mode: false               # required: safe mode would disable MCP
        mcp_servers:
          alphaapollo:
            command: python            # must resolve to an interpreter with AlphaApollo
            args:
              - -m
              - alphaapollo.reasoning.runtime.external.tool_bridge
              - --tools
              - bash
```

`role.tools` is *not* the knob here. It stays rejected for every runtime until
the #186 tool-schema registry lands; bridging is configured on the runtime
resource, which needs no composition-root change at all.

### From Python

`alphaapollo_bridge()` builds the same declaration and defaults `command` to
`sys.executable`, which is safer than `python`: the agent CLI inherits the
operator's `PATH`, not this process's environment.

```python
from alphaapollo.reasoning.runtime.external import ClaudeCodeSession, alphaapollo_bridge
from alphaapollo.reasoning.runtime.external_agent_runtime import ExternalAgentRuntime

runtime = ExternalAgentRuntime(
    lambda: ClaudeCodeSession(
        model="sonnet",
        safe_mode=False,
        tools=[],
        permission_mode="bypassPermissions",
        mcp_servers={
            "alphaapollo": alphaapollo_bridge(
                tool_ids=("read", "bash"),   # advertised and permitted
                timeout_s=60.0,              # system-owned per-call limit
                max_tool_calls=20,           # budget for the whole run
            )
        },
    ),
    agent="claude_code",
    model="sonnet",
)
```

### Comparing bridged against native

```bash
python scripts/run_external_agent_smoke.py --agents claude_code,codex
python scripts/run_external_agent_smoke.py --agents claude_code,codex --bridged
```

The `via` column names the tools actually called, which is the only reliable way
to tell a bridged run from one that quietly used its own shell.

### Other MCP servers

Nothing about the wiring is AlphaApollo-specific. `mcp_servers` takes the
standard `mcpServers` shape, so a third-party server joins a run with no code
change, over stdio or streamable HTTP:

```yaml
mcp_servers:
  alphaapollo:
    command: python
    args: [-m, alphaapollo.reasoning.runtime.external.tool_bridge]
  some_vendor:
    url: https://mcp.example.com/v1
    headers:
      Authorization: Bearer ${TOKEN}    # resolve secrets before the run; never commit them
```

Declaring several servers is what `--strict-mcp-config` pins: the agent gets
exactly this list and nothing the operator's machine adds.

## Running the bridge by hand

The server is an ordinary program and is worth running directly when debugging
a wiring problem:

```bash
python -m alphaapollo.reasoning.runtime.external.tool_bridge --help
python -m alphaapollo.reasoning.runtime.external.tool_bridge --tools read,bash
```

It speaks MCP on stdin/stdout, so it looks silent until a client connects.
`--tools` sets both what is advertised and what is permitted; `--timeout-s`,
`--max-tool-calls`, `--actor`, `--mode`, and `--session-id` map onto the same
`ExecutionContext` and policy fields the native path uses.

## Tests

| File | Covers |
|---|---|
| `tests/reasoning/runtime/test_external_tool_bridge.py` | protocol round trips over an in-memory client, catalog/policy/budget refusals, the real subprocess entrypoint, and an opt-in live bridged run |
| `tests/reasoning/runtime/test_external_mcp_servers.py` | declaration validation and the rendering into each CLI's dialect |

The live test is skipped unless `ALPHAAPOLLO_LIVE_BRIDGED_CLAUDE=1` with the
`claude` CLI and podman present:

```bash
ALPHAAPOLLO_LIVE_BRIDGED_CLAUDE=1 \
  python -m pytest tests/reasoning/runtime/test_external_tool_bridge.py -k live
```

Everything else runs offline: the protocol tests use the MCP SDK's in-memory
transport and a fake sandbox backend, so no container, credential, or network is
involved.

# Giving an External Agent AlphaApollo's Tools

An external coding agent normally solves with its own tools: Claude Code's
`Bash`, Codex's `shell`, pi's `bash`. That makes any comparison against the
AlphaApollo runtime a comparison of two different tool surfaces at once. The
bridge removes the confound by serving *our* catalog to the agent over MCP.

Requires `pip install -e ".[mcp]"` and rootless podman. Nothing imports the
bridge eagerly; without the extra, its module does not load and its tests skip.

## How one call travels

```
agent CLI  ──spawn──▶  bridge process  ──▶ ToolBridge ──▶ ToolGateway ──▶ podman
    ▲                        │
    └────── MCP result ◀─────┘
```

| # | Step | File |
|---|---|---|
| 1 | A run declares MCP servers — `runtime.options.session.mcp_servers` in YAML, or `alphaapollo_bridge()` in Python — and the declaration is validated on the spot. | `external/mcp_servers.py` |
| 2 | The session renders it into its CLI's dialect and adds the flags that pin the run to it. | `external/claude_code.py`, `codex.py`, `pi.py` |
| 3 | The CLI spawns the server: `python -m alphaapollo.reasoning.runtime.external.tool_bridge --tools bash`. For pi the client doing the spawning is ours. | `external/tool_bridge.py`, `pi_extension.ts` |
| 4 | `tools/list` is answered from the canonical `ToolCatalog`. | `common/execution/tools/registry.py` |
| 5 | A `tools/call` becomes the same function-call action a model would emit and goes to a `ToolBridge` — the seam `DefaultEnvironment` uses. | `external/tool_bridge.py` |
| 6 | `GatewayToolBridge` applies the allowlist and budget; `ToolGateway` re-checks catalog and policy and runs it in podman at `/workspace`. | `common/environment/default/environment.py`, `common/execution/session.py` |
| 7 | The result becomes the canonical observation payload and returns as an MCP result. | `common/environment/default/projection.py` |
| 8 | The agent's stream reports the call, which the runtime projects into `AgentTurn` records as for any tool call. | `external_agent_runtime.py` |

Step 5 is the design. **The bridge adds no tool semantics** — catalog, policy,
sandbox, allowlist, budget, and observation payload are one implementation, not
two kept in agreement. MCP's own input validation is switched off for the same
reason: a second validator could accept or reject differently and quietly turn
"the same tools" into "similar tools".

Two consequences of the shared sandbox:

- **It is not the agent's working directory.** Calls run in the podman
  workspace at `/workspace` and persist for the bridge process, so a `write`
  then `read` sees the file — but the agent's own shell cannot see any of it.
- **Calls are served one at a time.** Agents do issue parallel tool calls (pi
  does by default), and one gateway session owns one container, exactly as an
  Environment steps one action at a time.

## What bridging costs, per agent

| | Claude Code | Codex | pi |
|---|---|---|---|
| MCP client | built in | built in | **none** — a bundled extension is the client |
| Tool name the model sees | `mcp__alphaapollo__bash` | `alphaapollo.bash` | **`bash`** |
| Native tools removable | yes, `tools: []` | **no** | yes, `tool_mode: no_builtin` |
| Price of admission | `safe_mode: false` — `--safe-mode` disables MCP servers, including ones named on the command line | `sandbox: null` — `codex exec` auto-denies MCP calls unless `--approve-for-me` answers them, and that flag cannot be combined with `-s` | `tool_mode` must be `no_builtin` or `allowlist` — `--no-tools` disables extension tools too, and the default leaves pi's own tools beside ours |
| Isolation kept | `--strict-mcp-config`, `--setting-sources ""` | `--ephemeral`, `--ignore-user-config`, `--ignore-rules` | `--no-session`, `--no-approve` |

Each price is enforced at session construction, because each bad combination
would otherwise produce a full paid run whose tools silently never worked —
Codex answers "user cancelled MCP tool call" and then answers from its own head,
and Claude Code under `--safe-mode` reports `available_tools: []` and does the
arithmetic itself.

**pi is the only one whose bridged surface matches the native path.** Its seven
built-in tool ids are exactly `PUBLIC_TOOL_IDS` — vendored from this repository
— and a pi extension registers plain names. The other two prefix.

**Codex is not a matched condition.** Its shell survives bridging and it usually
prefers it, and under `--approve-for-me` that shell runs workspace-write rather
than read-only. Read the `via` column before treating a bridged Codex number as
evidence about our tools:

```
agent         status          turns  tools  correct    sec  via
claude_code   ok                  4      3     True   38.4  mcp__alphaapollo__bash
codex         ok                  2      1     True   26.4  shell
pi            ok                  2      1     True   33.7  bash
```

## Using it

A complete runnable recipe is
`examples/workflows/configs/external_claude_bridged_smoke.yaml`:

```bash
python -m alphaapollo.workflows.main \
  --config examples/workflows/configs/external_claude_bridged_smoke.yaml

# The same task through each agent, native then bridged.
python -m alphaapollo.reasoning.runtime.external.smoke --agents claude_code,codex,pi
python -m alphaapollo.reasoning.runtime.external.smoke --agents claude_code,codex,pi --bridged
```

The YAML part that matters:

```yaml
runtimes:
  solver:
    type: external
    options:
      agent: claude_code
      session:
        tools: []                            # no Claude built-ins remain
        permission_mode: bypassPermissions   # grants the mcp__alphaapollo__* tools
        safe_mode: false                     # required: safe mode disables MCP
        mcp_servers:
          alphaapollo:
            command: python                  # must have AlphaApollo installed
            args: [-m, alphaapollo.reasoning.runtime.external.tool_bridge, --tools, bash]
```

`role.tools` is not the knob: it stays rejected for every runtime until the #186
tool-schema registry lands. Bridging is a runtime-resource setting and needs no
composition-root change.

From Python, `alphaapollo_bridge()` builds the same declaration and uses
`sys.executable`, which is safer than `python` because the CLI inherits the
operator's `PATH`:

```python
ClaudeCodeSession(
    safe_mode=False,
    tools=[],
    permission_mode="bypassPermissions",
    mcp_servers={"alphaapollo": alphaapollo_bridge(tool_ids=("read", "bash"), timeout_s=60)},
)
PiSession(
    tool_mode="no_builtin",
    mcp_servers={"alphaapollo": alphaapollo_bridge(tool_ids=("bash",), timeout_s=60)},
)
```

### Other MCP servers

`mcp_servers` is the standard `mcpServers` shape, so a third-party server joins
a run with no code change — stdio for any agent, streamable HTTP for the two
with a built-in client:

```yaml
mcp_servers:
  alphaapollo:
    command: python
    args: [-m, alphaapollo.reasoning.runtime.external.tool_bridge]
  some_vendor:
    url: https://mcp.example.com/v1
    headers:
      Authorization: Bearer ...   # resolve secrets before the run; never commit them
```

Declaring several servers is what `--strict-mcp-config` pins: the agent gets
exactly this list and nothing the operator's machine adds. For pi, a tool name
offered by two servers is a hard error rather than a silent winner.

### Debugging

The server is an ordinary program; run it directly when a wiring problem is
unclear. It speaks MCP on stdin/stdout, so it looks silent until a client
connects.

```bash
python -m alphaapollo.reasoning.runtime.external.tool_bridge --help
```

`--tools` sets both what is advertised and what is permitted; `--timeout-s`,
`--max-tool-calls`, and `--session-id` map onto the same `ExecutionContext` and
policy fields the native path uses.

## Tests

`tests/reasoning/runtime/test_external_tool_bridge.py` covers both halves:
protocol round trips over the SDK's in-memory transport, catalog and budget
refusals, call serialization, the real subprocess entrypoint, and the per-agent
wiring. It runs offline against a fake sandbox backend.

The live tests are skipped unless their variable is set:

```bash
ALPHAAPOLLO_LIVE_BRIDGED_CLAUDE=1 ALPHAAPOLLO_LIVE_BRIDGED_PI=1 \
  python -m pytest tests/reasoning/runtime/test_external_tool_bridge.py -k live
```

`pi_extension.ts` has no unit tests — the repository has no TypeScript test
setup. The live pi test is its coverage, and it asserts the property the
extension exists for: the tool the model called was named `bash`.

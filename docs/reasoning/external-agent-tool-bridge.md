# Giving an External Agent AlphaApollo's Tools

An external coding agent normally solves with its own tools: Claude Code's
`Bash`, Codex's `shell`, pi's `bash`. That makes any comparison against the
AlphaApollo runtime a comparison of two different tool surfaces at once. The
bridge removes the confound by serving *our* catalog to the agent over MCP.

Requires `pip install -e ".[mcp]"` and rootless podman. Nothing imports the
bridge eagerly; without the extra, its module does not load and its tests skip.

## How one call travels

```
agent CLI  ──spawn──▶  bridge process  ──▶ ToolBridge ──▶ configured executor
    ▲                        │
    └────── MCP result ◀─────┘
```

| # | Step | File |
|---|---|---|
| 1 | A run grants tools — `runtime.options.tools` or `role.tools`, exactly as for a native runtime — and the composition root turns the grant into an MCP server declaration. A run that needs a *different* server declares it directly under `session.mcp_servers`. | `workflows/main.py`, `external/bridge/mcp_config.py` |
| 2 | The session renders it into its CLI's dialect and adds the flags that pin the run to it. | `external/agents/{claude_code,codex,pi}.py` |
| 3 | The CLI spawns the server: `python -m alphaapollo.reasoning.runtime.external.bridge.mcp_server --tools bash`. For pi the client doing the spawning is ours. | `external/bridge/{mcp_server.py,pi_extension.ts}` |
| 4 | `tools/list` is answered from the canonical `ToolCatalog`. | `common/execution/tools/registry.py` |
| 5 | A `tools/call` becomes the same function-call action a model would emit. With `environment.type: none` it goes directly to a `ToolBridge`; with a configured Environment it crosses an authenticated per-task loopback socket back to the Runtime process and calls `Environment.step`. | `external/bridge/{mcp_server.py,environment_socket.py}` |
| 6 | The selected owner applies allowlists, budgets, timeouts, and sandbox policy. Environment-backed runs retain every returned transition field and mark it as a real Environment step. | `common/environment/default/environment.py`, `external_agent_runtime.py` |
| 7 | The result becomes the canonical observation payload and returns as an MCP result. | `common/environment/default/projection.py` |
| 8 | The agent's stream reports the call, which the runtime projects into `AgentTurn` records as for any tool call. | `external_agent_runtime.py` |

Step 5 is the design. **The bridge adds no tool semantics** — catalog, policy,
allowlist, budget, and observation payload are one implementation, not two kept
in agreement. MCP's own input validation is switched off for the same reason: a
second validator could accept or reject differently and quietly turn "the same
tools" into "similar tools".

Two consequences of the shared sandbox:

- **It is not the agent's working directory.** Calls run in the podman
  workspace at `/workspace` and persist for the bridge process, so a `write`
  then `read` sees the file — but the agent's own shell cannot see any of it.
- **Calls are served one at a time.** Agents do issue parallel tool calls (pi
  does by default), and one gateway session owns one container, exactly as an
  Environment steps one action at a time.

The unified Math catalog can advertise `python_execute`, CGAL, MATLAB,
SageMath, and both Regina tools in one bridge. `python_execute` uses the shared
networkless execution sandbox. CGAL owns a separate networkless tool container.
MATLAB, SageMath, and Regina are deliberate runtime exceptions to the shared
Podman statement: their vendor runtimes or bounded workers execute under the
bridge process's operating-system account with the Agent workspace as the
working directory. Listing tools starts none of these heavyweight runtimes;
each child is acquired lazily on its first call. Deploy host-engine tools under
a dedicated account whose filesystem permissions match the run's trust
boundary. See `docs/reasoning/math-tools.md` for the capability matrix.

The direct multi-engine route requires `environment.type: none`. MathMemory
may instead use the separate tool endpoint in `final_response_with_tools`
mode. A `tool_loop` Environment-backed external Agent sends every
call through the Runtime-owned Environment socket; the default Environment can
execute sandbox tools but has no Agent-workspace binding for CGAL, MATLAB,
SageMath, or generic Regina execution. Such configurations fail before the
Agent starts. The explicit Regina Environment remains supported for its two
Regina IDs only.

When an Environment transition is terminal, the Runtime endpoint stops calling
`Environment.step` and rejects every later tool request with
`environment_terminated`. The agent may still finish its vendor-owned model
loop, but the trajectory records the rejected-call count and
`bounded_after_termination`; its final answer remains the agent's answer rather
than being replaced by a tool observation. A parallel-call aggregate is marked
`synthesized: true` because its summed reward and last observation are a
projection, while each component transition remains embedded unchanged.

A `tool_loop` Environment-backed run requires the external agent to expose only the
bridge. Claude Code therefore uses `tools: []`, and pi uses
`tool_mode: no_builtin`. Native `codex exec` cannot remove every execution tool,
so composition rejects `agent: codex` with an Environment in `tool_loop` mode.
`agent: codex_via_pi` is the supported Codex path: pi selects the
`openai-codex` provider and disables its built-ins, leaving only the Apollo
extension. The trajectory records `agent=codex_via_pi` and `runner=pi` so this
does not masquerade as a native Codex CLI run.

MathMemory with Circle Packing also supports Codex, Claude Code, and Pi in
`final_response_with_tools` mode. Its MCP client forwards selected calls to a
separate Runtime-owned tool socket; the Environment evaluates only the final
candidate. It shares the direct bridge's catalog and executor routing, including
Math presets, workspace binding, call budgets, and recovery guidance. It does
not enforce removal of native Codex tools. Claude uses no built-ins and exact
MCP approvals; Pi uses `no_builtin` to keep Apollo's tool names unambiguous. See the
[Circle Packing recipe](../../examples/circle_packing/EXTERNAL_AGENTS.md#apollo-tools-during-evolution)
for invocation settings and the boundary between local tests and live acceptance.

## What bridging costs, per agent

| | Claude Code | Native Codex | Codex via pi | pi |
|---|---|---|---|---|
| MCP client | built in | built in | bundled pi extension | **none** — a bundled extension is the client |
| Tool name the model sees | `mcp__alphaapollo__bash` | `alphaapollo.bash` | **`bash`** | **`bash`** |
| Native tools removable | yes, `tools: []` | **no** | yes, `tool_mode: no_builtin` | yes, `tool_mode: no_builtin` |
| Price of admission | `safe_mode: false` — `--safe-mode` disables MCP servers, including ones named on the command line | every bridged tool id is listed under `mcp_auto_approve_tools`; native Codex tools still cannot all be removed | pi credentials for `openai-codex`; the runtime model is pinned into the pi session | `tool_mode` must be `no_builtin` or `allowlist` — `--no-tools` disables extension tools too, and the default leaves pi's own tools beside ours |
| Isolation kept | `--strict-mcp-config`, `--setting-sources ""` | `--ephemeral`, `--ignore-user-config`, `--ignore-rules`, selected `-s` mode, per-tool MCP approval | `--no-session`, `--no-approve` | `--no-session`, `--no-approve` |

Each price is enforced at session construction, because each bad combination
would otherwise produce a full paid run whose tools silently never worked —
Codex answers "user cancelled MCP tool call" and then answers from its own head,
and Claude Code under `--safe-mode` reports `available_tools: []` and does the
arithmetic itself.

**pi-hosted runs are the ones whose bridged surface matches the native path.**
Their seven built-in tool ids are exactly `PUBLIC_TOOL_IDS` — vendored from this
repository — and a pi extension registers plain names. The native Claude and
Codex clients prefix tool names.

**Native Codex is not a matched condition.** In the default bridged mode its
shell survives and usually wins; setting `shell_tool=false` removes that shell
but does not remove the separately registered `apply_patch` tool. Under
The selected sandbox still governs retained native execution. Read the `via`
column before treating a bridged Codex number as evidence about our tools:

```
agent         status          turns  tools  correct    sec  via
claude_code   ok                  4      3     True   38.4  mcp__alphaapollo__bash
codex         ok                  2      1     True   26.4  shell
pi            ok                  2      1     True   33.7  bash
```

## Using it

A complete runnable recipe is
`examples/aime/configs/external_claude_bridged_smoke.yaml`:

```bash
python -m alphaapollo.workflows.main \
  --config examples/aime/configs/external_claude_bridged_smoke.yaml

# The same task through each agent, native then bridged.
python -m alphaapollo.reasoning.runtime.external.smoke --agents claude_code,codex,pi
python -m alphaapollo.reasoning.runtime.external.smoke --agents codex_via_pi --bridged
```

The YAML part that matters:

```yaml
runtimes:
  solver:
    type: external
    options:
      agent: claude_code
      tools: [bash]                          # the whole bridging declaration
      session:
        tools: []                            # no Claude built-ins remain
        permission_mode: bypassPermissions   # grants the mcp__alphaapollo__* tools
        safe_mode: false                     # required: safe mode disables MCP
```

`options.tools` is the same key an `alphaapollo` runtime uses and means the same
thing — these AlphaApollo tools, through the same catalog, policy, and sandbox.
Only the delivery differs, and the composition root wires that up, so a bridged
recipe never spells out an MCP server. `role.tools` works too, and reaches
whichever runtime executes that role.

Several Math tools can be granted together. The bridge validates every request
through one catalog, applies one session-wide call budget, and routes to the
tool-specific executor without flattening its runtime semantics:

```yaml
runtimes:
  solver:
    type: external
    options:
      agent: codex
      model: gpt-5.6-sol
      tools:
        - python_execute
        - sage_execute
        - regina_inspect
        - regina_propose_or_apply
      tool_result_feedback: guided
      session:
        sandbox: workspace-write
```

The complete Math handoff, dependency setup, calls, and canonical result shape
are in `examples/math/TOOLS.md`.

Math grants may use exact IDs or `preset-math-*` names. Presets expand to an
explicit allowlist before this bridge is declared, so only selected schemas
reach the Agent. Each Agent invocation starts one stdio server for the whole
selection; tools do not allocate separate network ports, and optional vendor
runtimes remain lazy until called. Failed Math calls retain their original
typed result. `tool_result_feedback: guided` adds deterministic recovery
guidance for the next Agent turn; `raw` omits only that supplementary field.
An explicit mode without any AlphaApollo tool is rejected rather than accepted
as an experiment setting that changes nothing.

For a Codex model bounded by an Environment, use
`examples/aime/configs/external_codex_via_pi_environment_smoke.yaml`. Its
essential runtime block is:

```yaml
runtimes:
  solver:
    options:
      agent: codex_via_pi
      model: gpt-5.4-mini
      tools: [bash]
      session:
        timeout_s: 300
```

The composition root copies the one authoritative `options.model` into the pi
session, pins `provider: openai-codex`, selects `tool_mode: no_builtin`, and
connects the Apollo bridge to the Runtime-owned Environment.

Do not confuse it with `session.tools`, which is the *agent's own* built-in
allowlist. The two live in different namespaces on purpose: one grants our
tools, the other takes away theirs.

From Python there is no composition root, so the declaration is built directly.
`alphaapollo_bridge()` uses `sys.executable`, which is safer than `python`
because the CLI inherits the operator's `PATH`:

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

`session.mcp_servers` is the standard `mcpServers` shape, so a third-party
server joins a run with no code change — stdio for any agent, streamable HTTP
for the two with a built-in client. It composes with `tools:`; declaring an
`alphaapollo` server *and* granting tools is rejected, because then two things
would be describing the same server:

```yaml
mcp_servers:
  alphaapollo:
    command: python
    args: [-m, alphaapollo.reasoning.runtime.external.bridge.mcp_server]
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
python -m alphaapollo.reasoning.runtime.external.bridge.mcp_server --help
```

`--tools` sets both what is advertised and what is permitted; `--timeout-s`,
`--max-tool-calls`, and `--session-id` map onto the same `ExecutionContext` and
policy fields the native path uses.

## Tests

`tests/reasoning/runtime/test_external_bridge.py` covers both halves:
protocol round trips over the SDK's in-memory transport, catalog and budget
refusals, call serialization, the real subprocess entrypoint, and the per-agent
wiring. It runs offline against a fake sandbox backend.

The live tests are skipped unless their variable is set:

```bash
ALPHAAPOLLO_LIVE_BRIDGED_CLAUDE=1 ALPHAAPOLLO_LIVE_BRIDGED_PI=1 \
  python -m pytest tests/reasoning/runtime/test_external_bridge.py -k live

ALPHAAPOLLO_LIVE_MATH_TOOLS=1 \
  python -m pytest tests/reasoning/runtime/test_external_bridge.py \
  -k live_entrypoint_executes_public_python
```

`pi_extension.ts` has no unit tests — the repository has no TypeScript test
setup. The live pi test is its coverage, and it asserts the property the
extension exists for: the tool the model called was named `bash`.

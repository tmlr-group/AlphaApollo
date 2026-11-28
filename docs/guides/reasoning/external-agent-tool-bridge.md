# Giving an External Agent AlphaApollo's Tools

An external coding agent normally solves with its own tools: Claude Code's
`Bash`, Codex's `shell`, pi's `bash`. That makes any comparison against the
AlphaApollo runtime a comparison of two different tool surfaces at once. The
bridge removes the confound by serving *our* catalog to the agent over MCP.

Requires `pip install -e ".[mcp]"`. Workspace tools additionally need rootless Podman;
robotics tools execute through the existing RobotEnvironment. Nothing imports the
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
| 3 | The CLI spawns the server: `python -m alphaapollo.reasoning.agents.external.bridge.mcp_server --tools bash`. For pi the client doing the spawning is ours. | `external/bridge/{mcp_server.py,pi_extension.ts}` |
| 4 | `tools/list` is answered from the canonical `ToolCatalog`. | `alphaapollo/tool_execution/tools/registry.py` |
| 5 | A `tools/call` becomes the same function-call action a model would emit. With `environment.type: none` it goes directly to a `ToolBridge`; with a configured Environment it crosses an authenticated per-task loopback socket back to the Runtime process and calls `Environment.step`. The Runtime also projects any Environment-owned continuation images while it still has access to their artifact bytes. | `alphacore.execution.tools.mcp_content`, `external/bridge/{mcp_server.py,environment_socket.py}` |
| 6 | The selected owner applies allowlists, budgets, timeouts, and sandbox policy. Environment-backed runs retain every returned transition field and mark it as a real Environment step. | `alphaapollo/tool_execution/environments/default/_environment.py`, `external_agent_runtime.py` |
| 7 | The result becomes the canonical structured observation plus MCP `TextContent` / `ImageContent`. | `alphaapollo/tool_execution/tools/mcp.py` |
| 8 | The agent's stream reports the call, which the runtime projects into `AgentTurn` records as for any tool call. | `external_agent_runtime.py` |

Pi's [extension entry point](../../../alphaapollo/reasoning/agents/external/bridge/pi_extension.ts)
registers MCP tools and session hooks. Its [history module](../../../alphaapollo/reasoning/agents/external/bridge/pi_history.ts)
projects image and reasoning history for provider requests. Image windows and
buffered results belong to one extension invocation; Pi's persisted session
retains its existing evidence representation.
The [context budget module](../../../alphaapollo/reasoning/agents/external/bridge/pi_context.ts)
counts prompts and calculates completion budgets for generation and compaction.
The [MCP stdio client](../../../alphaapollo/reasoning/agents/external/bridge/pi_mcp.ts)
owns protocol requests and the server process; tool grants and execution policy
belong to the extension and the canonical execution owners.

Step 5 is the design. **The bridge adds no tool semantics** — catalog, policy,
allowlist, budget, and observation payload are one implementation, not two kept
in agreement. MCP's own input validation is switched off for the same reason: a
second validator could accept or reject differently and quietly turn "the same
tools" into "similar tools".

### Multimodal observations

The Environment remains the authority for which images belong to a turn. The
Runtime-owned socket calls its existing `continuation_messages()` projection,
converts inline `image_url` blocks into protocol-neutral text/image blocks, and
keeps the JSON payload as `structuredContent`. The MCP child maps those blocks
to SDK `TextContent` / `ImageContent`; the bundled pi extension preserves both
kinds in its tool result. The socket frame is capped at 8 MiB and returns an
explicit error instead of truncating an oversized base64 image. Because the
physical action may already have happened, any post-step projection or delivery
failure also seals the action boundary, rejects retries, and fails the owning
Runtime.

Pi's print-mode CLI accepts its initial prompt only as text, while robotics can
return images from `Environment.init()`. `PiSession` therefore stages the rich
tail in a random per-task sidecar and submits the leading text normally. The
extension validates and consumes that versioned sidecar in Pi's `input` hook,
which can stop the run before model or tool execution. Its `before_agent_start`
hook then injects the cached blocks as a hidden multimodal user-equivalent
message before the first model call. The sidecar must be a single-link regular
file directly inside the task workspace; content is bounded and validated, and
a missing acknowledgement or matching extension error fails the run rather
than silently continuing without images. `CodexViaPiSession` inherits the same
path. Native `CodexSession` stages initial images in its task workspace and
attaches them with standard `codex exec --image` arguments; session close
removes the staged files. Both adapters share the public MCP result builder.

The external agent CLI runs as a local subprocess. The Podman/Bubblewrap
external-agent launchers and the strict Codex app-server robotics route have
been removed. `runtime.options.launcher` is no longer accepted; old launcher
configurations fail validation before session creation. This does not remove
the shared Podman tool sandbox described here or the configured-default host
Pi diagnostic. Host process cancellation and Environment cleanup remain active.

### Direct tool workspaces

Direct coding workflows bind their tools to the task workspace with
`runtime.options.workspace_tool_image`. It is required when a runtime submits a
`candidate_file` with `session.tool_mode: no_builtin` and grants a file-writing
AlphaApollo tool (`write`, `edit`, `bash` or `python_execute`). Without it those
tools could never write the candidate, so validation rejects the runtime before
any model call. Other runtimes may still omit it.
With this explicit task-directory grant, `read` also returns PNG, JPEG, GIF and
WebP files as MCP image blocks (at most 6 MiB per file). Image reads traverse
only the task directory without following symlinks; ordinary text reads still
use Core's sandbox. The model/provider must support image input to interpret
these blocks. Text pagination options do not apply to image reads.
Use a local SHA-256 image ID (or digest-pinned image) containing the selected
compiler/interpreter. The direct bridge then grants only the current owned task
directory at `/workspace`, so public files and `solution.cpp` are shared with
the external runtime's workspace hooks and candidate snapshot. The directory
must be canonical, owned by the non-root caller and not group/world writable.
No other host directory, network or GPU is granted; the image root is read-only
and images are never pulled implicitly. Runtime-owned tool/environment sockets
reject this option because their environment owns the workspace.

Without the image binding (allowed only outside that file-submission case), tools
use the separate container workspace described below:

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
boundary. See `docs/guides/reasoning/math-tools.md` for the capability matrix.

The direct multi-engine route requires `environment.type: none`. MathMemory
may instead use the separate tool endpoint in `final_response_with_tools`
mode. A `tool_loop` Environment-backed external Agent sends every
call through the Runtime-owned Environment socket; the default Environment can
execute sandbox tools but has no Agent-workspace binding for CGAL, MATLAB,
SageMath, or generic Regina execution. Such configurations fail before the
Agent starts. The explicit Regina Environment remains supported for its two
Regina IDs only.

MCP entry points resolve one validated tool selection before registration. An
Environment's `tool_specs()` catalog takes precedence over injected specs, even
when empty; missing and empty catalogs are distinct. Legacy Environments without
a catalog retain the workspace/Math fallback. Robotics Environments must publish
their actual catalog (or explicitly inject specs when no catalog endpoint exists);
the bridge no longer guesses capabilities from a static robotics union. The local
standalone bridge and MCP registration use the same resolved specs.

When an Environment transition is terminal, the Runtime endpoint stops calling
`Environment.step` and rejects every later tool request with the non-retryable
`environment_terminated` result. After that terminal reply is sent, the Runtime
starts `post_termination_grace_s` (default 30 seconds), then cancels the host
process group or Podman container if the vendor-owned loop is still running.
The trajectory records the rejected-call count and `bounded_after_termination`;
its final answer remains the agent's answer rather than being replaced by a tool
observation. Process cancellation remains visible in external metadata, while
the result termination reason stays the Environment's episode outcome. A
parallel-call aggregate is marked `synthesized: true` because its summed reward
and last observation are a projection, while each component transition remains
embedded unchanged.

An Environment may expose `project_termination_reason(reason) -> str` to project
the reason in that closed-environment error. The result must be nonempty text;
a failed projection never falls back to the private reason. Robotics always
projects `environment_terminated`, including through its evaluation adapter,
because native verdicts are private. There is no agent or configuration override.
Environments without this capability keep their existing reason. The Runtime
retains the original transition and notifies its operator callback with the
original reason; only the rejected tool response uses this public projection.

For Environment-owned tool loops, Claude Code uses `tools: []`, and pi uses
`tool_mode: no_builtin`. Native `codex exec` retains its own execution tools;
the trajectory separates their activity from authoritative Environment transitions.
`agent: codex_via_pi` supplies an exclusive bridge path: pi selects the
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
[Circle Packing recipe](../../../examples/math/circle_packing/EXTERNAL_AGENTS.md#apollo-tools-during-evolution)
for invocation settings and the boundary between local tests and live acceptance.

## What bridging costs, per agent

| | Claude Code | Native Codex | Codex via pi | pi |
|---|---|---|---|---|
| MCP client | built in | built in | bundled pi extension | **none** — a bundled extension is the client |
| Tool name the model sees | `mcp__alphaapollo__bash` | `alphaapollo.bash` | **`bash`** | **`bash`** |
| Native tools removable | yes, `tools: []` | **no** | yes, `tool_mode: no_builtin` | yes, `tool_mode: no_builtin` |
| Price of admission | `safe_mode: false` — `--safe-mode` disables MCP servers, including ones named on the command line | Explicit `mcp_auto_approve_tools` per server; composition derives Apollo approvals from the tool grants and retains the selected sandbox | pi credentials for `openai-codex`; the runtime model is pinned into the pi session | `tool_mode` must be `no_builtin` or `allowlist` — `--no-tools` disables extension tools too, and the default leaves pi's own tools beside ours |
| Isolation kept | `--strict-mcp-config`, `--setting-sources ""` | `--ephemeral`, `--ignore-user-config`, `--ignore-rules` | `--no-session`, `--no-approve` | `--no-session`, `--no-approve` |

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
but does not remove the separately registered `apply_patch` tool. Native Codex can now accompany an Environment. Its own command, file, web,
and other-server MCP activity is retained in `external_tool_events` metadata
and does not consume robot Environment transitions. Missing or mismatched
Apollo calls still fail validation. Read the `via` column before treating the
following historical bridged Codex number as evidence about our tools:

```
agent         status          turns  tools  correct    sec  via
claude_code   ok                  4      3     True   38.4  mcp__alphaapollo__bash
codex         ok                  2      1     True   26.4  shell
pi            ok                  2      1     True   33.7  bash
```

## Using it

A complete runnable recipe is
`examples/math/aime/configs/external_claude_bridged_smoke.yaml`:

```bash
python -m alphaapollo.workflows.main \
  --config examples/math/aime/configs/external_claude_bridged_smoke.yaml

# The same task through each agent, native then bridged.
python -m alphaapollo.reasoning.agents.external.smoke --agents claude_code,codex,pi
python -m alphaapollo.reasoning.agents.external.smoke --agents codex_via_pi --bridged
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
`examples/math/aime/configs/external_codex_via_pi_environment_smoke.yaml`. Its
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

### Explicit Pi sampling

For Pi providers using the `openai-completions` API, optional `session.sampling`
sets explicit request parameters through the bundled extension (validated with
Pi 0.80.10):

```yaml
session:
  thinking: xhigh
  sampling:
    temperature: 0
    top_p: 1
    seed: 7
    max_tokens: 16384
```

Omitted fields retain Pi's provider defaults. Supported fields are `temperature`
(0–2), `top_p` (greater than 0, at most 1), integer `seed`, and positive integer
`max_tokens`. The output cap follows the provider's `max_tokens` or
`max_completion_tokens` spelling. `configured_default: true` cannot be combined
with explicit sampling. Unsupported provider APIs stop before the first model
request; missing extension acknowledgement or request-hook errors fail the run.
A timeout or cancellation before the first acknowledgement retains its process
termination reason.
The outcome records the requested sampling and the number of acknowledged
requests. This acknowledgement confirms extension application; capture the HTTP
request separately when auditing a benchmark's wire settings.

Configure the context window, thinking-level mapping, and compaction in Pi's
model/settings files. They are independent from sampling; `thinking: xhigh`
alone does not prove a provider maps that value to its wire protocol.

### Pi request routing across episodes

Each `PiSession.run()` exports a fresh opaque `ALPHAAPOLLO_PI_RUN_ID` to its CLI
child and records it as `provider_metadata.pi_run_id` (private audit capture also
writes it to `task.json`). It is separate from Pi's native session ID and from
the benchmark episode identity, and it never modifies the parent environment.

Gateways that balance several replicas keep requests with the same
`X-Conversation-ID` on one replica, so later turns reuse its prefix cache instead
of paying a cold prefill of the whole context. With the session option
`conversation_header: true` (off by default; the robotics runtime turns it on for
the RoboDojo default toolsets without changing the session configuration or its
digest) and the bundled extension loaded, a session sends
`X-Conversation-ID: <routing id>` with every model
request (including its own compaction request) whose model uses the
`openai-completions` API on an endpoint outside `openai.com`. The routing ID is
the run ID of the invocation; rounds of a `continuation` session keep the ID of
their first round because they resend the same conversation. Provider retries
reuse it. One invocation per episode therefore gives one ID per episode attempt.

The header is transport only: prompts, payloads and the model's view are
unchanged. `provider_metadata.conversation_header` records the header name, the
ID and the number of model requests the extension sent it with (`0` when the
extension is not loaded or the provider is not eligible). Without the option the
session sends nothing and records nothing; an operator-configured
`x-conversation-id` model header is then left as configured, otherwise the
session's value replaces it.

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
    args: [-m, alphaapollo.reasoning.agents.external.bridge.mcp_server]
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
python -m alphaapollo.reasoning.agents.external.bridge.mcp_server --help
```

`--tools` sets both what is advertised and what is permitted; `--timeout-s`,
`--max-tool-calls`, and `--session-id` map onto the same `ExecutionContext` and
policy fields the native path uses.

## Tests

Offline tests exercise the MCP bridge, lifecycle, and per-agent wiring against
fake backends:

- `tests/unit/common/execution/tools/test_mcp_content.py` pins strict MCP
  content conversion (text, image blocks, and size bounds).
- `tests/unit/reasoning/runtime/test_external_mcp_lifecycle.py` tests the real
  stdio subprocess entrypoint (`mcp_server.py`) and `SIGTERM` shutdown behavior.
- `tests/unit/reasoning/runtime/test_external_tool_socket.py` covers the
  parent-owned tool socket bridge and cleanup on abrupt client termination.
- `tests/unit/reasoning/runtime/test_external_pi.py` drives the TypeScript Pi
  extension through Node and verifies tool-result and initial-image
  preservation, alongside per-agent session suites in
  `tests/unit/reasoning/runtime/test_external_claude_code.py`,
  `tests/unit/reasoning/runtime/test_external_codex.py`, and
  `tests/unit/reasoning/runtime/test_external_agy.py`.
- `tests/integration/workflows/test_external_runtime.py` verifies
  composition-root wiring for `runtime.type: external` and bridged tool grants.

The opt-in live CLI smoke tests are skipped unless their variable and CLI are
available:

```bash
ALPHAAPOLLO_LIVE_CLAUDE=1 \
  python -m pytest tests/unit/reasoning/runtime/test_external_claude_code.py -k live

ALPHAAPOLLO_LIVE_CODEX=1 \
  python -m pytest tests/unit/reasoning/runtime/test_external_codex.py -k live

ALPHAAPOLLO_LIVE_PI=1 \
  python -m pytest tests/unit/reasoning/runtime/test_external_pi.py -k live
```

### Pi context compaction and accounting

Long direct-control episodes can exhaust a 256K context before the simulator's
step horizon. Freeze the history policy before scoring. For the Pi baseline,
use an isolated `PI_CODING_AGENT_DIR` with the model's `contextWindow: 262144`,
`maxTokens: 16384`, `input: ["text", "image"]`, and
`thinkingLevelMap: {"xhigh": "xhigh"}`. Its `settings.json`
contains:

```json
{
  "compaction": {
    "enabled": true,
    "reserveTokens": 32768,
    "keepRecentTokens": 20000
  },
  "retry": {"enabled": false, "provider": {"maxRetries": 0}}
}
```

These are experiment settings, not changes to PiSession defaults. Save and hash
both Pi configuration files with the campaign manifest. Pi 0.80.10 checks
compaction after an agent loop or before a new prompt; a continuous tool loop
can first receive a context-overflow error. Its native recovery compacts history
and continues the same session without replaying completed actions. This
recovery is separate from transport retries. Record recovered overflow requests
and compaction events; an unrecovered overflow remains system-invalid. This
history policy differs from a run with compaction disabled, even when the model
and context capacity match.

With explicit `session.sampling`, the bundled extension reuses Pi's native
compaction algorithm and prompts while applying the same sampling fields and
thinking level to summary requests. Pi's ordinary payload/message hooks do not
cover its native summarizer in 0.80.10. The extension therefore captures summary
usage separately and adds it once to session usage. Missing, blank, truncated
or failed summaries stop the session instead of falling back to an unconfigured
request. `compaction_requests` and `compactions` retain the corresponding evidence.
On Pi 0.84.2 the wrapper also passes the session's native retry settings to
the native summarization loop. Transient summary errors use that loop's bounded
backoff; deterministic errors and exhausted retries remain terminal. Provider
SDK retries are disabled for these summary calls to avoid multiplying attempts.
`compaction_retries` records scheduling, attempt starts and completion, and
`compaction_requests` accounts for every attempted summary, including failures.
The no-explicit-sampling path keeps Pi's own behavior; its summary costs are not
available from ordinary assistant events alone.

For a vLLM endpoint that exposes the same model and chat template at `/tokenize`,
set `session.context_limit: 262144`. The Pi model definition must have the same
`contextWindow`. This opt-in counts the complete rendered multimodal request,
including tools and reasoning history, and assigns the remaining context to
ordinary generation instead of inheriting a smaller SDK output default. It
rejects `session.sampling.max_tokens`, prompt truncation and forced tool choices.
Native compaction summaries retain their explicit reserve-based output budget,
fitted to the remaining context. Invalid counts, a smaller server context and
counting failures stop execution before generation; history is never trimmed.
`context_budgets` retains the actual counts and limits for generation and summaries.
When a session declares an enabled `compaction` and a counted prompt still does not
fit `context_limit`, PiSession raises `PiContextExhausted`, whose `context_exhaustion`
records the prompt count, the limit and the compaction settings. A robotics episode
scores it as a valid failure: a `context_tokens` method budget, agent termination
`context_exhausted_after_compaction`. Without declared compaction
the same stop remains a plain error and the episode is system-invalid.

With `context_limit`, `session.tokenize_timeout_s` sets the timeout of each counting
attempt (default 60 seconds; for example, `300` for very large image histories). All
attempts and their backoff share one counting deadline of four attempt timeouts. The
value must be finite, positive, fit the Node timer range, and not exceed a finite
`session.timeout_s`. It applies to both generation and compaction counting; the outer
session deadline and cancellation still apply. Explicit attempt timeouts and measured
counting durations appear in `context_budgets` as `tokenize_timeout_ms` and
`tokenize_elapsed_ms`. History is never trimmed.

A transient `/tokenize` failure (`429`, `502`, `503`, `504`, a connection error such
as a reset, or an attempt timeout) receives at most three retries with exponential
backoff and jitter; no new attempt starts more than 20 seconds after the first.
`Retry-After` seconds and dates are respected within the same counting deadline;
waiting does not reset it or the outer session deadline. Cancellation interrupts
both requests and waits and still fails the request. When counting does not
succeed (retries used up, the counting deadline, another HTTP error, or an invalid
count) the request is not failed: it goes on with a conservative estimate (the last
counted prompt plus one token per 2 bytes of appended text and 2048 per new image,
or the whole prompt counted that way after a compaction), leaving at least 4096
completion tokens, and its budget carries `tokenize_fallback: true` and
`tokenize_failure`. The session's `provider_metadata.context_tokenize_fallbacks`
counts such requests (present only when there were any). A server context smaller
than `context_limit`, or a counted prompt that fills it, still fails. This recovery
never replays chat generation. Retried counts add
`tokenize_attempts` and `tokenize_retry_wait_ms` to `context_budgets`; numeric
attempt/wait/failure diagnostics also appear in native stderr, without request bodies,
headers, credentials or endpoint URLs.

An explicit `session.timeout_s: null` removes the native CLI wall deadline; omission
retains the 600-second default. Use it when the owning episode supplies its own
completion and cancellation lifecycle, such as a step-budget-only evaluation.
Cancellation, process-tree termination and pipe cleanup remain bounded. Counting
requests still have their own finite deadline, including when the session is uncapped.

Set `session.audit_directory` to an existing absolute, canonical directory owned
by the current user with mode `0700`, outside temporary workspaces. Each invocation
creates a private subdirectory containing the task, uncompressed native JSONL and
stderr, process outcome, and incremental extension events. The events include
unmodified tool results and images, actual provider payloads, compaction and retry
records. Partial events remain if an outer deadline kills the process before the
final CLI capture. `audit_directory` and `audit_files` in provider metadata identify
the persistent files and their hashes. In `events.jsonl`, `provider_request` records
use `payload_encoding: message-sha256-v1`: resolve each `payload.messages` reference
against the `provider_message` record with that SHA-256. Those records hold the
exact uncompressed messages, including images. Repeated history is stored once;
all other payload fields remain inline. These request/audit options currently
require `openai-completions` and default to disabled. They use the bundled extension;
Environment-owned tool grants still reject `extra_args`, native tools and additional
MCP servers. Enabling context fitting or auditing does not grant host file tools.

Robotics normalizes Pi's `input + cacheRead + cacheWrite` to `prompt_tokens` and
`output` to `completion_tokens`, retaining the original fields. Failed workflows
also retain measured usage from their completed trajectory. One invocation's
aggregate usage is attributed to its final projected turn, not every tool turn.
Audit raw HTTP usage when validating costs, including invalid attempts and
summary requests; generic metric-coverage flags do not certify every Robotics
metric. No compaction event or successful transport call implies task success.

The local-provider regression uses the real pinned CLI without a model or GPU:

```bash
ALPHAAPOLLO_TEST_PI_CLI=/path/to/pi python -m pytest -q \
  tests/unit/reasoning/runtime/test_external_pi_compaction.py
```


### Isolated Pi system prompts

With discovery isolated, native tools disabled (`none` or `no_builtin`), and a
non-empty caller system prompt, the bundled extension restores that exact text
before each agent start. Pi's automatically appended host working directory is
therefore absent from model input. This also applies to text-only sessions;
the extension is loaded even without MCP, images or sampling overrides.

Native-tool sessions, discovery-enabled sessions and empty caller prompts retain
Pi's native prompt behavior. This does not sanitize caller-provided text, tool
results, or private audit files; those remain separate data boundaries.


### Experimental public lifecycle continuation

For a timed Robotics Environment, an explicit Pi session may opt into one
in-session follow-up after an assistant stops while the latest public receipt
still says the environment is active, native steps remain, and the tool-call
budget allows another call:

```yaml
runtimes:
  robot_agent:
    type: external
    options:
      agent: pi
      # Keep the existing model, tools, provider and sampling configuration.
      session:
        experimental_public_lifecycle_continuation: true
```

The default is `false`. The Environment must supply its original controller
wall deadline; a missing deadline or public receipt fails before the model call.
The Environment supplies the initial receipt separately from the prompt and recalled
memory. The deadline includes initialization, model requests and tools. Model-time-excluding
diagnostics are unsupported and must not be combined with this experiment.

The bridge queues at most one public lifecycle message in the existing Pi
AgentSession. It preserves the process, run ID, transcript, VLA session, spent
costs, original deadline and native-step limit. It neither resets an environment
nor automatically executes an action. The message contains only public lifecycle
and budget counters, never evaluator success, score or hidden state. A tool RPC
without a new receipt invalidates the previous one. Native termination, exhausted
budgets, cancellation and provider errors do not trigger continuation.

This covers both an ordinary textual final and a reasoning-only EOS with no
answer or tool call. These are different model behaviors; do not manufacture a
missing answer or classify both as a visual task-success judgment. A second final
ends normally and remains incomplete/invalid when the native environment has not
ended. Existing evaluation and success criteria remain authoritative.

This is an experimental protocol condition, not an effectiveness claim. Keep it
separate from prompt-only lifecycle reminders when comparing conditions, and
record the explicit session option in the frozen configuration. A continuation
can consume more of the original budget and may turn an incomplete episode into
a valid failure; improved task success requires a complete predeclared comparison.

## Using agy (Antigravity CLI)

`agent: agy` runs Google's Antigravity CLI as the external agent loop so a
Gemini model signed in through the operator's Google AI plan can drive an
Environment whose tools AlphaApollo owns. Like `claude_code` and `pi`, the
Environment bridge (`mcp_server.py`) is its only tool surface and runs are
diagnostic only. Verified with agy 1.5.14 on Linux.

### Prerequisites

- Account terms: the Antigravity FAQ states headless mode (`agy -p`) is for
  direct scripting and CI and that wrapping `agy` inside third-party coding
  agents or applications is unsupported under consumer plans. Running it from
  AlphaApollo is the operator's decision and risk; use one account, never rotate
  accounts, and stop on any account warning.
- Sign-in: sign in once with interactive `agy` on the host running episodes.
  Over SSH, `agy` prints a URL and prompts for the browser code; credentials
  remain in `~/.gemini/antigravity-cli/` on that host.
- Network: `agy` requires Google's APIs. `session.proxy` sets `HTTPS_PROXY`
  inside the sandbox for hosts outside supported regions.
- Host tools: `bwrap` (bubblewrap) is required; `systemd-run --user` is needed
  only when `session.memory_max` is set.

### Confinement

`agy` ships its own file, terminal, web, and subagent tools. Three independent
layers isolate them from the model and host:

| Layer | Behavior |
|---|---|
| Custom agent | Each run writes `<workspace>/.agents/agents/<agent_name>.md` with `tools: [view_file]` and the bridge under `mcpServers`. No other built-in tool is exposed; bridge tools load eagerly as `mcp_<server>_<tool>` (MCP names cannot appear in `tools`). |
| Policy | Per-session `--settings` allows `mcp(<server>/*)` and reads under agy's conversation directory, denies `write_file`, `command`, `read_url`, and `execute_url`, and sets `useG1Credits: false` so purchased AI credits are never spent. A `PreToolUse` hook (`agy_hook.py`) denies every tool except granted MCP tools and conversation-local saved images, logging decisions to `.alphaapollo-agy/hook-decisions.jsonl`. |
| Filesystem | `agy` runs under `bwrap` with a cleared environment and empty home, seeing system directories, `~/.gemini`, its binary, read-only Python paths for the bridge, and the run workspace. Because agy 1.5.14 reads MCP servers only from `~/.gemini/config/mcp_config.json`, the sandbox bind-mounts a per-run copy there without altering the operator's file. |

Audit fields in the run record confirm confinement:
`provider_metadata.non_mcp_tool_steps` lists any non-granted tool step (normally
empty), and `provider_metadata.hook_decisions` counts allowed/denied decisions
and names denied tools. Tool calls are normalized to `mcp__<server>__<tool>`
for the Runtime because agy's single-underscore names are ambiguous when tool
IDs contain underscores.

### Images and runtime differences

agy 1.5.14 inlines only tiny MCP images (a 9 KB PNG was shown; 20 KB and larger
were offloaded to
`~/.gemini/antigravity-cli/brain/<conversation>/.system_generated/steps/<n>/media_<k>.png`
with `[Resource offloaded to file://...]`). RoboDojo camera frames are
300–450 KB, so the custom agent keeps `view_file` (exposed as `read_file`) and
instructs the model to open saved images with it. The hook permits reads only
when the real path resolves to a `media_*` file inside this conversation's
`steps/` directory and denies all other paths (verified against `/etc/hostname`,
the per-run `<workspace>/.agents/hooks.json`, and agy's `settings.json`). These reads are counted in
`provider_metadata.media_reads` rather than reported as Environment tool steps,
at the cost of one extra model turn per image.

Other behavioral differences from sibling runtimes:

- Initial images: agy's stream input accepts text only. Initial Environment
  images are replaced with a prompt note to call the observation tool, and
  `provider_metadata.initial_images_omitted` records the omitted count.
- No continuation: each task runs as a single agy conversation.
- Agent state: agy retains every conversation and returned MCP image under
  `~/.gemini/antigravity-cli/brain/<conversation>/`. Archive or prune these
  directories after batches, as robotics episodes accumulate hundreds of frames.

### Configuration and validation

Reference recipe: `examples/robotics/configs/runs/robodojo_default_toolset.yaml`
(select the `agy` runtime profile when running through Antigravity CLI).
When an Environment owns the tools, keep `extra_args`, `mcp_servers`, and
`mcp_tools` empty and grant tools through `options.tools`.

| `session` key | Default | Meaning |
|---|---|---|
| `cli` | `agy` | agy binary |
| `model`, `effort` | CLI default | `--model`, `--effort` (`low` … `max`) |
| `timeout_s` | 3600 | wall limit for one run |
| `mcp_timeout_s` | 600 | agy's per-call MCP timeout (CLI default is 180 s) |
| `proxy` | none | proxy URL set inside the sandbox |
| `memory_max` | none | memory cap through `systemd-run --user --scope` |
| `state_dir` | `~/.gemini` | agy's state directory |
| `agent_name` | `alphaapollo` | name of the per-run custom agent |
| `sandbox_read_only` | `[]` | extra absolute paths mounted read-only |

End-to-end validation on RoboDojo confirmed the confinement and bridge
invariants across multi-turn episodes: every episode completed with empty
`non_mcp_tool_steps`, zero `media_read_failures`, and zero hook denials,
limiting model execution strictly to the granted MCP robotics tools and
hook-verified reads of offloaded conversation-local media files.

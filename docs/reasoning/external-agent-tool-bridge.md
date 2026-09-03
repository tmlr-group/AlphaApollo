# Giving an External Agent AlphaApollo's Tools

An external coding agent normally solves with its own tools: Claude Code's
`Bash`, Codex's `shell`, pi's `bash`. That makes any comparison against the
AlphaApollo runtime a comparison of two different tool surfaces at once. The
bridge removes the confound by serving *our* catalog to the agent over MCP.

The authenticated task-socket endpoint and relay use the base package. The
legacy in-process stdio endpoint requires `pip install -e ".[mcp]"`; the
transitional container route additionally requires rootless Podman. Nothing
imports the optional MCP SDK eagerly.

## How one call travels

```
ExternalAgentRuntime
└── agent session (argv + event protocol)
    └── CliRunner (host | per-Episode Bubblewrap | transitional Podman)
        └── agent CLI ──MCP stdio relay──▶ authenticated task UDS
                                              │
                                              ▼
                                      Runtime-owned Environment
```

| # | Step | File |
|---|---|---|
| 1 | A run grants tools — `runtime.options.tools` or `role.tools`, exactly as for a native runtime — and the composition root turns the grant into an MCP server declaration. A run that needs a *different* server declares it directly under `session.mcp_servers`. | `workflows/main.py`, `external/bridge/mcp_config.py` |
| 2 | The session renders it into its CLI's dialect and adds the flags that pin the run to it. | `external/agents/{claude_code,codex,pi}.py` |
| 3 | The CLI starts its normal MCP client. The strict route uses a minimal stdio relay which authenticates to the per-Episode task socket; the legacy host/Podman route may still run the SDK stdio server directly. | `external/bridge/{task_socket.py,mcp_server.py,pi_extension.ts}` |
| 4 | `tools/list` is answered from the canonical `ToolCatalog`. | `common/execution/tools/registry.py` |
| 5 | A `tools/call` becomes the same function-call action a model would emit. The strict path carries ordinary MCP JSON-RPC after task-socket authentication and calls the Runtime-owned Environment on the trusted host. The Runtime also projects any Environment-owned continuation images while it still has access to their artifact bytes. The old loopback/container projection remains only for agents not yet migrated. | `external/bridge/{task_socket.py,content.py,mcp_server.py,environment_socket.py}` |
| 6 | The selected owner applies allowlists, budgets, timeouts, and sandbox policy. Environment-backed runs retain every returned transition field and mark it as a real Environment step. | `common/environment/default/environment.py`, `external_agent_runtime.py` |
| 7 | The result becomes the canonical structured observation plus MCP `TextContent` / `ImageContent`. | `common/environment/default/projection.py`, `external/bridge/mcp_server.py` |
| 8 | The agent's stream reports the call, which the runtime projects into `AgentTurn` records as for any tool call. | `external_agent_runtime.py` |

The strict task-socket endpoint owns one Episode-wide transaction from dispatch
admission until the relay acknowledges result delivery. An overlapping
`tools/call` from another authenticated connection is rejected before it can
step the Environment; it is never queued to run after a disconnected peer.

Step 5 is the design. **The bridge adds no tool semantics** — catalog, policy,
sandbox, allowlist, budget, and observation payload are one implementation, not
two kept in agreement. MCP's own input validation is switched off for the same
reason: a second validator could accept or reject differently and quietly turn
"the same tools" into "similar tools".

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
path.

## Choosing where the external CLI runs

Omitting `runtime.options.launcher`, or selecting `type: host`, preserves the
existing local subprocess behavior. `type: bubblewrap` selects the strict Linux
boundary. Session code still owns only argv construction and protocol parsing;
the launcher owns mounts, namespaces, environment projection, and network
policy, while `external/cli.py` remains the only process owner.

```yaml
runtimes:
  solver:
    type: external
    options:
      agent: claude_code
      model: claude-sonnet-4-5
      launcher:
        type: bubblewrap
        options:
          runtime_assets:
            /opt/alphaapollo/agents/claude: /runtime/bin/claude
          network: none
          max_output_bytes: 67108864
```

Bubblewrap is Linux-only and requires version 0.12.0 or newer. The version
floor is fixed rather than configurable because older releases are affected by
[a sandbox-setup symlink escape](https://github.com/containers/bubblewrap/security/advisories/GHSA-pxhw-h44j-8pfx).
Selection fails closed if the platform,
executable, version, mount plan, or process launch is invalid; it never retries
on the host or through Podman.

The strict plan creates private namespaces, drops every capability, disables
nested user namespaces, and builds the agent environment from `--clearenv`.
`HOME`, `/tmp`, `/proc`, and `/dev` are sandbox-local. The resolved Episode
workspace is the only writable host mount at `/workspace`; every
`runtime_assets` entry is an explicit read-only mount. Workspace and asset
sources are opened first and passed through Bubblewrap's fd-based bind options,
so replacing a validated pathname cannot change what the sandbox receives.
Repository roots, host
home directories, credentials, proxy variables, dynamic-loader controls, and
paths outside these mounts are rejected. `network: none` is the strict default;
`network: host` is an explicit non-strict development route. `pass_env` accepts
only explicitly named, non-credential values and projects any mounted path into
the sandbox namespace.

Both one-shot and bidirectional agents use the same process-group deadline,
cancellation, combined-output limit, bounded stderr, and idempotent cleanup in
`external/cli.py`. This matters for app-server/RPC agents: their protocol
adapter can exchange lines, but it cannot signal or reap the child itself.

The shared model proxy is the sole credential and provider authority for
external agents. Its v1 protocol is deliberately bounded to normalized
text/image content; unsupported tools, reasoning, continuation, and provider
event fields fail closed. Its separately scoped v2 protocol carries reviewed
Responses HTTP/SSE bytes losslessly over an authenticated Episode UDS. Both
versions keep provider identity, credentials, retry policy, timeout,
cancellation, and cleanup on the trusted host; no agent owns a private provider
route.

### Reviewed native Codex app-server condition

The #421 Robotics condition is a closed exception to the portable
`codex exec` path described below. It runs a reviewed native
`codex app-server` release under Bubblewrap and is selected by
`examples/robotics/configs/runs/libero_openpi_pi05_codex_agentic.yaml` for
API-key auth or
`examples/robotics/configs/runs/libero_openpi_pi05_codex_agentic_subscription.yaml`
for ChatGPT subscription auth.
The configuration fixes the model, reasoning effort, turn/action budgets,
exact nine-tool grant, SAM3 provider identity, launcher limits, and provider
protocol. Changing any of them is a composition error, not a new condition
silently accepted under the same name.

`session.auth_mode` is required and accepts exactly `api_key` or
`subscription`. The latter is the public configuration value;
`chatgptAuthTokens` is only the pinned App Server protocol name recorded in
metadata. The mode and its provider mapping are validated before launch, and a
credential, provider, or protocol failure never falls back to the other mode,
the host, `codex exec`, or Podman. The subscription leaf fixes this mapping:

```yaml
session:
  profile: mcp-only-app-server-v1
  auth_mode: subscription
  timeout_s: 900
  reasoning_effort: low
  release_manifest: ${oc.env:ALPHAAPOLLO_CODEX_RELEASE_MANIFEST}
  release_root: ${oc.env:ALPHAAPOLLO_CODEX_RELEASE_ROOT}
  provider:
    credential_source: codex_auth_file
    auth_file: ${oc.env:ALPHAAPOLLO_CODEX_AUTH_FILE}
    endpoint_identity: chatgpt-codex-responses-v1
    request_timeout_s: 300
```

The release manifest is the executable authority. Schema v2 records the
upstream repository, version, revision, and source digest; one MCP-only patch
identity and digest; the final AlphaApollo revision and canonical relay,
supervisor, and launcher source digests; the reviewed StaticX source, patch,
and rebuilt-wheel identities; the Linux platform; the Codex, relay, and
supervisor artifact digests, modes, and sandbox paths; and the expected live
version and user-agent identities. Schema v1 is rejected because it cannot
prove the custom entrypoint source chain. Verification opens each artifact
without following symlinks and passes the already-verified descriptors into
Bubblewrap. The app-server handshake must then agree with the manifest. Any
manifest, artifact, launcher, handshake, MCP-startup, approval, built-in-tool,
or proxy discrepancy aborts the Episode without retrying on `codex exec`, the
host, or Podman.

The canonical source tuple for the first reviewed operator release is upstream
Codex `0.151.0` at revision
`78c290807ce710180111df227df3b7a4fe845452`, official tag-source SHA-256
`17f37b9c2f98e00ce297b813355a1b41cd22882c3def89be84a250069bff0a02`, and
[`alphaapollo-codex-0.151.0-mcp-only-lock-v4.patch`](releases/codex/0.151.0/alphaapollo-codex-0.151.0-mcp-only-lock-v4.patch)
with SHA-256
`0e803edb4c033be0d5e687e2e940f859cf073fd197327c5e9ab5c9978f71f8d6`.
The patch contains the MCP-only router delta plus workspace-version-only
`Cargo.lock` normalization needed for the locked build. The executable and its
build environment remain operator-owned external artifacts.

The release-specific [relay](releases/codex/0.151.0/entrypoints/alphaapollo_release_relay.py),
[supervisor](releases/codex/0.151.0/entrypoints/alphaapollo_codex_supervisor.py),
and [static bundle launcher](releases/codex/0.151.0/entrypoints/static_bundle_launcher.c)
sources are kept beside that delta so the complete trusted entrypoint is
reviewable. The launcher embeds one frozen Python bundle at link time, copies
it into a sealed anonymous file, and executes that descriptor. The inherited
read-only descriptor gives the frozen bundle's reviewed bootloader a stable
`/proc/self/fd` identity without exposing a same-UID-replaceable pathname. The
bootloader accepts only a canonical numeric descriptor for a nonempty,
executable regular file opened read-only with all write/grow/shrink/seal memfd
seals, duplicates that descriptor for the wrapped program, and clears the
private control variable. This indirection is required because a regular file
projected by Bubblewrap's `--ro-bind-data` has no realpath-resolvable
`/proc/self/exe` pathname.

That bootloader delta is independently reviewable as
[`alphaapollo-staticx-0.14.2-sealed-fd-v1.patch`](releases/codex/0.151.0/entrypoints/alphaapollo-staticx-0.14.2-sealed-fd-v1.patch),
SHA-256
`9b2f7bd271168f898f8ba91aed140b8f31740f2a304c1ad51afb03bab6efe124`.
It applies to StaticX `0.14.2` revision
`3da03dd6e2166ed862b82e44c3bd0dc98b5ceee5`, whose official tag archive has
SHA-256
`d2cd98ac4df176b00a2d8add0e4685b7b1b37941e7f69eaa9c4ee18ee5efac04`.
The unmodified StaticX path remains unchanged when the private descriptor
variable is absent. StaticX is GPL-2.0-or-later with its Bootloader Exception;
the [source and modification notice](releases/codex/0.151.0/entrypoints/STATICX-NOTICE.md)
and preserved upstream terms are in
[`STATICX-LICENSE.txt`](releases/codex/0.151.0/entrypoints/STATICX-LICENSE.txt).

For the reviewed build, apply the canonical patch to that exact source, build
the bootloader with `BOOTLOADER_CC=musl-gcc` and the pinned offline Python
wheelhouse, use the resulting patched StaticX wheel to wrap the relay and
supervisor entrypoints, then link each frozen payload into the reviewed static
launcher. Record the patched-wheel digest, the three source digests, the final
AlphaApollo revision, and all three executable digests in manifest v2. The
final outer executables, including their embedded bundles, remain closed
operator-owned manifest artifacts and are neither built nor downloaded at
Episode runtime.

Composition preflight records the Bubblewrap version and executable digest.
Every Episode copies that exact candidate into a sealed executable snapshot,
checks its digest before the version probe, and starts the same snapshot through
a host-owned descriptor that is not inherited by the sandbox child. A changed
launcher path or byte sequence therefore fails before unreviewed code executes.

One Episode owns two authenticated Unix-socket capabilities. The MCP relay
connects only to `.alphaapollo-task.sock`, whose trusted endpoint advertises
exactly `vla_act`, `set_gripper`, `retreat`, `move_to`, `rotate_wrist`,
`view_env_state`, `segment`, `detect_objects`, and `finish`. The Responses relay
accepts Codex's streaming HTTP request on sandbox loopback and carries the raw
body/SSE stream to the host-only proxy. In `api_key` mode the host proxy owns
the configured provider URL and `CODEX_API_KEY`. In `subscription` mode the
only supported credential source is one explicitly selected absolute host
`auth.json` path, and the host transport fixes the destination to
`https://chatgpt.com/backend-api/codex/responses`. It does not accept a
sandbox- or operator-selected ChatGPT destination.

The subscription source accepts only a current-user, single-link regular file
that is not a symlink and grants no group or world permission bits. It must
contain a `chatgpt` login with one nonempty, consistent access token, refresh
token, account id, and ID token. The file stays on the trusted host. It is
never copied into the Episode workspace, and neither it nor the operator's
`~/.codex` is mounted in Bubblewrap. OS-keyring state is not an implicit
fallback for this explicit file-source profile. When host refresh is enabled,
the file's immediate parent directory must also belong to the current user and
must not be group- or world-writable. The selected cache has one writer for the
full Episode: another Codex or AlphaApollo process must not manage that same
file concurrently.

App Server receives only a fresh JWT-shaped task marker and an opaque
per-Episode account marker through its experimental `chatgptAuthTokens`
login. The local relay accepts and discards the sandbox's `authorization`,
`chatgpt-account-id`, and
`x-openai-internal-codex-responses-lite` headers. The host then injects the
real access token, real fixed account id, and reviewed Responses-Lite value;
none of those real values returns to the sandbox or enters run metadata.
FedRAMP subscription accounts are currently rejected explicitly instead of
silently omitting or trusting an `x-openai-fedramp` header.

An upstream 401 may issue
`account/chatgptAuthTokens/refresh`. The host re-reads the credential source
for the same real account and first adopts any external atomic rotation. If the
token is unchanged, the host exchanges the stored refresh token only at Codex's
fixed `https://auth.openai.com/oauth/token` endpoint, validates the same-account
result, atomically replaces the selected cache, and reloads it. Only then does
the host update its transport, rotate the task marker, and answer App Server. An
unchanged token, account drift, malformed file, timeout, refresh error, or
second 401 fails the turn and Episode before another robot action; there is no
auth-mode fallback. The refresh exchange is bounded and cannot write the cache
after timing out. The atomic replacement prevents partial reads; under the
single-writer contract it is not presented as a cross-process compare-and-swap.
Neither socket authorizes a destination chosen by the sandbox.

The app-server thread sets approvals to `never`; the turn declares an external
sandbox with restricted network. Bubblewrap supplies the real boundary:
`network: none`, cleared inherited environment, an empty private
`HOME=/home/agent`, and only the Episode workspace host-mounted writable at
`/workspace`; `/home/agent` and `/tmp` are private writable tmpfs mounts.
The repository, evaluator-private data, other Episode workspaces, provider
credential, operator home, and arbitrary host paths are absent. The reviewed
relay and supervisor are manifest artifacts rather than configurable
`runtime_assets` entries.

This condition requires Bubblewrap 0.12.0 or newer. The A800 system 0.6.1
binary is below the enforced floor; use a reviewed 0.12+ build and point
`ALPHAAPOLLO_BWRAP` at it when it is not the `bwrap` on `PATH`. The operator
entrypoint and required host inputs are documented in
`examples/robotics/README.md`.

The required A800 acceptance diagnostics are complete. Both `api_key` and
`subscription` produced one valid, successful native Codex + MCP + LIBERO +
OpenPI + SAM3 diagnostic Episode with no authentication fallback and complete
credential, process, socket, workspace, and port cleanup. The subscription run
used the reviewed `gpt-5.6-luna` model. The API relay did not offer Luna, so its
connectivity diagnostic used the available `gpt-5.6-terra`; this does not
change the reviewed Luna configuration or the later scored comparison in
#375. Separate fake-credential runs exercised the reviewed provider deadline
and one operator `SIGINT`, then proved that the tracked process groups, UDS
sockets, Episode workspace, provider connection, temporary paths, services,
ports, and GPU returned to their baselines. These diagnostics satisfy the
#421 Ready gate for #427.

`type: podman` is a transitional compatibility route for agent migrations that
have not yet moved to Bubblewrap. It injects the same shared runner into the
legacy sessions and is removed only after both #421 agent tracks stop depending
on it. The reviewed Codex Robotics leaf above no longer uses it, but the
separate Pi migration has not completed; this change therefore does not remove
Podman or change unrelated Podman-backed runs:

```yaml
runtimes:
  solver:
    type: external
    options:
      agent: codex
      model: gpt-5.4
      post_termination_grace_s: 30
      launcher:
        type: podman
        options:
          image: registry.example/alphaapollo-codex@sha256:<64-hex-digest>
          network: true
          host_loopback: false
          pass_env: [OPENAI_API_KEY]
          memory_bytes: 8589934592
          cpus: 4
          pids_limit: 256
          control_timeout_s: 5
          max_output_bytes: 67108864
```

The image is always selected by a local image ID or a repository digest and
`--pull=never`; mutable tags are rejected. The image contract supplies the CLI,
`python3`, and the AlphaApollo MCP bridge. A pi image also supplies the bundled
extension at `/opt/alphaapollo/bridges/pi_extension.ts`. Image-defined
environment variables belong to that pinned image contract. Host variables
cross only through `pass_env` or the small, enumerated set of AlphaApollo bridge
variables; their values stay out of the Podman argv. The runner overrides any
image `ENTRYPOINT`, so the session's argv remains the complete invocation.
Podman-, containers-, storage-, and XDG-control variables are rejected from
`pass_env`; an agent session cannot redirect `run` away from the service or
store used for cleanup. The evaluation host's own Podman configuration remains
an operator-controlled part of the isolation boundary.

Each call receives one resolved, read-write task workspace at `/workspace`, a
read-only root filesystem, all Linux capabilities dropped, no-new-privileges,
no implicit image volumes, a PID limit, and a unique container name. `/tmp` is
a bounded tmpfs mounted `noexec`, and `HOME` points inside it: an agent CLI
that writes a program under its home or temp directory and executes it will
fail, deliberately. Image builders must place anything executable on the
read-only image paths instead. Prompt and JSONL data remain on stdin/stdout.
The launcher retains at most `max_output_bytes` of combined stdout and stderr
(default 64 MiB). Exceeding the limit stops the container, discards the partial
JSONL stream, and reports a nonzero run instead of parsing truncated records.
Timeout and cancellation use bounded `stop`/`kill`; every path ends with
bounded `rm --ignore` cleanup (`control_timeout_s`, default 5 seconds, bounds
each control call and the host-loopback Podman version probe). If removal
misses that deadline but `podman container exists` confirms the container is
gone, the completed outcome is preserved;
only a container that verifiably still exists fails the call. Selecting Podman
never falls back to the host if Podman, the image, a bridge asset, or cleanup
is unavailable.

Networking has three deliberate states:

- `network: false` (default) uses `--network none`.
- `network: true` uses a private namespace with outbound access, but cannot
  reach host loopback.
- `network: true` plus `host_loopback: true` probes the bounded Podman client
  version before spawn. Podman 3.x-5.x uses
  `slirp4netns:allow_host_loopback=true`; Podman 6+ uses a dedicated pasta
  `--map-host-loopback` address and an explicit `host.containers.internal`
  entry because Podman 6 removed slirp4netns. Only then are explicit
  `localhost`/`127.0.0.1` HTTP, WebSocket, and Codex provider URLs projected
  to that hostname; otherwise such a declaration fails before spawn. The
  mapping reaches only the host's IPv4 `127.0.0.1`, so IPv6 loopback (`::1`),
  IPv4-mapped IPv6 loopback, and any other IPv4 loopback address (for example
  `127.0.0.2`) fail before spawn regardless of `host_loopback` — bind the
  service on `127.0.0.1`.

Environment control does not require network access. While the container is
alive, its authenticated descriptor declares both the host TCP transport and
the fixed `/workspace/.alphaapollo-environment.sock` container transport. The
child bridge selects the latter only when the launcher marker is present; the
shared descriptor is never rewritten. This bind-mounted Unix-socket transport
uses a short procfs dirfd address when the host workspace exceeds Linux's
AF_UNIX path limit. It is supported for native Linux Podman evaluation hosts;
Podman Machine is not an Environment bridge target.

Two consequences of the shared sandbox:

- **It is not the agent's working directory.** Calls run in the podman
  workspace at `/workspace` and persist for the bridge process, so a `write`
  then `read` sees the file — but the agent's own shell cannot see any of it.
- **Calls are served one at a time.** Agents do issue parallel tool calls (pi
  does by default), and one gateway session owns one container, exactly as an
  Environment steps one action at a time.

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

An Environment-backed run requires the external agent to expose only the
bridge. Claude Code therefore uses `tools: []`, and pi uses
`tool_mode: no_builtin`. The portable `codex exec` adapter cannot remove every
execution tool, so composition still rejects that adapter with a configured
Environment. `agent: codex_via_pi` remains the general transitional Codex
path: pi selects the `openai-codex` provider and disables its built-ins, leaving
only the Apollo extension. The trajectory records `agent=codex_via_pi` and
`runner=pi` so this does not masquerade as a native Codex CLI run. The closed
`mcp-only-app-server-v1` Robotics profile is the separate reviewed native
exception described above; its exact condition is enforced as a unit and is
not a generic replacement for `codex_via_pi`.

## What bridging costs, per agent

| | Claude Code | Stock Codex (`exec`) | Codex via pi | pi |
|---|---|---|---|---|
| MCP client | built in | built in | bundled pi extension | **none** — a bundled extension is the client |
| Tool name the model sees | `mcp__alphaapollo__bash` | `alphaapollo.bash` | **`bash`** | **`bash`** |
| Native tools removable | yes, `tools: []` | **no** | yes, `tool_mode: no_builtin` | yes, `tool_mode: no_builtin` |
| Price of admission | `safe_mode: false` — `--safe-mode` disables MCP servers, including ones named on the command line | `sandbox: null` — `codex exec` auto-denies MCP calls unless `--approve-for-me` answers them, and that flag cannot be combined with `-s` | pi credentials for `openai-codex`; the runtime model is pinned into the pi session | `tool_mode` must be `no_builtin` or `allowlist` — `--no-tools` disables extension tools too, and the default leaves pi's own tools beside ours |
| Isolation kept | `--strict-mcp-config`, `--setting-sources ""` | `--ephemeral`, `--ignore-user-config`, `--ignore-rules` | `--no-session`, `--no-approve` | `--no-session`, `--no-approve` |

Each price is enforced at session construction, because each bad combination
would otherwise produce a full paid run whose tools silently never worked —
Codex answers "user cancelled MCP tool call" and then answers from its own head,
and Claude Code under `--safe-mode` reports `available_tools: []` and does the
arithmetic itself.

**Among the portable bridge paths, pi-hosted runs are the ones whose bridged
surface matches the native path.**
Their seven built-in tool ids are exactly `PUBLIC_TOOL_IDS` — vendored from this
repository — and a pi extension registers plain names. The native Claude and
Codex clients prefix tool names.

**The stock `codex exec` smoke is not a matched condition.** In the default
bridged mode its shell survives and usually wins; setting `shell_tool=false`
removes that shell but does not remove the separately registered `apply_patch`
tool. Under `--approve-for-me`, retained native execution runs workspace-write
rather than read-only. This statement does not describe the reviewed #421
app-server profile, which rejects built-ins and approvals. Read the `via` column
before treating a stock bridged Codex number as evidence about our tools:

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

For a general Codex model bounded by an Environment, use
`examples/aime/configs/external_codex_via_pi_environment_smoke.yaml`. Its
essential runtime block is below. Use the reviewed Robotics leaf instead only
for the exact #421 condition; do not copy pieces of that closed profile into a
generic run.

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
refusals, call serialization, image blocks, size bounds, the real subprocess
entrypoint, and the per-agent wiring. `test_external_content.py` pins strict
content conversion, while `test_pi_extension.py` drives the TypeScript extension
through Node and verifies tool-result and initial-image preservation.
`test_external_container_bridge.py` covers workspace, endpoint, and Unix-socket
projection. `test_external_podman.py` pins the launcher argv and lifecycle. They
run offline against fake backends by default.

The live tests are skipped unless their variable is set:

```bash
ALPHAAPOLLO_LIVE_BRIDGED_CLAUDE=1 ALPHAAPOLLO_LIVE_BRIDGED_PI=1 \
  python -m pytest tests/reasoning/runtime/test_external_bridge.py -k live

# Credential-free launcher and workspace-Unix-socket smoke on a Linux host.
ALPHAAPOLLO_RUN_REAL_PODMAN=1 \
ALPHAAPOLLO_EXTERNAL_AGENT_SMOKE_IMAGE=sha256:<local-image-id> \
  python -m pytest tests/reasoning/runtime/test_external_podman.py -k real_podman
```

The gated live pi test additionally asserts the property the extension exists
for: the tool the model called was named `bash`.

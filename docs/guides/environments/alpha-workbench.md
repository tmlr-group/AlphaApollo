# Alpha local workbench

The browser workbench runs and inspects local AlphaApollo tasks and multi-turn
chats on loopback. Run is operational; Evaluate and Improve are explicitly
unavailable in the local GUI. There is one active worker per state directory,
no pending job queue, and no remote-provider fallback.

For local model downloads, `llama.cpp` server commands, and lightweight
development setup, see [local development](mac-local-development.md). For
installation profiles, see [INSTALL.md](../../INSTALL.md).

## Architecture and evidence ownership

```mermaid
flowchart LR
  Web[Browser UI] -->|API v1 / polling| API[Loopback HTTP boundary]
  API --> Tasks[Task admission and atomic metadata]
  Tasks -->|one owned child| Runner[Apollo run_workflow]
  Runner --> Adapter[Production generation adapter]
  Adapter --> Model[Local llama.cpp server]
  Runner --> Files[Canonical results / trajectories / local-run]
  Files --> Projection[Authorized bounded display projection]
  Projection --> API
```

The GUI package (`alphacore-gui`) ships browser-native JavaScript, CSS, and
HTML assets owned by `AlphaCore/alphacore/interfaces/gui` (see
[package ownership](../../architecture/layout.md)). Installing
`alphaapollo[web]` requires no Node build.

| Owner | Responsibility |
| --- | --- |
| `http.py` (Core GUI) | Access checks and routes |
| `task_service.api` | The shared business boundary |
| `service.py` | Coordinates one task owner |
| `tasks/` | Execution, approvals, progress, and recovery |
| `conversations/` | History, context, and notes |
| `models/` | Registered local model processes |
| `storage.py` | Bounded reads and atomic writes shared by these owners |

Each task directory holds `task.json`, a frozen `request.json`, private
`worker.log`, optional `failure.json`, and the canonical `run/` directory.
These files stay outside Git and are exposed only through configured projects.

## Setup and launch

Install the `web` extra (which needs `alphacore-gui`) as described in
[INSTALL.md](../../INSTALL.md). The canonical launcher
is `alpha-workbench`; `python -I -m alphacore_gui` forwards the same arguments.

Default storage locations:

- macOS: `~/Library/Application Support/AlphaApollo/registry.json` and
  `~/Library/Application Support/AlphaApollo/tasks/`
- Linux/other: `$XDG_STATE_HOME/AlphaApollo` (or `~/.local/state/AlphaApollo`)

You can override both paths with `--registry` and `--state`. Start the
workbench on a fixed loopback port so browser drafts and theme preferences
remain tied to the same origin:

```bash
alpha-workbench --port 8791
# Or with explicit registry and state paths:
python -I -m alphacore_gui \
  --registry "$APOLLO_WORKBENCH_HOME/registry.json" \
  --state "$APOLLO_WORKBENCH_HOME/tasks" \
  --port 8791
```

Open `http://127.0.0.1:8791` (omitting `--port` selects a free port and prints
the URL). The server sets a per-port `HttpOnly`, `SameSite=Strict` session
cookie (`alpha_session_<port>`) so multiple local instances do not collide on
cookie names. There is no external network binding or wildcard CORS.

### Operator registry

Keep `registry.json` and all referenced paths outside Git (mode `0600`). A
version-1 registry defines projects, profiles, optional managed models, and
optional historical run attachments:

```json
{
  "version": 1,
  "models": [
    {
      "id": "qwen3-4b",
      "name": "Qwen3 4B · Q4_K_M",
      "executable": "/absolute/path/to/llama-server",
      "threads": 4,
      "gpu_layers": 99,
      "settings": { "cache_mib": 512, "idle_seconds": 300 }
    }
  ],
  "projects": [
    {
      "id": "local",
      "name": "Local research",
      "runs": [],
      "profiles": [
        {
          "id": "read",
          "name": "Qwen3 4B · Read and calculate",
          "model_id": "qwen3-4b",
          "recipe": "/absolute/path/to/qwen3_4b_readonly.yaml",
          "workspace_manifest": "/absolute/path/to/workspace.json",
          "artifact_path": "/absolute/path/to/Qwen3-4B-Q4_K_M.gguf"
        }
      ]
    }
  ]
}
```

For an unmanaged externally started server, omit `models` and `model_id` and
provide `server_manifest` pointing to the server startup manifest instead.

To attach historical read-only run directories under a project's `runs`:

```json
{
  "id": "prior",
  "name": "Earlier public run",
  "directory": "/operator/approved/run",
  "artifacts": { "notes": "public-notes.md", "plot": "public-plot.png" }
}
```

Paths are configured by the local operator only and are never accepted from the
browser. Supported extra attachments are UTF-8 `.txt`, `.md`, `.log`, and PNG
(rendered as inert readable source or image). Only attach files authorized for
display.

## Chat experience and history

The workbench opens into a chat view with searchable sidebar history and a
persistent composer below the transcript. Select **New chat**, choose a
conversation-capable profile (read-only profiles advertise
`conversation_supported`), and send a message.

- **Enter** sends; **Shift + Enter** inserts a newline. IME composition
  confirmation does not submit early.
- Switching chats preserves unsent drafts in browser storage. Theme defaults to
  system preference with a light/dark sidebar toggle.
- Profiles that do not support conversations (such as scoped edit/test
  profiles) run as clearly labeled independent tasks.
- **Chat details** exposes naming, branching, context/memory settings, exact
  run configuration, provenance, token usage, canonical artifacts, and run
  comparison. Clicking **View run details** on an earlier turn inspects that
  turn's evidence without changing the next-message boundary.
- If the worker is busy when you send, the message is held as pending; choose
  **Send pending message** after the active run settles, or **Remove pending
  input**. Reloading, polling, or reconnecting never dispatches held input.
- Provenance is strict: changing the application, model, profile, or workspace
  refuses continuation on old chats while keeping historical turns readable.

## Bounded conversation context and project notes

Independent tasks and existing chats keep their default history behavior. To
enable bounded context, open **Chat details** and turn on **Context and project
memory**. Settings are frozen when a turn is applied.

- Server token preflight: every request (including post-tool turns) is
  counted via the loopback server's non-generating
  [`/v1/chat/completions/input_tokens`](https://github.com/ggml-org/llama.cpp/blob/b11960/tools/server/README.md#post-v1chatcompletionsinput_tokens-token-counting)
  endpoint using the server's exact chat template and tool schemas. Counter
  failure refuses generation rather than guessing counts.
- Deterministic extractive compaction: when native history exceeds the
  budget (minus reserved output tokens and a 32-token margin), the workbench
  extracts original user inputs, tool arguments/results/errors, unverified
  assistant claims, explicit branch constraints, and selected project notes. No
  extra model call is made for summarization, raw trajectories remain
  unchanged, and summary entries link back to source task IDs and digests.
  Incomplete attempts are marked omitted/unresolved. If the compacted payload
  still exceeds the budget, admission fails explicitly.
- Explicit project notes: add notes via **Approve and save**, then select
  them explicitly and click **Save context settings**. Notes are user-approved
  context, not verified facts or tool grants. Limits: at most 32 notes per
  project, 600 characters per note, 8 selected notes, and 600 characters of
  branch constraints. Notes are isolated per project; branches copy settings at
  creation and diverge independently. Removing a note blocks future injection;
  branches that still reference a removed note must deselect it before the next
  turn.

## Approved Python execution

A registered read-only chat can opt into disposable `run_python` execution with
explicit per-program approval.

### Local Docker setup

Requires a local Docker daemon and a locally pulled Python image pinned by
immutable `sha256:` image ID. Remote Docker contexts and mutable tags are
refused at execution time; Apollo never pulls images automatically.

```bash
docker info
docker pull python:3.13-slim
docker image inspect python:3.13-slim --format '{{.Id}}'
```

Add the returned immutable ID to the read profile in `registry.json` and
restart the workbench after active tasks settle:

```json
"python": {
  "profile_id": "python",
  "image": "sha256:<64 lowercase hexadecimal characters>"
}
```

### Usage and isolation bounds

In the composer, select **Enable Python · ask before each run** at the latest
settled answer (with no queued input). Enabling the capability executes
nothing; it preserves earlier canonical messages, updates the system policy,
and pins the transition.

Each proposed script appears as literal source in an approval card: **Allow
this action** authorizes that exact script once, and **Deny this action**
dispatches nothing. Modified code requires fresh approval. Tool activity shows
actual stdout, stderr, exit status, and container removal confirmation.

Container enforcement flags (see Docker's
[container run documentation](https://docs.docker.com/engine/containers/run/)):

- Fresh disposable Linux container with Python standard library only; source
  capped at 8,192 UTF-8 bytes passed as argv without a shell.
- No host mounts, Docker socket, caller environment, or network; read-only
  root, UID/GID 65534, dropped capabilities, and `no-new-privileges`.
- Resource caps: 256 MiB memory with no extra swap, 1 CPU, 32 processes, 64
  file descriptors, and 16 MiB each for temporary workspace and `/tmp`.
- Time and output caps: 10-second execution limit (also bounded by the
  remaining task deadline and an in-container watchdog), 5-second create/remove
  budgets, 64 KiB captured output, and 1 KiB stdout/stderr exposed to the model
  with truncation recorded in the receipt.
- Stop and timeout force-remove the container. Only confirmed daemon removal
  marks cleanup complete; lost Docker connectivity leaves an uncertain receipt
  and prevents automatic replay.

These are container controls, not a guarantee against kernel/runtime escapes or
a whole-host memory limit. Generated files are discarded after each run.

## Local model controls

Open **Local models & storage** in the sidebar (or click the model status below
the composer) to load, unload, or adjust prompt cache and idle sleep settings
for models registered in `registry.json`.

- Auto-load on send: sending a message (or clicking **Send pending
  message**) automatically loads an unloaded managed model once with a
  two-minute readiness deadline and continues on readiness. Changing chat or
  draft while loading stops automatic dispatch without claiming backend
  cancellation.
- Cache and idle defaults: 512 MiB prompt cache (accepts 0 to 2,048 MiB; 0
  disables) and 300 seconds idle sleep (accepts 0 or 5 to 3,600 seconds; 0
  disables sleep). **Apply and restart model** restarts a loaded server;
  applying to an unloaded model saves settings for its next start. Note that
  the cache cap bounds the llama.cpp prompt cache only, not total process or
  unified memory.
- Polling and lifecycle: status polls `/props` every two seconds, which
  neither wakes a sleeping server nor resets its idle timer (see llama.cpp's
  [sleep contract](https://github.com/ggml-org/llama.cpp/blob/8642541b2/tools/server/README.md#sleeping-on-idle)).
  Changes and unloads are refused while a task holds the execution lease.
  Graceful workbench shutdown stops owned model processes; after an unexpected
  crash, an occupied port is treated as externally managed and never killed by
  saved PID.

| Status | Meaning |
| --- | --- |
| Loaded | Owned process reports expected model path, alias, context, slot count, and build (`is_sleeping: false`). |
| Sleeping | Owned process reports `is_sleeping: true`; weights and context are unloaded until inference or explicit Load wakes it. |
| Loading / unloading | Lifecycle transition in progress; duplicate actions and new task admission wait. |
| Unloaded | No owned process is running and the port is free. |
| Externally managed | Another process occupies the port; Apollo never adopts, reconfigures, or stops it. |
| Status unavailable | Readiness could not be confirmed; stale status is not presented as live. |

Serving configuration is recorded immutably under
`tasks/.models/<id>/serving-<digest>.json` alongside `launch.json` and
`server.log`.

## Durable storage migration and upgrades

To relocate an existing task state directory into persistent storage, stop the
workbench, wait for its worker to exit, and run:

```bash
python -I -m alphaapollo.task_service.migrate \
  --source "$OLD_STATE" \
  --destination "$HOME/Library/Application Support/AlphaApollo/tasks"
```

- Migration locks service ownership, rejects symlinks, checks free disk
  space, copies all chats and project memory with owner-only permissions, and
  verifies size and SHA-256 before publishing.
- The source remains a read-only backup with a relocation marker; restarting
  against a marked source is refused.
- Also move live `registry.json`, workspace manifests, and composed recipes out
  of `/tmp`, while keeping model weights in their existing external cache.
  Never rewrite historical request paths.

After an app upgrade or storage move, strict chat identity refuses automatic
continuation on older chats. For a settled chat:

1. Remove any held input.
2. Open **Chat details -> After an app upgrade or storage move -> Use current
   setup**. This pins the previous trajectory, verifies the unchanged model
   artifact, workspace hashes, decoding, tools, and Python image, and records
   the current app/interpreter/manifest without executing code or expanding
   permissions.
3. Branches require their own explicit acceptance.

## Task and API v1 contracts

Task states follow `accepted -> running -> completed | failed | interrupted`.
Only a settled worker outcome with matching canonical artifacts establishes
completion. A file lock prevents two services from sharing one state directory.

- Submissions carry a content hash and idempotency key (same key and content
  returns the existing task; changed content returns 409; a second active task
  returns `busy` 409).
- Application metadata is atomically replaced and fsynced. On controlled
  shutdown, admission closes and the active child has three seconds to settle
  before termination. On restart, unresolved accepted/running records reconcile
  to `interrupted / outcome_unknown` without replay.
- Disconnected clients, worker termination, or HTTP timeouts do not prove
  server-side inference cancellation or complete token accounting.
- Local status and token-count probes use Core's owned-process API v2 or newer
  (included in Core 0.1.4 and later). Their timeout covers worker startup
  and the complete HTTP response; Core has a separate three-second cleanup bound.
  Only the loopback status and token-count endpoints are admitted. Task deadlines
  and Stop also apply while counting context, before generation can dispatch.

| API v1 resource | Contract |
| --- | --- |
| `GET /api/v1/bootstrap` | Configured projects/profiles, public effective settings, asset digest, capabilities |
| `GET /api/v1/tasks` | Bounded per-record summaries in registered collections |
| `GET /api/v1/tasks/{id}` | Authoritative snapshot, structured failure, and projected canonical evidence |
| `POST /api/v1/tasks` | `project_id`, `profile_id`, `prompt`, `idempotency_key`; 202 new / 200 duplicate |
| `GET /api/v1/tasks/{id}/events?after=N` | Ordered lifecycle sequence, cursor, and full snapshot (`reset` on stale cursor) |
| `GET /api/v1/tasks/{id}/artifacts/{reference}` | Task-scoped projected JSON or explicitly registered bounded text/PNG |

JSON envelopes carry `api_version: 1`. Security boundaries:

- `Host` must match the bound loopback authority; state-changing requests also
  require exact `Origin`, session cookie, JSON content type, and
  `X-Alpha-Request: 1`.
- Foreign origins, duplicate framing/security headers, and extra request fields
  are rejected before admission. Display text uses DOM text nodes and CSP
  rejects inline scripts and embedding.
- Artifact reads reject symlinks and non-regular files and cap reads at 2 MiB;
  result/trajectory projections cap at 128 records and 128 turns.
- Usage counters come from canonical generation responses; missing counters
  stay `null`. Comparison highlights differing inputs/settings/models without
  calling a model or synthesizing an evaluation score.

## Validation

Run offline backend and browser checks from a development environment. Set
`ALPHA_CORE_CHECKOUT` to a checkout of
[AlphaCore](https://github.com/tmlr-group/AlphaCore) matching the installed version.
Workbench assets are static files; its `build` script checks asset references.

```bash
python scripts/check_dev.py
python -m pytest -q tests/integration/task_service
# Browser checks run in the Core GUI source:
export ALPHA_CORE_GUI_SOURCE="$ALPHA_CORE_CHECKOUT/alphacore/interfaces/gui"
cd "$ALPHA_CORE_GUI_SOURCE/browser-tests"
corepack pnpm install --frozen-lockfile
corepack pnpm run check
corepack pnpm run build
corepack pnpm test
```

For installed-wheel verification, pass locally built Core, CLI and GUI wheels
(see [local development](mac-local-development.md#development-setup)):

```bash
python scripts/check_wheel.py --web \
  --core-wheel "$CORE_WHEEL" --cli-wheel "$CLI_WHEEL" --gui-wheel "$GUI_WHEEL"
# Add --live --artifact-path "$APOLLO_MODEL" --server-manifest "$APOLLO_MANIFEST"
# to run a real local inference check against a running loopback server.
```

For end-to-end model lifecycle checks (load, idle sleep, wake, settings
restart, unload) against a dedicated test registry on unused ports:

```bash
python scripts/check_model_lifecycle.py \
  --registry "$TEST_REGISTRY" --output "$EVIDENCE/live"
```

Keep raw task files, logs, screenshots, and machine provenance outside Git.

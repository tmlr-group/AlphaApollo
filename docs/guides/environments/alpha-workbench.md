# Alpha local workbench

> Current refactor setup: this guide retains earlier measurements and command
> records. Use the approved private wheels and profiles in [INSTALL.md](../../../INSTALL.md)
> for the current version. The installer now requires `--alpha-wheelhouse
> "$ALPHA_WHEELHOUSE"` (or explicit `--alpha-wheel` inputs). Frontend commands
> target `"$ALPHA_CORE_GUI_SOURCE/frontend"`, where `ALPHA_CORE_GUI_SOURCE` is the
> reviewed `AlphaCore/apps/gui` checkout; see [frontend ownership](../../../frontend/README.md).
> Every current `check_wheel.py` invocation requires `--core-wheel "$CORE_WHEEL"
> --cli-wheel "$CLI_WHEEL"`; `--web` also requires `--gui-wheel "$GUI_WHEEL"`.
> Historical command tables below are preserved as evidence, not current
> installation instructions.

For current model load/unload controls, automatic sleep and durable chat storage,
see [Local model management](mac-model-management.md).

The browser workbench starts and inspects independent Apollo tasks. Run is
operational; Evaluate and Improve are explicitly unavailable. It reuses the
small local model and YAML recipe from [the profile phase](mac-local-profiles.md).
There is one active worker, no pending queue, and no remote-provider fallback.

## Baseline and acceptance audit

Implementation baseline: PR #630, `b306def5e23e9f946c1da990901459f398384733`,
containing PR #629 at `ae56731de1536c16560f0b389ede327a18634f53`.
Both were open Draft PRs when inspected on 2026-10-29. This implementation
targets `codex/mac-local-profiles`; retarget after its dependency merges and
review the remaining diff. Architecture #626 / RFC #627 remain separate.

| Requirement at the initial audit | Existing evidence | Work in this phase |
| --- | --- | --- |
| Local execution, limits and identity | Verified single, 120-request experiment, installed-wheel inference | Reuse production `run_workflow` and the same recipe/model/backend |
| Durable results and trajectories | Canonical JSONL plus `local-run.json`; atomic completed-step checkpoints | Authorized read-only projection; do not infer arbitrary recovery |
| Existing viewer | Forensic HTML viewer and curated demo workbench, including merged #276 / #255 / #244 | Preserve them; their raw gold/metadata views are unsuitable as this API boundary |
| Background task ownership / API | Missing | One child, atomic application metadata, idempotency, versioned loopback API |
| Browser Run / reconnect / comparison | Missing | Browser-native JS/CSS/HTML, authoritative polling snapshots, safe artifact views |
| Installed GUI | Existing wheel checker, no packaged GUI | Optional `web` extra, packaged assets, independent frontend checks and installed GUI acceptance |
| Token streaming / confirmed server cancellation | Unavailable in this synchronous adapter | Display lifecycle and elapsed time; expose no Stop, Resume or Steering control |

Related open/closed work was searched using `workbench OR GUI OR viewer OR
"task service"`. The existing cross-domain demo and trajectory viewer are
complementary; no prior Draft PR covered this background local Run application.

## Components and evidence ownership

```mermaid
flowchart LR
  Web[Browser components] -->|API v1 / polling| API[Loopback HTTP boundary]
  API --> Tasks[Task admission and atomic metadata]
  Tasks -->|one owned child| Runner[Apollo run_workflow]
  Runner --> Adapter[Existing production adapter]
  Adapter --> Model[Existing llama.cpp server]
  Runner --> Files[Canonical results / trajectories / local-run]
  Files --> Projection[Authorized bounded display projection]
  Projection --> API
```

`alphaapollo/workbench/web` contains browser-native assets; no runtime framework,
CDN or build service is needed. The stdlib HTTP pattern already used by
`examples/basic/replay/ui/app.py` remains appropriate for this loopback, single-user scope.
`http.py` owns access checks/routes; `service.py` owns admission and task state;
`worker.py` calls Apollo's existing runner. `projection.py` selects authorized
fields, and `storage.py` owns bounded reads/atomic application writes.

Each task directory contains `task.json`, a frozen `request.json`, private
`worker.log`, optional structured `failure.json`, and the canonical `run/`
directory. These files are outside Git and readable only through configured
projects. The task index links to execution artifacts; it does not duplicate
Apollo's trajectory, configuration-digest or model-identity schema.

This guide records the tasks 12–18 implementation and its historical validation.
For current behavior, including Stop, recovery and conversations, use
[the integration audit](mac-integration-audit.md). Historical measurements
below are not claims about a later build.

For the current chat-first interface, sidebar history, direct follow-ups and
light/dark Apollo branding, see [the chat experience guide](mac-chat-experience.md).

## Setup and launch

Reuse the existing development interpreter and model installation. A new
environment can use the existing installer without changing system Python:

```bash
bash installation.sh --python python3 --venv .venv --extras dev-light --skip-verify
.venv/bin/python -m pip install -e '.[web]'
.venv/bin/python -m pip check
source .venv/bin/activate
```

Use the verified interpreter rather than assuming `python3` has the right
architecture. The measured Mac used native arm64 Python 3.14.6; the package's
Python 3.10+ support policy is unchanged. CPU CI's 3.10/3.13 matrix remains a
separate check.

Start the existing model with the exact bounded command and startup-manifest
procedure in [mac-local-profiles.md](mac-local-profiles.md#reuse-and-start-the-verified-server).
The tested settings are Qwen2.5-0.5B-Instruct Q4_K_M, llama.cpp b11960,
loopback port 8080, total context 8192 / four slots / 2048 per slot,
`--n-gpu-layers 99 --threads 4 --predict 256 --seed 0 --timeout 60 --offline`.
Wait for readiness and keep its immutable `server.json` and startup log.

Create a private operator registry. Set `APOLLO_RECIPE`, `APOLLO_MODEL`,
`APOLLO_MANIFEST`, and `APOLLO_WORKBENCH_HOME` to the existing recipe, GGUF,
verified server manifest and a fresh directory outside all checkouts:

```bash
export APOLLO_RECIPE="$PWD/examples/basic/local_inference/workflow.yaml"
export APOLLO_MODEL="$HOME/Library/Caches/alphaapollo-local/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
export APOLLO_MANIFEST="$HOME/Library/Caches/alphaapollo-local/evidence/current/server.json"
export APOLLO_WORKBENCH_HOME="$HOME/Library/Application Support/Alpha/workbench"
python - <<'PY'
import json, os
from pathlib import Path
home = Path(os.environ['APOLLO_WORKBENCH_HOME'])
home.mkdir(parents=True, exist_ok=True, mode=0o700)
profile = dict(id='qwen-local', name='Qwen 2.5 · 0.5B · local',
               recipe=str(Path(os.environ['APOLLO_RECIPE']).resolve()),
               artifact_path=str(Path(os.environ['APOLLO_MODEL']).resolve()),
               server_manifest=str(Path(os.environ['APOLLO_MANIFEST']).resolve()))
registry = dict(version=1, projects=[dict(id='local', name='Local research',
                                         profiles=[profile], runs=[])])
path = home / 'registry.json'
if path.exists():
    raise SystemExit('Registry exists; inspect it instead of overwriting it.')
path.write_text(json.dumps(registry, indent=2))
path.chmod(0o600)
PY
python -m alphaapollo.workbench \
  --registry "$APOLLO_WORKBENCH_HOME/registry.json" \
  --state "$APOLLO_WORKBENCH_HOME/tasks" --port 8787
```

Open **http://127.0.0.1:8787**. Omitting `--port` selects a free port and prints
the actual URL. Use that exact host/port. The page establishes a per-service
HttpOnly, SameSite=Strict session cookie; credentials are not placed in browser
storage. There is no externally reachable binding or wildcard CORS.

Cookie names include the bound port (`alpha_session_<port>`) so opening another
workbench on the same host does not overwrite the first session. Browser cookies
remain host-scoped; the port suffix prevents name collisions, not cross-port
cookie transmission. After upgrading from the unsuffixed cookie, reload `/` on
each workbench to establish its new session. Stored tasks are unaffected.

Select a profile, enter a short input and click **Run task**. Its stable ID is
also the URL fragment. Reload or return to that URL to reconnect. The next
explicit **New task** starts an independent task, not a conversation turn.
Busy errors preserve the input. A failed task can be retried explicitly with
New task; the failed record remains inspectable.

The operator may register historical directories under a project's `runs`:

```json
{"id":"prior","name":"Earlier public run","directory":"/operator/approved/run",
 "artifacts":{"notes":"public-notes.md","plot":"public-plot.png"}}
```

Paths are configured by the local operator, never accepted from the browser.
Only register directories and extra text/log/image attachments authorized for
display. Extra attachments are explicit public-display grants, not automatic
redaction of arbitrary private text. Canonical JSON/configuration/trajectory
files are exposed only through authorized projections. Supported extras are
UTF-8 `.txt`, `.md`, `.log` and PNG; Markdown is rendered as inert readable
source. Unknown/unsupported/missing files show a bounded error. No arbitrary
directory browsing or file modification is available.

## Task and API contracts

`accepted → running → completed | failed | interrupted`. Only the worker's
settled outcome with complete, matching canonical artifacts establishes
completion. Transport success, a filename or an exited process alone does not.
The one-worker scope applies to this state directory/service, not every process
using the model server. A file lock prevents two services owning the same state.

Every submission stores a content hash and idempotency key. The same key/content
returns the existing task; changed content returns 409. A second active task
returns `busy` (409), with no queue or hidden inference. Application metadata is
atomically replaced and fsynced. A persistence failure stops further admission
and requires storage repair/restart; already-owned children are still reaped.

On controlled shutdown, admission closes, the current child has three seconds
to settle, then only that child is terminated/reaped (three-second kill fallback).
The model server is never stopped by the GUI. An orphaned child detects parent
death and exits. On restart, unresolved accepted/running records become
`interrupted / outcome_unknown`; they are never replayed and historical PIDs
are never killed. This is reconciliation, not workflow resume. A disconnected
client, terminated worker or HTTP timeout does not confirm server-side inference
cancellation or complete accounting.

| API v1 resource | Contract |
| --- | --- |
| `GET /api/v1/bootstrap` | Configured projects/profiles, public effective settings, asset digest, capabilities |
| `GET /api/v1/tasks` | Bounded per-record summaries in registered collections |
| `GET /api/v1/tasks/{id}` | Authoritative snapshot, structured failure and projected canonical evidence |
| `POST /api/v1/tasks` | Exactly `project_id`, `profile_id`, `prompt`, `idempotency_key`; 202 new / 200 duplicate |
| `GET /api/v1/tasks/{id}/events?after=N` | Ordered persisted lifecycle sequence, cursor and full snapshot; invalid/stale cursor sets `reset` |
| `GET /api/v1/tasks/{id}/artifacts/{reference}` | Task-scoped projected JSON or explicitly registered bounded text/PNG |

JSON envelopes carry `api_version: 1`; errors have a stable code and safe
message. Unknown versions/routes fail explicitly. The frontend uses replacement
snapshots, so repeated events never append duplicates. One sequential polling
loop backs off to ten seconds and stops after six consecutive failures, exposing
Reconnect. Connection state never substitutes for task state.

Host must equal the bound loopback authority. State changes also require exact
Origin, session cookie, JSON MIME and `X-Alpha-Request: 1`. Duplicate framing/
security headers, transfer encoding, foreign origins and extra request fields
are rejected before admission. No command, endpoint, executable or path override
is accepted. All display text uses DOM text nodes; CSP rejects inline scripts
and embedding. Artifact reads reject symlinks in every path component and
nonregular files, and cap reads at 2 MiB. Result/trajectory sets are capped at
128 records and 128 turns per trajectory; oversized/unknown evidence is marked
unavailable rather than publishing partial accounting as a complete total.

The composer caps input at 4,000 characters and one input per task. It reuses
the validated profile's limits: one turn, 128 output tokens, concurrency one,
60-second request timeout and zero retries by default. Profile ceilings from
the preceding phase remain unchanged. There is no unified-memory sandbox or
global server concurrency enforcement.

Usage comes from canonical generation responses. Missing counters remain null.
Task wall time is the service lifecycle duration; request service time is not
TTFT. Model quality is not inferred from completion or text-only reward values.
Comparison highlights differing recorded inputs/settings/models; it never calls
the model or invents an authoritative evaluation score. No formal Diana
measurement is available in this local inference recipe.

## References inspected

Checked 2026-10-29, with upstream heads recorded before implementation:

- Pi `f14813e96510a7cf7562a120e809c6a134af073d`: [RPC](https://github.com/earendil-works/pi/blob/f14813e96510a7cf7562a120e809c6a134af073d/packages/coding-agent/docs/rpc.md)
  separates commands, acknowledgements and lifecycle events; acceptance is not
  settled completion. Its [SDK](https://github.com/earendil-works/pi/blob/f14813e96510a7cf7562a120e809c6a134af073d/packages/coding-agent/docs/sdk.md)
  reinforces authoritative completed messages. Here, submission acknowledgements
  and task snapshots are distinct; Apollo retains its own runner.
- DeepSeek Harness `f3803c96974ad4a94195fb97e5c637e9c2a3afe3`:
  [architecture](https://github.com/deepseek-ai/deepseek-harness/blob/f3803c96974ad4a94195fb97e5c637e9c2a3afe3/docs/architecture.md)
  distinguishes durable session facts from transient agent activity. This
  workbench persists lifecycle facts and displays only recorded execution evidence.
  Its [desktop overview](https://github.com/deepseek-ai/deepseek-harness/blob/f3803c96974ad4a94195fb97e5c637e9c2a3afe3/apps/desktop/README.md)
  motivates keeping web presentation independent of a future native carrier.

No upstream code, assets, agent loop or plugin ecosystem was copied.

## Validation and installed distribution

```bash
python scripts/check_dev.py
python -m pytest -q tests/integration/task_service
# Set this to the independent Core checkout's GUI source directory.
cd "$ALPHA_CORE_GUI_SOURCE/frontend"
pnpm install --frozen-lockfile
pnpm run check
pnpm run build
pnpm test
# Explicit live browser acceptance; existing model and workbench must be running.
node live.mjs http://127.0.0.1:8787 "$APOLLO_WORKBENCH_HOME/browser-evidence" real
```

The GUI source and lockfile are owned by `AlphaCore/apps/gui`. Install
`alphaapollo[web]` for the packaged application and use `alpha-workbench`.
The old Python launcher forwards unchanged arguments; existing
`node frontend/live.mjs ...` calls use the [compatibility driver](../../../frontend/README.md).

Frontend development uses Node 24, pnpm 11.25.0 and separately locked Playwright/
Prettier. Tests launch installed Chrome in an isolated profile. Browser fixture
tests need neither Python nor a model server. The source is browser-native
JavaScript; build checks validate syntax, DOM references, safe rendering
primitives and asset identity. There is no TypeScript/transpilation step.
Production assets are explicitly packaged with setuptools; installing Apollo
never invokes Node.

```bash
python scripts/check_wheel.py --web --live \
  --core-wheel "$CORE_WHEEL" --cli-wheel "$CLI_WHEEL" --gui-wheel "$GUI_WHEEL" \
  --artifact-path "$APOLLO_MODEL" --server-manifest "$APOLLO_MANIFEST"
```

Use the three wheel artifacts and SHA256 values from the validated combination
manifest. This prints a disposable directory outside all checkouts, records the wheel
checksum, checks fake and real CLI workflows, starts/authenticates the installed
workbench, verifies packaged assets/origins, and tests a separate base-only
environment without OpenAI/training dependencies. Optional `--constraints`
reuses the previous environment's frozen dependency record.

For installed **GUI** acceptance, copy the registry into that disposable
directory, point `recipe` at its copied `workflow.yaml`, and use its copied
server manifest. Start with its `venv/bin/python -I -m alphaapollo.workbench`
from outside every checkout, using a fresh state directory and port. Run
`node frontend/live.mjs http://127.0.0.1:PORT EVIDENCE_DIR wheel` against that URL.
This submits through real browser controls; a direct server probe or the CLI
wheel test alone does not establish GUI acceptance.

Fixture tests, endpoint probes, real browser runs and installed-wheel browser
runs are reported separately. Raw task files, machine provenance, logs and
screenshots stay outside Git. The broad CPU/Learning/Robotics/Bio suites remain
separate and their requirements are unchanged.

## Measured acceptance on this Mac mini

Tasks **12–18 are complete for the documented single-user local scope**.
Final application code was measured at clean
`df07ba84ccf3d4dadc04c0ac4079ad6929f6ef87`; subsequent changes only add
artifact tests and this summary. Earlier `ce7e2211` measurements are retained
but superseded for the changed UI. The final asset SHA-256 is
`66af1ff466912f646e6fbbb8dc2334eb6abf7b60c28207de49b07eb2d4a11433`.

Actual machine: Apple M4 Mac mini, 16 GiB, native arm64, macOS 26.5.2;
Python 3.14.6, Node 24.22.1, pnpm 11.25.0, Playwright 1.64.1. The existing
Qwen2.5-0.5B-Instruct Q4_K_M artifact and llama.cpp b11960 / `8642541b2`
were reused. Startup logs confirm Apple M4 Metal and 25/25 layers offloaded;
the device caption labels this as a startup-log observation. Initial process
to readiness was 0.843 s; controlled recovery was 0.429 s, with filesystem
cache uncontrolled. Canonical model identity still distinguishes declared,
locally verified and server-reported fields, with no weight attestation.

| Check | Observed result |
| --- | --- |
| Fast suite | 306 tests plus lint/format/CLI/resources/fake workflow and dependency checks; 18.85 s |
| Focused backend/API coverage | 51 tests: origins/headers, invalid input, busy/idempotency, lifecycle, persistence errors, artifact bounds/privacy and missing evidence |
| Independent browser fixture tests | 5 passed, 9.4 s: safe rendering, comparison, stale selection, reload/close/disconnect, input preservation, narrow layout and PNG display |
| Real browser Run | Three final tasks completed through production Apollo; reload while running and close/reopen retained the same ID |
| Failure and recovery | Task-owned model stopped deliberately; visible `transport` failure with unavailable usage; same model restarted and final three real tasks succeeded |
| Restart/history | Prior completed tasks remained readable; an explicitly labeled unresolved-worker fixture became interrupted without replay |
| Base isolation / installed GUI | Fresh base install imports/CLI without OpenAI or training packages; clean `[web]` wheel served assets/API outside all checkouts and completed real browser inference |
| Visual inspection | Actual Chrome screenshots inspected at 1440×1000 and 390×844 for history, running/completed/error, provenance/artifacts and comparison; keyboard focus and overflow checked |

Final real browser evidence:

| Task ID | Input / actual output | Prompt / output tokens | Task wall time |
| --- | --- | --- | --- |
| `a2ee058d7dbd4ed68c8a35aa02ed3112` | Count 1–70 → 1–46, `length`, visibly truncated | 44 / 128 | 1.677 s |
| `0be1233c458d4c85be5e7cee7d61a617` | 17 + 25 → `42` | 45 / 3 | 0.677 s |
| `a68592c94f5b4e0c96eca7ce74c333ba` | Extract color → ` amber` (leading space preserved) | 46 / 2 | 0.716 s |
| `e7d0d64ff1d3492698564739bff077ae` | Installed-wheel GUI: 6 + 7 → `13` | 43 / 3 | 0.723 s |

These are execution checks, not a performance benchmark or formal quality
evaluation. The tiny model had one intentionally exposed output-budget
truncation and a whitespace formatting difference. The controlled outage task
`34641e459f3f44488818d3ebe3c458fd` failed with an actionable unreachable-server
message; no model output or zero-valued usage was invented. Initial browser
automation also exposed a test-script race reading a previous task ID; it was
fixed to use the submission acknowledgement, and the full acceptance was rerun.
No unresolved transport or runner failures remain in the final real runs.

Wheel: `alphaapollo-3.1.0.dev0-py3-none-any.whl`, SHA-256
`a132b01af8c4753955233e6c859a4fe1712fc57ffdc2589e26ceaf00240a03ba`.
The wheel manifest records clean source `df07ba84`; the worker's
`local-run.json` records `editable=false`, the isolated interpreter and
`site-packages/alphaapollo/__init__.py`. Git revision is unavailable inside
the installed wheel and remains null; the build manifest provides the source
link instead of manufacturing a runtime checkout identity.

Raw evidence remains outside Git in the existing model cache under
`evidence/workbench-20261029/`: `validation-summary.json`, `tasks/`,
`browser-release/`, `browser-failure/`, `browser-wheel/`, `inspection/`,
`wheel-validation/`, fast logs, immutable startup manifests and server logs.
The original disposable wheel environment location is recorded in
`wheel-service-pid.json`; essential wheel/run reports were copied into the
cache for retention. Earlier `browser-initial/`, `browser-candidate/` and
`browser-final/` evidence is explicitly superseded by `browser-release/`.

All task-owned workbench/model processes were stopped after validation;
`services-stopped.json` confirms exit and closed ports 8787, 8790 and 8080.
Unrelated services and user browser tabs were preserved. The Chrome extension
could not open loopback, so actual-browser validation used isolated Chrome
profiles through Playwright. No browser mocks were used for the real runs.
Full CPU, alternate-Python, Learning, Robotics, Bio and sibling integration
suites were not run; this phase does not claim those compatibilities.

## Next bounded phase

The user-defined next bundle is [native streaming and read-only tools](workbench-streaming-tools.md)
(tasks 19 / 24A). Its acceptance report supersedes the earlier suggested task
numbering. Diana measurement and Hebe promotion remain separate future work.

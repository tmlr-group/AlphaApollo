# Daily local workbench acceptance

Bundle 6 starts from `codex/mac-context-memory` at
`4418a69c9e3e8b3098c15f7cef78e44f3e330ebe`. That branch is pushed but its
Draft PR could not be created with the available connector credentials.
Target that branch and retarget only after the predecessor chain is merged.
Main remains `b7d7644a`; no predecessor branch is modified. Related: #626,
proposed architecture RFC #627, and implementation PRs #629–#632.
Repository searches for `workbench` and `head:codex/mac-context-memory` returned
access errors; this is unavailable search coverage, not proof of no overlap.

## Acceptance audit and experiment plan

| Task | Verified predecessor capability | Gap to exercise on this candidate |
| --- | --- | --- |
| 19 | Real native streamed text/tools, ordered reconnect | Final browser streaming/reload and scrolling |
| 20 | Client Stop, partial evidence; owned child cleanup fixtures | Real Stop then another task |
| 21 | Durable status reconciliation, preserved history | Task-owned service restart |
| 22 | Explicit saved-read resume, uncertain effects blocked | Real resume after restart; no write replay claim |
| 23 | Persistent conversations, branches, explicit Apply | Final source/wheel conversation and draft usability |
| 24 | Real direct reads and calculation; strict workspace policy | Search/read chain, filtered CSV, live approved edit/test and denial remain unverified |
| 25 | Measured compaction and explicit scoped project notes | Final source/wheel context and note journey |

Use the existing Qwen2.5-0.5B-Instruct Q4_K_M and llama.cpp b11960, Metal on
the M4 Mac mini, one Apollo worker, temperature 0, top-p 1, 256 output tokens,
four turns, three tools, 60-second requests, no retries, 180-second task limit.
Keep the pre-existing loopback model server running. Start and stop only owned
GUI services. No weights, backend or dependency upgrade is required.

Before inference, run the established fast suite and Chrome fixture tests.
Use fresh public fixtures and record every attempt. Limit each scenario to
three attempts and all live work to 45 minutes. Run short capability trials,
source context and restart/resume journeys, then a bounded 15-minute mixed-use
session and clean-wheel browser read/tool, edit/test and conversation checks.
Any unsupported model gate remains partial; deterministic checks cannot replace it.

## Interaction changes

Keyboard history and conversation controls survive unchanged polling snapshots.
Skip navigation no longer becomes a task lookup. Enter inserts a newline;
Command/Control+Enter submits. Prompt, context and project-note drafts survive
reload. Late acknowledgements and artifact responses cannot undo newer navigation.
Closing an artifact restores its invoking control when it still exists.

The answer/activity pane follows new output while at its bottom. Scrolling up
preserves the reading position and exposes **Jump to latest output**. Token
updates never focus controls or populate an ARIA live transcript. Completed
answers support headings, fenced code, inline code and bold text; HTML, images
and URLs remain inert text. This is a small Markdown subset, not a general
Markdown engine. Tool cards link to canonical execution evidence when available.
Context summaries use readable text; exact source identities remain expandable.
Service connection status does not establish model readiness: execution uses
the existing profile diagnostics and records backend errors independently of prose.

## Reproduction

Reuse the environment and startup commands in [the context guide](mac-context-memory.md)
and [local profile guide](mac-local-profiles.md). Supply paths outside Git:

```bash
python -m pip install --no-deps --no-build-isolation -e '.[web]'
python scripts/check_dev.py
pnpm --dir frontend install --offline --frozen-lockfile
pnpm --dir frontend run check
pnpm --dir frontend test
python examples/local_inference/prepare_workspace.py "$READ_FIXTURE"
python examples/local_inference/prepare_workspace.py --filtered-csv "$FILTERED_FIXTURE"
python examples/local_inference/prepare_edit_workspace.py "$EDIT_FIXTURE"
python -I -m alphaapollo.workbench --registry "$REGISTRY" --state "$STATE" --port 8791
node frontend/live.mjs http://127.0.0.1:8791 "$EVIDENCE" daily "$PLAN"
python scripts/check_wheel.py --web --live --constraints "$CONSTRAINTS" \
  --artifact-path "$MODEL" --server-manifest "$SERVER_MANIFEST"
```

The existing `live.mjs` driver accepts a `daily` plan with `steps` (at most 20)
and optional `duration_s` (at most 1,200). Each step names `scenario`,
`profile_id`, and the user `prompt`; independent expectations use `expected`,
`path`, and `tools`. Optional `decision: allow|deny`, `stop: true` and
`reload: true` exercise the real UI. Questions never contain generated secret
fixture answers. The driver only clicks UI controls; the actual model selects
tool calls. Plan decisions are explicit user approval policies for synthetic
fixtures, not fabricated tool requests. A failed verdict exits nonzero and
retains all evidence. Long sessions periodically reload unsent drafts between
scheduled tasks, rather than dispatching unbounded inference.

The filtered fixture records a separate `filtered_calculation` oracle in
`acceptance.json`; its prompt never contains the generated values. For a
conversation-driven filtered calculation, use the existing `context` driver with
`csv.header: "sample,group,value"`, `csv.first_value`, `csv.sum` and `csv.prompt`.
An optional `csv.extract_prompt` asks a no-tool follow-up to identify selected rows
before the final actual calculator request. These remain distinct user turns.
`search: {path, expected}` exercises an explicit search question followed by a
read question, requiring a real matching search and relevant file read, not just
a plausible final answer.

Use the existing `context`, `resume-pause`, `resume-finish`, and
`conversations` modes for their named journeys. Stop the owned foreground GUI
with Ctrl-C, preserve state, and restart with the same registry for recovery.
Never terminate an unrelated model server. Wheel journeys must launch the wheel
interpreter with `-I` outside every checkout and use copied standalone recipes.

## Validation results

The application candidate after the live-discovered hash-event fix is
`af994f92ffdc27a048a56ce817b8db50ca4bf31d`. Earlier trial `trials-1` used
`1c396347` and is retained as superseded GUI evidence. Its genuine model
failures still count; no successful application acceptance is inferred from it.

Actual machine: native arm64 Apple M4 Mac mini, 16 GiB, macOS 26.5.2 (25F84),
Python 3.14.6. Same official `Qwen/Qwen2.5-0.5B-Instruct-GGUF` artifact,
revision `9217f5db79a29953eb74d5343926648285ec7e67`, SHA-256
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`,
served as `qwen2.5-0.5b-instruct`, Q4_K_M. llama.cpp b11960 (`8642541b2`)
reports four server slots and 2,048 context tokens per slot; the retained startup
manifest records Metal and 25/25 layers offloaded. Client concurrency is one;
this does not measure or control every process using the server.

The source fast command passed 436 tests in 34.69 seconds overall (pytest
33.49 seconds). Nineteen actual Chrome fixture tests passed in 25.2 seconds.
Formatting, asset validation, `pip check` and `git diff --check` passed.
API version remains 1; no Python API, schema, dependency or submodule pin changed.

Source context acceptance completed in 17.80 seconds: genuine read of
`ASTER-165FDED8`, exact-token compaction, selected note `BEACON-033A9AB9`,
exclusion, removal and a fresh request without the removed note. Source recovery
completed in 8.76 seconds: actual saved read of `ASTER-A2740C0F`, browser reload,
owned service restart, explicit single-answer Resume with no tool replay, then
retained completion after a second restart.

### Observed failures, including superseded attempts

| Evidence | Actual outcome | Classification |
| --- | --- | --- |
| `trials-1` S1 | Executed grep, answered without reading or giving the token | Model capability |
| `trials-1` S4 | Multiple native calls rejected before execution; accepted task completed but a stale hash event hid it | Model protocol failure and fixed GUI race |
| `trials-2` S1 | Invented `/notes` path rejected; no search executed | Model argument failure; correct policy rejection |
| `trials-2` S3/S4 | Only README read; falsely claimed test success, no proposal/edit/test/denial | Model capability; fixture hashes unchanged |
| `trials-2` read recovery | Genuine read and correct token/path | Read passed; cannot imply a preceding denial |
| `csv-1` | Read keep values 137/50 and drop values 999/888; actually calculated 1+137=138 instead of187 | Model operand selection, not calculator error |

The first pixel-anchor fixture assertion was too strict about fractional layout
coordinates (0.25-pixel rounding). It now requires less than one pixel of drift
and passes after growing the duplicated live answer by twenty lines. Initial
laptop screenshots captured immediately after viewport resize showed compositor
duplication; stable fresh-context viewport captures are the visual review evidence.

### Guarantees and limits

The real runtime still validates complete tool arguments before execution.
Read paths, canonical roots, symlinks, file hashes, sizes, test argv and output
bounds remain enforced. Approval is bound to exact arguments/revisions; a denial
cannot write or spawn. Those side-effect guarantees are verified with controlled
executors and actual disposable subprocesses. They are separate from whether
this tiny model can request a valid edit/test sequence.

Scoped editing currently permits only the registered numeric JSON setting;
arbitrary executable-code edits remain unsupported. Native macOS execution is
not a general security sandbox. Stop confirms only recorded client/owned-process
cleanup; backend generation termination may be unknown. Saved-read Resume is
explicit, rejects drift and tools, and never claims recovery of arbitrary
uncertain effects. Confirmed writes are retained without replay and uncertain
writes remain blocked in deterministic restart tests.

Memory entries are opt-in user-approved claims, not tool authority. Exclusion
prevents fresh retrieval but cannot erase facts already quoted in historical
messages. Missing usage remains unknown; preflight counts remain separate from
actual response accounting. These developer journeys are not Diana evaluations
or a general model-quality benchmark.

The full CPU, Learning, Robotics and Bio suites remain separate from this GUI pass.
No remote-machine work (tasks 26–30), new execution engine or ownership migration
is included.

[Pi](https://github.com/earendil-works/pi) and
[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) were inspected
as interaction references on 2026-10-30. No upstream source was copied, and Apollo's
existing execution engine, ownership and required notices remain unchanged.

# Daily local workbench acceptance

> Current refactor setup: this guide retains earlier measurements and command
> records. Use the approved private wheels and profiles in [INSTALL.md](../../INSTALL.md)
> for the current version. The installer now requires `--alpha-wheelhouse
> "$ALPHA_WHEELHOUSE"` (or explicit `--alpha-wheel` inputs). Frontend commands
> target `"$ALPHA_CORE_GUI_SOURCE/frontend"`, where `ALPHA_CORE_GUI_SOURCE` is the
> reviewed `AlphaCore/apps/gui` checkout; see [frontend ownership](../../frontend/README.md).
> Every current `check_wheel.py` invocation requires `--core-wheel "$CORE_WHEEL"
> --cli-wheel "$CLI_WHEEL"`; `--web` also requires `--gui-wheel "$GUI_WHEEL"`.
> Historical command tables below are preserved as evidence, not current
> installation instructions.

**Partial bundle:** supported streaming, Stop, recovery, conversations and bounded
context paths pass. Task 24's search/read chain, filtered aggregate, approved
edit/test and actual denial gates remain incomplete with this 0.5B model.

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

The final application candidate is `748bcfcf2cf09e352eb7265970cbd42a50882adb`,
with browser asset SHA-256
`5072321162a5d739c9bedaaefa0f9fd1e15899a938f21e968733a09df84c4e76`.
Later commits change the acceptance driver, fixtures and documentation only.
Earlier trial `trials-1` used `1c396347`; `trials-2`, `csv-1`, source context,
source recovery and the initial mixed session used `af994f92`. They remain
superseded GUI evidence; their genuine model failures still count.

Actual machine: native arm64 Apple M4 Mac mini, 16 GiB, macOS 26.5.2 (25F84),
Python 3.14.6. Same official `Qwen/Qwen2.5-0.5B-Instruct-GGUF` artifact,
revision `9217f5db79a29953eb74d5343926648285ec7e67`, SHA-256
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`,
served as `qwen2.5-0.5b-instruct`, Q4_K_M. llama.cpp b11960 (`8642541b2`)
reports four server slots and 2,048 context tokens per slot; the retained startup
manifest records Metal and 25/25 layers offloaded. Client concurrency is one;
this does not measure or control every process using the server.

The final application fast command passed 437 tests in 35.44 seconds overall
(pytest 34.09 seconds). Twenty-one actual Chrome fixture tests passed in 25.9
seconds; the final screenshot-only fixture refinement also passed separately.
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
| Initial 15-minute mixed session | 9 completions, 1 stopped partial request; correct 3973 and 17 calculations and two exact-token reads | System checks passed; answer-quality caveats below |
| `final-mixed-15min` | First calculation passed, Stop preserved an interrupted tool request; driver incorrectly expected its call ID in canonical `[]` | Fixed acceptance-driver assertion; no fabricated canonical completion |

The initial mixed session lasted 901.74 seconds and recorded six actual tool
executions, three policy rejections, 18 finalized model responses and one partial
request. Known usage was 13,274 prompt / 471 completion tokens; partial-request
usage was unavailable. Both requested 150-word explanations were one sentence.
Both missing-file prompts generated a read of `actual_error.txt`, then misleadingly
described the requested `missing.txt`. The traversal rejection was accurately
reported. Stop interrupted a streamed `ls` request despite a no-tools instruction;
no tool executed and backend termination remained unknown.

The tool-card endpoint can be available while its canonical trajectory is still
empty. Partial stream evidence remains in the progress record; opening the
canonical artifact must not invent a completed response or tool execution.

The final `final-mixed-15min-2` session passed in **901.697 seconds** on clean
driver candidate `d89f316e`, with the same final application bytes as `748bcfcf`.
Ten tasks settled: nine completions and one stopped task, six actual tools
(four calculations, two reads), and four policy rejections. Two reloads retained
the same tasks, keyboard submission/tool expansion/artifact inspection worked,
and unsent drafts survived repeated reloads between scheduled tasks. Browser
console and network errors were empty. Correct answers included `3973`, `17`
and `ASTER-0BBD6396` with `notes/aster.txt`.

There were 18 canonical model responses plus one finalized `ls` response retained
only in stopped-task progress. Its nonexistent path was rejected; the next response
streamed `I'm sorry, but I` before Stop. Known usage was 13,957 prompt / 499
completion tokens; the interrupted request's usage remains unavailable. The same
wrong-filename and short-explanation quality failures recurred. This session
establishes repeated browser/runtime operation, not perfect instruction following.
No completed response was truncated. The owned GUI service exited normally.

The first pixel-anchor fixture assertion was too strict about fractional layout
coordinates (0.25-pixel rounding). It now requires less than one pixel of drift
and passes after growing the duplicated live answer by twenty lines. Initial
laptop screenshots captured immediately after viewport resize showed compositor
duplication; stable fresh-context viewport captures are the visual review evidence.
One private screenshot command selected the `.conversations` directory rather
than a task ID and failed before inspecting a task; the corrected capture used
the recorded task ID. It issued no inference.

### Clean installed GUI

The wheel `alphaapollo-3.1.0.dev0-py3-none-any.whl` has SHA-256
`287934d384d3aa8ebb1a0c17c3c5c88817a81c7a52620b2ac9af86094c46589c`.
It was built from clean `748bcfcf`; the installed web assets match the final
checkout byte-for-byte. Every GUI launch used the disposable interpreter with
`-I`, outside all source checkouts, with copied standalone recipes/fixtures.
All 18 wheel run-identity records report `editable=false` and resolve Apollo
and the workbench to that environment's `site-packages`. Runtime Git revision
and dirty state remain unknown for the wheel; the build manifest supplies source
provenance, separate from the driver's checkout identity. The base-only
installation passed CLI/import checks without OpenAI, Torch or Node runtime
dependencies. The existing setuptools license-table deprecation warning remains
unrelated to this change.

| Wheel journey | Result and actual evidence |
| --- | --- |
| Read, compaction and memory, 5 tasks | Passed, 18.12 s; `ASTER-2D9707B1` retained, input 331 → 263 at stress budget 576; selected `BEACON-33181F76`, then exclusion/removal verified |
| Conversations/branches, 4 tasks | Passed, 16.10 s; root/branch retained `ASTER-7D2A945A`; independent fixture returned `ASTER-8C92FDF5`; exact parent-history prefixes and restart without dispatch verified |
| Restart/resume, saved read + 1 answer | Passed, 8.71 s; `ASTER-8793FC23`, no repeated read, completion retained across another restart |
| Edit/test and denial | Failed; both read README then falsely claimed test success. No proposal, approval, denial, edit or test occurred; every fixture hash stayed unchanged. Separate allowed read passed |
| Search then read, 2 tasks | Failed; actual grep found `ASTER-D1E9473B`, but subsequent read used the entire `path:line:matched text` as a filename and was rejected |
| Filtered CSV, 2 tasks | Failed; actual read returned keep values 859/26 and distractors 999/888. No-tool extraction emitted literal `<tool_call>` text, so the calculator step was not dispatched |

Times include browser/service overhead, not model-only latency. The private daily
orchestration wrapper returns after preserving the report even on browser failure;
its return code is not the acceptance verdict. The actual browser driver returned
nonzero for all three failed wheel capability journeys.

### Final requirements-to-evidence matrix

| Task / scenario | Status | Scope of evidence |
| --- | --- | --- |
| 19, streaming | Complete for the selected backend | Real native stream, partial text/tools, source and wheel; ordered/reconnect fault fixtures |
| 20 / S5, Stop | Complete for supported client scope | Final real partial-text Stop and subsequent successful task; actual owned slow-child cancellation/cleanup in deterministic tests |
| 21, service restart | Complete for supported scope | Final wheel owned-service restart, durable task/conversation history, no automatic dispatch |
| 22 / S7, resume | Complete for saved-read boundary | Real wheel explicit resume without repeated read; confirmed-write and uncertain-effect replay protection are deterministic fixtures |
| 23 / S8, conversations | Complete for supported modes | Final wheel branch/follow-up/history isolation; queue/Apply and Stop/new-attempt steering fixtures |
| 24 / S1 | Partial | Three search/read attempts failed across candidates; genuine direct read/citation repeatedly passes |
| 24 / S2 | Partial | Two filtered-CSV attempts failed; first wrong operands, second unusable extraction; earlier unfiltered CSV success is not substituted |
| 24 / S3 | Partial | Two submitted edit/test attempts failed, including clean wheel; no actual edit/test success |
| 24 / S4 | Partial | Three submitted denial attempts never reached an approval proposal; allowed reads pass, denial/unchanged-files guarantee is fixture-verified only |
| S6, disconnect/reload | Complete for local browser scope | Final mixed session reloads same task; controlled disconnect/order races; no remote-machine claim |
| 25 / S9, context/memory | Complete for tested bounded profile | Final wheel compaction, exact evidence retention, opt-in note inclusion/exclusion/removal; branch/project isolation tests |
| S10, errors | Engineering checks pass; model quality partial | Real missing-path/traversal rejection; unavailable model, malformed arguments, oversized output and failed-test cases use controlled fixtures |

Across all candidates, **55 tasks** (50 completed, five stopped) and every failed
attempt were preserved. There were 90 unique finalized model responses: 87
canonical turns, two committed saved reads and one progress-only response. Three
interrupted requests have unknown usage. Known usage totals 60,827 prompt / 2,415
completion tokens, with request-ID deduplication of mirrored progress records.
Thirty tools actually executed: 18 reads, ten calculations, two greps. No completed
canonical response was truncated. Five explanations ignored the requested length;
four missing-file answers attributed the wrong file's error to the requested file.

First owned GUI start through last stop was **2,415.75 s (40.26 min)**, including
development gaps; summed owned-service windows were **2,027.86 s (33.80 min)**.
Both are below the 45-minute live budget. All **19 owned GUI service instances**
exited and their PIDs were absent on final inspection. The pre-existing loopback
model server remains healthy and was not stopped. No new model was downloaded.

### Evidence and handoff

Local evidence is under `$HOME/Library/Caches/alphaapollo-local/evidence/daily-workbench-20261030/`.
`aggregate.json`, `process-checks.json`, `final-assets.json`, per-run `candidate.json`,
`origin.json`, `installed-wheel.json`, `plan.json`, service receipts and browser
reports bind each attempt to its package/configuration and actual output. Original
`tasks/<id>/run/trajectories.jsonl`, progress, checkpoints, operations and context
records remain authoritative; a browser `passed` flag alone does not certify
answer quality. Private orchestration scripts and exact invoked commands are
retained alongside the logs for machine-local reproduction.

Actual final screenshots include `final-visual-correct-task/{1440,1024}-tool.png`,
the final mixed session's running/comparison captures, and wheel context and
conversation desktop/laptop captures. `controlled-browser-final/` contains clearly
separate permission, denial, failed-test and recovery fixtures. No manual human
browser test is claimed: these are actual Chrome automation plus image inspection.

Before declaring the fourth group complete, establish the missing task 24 model
gates without weakening policy or treating prose as a tool request. The current
model repeatedly stops after a read, chooses invalid paths/operands, or claims
effects that never occurred. A different/larger model requires an explicit user
choice; this bundle does not change the approved model. Keep tasks 26–30 separate.

Delivery branch: `codex/mac-daily-workbench`, pushed successfully over SSH.
Exactly one Draft PR creation attempt targeted `codex/mac-context-memory` and
returned GitHub API **404 Not Found**. The exact-head overlap search returned
422 repository-access failure. No PR was created. The alternate signed-in browser
route was unavailable because the Mac was locked. `draft-pr.md` in the local
evidence directory contains the completed repository-template body. After restoring
connector repository access or unlocking the signed-in browser, create one Draft
PR against the predecessor branch; do not merge either branch or close #626.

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

For explicitly approved Python programs in disposable containers, see
[Python execution in chat](approved-python-chat.md). This is a separate opt-in
capability and does not broaden the scoped-edit profile's filesystem access.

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

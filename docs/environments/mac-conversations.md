# Persistent local conversations (bundle 4 / task 23)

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

This implementation stacks on `codex/mac-recovery-resume` at
`9ea7827d8fa6f89004108b5f1d74feac6b963bf3`. Its branch is pushed, but Draft PR
creation was blocked by GitHub access. Target that branch and retarget to main
after the dependency merges; do not rewrite it. Related work: architecture
[#626](https://github.com/tmlr-group/AlphaApollo/issues/626), proposed
[#627](https://github.com/tmlr-group/AlphaApollo/pull/627), and the
streaming predecessor [#632](https://github.com/tmlr-group/AlphaApollo/pull/632).

## Acceptance audit and scope

The predecessor supplies real local streaming/read tools, canonical trajectories,
single-worker admission, explicit Stop, operation receipts, restart reconciliation,
first-read Resume, and installed-wheel validation. This phase adds conversation
indexes, exact committed-history follow-ups, branches, held input and browser drafts.
The predecessor's live model edit/test acceptance remains partial; this phase
supports the registered single-solver read-only profile and makes no write-agent claim.

| Task 23 requirement | Status and evidence |
| --- | --- |
| A: real read and follow-up | Complete: real Qwen read, independently checked fixture token, exact canonical history comparison |
| B: isolated conversations | Complete: two different real fixture facts and workspaces; independent histories, no copied tool/approval state |
| C: branch and distinct continuations | Complete: parent and branch answer from the same committed boundary, fixed digest and independent heads |
| D: input during a slow run | Complete with controlled subprocess: actual service/browser holds input and disables Apply until settlement |
| E: steering | Complete with controlled subprocess: visible Stop request, explicit new attempt, original goal plus instruction; no live-model cancellation claim |
| F: refresh, draft and pending input | Complete: actual-browser refresh plus delayed-acknowledgement and keyboard fixtures |
| G: restart | Complete: actual service restart retains pending input and prior history without dispatch |
| H: installed GUI | Complete: real read/follow-up/branch repeated from wheel site-packages outside checkouts |

## Data and execution contracts

Version-1 conversation records in `.conversations/` index existing task IDs and
pending user input. They do not store a competing assistant transcript. Canonical
`trajectories.jsonl` remains the authority: follow-up context is the last completed
request's exact messages plus its final assistant response. A separate trusted
RunControl history hook appends the newly initialized user input and preserves the
current system policy and tool grants. The existing one-answer/no-tools saved-read
Resume contract remains unchanged for standalone tasks.

Each task retains its execution/attempt identity, operation IDs and usage. Canonical
metadata records conversation/message identity, parent task, chosen input mode,
source artifact digest and branch ancestry through the conversation index. Existing
task and trajectory schema versions/digest semantics are unchanged.

Branches select a completed, nontruncated answer and freeze its history prefix and
digest. New messages have independent heads. No live process, pending approval or
operation receipt is copied. Branches share the selected registered workspace;
they are neither Git branches nor filesystem snapshots. Application content,
interpreter/package origin, profile/model and workspace manifest are revalidated
before dispatch and again in the worker. Changed identity refuses reuse and asks
for a new conversation. This is conservative across application upgrades.

## Input modes and limits

- **Independent task:** existing standalone execution.
- **Conversation input:** persist a follow-up, then click **Apply pending input**
  after the active worker settles. One not-yet-applied input per conversation.
- **Answer from history:** explicitly request one fresh answer with no additional
  tools. Apollo omits tool schemas and rejects native or legacy tool actions; a
  natural-language instruction alone is not enforcement. Ordinary follow-up
  retains its current read-only tools.
- **Steer:** persist the instruction and request Stop for this conversation's active
  task. After confirmed settlement, explicitly Apply a new attempt. Its prompt
  retains the original goal and adds the new instruction; it uses the last completed
  conversation context. It cannot alter an already executing model request.

Pending input can be removed before application. Durable task ancestry is written
before spawning and resolves lost acknowledgements without duplicate dispatch.
Restart does not send pending input automatically. Failed/unknown outcomes and
operation receipts hold reuse for reconciliation. Task-level retry controls are
disabled for conversation tasks so a context-dependent prompt cannot silently
become an independent task.

Limits: one worker per state directory; one pending input and 32 input records per
conversation; existing 4,000-character prompt limit; initial history plus new input
is bounded to 16 messages and 6,000 serialized UTF-8 bytes per attempt. Later ordinary
tool turns may add messages. This is an input/storage bound,
not a token estimate. Existing backend context/output/time limits still apply.
No automatic trimming, summarization or cross-conversation memory is introduced.
Steering checks the combined goal/instruction and retained completed history before
persisting input or requesting Stop, including serialized UTF-8 size. Apply and
the worker recheck the relevant identity and bounds.
An HTTP disconnect or client Stop does not prove server-side inference terminated.

Drafts and selected conversation are saved in browser local storage for this
loopback origin. Pending inputs/history live in the service state directory.
Delayed acknowledgements do not switch conversation or erase a newer draft.
Changing host/port changes browser-origin draft storage. No historical message
editing is offered.

## Reproduction

Reuse the environment, model and serving manifest from
[the recovery guide](mac-recovery-resume.md#reproduction). Register the existing
`examples/local_inference/conversation.yaml` profile with a freshly generated
public fixture manifest. Create a conversation with the chosen project/profile,
queue a short read request, Apply, then select a completed answer to branch.
The profile inherits the established backend and limits, with an explicit system
instruction to reuse earlier tool evidence for follow-ups. The original read-only
profile remains unchanged.

```bash
python -m pip install --no-deps --no-build-isolation -e '.[web]'
python scripts/check_dev.py
python -m pytest -q tests/workbench/test_conversations.py \
  tests/reasoning/runtime/test_alphaapollo_agent_runtime.py \
  tests/workflows/test_repeated_run.py
pnpm --dir frontend install --offline --frozen-lockfile
pnpm --dir frontend run check
pnpm --dir frontend test
python -I -m alphaapollo.workbench --registry "$REGISTRY" --state "$STATE" --port 8787
```

Stop only this foreground GUI with Ctrl-C. Reuse the same registry/state to test
restart. Keep the pre-existing model server running. The existing live browser
driver adds `conversations` and `conversations-retained` modes. Its standalone
JSON plan contains `profile_id`, `second_profile_id`, `prompt`, independently
verified `expected`/`second_expected` tokens, and optionally `storage_state` for
the first journey's private `browser-state.json` (contains local session cookies;
keep outside Git). Register two fixture profiles with distinct generated facts.

```bash
node frontend/live.mjs http://127.0.0.1:8787 "$EVIDENCE/browser" conversations "$PLAN"
# Restart the task-owned GUI before this check; set storage_state in the plan.
node frontend/live.mjs http://127.0.0.1:8787 "$EVIDENCE/retained" conversations-retained "$PLAN"
python scripts/check_wheel.py --web --live --constraints "$CONSTRAINTS" \
  --artifact-path "$MODEL" --server-manifest "$SERVER_MANIFEST"
```

Repeat the browser modes using the wheel interpreter, copied standalone recipes,
and a working directory outside all checkouts. Model/API-only probes are readiness
checks; deterministic providers and real-model browser runs are reported separately.

## Validation record

Validated on 2026-10-30 HKT. Application candidate:
`584de68594fc7da82e6579092846622eec7d9be3`, clean at both final real journeys and
wheel build. The following documentation-only commit does not change the measured
application. Native arm64 Mac mini, Apple M4, 16 GiB, macOS 26.5.2 (25F84),
Python 3.14.6. Existing environment, model and backend were reused.

Model: official `Qwen/Qwen2.5-0.5B-Instruct-GGUF`, revision
`9217f5db79a29953eb74d5343926648285ec7e67`, Q4_K_M artifact
`qwen2.5-0.5b-instruct-q4_k_m.gguf`, SHA256
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
llama.cpp b11960 (`8642541b2`) served `qwen2.5-0.5b-instruct` on loopback;
the preserved startup log reports Metal M4 and 25/25 layers offloaded. The backend
has four slots, 8,192 total context / 2,048 per slot. These observations and local
file verification are not cryptographic loaded-weight attestation.

The conversation recipe uses temperature 0, top-p 1, output 256, at most four
turns, three tool calls, client concurrency one, request timeout 60 seconds,
zero retries, total output budget 1,024 and an attempt deadline of 180 seconds.
Explicit Answer from history reduces execution to one fresh response and zero
tools. One worker is admitted per state directory; this does not control other
clients of the model server.

| Command / check | Actual result |
| --- | --- |
| `python scripts/check_dev.py` | Passed: 420 tests in 33.10 s; whole command 34.21 s, including lint/format/import/resource/dependency checks |
| `python -m pytest -q tests/reasoning/runtime/test_alphaapollo_agent_runtime.py tests/workflows/test_repeated_run.py` | Passed: 171 tests in 0.70 s; shared runtime unchanged by the later admission/UI corrections |
| `pnpm --dir frontend run check` | Passed; asset SHA256 `96554745463e4651b03cba4abedfd1e4983e0e455827be6993190833522e0a52` |
| `pnpm --dir frontend test` | Passed: 13 browser fixture tests in 16.5 s; frontend unchanged afterward |
| Source real browser journey and restart | Four completed tasks, 16.94 s including browser/restart work; no browser/network failures |
| `python scripts/check_wheel.py --web --constraints "$CONSTRAINTS"` | Passed: new wheel environment, offline fake workflow, resources, CLI, GUI smoke, dependency consistency and base-only isolation |
| Copied `check_package.py --recipe workflow.yaml --output live --live --artifact-path "$MODEL" --server-manifest "$SERVER_MANIFEST"` using wheel Python with `-I` | Passed outside checkouts; real answer `5`, 43 prompt / 2 completion / 45 total tokens |
| Installed GUI real browser journey and restart | Four completed tasks, 16.97 s including browser/restart work; no browser/network failures |
| Controlled slow-worker browser journey | Passed: held input, removal, visible `stop_requested`, explicit Apply, exactly two attempts, original goal preserved |
| Fixed desktop/laptop viewport inspection | Passed at 1440×1000 and 1024×768; no horizontal overflow or browser errors, no mutation during inspection |

Full CPU Python 3.10/3.13, training, robotics and external sibling integration suites
were not run; this phase changes the bounded local workbench. Validation above is
local, not a claim about GitHub Actions.

The plan was recorded before live validation: two independent synthetic facts,
one read per conversation, branch and parent follow-ups, refresh with pending input
and draft, restart without dispatch, then the installed GUI. Each candidate/form
had one journey, within the three-attempt limit. All seven real browser journeys
(including superseded candidates) launched 26 completed tasks; their combined GUI
lifetimes were under two minutes. Separate CLI smoke runs were also short; no
45-minute inference budget was approached. These are acceptance timings, not a
performance benchmark or time-to-first-token measurement.

Final source answers were `Branch: ASTER-AFE9B880` and `Parent: ASTER-AFE9B880`;
the second conversation independently read `ASTER-593A7409`. The wheel produced
`Branch: ASTER-1F7FEAFB` and `Parent: ASTER-1F7FEAFB`, while the independent
conversation read `ASTER-895E70B2`. Each initial read was requested by the real
model, authorized, executed on the generated fixture, returned to the model and
shown in the browser. Independent checks compared every follow-up's first request
with the source's exact canonical messages, final assistant message and new user
message. The follow-ups executed no additional tools; both final journeys had no
answer, formatting, truncation or execution failures.

Final wheel: `alphaapollo-3.1.0.dev0-py3-none-any.whl`, SHA256
`a6df90d6e5d477a356ee09ff8bddfaee99a127a3d4d946cd8c33bfae00698a5e`.
Its import report resolves Apollo and the workbench to that disposable environment's
`site-packages`, without editable imports or source-path overrides. Copied recipe
and input fixtures supplied resources not distributed as examples. The browser
driver is development tooling; application Python came from the wheel.

### Preserved failures and limitations

- First candidate `8403ea20`: the model read successfully but answered the follow-up
  with “None of the provided tools can be used to answer the question.” The
  quality gate failed; both tasks completed normally.
- Candidate `1b2ae7f0`: the conversation prompt improved recall, but both follow-ups
  re-read the file despite the instruction not to use tools, and one omitted its
  requested prefix. The independent no-replay gate failed. This motivated the
  explicit one-answer/no-tools mode; ordinary follow-up still permits tools.
- `afc668ab` and `d92c41c2` passed their real journeys but were superseded by UI
  polish and the pre-Stop UTF-8/history admission correction. Final evidence was
  refreshed at `584de685` rather than reusing those measurements.
- The first controlled browser driver tried to click a correctly disabled Apply
  button and timed out. Correcting the fixture expectation produced a passing
  actual-service journey. No model request was involved.
- Some Chrome full-page captures tiled the top viewport after resize. Fixed-size
  viewport recaptures verified the real layout and branch view without dispatch;
  the original captures remain preserved as capture artifacts.
- No live-model steering or guaranteed server-side cancellation is claimed.
  Controlled workers test the advertised Stop/settle/Apply semantics. Unknown
  backend outcomes and missing usage stay unknown.
- Conversations currently require the single-solver read-only profile, fail closed
  on changed application/workspace identity, and reject oversized history. Branches
  share a registered filesystem. There is no automatic trimming, filesystem
  isolation, remote execution or general cross-session memory.

Raw evidence lives outside Git under the local evidence root's
`conversations-20261030/`: final `source-admission/`, `wheel-admission/`,
`controlled-browser-2/` and `wheel-visual/`; earlier attempts are preserved alongside.
Each real task has `request.json`, `task.json`, `run/trajectories.jsonl`, outputs
and local identity. Journey folders include origins, candidate, backend observations,
service lifetimes, browser reports and screenshots. Browser storage files contain
local session cookies and must remain private. All task-owned GUI/fixture services
were stopped. The model server predated this bundle and was left running.

## Bundle 5 handoff

Task 25 should build context-selection and memory policy on canonical referenced
history, preserving source digests, explicit pending input and branch ancestry.
History currently fails closed at its bound; selection must not silently alter the
meaning of saved branches. Shared-workspace revalidation and one-worker admission
remain enforced. No cross-session memory or remote execution is implied.

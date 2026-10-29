# Persistent local conversations (bundle 4 / task 23)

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

| Task 23 requirement | Implementation / evidence plan |
| --- | --- |
| A: real read and follow-up | Genuine tool result in canonical request history; independently generated fixture token |
| B: isolated conversations | Separate identities and registered workspaces; no inherited history/approvals |
| C: branch and distinct continuations | Completed answer boundary, fixed artifact digest and ancestor references |
| D: input during a slow run | Controlled task-owned subprocess; held until explicit Apply after settlement |
| E: steering | Stop followed by explicit new attempt; original goal plus new instruction, no incomplete output |
| F: refresh, draft and pending input | Browser tests and actual-browser journey; stable per-conversation draft and idempotency |
| G: restart | Persisted pending input remains held; startup/GET never dispatch |
| H: installed GUI | Repeat the real read/follow-up/branch journey outside all source checkouts |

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

Validation is recorded after the bounded live journey. Initial plan: two independent
synthetic fixture facts, one real read per conversation, branch and parent follow-ups
from the first answer, refresh with draft/pending input, service restart without
dispatch, then repeat using the installed GUI. At most three attempts per scenario
per candidate and 45 minutes of live inference. Raw logs, fixture tokens, browser
state, screenshots and trajectories stay outside Git.

## Bundle 5 handoff

Task 25 should build context-selection and memory policy on canonical referenced
history, preserving source digests, explicit pending input and branch ancestry.
History currently fails closed at its bound; selection must not silently alter the
meaning of saved branches. Shared-workspace revalidation and one-worker admission
remain enforced. No cross-session memory or remote execution is implied.

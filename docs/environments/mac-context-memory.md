# Bounded conversation context and explicit project notes

Task 25 builds on `codex/mac-conversations` at `adc0cb145113d5e29e45843cad3ac7eaaa5a094e`.
That predecessor is pushed but its Draft PR could not be created with the available
GitHub credentials. This change targets that branch; retarget to main only after
the predecessor chain is merged. Related: #626, RFC #627, #611, #622 and #620.
The RFC remains proposed architecture, not an implementation contract.

## Acceptance audit before implementation

| Capability | Baseline evidence | Work in this bundle |
| --- | --- | --- |
| Local Qwen 0.5B, Metal, streaming, read tools | Prior source and clean-wheel browser records; live server identity rechecked | Reuse unchanged |
| Conversations, branches, explicit Apply, immutable trajectories | Prior four-request source/wheel journeys and focused tests | Extend opt-in context selection |
| Memory ownership/contracts | Existing `MemoryEntry`, scope, provenance and content ID | Explicit bounded project-note index; no vector store |
| Text compaction | No native text compactor; image windowing and external Pi events are different mechanisms | Deterministic extractive context with preserved canonical sources |
| Context accounting | Output budgets existed; history was bounded by bytes/messages | Server input-token preflight on every request |
| GitHub PR search | Connector search returned repository-access errors; SSH branch inspection worked | Search coverage unavailable, not proof of no related work |

## Behavior and limits

Independent tasks and existing conversations retain their defaults. Open a
conversation's **Context and project memory** panel and enable bounded context.
The tested profile reserves 256 output tokens plus a 32-token margin within the
server's 2,048-token per-slot context. A smaller budget is an explicit stress
setting, never a claim of a larger context window. Settings are frozen at Apply;
changing them does not alter an accepted request.

Every request, including requests after tools return, is counted through the
selected loopback server's non-generating
[`/v1/chat/completions/input_tokens` endpoint](https://github.com/ggml-org/llama.cpp/blob/b11960/tools/server/README.md#post-v1chatcompletionsinput_tokens-token-counting).
It uses the server's chat rendering and tokenizer with the actual tool schemas.
This preflight count is separate from actual generation usage and never populates
engine token-ID provenance. Counter failure leaves counts unknown and refuses
generation. The production adapter still verifies model identity and enforces
the existing output, turn, request-timeout and per-worker concurrency limits.

When native history does not fit, the workbench extracts original user inputs,
tool arguments/results/errors and unverified assistant claims. It preserves
explicit branch constraints and selected notes. It removes protocol wrappers,
not source history. A summary must reduce the measured count and fit the budget;
otherwise the task records an actionable admission failure. There is no model
summary call: model-request cost is zero, token usage is unavailable. Raw
trajectories remain unchanged and the report resolves summary source labels to
their task IDs and digests. Incomplete attempts are labeled omitted/unresolved.
Tool outputs retain the existing 1,024-byte limit and canonical artifact references.

Project notes require **Approve and save**, then explicit selection and **Save
context settings**. Notes are user-approved claims, not verified facts or tool
authorization. At most 32 notes per registered project, 600 characters per note,
eight selected notes and 600 characters of branch constraints are allowed.
Distinct projects do not share notes. Branches copy settings at creation and
then change independently. Removing a note prevents future retrieval; an already
accepted snapshot and historical answers can still quote it. If another branch
selects a removed note, it must explicitly exclude that missing selection before
its next Apply. This is exact selection, not semantic retrieval.

Original inputs and each attempt's own turns are reconstructed independently;
earlier injected context prefixes are never recursively re-imported. The summary,
source range, selected notes, budget and per-request admission records are visible
in the panel and the task's `context` artifact, including failed admissions.
Saving/reading settings or notes never dispatches inference. Bounded-context
steering requires explicit Stop followed by a branch from the last completed
answer or a new conversation; the existing
standalone saved-read Resume path remains unchanged.

## Validation plan

Use the existing Qwen2.5-0.5B-Instruct Q4_K_M artifact and llama.cpp b11960 server,
temperature 0, top-p 1, four turns, one client and no retries. Preserve the
pre-existing server. Start only task-owned GUI services on loopback and stop them
after validation. Use synthetic fixtures and no personal files.

Before live runs: focused context/conversation/recovery tests, existing fast
checks and frontend checks. Then actual browser journeys: permitted file read,
two constrained follow-ups with a measured smaller budget triggering compaction,
CSV read/calculation, explicit project-note include/exclude/remove, and standalone
Pause/Resume. Repeat the critical context/note journey against an installed wheel
outside the checkout. Count all attempts, with at most three per scenario and
45 minutes total live inference; deterministic failure fixtures are separate.
Record source/wheel origins, final candidate, assets, model manifest, canonical
requests and screenshots outside Git. Inspect desktop and narrow viewports.

Validation results and exact reproduction commands are added after execution.

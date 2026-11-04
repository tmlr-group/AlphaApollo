# Bounded conversation context and explicit project notes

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

## Reproduction

Reuse the environment, model files, registry format and server startup command in
[the conversation guide](mac-conversations.md#reproduction) and
[the local profile guide](mac-local-profiles.md). Do not reinstall a working
backend. The registered profile is `examples/local_inference/conversation.yaml`;
all paths below are operator-supplied locations outside Git.

```bash
python -m pip install --no-deps --no-build-isolation -e '.[web]'
python scripts/check_dev.py
python -m pytest -q tests/workbench/test_context.py \
  tests/reasoning/runtime/test_alphaapollo_agent_runtime.py \
  tests/workflows/test_repeated_run.py
pnpm --dir frontend install --offline --frozen-lockfile
pnpm --dir frontend run check
pnpm --dir frontend test
python examples/local_inference/prepare_workspace.py "$EVIDENCE/fixture"
python -I -m alphaapollo.workbench --registry "$REGISTRY" --state "$STATE" --port 8791
```

Register `fixture/workspace.json` with the conversation recipe, the existing
artifact path and server manifest. Use a new evidence directory for each attempt.
Stop only the foreground GUI with Ctrl-C. Reuse its state for explicit continuation;
restart never dispatches pending input. Keep a pre-existing model server running.

The existing browser driver adds a `context` journey. Prepare its standalone plan
from the independently generated fixture answer (the expected token is never
inserted into the user's model question):

```bash
python - "$EVIDENCE/fixture/acceptance.json" "$PLAN" <<'PY'
import json, secrets, sys
expected = json.load(open(sys.argv[1]))["fact"]["expected"]
codename = "BEACON-" + secrets.token_hex(4).upper()
plan = {
    "profile_id": "read",
    "prompt": "Read notes/aster.txt. Report the release token with its file path. Use read once.",
    "expected": expected,
    "stress_budget": 576,
    "compaction_only": True,
    "codename": codename,
    "memory": "Project codename is " + codename + ".",
}
with open(sys.argv[2], "w") as output:
    json.dump(plan, output, indent=2)
PY
node frontend/live.mjs http://127.0.0.1:8791 "$EVIDENCE/browser" context "$PLAN"
python scripts/check_wheel.py --web --constraints "$CONSTRAINTS"
```

Repeat the browser command with a GUI launched using the wheel environment's
`python -I`, copied recipes and a working directory outside every checkout.
`check_wheel.py` also validates base-only imports/CLI without OpenAI, PyTorch or
Node dependencies. The browser driver remains development tooling; the GUI,
worker and runtime must import from wheel `site-packages`.

For repeated compaction, branch from the first compacted answer, retain the two
constraints, set budget 640 and ask the same extracted-history question. The
driver accepts `source_conversation`, `source_task`, `source_title` and
`context_only: true` for that explicit branch journey. Budgets are fixture-specific;
use 2,048 for ordinary work and inspect counts before choosing a stress budget.

For CSV, use two user turns: “Use read once on measurements.csv with offset 1.
Quote its contents.” Then “Use calculate to add the two values in the earlier
measurements.csv read. Report the sum and its file path.” A plan with
`csv: {"first_value": "313", "sum": "378"}` exercises this alternative journey;
derive both expectations from the actual fixture, not those example numbers.
Pause/Resume uses the unchanged `resume-pause` and `resume-finish` browser modes
documented in [the recovery guide](mac-recovery-resume.md).

## Verified result — 2026-10-30

Application candidate: `7821a76e7b3aca4742a36352f0c6f61131f9f3e2`.
Subsequent commits change the acceptance driver/documentation only; the packaged
application and effective profile remained byte-identical throughout the measured
runs. Frontend asset SHA-256:
`9efdb033ec54c0b5caba9e39d2410695a74378f0e540c0b49c784a1c8063275f`.

Machine: native arm64 Mac mini, Apple M4, 16 GiB, macOS 26.5.2 (25F84),
Python 3.14.6. Same llama.cpp b11960 (`8642541b2`), Metal, 25/25 layers offloaded,
four backend slots, 2,048 context tokens per slot; one active Apollo worker.
Client concurrency is not proof of parallel GPU execution. No backend was
reinstalled, model downloaded, training performed or remote provider called.

Model: official `Qwen/Qwen2.5-0.5B-Instruct-GGUF`, revision
`9217f5db79a29953eb74d5343926648285ec7e67`, Q4_K_M,
`qwen2.5-0.5b-instruct-q4_k_m.gguf`, SHA-256
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
Served identifier: `qwen2.5-0.5b-instruct`. Temperature 0, top-p 1, maximum
256 output tokens, four turns, three tool calls, concurrency 1, timeout 60 seconds,
no retries, 180-second task deadline. Answer-from-history admits one turn/no tools.

| Task 25 acceptance | Result |
| --- | --- |
| Bounded assembly and per-request admission | Complete; 23 preflight counts matched actual canonical prompt usage exactly |
| Compaction, original history, provenance and unknown accounting | Complete; source and wheel GUI paths, repeated compaction, controlled corruption/redaction tests |
| Explicit project memory and branch isolation | Complete; save/include/exclude/remove, next-request inspection, separate project/branch tests |
| GUI and installed-package path | Complete; desktop/laptop inspection, keyboard Apply, drafts, no console/network errors in successful journeys |
| A: grounded retrieval | Passed bounded fixture; actual model read and cited the synthetic file |
| B: constrained continuity | Passed two successive compacted follow-ups with “Reply in English. Cite file paths.”; native-history failures remain recorded below |
| C: CSV | Passed after separating retrieval and calculation into two user turns; actual read followed by actual calculate, 313 + 65 = 378 |
| D: memory | Passed source and wheel; correct selected codename, no selected note after exclusion, no codename in a fresh request after removal |
| E: interrupted read | Passed; committed read, explicit Pause/Resume, one fresh answer and no replayed tool |
| Draft PR delivery | Repository connector access failed; branch and prepared PR text must be submitted when access is available |

Measured compacted answers included:
`Release token: ASTER-7991C047, source path: /workspace/notes/aster.txt`.
The wheel independently retrieved `ASTER-4E46B63F` and retained that exact token.

| Real GUI journey | Requests/turns recorded | Input reduction | Journey elapsed |
| --- | --- | --- | --- |
| Source compaction + memory controls | 4 task answers | 330 → 263, budget 576 | 16.88 s |
| Second constrained compaction | 1 task answer | 384 → 314, budget 640 | 5.75 s |
| Wheel retrieval + compaction + memory | 5 task answers / 6 generation turns | 331 → 263, budget 576 | 18.81 s |
| Two-turn CSV analysis | 2 task answers / 4 generation turns | No compaction needed | 7.63 s |
| Pause/Resume | 1 saved read + 1 fresh answer | Existing checkpoint path | 6.65 s |

These times include browser/service overhead; they are not generation benchmarks.
The backend was already warm; no cold-load or time-to-first-token claim is made.
Across every attempt: 28 canonical generation turns plus one saved read turn,
zero observed output truncations, and one stopped attempt with no canonical
generation/accounting evidence. Do not turn the latter into measured zero usage.
First GUI start through final GUI stop took 732.98 seconds, below the 45-minute
bound. All 12 task-owned GUI services stopped; the pre-existing model service
remained running. No backend cancellation guarantee is inferred from a stopped client.

### Failures retained, not hidden

1. Initial retrieval selected an invented `/home/user/...` path; policy rejected
   it and the model reported the error. The next attempt used offset 1024, read
   empty text, then incorrectly presented a tool-call ID as the release token.
   The third attempt, with constraints applied after retrieval, read correctly.
2. The browser driver initially checked the previous task's completed status.
   Its subsequent assertion stopped a running follow-up during cleanup. The
   corrected driver waits for the accepted task ID before testing status.
3. A native-history answer emitted literal tool-call markup without executing a
   tool. The next changed token casing and omitted the file citation. There were
   no further native-history retries. The independent extractive-context journey
   and its second follow-up returned the exact retained evidence and both constraints.
4. Two single-request CSV attempts emitted multiple tool calls and were rejected.
   The third attempt used explicit retrieval and calculation turns and passed.
   Its final citation was formatted as `measurements.csv:378` (file plus sum),
   rather than a clean path-only citation; the actual read and exact aggregate
   are independently recorded.
5. The initial new browser fixture omitted the API version and timed out before
   selecting a conversation; the fixture was corrected and the complete suite passed.
   An earlier lint run failed on imported fixture names; this was fixed before live runs.

These results establish the tested bounded workflow, not reliable arbitrary
long-horizon research behavior from a 0.5B model. Tool policy and parsing were not
relaxed. Exclusion removes selected-note injection, while prior assistant answers
can still contain the note. Removal was verified in a fresh conversation to prove
its absence from the complete subsequent request.

### Offline and package checks

| Command/check | Actual result |
| --- | --- |
| `python scripts/check_dev.py` | 436 tests; complete fast command 36.62 s |
| `python -m pytest -q tests/workbench/test_context.py` | 16 passed, 0.75 s |
| Runtime and repeated-run tests above | 171 passed, 1.12 s |
| `pnpm --dir frontend run check` | Passed; asset digest recorded above |
| `pnpm --dir frontend test` | 14 passed, 18.1 s |
| `python scripts/check_wheel.py --web --constraints "$CONSTRAINTS"` | Passed offline fake workflow, resources, CLI, GUI smoke, dependency consistency and base-only isolation |
| Real installed GUI | Passed five-task browser journey; origins verified in disposable wheel `site-packages` |

Wheel: `alphaapollo-3.1.0.dev0-py3-none-any.whl`, SHA-256
`c835ab08076fece894bf2c6775664fab86383d7899686f4914dd968682ad631b`.
Its build manifest correctly says `live_requested: false`; the separate installed
GUI journey supplies the real-inference evidence. Full CPU, training, robotics,
external integrations and CI were not run for this focused change.

Raw evidence lives outside Git under the operator's existing local evidence root,
subdirectory `context-memory-20261030/`: `source-1/`, `source-2/`, `source-3/`,
`source-continuity/`, `source-continuity-2/`, `compaction-1/`,
`compaction-sequence/`, `wheel-context-1/`, `csv-1/` through `csv-3/`, and
`resume-1/`. Reused source conversation trajectories are in `source-3/tasks/`.
Each journey retains browser reports, screenshots, package origin, plan and
task-owned service receipts. `aggregate.json`, `wheel-manifest.json`, the private
orchestration driver and final check logs sit beside them. Model files remain in
the existing cache, outside Git.

The next bundle should polish the optional summary/memory presentation, retain
these real and controlled regression cases, and make failed model-quality states
easy to distinguish from execution failures. Keep 2,048 as the normal context
budget; 576/640 are deliberate stress fixtures. No remote-work or backend expansion
is implied by this handoff.

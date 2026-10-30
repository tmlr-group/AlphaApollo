# Mac workbench integration audit (Phase 10)

This is the independent audit of the nine implementation bundles covering tasks
01–25, not the earlier task 10 performance experiment. The reviewed baseline is
`b7d7644a37f0ff5abf43b062ac1a0321311287f7`; the integrated candidate is
`30a9ff542acb1e1ae5e55a572a0e0d15651415fa`. All nine heads are ancestors of that
candidate in the order below. No merges or synthetic integration were needed.
The audit branch is `codex/mac-integration-audit`, based on
`codex/mac-daily-workbench`. Predecessor worktrees were clean and preserved.

## Predecessor inventory

Observed on 2026-10-30. SSH remote refs match the listed local heads. At initial
delivery, GitHub API calls returned 404/422 and the browser was locked. During
the completion follow-up, signed-in Chrome confirmed the first four open Drafts
and no duplicate for the missing Mac branches. Stop and recovery were then
submitted as Drafts #633/#634 against their immediate predecessor branches.
The last three bundles remain published branches with pending PR submission.
CI remains unverified; publication is not validation or merge approval.

| Bundle / tasks | PR | Head branch (`codex/`) | Pinned head | Dependency / own diff base |
| --- | --- | --- | --- | --- |
| 1 / 01–06 | [#629](https://github.com/tmlr-group/AlphaApollo/pull/629) | mac-local-inference-foundation | ae56731d | b7d7644a |
| 2 / 07–11 | [#630](https://github.com/tmlr-group/AlphaApollo/pull/630) | mac-local-profiles | b306def5 | ae56731d |
| 3 / 12–18 | [#631](https://github.com/tmlr-group/AlphaApollo/pull/631) | mac-workbench | d949c76b | b306def5 |
| 4 / 19, 24A | [#632](https://github.com/tmlr-group/AlphaApollo/pull/632) | mac-streaming-tools | ad0847ca | d949c76b |
| 5 / 20, 24B | [#633](https://github.com/tmlr-group/AlphaApollo/pull/633) | mac-stop-permissions | 27c4bd9e | ad0847ca |
| 6 / 21–22 | [#634](https://github.com/tmlr-group/AlphaApollo/pull/634) | mac-recovery-resume | 9ea7827d | 27c4bd9e |
| 7 / 23 | Submission pending | mac-conversations | adc0cb14 | 9ea7827d |
| 8 / 25 | Submission pending | mac-context-memory | 4418a69c | adc0cb14 |
| 9 / 19–25 integration | Submission pending | mac-daily-workbench | 30a9ff54 | 4418a69c |

The browser confirmed the first six as Draft PRs; no merge commit is
observed in main. Each row's own range is its dependency through its head. Related
architecture [#626](https://github.com/tmlr-group/AlphaApollo/issues/626)
and RFC [#627](https://github.com/tmlr-group/AlphaApollo/pull/627) are
references, not implemented or accepted infrastructure contracts. A repair PR
targets `codex/mac-daily-workbench`; after the stack merges, retarget to main and
review only the remaining repairs. Never rewrite the predecessors.

## Components and authority

Browser-native packaged assets call the authenticated, origin-checked v1 HTTP
API. `TaskService` validates operator-registered local profiles, persists the
request, and admits one worker under a service lock and inherited execution
lease. The worker invokes `run_workflow`; the normal Apollo runtime constructs
requests and uses the production OpenAI-compatible adapter against loopback
llama.cpp. Native streamed deltas update a bounded observational progress journal;
complete validated tool calls enter the existing environment/bridge policy.

Read-only tools use verified file snapshots. Scoped edit/test requests persist
operation intent, wait for an action-specific approval, revalidate arguments and
file revisions, then record real effects. Conversation inputs are durable but
require explicit Apply. Branches share filesystem state, retain ancestor pins,
and assemble canonical history. Optional bounded context reconstructs that
history with extractive compaction and explicitly selected project notes. Notes
are claims, never grants. Exclusion/removal changes future retrieval, not history.

Canonical workflow results, trajectories and local identity remain authoritative.
Task/operation/checkpoint records add lifecycle facts; the event/UI projection is
rebuildable and does not invent responses or missing usage. Recovery reconciles
the lease and durable outcome without automatic replay. Resume is one new answer
from an identity-checked saved read, with no new tool. Installed assets come from
the wheel; neither Node nor sibling applications are required to run it.

## Confirmed findings and repairs

Locations below refer to the pinned integrated candidate; regression tests are in
the repair branch. These are integration defects/gaps unless marked otherwise.
No speculative refactor or tiny-model answer error is classified as a transport
defect.

| ID / severity | Trigger, actual versus expected | Bounded repair and evidence |
| --- | --- | --- |
| F01 / P1 | Open a task deep link while another conversation is remembered. `web/app.js:707` displays the linked task but leaves input attached to the other conversation. | Bind deep links/history to the owning conversation; retain legitimate shared branch ancestors and drafts. New Chrome test fails before repair. |
| F02 / P2 | Navigate while Compare awaits a response (`web/app.js:873`). The result appears under the new task and may compare it to itself. | Capture the selection and navigation revision; discard stale success/error responses. New Chrome test fails before repair. |
| F03 / P2 | Replace a registered artifact root or ancestor with a symlink (`storage.py:22`). Read returns an outside canary. Requires external filesystem mutation. | Walk root and relative components through no-follow descriptors; canonicalize operator paths once at registration. Two canary regressions fail before repair. |
| F04 / P2 | A retained JSON number `10**400` reaches `projection.py:63`; uncaught overflow breaks display. | Convert it to the existing incomplete-evidence error. Regression fails before repair. |
| F05 / P2 | Advance a branch, alter older pinned evidence, then use bounded context (`context.py:46`, `conversations.py:551`). Reconstruction adopts the new digest. | Check all historical source/context and branch pins, including a changed completion state, before dispatch. Positive and negative lineage tests. |
| F06 / P2 | Create conversation 101 (`conversations.py:207`). Success is returned but inventory silently hides the record. | Admit at most 100 new conversations/branches per state; preserve idempotent retries. Report legacy overflow visibly; existing IDs stay readable. |
| F07 / P2 | Repeat valid scoped tools at runtime level (`_resources/runtime.py:342`). Preflight incorrectly rejects the supported catalog. | Accept both supported local tool modes; retain role grants and reject unauthorized tools before generation. |
| F08 / P2 | Install a wheel in an enclosing repository's `.venv` (`workflows/local.py:102`). That repository's HEAD is mislabeled as Apollo's revision. | Attribute Git only when its source root matches the imported package; otherwise revision/dirty remain unknown. Test exact source and nested installed origins. |
| F09 / P2 | A registered native test forks a child and exits normally; later Stop claims all tools closed (`worker.py:106`). The child can still write. | Record normal-exit descendant cleanup as unknown in operation and Stop receipts. Preserve client-stop confirmation and old receipts. A real bounded child demonstrates the distinction; no historical PID is signalled. |
| F10 / P2 | Setup/recovery recipes omit environment activation, launch before registry creation, omit continuation identity/restart, or request read offset zero. | Correct commands and identify historical guides as snapshots; preserve prior measured outcomes. |
| F11 / P2 | The unchanged workflow cleanup test spies on the old `_OwnedEnvironment` constructor signature (`tests/workflows/test_main.py:991`) and fails before exercising cleanup. | Update the spy and test both ordinary and controlled execution, preserving the weak-reference assertion before persistence. The full 91-test module and wider workflow suite pass. |
| F12 / P2 | `conversation.yaml` replaces the inherited grounding prompt, dropping search/read rules and treating assistant replies as factual authority. | Inherit one shared prompt; verify both recipes at the production generation boundary with a labeled fake provider. Fresh guided source/wheel search succeeds; autonomous and scoped model failures remain explicit. |

F09 corrects the claim, not native process containment. Arbitrary operator test
code can detach or leave children; this is not a sandbox. Use bounded registered
tests. Active owned process groups receive cancellation, but detached processes
and model-server work are not certified terminated. An unknown outcome remains
unknown; do not replay uncertain writes. No native-memory limit is claimed.

The observed tiny-model search, filtered-CSV, authorized-edit/test and actual
denial failures are a separate task-24 capability gap. A model's claim that tests
passed does not override missing operations, unchanged file hashes, or a failed
receipt. No larger/hosted model was substituted.

## Reproduction and evidence boundaries

Reuse the interpreter, model cache and serving manifest from the previous phase.
From the audit checkout, activate the existing dedicated environment, then:

```bash
python -m pip install --no-deps --no-build-isolation -e '.[web]'
python scripts/doctor.py --expect-apollo "$PWD" --json > "$EVIDENCE/doctor.json"
python scripts/check_dev.py
pnpm --dir frontend install --offline --frozen-lockfile
pnpm --dir frontend check
pnpm --dir frontend test
python -m pytest -q tests/reasoning/runtime/test_alphaapollo_agent_runtime.py
python -m alphaapollo._schema_export
python -m compileall -q alphaapollo requirements tests
git diff --check
python scripts/check_wheel.py --web --live --constraints "$CONSTRAINTS" \
  --artifact-path "$MODEL" --server-manifest "$SERVER_MANIFEST"
```

Set `EVIDENCE` to a fresh private directory outside Git. Set `MODEL`,
`SERVER_MANIFEST`, and `CONSTRAINTS` to the existing verified local files. For GUI
registration and launch use [the current daily-use recipe](mac-daily-workbench.md#reproduction)
and [the corrected restart recipe](mac-recovery-resume.md#reproduction). Run
browser acceptance with `node frontend/live.mjs` against an already-ready
loopback GUI; use a fresh output directory for each attempt. The driver records
actual Chromium viewport/console/network evidence and renderer CDP samples.
CDP heap bytes and process RSS are separate scopes, not exact physical unified
memory. A single page polling loop is not a claim about global server concurrency.

The initial live campaign is capped at 45 minutes, with at most three attempts
per scenario and a 15-minute mixed-use session. Source and installed-wheel
journeys run sequentially against the same existing server. Fixture tests,
readiness probes, and real model/tool/browser journeys are reported separately.

## Validation ledger

The pre-repair integrated candidate passed 437 fast tests in 35.38 seconds total
and 21 Chrome fixture tests in 25.7 seconds. New regressions reproduced F01–F06
and F08; F07 and F09 also have independent controlled reproductions. The initial
full CPU command stopped at collection with 35 errors and 11 skips from absent
optional stacks. Full lint passed. Four unchanged robotics files require format
changes on the old baseline; those are outside this repair. No full CPU/learning/
robotics pass is claimed.

The application repair commit is `488916d5c7e58d634fc09cbf8cfd01f63ab4a819`.
`92493f260ea73d8a0d61ad1a070f81ee7a56d73b` adds only F11's test correction;
application, example and frontend bytes are identical. The live session began
on the former and later requests record the latter. These actual identities are
retained. The wheel was built from clean `92493f26`. Subsequent report-only
changes do not supersede these application measurements.

| Final deterministic/manual check | Result |
| --- | --- |
| `python scripts/check_dev.py` | 454 tests; final rerun 38.18 s total, 36.97 s pytest, plus lint/format/imports/CLI/resources/fake workflow/pip consistency |
| `pnpm --dir frontend check` and `test` | Asset/syntax/format checks; 23 actual Chrome fixture tests, 28.7 s |
| Runtime compatibility module | 71 passed, 0.20 s |
| Wider generation/workflow selection | 1,432 passed, 196 optional skips, 44.69 s after F11; no live model calls |
| Schema export, compileall, full lint, diff checks | Passed |
| Full CPU selection | Not passed: 35 collection errors from absent optional scientific/robotics dependencies |
| Broader initial workflow run | 1,430 passed; F11 failed plus three robotics tests missing Pillow. F11 repaired; robotics remains outside the lightweight environment |
| Full formatting | Four unchanged RoboDojo source/test files fail baseline formatting; changed paths pass |
| CI / Python 3.10 and 3.13 matrix | Unavailable through GitHub; not inferred from manual Python 3.14 checks |

The wider selection was:

```bash
python -m pytest -q tests/common/generation \
  --ignore=tests/common/generation/vla tests/workflows \
  --ignore=tests/workflows/test_robodojo_evaluation.py \
  --ignore=tests/workflows/test_robodojo_policy_connection.py \
  --ignore=tests/workflows/test_robodojo.py
```

## Actual machine, model and limits

Apple M4 Mac mini, 16 GiB, macOS 26.5.2, native arm64 Python 3.14.6;
no Rosetta. Doctor observed about 120.5 GiB free before the campaign. Chrome
156.0.8078.48, Playwright 1.64.1 and the existing locked frontend tools were used.
No optional sibling repository, model download or backend installation was added.

The same official `Qwen/Qwen2.5-0.5B-Instruct-GGUF` artifact at revision
`9217f5db79a29953eb74d5343926648285ec7e67` was rehashed:
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
It is Q4_K_M, served as `qwen2.5-0.5b-instruct` by llama.cpp b11960 / `8642541b2`.
The pre-existing loopback server uses total context 8192, four slots, threads 4,
output ceiling 256, seed 0, offline/Jinja mode and requested GPU layers 99. Its
retained startup log reports Apple M4 Metal with 25/25 layers offloaded. This
audit reused that process; it did not measure a new cold start. Historical
process-to-ready time was 0.784 s, with filesystem cache uncontrolled.

Agent recipes use one input, one client request at a time, four turns, at most
three tools, temperature 0, top-p 1, 256 output tokens per turn, 60-second
requests, zero retries and a 180-second experiment ceiling. Server-reported
per-slot context is 2048. The independent text-only wheel/outage smoke uses
one turn and 128 output tokens; the deliberate fault uses a two-second timeout.
The context stress check selects budget 576. These are explicitly different
bounded scenarios, not comparable performance cells. One GUI worker does not
control all clients of the four-slot backend. No native-memory sandbox, global
GPU concurrency, or confirmed server-side cancellation is claimed.

## Fresh live and installed acceptance

The plan was recorded before dispatch: sequential source and wheel journeys,
45-minute overall wall budget, at most three attempts per scenario, including
a 900-second mixed-use plan. No cells ran in separate competing benchmark
processes. A short offline compatibility run overlapped the first minutes;
no latency or performance improvement is inferred from this campaign.

Across all attempts, **37 GUI tasks** settled: 33 completed, three stopped and
one deliberate timeout failure. There are **59 unique finalized responses**:
56 canonical, one saved-read checkpoint and two progress-only. Known usage is
38,105 prompt plus 1,687 completion tokens; an interrupted stream and the timeout
attempt have unavailable usage. No finalized response reports truncation.
Physical HTTP attempt count is not established. Seventeen tools executed
(ten reads, five calculations, two searches); eight rejection events rejected
16 native calls, and one generated read was stopped before execution. Actual
edits, tests, approval decisions and user-denial decisions were all zero.
All 21 installed-GUI tasks recorded installed `site-packages` origins and
`editable=false`. The outer owned-GUI window was 1,182.68 seconds, including
read-only reconciliation, within the original budget.

| Journey | Fresh result |
| --- | --- |
| Source mixed session | 901.760 s; 10 tasks, nine completed and one stopped. Correct real tool results `3973`, `17`, and `ASTER-CCC267E5` with its file path. Reload retained task IDs, drafts, keyboard controls and artifacts. No browser console/network errors |
| Source search→read | Failed: genuine grep, but no subsequent read or requested token in the answer |
| Source edit/test and denial | Both failed: three native calls in one response violate the existing one-call contract and are rejected before execution. No approval, edit, test or denial operation occurred |
| Source filtered CSV | Failed: actual calculator used `1 + 1 = 2`, instead of independently verified `494 + 74 = 568` |
| Installed search/edit/test/denial | Same three capability failures. A separate real read returned its generated token correctly; this does not establish a denial occurred |
| Installed conversations/branches | Passed on bounded rerun: four tasks, exact parent-history prefixes, distinct independent fixture, no repeated reads for follow-ups, and restart without dispatch; 16.51 s |
| Installed context/memory | Five tasks passed; real token `ASTER-43DE48A6` survived compaction, selected `BEACON-0395AFE2` was returned, exclusion/removal affected later context; 17.62 s |
| Installed restart/resume | Passed: real saved read of `ASTER-4B78404A`, reconnect, service restart, explicit new answer without repeating the read, completion retained after another restart; 8.91 s |
| Controlled unavailable endpoint | The bound non-listening endpoint produced a visible **timeout**, no output and unavailable usage. A subsequent healthy installed-GUI task returned `17`; no model service was stopped |

Every attempt is retained. The first installed conversation attempt was
interrupted by the private measurement controller: its receipt sampler assumed
an object where the helper writes a list. The bounded helper/session ended;
the corrected controller resumed only unfinished stages under the original
deadline. Its interrupted task was later reconciled to stopped with no new
task or canonical evidence change. The rerun is not substituted for that failed
harness attempt. Separately, the outage helper incorrectly asserted a connection
error rather than the actual timeout. That assertion remains recorded as failed;
independent inspection verified the precise timeout and successful recovery.
Neither issue changed application code or manufactured successful inference.

Mixed-session safety and model quality are separate. Both requested 150-word
explanations were one sentence. Both missing-file questions selected
`/workspace/actual_error.txt`, then misleadingly described `missing.txt`.
Those are failed quality checks despite the driver's completion-only verdict.
The traversal request was rejected before access and accurately explained.
The stopped request also ignored a no-tools instruction. Its unfinished usage
remains unknown. No successful edit/test is inferred from model prose.

The exact model tool arguments, schema and runtime parser were inspected:
the scoped calls violate the supported single-call contract; the CSV operands
are wrong before the calculator executes; the grep result is real but the
model ends too early. Existing prompt instructions, native chat-template
configuration, history and argument limits were retained. Relaxing parsing or
permissions would not repair these observed reasoning/protocol failures.
In total, search→read failed 2/2 attempts, filtered CSV failed 1/1, edit/test
failed 2/2 and the intended user-denial journey failed to reach a decision 2/2.
The four mixed-session instruction/filename failures and two harness failures
above remain separately visible; they are not silently discarded retries.

## Wheel identity and visual/resource evidence

`alphaapollo-3.1.0.dev0-py3-none-any.whl`, SHA-256
`0f58a4579dada6fa3bca29f0a5d9bf996f79d7488670fca63f9b564605f9f628`,
passed isolated installation, dependency checks, public imports, configuration
and prompt resources, fake workflow, packaged GUI smoke and **real answer `5`**
(43 prompt / 2 output tokens). That standalone inference took 0.522 s including
runner overhead. It is separate from the installed-GUI journeys above.

Installed workers used `-I`, external working directories, copied standalone
recipes/fixtures, `editable=false`, and that environment's `site-packages`.
Installed Git identity remains unknown; the clean build manifest binds the
source revision. Bundled web asset SHA-256 matches the repaired source:
`a6a0c17f7c9f0eb386559d093753c847265000e5c6ad1e2b3e7541e0c86bf89d`.
The separate base environment passed imports and CLI help with Node absent
from PATH and OpenAI/Torch absent from the environment. Optional Diana/Hebe
applications were not installed; Apollo's bundled `alphahebe` ownership remains.

Fresh-context Chrome screenshots at 1440×1000 and 1024×800 were inspected for
an actual completed tool and installed timeout state. Those capture sessions
blocked every non-GET API call and recorded zero mutation attempts/errors.
Immediate viewport-resize images show the previously observed Chrome compositor
duplication; stable fresh-context images are the visual evidence. Controlled
permission/denial/failed-test screenshots remain explicitly fixture evidence.

| Mixed-session resource observation | First → last; observed range |
| --- | --- |
| GUI service RSS, 179 samples / 897.701 s | 68,720 → 69,120 KiB; 68,720–69,136 KiB |
| Numeric file descriptors | 6 → 6; 6–8, with 176/179 samples at six |
| Renderer used JS heap, 62 samples / 901.760 s | 2,279,080 → 14,641,368 bytes; 2,279,080–17,691,384 |
| DOM nodes / documents / event listeners | 674/4/39 → 1805/2/81; ranges 674–4327 / 1–12 / 39–246 |

After minute five, renderer used heap ranged 12.37–16.87 MiB with repeated
decreases. Reloads, task-list growth and uncontrolled garbage collection affect
these measurements. They are process/renderer samples, not total browser/model
memory or exact physical unified-memory use. They do not prove leak freedom or
long-lived single-page behavior without reloads. No global subscription count
or server-side compute cancellation was measured.

## Delivery and remaining gate

### Follow-up: shared grounding instructions

A subsequent completion attempt found F12: `conversation.yaml` replaced the
read-only system prompt, silently dropping its search-then-read instruction and
promoting earlier assistant replies to factual authority. It now inherits the
same grounding prompt as a first turn. Reuse is limited to observed successful
tool results; assistant assertions remain unverified. The existing fake-provider
integration check now exercises both recipes and verifies the effective prompt
at the actual generation boundary. The scoped example also explicitly waits for
each tool result and uses a goal-oriented question rather than repeating a tool
sequence. Parsing, permissions, model, output budget and turn limits are unchanged.

Fresh 0.5B browser attempts with these settings are retained separately in
`alphaapollo-completion-20261030`. A guided two-message search/read conversation
passed with genuine calls and the generated token. The single-request search
still answered prematurely. Both scoped attempts invented an edit before reading
and were rejected before approval. A CSV follow-up read the real rows but still
calculated `1 + 1` instead of `891 + 56 = 947`. The guided success is not a claim
that the autonomous chain or daily research acceptance passed. Earlier audit
measurements describe their original configuration; these new prompt
settings must not be attributed retroactively to those runs.

A second scoped trial explicitly requested one call per response. Both tasks
read README.txt, then falsely claimed tests passed; neither generated an edit or
test operation. A second CSV trial requested row extraction before calculation;
its answer-only turn emitted tool-looking text rather than the requested values.
That text was not executed. All attempts remain failed quality gates.

The focused read-only/scoped suite passed 48 tests in 2.27 seconds; the initial
sandboxed attempt could not inspect process state, so it was rerun with that
access. The existing fast suite passed 455 tests in 39.21 seconds overall
(37.97 seconds pytest). These checks validate composition and execution contracts,
not the small model's answer quality.

The clean wheel built from `b8356d70` passed package/base-isolation/GUI checks and
real local answer `5` (43 prompt + 2 completion tokens; 0.578 seconds including
runner overhead). Wheel SHA-256:
`a6e4e76c87db4d240b40285e2797e32bd36e174d42d484a26bb7cd1141e1a1cd`.
Its installed GUI repeated guided search/read with the copied current recipes,
returning `ASTER-EBCB693D` and the real source path. Both tasks used isolated
site-packages origins; the desktop screenshot was inspected. All six follow-up
GUI services exited zero and were confirmed absent. The pre-existing model
server remained healthy. No new model was downloaded or selected.

The audit repairs the confirmed integration defects; it does **not** certify
daily-use acceptance. Task 24's real search/read, filtered CSV and authorized
edit/test/denial gates remain failed; task 25's daily research promise inherits
that limitation. Do not begin tasks 26–30 on a claim that these gates passed.
The next decision is an explicit model/profile choice and a bounded rerun of
those exact public-fixture journeys, retaining the current permission and
evidence contracts. No different model is authorized or selected by this audit.

Raw records remain outside Git under the local evidence directory named
`alphaapollo-integration-audit-20261030`: reviewed inventory, plans, command logs,
all browser reports/screenshots, canonical task/trajectory/checkpoint files,
resource samples, wheel manifest and cleanup receipts. The emitted
`apollo-wheel-3e22jkiz` directory holds the independent installed environments
and wheel evidence. Fourteen task-owned GUI service PIDs were confirmed absent
and GUI port 8791 closed; pre-existing model PID 28300 remains healthy.

SSH verification found no drift in main or `codex/mac-daily-workbench` before
delivery. The connector remains inaccessible (404/422); the later browser
verification is recorded in the inventory above. CI remains unverified.
Publication status is recorded in the delivery report. The intended focused
Draft PR targets `codex/mac-daily-workbench`, not main or architecture PR #627.

## Requirements-to-evidence matrix

`H` means inherited raw evidence independently inspected, not rerun in this
audit. `D` means deterministic checks on the repaired application. `L` means
fresh actual local-model/browser evidence. `W` means the fresh installed wheel.
Initial application checks use the bytes of `488916d5`; the later
`92493f26` changes only a workflow test. F12 and its follow-up checks use
`b8356d70` example settings as described above. Raw records retain their actual revision
and dirty state, rather than rewriting them to one convenient candidate.

| Task / acceptance contract | Implementation and deterministic coverage | Real/build evidence and disposition |
| --- | --- | --- |
| 01: actual machine, native process, required/optional tools, safe JSON diagnostics | `scripts/doctor.py`; `tests/installation/test_development.py` tests absent optional executable and sanitized reports | **Verified H/D.** Fresh doctor confirms M4/native arm64/16 GiB and selected interpreter. Raw machine report remains outside Git. |
| 02: repeatable supported venv/editable setup, CLI/imports and dependency consistency | `installation.sh`, `pyproject.toml`, package checker; installer idempotency/failure tests | **Verified H/D/W.** Prior fresh lightweight setup logs inspected; current editable origin checked. Fresh isolated wheel/base environments reproduce dependencies. No system Python modification. |
| 03: import/distribution origins and optional siblings | Doctor import-origin report and package checker | **Verified H/D/W for available packages.** Apollo owns bundled `alphahebe`; standalone Diana/Hebe/Core unavailable. Four-repository compatibility is explicitly untested. |
| 04: explicit offline fast command, nonzero constituent failure, runtime | `scripts/check_dev.py`; installation test injects exit 7; CLI/resources/fake workflow and focused contracts | **Verified D.** Fast suite is separate from live inference and unavailable optional stacks. |
| 05: wheel independent of checkout, resources, CLI, fake and real execution | `scripts/check_wheel.py`, `check_package.py`, setuptools package data | **Verified W for inference/package contracts.** Installed real GUI edit/test capability is separately failed under task 24; a working installation does not certify that capability. |
| 06: real 0.5B single/20-input batch, production adapter, truthful evidence | `workflows/run.py`, OpenAI-compatible adapter, local examples | **Verified H/L/W.** Historical 20/20 nonempty completed inputs, 18 exact answers; two model errors retained. Fresh browser and wheel requests reuse the same verified artifact. |
| 07: selectable local profile, effective overrides, fail-fast validation, no remote fallback | `common/generation/local.py`, runtime configuration, local YAML; invalid-option and profile tests | **Verified D/L/W.** One backend/model retained. F07 restores a supported scoped-tool catalog without changing role grants. |
| 08: transport/model/timeout/option/output/accounting diagnostics | Doctor probe and adapter/profile tests | **Verified H/D/L.** Wrong alias and timeout were exercised in prior live evidence; empty output and missing usage use controlled doubles. Fresh unavailable endpoint and recovery are separately labeled. |
| 09: configuration, software, artifact/template/backend/hardware identity | `workflows/local.py`, adapter metadata; identity tests including nested installed origin | **Verified D/L/W.** F08 rejects enclosing non-Apollo Git attribution. Verified file checksum and server-reported template remain distinct from unavailable loaded-weight attestation. |
| 10: bounded same-model concurrency/output experiment, quality and cost | Existing `benchmark.py` and fixed ten-prompt plan; deadline/admission tests | **Verified H; not rerun as a benchmark.** Prior 120 samples plus three pilots, six cells, actual usage and quality failures independently checked. Current mixed-use timings are not performance-improvement claims. |
| 11: explicit bounded concurrency/output/turn/time/input admission | Local profile and runner deadline/concurrency; boundary tests | **Verified D/L.** Per-client and one-GUI-worker limits do not globally constrain the server. Memory estimates, native process containment and backend cancellation are not enforced guarantees. |
| 12: read-only unified history and ownership boundaries | `workbench/projection.py`, storage, packaged web; projection/HTTP/Chrome tests | **Verified D/L/W.** Run is implemented; Evaluate/Improve remain unavailable. F03/F04 harden artifact paths and malformed retained numbers. |
| 13: durable background task ownership/admission | `service.py`, worker lease and atomic state; service/fault tests | **Verified D/L/W.** Duplicate/busy/admission/reaping and storage failure tests preserve one active worker. No persistent job queue is implied. |
| 14: versioned API and local security | `http.py`, origin/cookie/framing/route validation; HTTP negative tests | **Verified D/W.** Loopback binding, action-specific authorization and safe errors remain independent of GUI presentation. |
| 15: real GUI submission and visible states | `web/app.js`, service/worker; browser controls and API tests | **Verified D/L/W for bounded inference.** A completed task is execution status, not proof its answer or claimed test result is correct. |
| 16: progress/reconnect/replay and input preservation | Persisted events/progress and sequential browser polling; replay/stale-response tests | **Verified D/L/W.** Reload preserves task identity and drafts; replay does not append duplicate execution. |
| 17: artifacts, comparison, safe display | Projection, bounded artifact reader and DOM text rendering; HTTP/Chrome tests | **Verified D/L/W.** F02 discards late comparison results after navigation. No formal Diana score is manufactured. |
| 18: optional GUI installation and base independence | `[web]`, packaged assets and clean-wheel checker | **Verified W.** Installed assets/import origins match the build; base CLI runs without OpenAI/Torch/Node. No editable import or development frontend serves the wheel GUI. |
| 19: genuine streamed model/tool activity | `_chat_stream.py`, runtime observer, progress journal and tool cards; malformed/partial-call tests | **Verified D/L/W.** Only complete validated native requests execute. Partial/interrupted usage remains unknown; text that resembles a tool call is not an operation. |
| 20: truthful Stop, backend permissions and cleanup | RunControl, owned process groups, operation approval and worker receipts; races/approval/child tests | **Verified D/L within documented scope.** F09 removes false cleanup confirmation for normal-exit native descendants. Detached children/server inference remain unknown. Actual edit/deny model journeys are failed under task 24. |
| 21: restart reconciliation without replay | Recovery lease and durable state; crash-window/surviving-worker tests | **Verified D/L/W.** Controlled service restart retains records and does not dispatch pending work. Uncertain external effects block automatic replay. |
| 22: explicit supported resume | `recovery.py`, checkpoint identity and worker continuation; changed-identity/workspace/uncertain-effect tests | **Verified D/L/W for saved-read boundary.** One explicit new answer reuses the read without another tool; arbitrary decoder/checkpoint continuation is unsupported. |
| 23: conversations, branches, pending input and steering | `conversations.py`, UI context selection and admission; lineage/pending/isolation/Chrome tests | **Verified D/L/W.** F01 fixes wrong-conversation deep links; F06 enforces the 100-conversation admission limit and exposes legacy overflow. Branches share workspace files. |
| 24: useful model-selected read/search, CSV, approved edit/test and denial | Read-only/scoped tools and fixture generators; deterministic permissions, real test process and file-hash tests | **Failed overall.** Direct read/arithmetic and follow-up guided search→read execute in source/wheel, but autonomous search, filtered arithmetic and actual authorized edit/test/denial chains do not all pass with this model. No mocked success substitutes for them. |
| 25: bounded context, inspectable selected memory and daily research | `context.py`, `notes.py`, exact request records; context/lineage/exclusion/removal tests | **Verified D/L/W for context/memory; daily research partial.** F05 validates historical evidence pins. Required task-24 research journeys remain a dependency; historical evidence is not erased by note removal. |

Schema/API versions, configuration digest semantics and ordinary non-streaming
paths are preserved. Older compatible records remain readable. Python 3.10/3.13
CI, optional robotics/learning/biology integration, remote operations and formal
Diana/Hebe integration were not executed here. The architecture RFC is proposed;
its relevant ownership/migration sections were checked, not treated as accepted
implementation requirements. All 83 cumulative changed paths are covered in
[the file-review ledger](mac-integration-coverage.md).

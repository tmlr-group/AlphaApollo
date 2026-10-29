# Mac workbench integration audit (Phase 10)

This is the independent audit of the nine implementation bundles covering tasks
01–25, not the earlier task 10 performance experiment. The reviewed baseline is
`b7d7644a37f0ff5abf43b062ac1a0321311287f7`; the integrated candidate is
`30a9ff542acb1e1ae5e55a572a0e0d15651415fa`. All nine heads are ancestors of that
candidate in the order below. No merges or synthetic integration were needed.
The audit branch is `codex/mac-integration-audit`, based on
`codex/mac-daily-workbench`. Predecessor worktrees were clean and preserved.

## Predecessor inventory

Observed on 2026-10-30. SSH remote refs match the listed local heads. GitHub API
metadata requests returned 404 and scoped search returned 422 (repository access
unavailable); the signed-in browser was locked. Current PR state, base metadata
and CI are therefore **unverified**, not passing. The first four URLs are recorded
in predecessor reports and their PR head refs were independently verified. The
last five bundles have published branches and prepared PR text, but no verified
PR: their reports explicitly record failed publication. This is a nine-bundle
audit, not a claim that nine PRs exist.

| Bundle / tasks | PR | Head branch (`codex/`) | Pinned head | Dependency / own diff base |
| --- | --- | --- | --- | --- |
| 1 / 01–06 | [#629](https://github.com/tmlr-group/AlphaApollo/pull/629) | mac-local-inference-foundation | ae56731d | b7d7644a |
| 2 / 07–11 | [#630](https://github.com/tmlr-group/AlphaApollo/pull/630) | mac-local-profiles | b306def5 | ae56731d |
| 3 / 12–18 | [#631](https://github.com/tmlr-group/AlphaApollo/pull/631) | mac-workbench | d949c76b | b306def5 |
| 4 / 19, 24A | [#632](https://github.com/tmlr-group/AlphaApollo/pull/632) | mac-streaming-tools | ad0847ca | d949c76b |
| 5 / 20, 24B | Publication blocked | mac-stop-permissions | 27c4bd9e | ad0847ca |
| 6 / 21–22 | Publication blocked | mac-recovery-resume | 9ea7827d | 27c4bd9e |
| 7 / 23 | Publication blocked | mac-conversations | adc0cb14 | 9ea7827d |
| 8 / 25 | Publication blocked | mac-context-memory | 4418a69c | adc0cb14 |
| 9 / 19–25 integration | Publication blocked | mac-daily-workbench | 30a9ff54 | 4418a69c |

Historical reports describe the first four as open Draft PRs; no merge commit is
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

Final candidate, live outcomes, installed-build provenance, resource samples,
task 01–25 matrix and publication outcome are recorded below after the bounded
validation campaign. Until that ledger is complete, this document is an audit
record in progress, not a daily-use acceptance certificate.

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

Use the existing `context`, `resume-pause`, `resume-finish`, and
`conversations` modes for their named journeys. Stop the owned foreground GUI
with Ctrl-C, preserve state, and restart with the same registry for recovery.
Never terminate an unrelated model server. Wheel journeys must launch the wheel
interpreter with `-I` outside every checkout and use copied standalone recipes.

## Validation results

Results and remaining acceptance gaps are recorded after the final candidate runs.
The full CPU, Learning, Robotics and Bio suites remain separate from this GUI pass.
No remote-machine work (tasks 26–30), new execution engine or ownership migration
is included.

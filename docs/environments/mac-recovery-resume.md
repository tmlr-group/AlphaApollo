# Local recovery and explicit read continuation (bundle 3)

This phase branches from `codex/mac-stop-permissions` at
`27c4bd9e1264d3c8ce7f4d66bb3508b803b278d6`. That branch is pushed but its Draft PR
was unavailable at handoff (GitHub connector access failed). The immediate
dependency includes [#632](https://github.com/tmlr-group/AlphaApollo/pull/632).
This Draft must target `codex/mac-stop-permissions`; after that work merges,
retarget to main and inspect the remaining diff. Do not rewrite the predecessor.
Architecture [#626](https://github.com/tmlr-group/AlphaApollo/issues/626)
and proposed [#627](https://github.com/tmlr-group/AlphaApollo/pull/627)
remain separate. No upstream agent code is copied.

## Acceptance audit

| Requirement | Verified predecessor state | This phase |
| --- | --- | --- |
| Streaming, bounded read tools, browser reconnect | Present, real single read/calculator verified | Reuse adapter, policy, progress and browser driver |
| Single worker, Stop, owned tool cleanup | Present | Add inherited execution lease across service loss |
| Completion just before service crash | Incorrectly interrupted | Reconcile canonical completion and worker outcome receipts |
| Corrupt metadata/operation receipts | Some reads could fail | Preserve originals, show uncertainty, quarantine unknown ownership |
| Intermediate agent checkpoint | Whole workflow-step journal arrives too late | Commit exact first successful read turn and next conversation |
| Explicit continuation | Missing | Linked child attempt; one new answer generation, no new tools |
| Scoped write recovery | Durable receipts present; live edit/test model gate partial | Deterministic actual-write counters and ambiguous-window rejection |
| Wheel/base isolation and GUI driver | Present | Reuse existing checks and repeat critical journey |

The predecessor's tiny-model multi-action edit/test acceptance remains **partial**.
This phase does not claim successful model-driven writes or universal recovery.

## Boundaries and guarantees

One state directory admits one worker. Before spawn the service acquires an OS
execution lock and passes its descriptor to the child. The parent closes its
copy; the child retains ownership through cleanup and actual process exit. A
restarted service waits while that lock is held. Persisted PIDs are diagnostic,
never authority to signal a process. No queued task is executed on startup.

After the lease closes, a matching canonical result remains completed, including
the accepted-before-running persistence window. A worker outcome receipt also
binds its task and attempt nonce. Missing cleanup receipt stays explicitly
unknown. Otherwise work is interrupted, distinguishing a never-started request
from possible effects. Reconciliation timestamps are service observations, not
measurements of the original worker's end time.

Legacy active records and unreadable ownership metadata have no provable lease.
They quarantine admission. An operator must verify the old worker has exited
before choosing a fresh state directory and registering the old run as history.
No stale PID is killed and no original evidence is discarded. New-protocol
interrupted work permits ordinary new submissions after reconciliation.

Resume supports only one local read-only solver step, unchanged input/model/config,
and an explicitly paused first successful `read` turn. `read-boundary.json` contains the canonical
turn, exact projector-produced conversation, consumed budget, and digest. It is
an application companion record, not a replacement trajectory schema. A failed
boundary write prevents another dispatch. Observational progress is never resume
authority. Normal configurations outside this boundary retain their behavior.

The **Pause after first read** control must reach the worker before that boundary.
The worker commits the read and disables dispatch before another request. An
ordinary run that continues past the read has no resumable boundary; a late pause
request cannot rewind it. **Resume saved read** creates a new attempt linked to
the parent and digest. Application source/assets, interpreter/package origin,
effective configuration, model checksum/server manifest and registered workspace
contents/root identity are revalidated before dispatch. File verification and
server reports do not constitute loaded-weight attestation.

Continuation runs the normal workflow/runtime/adapter, with exactly one allowed
fresh generation and zero additional tool dispatches. Native tool requests and
the existing Python-code ingress are rejected before environment execution.
The model consumes the genuine saved result. This is fresh generation from a
saved conversation, not decoder or KV-cache restoration. Parent turns/usage stay
in parent evidence; child IDs, usage and canonical trajectory describe new work.

**Start a new attempt** explicitly restarts a read-only/text task and records
ancestry; it does not claim identical resume. Pending/started/confirmed scoped
operations block both controls and show **Reconciliation required**. Confirmed
writes are never replayed to reconstruct a transcript. There is no automatic
resolution of ambiguous writes or general exactly-once guarantee.

These limits govern one Apollo client/state directory. HTTP disconnection,
worker exit, and Stop do not prove the shared model server stopped computing.
No new scheduler, memory sandbox, or global server cancellation is introduced.

## Reproduction

Reuse the established Python environment and model/server startup instructions
in [mac-stop-permissions.md](mac-stop-permissions.md#reproduce), including the
existing `--jinja` llama.cpp server and its immutable serving manifest.

```bash
python -m pip install --no-deps --no-build-isolation -e '.[web]'
python scripts/check_dev.py
python -m pytest -q tests/workbench/test_recovery.py tests/workbench/test_scoped.py \
  tests/reasoning/runtime/test_alphaapollo_agent_runtime.py
pnpm --dir frontend install --offline --frozen-lockfile
pnpm --dir frontend run check
pnpm --dir frontend test
python examples/local_inference/prepare_workspace.py "$EVIDENCE/fixture"
python -I -m alphaapollo.workbench --registry "$EVIDENCE/registry.json" \
  --state "$EVIDENCE/tasks" --port 8787
```

Register `examples/local_inference/readonly_stream.yaml` with the existing
`workspace_manifest`, `artifact_path`, and `server_manifest` profile fields.
Use a prompt such as “Read notes/aster.txt. Report the release token with its
file path.” The independently generated token is absent from that prompt.
In the browser submit, click Pause after first read, reconnect, and wait for the
worker to settle. Restart the task-owned GUI service, then click Resume saved
read. Inspect its parent link, saved-read artifact and new trajectory.

The existing actual-browser driver accepts `resume-pause`, `resume-finish` and
`resume-retained`, with a JSON plan containing `profile_id`, `prompt`, `expected`
and (for continuation/retention) `parent_id`. Each invocation requires a new
evidence directory and preserves failures:

```bash
node frontend/live.mjs http://127.0.0.1:8787 "$EVIDENCE/browser-pause" resume-pause "$EVIDENCE/plan.json"
node frontend/live.mjs http://127.0.0.1:8787 "$EVIDENCE/browser-resume" resume-finish "$EVIDENCE/plan.json"
python scripts/check_wheel.py --web --live --constraints "$CONSTRAINTS" \
  --artifact-path "$MODEL" --server-manifest "$SERVER_MANIFEST"
```

Repeat the browser journey with the wheel interpreter from outside all checkouts,
using copied standalone recipes and fresh registered fixtures/state. Stop only
the GUI processes started for the experiment, using their retained process
handles or Ctrl-C; preserve unrelated and pre-existing model services.

## Validation record

Final candidate results and live acceptance are recorded after execution below.
Raw machine-specific evidence belongs outside Git. No full CPU, training,
robotics, or simulator-suite claim is made by the fast suite.

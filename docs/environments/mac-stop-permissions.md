# Local stopping and approved project actions (bundle 2)

This implementation depends on open Draft [#632](https://github.com/tmlr-group/AlphaApollo/pull/632)
at `ad0847cae5dd51e5ddfb94744178ee1bbce1aed5`, branch
`codex/mac-streaming-tools`. The new Draft targets that branch. After #632 merges,
retarget to `main` and inspect the remaining diff; do not merge/rewrite the dependency.
Architecture [#626](https://github.com/tmlr-group/AlphaApollo/issues/626)
and proposed [#627](https://github.com/tmlr-group/AlphaApollo/pull/627)
remain separate. The predecessor's search/read/citation live gate was partial;
this bundle does not convert that failure into a complete Task 24 claim.

## Acceptance audit

| Capability | Before this bundle | Change |
| --- | --- | --- |
| Real native streaming, incremental evidence, reconnect | Verified in #632 | Cooperative Stop reaches the existing adapter/runtime |
| Read-only registered workspace and normal tool bridge | Verified; tiny-model multi-step quality incomplete | Reuse policy/catalog/session validation |
| Single active worker; no pending queue | Verified | Capacity retained until worker exit; no queue added |
| Write/test approval | Missing | Per-action durable proposals/decisions/receipts and GUI controls |
| Process groups, cancellation token, bounded output | Existing | Reuse runner, fix Darwin cleanup edge, enforce fixture limits |
| Offline/browser/wheel checks | Existing | Extend the same commands and actual browser driver |

## Supported scope and enforcement

The opt-in `examples/local_inference/scoped_edit.yaml` uses one solver, four
turns, at most three tool calls, client concurrency one, 256 output tokens per
turn, 1,024 reserved output tokens, a 60-second HTTP timeout, zero retries and a
180-second dispatch/approval deadline. Context is 2,048 tokens per server slot.
The same Qwen2.5-0.5B-Instruct Q4_K_M artifact and llama.cpp b11960 server are reused.
The scoped adapter requests `parallel_tool_calls=false`; strict one-call parsing
still applies. This option is documented by the pinned
[llama.cpp server](https://github.com/ggml-org/llama.cpp/blob/b11960/tools/server/README.md)
(checked 2026-10-30). It is a request, not a claim that the model follows every instruction.
The scoped read schema only exposes a path; its existing bounded read starts at
the first line. Other profiles retain their previous schemas and provider behavior.

Reads are preauthorized only for operator-registered, hash-verified UTF-8 files.
Every `edit` and `run_tests` requires a separate explicit Allow in the correct
task. A proposal binds the runtime session/branch/actor, provider call ID, full
arguments, root device/inode, all registered file hashes, diff/result hash and
command limits. The API accepts only an existing operation identity and decision;
browser-supplied arguments cannot grant additional capabilities. Conflicting
decisions, stale revisions, symlinks, escaped paths and repeated call IDs fail.

The smallest enabled edit changes only `settings.json`, whose complete JSON
object must contain an integer `multiplier` from 1 to 1,000. Replacement fragments
are bounded to 2,048 bytes and the result to 4,096 bytes. Executable files cannot
be edited. `run_tests` accepts only `command: project_tests`, running the immutable
operator-registered `test_project.py` with the selected Python, `-I -B`, a clean
environment and a disposable verified snapshot as working directory. Runtime
is at most ten seconds (or a smaller execution-context timeout), accumulated
capture at most 65,536 bytes and visible stdout/stderr at most 1,024 bytes each.
The temporary source spool may exceed the capture limit between polling and
process termination; this is not a hard filesystem quota.

These are narrow native capabilities for synthetic fixtures, **not a strong OS
sandbox**. An operator must not register untrusted executable tests. No shell,
arbitrary command, model-written executable code, host memory sandbox or global
server concurrency control is provided. A tiny numeric data repair is supported;
general source-code repair is not enabled by this profile.

## Stop and receipt semantics

`accepted/running → stop_requested → stopping → stopped` separates the user's
request, worker observation and confirmed client cleanup after worker exit.
Completed canonical results win a late Stop; no valid completion is overwritten.
Malformed/missing cleanup receipts cannot claim `stopped`. Storage failure stops
admission; shutdown still requests cooperative cancellation and closes the lock.
Forced fallback remains uncertain. There is no pending queue to cancel.

Control is injected separately from observational progress. Checks occur before
generation/tool dispatch, between stream chunks, while awaiting approval and
before side effects. A blocked stream notices Stop at its next chunk or bounded
HTTP timeout; this is not an immediate socket interrupt. The stream closes on
unwind. Task-owned subprocess groups receive TERM then KILL before the owner
reaps them. The selected immutable fixture does not detach descendants from its
group; arbitrary daemonizing code is outside this guarantee. Darwin's zombie-only
EPERM case requires a positive process-table observation; unknown cleanup fails.

Partial native output and known completed-turn usage stay visible. Unknown usage
does not become zero. A timeout/disconnection does **not** prove model-server/GPU
computation stopped. `backend_outcome` remains `unknown`; no shared model server
is killed to manufacture cancellation success. An applied patch remains applied
after Stop. Settled process exit/error information survives cancellation.

Operation records are version 1 companion evidence under `operations/`; canonical
trajectory/result schemas are unchanged. States include pending, approved,
started, completed, denied, stale, failed and uncertain. Separate decision files
avoid competing service/worker writes. An unclosed started/approved/pending record
on a terminal task is presented as uncertain. **No uncertain write is replayed.**
Bundle 3 must reconcile receipts with actual files before proposing recovery.

## Reproduce

Reuse the existing lightweight editable environment and optional `.[web]` install;
do not redownload the model or reinstall unrelated stacks. From the checkout:

```bash
export LOCAL_ROOT="$HOME/Library/Caches/alphaapollo-local"
export MODEL="$LOCAL_ROOT/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
export SERVER="$LOCAL_ROOT/backend/llama-b11960/llama-server"
export EVIDENCE="$(mktemp -d /tmp/apollo-stop-XXXXXX)"
```

Use the bounded startup/identity procedure in
[mac-local-profiles.md](mac-local-profiles.md#reuse-and-start-the-verified-server),
adding `--jinja` to its server argv and `jinja: true` to the serving manifest.
It refuses an occupied port, binds `127.0.0.1:8080`, checks readiness and retains
the task-owned PID. Confirm actual acceleration in the log. Keep its `server.json`
immutable during runs and write shutdown status to a separate service receipt.

```bash
python examples/local_inference/prepare_edit_workspace.py "$EVIDENCE/fixture"
python - <<'PY'
import json, os
from pathlib import Path
r = Path(os.environ['EVIDENCE'])
profile = dict(id='scoped', name='Qwen 0.5B approved project actions',
    recipe=str(Path('examples/local_inference/scoped_edit.yaml').resolve()),
    artifact_path=os.environ['MODEL'], server_manifest=str(r/'server.json'),
    workspace_manifest=str(r/'fixture/workspace.json'))
(r/'registry.json').write_text(json.dumps(dict(version=1, projects=[
    dict(id='local', name='Synthetic project', profiles=[profile])]), indent=2))
PY
python -m alphaapollo.workbench --registry "$EVIDENCE/registry.json" \
  --state "$EVIDENCE/tasks" --port 8787 > "$EVIDENCE/gui.log" 2>&1 &
GUI_PID=$!
node frontend/live.mjs http://127.0.0.1:8787 "$EVIDENCE/browser" \
  control-actions "$EVIDENCE/fixture/acceptance.json"
kill "$GUI_PID"
wait "$GUI_PID"
```

The fixture's random required number is in README and the existing test, not in
the model prompt. The browser independently compares file content/test hashes,
clicks Allow/Deny using keyboard Enter, opens the operations artifact and records
desktop, 1,024px laptop and 390px screenshots. A failed model gate exits nonzero
and retains all task evidence. Use fresh fixture/state/output directories for
every attempt; an applied edit changes the registered revision.

For the generation Stop journey, register the existing text-only workflow with
`runtimes.solver.options.backend.options.stream: true` and output budget 256 as a
second profile `text`. Add `stop_profile: text` and `edit_profile: scoped` to the
standalone acceptance plan and choose driver mode `control`. This avoids asking
a tool-oriented system prompt to behave like a text-only generator. No fake
provider is used by either profile. Inspect `browser-report.json`, each task's
`progress.jsonl`, `operations/`, `stopped.json`, `request.json`, `worker.log` and
`run/{local-run.json,workflow_results.jsonl,trajectories.jsonl}` where present.

```bash
python scripts/check_dev.py
pnpm --dir frontend run check
pnpm --dir frontend test
pnpm --dir frontend run build
python scripts/check_wheel.py --web --live \
  --artifact-path "$MODEL" --server-manifest "$EVIDENCE/server.json"
```

The wheel checker creates isolated GUI and base-only environments outside source
checkouts, checks package origins/resources/CLI/fake workflow/pip consistency and
real text inference. To repeat the approved GUI journey, copy `scoped_edit.yaml`,
`readonly_stream.yaml`, `workflow.yaml`, `single.jsonl` and the standalone fixture
generator outside the checkout. Point a fresh registry at those copies and run
the new wheel environment's `python -I -m alphaapollo.workbench` from that external
directory on another loopback port. Use `control-wheel` with a fresh fixture and
retain the wheel manifest checksum. The browser driver may run from the checkout;
the application/worker must import from the installed wheel.

## Validation results

See the sanitized results table added after the bounded real trials. Raw machine
identity, model manifests, browser logs and task evidence stay outside Git.

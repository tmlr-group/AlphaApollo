# Local stopping and approved project actions (bundle 2)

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
`progress.json`/`progress.jsonl`, `operations/`, `stopped.json`, `request.json`, `worker.log` and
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

Measured on 2026-10-30 HKT: Mac mini Mac16,10, Apple M4, 16 GiB, macOS 26.5.2,
native arm64 Python 3.14.6. llama.cpp `b11960 / 8642541b2` reported Apple M4 and
25/25 layers offloaded. Model SHA-256 is
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
Process-to-readiness was 0.784 seconds; filesystem cache was not cold.

| Acceptance | Status and evidence |
| --- | --- |
| Task 20 / A | Complete for supported client scope. Actual streaming text was stopped; final-candidate next task returned `17` for `8 + 9` on the same service |
| B | Complete with a controlled fixture: actual approved `run_tests`, TERM-ignoring child, cancellation receipt with exit 130 and actual signal return code, child dead/zombie; not model capability evidence |
| C | **Incomplete**: three source edit/test journeys failed before an authorized effect |
| D | **Live gate incomplete**: three denial journeys never reached a valid edit proposal. Deterministic GUI/backend denial verifies unchanged files and no spawn |
| E/F/G | Complete deterministic coverage: changed arguments/revisions, path/symlink escape, disallowed command, bypass, duplicate decisions, completion/Stop race, invalid receipts and storage failure |
| H | **Incomplete**: one clean-wheel model journey repeated the multiple-tool-call failure |
| Task 24B overall | **Partial**: engineering/containment tests pass; the real sequential edit/test capability is not established |

Final application candidate: `74508f17dc608148d6db45019a7bdab8444ee0ff`.
Subsequent changes are documentation and an additional browser regression test;
application assets/settings did not change. Final assets SHA-256:
`0748e671db9029396ddfe469ffda0dd5ddd4a9d4198ff4346547943f2bff1927`.

| Check | Actual result |
| --- | --- |
| `python scripts/check_dev.py` | 376 passed, 28.69s pytest / **29.71s total**, lint/format/CLI/import/resources/fake workflow/pip check passed |
| `pnpm --dir frontend run check` and `run build` | Passed; browser-native assets |
| `pnpm --dir frontend test` | **10 passed in 12.9s**, actual Chrome with controlled API fixtures |
| `python scripts/check_wheel.py --web --live ...` | Passed, new GUI/base-only environments, real local answer `5`, package origins under wheel site-packages |
| Actual wheel GUI, text profile | Passed: `6 + 7 → 13`, 43 prompt / 3 completion tokens, 0.615s task wall time |
| Actual wheel GUI, scoped profile | Failed model gate; valid Apollo completion reporting parser rejection, no side effect |

Wheel: `alphaapollo-3.1.0.dev0-py3-none-any.whl`, SHA-256
`b4c8d5418953a41be2dc1fe33d237a97e69f0d5a46b4b137ec7fcb55ddd60ad1`.
It was built from the clean candidate above. Base-only imports and CLI help pass
without OpenAI, Torch or Node. No hosted model, fake response or direct server
probe is counted as real inference. Full training/robotics/CPU suites were not run.

Every live attempt is retained, including failures:

1. `browser-1`, candidate `bc2d3185`: the scoped model called `run_tests` instead
   of generating requested text. It waited for approval. The driver also found
   an operations-artifact refresh bug. No action was approved; GUI Stop settled
   the pending task. The refresh bug was fixed and regression-tested.
2. `browser-2`, `9b9f1d08`: text-profile Stop passed. Both edit/denial attempts
   tried editing README before reading; backend policy rejected them.
3. `browser-3`, `ac233385`: text Stop passed. After a read-first prompt correction,
   both tool journeys generated read/edit/test together in one response. Strict
   parsing rejected all calls. No tool was executed.
4. `browser-4`, final candidate: reduced read arguments and requested native
   `parallel_tool_calls=false`. Both journeys still produced three calls at once.
   The model reported: “The tool execution has been rejected due to the fact
   that it accepts exactly one tool call.” Contract/permissions were not weakened.
5. `browser-wheel-text` succeeded; `browser-wheel-actions` reproduced the same
   rejected three-call response. The requested patch/test was never applied.
6. `final-stop-recovery.json`, final application candidate: partial actual text,
   confirmed client Stop, then successful `17`. Server logs observed cancellation
   of task 790 followed by slot release/idle; a later `/slots` snapshot reported
   all four slots idle. These observations do not establish per-request GPU
   termination, so the application still reports backend outcome unknown.

All scoped fixture settings and immutable test hashes remained unchanged. No
transport/runner failure occurred in the settled final trials. The initial driver
timeout is retained separately from model failures. No browser console/network
failure was recorded. Desktop and 1,024px laptop viewport screenshots were visually
inspected, with no horizontal overflow; narrow 390px captures were also retained.
Chrome full-page stitched captures repeated some viewport content, so separate
viewport captures were used for visual review. Keyboard decisions, focus, literal
diff rendering, composer preservation and a false model-success claim beside a
failed test receipt were verified by controlled browser tests, not claimed as
successful live agent actions.

The live window was approximately 15 minutes, including UI waits and intervening
development, below the 45-minute cap. There were at most three edit/denial attempts
in the source checkout and one installed-wheel edit attempt; no larger model or
alternate provider was tried. Missing cancelled-response usage remains unknown.
Tiny-model output quality prevents completing C/D/H; a larger/new model requires
the user's explicit choice, not a silent fallback.

Raw evidence is under the machine-local `alphaapollo-local/evidence/stop-permissions-20261030`
cache directory, including `summary.json`, all `browser-*` reports/screenshots,
`tasks-1` through `tasks-4`, `final-stop-recovery.json`, server logs/manifests,
`post-run-slots.json`, fast/frontend logs, `wheel-manifest.json` and
`wheel-location.txt`. The latter points to the external disposable wheel tree.
These paths and raw machine provenance are not tracked. Task-owned GUIs were
stopped. Model-server cleanup was rejected twice by automatic approval review,
which did not accept the startup ownership evidence; explicit confirmation was
requested. `services-status.json` records the remaining loopback server and
closed GUI ports. No unrelated service was stopped.

Bundle 3 should consume existing operation IDs and settled/uncertain receipts,
preserve applied effects, and require reconciliation before any retry. It should
not presume the tiny model has completed Task 24's agentic gate. Resolving that
capability gap is an explicit prerequisite for claiming end-to-end recovery of
an approved edit/test workflow.

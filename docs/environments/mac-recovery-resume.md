# Local recovery and explicit read continuation (bundle 3)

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
```

Register `examples/local_inference/readonly_stream.yaml` with the existing
`workspace_manifest`, `artifact_path`, and `server_manifest` profile fields.
For example, after setting `EVIDENCE`, `MODEL`, and `SERVER_MANIFEST` to the
existing local locations:

```bash
export RECIPE_DIR="$PWD/examples/local_inference"
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["EVIDENCE"])
profile = {
    "id": "read", "name": "Local saved-read continuation",
    "recipe": str(Path(os.environ["RECIPE_DIR"]) / "readonly_stream.yaml"),
    "workspace_manifest": str(root / "fixture/workspace.json"),
    "artifact_path": os.environ["MODEL"],
    "server_manifest": os.environ["SERVER_MANIFEST"],
}
(root / "registry.json").write_text(json.dumps({"version": 1, "projects": [
    {"id": "local", "name": "Public recovery fixture", "profiles": [profile], "runs": []}
]}))
plan = json.loads((root / "fixture/acceptance.json").read_text())["fact"]
plan.update(profile_id="read", prompt="Read notes/aster.txt. Report the release token "
            "with its file path. Use read once.")
(root / "plan.json").write_text(json.dumps(plan))
PY
python -I -m alphaapollo.workbench --registry "$EVIDENCE/registry.json" \
  --state "$EVIDENCE/tasks" --port 8787 > "$EVIDENCE/service.log" 2>&1 &
GUI_PID=$!
```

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
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["EVIDENCE"])
report = json.loads((root / "browser-pause/browser-report.json").read_text())
assert report["passed"]
plan = json.loads((root / "plan.json").read_text())
plan["parent_id"] = report["tasks"][-1]["id"]
(root / "plan.json").write_text(json.dumps(plan))
PY
# Restart only the GUI process launched above; keep the existing model server.
kill -TERM "$GUI_PID"
wait "$GUI_PID"
python -I -m alphaapollo.workbench --registry "$EVIDENCE/registry.json" \
  --state "$EVIDENCE/tasks" --port 8787 > "$EVIDENCE/service-restarted.log" 2>&1 &
GUI_PID=$!
# Wait until the loopback page is ready before invoking the browser driver.
python - <<'PY'
import time, urllib.request
for attempt in range(40):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8787/", timeout=1):
            break
    except OSError:
        time.sleep(.25)
else:
    raise SystemExit("GUI did not become ready; inspect service-restarted.log")
PY
node frontend/live.mjs http://127.0.0.1:8787 "$EVIDENCE/browser-resume" resume-finish "$EVIDENCE/plan.json"
kill -TERM "$GUI_PID"
wait "$GUI_PID"
python scripts/check_wheel.py --web --live --constraints "$CONSTRAINTS" \
  --artifact-path "$MODEL" --server-manifest "$SERVER_MANIFEST"
```

Repeat the browser journey with the wheel interpreter from outside all checkouts,
using copied standalone recipes and fresh registered fixtures/state. Stop only
the GUI processes started for the experiment, using their retained process
handles or Ctrl-C; preserve unrelated and pre-existing model services.

## Validation record

Validated on 2026-10-30, application candidate
`e76e087e610ee10bd9378aad8f06df8f3774c63f` with a clean worktree. Subsequent
documentation-only commits do not change the measured application.
Mac mini: Apple M4, 16 GiB, macOS 26.5.2, native arm64 Python 3.14.6 in the reused
lightweight environment. No dependencies, model, backend or submodule pins changed.

The existing Qwen2.5-0.5B-Instruct Q4_K_M artifact is from
`Qwen/Qwen2.5-0.5B-Instruct-GGUF`, revision
`9217f5db79a29953eb74d5343926648285ec7e67`, checksum
`74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`.
The retained llama.cpp b11960/8642541b2 server reports alias
`qwen2.5-0.5b-instruct`; its startup log confirms Metal on Apple M4, 25/25 layers
offloaded. Serving settings remain context 8,192 across four slots (2,048 per
slot), four CPU threads, seed 0, output cap 256, `--jinja`, loopback port 8080.
Client concurrency is one, temperature 0, top-p 1, maximum output 256, HTTP timeout
60 seconds, no retries, four original turns, 180-second dispatch budget.
Paused read consumes one turn; continuation permits one fresh turn and zero tools.

| Acceptance | Outcome and evidence layer |
| --- | --- |
| Task 21 / A: reconnect during actual execution | Complete: real Chrome reload while real Qwen read task remained running |
| B: controlled interruption and partial evidence | Complete: first-read pause stops the actual worker; saved call/result remains readable after service restart |
| C: completion survives restart | Complete: completed child retained after another actual service restart; accepted-before-running crash also tested deterministically |
| Task 22 / D: no unnecessary repeat | Complete: child sends the exact saved conversation, one new response, no tool dispatch; spy executor regression rejects replay |
| E: confirmed scoped write | Complete as controlled actual-tool fixture: approved atomic write counter remains exactly one after restart; no model-driven edit claim |
| F: ambiguous write window | Complete as deterministic fault: crash after actual replace and counter, before receipt; uncertainty blocks retry/resume |
| G: identity changes | Complete as controlled fixtures: input/config/model/workspace/corrupt transcript and foreign boundary rejected before generation |
| H: explicit real GUI continuation | Complete: real model generated the read request, Apollo executed it, and child model answered from its genuine saved result |
| I: clean installed GUI | Complete: same read/reconnect/restart/Resume/retention journey from wheel site-packages with copied fixtures outside all checkouts |

| Check | Actual result |
| --- | --- |
| `python scripts/check_dev.py` | 402 passed; complete command 31.68 seconds |
| Runtime and repeated-workflow tests shown above | 171 passed in 0.70 seconds |
| `pnpm --dir frontend run check` | Passed; native assets and formatting |
| `pnpm --dir frontend test` | 12 passed in 14.0 seconds, real headless Chrome |
| `scripts/check_wheel.py --web --live ...` | Passed: resources, fake workflow, real local CLI output `5`, dependencies, GUI assets, base CLI without OpenAI/Torch/Node |
| Final editable browser journey | Passed in 8.97 seconds including browser/restarts/screenshots; parent `4d9fc0fc78fa47dda52b595c8185b517`, child `cc545a8a588348448e07adacbbd1dfee` |
| Final wheel browser journey | Passed in 9.19 seconds including browser/restarts/screenshots; parent `38ab03e432f841178c2f58a12ca35a28`, child `721d32b86df34bdb8d36e61406b1e7dd` |

Editable answer: “The release token for the notes/aster.txt file is ASTER-911E9564.”
Installed-wheel answer: “The release token for the notes/aster.txt file is
ASTER-0A6CADAB.” Both tokens were generated independently in the fixture and
absent from the user prompt. Each parent made one native `read`, with 685 prompt
and 24 completion tokens; child counts were 265/24 and 268/21 respectively.
Those are backend-provided counts, kept separately. No answer/format/truncation,
transport, runner, console or network failures occurred in these journeys.

Wheel: `alphaapollo-3.1.0.dev0-py3-none-any.whl`, SHA-256
`4592202ff3ef593d0be92681b0340db077017b6efafb9c4c62dbc36cc6e5bf79`.
Its manifest records clean candidate `e76e087e`; imports resolved to the separate
wheel environment's `site-packages/alphaapollo`, never the editable checkout.
Canonical child metadata contains parent ID, checkpoint digest, continuation
policy and effective limits; parent evidence is preserved separately.

All preliminary live attempts also succeeded and remain preserved. Final claims
use only `source-reviewed` and `wheel-reviewed`; earlier results were superseded
after status-copy, boundary-admission and legacy-ownership corrections. Four
source and two wheel browser journeys plus three single-request wheel CLI checks
stayed within the 45-minute live budget; one attempt per scenario per candidate.
This is correctness evidence, not a performance benchmark or cold-cache claim.
Controlled test failures during development exposed the workflow's one-based
iteration identity and were fixed; initial sandbox-only socket/process failures
were rerun with the required local test permissions.

Raw evidence is under the operator's local `alphaapollo-local/evidence/`
`recovery-resume-20261030` directory: summaries, all task/attempt records, original
tool results, canonical trajectories, lifecycle receipts, console/network reports,
and desktop/laptop screenshots. Machine-specific paths are intentionally absent
from this document. All GUI services started for these journeys exited cleanly.
The pre-existing shared model server was reused and remains running.

Not run: full CPU matrix on Python 3.10/3.13, training/robotics/simulators, hosted
providers, general write continuation or distributed execution. The previous
Task 24B tiny-model edit/test gate remains partial. GitHub search for
`recovery resume workbench` and the predecessor branch returned connector 422;
bounded authenticated Git PR-ref inspection found #630–#632 and no predecessor
implementation PR. Draft publication still requires working repository access.

## Bundle 4 handoff

Reuse the version-1 task status, attempt nonce/outcome receipt and inherited
execution lease. A paused first-read checkpoint binds the exact conversation and
identity; Resume creates a linked child with one answer and no tools. Preserve
the parent warning and all operation receipts. Unknown scoped effects stay
blocked; no automatic reconciliation or replay is implied.

Suggested follow-up, not implemented: offer an explicit pre-submit pause choice
so a person need not click during a short first generation. It would use the same
boundary marker and validation, with no additional execution mechanism.

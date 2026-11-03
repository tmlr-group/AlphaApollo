# Native streaming and read-only tools (tasks 19 / 24A)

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

Task 19 is verified for the existing llama.cpp backend. Task 24A is **partial**:
real calculation and file reading work, but Qwen2.5-0.5B did not reliably perform
the requested search → read → cited answer journey. The bundle is not fully
accepted. See [bundle 2 stopping and scoped permissions](mac-stop-permissions.md)
for Task 20 and Task 24B implementation, validation and remaining live-model gaps.

## Baseline and audit

This branch starts at PR [#631](https://github.com/tmlr-group/AlphaApollo/pull/631),
`d949c76b04e1e4812c0c8101dfc26b9cac571517`, containing #630 and #629.
The predecessor remained open and Draft, with no head drift at delivery.
This PR targets `codex/mac-workbench`; retarget after that dependency merges
and review the remaining diff. It does not modify architecture issue #626 or
RFC #627. Related open/closed searches used `streaming OR "tool call" OR
"read-only" OR workbench`; relevant prior work includes #162, #276 and #426.

| Requirement | Initial evidence | Bundle change |
| --- | --- | --- |
| Local model, environment, identity, packaging | Previous reports plus reusable model/environment; reverified through installed wheel | Reuse unchanged model/backend, digest semantics and canonical records |
| GUI lifecycle, origin protections, one worker, reconnect | #631 code/tests; rerun existing tests and real browser journey | Add observational progress to existing snapshots |
| Streaming | Synchronous production adapter only | Opt-in native chat chunks; final canonical response remains unchanged |
| Agent/tool loop and policy | Existing runtime, parser, catalog, bridge, Environment | Reuse the loop, grants, strict single-call parser and typed errors |
| Read-only native workspace | Existing file tools require trusted container workers, including broader operations | Small native executor using the same contracts over a verified file snapshot |
| Tool cards and real agentic evidence | Missing | Ordered expandable cards plus canonical trajectory links; model-quality limitation remains |

No engine, transcript schema, scheduler, model registry, training dependency or
Diana/Hebe integration was added. Existing text-only defaults remain one turn,
128 output tokens and nonstreaming. Pi tool source attribution is retained in
the adapted catalog. No upstream agent loop or frontend code was copied.

## Contracts and limits

`readonly_stream.yaml` uses the established Hydra recipe composition and
production `run_workflow` → `AlphaApolloAgentRuntime` → OpenAI-compatible adapter.
It enables streaming and `local_profile.mode: read_only_tools` explicitly.
The model produces native tool calls; partial arguments are display-only.
Only a complete, validated single call can reach `ExecutorToolBridge`.
Unknown tools, malformed/multiple calls and policy denials execute nothing.
The actual `role=tool` observation returns to the next model turn.

| Setting | Effective value / enforcement scope |
| --- | --- |
| Model | Official Qwen/Qwen2.5-0.5B-Instruct-GGUF; served `qwen2.5-0.5b-instruct` |
| Artifact | Revision `9217f5db79a29953eb74d5343926648285ec7e67`, Q4_K_M; SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db` |
| Backend | llama.cpp b11960 / `8642541b2`, `--jinja`, loopback 8080 |
| Context | Server 8192 total / 4 slots = 2048 per slot; profile requests/checks 2048 |
| Sampling | Temperature 0, top-p 1, seed 0, maximum 256 output tokens per turn |
| Admission | One input, one worker, client concurrency 1, at most 4 turns / 3 tool calls, 1024 reserved output tokens |
| Time | 60-second request timeout, zero retries; stop further dispatch after 180 seconds |
| Stream bounds | 256 KiB assembled response; 16,384 received chunks; elapsed check on each chunk plus socket timeout |
| Workspace | 1–32 registered UTF-8 regular files, 64 KiB each / 256 KiB total; verified SHA-256; no symlink components within the root |
| Tool output | 1024 bytes; read at most 100 lines, one-based offset; visible truncation/continuation notice |
| Calculation | Add/subtract/multiply/divide two finite operands within ±1e9; division by zero is an actual failed tool outcome |

Each Environment acquires an immutable, verified snapshot before generation.
Tool dispatch reads/searches that snapshot, not live changing files. Only the
operator registry supplies the root and hash manifest; browser/model inputs
cannot expand it. The executor binds the full execution context, rejects reused
call IDs and closes with the Environment. It performs no shell, eval, network
or filesystem-write operation. Existing file-tool source metadata is reused;
the broad container worker is deliberately not executed on the host.

This is a capability boundary, not a macOS memory sandbox. Per-client limits
do not control unrelated server clients or prove GPU parallel execution. A
timeout/disconnect does not prove server-side cancellation. Continuous chunks
are bounded, but a blocked read can last until its socket timeout. No new stop,
resume, cancellation or service-restart replay mechanism is claimed.

### Delivery mapping

The existing API envelope remains version 1. Additive `task.progress` has its
own `version: 1`, monotonically increasing `seq`, and ordered request snapshots.
The canonical task/request/group/sample and tool-call identities are retained.
During argument assembly, `(request_id, tool_index)` is the stable card key;
the finalized provider call ID is attached when available.

| Event | Meaning |
| --- | --- |
| `generation_started` | Actual provider call begins |
| `text_delta` | Native provider content fragment, not a split completed answer |
| `tool_arguments_delta` | Unvalidated argument fragment; never executable |
| `generation_completed` | Existing canonical generation-response projection |
| `turn_completed` | Existing canonical transition, recorded before notification |
| `generation_failed` | Partial stream; no fabricated completed response |

`progress.jsonl` is a bounded delivery journal; `progress.json` is an atomically
replaced snapshot. Neither drives execution nor replaces canonical
`trajectories.jsonl`, `workflow_results.jsonl` or `local-run.json`.
Identical delivery identities are ignored; conflicting identities are rejected.
Identical native text fragments remain real text: the backend provides no
independent replay ID for raw token chunks. SDK retries are disabled for streams.
Browser reconnect replaces the snapshot and never replays inference or sums
usage again. One polling loop runs at 100 ms while active, 500 ms idle, with the
existing bounded failure backoff. Full snapshots work without delta history.

Tool cards distinguish incomplete arguments, awaiting validation, completed,
failed, rejected and not-executed outcomes. They join both name and call ID to
canonical results. They do not invent an execution-start timestamp: the existing
Environment reports the settled transition. Known credential-shaped fields use
the existing sanitizer; arbitrary registered file content is still an explicit
display grant, not a promise of general secret detection. DOM text rendering
and the existing CSP/origin/cookie protections remain in place.

Observer errors cannot change the canonical result. Journal errors attempt to
publish an unavailable notice; if storage itself is unwritable even that marker
may be unavailable. Canonical evidence remains authoritative. Missing usage
stays unavailable. Partial output never establishes task completion.

## Reproduce

Reuse the approved interpreter and editable environment from
[the foundation guide](mac-local-development.md) and the existing model files.
No new package dependency is needed beyond the predecessor's `.[web]` install.
Run commands from this checkout with that environment active:

```bash
python -m pip install --no-deps -e '.[web]'
python -m pip check
python scripts/check_dev.py
cd frontend
pnpm install --frozen-lockfile
pnpm run check
pnpm run build
pnpm test
cd ..
```

Use the bounded launch/manifest/readiness procedure in
[mac-local-profiles.md](mac-local-profiles.md#reuse-and-start-the-verified-server),
adding `--jinja` to its `argv` and `jinja: True` to its `serving` record. The exact
backend command is:

```bash
"$SERVER" --model "$MODEL" --alias qwen2.5-0.5b-instruct \
  --host 127.0.0.1 --port 8080 --ctx-size 8192 --parallel 4 \
  --n-gpu-layers 99 --threads 4 --predict 256 --seed 0 --timeout 60 \
  --no-webui --verbosity 4 --offline --jinja
```

The official [function-calling documentation](https://github.com/ggml-org/llama.cpp/blob/b11960/docs/function-calling.md)
requires Jinja for the supported native template. Observed tool calls and
fragmented arguments, not the advertised flag, establish support here.
Keep the startup manifest immutable and confirm actual offload in the log.
Then create a **fresh** synthetic fixture and operator registry:

```bash
export WORKBENCH_EVIDENCE="$(mktemp -d /tmp/apollo-streaming-XXXXXX)"
python examples/local_inference/prepare_workspace.py "$WORKBENCH_EVIDENCE/fixtures"
export APOLLO_RECIPE="$PWD/examples/local_inference/readonly_stream.yaml"
# MODEL and EVIDENCE are set by the server-launch procedure above.
python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ['WORKBENCH_EVIDENCE'])
profile = dict(id='readonly', name='Qwen · read-only tools · streaming',
    recipe=os.environ['APOLLO_RECIPE'], artifact_path=os.environ['MODEL'],
    server_manifest=str(Path(os.environ['EVIDENCE']) / 'server.json'),
    workspace_manifest=str(root / 'fixtures/workspace.json'))
registry = dict(version=1, projects=[dict(id='local', name='Synthetic workspace',
                                        profiles=[profile], runs=[])])
(root / 'registry.json').write_text(json.dumps(registry, indent=2))
(root / 'registry.json').chmod(0o600)
PY
python -m alphaapollo.workbench --registry "$WORKBENCH_EVIDENCE/registry.json" \
  --state "$WORKBENCH_EVIDENCE/tasks" --port 8787
```

Open `http://127.0.0.1:8787`, choose the profile and use **Run task**. A useful
calculator prompt is `Use calculate to multiply 211 by 76. Explain the result.`
For bounded reading, explicitly request `path notes/aster.txt, offset 1, limit 10`.
Read/search results and model interpretation must be inspected separately.
The generated `acceptance.json` is the independent oracle, never model context.
The harmless forbidden canary is outside the registered root.

In another terminal, run actual Chrome acceptance (the destination must not exist):

```bash
node frontend/live.mjs http://127.0.0.1:8787 "$WORKBENCH_EVIDENCE/browser" \
  tools "$WORKBENCH_EVIDENCE/fixtures/acceptance.json"
python scripts/check_wheel.py --web --live \
  --artifact-path "$MODEL" --server-manifest "$EVIDENCE/server.json"
```

The full `tools` command currently exits nonzero for the model-quality gap in
scenario A. It preserves the report/screenshots and canonical task records.
Use a new evidence directory for every attempt. Do not turn that check off to
claim full acceptance.

The wheel command prints its disposable directory. Compose/copy
`readonly_stream.yaml` into that directory (or copy both it and `workflow.yaml`),
copy the registry and point its recipe at that standalone copy. Start the GUI
from that directory with `venv/bin/python -I -m alphaapollo.workbench`, a fresh
state directory and port 8790. Then:

```bash
node frontend/live.mjs http://127.0.0.1:8790 "$WORKBENCH_EVIDENCE/browser-wheel" \
  tools-wheel "$WORKBENCH_EVIDENCE/fixtures/acceptance.json"
```

This repeats the calculation through installed GUI controls. The browser driver
may run from this checkout; installed Apollo imports must originate in its own
`site-packages`, never source or inherited `PYTHONPATH`. Stop each foreground GUI
with Ctrl-C. Stop only the model PID retained by the launch procedure:
`kill "$SERVER_PID"`. Never act on a stale PID without checking its owner.

## Actual validation and all live outcomes

Machine: Apple M4 Mac mini, 16 GiB, native arm64, macOS 26.5.2; Python 3.14.6.
Reused llama.cpp b11960 and the artifact above. Startup-to-readiness: 0.776 s;
filesystem cache uncontrolled. Logs confirm Apple M4 Metal, 25/25 layers offloaded.
The source/template checksum, backend reports, artifact verification, effective
configuration and package origin are preserved in canonical local identity.
No loaded-weight attestation or exact unified-memory measurement is claimed.

Final application/profile candidate: `054acc86016574d0e50c0a3b93740a09eb1e9a35`,
clean at execution. Frontend asset digest:
`5e4f26bc234ee565c22214356edeb60d97ed97677ae007d4da8d537adf2845b0`.
Later documentation/tests do not replace these measured settings.

| Layer | Result |
| --- | --- |
| Offline fast suite | 337 tests plus dependency/lint/format/CLI/resources/fake workflow checks; 19.12 s total |
| Focused additional review | 146 generation/runtime tests passed; 142 additional non-HTTP checks passed |
| Browser fixtures | 7 passed in 11.8 s: partial cards, safe text, reconnect, unavailable progress, interrupted output, keyboard, history and existing controls |
| Real protocol probe | Native fragmented tool arguments observed; readiness/capability evidence only |
| A: search then read and cite | Incomplete: all three attempts stopped after grep; two misidentified a path/log entry as the token |
| B: calculation | Passed all three browser trials; final `211 × 76 → 16036` |
| C: missing file | Passed all three; `path_unavailable`, no execution attempt, truthful final explanation |
| D/E: native text and reload | Final trial passed; text lengths 35 → 110 before completion; same task, two request IDs, one calculator execution, no replay usage |
| Installed GUI | Calculation passed; actual wheel-origin request/tool/result/model-answer journey |

Attempt 1 (`9cd10fe5`): grep revealed the token but the model skipped the required
read; the longer prompt produced two tool calls, both rejected by the unchanged
strict parser. Attempt 2 (`a017f2cb`): grep returned only location information,
which the model misidentified as the token; the short calculator response
finished before the harness's reload assertion. Attempt 3 (`054acc86`): clearer
instructions and the 256-token ceiling preserved all limits; B/C/D/E passed,
A still failed. The requested 150-word response was only two sentences; that is
a model instruction-following failure, not a transport failure or truncation.

Two supplemental installed-GUI direct-read trials did not substitute for A.
First, the model chose offset 1024 for a two-line file, read an empty result and
invented token `0`. With explicit offset 1/limit 10, it genuinely read and quoted
the fresh unknown `ASTER-61F1F47C`, but cited the call ID rather than the file path.
The strict answer/citation check therefore remained failed. The tool card and
canonical trajectory contain the correct path, complete arguments and result.
No additional model or hosted provider was used. No unresolved transport/runner
failures or output-budget truncations occurred in these live task records.

Representative final task IDs:

- Search gap: `c621bca47e424d0fa4656eb5f291cec5`.
- Calculation: `0666cb0157ad496d920494e995240f97` (55 output tokens across two turns).
- Missing file: `abe4a16fb8fc41ab86bdea0332c235dc`.
- Streaming/reload: `e43da5a25695402580990414d2868d36` (70 output tokens, 1.103 s task wall time).
- Installed calculation: `d451fdfe41e14bdd923edc14691bf409`.
- Installed direct read with correct token / missing citation: `25304864d92f45b98681facf679f36d3`.

Fifteen GUI tasks total (12 main + 3 installed); all settled normally. Gates
judge model quality separately. Total summed generation service time was under
10 seconds, plus one direct capability probe and one wheel CLI inference. This
was far below the 45-minute inference budget; it is not a performance benchmark.
Every attempt, including harness and model failures, remains retained.

Wheel: `alphaapollo-3.1.0.dev0-py3-none-any.whl`, SHA-256
`da59c76459732b78436b3f2a491a154a09339b7a0142dea157618ea972c8f90a`.
The build manifest binds clean `054acc86`; installed `local-run.json` records
`editable=false`, Python in the wheel environment and imports under
`site-packages/alphaapollo`. Runtime Git revision remains null outside source.
The existing checker passed offline fake workflow/resources, live CLI inference,
installed assets/API, dependency consistency and separate base imports/CLI
without OpenAI or training packages.

Actual Chrome screenshots were inspected at 1440×1000, 1024×768 and 390×844.
Tool cards, errors and long text were readable; keyboard expansion and trajectory
artifact HTTP 200 were checked. No horizontal overflow or browser console/network
failures were observed in the final main run. Deterministic disconnect/race tests
remain distinct from actual reload. Full CPU, alternate Python, Learning,
Robotics, Bio and cross-repository suites were not run in this lightweight scope.

Raw evidence is outside Git under the existing local-model cache:
`evidence/streaming-tools-20261029/`: `tasks/`, `wheel-tasks/`, `browser-attempt-1/`
through `browser-attempt-3/`, `browser-wheel/`, both `browser-read-capability*/`,
startup manifests/logs, and retained wheel/check reports. Task-owned GUI/model
services are stopped at delivery; `services-stopped.json` records verification.

## Bundle 2 handoff

Reuse the versioned progress snapshot, canonical call/result identities,
`tool_projection`, expandable tool-card DOM and fresh fixture manifest.
Add side effects only through a separately scoped policy/approval boundary;
never widen this native read-only executor into arbitrary shell execution.
Keep the search/read/citation gap open. A larger-model trial needs an explicit
user model choice; engineering fixtures and successful arithmetic do not resolve
that model-capability gap.

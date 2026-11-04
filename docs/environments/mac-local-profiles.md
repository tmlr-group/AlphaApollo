# Measured local development profile (tasks 07–11)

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

This phase extends [#629](https://github.com/tmlr-group/AlphaApollo/pull/629)
at `ae56731de1536c16560f0b389ede327a18634f53`. That Draft PR was open at the audit;
this branch targets `codex/mac-local-inference-foundation`. After #629 merges,
retarget this PR to `main` and review the remaining diff. Do not merge or rewrite
the dependency. Architecture [#626](https://github.com/tmlr-group/AlphaApollo/issues/626)
and proposed [#627](https://github.com/tmlr-group/AlphaApollo/pull/627)
remain separate. This is developer measurement, not a new evaluation framework.

## Acceptance audit before implementation

| Task | Existing and verified | Focused addition |
| --- | --- | --- |
| 07 | One YAML recipe, production adapter, sampling/turn/timeout/concurrency settings | Opt-in `local_profile`, artifact declaration, explicit admission and effective settings |
| 08 | Machine/import doctor, readiness and response-contract tests | Optional Apollo probe, categorized failures, unknown accounting and recovery tests |
| 09 | Config digest, endpoint digest, request/batch timing, raw trajectories and local manifests | Artifact hash verification, server/template observations, package/revision record linked to each run |
| 10 | Real single, 20-input batch and timing evidence | Fixed ten-prompt, six-cell experiment with pilot, two repetitions and one deadline |
| 11 | Existing executor and adapter concurrency control, timeouts and cleanup | Opt-in ceilings, topology/input/output admission and queued-dispatch deadline |

The prior raw evidence contains 20 completed, nonempty trajectories, 18 exact
answers, two model-answer errors, and a clean-wheel real answer `5`; no unresolved
transport failures. The model file was rehashed against the prior checksum.
Python and dependencies were reused; no model/backend was downloaded. Optional
Diana, standalone Hebe and Core remain absent/unverified. No migration is implied.

## Select and inspect the profile

Use the existing [lightweight installer](mac-local-development.md#development-setup)
and `dev-light` environment. For an isolated worktree, repoint a dedicated
disposable environment with `python -m pip install --no-deps --no-build-isolation -e .`
only after confirming its dependency consistency. Preserve another worktree's
environment. The measured interpreter is native Python 3.14.6; support policy and
the full CPU 3.10/3.13 matrix are unchanged.

The established `examples/local_inference/workflow.yaml` is the selectable
profile. No second registry or configuration loader is introduced. Ordinary
recipes without `local_profile` keep their existing behavior. The local recipe
uses Qwen2.5-0.5B-Instruct Q4_K_M, llama.cpp b11960, greedy temperature 0, top-p 1,
seed 0, 128 output tokens, one turn, client concurrency 1, timeout 60 seconds,
zero retries and `http://127.0.0.1:8080/v1`. Overrides use the existing CLI:

```bash
python scripts/doctor.py --local-config examples/local_inference/workflow.yaml
python scripts/doctor.py --local-config examples/local_inference/workflow.yaml \
  --set runtimes.solver.options.sampling.max_tokens=256 \
  --set runtimes.solver.options.backend.options.max_concurrency=2
```

Inspection validates without contacting a server or downloading weights. A real
probe is explicit with `--probe-output`. Profile errors reject unsupported
backend/provider options, mismatched models, non-loopback URLs, credentials,
retries, tools, multi-step/ensemble/repeated/scored workflows and invalid limits.
SDK proxy inheritance and HTTP redirects are disabled for this profile; it has
no remote fallback. A separate ordinary recipe is an explicit remote choice.

## Reuse and start the verified server

Use the already downloaded model/backend from the prior setup guide. Do not
download them again. This experiment holds backend parallelism fixed at four
slots, total context 8,192 and per-slot context 2,048. Current official
[b11960 server documentation](https://github.com/ggml-org/llama.cpp/blob/b11960/tools/server/README.md)
was checked on 2026-10-29. `/props` is optional evidence, not a mandatory model-list
API; the real Apollo probe establishes readiness for generation.

The following starts one task-owned loopback server, refuses an occupied port,
retains its PID/arguments/version, and checks bounded readiness. Run in one shell:

```bash
export LOCAL_ROOT="$HOME/Library/Caches/alphaapollo-local"
export MODEL="$LOCAL_ROOT/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
export SERVER="$LOCAL_ROOT/backend/llama-b11960/llama-server"
export EVIDENCE="$(mktemp -d /tmp/apollo-profiles-XXXXXX)"
python - <<'PY'
import json, os, socket, subprocess, time, urllib.request
from pathlib import Path
root = Path(os.environ['EVIDENCE'])
with socket.socket() as sock:
    if sock.connect_ex(('127.0.0.1', 8080)) == 0:
        raise SystemExit('Port occupied: inspect its owner; do not replace it')
argv = [os.environ['SERVER'], '--model', os.environ['MODEL'], '--alias',
        'qwen2.5-0.5b-instruct', '--host', '127.0.0.1', '--port', '8080',
        '--ctx-size', '8192', '--parallel', '4', '--n-gpu-layers', '99',
        '--threads', '4', '--predict', '256', '--seed', '0', '--timeout', '60',
        '--no-webui', '--verbosity', '4', '--offline']
version = subprocess.run([argv[0], '--version'], capture_output=True, text=True, check=True)
started = time.monotonic()
with (root / 'server.log').open('x') as log:
    process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
record = {'pid': process.pid, 'argv': argv, 'stopped': False,
          'backend_version': (version.stdout + version.stderr).strip(),
          'serving': {'parallel': 4, 'ctx_size': 8192, 'predict': 256,
                      'threads': 4, 'n_gpu_layers_requested': 99}}
(root / 'server.json').write_text(json.dumps(record, indent=2))
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
try:
    for attempt in range(80):
        if process.poll() is not None:
            raise RuntimeError('Server exited; inspect server.log')
        try:
            with opener.open('http://127.0.0.1:8080/health', timeout=1) as response:
                if json.load(response).get('status') == 'ok':
                    break
        except OSError:
            pass
        time.sleep(.25)
    else:
        raise RuntimeError('Server readiness deadline exceeded')
    record['startup_to_ready_s'] = time.monotonic() - started
    (root / 'server.json').write_text(json.dumps(record, indent=2))
except Exception:
    process.terminate()
    process.wait(timeout=10)
    raise
PY
SERVER_PID="$(python -c 'import json,os; print(json.load(open(os.environ["EVIDENCE"]+"/server.json"))["pid"])')"
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
```

Confirm the actual device/layer offload in `server.log`. Passing GPU flags is
only a request. Startup measurement is process-to-readiness, not a claim of a
cold filesystem cache. Keep `server.json` unchanged during measurements; its
checksum binds the retained observation, not cryptographic server attestation.

## Real probe, single run, batch and wheel

```bash
P=runtimes.solver.options.backend.options.local_profile
python scripts/doctor.py --local-config examples/local_inference/workflow.yaml \
  --set "$P.artifact_path=$MODEL" --set "$P.server_manifest=$EVIDENCE/server.json" \
  --probe-output "$EVIDENCE/probe" > "$EVIDENCE/probe.json"
python -m alphaapollo.workflows.main --config examples/local_inference/workflow.yaml \
  --set "$P.artifact_path=$MODEL" --set "$P.server_manifest=$EVIDENCE/server.json" \
  --set "output.directory=$EVIDENCE/single"
python examples/local_inference/benchmark.py --artifact-path "$MODEL" \
  --server-manifest "$EVIDENCE/server.json" --output "$EVIDENCE/benchmark" \
  --budget-seconds 2700 --repetitions 2
python -m json.tool "$EVIDENCE/benchmark/summary.json"
cat "$EVIDENCE/benchmark/summary.md"
python -m pip freeze --exclude-editable > "$EVIDENCE/dependencies.txt"
python scripts/check_dev.py
python scripts/check_wheel.py --live --constraints "$EVIDENCE/dependencies.txt" \
  --artifact-path "$MODEL" --server-manifest "$EVIDENCE/server.json"
kill "$SERVER_PID"
trap - EXIT
```

Use fresh output directories. Inspect `local-run.json`, `workflow_results.jsonl`,
`trajectories.jsonl` and the existing incremental checkpoints. The wheel checker
copies the recipe, standalone checker and server manifest outside all checkouts;
`python -I` imports its installed package. It verifies local identity in the
real trajectory, module ownership/origins, CLI/resources, fake smoke and pip
consistency, and records wheel filename/checksum/source state. No source Python
is imported to perform that installed-wheel run.

## Identity and diagnostic interpretation

`local-run.json` reuses `config_digest` and records effective runtime settings,
interpreter, package origin, editable state, Git revision/dirty state and hardware.
Unknown Git information in an installed wheel stays null; `wheel-manifest.json`
links that package to its source revision and wheel checksum. Historical digest
semantics are preserved: endpoint is still represented by the adapter's endpoint
digest; new machine paths and monotonic deadlines do not alter config identity.
Sampling, client concurrency, artifact identity and configured caps do change it.

Existing trajectory `backend_metadata.local_identity` distinguishes declared
publisher/revision/quantization from a locally verified SHA-256, server-reported
model path/context/slots/template hash, and the saved server-manifest checksum.
The model's embedded tokenizer/template is bound by the verified GGUF checksum;
the server template hash records the template actually reported by `/props`.
A matching name is not proof of loaded weights. The local process log, launch
manifest, verified file and server-reported path provide correlation; remote
loaded-weights attestation remains unknown. No training provenance is invented.

Doctor messages omit exception bodies and private prompts. Transport, timeout,
unavailable model/route, rejected options, invalid response, configuration and
dispatch-budget failures are separate categories. Empty text or a missing or
conflicting response model fails this opted-in text-only profile. Generic adapter
response semantics remain unchanged. An incorrect nonempty answer is a quality
failure, not a readiness/transport failure. Missing usage remains unavailable;
an empty historical usage mapping is not converted to zero tokens.

## Limits and measurement scope

| Limit | Enforcement and scope |
| --- | --- |
| Client concurrency ≤4 | Existing adapter ThreadPoolExecutor per batch/backend object; not all clients of a server |
| Output ≤256; turns=1; timeout ≤60s; retries=0 | Configuration and request admission; output budget sent to server; SDK HTTP timeout is not a compute-cancellation guarantee |
| Inputs ≤128; reserved output ≤30,720 tokens | One workflow batch; experiment script additionally checks its entire pilot+matrix plan |
| Experiment dispatch budget ≤2,700s | Pilot and main share a monotonic deadline; queued workers check before HTTP dispatch; existing in-flight cleanup still waits |
| Context 2,048 per slot | Requested profile declaration; mismatch refused when `/props` reports context; actual enforcement belongs to server |
| RAM/GPU memory | No hard sandbox or predicted-memory enforcement; sampled server PID RSS is advisory |

Limits may be lowered, not raised above these development ceilings. The runner
keeps existing ordering and queue/cleanup behavior. HTTP timeout/disconnection
does not confirm server-side cancellation. A failed batch can contain requests
whose completion/accounting is unknown; retained checkpoints/logs are not
invented complete trajectories. Deadline exhaustion stops further dispatch,
not already accepted server work. No deliberate out-of-memory test is used.

The experiment validates all six configurations before its three-request pilot.
The default plan is ten fixed public fixtures × two repetitions × concurrency
1/2/4 × output budgets 128/256: 120 main requests, 123 including the pilot.
It reserves 23,808 maximum output tokens including the pilot. The pilot estimate
uses a 2× margin; repetitions can uniformly reduce to one before main dispatch,
with requested/executed counts retained in `plan.json`. Main cells never overlap
in separate processes. Incomplete cells and unknown outcomes are explicit.

Request service latency is dispatch-to-complete response, including HTTP/server
queue time. p95 is nearest rank and sample counts equal completed responses.
End-to-end throughput divides observed completions/tokens by workflow wall time,
including client creation and checksum verification; generation-window throughput
uses the existing batch timer and excludes that setup. Startup is separate.
No TTFT is reported because responses are non-streaming. Actual output tokens,
format/property checks, truncations and execution errors accompany costs.
Observed client overlap does not prove concurrent GPU execution. Server RSS
samples exclude any claim of exact physical unified/GPU memory use.

## Measured result on this Mac mini

Application candidate `95f2ab1c` was clean for the final real runs on 2026-10-29.
Hardware: Apple M4 Mac mini, 16 GiB, native arm64, macOS 26.5.2; Python 3.14.6.
The same official Qwen GGUF and llama.cpp b11960/`8642541b2` were reused.
The log confirms 25/25 layers offloaded to GPU; `/props` reports four slots,
2,048 tokens per slot and template SHA-256
`4e9918361c284a93880606d182d64da6a9fe97cdc1f5c5a78c1c8840444246fc`.
Process-to-ready time was 0.781 seconds with an uncontrolled warm filesystem
cache. The three-request pilot predicted 152.10 seconds with its 2× margin;
the full two-repetition plan was retained and saved before main dispatch.

| Output cap | Client concurrency | Completed | Workflow wall s | Requests/s | Generation-window requests/s | Service median / p95 s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1 | 20 | 3.754 | 5.33 | 6.03 | 0.034 / 0.721 |
| 128 | 2 | 20 | 2.666 | 7.50 | 9.06 | 0.056 / 0.924 |
| 128 | 4 | 20 | 2.717 | 7.36 | 9.02 | 0.090 / 0.915 |
| 256 | 1 | 20 | 3.982 | 5.02 | 5.67 | 0.035 / 0.739 |
| 256 | 2 | 20 | 2.593 | 7.71 | 9.28 | 0.057 / 0.901 |
| 256 | 4 | 20 | 2.579 | 7.76 | 9.39 | 0.090 / 0.895 |

Main wall time was **18.306 seconds**, or **20.209 seconds including pilot**.
All 120 main requests completed, with zero runner/transport errors and zero
reported truncations. Each cell reported 478 completion tokens and passed
14/20 exact/property checks; all 120 responses supplied token accounting.
Observed maximum client overlap was exactly 1/2/4 in the corresponding cells.
Server PID RSS peaked at 681,728 KiB across 71 samples; this is not exact physical
unified memory or GPU memory, and is not a per-cell memory comparison.

Outputs were identical across all cells/repetitions. Representative successes:
`2 + 3 → 5`, `7 × 6 → 42`, extraction `blue`, uppercase `HELLO`.
Every repetition had the same three strict-check failures:

- `Plant.` instead of exact `plant`: punctuation/case formatting failure.
- `Even` instead of exact `even`: case formatting failure.
- Integers stopped at 40 rather than 60: instruction completeness failure,
  finish reason `stop`, 111 generated tokens; not output-budget truncation.

The story met the deliberately simple word-count/keyword property; that check
does not certify narrative quality. Across main runs there were 24 formatting
failures and 12 instruction-completeness failures, separate from execution errors.
No response exceeded 111 completion tokens, so 256 did not exercise a larger
generated workload or improve these outcomes. This small ordered, warm-cache
experiment has only two repetitions, no randomized cell order or confidence
intervals, and supports no general hardware/model benchmark claim.

**Recommendation:** retain client concurrency 1 / output cap 128 for conservative
interactive development: it has the lowest observed median service latency.
Use concurrency 2 explicitly for batches: throughput improved over 1 in both
budgets. Concurrency 4 had no useful consistent gain over 2 (slightly worse at
128, approximately 0.6% better at 256), while increasing median latency. Keep
the hard development caps rather than treating the recommendation as a global
server admission controller.

The initial measurements at `40c02b7a` are retained separately and superseded by
the final run after a diagnostic correction. The final live failure injection
demonstrated unreachable endpoint, a wrong requested alias, an intentionally
tiny HTTP timeout, unsupported-options preflight, and recovery returning `5`.
llama.cpp answered the wrong-alias request using its loaded model; Apollo refused
the mismatch with the actionable `model_mismatch` diagnostic. The timed-out
request's server termination and token accounting remain unknown. No unrelated
service was disturbed. Invalid/empty responses, HTTP model-not-found/provider
rejection, absent model identity and missing usage were controlled SDK transport
tests, not claims about live backend failures.

The final application candidate passed **255 fast-suite tests**, plus lint,
format, dependency consistency, CLI, resource and fake-workflow checks, in
**4.13 seconds**. A failed constituent propagated nonzero during validation;
the existing explicit exit-7 contract remains covered. Prior phase's 20 saved
records remained readable with the current inspector. Compilation passed.
Full CPU/domain suites, other machines/backends/models and sibling integration
are outside this lightweight validation; unchanged broader requirements remain.

Raw `benchmark-final/plan.json`, per-cell JSON, `summary.json`/`summary.md`,
trajectories, diagnostics and the exact server manifest stay outside Git. The
delivery PR records their local locator, the final installed-wheel evidence and
cleanup result. The reproduction commands above recreate the same bounded plan.

## Task 12 handoff

The first read-only Alpha workbench can consume the existing result/trajectory
files, `local-run.json`, wheel manifest and experiment summary. Begin with a
static local reader showing origin, effective settings, declared versus verified
model identity, status, quality and accounting availability. Validate it against
complete, partial and historical records. Starting/stopping servers, dispatching
jobs, editing profiles and introducing a persistent service remain separate work.

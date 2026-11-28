# Jev selection for the KDA loop

`jev.py` connects Apollo's Jev decision bridge to this example's single-solver
KDA loop. `--adaptive` enables the per-round decisions described below. The
default mode exposes two choices: keep the Pi
conversation across rounds, or start fresh conversations while retaining the
workspace and supplying the previous frozen source and public feedback.

The model, prompts, two pinned skills, NCU tools, evaluator, timing protocol,
round count and per-round turn cap come from the operator's KDA configuration.
Jev cannot change them. This first menu does not introduce reviewer roles,
additional generation branches, adaptive round counts or history-window changes.
The default decision is made once before the first solver round. There is no implicit
fallback, retry or repeated sampling until a preferred option appears.

## Adaptive revision control

Add `--adaptive` to let Jev decide at each round boundary. This opt-in protocol
uses the same finite-menu bridge and native admission. The shared pipeline
applies each admitted choice:

| Decision | Effect |
| --- | --- |
| Continue or stop | Spend a remaining candidate round, or stop with an already officially correct candidate. |
| Parent | Use the latest frozen source, or restore the best correct source after a regression. Ties retain the earliest source. |
| Focus | Build a correctness baseline, repair, profile/optimize, or redesign. The chosen instruction enters the actual Pi prompt. |
| Context | Supply all attempts, or the latest two plus the best correct attempt. Raw history is always retained. |
| Conversation | Keep the same Pi session or close it and start fresh. Older parents and reduced context require fresh sessions. |

Jev receives the public task and aggregate correctness, status counts and search
rewards, not workload inputs, raw errors, evaluator paths or source files.
Solver model, thinking, sampling, turn cap, tools, pinned skills and evaluation
protocol stay fixed. `rounds` is a maximum; stopping records the actual count
and best producing source hash without resampling or rescoring. Infrastructure
errors abort rather than becoming failed candidates or automatic retries.

Without an explicit prompt profile, a retained conversation receives the newest
official feedback and revision objective; prior task/source/history remains in
that conversation rather than being appended again. A fresh conversation receives
the selected frozen history. Explicit prompt profiles keep their rendering contract.

Ordinary adaptive prompts use aggregate official feedback instead of repeating
per-workload UUIDs and successful timing rows. Numerical failures include measured
error magnitudes and the resolved official tolerances. Complete workload metrics
and traces remain in the saved records; this projection does not change scoring
or pass thresholds. Explicit prompt profiles retain their full feedback rendering.

Remove `history_window` in adaptive mode: Jev owns context selection. Use a new
run ID and workspace. Without `--execute`, only the initial decision is made;
later decisions require real scored feedback. Exported YAML describes a control
slice and is not a standalone adaptive launcher.

`decisions/round-NN/` retains menus, requests, raw responses, traces and receipts.
`policy/round-NN/decision.json` binds parent source and context IDs to execution;
`input.json` contains the applied prompt. There are at most five decision calls
per round, separately accounted from solver calls; singleton choices cost none.

### OpenAI-compatible decision service

Qwen chat completions are not System One. Use the explicit transport:

```sh
python examples/software/flashinfer_bench/workflow/jev.py /private/kda.json \
  --adaptive --execute --protocol openai --model qwen3.8-27b-fp8 \
  --endpoint http://127.0.0.1:19400/v1/chat/completions \
  --output /private/runs/jev-adaptive-001
```

This uses deployed Qwen as the decision model, not separately trained Jev weights.
Controller calls use strict JSON menus, temperature 0, a 1,024-token cap and
`enable_thinking: false`; Pi's solver settings remain unchanged. Admission
requires normal stop, matching model and in-menu bound answers. Raw wire and
normalized System One responses are both saved. No implicit transport fallback
or retries occur. Supply `JEV_API_KEY` outside agent sandboxes and Git.

## Select without starting the experiment

Use Apollo with the Jev bridge, Node.js 18+, and an existing KDA configuration.
This adapter reuses Apollo's Jev decision bridge without forking the graph
compiler or altering the decision protocol.

From the repository root:

```sh
python examples/software/flashinfer_bench/workflow/jev.py /private/kda.json \
  --model YOUR_DEPLOYED_JEV_MODEL \
  --endpoint http://YOUR_HOST:8000/v1/systemone \
  --output /private/runs/jev-selection-001
```

The endpoint must support the System One protocol. Supply its credential through
`JEV_API_KEY` if required. Selection uses a real decision-model request but does
not launch Pi, NCU or GPU scoring. The endpoint receives the public statement,
menu descriptions and constraints; task IDs and evaluation metadata remain local.

Relative KDA file/directory paths resolve against the caller's working directory,
as in `pipeline/apollo.py`, and are saved as absolute paths. A bare `pi_cli` command keeps
its PATH lookup; a path-valued command is made absolute. The adapter freezes the
task file and writes policy output below the new evidence directory. Other KDA
settings retain their meaning, including workspace and audit roots. Those roots
and the run ID must belong to the operator's new experiment.

## Execute through KDA

Add `--execute` to the same command, with a new output directory, after the normal
KDA model, isolation, skills, profiling and evaluation-worker preflight. This
calls `pipeline.apollo.run()` with the admitted selection. It uses `pipeline.apollo_session.make_runtime()`
and the original evaluation queue; it does not replace either implementation.

The exported `selection/run.yaml` describes the single-solver control selection.
It is **not a standalone KDA launcher**: the outer revision loop, skill mounting,
NCU composition and official evaluation remain owned by this adapter and the KDA
runner. Do not execute that YAML through the generic Workflow CLI to reproduce
the experiment. The adapter rejects any returned Workflow that differs from its
fixed contract except for the declared conversation choice.

`history_window` is rejected by this two-choice menu. Such a configuration would
need a separate menu with a compatible fresh-session-only contract. The existing
direct KDA launcher remains available for other operator-owned configurations.

## Evidence and failure behavior

Every invocation requires a new output directory:

- `source-config.json`, `task.json`: frozen local inputs. These can contain private
  deployment settings and must not be published or mounted into the agent sandbox.
- `public-task.jsonl`, `manifest.json`: public task projection and finite menu.
- `selection/`: original Jev requests/responses, usage, choice trace, YAML and status.
- `kda-config.json`, `receipt.json`: applied configuration, task/YAML/config hashes,
  conversation choice and unchanged round/turn allowances.
- `status.json`: `prepared` after selection, `completed` only after the requested
  KDA run completes, or `failed` with its stage and error type.
- `policy/`: unchanged KDA per-round source, trajectory, evaluation and status files.

The top-level directory is created privately. The Jev credential is not written
to evidence. Configurations may contain other credentials, so the whole evidence
directory remains operator-private. Missing provider usage stays null; do not
treat it as zero cost. Selection latency and usage remain separate from policy
cost and must be included in any later end-to-end comparison.

Invalid fixed configurations fail before a model request. Invalid, stale or
model-mismatched responses and uncertain timeouts preserve available evidence and
stop before KDA execution. Failed policy/evaluator work is retained and propagated;
it does not trigger another decision or a successful-looking fallback.

A settled native Pi reply with `stopReason=length` is recorded as `truncated`,
including reasoning-only output; it is not a provider rejection. This does not
establish a candidate submission. If the invocation produced neither visible
text nor tool calls, the KDA loop preserves its trajectory and stops before
evaluation. The previous source restored in a retained workspace must not be
scored again merely because a reasoning-only request exhausted its output budget.
Explicit provider errors, incomplete streams and extension failures remain errors.

## Controller regression checks

Before model work, verify CUDA **and Triton compilation/execution inside the
actual evaluation sandbox**. A successful `torch.ones(..., device="cuda")`
does not check Triton's host-tool dependencies. For example, omitting
`/sbin/ldconfig` or the read-only loader cache can break driver discovery after
ordinary CUDA allocation succeeds. Missing runtime tools are infrastructure
failures; preserve the failed evaluation and repair the environment before a
new run instead of asking the solver to repair its kernel.

Run NCU preflight separately. `ERR_NVGPUCTRPERM` means performance-counter access
is unavailable; successful CUDA scoring does not establish profiling support.
Record that capability in the run's environment description and communicate it
to the solver. Set `ncu_config: null` explicitly in the frozen run configuration
when operator preflight establishes unavailability. This omits both NCU tools
and their MCP server; the adaptive revision prompt directs the solver to existing
correctness and timing feedback instead. A missing or empty configuration remains
an error, and a nonempty NCU config path preserves the existing enabled behavior.
Do not claim an NCU-guided optimization result without successful
profiling evidence. Keep environment-repair diagnostic replays separate from
the original run and from the next frozen experiment.

In the documented Linux development environment with Node.js installed:

```sh
python -m pytest -q tests/integration/workflows/test_flashinfer_revision_decisions.py \
  tests/unit/workflows/test_decisions.py tests/unit/workflows/test_decision_pi.py \
  tests/unit/workflows/test_decision_task_binding.py \
  tests/unit/workflows/test_decision_transport.py
```

These exercise the actual Jev compiler, response admission and revision loop with
controlled model/runtime/scoring fixtures. They cover parent restoration, retained
sessions, reduced history, stop gating, operator cancellation and rejected replies.
They do not establish GPU correctness, profiling availability or optimization gains;
those require the separately frozen native Pi and official evaluator run.

## Deployment & Pi Feedback Revisions

> Current bounded KDA experiments use [the Diana pipeline](../README.md).
> The in-process Workflow example below is retained for framework integration
> checks and does not impose a native Pi turn cap; do not use it as the bounded
> experiment launcher.

This native Apollo Workflow follows the propose, evaluate, revise-with-feedback,
and best-candidate-selection loop (sequential feedback search per definition,
not population evolution). Up to five definitions may run active agents
concurrently while one shared verifier serializes GPU scoring.

Diana owns the reviewed inventory and official evaluator (requiring Diana commit
`76ebef988e303a236bd5683de5343cd65d4cc47c` or a compatible release); source
validation uses Core `16435f677648fb8239fe5eb8738fde25d385a419`. Direct's
prompt, admission rules, and baseline results are unaffected.

### Prepare and run

Use an approved Apollo/Core/Diana combination and the official FlashInfer extra
at Diana's pinned revision. Generate the complete reviewed dataset manifest with
Diana's inventory tool first without dropping dataset gaps or
hardware-incompatible workloads (`smoke10` selects ten definitions; `full`
selects the supported set only when Diana's full-stage gate passes).

Install the pinned **Pi 1.5.0** runtime and place its `node_modules/.bin` on
`PATH`:

```sh
npm ci --prefix alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime
```

Configure an OpenAI-compatible provider in a dedicated
`PI_CODING_AGENT_DIR/models.json` with `contextWindow: 131072` and a matching
`/tokenize` endpoint. Use `pi-runtime/models.example.json` and
`pi-runtime/settings.json` as deployment profiles (compaction
`reserveTokens: 16384`, `keepRecentTokens: 20000`) and pass credentials via
environment variables. The recipe requests `temperature: 1.0`, `top_p: 0.95`,
`seed: 0`, `thinking: medium`, native Pi
`samplingParams: {top_k: 20, reasoning_effort: medium}`, and
`context_limit: 131072`. For Qwen on Pi 1.5.0, keep model capability
`reasoning: true` with `supportsDeveloperRole: false`,
`thinkingFormat: chat-template`, and `chatTemplateKwargs: {enable_thinking: true}`
(Pi skips this branch when `reasoning: false`); capture live requests during
deployment to confirm provider enforcement. Always use a fresh run directory
when changing sampling or protocol settings.

```sh
export FLASHINFER_MODEL=YOUR_EXACT_MODEL_ID
export FLASHINFER_PI_PROVIDER=YOUR_PI_PROVIDER_NAME
export FLASHINFER_DATASET_ROOT=/absolute/path/to/dataset
export FLASHINFER_MANIFEST=/absolute/path/to/reviewed-manifest.json
python examples/software/flashinfer_bench/prepare.py \
  --config alphaapollo/configs/domains/software/flashinfer_bench/iterative.yaml \
  --output /absolute/path/to/new-run
python -m alphaapollo.workflows.main --config /absolute/path/to/new-run/run.yaml
```

Copy the recipe and enable `allow_execution: true` only inside an approved
isolated GPU evaluation environment with exactly one visible evaluation GPU
matching the manifest. Model-serving GPUs are accessed remotely through the
provider API (`execution.concurrency: 5` does not allocate ten GPUs). Official
evaluator limits remain unchanged and no agent wall-clock timeout is added here.

Preparation sets `execution.limit` to the prepared task count, which paired with
`samples: 1` and `execution.concurrency: 5` selects the per-task runner (one
independent Workflow per task, with the shared verifier serializing GPU scoring
in-process). Do not strip `execution.limit` to invoke the round-batched path;
separate launcher processes must coordinate GPU scoring through a shared
evaluation queue.

The default budget is ten rounds (one initial candidate plus nine revisions);
adjust `revision_budget` before preparation (`0` removes the revision edge).
`resume` and multiple samples are unsupported, and preparation refuses existing
output directories. Each round opens a fresh Pi conversation
(`reuse_session: false`) while preserving the task workspace
(`reuse_workspace: true`), passing `main.py`, the problem, previous candidate,
and official feedback into the next prompt. If another recipe explicitly enables
Pi conversation reuse, Apollo stores session state in a private temporary
directory outside the editable workspace (`--session` / `--session-dir`), cleans
it up on close, keeps `pi-audit/` separate for invocation audits, and fails if
session state, workspace, or system prompt drifts; sandbox launchers for that
mode must expose the session, project, and audit directories.

The selected contest protocol covers five definitions and 324 workloads; see
[Software settings](../../../../docs/domains/software/eval_setting.md). The
normal verifier stays strict. The independently operated evaluator owns GPU
allocation and scoring; the exploratory pipeline retains candidate-failure
feedback separately from official validity.

### Candidate, score, and turn-budget contracts

- `candidate_file: main.py` freezes UTF-8 file bytes and SHA256 before revision;
  the agent's final reply is never parsed as source.
- Only the public definition enters Pi inputs (no workloads, dataset paths,
  existing solutions, or evaluator artifacts). Because native file tools are not
  a security sandbox, isolate the worker from evaluator assets, credentials, and
  unrelated host data at deployment.
- Each round persists `candidate.py`, request identity, official `Solution`,
  original `Traces`, inventory, and evaluation evidence under `verifier/`, with
  agent traces under workflow histories and `pi-audit/`.
- Feedback exposes status categories and aggregate performance only (never raw
  workload inputs or reference outputs). Official correctness stays 0/1; search
  ranks all-correct candidates by geometric mean workload speedup, scores
  incorrect candidates at zero, treats incomplete evaluations as inconclusive,
  and fails finalization if a branch has no valid official evaluation.
- Ties retain the earlier candidate. Finalization reuses the producing step's
  saved evaluation without resampling or rescoring. All rounds evaluate on the
  same official workloads (no held-out/private final split); do not combine
  these search-set results with one-shot Direct accuracy.
- In the Diana pipeline, `pi.max_turns: 128` bounds each fresh Pi invocation
  separately from outer rounds and per-response token caps. Exhaustion records
  `truncated` with an attested turn-budget receipt and snapshots `main.py` for
  evaluation, while provider errors remain errors.

# FlashInfer-Bench workflow bindings

This directory binds the FlashInfer-Bench KDA loop to Apollo in two ways:

- **Jev selection** (`jev.py`): Apollo's Jev decision bridge chooses how the
  single-solver KDA loop runs, then optionally executes it. See
  [Jev selection for the KDA loop](#jev-selection-for-the-kda-loop).
- **In-process Workflow example** (`iterative.yaml`): a native Apollo Workflow
  kept for framework integration checks. It is not the bounded experiment
  launcher. See [Deployment & Pi Feedback Revisions](#deployment--pi-feedback-revisions).

Bounded KDA experiments use [the Diana pipeline](../README.md).

## Jev selection for the KDA loop

`jev.py` reuses Apollo's Jev decision bridge without forking the graph compiler
or changing the decision protocol. It has two modes:

| Mode | Flag | What Jev decides |
| --- | --- | --- |
| Default | - | Once, before the first solver round: keep the Pi conversation across rounds, or start a fresh conversation each round while keeping the workspace and supplying the previous frozen source and public feedback. |
| Adaptive | `--adaptive` | At every round boundary; see [Adaptive revision control](#adaptive-revision-control). |

Everything else comes from the operator's KDA configuration and Jev cannot
change it: the model, prompts, two pinned skills, NCU tools, evaluator, timing
protocol, round count and per-round turn cap. The default menu adds no reviewer
roles, extra generation branches, adaptive round counts or history-window
changes. There is no implicit fallback, retry or repeated sampling until a
preferred option appears.

### Select without starting the experiment

Requirements: Apollo with the Jev bridge, Node.js 18+, and an existing KDA
configuration. From the repository root:

```sh
python examples/software/flashinfer_bench/workflow/jev.py /path/to/kda.json \
  --model YOUR_DEPLOYED_JEV_MODEL \
  --endpoint http://YOUR_HOST:8000/v1/systemone \
  --output runs/jev-selection-001
```

Selection makes a real decision-model request but does not launch Pi, NCU or GPU
scoring. The endpoint receives the public statement, menu descriptions and
constraints; task IDs and evaluation metadata stay local.

| Option | Meaning |
| --- | --- |
| `config` (positional) | Existing operator-owned KDA JSON configuration. |
| `--output` | New private evidence directory (required; must not exist). |
| `--model` | Exact decision model identifier (required). |
| `--endpoint` | Full decision URL (required). |
| `--protocol` | `systemone` (default) or `openai`; see [below](#openai-compatible-decision-service). |
| `--api-key-env` | Environment variable holding the endpoint credential (default `JEV_API_KEY`). |
| `--timeout` | Decision request timeout in seconds (default 120). |
| `--execute` | Run the selected KDA configuration after selection. |
| `--adaptive` | Let Jev decide at each round boundary. |

Path handling:

- Relative KDA file and directory paths resolve against the caller's working
  directory, as in `pipeline/apollo.py`, and are saved as absolute paths.
- A bare `pi_cli` command keeps its `PATH` lookup; a path-valued command is made
  absolute.
- The adapter freezes the task file and writes policy output below the new
  evidence directory. Other KDA settings, including workspace and audit roots,
  keep their meaning; those roots and the run ID must belong to a new experiment.

### Execute through KDA

Add `--execute` to the same command, with a new output directory, after the
normal KDA model, isolation, skills, profiling and evaluation-worker preflight.
This calls `pipeline.apollo.run()` with the admitted selection, using
`pipeline.apollo_session.make_runtime()` and the original evaluation queue; it
replaces neither.

- The exported `selection/run.yaml` describes the single-solver control
  selection. It is **not a standalone KDA launcher**: the outer revision loop,
  skill mounting, NCU composition and official evaluation stay with this adapter
  and the KDA runner. Do not run that YAML through the generic Workflow CLI.
- The adapter rejects any returned Workflow that differs from its fixed contract
  except for the declared conversation choice.
- The default two-choice menu rejects `history_window`. Such a configuration
  needs a separate menu with a fresh-session-only contract; the direct KDA
  launcher remains available for other operator-owned configurations.

### Adaptive revision control

`--adaptive` uses the same finite-menu bridge and native admission; the shared
pipeline applies each admitted choice:

| Decision | Effect |
| --- | --- |
| Continue or stop | Spend a remaining candidate round, or stop with an already officially correct candidate. |
| Parent | Use the latest frozen source, or restore the best correct source after a regression. Ties retain the earliest source. |
| Focus | Build a correctness baseline, repair, profile/optimize, or redesign. The chosen instruction enters the actual Pi prompt. |
| Context | Supply all attempts, or the latest two plus the best correct attempt. Raw history is always retained. |
| Conversation | Keep the same Pi session or close it and start fresh. Older parents and reduced context require fresh sessions. |

What stays fixed and what Jev sees:

- Jev receives the public task and aggregate correctness, status counts and
  search rewards, not workload inputs, raw errors, evaluator paths or source
  files.
- Solver model, thinking, sampling, turn cap, tools, pinned skills and the
  evaluation protocol stay fixed.
- `rounds` is a maximum. Stopping records the actual count and the best
  producing source hash without resampling or rescoring.
- Infrastructure errors abort; they never become failed candidates or automatic
  retries.

Prompts:

- Without an explicit prompt profile, a retained conversation receives only the
  newest official feedback and revision objective (prior task, source and
  history are already in the conversation). A fresh conversation receives the
  selected frozen history.
- Ordinary adaptive prompts use aggregate official feedback instead of repeating
  per-workload UUIDs and successful timing rows. Numerical failures include
  measured error magnitudes and the resolved official tolerances. Complete
  workload metrics and traces remain in the saved records; scoring and pass
  thresholds are unchanged.
- Explicit prompt profiles keep their own rendering contract, including full
  feedback.

Operating rules:

- Remove `history_window`: Jev owns context selection, and the adapter rejects it.
- Use a new run ID and workspace.
- Without `--execute`, only the initial decision is made; later decisions need
  real scored feedback. The exported YAML describes a control slice and is not a
  standalone adaptive launcher.
- Each round makes at most five decision calls, accounted separately from
  solver calls; singleton choices cost none.

Per-round records: `decisions/round-NN/` keeps menus, requests, raw responses,
traces and receipts. `policy/round-NN/decision.json` binds the parent source and
context IDs to execution, and `input.json` holds the applied prompt.

### OpenAI-compatible decision service

Qwen chat completions are not System One, so select the transport explicitly:

```sh
python examples/software/flashinfer_bench/workflow/jev.py /path/to/kda.json \
  --adaptive --execute --protocol openai --model qwen3.8-27b-fp8 \
  --endpoint http://127.0.0.1:8000/v1/chat/completions \
  --output runs/jev-adaptive-001
```

- This uses the deployed Qwen as the decision model, not separately trained Jev
  weights.
- Controller calls use strict JSON menus, temperature 0, a 1,024-token cap and
  `enable_thinking: false`. Pi's solver settings are unchanged.
- Admission requires a normal stop, a matching model and in-menu bound answers.
- Both the raw wire response and the normalized System One response are saved.
- There is no implicit transport fallback or retry.
- Supply `JEV_API_KEY` outside agent sandboxes and Git.

### Evidence and failure behavior

Every invocation requires a new output directory, created privately:

| Path | Contents |
| --- | --- |
| `source-config.json`, `task.json` | Frozen local inputs. They can contain private deployment settings; never publish them or mount them into the agent sandbox. |
| `public-task.jsonl`, `manifest.json` | Public task projection and finite menu. |
| `selection/` | Original Jev requests and responses, usage, choice trace, YAML and status. |
| `kda-config.json`, `receipt.json` | Applied configuration; task, YAML and config hashes; conversation choice; unchanged round and turn allowances. |
| `status.json` | `prepared` after selection, `completed` only after the requested KDA run completes, or `failed` with its stage and error type. |
| `policy/` | Unchanged KDA per-round source, trajectory, evaluation and status files. |

- The Jev credential is never written to evidence. Configurations may contain
  other credentials, so keep the whole evidence directory operator-private.
- Missing provider usage stays null; do not treat it as zero cost. Selection
  latency and usage are recorded separately from policy cost and must be
  included in any end-to-end comparison.

Failures:

- Invalid fixed configurations fail before any model request.
- Invalid, stale or model-mismatched responses and uncertain timeouts keep the
  available evidence and stop before KDA execution.
- Failed policy or evaluator work is retained and propagated; it never triggers
  another decision or a successful-looking fallback.
- A settled native Pi reply with `stopReason=length` (including reasoning-only
  output) is recorded as `truncated`, not as a provider rejection, and does not
  count as a candidate submission. If the invocation produced neither visible
  text nor tool calls, the KDA loop keeps its trajectory and stops before
  evaluation; the previous source restored in a retained workspace is not scored
  again just because a reasoning-only request exhausted its output budget.
- Explicit provider errors, incomplete streams and extension failures remain
  errors.

### Environment preflight

Before any model work:

1. **CUDA and Triton.** Verify CUDA *and Triton compilation/execution inside the
   actual evaluation sandbox*. A successful `torch.ones(..., device="cuda")` does
   not check Triton's host-tool dependencies: omitting `/sbin/ldconfig` or the
   read-only loader cache, for example, can break driver discovery after CUDA
   allocation succeeds. Missing runtime tools are infrastructure failures: keep
   the failed evaluation and repair the environment before a new run instead of
   asking the solver to repair its kernel.
2. **NCU.** Run the NCU preflight separately. `ERR_NVGPUCTRPERM` means
   performance counters are unavailable; successful CUDA scoring does not prove
   profiling support. Record the capability in the run's environment description
   and tell the solver.
   - When profiling is unavailable, set `ncu_config: null` explicitly in the
     frozen run configuration. This omits both NCU tools and their MCP server,
     and the adaptive revision prompt points the solver to correctness and
     timing feedback instead.
   - A missing or empty `ncu_config` is an error; a nonempty path keeps NCU
     enabled.
   - Do not claim an NCU-guided optimization result without successful profiling
     evidence.

Keep environment-repair diagnostic replays separate from the original run and
from the next frozen experiment.

### Controller regression tests

On Linux with Node.js installed:

```sh
python -m pytest -q tests/integration/workflows/test_flashinfer_revision_decisions.py \
  tests/unit/workflows/test_decisions.py tests/unit/workflows/test_decision_pi.py \
  tests/unit/workflows/test_decision_task_binding.py \
  tests/unit/workflows/test_decision_transport.py
```

These exercise the real Jev compiler, response admission and revision loop with
controlled model, runtime and scoring fixtures. They cover parent restoration,
retained sessions, reduced history, stop gating, operator cancellation and
rejected replies. They do not establish GPU correctness, profiling availability
or optimization gains; those need a separately frozen native Pi and official
evaluator run.

## Deployment & Pi Feedback Revisions

> This in-process Workflow example is kept for framework integration checks. It
> does not impose a native Pi turn cap; do not use it as the bounded experiment
> launcher. Bounded KDA experiments use [the Diana pipeline](../README.md).

The native Apollo Workflow runs a propose, evaluate, revise-with-feedback and
best-candidate-selection loop: sequential feedback search per definition, not
population evolution. Up to five definitions may run active agents concurrently
while one shared verifier serializes GPU scoring.

Ownership and compatibility:

- Diana owns the dataset inventory and official evaluator (Diana commit
  `76ebef988e303a236bd5683de5343cd65d4cc47c` or a compatible release).
- Source validation uses Core `16435f677648fb8239fe5eb8738fde25d385a419`.
- This example does not change the Direct baseline's prompt, admission rules or
  results.

### Prepare and run

1. Install compatible Apollo, Core and Diana versions
   ([INSTALL.md](../../../../docs/INSTALL.md)) and Diana's official FlashInfer
   extra.
2. Generate the complete dataset manifest with Diana's inventory tool, without
   dropping dataset gaps or hardware-incompatible workloads. `smoke10` selects
   ten definitions; `full` selects the supported set only when Diana's
   full-stage gate passes.
3. Install the pinned **Pi 1.5.0** runtime and put its `node_modules/.bin` on
   `PATH`:

   ```sh
   npm ci --prefix alphaapollo/configs/domains/software/flashinfer_bench/pi-runtime
   ```

4. Configure an OpenAI-compatible provider in a dedicated
   `PI_CODING_AGENT_DIR/models.json` with `contextWindow: 131072` and a matching
   `/tokenize` endpoint (see [Pi model settings](#pi-model-settings)). Pass
   credentials through environment variables.
5. Copy the recipe and set `allow_execution: true` only inside an isolated GPU
   evaluation environment with exactly one visible evaluation GPU matching the
   manifest.
6. Prepare and run:

   ```sh
   export FLASHINFER_MODEL=YOUR_EXACT_MODEL_ID
   export FLASHINFER_PI_PROVIDER=YOUR_PI_PROVIDER_NAME
   export FLASHINFER_DATASET_ROOT=/absolute/path/to/dataset
   export FLASHINFER_MANIFEST=/absolute/path/to/manifest.json
   python examples/software/flashinfer_bench/prepare.py \
     --config alphaapollo/configs/domains/software/flashinfer_bench/iterative.yaml \
     --output /absolute/path/to/new-run
   python -m alphaapollo.workflows.main --config /absolute/path/to/new-run/run.yaml
   ```

Always use a fresh run directory when changing sampling or protocol settings.

### Pi model settings

| Setting | Value | Source |
| --- | --- | --- |
| `temperature`, `top_p`, `seed` | `1.0`, `0.95`, `0` | recipe `session.sampling` |
| `thinking` | `medium` | recipe `session` |
| `context_limit` | `131072` | recipe `session` |
| `samplingParams` | `{top_k: 20, reasoning_effort: medium}` (native Pi) | `pi-runtime/models.example.json` |
| Qwen capability | `reasoning: true`, `supportsDeveloperRole: false`, `thinkingFormat: chat-template`, `chatTemplateKwargs: {enable_thinking: true}` | `pi-runtime/models.example.json` |
| Compaction | `reserveTokens: 16384`, `keepRecentTokens: 20000` | `pi-runtime/settings.json` |

Use `pi-runtime/models.example.json` and `pi-runtime/settings.json` as
deployment profiles. For Qwen on Pi 1.5.0 keep `reasoning: true`: Pi skips the
chat-template thinking branch when `reasoning: false`. Capture live requests
during deployment to confirm the provider enforces these settings.

### Execution limits

- Model-serving GPUs are reached remotely through the provider API;
  `execution.concurrency: 5` does not allocate ten GPUs.
- Official evaluator limits are unchanged and no agent wall-clock timeout is
  added.
- Preparation sets `execution.limit` to the prepared task count. With
  `samples: 1` and `execution.concurrency: 5`, this selects the per-task runner:
  one independent Workflow per task, with the shared in-process verifier
  serializing GPU scoring. Do not strip `execution.limit` to get the
  round-batched path; separate launcher processes must coordinate GPU scoring
  through a shared evaluation queue.
- The default budget is ten rounds (one initial candidate plus nine revisions).
  Change `revision_budget` before preparation; `0` removes the revision edge.
- `resume` and multiple samples are unsupported, and preparation refuses an
  existing output directory.

Sessions and workspaces:

- Each round opens a fresh Pi conversation (`reuse_session: false`) in the same
  task workspace (`reuse_workspace: true`). The next prompt receives `main.py`,
  the problem, the previous candidate and official feedback.
- If another recipe enables Pi conversation reuse, Apollo stores session state in
  a private temporary directory outside the editable workspace
  (`--session` / `--session-dir`) and cleans it up on close. `pi-audit/` stays
  separate for invocation audits. The run fails if session state, workspace or
  system prompt drifts. Sandbox launchers for that mode must expose the session,
  project and audit directories.

The selected contest protocol covers five definitions and 324 workloads; see
[Software settings](../../../../docs/domains/software/eval_setting.md). The
normal verifier stays strict. The independently operated evaluator owns GPU
allocation and scoring; the exploratory pipeline keeps candidate-failure feedback
separate from official validity.

### Candidate, score, and turn-budget contracts

- `candidate_file: main.py` freezes UTF-8 file bytes and SHA256 before revision;
  the agent's final reply is never parsed as source.
- Only the public definition enters Pi inputs (no workloads, dataset paths,
  existing solutions or evaluator artifacts). Native file tools are not a
  security sandbox, so isolate the worker from evaluator assets, credentials and
  unrelated host data at deployment.
- Each round persists `candidate.py`, request identity, official `Solution`,
  original `Traces`, inventory and evaluation evidence under `verifier/`, with
  agent traces under workflow histories and `pi-audit/`.
- Feedback exposes status categories and aggregate performance only, never raw
  workload inputs or reference outputs.
- Official correctness stays 0/1. Search ranks all-correct candidates by
  geometric-mean workload speedup, scores incorrect candidates at zero, treats
  incomplete evaluations as inconclusive, and fails finalization if a branch has
  no valid official evaluation.
- Ties retain the earlier candidate. Finalization reuses the producing step's
  saved evaluation without resampling or rescoring.
- All rounds evaluate on the same official workloads (no held-out or private
  final split); do not combine these search-set results with one-shot Direct
  accuracy.
- In the Diana pipeline, `pi.max_turns: 128` bounds each fresh Pi invocation
  separately from outer rounds and per-response token caps. Exhaustion records
  `truncated` with an attested turn-budget receipt and snapshots `main.py` for
  evaluation; provider errors remain errors.

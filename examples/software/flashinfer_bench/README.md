# FlashInfer-Bench with Pi feedback revisions

This native Apollo Workflow follows the ALE example: propose a file, evaluate,
revise with feedback, and select the best saved candidate. It is sequential
feedback search per definition, not population evolution. Ten definitions may
have active agents concurrently; one shared verifier serializes GPU scoring.

Diana owns the reviewed inventory and official evaluator. This example requires
Diana commit `76ebef988e303a236bd5683de5343cd65d4cc47c` (PR #239) or a compatible
release containing that FlashInfer integration. It does not change Direct's
prompt, admission rules or baseline results. The source-development validation
combination uses Core `16435f677648fb8239fe5eb8738fde25d385a419`.

## Prepare and run

Use an approved Apollo/Core/Diana combination and the official FlashInfer extra
at Diana's pinned revision. Prepare the complete, reviewed dataset manifest with
Diana's inventory tool first. Do not drop dataset gaps or hardware-incompatible
workloads to make the run appear complete. `smoke10` selects ten definitions;
`full` selects the supported set only when Diana's full-stage gate passes.

Configure the Pi provider in a dedicated `PI_CODING_AGENT_DIR/models.json`. Use
an OpenAI-compatible endpoint with the intended model identity, a context window
large enough for the request and `maxTokens: 131072`.
For Qwen on Pi 0.85.1 use `reasoning: true` (model capability) and the Pi
model compatibility settings
`supportsDeveloperRole: false`, `thinkingFormat: chat-template`,
`chatTemplateKwargs: {enable_thinking: false}`, with `thinking: off` in the
recipe. Pi skips this compatibility branch when `reasoning: false`, so that
capability flag must remain true even when thinking is disabled. The actual model requests must be
captured during deployment to verify these settings. `thinking: off` in the
recipe is not evidence that an arbitrary provider honors that instruction.

```sh
export FLASHINFER_MODEL=YOUR_EXACT_MODEL_ID
export FLASHINFER_PI_PROVIDER=YOUR_PI_PROVIDER_NAME
export FLASHINFER_DATASET_ROOT=/absolute/path/to/dataset
export FLASHINFER_MANIFEST=/absolute/path/to/reviewed-manifest.json
python examples/software/flashinfer_bench/prepare.py \
  --config examples/software/flashinfer_bench/config_iterative.yaml \
  --output /absolute/path/to/new-run
python -m alphaapollo.workflows.main --config /absolute/path/to/new-run/run.yaml
```

Copy the recipe and set `allow_execution: true` only in an approved isolated
GPU evaluation environment. Pin exactly one visible evaluation GPU matching the
manifest. Model-serving GPUs are separate resources accessed through the
provider API; concurrency 10 does not allocate ten GPUs. Inference can use an
existing shared service. Kernel performance measurements require controlled GPU
load. Official evaluator defaults are unchanged; this recipe adds no agent
wall-clock timeout. Upstream evaluator limits still apply.

The default budget is one initial candidate and three revisions. Change
`revision_budget` before preparation to select another budget; the Workflow edge
interpolates the same value. A zero revision budget removes the revision edge.
`resume` and multiple samples are not supported by this example. Preparation
refuses an existing output directory. Preserve failures and use a new directory
for an explicitly authorized new attempt.

Pi continuation uses an explicit session UUID and a private session directory
outside the editable workspace. This prepared recipe retains conversations under
`pi-audit/`. Without an audit directory, the session uses a private temporary
directory removed on close. Missing session state fails instead of silently
creating a fresh conversation. The system prompt and workspace cannot change
within a retained session. Default Pi callers remain ephemeral.

Sandbox launchers must make the explicit `--session-dir` available to Pi in
addition to its project and per-call audit directory. Moving the conversation
protects it from ordinary project cleanup; it is not a security boundary against
tools deliberately accessing runtime paths. Pi 0.80.10 exposes the required
`--session-id` / `--session-dir` interface; see the
[validation record](../../../docs/validation/2026-11-16-flashinfer-pi.md) for
actually exercised versions and outstanding live validation.

## Candidate and score contracts

- `candidate_file: main.py` freezes UTF-8 file bytes and their SHA256 before
  revision. The agent's final reply is not parsed as source.
- Only the public definition is sent to Pi. Workloads, dataset paths, existing
  solutions and evaluator artifacts are not included in its inputs. Native file
  tools are not a security sandbox: isolate the worker from evaluator assets,
  credentials and unrelated host data at deployment.
- Every round retains `candidate.py`, request identity, official Solution,
  original Traces, inventory and evaluation evidence under `verifier/`.
  Workflow histories and `pi-audit/` retain the agent interactions.
- Feedback exposes status categories and aggregate performance, not raw workload
  inputs or reference outputs. The official correctness score remains 0/1.
- Search ranks all-correct candidates by geometric mean workload speedup;
  officially scored incorrect candidates rank at zero. An incomplete evaluation
  is inconclusive, never a measured zero. A branch with no valid official
  evaluation fails finalization.
- Ties retain the earlier candidate. Finalization resolves the exact producing
  agent result from Workflow history and reuses its saved evaluation. It does not
  resample or rescore to select a favorable measurement.
- All rounds use the same official workloads. There is **no held-out/private
  final split** claimed here, and selected performance is a search-set result.

This is a separate agent protocol. Do not combine its results with one-shot
Direct accuracy or claim an improvement until both protocols have real official
results at their recorded budgets.

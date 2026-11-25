> Current bounded KDA experiments use [the Diana pipeline](diana_pipeline/README.md).
> The Workflow example below is retained for framework integration checks; it does
> not impose a native Pi turn cap. Do not use it as the bounded experiment launcher.

# FlashInfer-Bench with Pi feedback revisions

This native Apollo Workflow follows the ALE example: propose a file, evaluate,
revise with feedback, and select the best saved candidate. It is sequential
feedback search per definition, not population evolution. Five definitions may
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
large enough for the request and `contextWindow: 131072`.
Install the exact **Pi 1.5.0** runtime with `npm ci --prefix examples/software/flashinfer_bench/pi-runtime`. Add its `node_modules/.bin` to `PATH`. The recipe requests temperature 1.0, top-p 0.95 and seed 0 with `thinking: medium`. The model profile uses native Pi `samplingParams: {top_k: 20, reasoning_effort: medium}`; `context_limit: 131072` allocates the remaining context to ordinary generation. The provider must expose the matching `/tokenize` endpoint.
Use a new run directory when changing sampling settings; preserve historical
configs and do not combine candidates generated under different settings into
one matched run.
For Qwen on Pi 1.5.0 use `reasoning: true` (model capability) and the Pi
model compatibility settings
`supportsDeveloperRole: false`, `thinkingFormat: chat-template`,
`chatTemplateKwargs: {enable_thinking: true}`, with `thinking: medium` in the
recipe. Pi skips this compatibility branch when `reasoning: false`, so that
capability flag must remain true for the chat-template thinking switch. The actual model requests must be
captured during deployment to verify these settings. `thinking: medium` in the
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
provider API; concurrency 5 does not allocate ten GPUs. Inference can use an
existing shared service. Kernel performance measurements require controlled GPU
load. Official evaluator defaults are unchanged; this recipe adds no agent
wall-clock timeout. Upstream evaluator limits still apply.

Preparation sets `execution.limit` to the prepared task count. Together with
`samples: 1` and `execution.concurrency: 5`, this selects the existing per-task
runner: one complete Workflow per task, progressing independently. FlashInfer's
own verifier serializes scoring across these instances in the same process.
Do not remove `execution.limit` and call the batch Workflow primitive directly;
that selects the round-batched path instead. Separate launcher processes must
use one shared evaluation queue to serialize their GPU work.

The default budget is ten rounds: one initial candidate and nine revisions. Change
`revision_budget` before preparation to select another budget; the Workflow edge
interpolates the same value. A zero revision budget removes the revision edge.
`resume` and multiple samples are not supported by this example. Preparation
refuses an existing output directory. Preserve failures and use a new directory
for an explicitly authorized new attempt.

Each round starts a fresh Pi conversation (`reuse_session: false`) while retaining
the task's workspace (`reuse_workspace: true`). The next round inherits `main.py`
and receives the problem, previous candidate and official evaluation feedback in
its prompt. Earlier conversation history is not resumed. Other tasks use separate
workspaces. Use a new prepared run directory when changing this protocol; preserve
existing configurations and results.

If another recipe explicitly enables Pi conversation reuse, Apollo stores the
conversation in a private temporary directory outside the editable workspace,
passes its exact file with `--session` and its directory with `--session-dir`,
and removes that directory on session close. `pi-audit/` stores invocation audit
evidence; it is not the retained conversation directory. Missing or changed
conversation state fails instead of silently starting a new conversation, and
the workspace and system prompt must remain the same within a retained session.

Sandbox launchers for that optional mode must expose the explicit session
directory as well as the project and per-call audit directory. Keeping session
state outside the project protects it from ordinary project cleanup; it does
not prevent tools deliberately accessing runtime paths. These storage details
do not enable conversation reuse in the fresh-round recipe above.

Use `pi-runtime/models.example.json` and `pi-runtime/settings.json` as deployment
profiles; supply credentials via the named environment variable. Compaction uses
reserve16384/keepRecent20000. The selected contest protocol has five definitions
and 324 workloads; see [Software settings](../../../docs/domains/software/eval_setting.md).
The normal verifier stays strict. The optional [evaluation queue](evaluation_queue/README.md)
contains the explicit candidate-failure continuation and qpool policy used by
this exploratory evolving experiment; these are not silently enabled globally.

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

### Pi generation budget

The Diana pipeline sets `pi.max_turns: 128` for each fresh Pi invocation.
This bounds the native model/tool loop separately from the ten outer evaluation
rounds and the per-response token limit. On exhaustion, the adapter records
`truncated` with an attested turn-budget receipt and snapshots `main.py` for
evaluation. Provider errors remain errors; they are not converted into budget stops.
The option is opt-in and does not change other external-agent recipes.

## Explicit three-seed experiment tools

See [EXPERIMENT_TOOLS.md](EXPERIMENT_TOOLS.md) for the opt-in official prompt
profile, independent seeds, single remote evaluator, baseline replay and curves.
Existing default configuration remains unchanged.

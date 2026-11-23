# Bio Evaluation Settings

[eval_setting.yaml](eval_setting.yaml) indexes the Bio launchers and specifies the draft six-method comparison with five PerturbHD baselines and two replicate references. The runnable profiles each have their own configuration.

## Runnable profiles

| Workflow | Launcher configuration | Behavior |
|---|---|---|
| K562 frozen ranking | [Frozen ranking YAML](../../../examples/bio/configs/frozen_ranking_k562.yaml) | Pi 1.5.0 with Qwen/vLLM at `medium`. Bind three official TEST splits to frozen evidence and TRAIN mappers. The example enables audit and disables Evo2. |
| Multi-round Gene Discovery | [Qwen Gene Discovery YAML](../../../examples/bio/configs/gene_discovery_qwen.yaml) | Pi with Qwen/vLLM. The runtime can run STATE rounds and apply the configured Diana evaluation protocol. Pi audit and Diana evidence export are optional. |
| Agent-only | [Qwen Agent-only YAML](../../../examples/bio/configs/agent_only_qwen.yaml) | Pi with Qwen/vLLM on public task inputs and permitted tools. Writes a validated `solution.json` for downstream scoring. |

The [workflow settings editor](../../../examples/bio/README.md#workflow-settings-editor) reads the launcher configurations and exports YAML for the selected launcher. For K562 frozen ranking, the example database weights are **0 / 0.10 / 0.025** for splits 1–3. The runner reads the bound evidence bank and projects it through the frozen mappers. It seals the 150 TEST predictions before opening the effects for Diana grading. See the [artifact requirements and validation command](../../../examples/bio/README.md#run-the-frozen-k562-ranking).

## Recorded dynamic STATE comparisons

The zero-shot VC64 comparisons use Pi 1.5.0, Qwen/vLLM at `medium`, and a split-local TRAIN mapper. Each cell line shares its initial STATE evidence between STATE-only and Apollo. STATE generates 64 cells per candidate with 64 paired controls. Pi can request up to three fresh appends per task, with up to five candidates and 64 new cells per candidate in each call. Apollo merges QC-passing deltas by cell count before applying the frozen mapper. Evo2 is disabled.

| Run | Apollo database weights by split | Scoring population |
|---|---|---|
| K562 dynamic VC64 | `0.10 / 0.10 / 0.20` | Complete 502-candidate TEST axis. Unsupported candidates share a score below supported candidates. |
| RPE1, HepG2 and Jurkat dynamic VC64 | `0 / 0 / 0` | STATE-supported TEST candidates. Hit labels come from the full TEST axis. The scored subset determines the budget and recall denominator. |

The database exclusion audit covered K562. Compare each dynamic run with its paired STATE-only baseline on the same scoring population. To measure the effect of appending, compare the initial and final rankings from the same frozen mapper. These recorded settings apply to the dynamic STATE runs. Use the runnable profiles above for the launchers in this repository.

## Evaluation sets for the six-method comparison

One **episode** ranks every candidate for one `(cell, official split, Hallmark, method, generation seed)`.

| Setting | Development Set | Test Set |
|---|---|---|
| Data | [Dev10](references/dev10/dataset.yaml) only | Full official PerturbHD |
| Cells | K562, RPE1, HepG2, Jurkat; start with K562 | Same four cells |
| Official splits | **1** | **1, 2, 3** |
| Hallmarks per cell–split | Same fixed **10** for every cell | All **50** |
| Candidates | Complete official TEST index | Same rule |
| ICL examples | All current-split TRAIN examples per Hallmark | Same rule |
| Generation seed | **42** | **42** |
| Qwen episodes per method | **10 per cell; 40 total** | **150 per cell; 600 total** |
| Qwen episodes across six methods | **60 per cell; 240 total** | **900 per cell; 3,600 total** |

Dev10 selects cluster medoids from TRAIN effect profiles on 615 genes shared by K562 TRAIN across splits. Use the published [Hallmark panel](references/dev10/hallmarks.json) and [selection record](references/dev10/selection.json).

| Official split 1 | Candidates | TRAIN examples per Hallmark | STATE-supported |
|---|---:|---:|---:|
| K562 | 502 | 1,353 | 332 |
| RPE1 | 547 | 1,475 | 371 |
| HepG2 | 536 | 1,446 | 331 |
| Jurkat | 563 | 1,518 | 385 |

Retain unsupported candidates with missing STATE evidence. Use development feedback for iteration, then freeze the method before full-test prediction. Full test includes Dev10; mark those tasks as previously exposed.

## Shared settings

Development and test use the same settings per method. Matching tasks retain identical ICL values, order, prompt versions, source assets and calibration hashes. Use all permitted TRAIN examples without subsampling or truncation. Compaction must preserve them exactly. Fit calibration on the current split's TRAIN only and reuse only label-independent raw assets across splits. Bio specifies Pi 1.5.0 and retains its own episode caps. The remaining runtime policy follows the pinned [Robotics runtime settings](https://github.com/tmlr-group/AlphaApollo/blob/e51c19e0d186c3431ebb91528d3e442855de4df1/docs/domains/robotics/eval_setting.md). Full revisions, schemas and artifact bindings are in the YAML.

```yaml
workflow: train_calibrated_tool_routed_fusion
metrics:
  follow: PerturbHD
  primary:
    recall_at_budget: 0.05
    recall_at_fdr: 0.2
icl:
  examples: all_current_official_split_TRAIN_genes_per_hallmark
  columns:
  - gene
  - effect_size
  - is_hit
  subsample: false
  truncate: false
model:
  id: qwen3.8-27b-fp8
  reasoning_effort: medium
  enable_thinking: true
  temperature: 1.0
  top_p: 0.95
  top_k: 20
  generation_seeds:
  - 42
  logical_context_tokens: 262144
  output_budget: remaining_context
  compaction:
    enabled: true
    reserve_tokens: 32144
    keep_recent_tokens: 20000
    nominal_trigger_tokens: 230000
    preserve:
    - task_definition
    - complete_candidate_axis
    - all_ICL_examples
  request_timeout: remaining_episode_time
  transient_error_retries: 3
  sdk_retries: 0
  pi_version_when_used: "1.5.0"
per_episode_budget:
  max_model_requests: 16
  max_tool_calls: 15
  max_completion_tokens: 1048576
  max_wall_seconds: 28800
  tool_attempts_include_failures: true
  reserve_final_model_turn: true
  automatic_episode_rerun: false
tool_query_limits:
  database_candidates_per_query: 64
  source_excerpts_per_gene_per_query: 1
  source_excerpt_max_chars: 256
  source_excerpt_candidate_limit_large_tasks: 8
execution:
  episode_workers: 8
  max_inflight_per_endpoint: 4
  parallel_tools_within_episode: false
  memory_across_episodes: false
```

## Budget accounting

| Counter | Cap | What counts |
|---|---:|---|
| Model requests `n` | **16** | Every dispatch, including compaction, retry attempts and rejected responses |
| Non-final tools `q` | **15** | Queries and `preview_fusion`, including rejected attempts and cache hits |
| Output tokens `C` | **1,048,576** | Generated reasoning and answer/action tokens |
| Elapsed time `t` | **28,800 s / 8 h** | Starts before episode initialization; includes queueing, compaction, generation, tools and retries. Shared startup is separate |
| Request context | **262,144 tokens** | Full prompt `P` after compaction plus generated output |

`finalize` uses a model request, output tokens and time, but no non-final tool slot. Reserve one of the 16 requests for it. Corrections use the same caps; finalization must fit the remaining budget. Direct-score methods use zero tools.

```mermaid
flowchart TD
    A["Check budget"] -->|Allowed| B["Generate; record usage"]
    A -->|Exhausted| X["Stop; save receipts"]
    B --> C{"Next action?"}
    B -->|Invalid or unknown usage| X
    C -->|Query or preview| D["Check tool cap; charge; execute"]
    D -->|Result or error| A
    D -->|Cap reached| X
    C -->|Correct response| A
    C -->|Final output| F["Validate and seal ranking"]
    F -->|Rejected finalize| A
```

For each request, compute:

```text
output_allowance = min(1,048,576 − C, 262,144 − P)
request_timeout = 28,800 − t seconds
```

Compact history at the nominal **230,000-token** threshold, reserving **32,144** tokens and retaining the latest **20,000** tokens under the Robotics policy. Preserve the task, candidate axis and all ICL examples. The reserve sets the compaction trigger; it is not subtracted again from output space. Then count `P` with the exact tokenizer and chat template. Dispatch if `n < 16`, time remains and `output_allowance >= 1,024`; recheck time after queueing and preparation, and validate usage before forwarding tools.

**Example:** with `C = 80,000` and `P = 90,000`, output allowance is `min(968,576, 172,144) = 172,144` tokens. Charge actual output, then recount the next prompt.

Record input and output separately; repeated and cached input still occupies context. Allow up to **3 transient model/API retries** within the episode deadline and existing caps; **SDK retries = 0**. Stop on unknown usage and retain its pending record. No automatic episode reruns.

A database query covers at most **64 genes** and costs one tool slot. For these tasks, it shows excerpts for at most **8 genes**, each with **1 excerpt × 256 characters**: **2,048 excerpt characters**, plus numeric evidence and metadata. STATE/Evo2 queries may cover all candidates and read frozen prediction artifacts; record source-generation compute separately.

Run up to **8 episodes**, with at most **4 requests per endpoint**. Each episode keeps its own budget, uses serial tools and starts with fresh memory. Concurrency controls scheduling; RB5's 5% experimental budget controls candidate selection.

## Metrics

**Metrics follow [PerturbHD](https://github.com/snap-stanford/perturb-hd/tree/36620ca45f18fb088dd894cea5336744524dff0a): Recall@5% Budget (RB5) and Recall@20% FDR (RF20).** Use its hit definitions, cutoffs, rounding, ties and aggregation for both sets.

## Comparison methods

### Qwen methods

All six methods share Qwen, sampling, candidate order, TRAIN examples and episode caps. Score each candidate by the same standard. Preserve the input order when serializing outputs. VC means **STATE**.

| ID | Method | Evidence and execution | Scores |
|---|---|---|---|
| A | `qwen_only` | Direct Qwen; TRAIN and native knowledge; no tools | Direct model scores |
| B | `qwen_pi` | Same inputs through Pi **1.5.0** with tools disabled | Direct model scores |
| C | `qwen_apollo_no_vc` | Native Apollo; database, Evo2 and native-LM evidence | TRAIN-calibrated weighted fusion |
| D | `qwen_apollo_vc` | C plus STATE | Same fusion |
| E | `qwen_pi_apollo_no_vc` | C through Pi and `apollo_action` | Same fusion |
| F | `qwen_pi_apollo_vc` | D through Pi and `apollo_action` | Same fusion |

Before the first model turn, bind the frozen database scores calibrated on the current split's TRAIN on the complete candidate axis. Mask missing scores. Use `query_database` to retrieve selected excerpts on demand. Apollo actions also include `query_evo2`, `preview_fusion` and `finalize`, plus `query_state` when enabled. New source evidence requires a new preview. The executor combines calibrated native estimates and source predictions using `normalize(mask × (base + 0.001) × exp(delta))`, with `delta` in **[−4, 4]**. Pi OS, web and file tools are disabled.

Without STATE, disable its queries and observations, mask its predictions, and assign it zero fusion weight. Refit the remaining-source mixture on the same TRAIN data; retain native-LM calibration and all ICL examples.

| Paired contrast | Comparison |
|---|---|
| **D − C**, **F − E** | Add STATE within each harness |
| **E − C**, **F − D** | Add Pi with the same Apollo evidence |
| **B − A** | Add Pi to direct Qwen scoring |
| **C − A**, **D − A** | Add the Apollo evidence/workflow/fusion combination |
| **A–F − each baseline** | Compare against published prediction baselines |

Use matching cell–split–Hallmark–seed tasks. Report quality, completion and actual cost; shared caps define upper bounds.

### PerturbHD baselines and references

Replay the [official predictions](https://github.com/snap-stanford/perturb-hd/blob/36620ca45f18fb088dd894cea5336744524dff0a/analysis/notebooks/fig1_hit_discovery.ipynb) for Dev10 and full test. Pin dataset, split, readout and prediction hashes.

| Role | Method | Official ID |
|---|---|---|
| Baseline | Mean | `train_mean-tabpfn_100pcs` |
| Baseline | GenePT Linear | `genept_linear-tabpfn_100pcs` |
| Baseline | GEARS | `gears-tabpfn_100pcs` |
| Baseline | PRESAGE | `presage-tabpfn_100pcs` |
| Baseline | Claude Opus 4.6 | `claude_opus_4_6-score-10000` |
| Experimental reference | Replicate | `replicate-tabpfn_100pcs` |
| Experimental reference | Replicate Direct | `replicate-AUCell` |

Mean, GenePT Linear, GEARS, PRESAGE and Replicate use the official PCA/TabPFN readout. Claude uses released scores with 10,000 thinking tokens; Replicate Direct uses measured AUCell effects. Retain official recipes in both sets and label `RidgeCV` variants separately. Replay makes no new model calls; report replay cost separately from original generation cost. Keep baseline TEST predictions and replicate outcomes in grader-only artifacts.

Compare all rows on the same frozen upstream common index, inheriting full-population hit labels. K562 split 1 has **496 common candidates**; Qwen still submits all **502**. Keep full-axis Qwen results in a separate table.

## Workflow and execution

All methods receive the task, complete candidate axis and all permitted TRAIN examples. Apollo methods C–F also use frozen TRAIN-only calibration and source assets. STATE-enabled methods require [STATE preflight](#state-preflight). Each model turn follows [budget accounting](#budget-accounting).

```mermaid
flowchart TD
    I["Task + all TRAIN examples"] -->|A–B| D["Direct Qwen / Pi scores"]
    I -->|C–F| A["Qwen selects action"]
    A -->|Query| Q["Database / STATE / Evo2"]
    Q -->|Evidence| A
    A -->|Native estimates| P["preview_fusion"]
    P -->|More evidence| A
    P -->|Ready| F["Adjust weights; finalize"]
    F --> S["Executor computes fused scores"]
    D --> L["Validate full ranking; seal"]
    S --> L
    B["Official baselines + replicate references"] --> G["PerturbHD grading"]
    L --> G
```

Queries are optional; STATE is available only to D and F. `preview_fusion` calibrates the Agent's full native-estimate vector and returns base weights. New evidence requires a new preview. `finalize` adjusts source weights; the executor masks missing sources and computes scores. Grade only after predictions are sealed; baseline predictions and replicate outcomes stay outside Agent inputs.

| Step | Action | Completion evidence |
|---|---|---|
| **1. Freeze** | Fix scope, methods, versions, metrics, budgets and common index | Task index; resolved configuration hashes |
| **2. Prepare** | Bind inputs and grader assets; fit the STATE mapper on TRAIN, validate held-out predictions and freeze the mapper | Prediction diagnostics; fitted mapper; saved precheck decision and hashes |
| **3. Preflight** | Verify STATE prediction sanity and a matching **Ready** mapper decision; check ICL, tools, tokenizer, resources and development/test bindings | Preflight receipt with prediction, mapper and decision hashes |
| **4. Run** | Execute each declared Qwen task in an isolated session; retain requests, responses, tool observations and usage | Scores and terminal receipts |
| **5. Seal** | Require one finite score per candidate for completed tasks; verify baseline/reference hashes and retain every failure | `prediction-seal.json`; actual valid candidate count and effective weight per source; status/cost records |
| **6. Grade** | Verify the frozen mapper decision; score sealed predictions with PerturbHD on the common index; retain full-axis Qwen scores | Per-task results and grading receipts |
| **7. Report** | Report paired contrasts, reference rows, completion, tokens, calls, tool attempts, time and cache/source costs | Method table; paired differences; resource summary |

Keep TEST outcomes outside model/tool inputs. Failed tasks retain their status and cost without zero imputation. Compare methods on common valid pairs and report all planned task counts. Assess Dev10–full agreement within matching units.

### STATE preflight

Keep STATE weights frozen. Fit its mapper from signed predicted-expression deltas to measured TRAIN Hallmark effects, then validate on TRAIN-held-out genes excluded from fitting and model selection. Use the weighted config's fold-local StandardScaler + Ridge, grouped by perturbation; fit scalers and heads inside each fold. Dev10 and full test share the frozen mapper for each dataset–split.

| Check | Required evidence |
|---|---|
| **STATE predictions** | Matching checkpoint, cell, gene order, units and controls; finite values, expected shapes and explicit unsupported genes. Record ranges, variability and target-minus-control direction |
| **Mapper quality** | Held-out Spearman, MSE and fit-TRAIN-mean baseline error; coverage and independent score reconstruction. Apply the task-bound rule frozen before opening held-out targets |
| **Admission** | A saved **Ready** decision bound to the task, checkpoint, mapper, partitions, feature/control axes, prediction sampling and artifacts |

Freeze the selected mapper before the independent precheck and use those exact weights in TEST. Missing, non-Ready or mismatched evidence blocks STATE-enabled execution. Mapper or preprocessing changes require a new decision; Preflight and grading verify the saved decision without refitting or recomputing its held-out metric.

## Execution coverage

The archived Pi 0.85.1 run covered **K562 split 1 / Dev10 / 60 Qwen episodes** under its original limits. Other contexts still need exact database-query coverage. Before full test, qualify the Pi 1.5.0 runtime, its tokenizer, response admission, compaction and retry accounting. Qualify all **12 units × 50 Hallmarks**, baseline/reference artifacts and the **3,600-Qwen-episode** dispatcher.

## Portable deployment

Resolve every relative path from the file containing it, regardless of the working directory. Keep the [reference files](references/README.md) beside this specification; stage external inputs under [artifacts](artifacts/README.md). Pin file identities with the [SHA-256 manifest](references/manifest.yaml).

Supply model endpoints and credentials through the deployment environment. Resolve Node.js from `PATH` and install Pi **1.5.0** in the declared package location. Select GPUs and scheduling locally. Apply the same scientific settings across hosts. Each endpoint must support the pinned model, **262,144-token** context and exact tokenizer accounting. Record hardware and numerical precision with results.

**Execution status: draft specification.** Direct execution still requires a published six-method runner, downloadable frozen source/calibration assets and qualification of the aligned runtime. The reference recipes record K562 Dev10 calibration and prompts; they retain historical limits. New execution must consume the shared settings above. Resolving paths and verifying hashes do not qualify a run.

## Source records

- Data and selection: [Dev10 manifest](references/dev10/dataset.yaml), [Hallmark panel](references/dev10/hallmarks.json), [selection record](references/dev10/selection.json).
- Calibration and methods: [weighted workflow](references/weighted-workflow.yaml), [six-method recipe](references/six-methods.yaml), [prompt manifest](references/prompts/manifest.yaml).
- Scoring and token accounting: [metric protocol](references/evidence/metric-protocol.json), [tokenizer replay](references/evidence/tokenizer-replay.json).

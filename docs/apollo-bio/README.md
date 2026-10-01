# Apollo-Bio

> **Sync status on `apollo-bio` (2026-08-18):** this design, execution plan, and ownership contract
> have been reconciled against `origin/main@285686cd`. The Bio implementation and captured demo stay
> on this integration branch. In the package maps, `[current]` means present on `apollo-bio`; planned
> code moves only through the independently accepted `BIO-PR-*` changes.

Apollo-Bio is a **self-evolving, tool-using perturbation hit-discovery workflow**. An Agent calls
STATE, retrieval, data-analysis, and task-declared specialist tools; analyzes the returned artifacts;
revises a gene or drug ranking; and is evaluated against an isolated external benchmark.

The evolving object is the Agent's scientific hypothesis, tool plan, evidence synthesis, proposal,
and ranking strategy—not the STATE model weights:

```text
reasoning model → choose and call tools → STATE + retrieval/analysis/model artifacts
                → analyze evidence → revise the gene/drug ranking
                → fixed validation → persistent evolution state → next hypothesis
```

The Agent does not fill in a one-shot proposal form. It repeatedly calls task-granted tools through
the shared `ToolSpec` and `ToolBridge` contracts. STATE is the required cellular-response predictor;
other tools provide supporting evidence. Every result is first stored as a typed, traceable artifact
and then returned to the Agent.

## Scientific tasks

Apollo-Bio does not invent its own scientific task, split, label, or metric.

The canonical PerturbHD reconstruction, trust boundaries, commands, output tree,
and current freeze limitations are documented in [`perturbhd.md`](perturbhd.md).

- **G1 — Gene hit discovery.** Uses the public [PerturbHD](https://github.com/snap-stanford/perturb-hd)
  CRISPRi hit definition, splits, and Recall@Budget/Recall@FDR measurements. The Agent must use an
  eligible public Replogle STATE checkpoint and may use other explicitly granted scientific tools.
- **D1 — Drug hit discovery.** A query-conditioned compound-ranking task. The candidate set, binary
  hits, split, evaluator, and early-retrieval metric must all come from one public benchmark. The
  benchmark first passes the external-task gate in [`design.md` §5.2](design.md#52-d1-drug-hit-discovery),
  then passes a separate STATE-compatibility audit.

For an ML engineer, both tasks are retrieval/ranking problems over a frozen gallery:

| Scientific term | ML term |
| --- | --- |
| gene or compound-dose | candidate / gallery item |
| cell context and phenotype | query |
| STATE-predicted response | feature/evidence |
| experimental hit | hidden positive |
| proposal revision | new full-gallery scoring/ranking policy |

D1 currently treats CARA Virtual Screening as a benchmark candidate, Lo-Hi as an external ranking
reference, and Rhaister sensitivity R² as a regression-task reject case. A candidate benchmark is
not selected until both the external-task and STATE-compatibility gates pass.

## Current alignment and implementation status

### Current executable paths

Gene Discovery starts with an all-candidate STATE scout. One continuous Agent
session then selects additional candidate batches, calls granted analysis tools,
and returns a complete ranking with evidence references. Every forward runs in
an immutable-image sandbox and charges the inference ledger. The coordinator
grades the retained scout, automatic ranking, and final Agent ranking together.

```text
prepare candidates and matrix identity
→ fit and freeze the TRAIN readout
→ sandboxed STATE scout
→ Agent selects a batch or analysis tool
→ response artifacts and budget feedback
→ final ranking and protected evaluation
```

`examples/bio/run_gene_discovery.py` loads the typed run recipe. Its composition
uses the shared external runtime; budget, prediction, readout, and protected
ranking evaluation each have a shared owner below the example layer.

The scientific tool bundle has a separate entry point,
`python -m examples.bio.tool_bundle_smoke`. It binds an existing response manifest,
matrix, pathway reference, and evidence snapshot to one Bio Environment. The
Agent can call matrix inspection, feature lookup, QC, differential expression,
pathway enrichment, and retrieval. Runtime and replay use the same input
preflight. See the [example module map](../../examples/bio/README.md#module-map).

| Stage | Owner |
| --- | --- |
| Task and input preparation | `data_preprocess/bio/` |
| TRAIN readout fitting and scoring | `common/execution/bio/target_scoring.py` |
| Candidate-cell budget | `common/execution/bio/inference_budget.py` |
| STATE and scientific tool execution | `common/execution/tools/bio/` |
| Tool grants and transitions | `common/environment/bio/` |
| Protected ranking evaluation | `common/grader/bio/` |
| Run composition and recorded-run production | `examples/bio/` |
| UI projection and rendering | `demo/` |

### Current responsibility split

| Owner | Owns | Completion boundary |
| --- | --- | --- |
| Xuan | LLM orchestration, task/candidate contract, perturbation proposal, artifact/evolution state, accept/rollback, and final composition | preserve the existing runnable skeleton and consume Ruiqiu/Yiming interfaces; do not implement their sandbox or domain tools |
| Ruiqiu | canonical VC/tool sandbox, host↔sandbox artifact staging, `state_predict` sandbox adapter, response manifest, and minimum `response_matrix_inspect` Python demo | a real LLM call supplies only artifact IDs/perturbations; sandboxed VC returns the cell-response artifacts; the demo reads the verified matrix and returns dimensions plus a sandbox receipt |
| Yiming | concrete analysis, retrieval, and specialist tools built on Ruiqiu's accepted request/receipt and response-manifest contract | every required argument is visible in the initial task context or a previous tool result; each tool has strict schemas, typed evidence, failure codes, tests, and an observation-driven teaching trace; no private launcher or sandbox policy |

The exact Ruiqiu and Yiming file/API contracts are frozen in
[`design.md` §4.6](design.md#46-planned-bio-evidence-tool-contracts); PR ownership and handoffs are in
[`ownership.md`](ownership.md). The broader Scanpy/scvi-tools/OmicVerse-derived backlog, including
exact model-visible requests and artifact dependencies, is in [`tool-catalog.md`](tool-catalog.md).
Yiming's parallel-development boundary and constructed fake-data specifications are in
[`yiming-tool-handoff.md`](yiming-tool-handoff.md).

- **G1: design-aligned, implementation-partial.** The repository contains a label-free task contract,
  strict ranking preflight, PerturbHD metric semantics, Podman validation/test-once boundaries, Bio
  scientific tools, an `ExternalAgentRuntime` + MCP model/tool loop, and a rollback-capable STATE
  evolution kernel. Formal evaluation still requires the complete frozen PerturbHD index, four
  datasets, three seeds, top-2% hit construction, pinned upstream reproduction, public baselines, and
  proof that the selected STATE checkpoint did not see the target test responses or labels.
- **D1: benchmark selection in progress.** The external benchmark must be reproduced before Apollo-Bio
  audits whether Tahoe supports its exact compound-dose and cell-context vocabulary.

A strong hidden-test result would mean that this workflow ranks known candidates effectively for the
measured screens and phenotypes. It would not prove a novel wet-lab discovery, clinical causality, or
universal generalization. To attribute gains to Agent tool use, the formal report must compare against
STATE-only, retrieval-only, no-evolution, random, and mean baselines.

### VC-only baseline

`examples/bio/run_vc_baseline.py` implements the deterministic `VC-Ridge` control. It runs the same
frozen STATE checkpoint, fits the existing Ridge calibration on the public training split, ranks the
complete candidate set by predicted `mean_diff` descending, and calls the same protected evaluator
once. It has no Agent, MCP, retrieval, auxiliary scientific tools, evolution, or validation feedback.
Equal scores are ordered by candidate ID. The output is `vc_baseline_run.json`; demo-slice metrics
remain non-formal until the full PerturbHD task and leakage audit are frozen.

The shared `demo/` UI discovers this manifest beside recorded Apollo runs. It compares only a
strictly matched task/checkpoint/evaluator revision, uses Apollo's accepted head rather than the last
rejected branch, and displays both scores plus the signed `Apollo − baseline` delta. In the current
matched K562 demo, VC-Ridge initializes Apollo at `0.6667` Recall@Budget. Fifteen aggregate-feedback
trials raise the accepted head to `1.0000`, so the UI shows `+0.3333`. Accepted-head Recall@FDR stays
at `0.6667`, equal to baseline.

```bash
python examples/bio/run_vc_baseline.py \
  --state-model-dir /path/to/state-checkpoint \
  --perturbhd-parquet /path/to/perturbhd.parquet \
  --out runs/bio/vc-baseline
```

## STATE boundary

Only perturbations already supported by a public Arc Institute
[STATE collection](https://huggingface.co/collections/arcinstitute/state) are in current scope:

- Replogle checkpoints: mapped single-gene perturbations, subject to split/leakage auditing for G1;
- Tahoe checkpoints: mapped compound-dose conditions, subject to D1 compatibility auditing;
- Parse checkpoints: cytokine stimulation, supported by STATE but outside the current gene/drug tasks.

Natural language is used for hypotheses and rationale. Arbitrary new SMILES, combination
perturbations, continuous dose/time optimization, sequence variants, custom checkpoints, and STATE
fine-tuning are further work.

## What runs today

The branch has run a compatibility demo based on
[Robotics issue #252](https://github.com/tmlr-group/AlphaApollo/issues/252) with
`codex-via-pi / gpt-5.6-sol`:

```text
CLI
→ normalize Replogle/PerturbHD inputs
→ run real Replogle STATE GPU inference once on the host
→ load and cache calibrated effects
→ WorkflowExecutor → ExternalAgentRuntime → Bio MCP state_predict
→ return the same cached effects plus response-manifest/H5AD artifact IDs to each ranking-proposal round
→ aggregate-only Podman validation → accept/rollback
→ demo_run.json → demo/adapters/bio.py → shared read-only UI
```

The current verified run used a 76-candidate, STATE-compatible K562 validation slice,
`gpt-5.6-sol` with high reasoning, and 15 model-issued `state_predict` calls over the same
precomputed STATE effects. Apollo starts from the matched VC-Ridge ranking, associates every tested
ranking with its aggregate result, tests disjoint top-four batches, and combines the positive batch
with the accepted head. It locked with Recall@Budget `1.0000` versus baseline `0.6667`; accepted-head
Recall@FDR was `0.6667` for both. These are demo-slice measurements, not PerturbHD leaderboard
results. Checkpoint leakage auditing, all 12 formal G1 task units, the production evaluator image,
and the locked initial/final hidden-test bundle remain incomplete.

Therefore this run proves LLM/tool/evolution/evaluation composition, but does not prove sandboxed VC
or an LLM → new perturbation → new cellular response → next perturbation loop.

The production external-Agent path supports Claude Code, pi, and the latest-main `codex_via_pi` mode
when built-in tools can be disabled. Native `codex exec` with MCP currently cannot disable its native
tools and therefore fails closed.

The current discovery composition is kept under `examples/bio`; reusable STATE execution,
evolution, evaluation, and MCP contracts live under `common`. The superseded single-candidate
prototype and the domain-specific `workflows/bio` package have been removed. The runnable package
map is [`examples/bio/README.md`](../../examples/bio/README.md).

```text
alphaapollo/data_preprocess/bio/      # task/input preparation and evidence calibration
alphaapollo/common/execution/bio/     # STATE, evolution, and protected evaluation
alphaapollo/common/execution/tools/   # generic MCP builder and Bio tool adapter/catalog
alphaapollo/reasoning/runtime/        # shared AgentRuntime implementations
alphaapollo/workflows/                # shared WorkflowExecutor and result contracts
examples/bio/                         # runnable gene-demo and recorded-run production
demo/adapters/                        # BIO/VLA/MATH recorded-data projection
demo/ui/                              # one shared Workbench renderer and server
```

The historical `examples/bio/run_ui.py` command is a thin compatibility launcher over
`demo.ui.app`; there is no second BIO frontend. This aligns execution and ownership with issue
#252. One gap remains: Bio still writes the
compatibility `demo_run.json` manifest instead of the generic trajectory store.

## Two-week demo sprint

- **2026-08-19:** Xuan delivers the reproducible five-round minimum demo.
- **2026-08-26:** independently accepted benchmark, Bio tool sandbox, UI, Bio
  analysis/retrieval/specialist tools, and model extensions form the integration candidate.
- **2026-08-28:** regression, documentation, and release freeze.

All personal branches start from `origin/apollo-bio`; every sprint PR targets `apollo-bio`, not
`main`. The authoritative assignment and dependency list is [`ownership.md`](ownership.md).

## Documents

- Task, architecture, benchmark contracts, and measurements: [`design.md`](design.md)
- Milestones, gates, and current implementation status: [`plan.md`](plan.md)
- PR ownership, dates, handoffs, and acceptance: [`ownership.md`](ownership.md)

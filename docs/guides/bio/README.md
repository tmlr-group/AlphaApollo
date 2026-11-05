# Apollo-Bio

> Historical integration-branch guide: the status and ownership tables below
> describe the dated branch snapshot, not the current release. Use
> [canonical ownership](../../architecture/layout.md) and
> [current installation](../../../INSTALL.md) for current paths and artifacts.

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
  benchmark first passes the external-task gate in [`design.md` §5.2](design.md#52-d1--drug-hit-discovery),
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

### Is the main pipeline complete?

**Not yet. The executable control-flow skeleton is complete; the intended observation-driven VC
loop is not.** The current demo proves that an external LLM can call an allowed Bio tool, receive
typed STATE evidence, produce a complete ranking, and enter accept/rollback evolution. However,
STATE/VC currently runs once on the bare-metal host *before* the Agent session. The model-visible
`state_predict` tool serves the resulting precomputed effects and returns a content-addressed
response manifest plus the full predicted-cell H5AD artifact ID. The model can pass the manifest ID
to subsequent tools without knowing a host path. Each round still revises a ranking over the same
frozen perturbations; it does not yet execute this target loop:

```text
LLM chooses a new perturbation
→ sandboxed VC runs on basal cells + perturbation
→ VC writes a cellular-response matrix
→ LLM calls analysis/retrieval/specialist tools over that response
→ LLM proposes the next perturbation from the new observation
```

Here “new perturbation” means the next supported gene or compound-dose selected from the frozen,
task-granted candidate vocabulary. It does not mean inventing a new SMILES, combination, dose, or
checkpoint that the selected VC model cannot execute.

| Stage | Current status | What remains |
| --- | --- | --- |
| LLM hypothesis/tool call | done for the demo | route every call through the latest-main Bio Environment transition path |
| perturbation selection | partial | replace the fixed “query every frozen candidate” policy with an observation-dependent next perturbation |
| VC/STATE inference | real inference exists, but runs on the host before the LLM | Ruiqiu moves inference behind the canonical per-call sandbox interface |
| cellular-response artifact | generated on host; bridge now registers the full H5AD and returns its ID through a response manifest | move production and artifact staging into Ruiqiu's sandbox and add its receipt |
| LLM response analysis | partial; the LLM reads precomputed effects and revises a ranking | Yiming adds sandboxed QC, DE, pathway, retrieval, and specialist evidence tools |
| closed-loop next perturbation | not demonstrated | add a trace where a newly returned observation changes the next perturbation/tool choice |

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

The shared `examples/basic/replay/` UI discovers this manifest beside recorded Apollo runs. It compares only a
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
→ demo_run.json → examples/basic/replay/adapters/bio.py → shared read-only UI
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
map is [`examples/bio/README.md`](../../../examples/bio/README.md).

```text
alphadiana/data_preprocess/bio/      # task/input preparation and evidence calibration
alphaapollo/domains/bio/runtime/     # STATE, evolution, and protected evaluation
alphaapollo/tool_execution/tools/   # generic MCP builder and Bio tool adapter/catalog
alphaapollo/reasoning/agents/        # shared AgentRuntime implementations
alphaapollo/workflows/                # shared WorkflowExecutor and result contracts
examples/bio/                         # runnable gene-demo and recorded-run production
examples/basic/replay/adapters/                        # BIO/VLA/MATH recorded-data projection
examples/basic/replay/ui/                              # one shared Workbench renderer and server
```

The historical `examples/bio/run_ui.py` command is a thin compatibility launcher over
`examples.basic.replay.ui.app`; there is no second BIO frontend. This aligns execution and ownership with issue
#252. One gap remains: Bio still writes the
compatibility `demo_run.json` manifest instead of the generic trajectory store.

## Two-week demo sprint

- **2026-08-19:** Xuan delivers the reproducible five-round minimum examples.basic.replay.
- **2026-08-26:** independently accepted benchmark, Bio tool sandbox, UI, Bio
  analysis/retrieval/specialist tools, and model extensions form the integration candidate.
- **2026-08-28:** regression, documentation, and release freeze.

All personal branches start from `origin/apollo-bio`; every sprint PR targets `apollo-bio`, not
`main`. The authoritative assignment and dependency list is [`ownership.md`](ownership.md).

## Documents

- Task, architecture, benchmark contracts, and measurements: [`design.md`](design.md)
- Milestones, gates, and current implementation status: [`plan.md`](plan.md)
- PR ownership, dates, handoffs, and acceptance: [`ownership.md`](ownership.md)

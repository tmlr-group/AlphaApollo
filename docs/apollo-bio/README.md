# Apollo-Bio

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

The branch has run one real but non-formal demo:

```text
codex-via-pi / gpt-5.4
→ real Replogle STATE GPU inference
→ seed + five ranking revisions
→ aggregate-only Podman validation
→ accept/rollback evolution
→ evidence UI
```

The demo uses a 76-candidate, STATE-compatible K562 validation slice derived from PerturbHD. Because
the official evaluation index was compatibility-filtered, its metrics are not leaderboard results.
Checkpoint leakage auditing, all 12 formal G1 task units, public baselines, the production evaluator
image, and the locked initial/final hidden-test bundle remain incomplete.

The production external-Agent path supports Claude Code, pi, and the latest-main `codex_via_pi` mode
when built-in tools can be disabled. Native `codex exec` with MCP currently cannot disable its native
tools and therefore fails closed.

The original single-candidate response-scoring prototype is quarantined under
`alphaapollo/workflows/bio/legacy/`. Its historical import paths remain thin compatibility facades,
but current task, evolution, evaluation, demo, and UI code do not extend that loop. The authoritative
package map is [`alphaapollo/workflows/bio/README.md`](../../alphaapollo/workflows/bio/README.md).

## Two-week demo sprint

- **2026-08-19:** Xuan delivers the reproducible five-round minimum demo.
- **2026-08-26:** independently accepted benchmark, UI, and model extensions form the integration
  candidate.
- **2026-08-28:** regression, documentation, and release freeze.

All personal branches start from `origin/apollo-bio`; every sprint PR targets `apollo-bio`, not
`main`. The authoritative assignment and dependency list is [`ownership.md`](ownership.md).

## Documents

- Task, architecture, benchmark contracts, and measurements: [`design.md`](design.md)
- Milestones, gates, and current implementation status: [`plan.md`](plan.md)
- PR ownership, dates, handoffs, and acceptance: [`ownership.md`](ownership.md)
- Superseded historical documents: [`archive/README.md`](archive/README.md)

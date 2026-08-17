# Apollo-Bio Historical Design Snapshot

> Archived and superseded. This translated record summarizes the architecture proposed before the
> current external-benchmark, full-ranking, self-evolution contract. Current design authority is
> [`../design.md`](../design.md).

## 0. Historical objective

The earlier objective was cell-context-specific perturbation discovery across two tracks:

- gene perturbations, using Replogle-like genetic screens;
- compound-dose perturbations, using Tahoe-like drug screens.

The proposal attempted to unify both under a task containing a context, candidate vocabulary,
virtual-cell model, optional sequence model, and evaluator. It described open proposal generation,
deterministic resolution, prediction, scoring, and iterative reprioritization.

The historical measurement mixed response fidelity, candidate-selection behavior, runtime, and
proposal legality. This was later replaced by externally defined hit-ranking measurements.

## 1. Historical naming contract

The proposal distinguished:

- task preset and context;
- natural-language proposal;
- canonical perturbation identifier;
- virtual-cell prediction artifact;
- experimental response artifact;
- score record;
- round history and trajectory.

It recommended stable module names, typed schemas, explicit revisions, deterministic fixtures, and
file-based ownership. These conventions informed the current design, although the scientific task and
evaluation contract changed.

## 2. Intended workflow demonstration

The proposed demo aimed to show:

1. an Agent could inspect task context and propose a perturbation;
2. tools could resolve the proposal and run STATE or another biological model;
3. response evidence could be stored and visualized;
4. repeated rounds could react to previous scores;
5. the run could be replayed from a structured trajectory.

Its planned live scenarios included one gene context and one compound-dose context. Success focused on
stable execution and visible evidence rather than formal external benchmark performance.

## 3. Historical domain model

The earlier model contained task, candidate, proposal, prediction, measurement, and round records. The
key intended constraints were:

- candidate identity and context must resolve deterministically;
- unsupported perturbations fail loudly;
- model and data revisions are recorded;
- measured outcomes are not fabricated;
- every UI claim comes from captured run state;
- cleanup and failure are explicit.

The current design replaces candidate-level round scoring with complete ranking revisions, protected
aggregate validation, immutable parents, accepted head, rollback, and test-once evaluation.

## 4. Historical minimum architecture

The earlier package proposal placed most Bio behavior in `alphaapollo/workflows/bio/` and defined tools
for proposal resolution, virtual-cell inference, sequence-model evidence, response scoring, artifact
access, and run reporting. It expected integration with the existing AlphaApollo Agent runtime and
tool contracts rather than a separate general-purpose orchestration framework.

The proposed tool categories were:

| Category | Historical role | Current interpretation |
| --- | --- | --- |
| resolve perturbation | map natural language to a canonical candidate | deterministic checkpoint/task resolver |
| virtual-cell prediction | estimate post-perturbation response | required STATE evidence tool |
| sequence model | add gene/sequence evidence | future task-declared specialist tool |
| local response score | compare prediction and measured cells | rejected as the discovery benchmark |
| artifact read | inspect structured outputs | current granted `artifact_get` capability |

## 5. Historical dependency and model plan

### 5.1 Data

The proposal discussed scoped download and preparation for Replogle, Tahoe-100M, and Parse-style data.
It recognized that large biological datasets require pinned sources, checksums, prepared subsets,
stable candidate mappings, and explicit licenses.

### 5.2 STATE Virtual Cell

STATE was planned as the P0 response predictor. The design already required:

- checkpoint and configuration revisions;
- compatible basal cells and gene space;
- canonical perturbation mappings;
- batch inference and cached artifacts;
- typed failures for unsupported candidates;
- no host-path leakage in Agent observations.

The current design adds checkpoint training-data leakage auditing and requires an external discovery
benchmark before the tool can support performance claims.

### 5.3 Sequence model

Evo 2 or another sequence model was considered an auxiliary evidence provider. It was never intended
to replace STATE or experimental truth. The current design keeps this only as future work because
sequence variants are not supported perturbations in the selected public STATE checkpoints.

### 5.4 Evaluator

The historical proposal considered `cell-eval` and local response metrics. It did not yet implement
the current exact-index hit-ranking evaluator, rootless Podman boundary, aggregate-only receipt, or
atomic test-once bundle.

### 5.5 Agent

The Agent was expected to use a standard AlphaApollo runtime, receive task context and tool schemas,
call tools, and emit structured output. The current system uses latest-main external-Agent sessions and
MCP, with built-in tools disabled and a coordinator-owned immutable ranking parser.

## 6. Historical delivery scope

The original short-term delivery prioritized:

- one reproducible gene perturbation run;
- one reproducible compound-dose run;
- real STATE evidence where feasible;
- deterministic fallback fixtures;
- a run manifest and trajectory;
- a read-only UI showing task, calls, evidence, and results.

It explicitly deferred production orchestration, new checkpoint training, arbitrary SMILES,
combination perturbations, wet-lab validation, and clinical claims. Those boundaries remain compatible
with the current project, while the task/evaluation definition has become stricter.

## 7. Historical UI

The proposed interface had:

- a left panel for task/context/model controls;
- a right panel for Agent reasoning, tool calls, evidence, and round results;
- direct read-only rendering from a JSONL trajectory;
- explicit unavailable/failure states rather than fabricated values.

The current UI extends this idea with a ranking-revision graph, accepted head, rollback, aggregate
metrics, evidence lineage, Virtual Cell visualization, and isolation/provenance panels.

## 8. Historical ownership model

Work was split by files and contracts so task preparation, model adapters, Agent integration, UI, and
evaluation could proceed in parallel. Shared schemas and fixtures were expected to freeze first. The
current [`../ownership.md`](../ownership.md) supersedes all names, dates, and assignments from this
snapshot.

## 9. Historical schedule and acceptance

The proposed schedule used a near-term live-demo deadline followed by model/tool and UI extensions.
Acceptance focused on one-command launch, stable fixtures, visible evidence, structured failures,
recorded provenance, and no hidden manual dependencies. The current plan adds external benchmark
reproduction, complete-index ranking, protected validation, rollback/replay, and formal test-once gates.

## 10. Historical run artifact contract

The intended artifact set included:

```text
run directory/
├── manifest.json
├── trajectory.jsonl
├── artifacts/
├── predictions/
├── metrics/
└── logs/
```

Every record was expected to include stable identity, task/model/data revisions, timestamps, tool
arguments, artifact references, status, and errors. The current implementation retains these
provenance goals but uses stricter scientific and evaluator boundaries.

## 11. Why this design is archived

The snapshot did not adequately distinguish:

- response prediction from full-library hit discovery;
- a candidate proposal from a complete ranking revision;
- local feedback from an externally defined benchmark;
- ordinary iteration from accepted-head self-evolution;
- model compatibility from checkpoint leakage;
- validation feedback from one-shot hidden test evaluation.

Those distinctions are now authoritative in [`../design.md`](../design.md).

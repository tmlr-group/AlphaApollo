# Apollo-Bio Historical README Snapshot

> Archived and superseded. This English record preserves the earlier prototype narrative; current
> contracts live in [`../README.md`](../README.md), [`../design.md`](../design.md), and
> [`../plan.md`](../plan.md).

The original prototype explored whether an LLM could repeatedly propose gene, compound-dose, and
cytokine perturbations, call a virtual-cell predictor, score predicted responses against measured
single-cell responses, and use the score in the next round. It established useful runtime mechanics
but did not constitute the current external hit-discovery benchmark.

## 1. Historical perturbation-selection loop

The prototype loop was:

```text
task preset + candidate vocabulary
→ LLM proposes one perturbation
→ deterministic resolver accepts or rejects it
→ virtual-cell predictor generates a response
→ local code compares prediction with measured response
→ next prompt receives the history
```

It supported two proposal modes:

- `listed`: candidates and valid doses/conditions were shown explicitly;
- `open`: the Agent proposed names in natural language and the resolver mapped them to a hidden
  scorable subset.

This was open-ended only at the proposal surface. It was not a formal open-ended discovery problem
because the scoring task, candidate sampling, and feedback protocol were locally designed rather than
inherited intact from an external benchmark.

## 2. Prototype implementation

The earlier implementation used:

- `task.py` for presets, candidates, and perturbation resolution;
- `vc.py` for real or stub virtual-cell prediction;
- `score.py` for response fidelity measurements;
- `loop.py` for proposal, rejection, scoring, and history;
- scripts for data preparation and loop execution;
- a read-only HTML workbench for inspecting a completed run.

It demonstrated deterministic fixtures, real-data loading, external-Agent proposal generation,
candidate rejection, repeated rounds, structured run records, and a basic UI. It also uncovered
important measurement mistakes, including treating control cells as a perturbation condition and
using response statistics whose interpretation changed with cell-line variance.

## 3. Why the prototype was superseded

The current design replaced the prototype because:

1. response prediction is not the same task as gene/drug hit discovery;
2. one candidate per round is not a full-library ranking submission;
3. candidate-level measured responses must not be returned to the Agent during benchmark evolution;
4. locally invented splits, candidate subsets, and metrics cannot support external benchmark claims;
5. self-evolution requires immutable revisions, evidence lineage, aggregate acceptance, rollback,
   replay, and test-once evaluation;
6. STATE must be a required evidence tool behind an explicit compatibility and leakage audit.

## 4. Historical next-version proposal

The archived next-version proposal anticipated several concepts that remain useful:

- typed perturbation proposals and deterministic resolution;
- external scientific tools rather than unstructured subprocess output;
- content-addressed artifacts and provenance;
- explicit model/checkpoint/data revisions;
- isolation between Agent-visible data and evaluator truth;
- persistent run records and visual inspection.

It did not yet define PerturbHD G1, a valid D1 benchmark gate, complete ranking submissions,
Recall@Budget/Recall@FDR acceptance, or a coordinator-only test-once bundle. Those are defined only in
the current documents.

## 5. Historical debt that informed the current design

- Tahoe-100M was too large for casual full-dataset workflows and required scoped preparation.
- Compound naming, dose units, cell contexts, and checkpoint mappings required deterministic,
  auditable resolution.
- Prediction quality varied by task and statistic; a single correlation could not become a discovery
  metric.
- Real virtual-cell execution used different interfaces and data assumptions across datasets.
- Agent-produced prose was insufficient without tool-call and artifact lineage.

## 6. Provenance

Detailed archived architecture and experimental observations are summarized in
[`design-legacy.md`](design-legacy.md) and [`plan-legacy.md`](plan-legacy.md). They may explain why a
decision changed, but they must not be cited as the current implementation contract.

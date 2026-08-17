# Apollo-Bio Historical Plan and Experiment Record

> Archived and superseded. This English record preserves the main experiments, corrections, and
> implementation lessons from the original perturbation-proposal prototype. Current milestones are in
> [`../plan.md`](../plan.md).

## 0. Historical definition of done

The original plan considered the prototype complete when an Agent could propose canonical
perturbations over several rounds, call a real or deterministic virtual-cell predictor, score the
result against measured responses, retain history, and render the run. It did not require an external
hit-ranking benchmark, complete candidate ranking, protected labels, accepted-head rollback, or
test-once evaluation.

Work packages included data preparation, task presets, proposal resolution, real/stub prediction,
local scoring, external-Agent proposal generation, CLI execution, tests, and a read-only workbench.

## 1. Historical loop

```text
task/context + previous rounds
→ LLM emits structured perturbation proposal
→ resolver validates candidate and context
→ virtual-cell backend predicts response
→ local scorer compares prediction with measured cells
→ append round record
→ repeat
```

The first implementation used structured final output rather than tool calling. This simplified the
prototype but prevented observation-driven multi-tool planning, which is required by the current
design.

## 2. Historical tasks and experiments

### 2.1 T1 — gene perturbation

The first task used a Replogle-style single-gene perturbation context. It validated candidate
resolution, control-cell handling, real-data loading, virtual-cell invocation, and repeated Agent
proposals. It showed that a real biological response task could run through the prototype, but its
local response score was not an external discovery metric.

### 2.2 T2 — compound-dose perturbation

Tahoe-100M was approximately 429 GB and initially made full-dataset preparation impractical. The work
therefore explored scoped downloads, metadata-first inspection, prepared subsets, and alternate public
artifacts.

The task eventually ran with real expression data and compound-dose proposals. An exploratory Agent
run produced a rank-sum statistic better than a random null. That result was explicitly exploratory:
candidate sampling, measurement, and repeated selection were not a preregistered external benchmark.

An important correction followed: cell-line identity was not always the dominant source of response
variation assumed by the first plan. Measurement and context semantics had to be checked empirically
rather than inferred from dataset names.

The real virtual-cell path also differed from the planned abstraction. Model CLI behavior, batch
inputs, perturbation mappings, and output files required adapter-specific handling. This motivated the
current typed STATE adapter, fail-closed mappings, artifact lineage, and batch caching.

### 2.3 T3 — cytokine perturbation

A Parse-style cytokine task initially appeared to show a large dynamic-range difference. Investigation
found that the measurement treated control as one of the perturbation conditions, invalidating the
comparison. The control definition and summary statistic were corrected.

After correction, the cytokine task behaved differently from the compound task for defensible reasons.
The episode demonstrated why diagnostics must be task-specific and why response metrics cannot be
silently promoted to universal discovery scores.

### 2.4 `listed` and `open` proposal modes

- `listed` exposed the legal candidate vocabulary and doses.
- `open` accepted natural-language proposals and resolved them against a hidden scorable subset.

The first open run scored 0/6 proposals. This was informative about proposal legality and vocabulary
coverage, not biological efficacy. Later runs showed both valid mechanistic proposals and immediate
falsification of Agent hypotheses. These observations motivated explicit rejection reasons and full
audit history.

### 2.5 Serial execution

The prototype ran tasks serially to keep data, GPU use, and artifacts easy to inspect. Parallel task
execution was deliberately postponed until contracts and cleanup were stable.

## 3. Reused AlphaApollo integration points

The historical implementation reused Agent runtime abstractions, task records, artifact storage,
execution context, external sessions, and repository testing/linting conventions. It avoided building
a separate generic Agent framework.

The current implementation extends this reuse with MCP tool exposure, strict tool grants,
`ExternalAgentRuntime`, protected Podman evaluation, and typed evolution state.

## 4. Historical minimum file set

The first source set was intentionally small:

```text
alphaapollo/workflows/bio/
├── task.py
├── vc.py
├── score.py
└── loop.py
scripts/
├── prepare_bio_data.py
└── run_bio_loop.py
tests/workflows/bio/
├── test_task.py
├── test_vc.py
├── test_score.py
└── test_loop.py
```

The design favored functions and small records over speculative class hierarchies. `vc.py` exposed a
small real/stub boundary; `score.py` kept measurement local; and the loop stored JSON-compatible round
records. This simplicity was appropriate for the prototype but insufficient for the current protected
benchmark and self-evolution contracts.

## 5. Historical Agent constraints

Early experiments used Sonnet subagents and later an external Claude proposer. Prompts requested one
JSON object with task-required fields. The loop validated legality and treated malformed proposals as
rejections while allowing runtime startup failures to fail loudly.

Probes established that:

- real candidate naming and dose syntax were nontrivial;
- candidate dictionaries and aliases required deterministic normalization;
- measured response data and model-compatible perturbations were not identical sets;
- proposal legality, biological plausibility, and prediction fidelity were separate quantities;
- prompts alone could not enforce a trustworthy evaluation boundary.

The current system therefore uses tool schemas, runtime grants, checkpoint manifests, complete ranking
validation, protected evaluators, and artifact-backed evidence.

## 6. Historical CLI and workbench

The prototype offered one-command LLM-driven runs and a static/read-only workbench. The workbench did
not execute biology, mutate runs, or depend on Gradio. It read structured run output and displayed
proposals, rejections, predictions, scores, and metadata.

This separation remains useful: the current UI is still a read-only consumer and must never fabricate
missing analysis or alter scientific state.

## 7. Historical risks

- very large source datasets and fragile download paths;
- GPU/checkpoint availability;
- inconsistent perturbation identifiers and dose units;
- model CLI/output drift;
- response metrics dominated by control or variance artifacts;
- candidate leakage through local scoring;
- Agent proposals outside the legal vocabulary;
- inability to distinguish runtime success from scientific validity.

Current task packages, strict resolvers, STATE compatibility/leakage audits, protected evaluation,
typed artifacts, and explicit demo/formal labels address these risks.

## 8. Lessons carried forward

1. Start with a frozen external task rather than a locally convenient dataset slice.
2. Separate response prediction from hit-ranking evaluation.
3. Keep the complete official candidate index and fail closed on mapping gaps.
4. Treat STATE as evidence, not truth.
5. Persist every call, artifact, revision, decision, and failure.
6. Make controls, splits, units, and aggregation semantics explicit.
7. Require aggregate-only validation and one locked test.
8. Use the UI as an audit surface, not a result generator.

## Appendix A — superseded tool-layer conclusions

The historical review concluded that model tools needed typed inputs/outputs, deterministic adapters,
timeouts, structured failures, revision provenance, and artifact references. Those conclusions remain
valid. The superseded part was the locally scored single-candidate workflow.

## Appendix B — superseded external facts

The original notes tracked Tahoe-100M size, public data locations, cell-line metadata, compound-dose
fields, model repositories, and exploratory response statistics. These facts were point-in-time
research notes and must be reverified against pinned sources before use. Current benchmark and STATE
requirements are authoritative only in the current design and task manifests.

# Evaluation evidence and reproducibility

Use this reference when preparing, running, or assessing system or research evaluations. The repository's benchmark definition is the authority for scoring and completion; this document describes the evidence to preserve. [DEVELOPMENT.md](../../../DEVELOPMENT.md) governs protected changes, external work, and cross-repository identities.

## Run contract

Write a short run manifest before execution, or reuse a current manifest that already records these facts. Record unavailable identities as limitations rather than inventing them.

| Field | What must be identifiable |
| --- | --- |
| Question and mode | System contract to verify, or research hypothesis and changed variable |
| Scope and completion | Benchmark/profile, task IDs or manifest, split, repetitions/seeds, expected units, acceptance criteria |
| Code and dependencies | Full code SHA for each participating repository, actual nested/submodule pins, local patch identity if not committed |
| Environment | Existing runbook, dependency/lock or environment record, relevant platform/device, image or artifact digest when available |
| Model and assets | Model/weight revision or service/version identity, tokenizer and task assets where outcome-relevant; note opaque or mutable services |
| Protocol | Scorer/evaluator version, validity rules, aggregation and denominator, retry/resume semantics |
| Configuration | Resolved settings or config identity, differences from shared defaults, seeds, concurrency and result-affecting options |
| Resources | Authorized budget, limits, expected duration/cost with uncertainty, stopping conditions |
| Execution and outputs | Exact entry command, run ID, owner, start time, logs/checkpoints/raw results location, summary/manifest location |

Do not expose credentials, private data, or unnecessary host-specific details in shared artifacts. Keep the actual execution record in appropriate storage and use safe, reproducible placeholders for secrets in published commands.

The code revision in the manifest identifies what actually ran. A later commit adding the report need not include itself in the run's code identity. For cross-repository runs, record the checkout and pin actually loaded, not just three latest main SHAs. Preserve previously validated combinations and the original raw results.

## Preflight and full scope

Check that requested assets, environment, scorer, output storage, and resources exist. Use a minimal sample or a relevant prior run to establish that the intended path starts and produces the required evidence. Preflight is diagnostic; it does not change the requested full scope or its denominator.

For long or paid work, make sure the actual budget and stopping conditions fit existing task authorization. Previously authorized resources do not require repeated approval. If limits cannot be inferred and affect whether the run can proceed, resolve them before launch. Do not silently lower coverage, increase paid retries, or substitute a different model to fit an assumed budget.

Freeze versions in a dedicated run environment. Use the system's documented checkpoint and resume behavior. Record interrupted and resumed attempts with stable task/episode identities so retries do not duplicate successes or erase earlier failures. If resume is unsupported, state the restart cost and preserve the interrupted run; do not invent recovery guarantees.

## System verification

Check the actual contract: installation and entry points, complete execution, output schema and identity, correctness cases, cleanup, failures, and recovery as applicable. A mocked or smoke-only path proves only its declared scope.

Reconcile expected units against finished, failed, invalid, and missing units using the benchmark's definitions. Categories may overlap or be exclusive depending on the protocol; state that relationship and do not force an incorrect accounting scheme. Explain exclusions and aggregation weights. A run that finishes every process can still fail validity or correctness requirements.

Report applicable contract checks separately from measured benchmark scores. A full valid run may establish a reliable evaluation pipeline even when scores are low; it does not establish method superiority.

## Research experiments

State the comparison and what changes. Keep outcome-relevant dataset/split, protocol, model, budget, and other conditions comparable, or explain why a difference is part of the question. A previous baseline is reusable only when its identities, coverage, and relevant conditions support that comparison.

Choose repetitions and uncertainty reporting appropriate to the question and resource budget; do not prescribe a universal seed count. Label single-run or pilot evidence clearly. Report per-domain effects where aggregation could hide regressions, and include failures and resource costs alongside the headline metric. Do not infer general improvement from a smoke test, one accepted episode, or an uncontrolled comparison.

Preserve unsuccessful candidates and null or negative results. They can resolve a hypothesis without supporting deployment or a performance claim. Do not change the scorer, protected split, success threshold, or candidate-selection rule after seeing results and present the result as the original planned comparison. Any authorized protocol revision needs its own identity and comparable reruns as appropriate.

## Report and continue

A useful report contains the question, identities, exact scope, observed coverage, commands, results, failures, cost/time, artifact links, limitations, and the conclusion supported by those observations. Separate:

- **planned** work from **executed** work;
- **partial/blocked** runs from **complete** runs;
- engineering acceptance from research effectiveness;
- a code regression from environment failure or legitimate poor method performance.

Keep raw evidence immutable where practical; add corrected summaries with a traceable relationship rather than overwriting an earlier experiment. Store large outputs outside Git and retain manifests, accessible locations, and necessary digests in the agreed record. Do not upload artifacts or publish repository records beyond the task's authorization.

When a defect is confirmed, pass the failing run identity, minimal reproduction, expected behavior, and acceptance evidence to a bounded implementation task. Results from a modified candidate belong to a new run or explicit versioned continuation, never an unexplained replacement of the old evidence.

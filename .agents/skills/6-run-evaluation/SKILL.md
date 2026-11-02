---
name: 6-run-evaluation
description: Run and report reproducible system evaluations, full benchmarks, replications, baselines, or ablations. Use when the deliverable is end-to-end verification or research evidence; ordinary affected unit tests remain part of implementation.
---

# Run an evaluation

Read the target repository's [AGENTS.md](../../../AGENTS.md), [DEVELOPMENT.md](../../../DEVELOPMENT.md), relevant benchmark/runbook, and [local validation matrix](../../../docs/development/validation.md). Use the [evaluation protocol](../_shared/evaluation-protocol.md) to prepare and report the actual run. Resolve commands and environments from the target repository; do not invent a shared benchmark runner or assume another repository's installation is suitable.

## Select the question and scope

State the mode, desired answer, protocol, coverage, completion criterion, and resource budget:

| Mode | Question | Evidence required |
| --- | --- | --- |
| System verification | Does the system satisfy its contracts and complete the intended workload? | Exact scope, contract checks, coverage, pass/fail/invalid/missing, and environment |
| Research experiment | Does a method help, and under which conditions? | Comparable baseline or justified reference, controlled variables, measured outcomes and uncertainty |

A full benchmark can serve either mode. If the user only requests the full benchmark, run the specified protocol and report its metrics; do not add an expensive unrequested comparison. If both questions are requested, keep acceptance criteria and conclusions separate. Completing the pipeline is not evidence that the method improves performance.

## Execute the agreed evaluation

1. Freeze the run identities specified in the shared protocol: actual code and dependency revisions, environment, model or service, data/split, configuration, seeds, budget, and scorer. Use an isolated run checkout; do not follow main during an experiment or upgrade a dependency to obtain development skills.
2. Verify the environment and a minimal preflight, reusing applicable evidence for the same versions and environment. Confirm external resources are within the existing authorization and budget; ask only for missing resources or limits that materially block execution.
3. Run the agreed complete scope. A successful smoke test does not complete a requested full evaluation. If a necessary environment, resource, or tool is unavailable, finish useful preparation and report the concrete blocked scope instead of substituting a smaller run and calling it complete.
4. Preserve run identifiers, commands/configuration, progress, raw evidence locations, actual failures and costs. Use only supported resume semantics; make checkpoints and logs useful for continuation. Do not cancel or restart an expensive run merely because a chat turn ends.
5. Diagnose anomalies as code, environment, protocol, or measured method behavior using evidence. Do not change scoring, split, retry policy, or formal budgets to turn a failure into a success. A code fix creates a new candidate/run identity; preserve the original result and hand off a bounded reproduction when implementation is needed.
6. Reconcile expected and observed coverage, then report results using the shared protocol. Include null or negative results and distinguish engineering readiness from scientific effectiveness. Do not claim an unmeasured improvement or hide missing/invalid episodes.

## Deliver the evidence

Return the question answered, exact identities, reproducible command/configuration, expected and completed scope, metrics and uncertainty appropriate to the design, failures, cost, artifact locations, and limits. Mark partial or blocked runs explicitly. Keep large raw artifacts in the agreed experiment storage; repository summaries and manifests may link to them with digests where available.

An evaluation request does not by itself authorize new GitHub issues, branch changes, dependency upgrades, or remote publication. Honor existing authorization for the intended result artifact. If follow-up work is warranted, pass on the reproduction, evidence, and concrete acceptance condition instead of automatically starting a recursive fix/review/evaluate loop.

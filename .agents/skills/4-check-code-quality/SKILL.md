---
name: 4-check-code-quality
description: Review source code, architecture, and tests for actionable quality problems. Use for a focused quality check or a systematic review with a full baseline and weekly incremental follow-ups across one or more repositories.
---

# Check code quality

Produce evidence-based findings and, for systematic reviews, a verifiable coverage record. Read each target repository's `AGENTS.md`, `docs/DEVELOPMENT.md`, architecture and validation guidance where present. Consult [clear-code guidance](../_shared/write-clear-code.md) and the [review checklist](../_shared/review-checklist.md) for the affected concerns.

## Choose a useful inspection scope

- For a focused check, inspect the requested module or problem, its callers, and its tests. Keep the scope bounded and leave systematic review checkpoints untouched.
- For a first, full, or recurring systematic review, read the [systematic review protocol](references/systematic-review.md). Establish the time and machine budget before planning the review. Freeze the target revisions, build a full baseline where needed, and use each repository's last completed checkpoint for incremental coverage. Follow changed public contracts through their actual pinned consumers.

## Establish findings

Follow reachable call paths and data ownership across code and tests. Look for correctness risks, duplicated authority, boundary violations, unnecessary coupling, lifecycle failures, and missing regression coverage. Explain how the structure causes a failure or demonstrable maintenance cost. Select applicable checks from the target repository's guidance and CI. Use `6-run-evaluation` when the requested outcome is a system test, full benchmark, or research evaluation.

For each actionable finding, provide:

- revision and precise code location, with a concrete example or reproduction;
- impact, affected callers, and evidence distinguishing a confirmed defect from a hypothesis;
- priority justified by impact and reach, separate from optional style preferences;
- a bounded correction and observable acceptance criteria;
- current owner if confirmed, otherwise a proposed owner or `unassigned`, plus dependencies.

Do not report a broad architectural preference as a blocker without showing its cost. Unlike a PR review, this workflow can include pre-existing debt; distinguish it from regressions introduced during the review period. Consolidate duplicate symptoms that share one cause. When no actionable problem is found, state the inspected scope and limits rather than inventing cleanup work.

## Record and hand off

Return findings directly for a read-only review. For authorized systematic tracking, reuse each repository's standing GitHub issue and keep its title, body, and comments in English. Use the [systematic review protocol](references/systematic-review.md) for the date, run history, and closure. Use the [issue-writing guidance](../_shared/issue-writing.md) for separately actionable fixes and reuse existing issues for the same root cause. Carry unresolved items forward by link with their next action and actual or proposed owner.

Surface severe active regressions promptly with a bounded recovery action. Hand off fixes and justified refactors to `2-implement-and-deliver` within the user's scope. Keep each delivery independently verifiable, using observable behavior and affected consumer checks for refactors.

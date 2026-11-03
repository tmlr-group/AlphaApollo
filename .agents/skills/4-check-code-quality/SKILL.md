---
name: 4-check-code-quality
description: Inspect source code, architecture, and tests for actionable quality problems, including a weekly team quality review. Use for structural or maintenance questions; use backlog cleanup to investigate why existing issues, PRs, or branches remain unfinished.
---

# Check code quality

Produce a focused, evidence-based improvement list. Read the target repository's [AGENTS.md](../../../AGENTS.md), relevant architecture guidance, and [DEVELOPMENT.md](../../../DEVELOPMENT.md). Consult [clear-code guidance](../_shared/write-clear-code.md) and the [review checklist](../_shared/review-checklist.md) for the affected concerns, not as a mandate to rewrite every pattern.

## Choose a useful inspection scope

Start with the requested module or problem. For a weekly review, inspect changes since the previous review, known hotspots, recurrent failures, and open quality follow-ups. Check the prior weekly record first so completed work is verified and unresolved items retain ownership. Do not expand a weekly check into a full repository audit without a reason.

For a cross-repository review, identify the actual repositories and revisions, public boundaries, and pinned consumer combinations. Reading only one repository does not establish all consumers' behavior. Record inaccessible code or evidence as a coverage limit.

## Establish findings

Follow reachable call paths and data ownership across the relevant code and tests. Look for concrete correctness risks, duplicated authority, boundary violations, unnecessary coupling, unclear lifecycle handling, and missing regression coverage. Explain how the structure causes a failure or a demonstrable maintenance cost. Use the local [validation matrix](../../../docs/development/validation.md) for proportionate checks; a quality review does not automatically authorize a full benchmark.

For each actionable finding, provide:

- revision and precise code location, with a concrete example or reproduction;
- impact, affected callers, and evidence distinguishing a confirmed defect from a hypothesis;
- priority justified by impact and reach, separate from optional style preferences;
- a bounded correction and observable acceptance criteria;
- current owner if confirmed, otherwise a proposed owner or `unassigned`, plus dependencies.

Do not report a broad architectural preference as a blocker without showing its cost. Unlike a PR review, this workflow can include pre-existing debt; distinguish it from regressions introduced during the review period. Consolidate duplicate symptoms that share one cause. When no actionable problem is found, state the inspected scope and limits rather than inventing cleanup work.

## Record and hand off

Return findings directly when the request is read-only. If publishing is authorized, use [issue-writing guidance](../_shared/issue-writing.md) and maintain one weekly quality issue in the designated coordination repository. Search for the current week's existing issue before creating one. For multi-repository work, use explicit repository-qualified links and retain each issue's original ownership.

Keep small corrections as checklist items; create separately actionable child issues only when their size or dependency warrants it and publication is authorized. Each item needs an acceptance condition and a next owner or an explicit unassigned state. Do not claim assignment or acceptance from a proposed name. Carry unfinished items forward by reference, with a next action; do not silently close them at the end of the week.

Review last week's outcomes before selecting this week's highest-value work. Report severe active regressions promptly with a bounded recovery action; they need not wait for the meeting. Implement fixes only within the user's requested scope, as focused deliveries with their own applicable validation. A quality meeting does not require one giant cleanup PR or grant branch-deletion, merge, or messaging authority.

---
name: 2-implement-and-deliver
description: Implement, repair, refactor, or finish an existing change through its requested local, commit, or pull-request delivery endpoint. Use for code changes, CI fixes, review feedback, and coordinated migrations; a review-only task does not authorize implementation or publication.
---

# Implement and deliver a change

Read the target Git root's `AGENTS.md`, `CONTRIBUTING.md` and `docs/DEVELOPMENT.md`, and use the repository's actual commands. If guidance is absent, follow existing conventions and report the gap; do not relax protections as an incidental fix.

## Continue from the actual state

Resolve the outcome, repository, current branch/PR and delivery endpoint: local change, commit, or pull request. Reuse accepted requirements and existing artifacts; do not manufacture an issue, branch or PR for each stage. Preserve unrelated changes and running experiments; isolate concurrent work. Search related work when preparing a contribution or when overlap is plausible.

Inspect the failure or requested behavior, canonical owner, callers and tests. For implementation and refactoring read the applicable parts of [write-clear-code.md](../_shared/write-clear-code.md). Reproduce a defect where practical, implement the smallest coherent change and add meaningful regression evidence when existing coverage does not prove the behavior. Diagnose environment failures before changing code or skipping checks.

## Classify the change

Classify the **whole pending range** from current target `main` to the candidate head under the change categories in `docs/DEVELOPMENT.md`, including earlier branch commits. Use semantics, not filenames, line count or only the latest commit.

- Ordinary: author validation and self-check, then a normal pull request review.
- Contract-affecting: state the affected areas and the reason in the pull request so the reviewer can judge them. AI findings are supporting evidence, not a maintainer's review.

For an issue artifact use [issue-writing.md](../_shared/issue-writing.md). If explicitly requested to perform multi-round hardening, read [advanced-review.md](../_shared/advanced-review.md); ordinary careful completion does not trigger it.

## Bind proof to the candidate

Record the target `main`, candidate, environment, exact commands and observed results in one evidence record. Select checks by impact from `docs/DEVELOPMENT.md`; do not invent a universal check script. Include relevant failure, cleanup, compatibility, producer/consumer and installation/runtime checks. Documentation-only changes need document checks, not unrelated scientific suites.

Run necessary checks within the task's resource budget. Missing required evidence blocks delivery; optional unrun experiments remain limitations. Keep engineering acceptance separate from research effectiveness. A claimed pre-existing failure needs same-environment reproduction on `main`; do not change fixtures, scoring or thresholds to manufacture a pass.

Self-check the final diff using relevant [review-checklist.md](../_shared/review-checklist.md) items. Address concrete review blockers, separate optional suggestions, and recheck affected portions after fixes.

## Deliver within scope

For a PR, read [pr-writing.md](../_shared/pr-writing.md) and the repository's PR template if one exists before drafting the body. Give reviewers the problem, expected behavior and evidence on the PR page itself. Refresh the description when the candidate, validation or review outcome changes, and read it back after publication.

Complete previously requested actions without asking again. Local-only work stops locally. Creating or updating a PR does **not** authorize merging it.

Stage only task files and create focused commits when requested by the delivery scope. Before publication, refresh the intended base and head, inspect integration changes and rerun affected checks. Include formatter or generated changes in the candidate.

Never force-push a shared branch, disable checks or bypass protection. If a write result is uncertain, inspect remote state before retrying. After two identical failures with no new evidence, change approach or report the concrete blocker rather than looping.

For cross-repository work follow the dependency rules in `docs/DEVELOPMENT.md`: land the compatible provider change first, update consumer version bounds, and record the exact provider revisions tested. Do not initialize or upgrade a runtime dependency solely to load development skills.

## Hand off an independent PR review

When handing off a verified PR, recommend one independent review in a fresh chat in the same workspace. A coordinated set of PRs can share a review chat so the reviewer can trace cross-repository contracts. Open the chat only when the user explicitly asks and chat creation is available. Otherwise, give the user a ready-to-paste review prompt.

Point the reviewer to [`3-review-pr`](../3-review-pr/SKILL.md) and include the PR links, current base and head revisions, acceptance criteria, and paths to raw test or runtime evidence. Keep the handoff free of the implementation discussion and the author's conclusions. Ask for a read-only review of the actual diff and evidence, with actionable findings ordered by severity.

This handoff is advisory. It adds no publication or merge gate and does not replace a maintainer's review.

## Finish

If the change was merged into `main` as part of the task, run [post-merge-checks.md](../_shared/post-merge-checks.md) on the actual merged commit. PR-only delivery stops at the verified PR state.

Close linked issues only when their acceptance is actually met. Completed code does not close an unfinished research experiment.

Report what changed, the change category and reason, candidate or landed commit, checks and limits, and final local/remote state. Distinguish pushed, merged, validated after merge, and experimentally effective; each needs its own evidence.

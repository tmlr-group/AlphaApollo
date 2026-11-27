---
name: 2-implement-and-deliver
description: Implement, repair, refactor, or finish an existing change through its authorized local, PR, or main delivery endpoint. Use for code changes, CI fixes, review feedback, and coordinated migrations; a review-only task does not authorize implementation or publication.
---

# Implement and deliver a change

Read the target Git root's `AGENTS.md`, `docs/DEVELOPMENT.md` and relevant `docs/development/validation.md`. Use the target repository's adopted policy and actual commands. If policy is absent or not adopted, follow existing rules and report the gap; do not install policy or relax protections as an incidental fix.

## Continue from the actual state

Resolve the outcome, repository, current branch/PR and authorization endpoint: local change, commit, PR, or main. Reuse accepted requirements and existing artifacts; do not manufacture an issue, branch or PR for each stage. Preserve unrelated changes and running experiments; isolate concurrent work. Search related work when preparing a contribution or when overlap is plausible.

Inspect the failure or requested behavior, canonical owner, callers and tests. For implementation and refactoring read the applicable parts of [write-clear-code.md](../_shared/write-clear-code.md). Reproduce a defect where practical, implement the smallest coherent change and add meaningful regression evidence when existing coverage does not prove the behavior. Diagnose environment failures before changing code or skipping checks.

## Choose the integration route

Classify the **whole pending range** from current target main to candidate head under `docs/DEVELOPMENT.md`, including earlier branch commits. Use semantics, not filenames, line count or only the latest commit. Any protected-contract change makes the combined candidate B; split only independently valid changes.

- A: author validation and self-check suffice under the adopted policy. Do not add ordinary human review, mandatory issue/PR, or repeated AI review. Current server requirements still apply.
- B: prepare one independent human review with the policy's response/decision deadlines. AI findings, assignment and reviewer silence are not human approval. Required approval is a merge gate, not a reason to leave implementation or PR preparation unfinished.

For an issue artifact use [issue-writing.md](../_shared/issue-writing.md). If explicitly requested to perform multi-round hardening, read [advanced-review.md](../_shared/advanced-review.md); ordinary careful completion does not trigger it.

## Bind proof to the candidate

Record the target main, candidate, environment, exact commands and observed results in one evidence record. Select actual checks from the local validation matrix; do not invent a universal `check-fast`. Include relevant failure, cleanup, compatibility, producer/consumer and installation/runtime checks. Governance-only changes require document and workflow-scenario checks, not unrelated scientific suites.

Run necessary checks within existing task and resource authorization. Missing required evidence blocks landing; optional unrun experiments remain limitations. Keep engineering acceptance separate from research effectiveness. A claimed inherited failure needs same-environment base reproduction and the policy's narrow exception route; do not change fixtures, scoring or thresholds to manufacture a pass.

Self-check the final diff using relevant [review-checklist.md](../_shared/review-checklist.md) items. Address concrete review blockers, separate optional suggestions, and recheck affected portions after fixes. Timeout routes to the designated backup under the policy; it never approves. Do not send extra review requests or messages outside authorized communication.

## Deliver within scope

For a PR, read [pr-writing.md](../_shared/pr-writing.md) and the target repository's template before drafting the body. Give reviewers the problem, expected behavior, and evidence on the PR page itself. Refresh the description when the candidate, validation, or review outcome changes, and read it back after publication.

Complete previously authorized actions without asking again. Local-only work stops locally. Creating or updating a PR does **not** authorize merging it. Authorized delivery to main includes a server-required short PR unless explicitly excluded. Prepare a governance adoption PR using `docs/development/rollout.md`; do not treat its proposed policy as already adopted for unrelated work.

Stage only task files and create focused commits when requested by the delivery scope. Before publication, refresh the intended main/head, inspect integration changes and rerun affected checks. Include formatter/generated changes in the candidate. Confirm required human approval still covers protected changes; nonsemantic synchronization does not automatically require a full new review.

Use normal fast-forward publication or the server's permitted PR route. Never force-push main, disable checks or bypass protection. If a write result is uncertain, inspect remote state before retrying. After two identical failures with no new evidence, change approach or report the concrete blocker rather than expanding permissions or looping.

For cross-repository work follow `docs/DEVELOPMENT.md` dependency rules: publish the compatible provider first, pin exact consumer dependencies, verify the actual nested checkout and record the tested combination. Do not initialize or upgrade a runtime dependency solely to install development skills. Restore a failing main using the policy's recovery route within authorization; irreversible data migrations need their specified recovery procedure.

## Hand off an independent PR review

When handing off a verified PR, recommend one independent review in a fresh chat in the same workspace. A coordinated set of PRs can share a review chat so the reviewer can trace cross-repository contracts. Open the chat only when the user explicitly asks and chat creation is available. Otherwise, give the user a ready-to-paste review prompt.

Point the reviewer to [`3-review-pr`](../3-review-pr/SKILL.md) and include the PR links, current base and head revisions, acceptance criteria, and paths to raw test or runtime evidence. Keep the handoff free of the implementation discussion and the author's conclusions. Ask for a read-only review of the actual diff and evidence, with actionable findings ordered by severity. Bind findings to the reviewed revisions and recheck affected parts after material changes.

This handoff is advisory by default. It adds no publication or merge gate and does not satisfy any required human approval. Record an independent review as completed only when its findings are available.

## Verify the integrated result and finish

Every publication to main must complete [post-merge-checks.md](../_shared/post-merge-checks.md) on the actual integrated SHA. PR-only delivery stops at the verified PR state and reports post-merge checks as not applicable yet.

Close linked issues only when their acceptance is actually met and closure is authorized. Completed code does not close an unfinished research experiment. Branch deletion is a separate authorized action under the policy's cleanup rules; retain original author credit and the original-head-to-delivery record.

Report what changed, A/B reason, candidate or landed SHA, checks and limits, applicable review and final local/remote state. Distinguish pushed/merged, post-merge validated, and experimentally effective; each needs its own evidence.

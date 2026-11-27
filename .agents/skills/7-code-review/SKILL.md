---
name: 7-code-review
description: Review a PR, branch, or working-tree change for behavioral defects, requirement
  coverage, and repository standards. Keep Standards and Spec findings distinct, verify
  actionable claims, and prioritize defects over style preferences.
metadata:
  upstream: mattpocock/skills
  upstream-ref: 24fe0ef7737efae15c87225755e9f6f5965e4888
  upstream-path: skills/engineering/code-review
---

# Code Review

Check both Standards (repository conventions and maintainability) and Spec (the behavior and scope the user requested). A change can satisfy either axis while failing the other.

## Fix the review scope

Use the requested PR, branch, commit range, or working-tree selection. Infer the target and base from existing PR metadata and task context when reliable; ask only if ambiguity would change the reviewed work.

- PR or branch: resolve base and head to commit IDs, use git diff <base>...<head> for merge-base comparison, and record the relevant commits.
- Staged changes: use git diff --cached.
- Unstaged changes: use git diff.
- All uncommitted work: use git diff HEAD and inspect in-scope untracked files separately. This command alone does not include untracked files.
- Exact two-commit comparison: use git diff <before> <after> when those snapshots are what the user requested.

Confirm the selected references and record what was actually covered. An empty diff for one selection is not evidence that other working-tree changes were reviewed. Respect independent repository boundaries.

## Read requirements and standards

Use the originating issue, user instructions, acceptance criteria, or supplied spec. Follow existing tracker access and repository conventions; a missing setup file does not require installing another workflow. If the requirement source is unavailable, state the coverage gap and still review observable behavior.

Read applicable project rules and the relevant caller/test context. Consult [standards heuristics](references/standards.md) when structural problems are relevant. Treat these as prompts for investigation, and report a smell only when it has a concrete impact on the requested work.

## Review and verify

- Standards: find documented convention violations, avoidable complexity, compatibility problems, and maintainability risks that matter for this change.
- Spec: find missing or partial requirements, incorrect behavior, regressions, and unrequested scope.
- Trace each finding through a real trigger, affected caller, or invariant. Verify claims with the smallest appropriate reproduction or existing check when execution is available.
- When a change crosses a contract or lifecycle boundary, identify the one or two facts that downstream behavior depends on. Follow what a symbol search can miss, such as persisted data, serialized payloads, config and feature flags, or startup and teardown order. Check the deciding fact through the smallest suitable check that exercises the affected path and input. State where evidence ends if execution is unavailable. [pstack blast-radius](https://github.com/cursor/plugins/blob/main/pstack/skills/blast-radius/SKILL.md)
- Keep independent passes for the two axes. For a substantial review, use separate read-only subagents when the environment permits delegation; a small diff can use separate passes in the same agent. Give them the same fixed diff and the minimum relevant requirements and standards.
- Preserve user edits. A review request produces findings; apply fixes when they are already authorized.

## Deliver the review

Lead with actionable defects in priority order. Give a precise file/line or diff location, the triggering condition, resulting impact, supporting evidence, and a concise repair direction. Label the axis, distinguish confirmed violations from judgement calls, and suppress style-only noise unless style review was requested.

Keep Standards and Spec coverage identifiable even when deduplicating shared findings. Summarize checks actually run and remaining coverage gaps. If there are no actionable findings, say so directly; avoid inventing refactors to fill the report.

---
name: 3-review-pr
description: Review a specific pull request, branch, or local diff for evidence-backed correctness and compatibility defects. Use for a change-level review; repository-wide quality audits and backlog triage have separate workflows.
---

# Review a specific change

Find actionable defects introduced by the change. Review the implementation independently: treat the PR description, checkboxes, CI status, and prior AI reviews as claims to verify, not substitutes for reading the code. Prioritize correctness and compatibility over summaries, formatting, and generic advice.

Read [../_shared/review-checklist.md](../_shared/review-checklist.md) before reviewing the diff.

## 1. Establish the review target

1. Read `AGENTS.md`, the PR description, linked issue, and relevant nested guidance.
2. Determine the actual base and head revisions. Do not assume that the local checkout or `main` is current.
3. Obtain the PR diff and changed-file list. Use GitHub metadata, a `.diff` URL, or local Git refs according to available tools.
4. Compare the stated scope, validation, and checklist with the actual diff. Record unavailable metadata or checks instead of silently guessing.

Fetching refs is allowed during a requested review. Use a separate scratch checkout if execution needs one; do not switch the user's active checkout. A review-only request does not authorize editing the candidate, posting comments, submitting a GitHub review, or merging. Previously authorized actions remain authorized.

## 2. Understand the change

- Read every changed hunk, then inspect the complete changed functions and relevant callers.
- Compare modified behavior with the base revision to distinguish introduced defects from pre-existing code.
- Trace contracts through the actual module map and downstream consumers. In Apollo these include `task_service`, `workflows`, `reasoning`, `tool_execution`, `records`, `domains`, and `integrations`; do not assume those names in other repositories.
- Inspect changed and nearby tests. Check whether assertions can fail for the intended reason.
- Treat generated files and vendored code as evidence, not the primary review surface.
- Check for an overlapping open PR when the change appears to duplicate active work; report overlap as coordination context, not a code defect.

For large PRs, review by risk-bearing behavior rather than file order.

## 3. Validate candidate findings

Report a finding only when all are true:

- the change introduces or exposes the problem;
- a concrete input, state, or execution path reaches it;
- the impact is observable and relevant;
- the cited line is in the diff, or the base-branch cross-check is clearly identified;
- the proposed fix addresses the cause without relying on speculation.

Trace suspicious behavior before reporting it. Do not invent findings to make the review look complete. Do not report style preferences unless they create a defect or violate an enforced repository rule.

## 4. Run proportionate checks

Choose checks by impact using `docs/DEVELOPMENT.md`. Start with affected tests/static checks; add contract, full CPU, install, or real runtime checks when applicable. Documentation and skill changes need document and workflow-scenario checks, not unrelated runtime suites. For GPU, credentialed, network-heavy, or long-running validation, use the task's existing budget; ask only when it does not cover the work.

Distinguish clearly among:

- checks run and passed;
- checks run and failed;
- checks not run, with the reason.

A passing test suite does not replace code-path review.

Separate concrete blockers from optional suggestions. A single substantive review is the ordinary route; read [advanced-review.md](../_shared/advanced-review.md) only when the user explicitly requests multi-round hardening. An AI review is supporting evidence, not a maintainer's review. After a fix, review the affected portions.

## 5. Write the review

Start with findings ordered by severity. Use this shape for each finding:

```text
[P1] Short imperative title — path/to/file.py:123
Impact: Concrete failure scenario and affected behavior.
Evidence: Why this change causes the failure, including relevant contract or base-branch evidence.
Suggested fix: Smallest practical correction or test.
```

Use `P0` for catastrophic release-blocking failures, `P1` for high-impact merge blockers, `P2` for real defects with limited impact, and `P3` only for minor actionable problems. Avoid padding with low-value `P3` findings.

After findings, include:

- `Questions` only for uncertainties that materially affect correctness;
- `Validation` with commands actually run and residual gaps;
- `Summary` in no more than three sentences.

If no qualifying findings exist, say `No actionable findings.` and still state untested or residual risks.

## 6. When review and merge are both requested

A read-only review ends with findings and evidence. If the task explicitly includes merging (for maintainers), continue within that scope: classify the **entire** base-to-candidate range under `docs/DEVELOPMENT.md` and confirm applicable checks, unresolved blockers and branch-protection requirements. An AI review or an assignee is not a maintainer's approval.

Refresh the remote base and head before merging. Inspect integration changes and rerun affected checks. Use the normal merge route; never force-push `main` or bypass branch rules. On an uncertain write result, query the remote before retrying.

After a merge, complete [post-merge-checks.md](../_shared/post-merge-checks.md) against the **actual merged commit**. Report merge and validation separately; close the issue only when its acceptance is met. A merge does not imply deployment, paid evaluation, extra messages or branch deletion.

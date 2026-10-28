---
name: land-change
description: Classify, verify, and land a scoped change under the adopted AlphaApollo, AlphaDiana, or AlphaHebe main-integration policy. Use when choosing direct-main versus reviewed landing or finishing an authorized change; a read-only review or policy discussion does not authorize publication.
---

# Land a change

Read the target repository's `AGENTS.md`, `DEVELOPMENT.md` sections 2–7, and the relevant part of `docs/development/validation.md`. Resolve those paths from the target Git root, not from another checkout or a dependency. If the policy is absent or not adopted, follow existing repository rules and report the gap; do not install policy or relax protections as an incidental fix.

## Choose the route

Inspect the actual diff and affected callers. Classification and proof must cover the entire pending diff and commit range from the current target main to the candidate head, not only the worktree, index, or last commit. Classify by semantics using DEVELOPMENT: A has no protected-contract change; any B condition makes the combined diff B. A tiny scorer/config/default change or a docs-only policy relaxation can be B. State the reason briefly. Split only independently valid changes, never fragments that conceal a protected change.

For A, do not add a PR, human-review requirement, repeated AI review, or unrelated cleanup. Follow any PR and approval requirements still enforced by current server rules until an authorized policy change removes them. For B, prepare the single-review route with an independent human reviewer and the policy's response deadline. Existing repository review tools may assist, but AI approval is not human approval. Use an available `review-pr` workflow only when it applies; do not invoke `review-fix-loop` by default.

## Bind proof to code

Identify the authorized remote and branch, current main SHA, candidate SHA, environment and relevant checks. Read the local validation appendix; choose concrete affected tests and consumers, not an invented `check-fast` command. Preserve stricter existing requirements until the policy migration has actually replaced them.

Run applicable checks. Include failure/cleanup/compatibility proof for affected contracts and actual install/runtime evidence where required. Do not run GPU, paid-model or other external work beyond the task's existing authorization. Missing necessary proof blocks landing; nonessential unrun experiments remain explicit limitations. Keep implementation acceptance separate from research-effectiveness claims.

If a failure is claimed to be inherited, verify it on the stated base in the same environment and follow the narrow B exception route. Do not weaken fixtures, thresholds or gates to manufacture a pass.

## Land within authority

Proceed with previously authorized publication without asking again. If the task only authorizes local work, finish the local change and report its ready state; skill invocation alone does not authorize remote writes, messages, branch deletion, deployment, or permissions changes.

Authorization to deliver the change to main includes a server-required short PR as the delivery path unless the user explicitly excludes it. A request only to create or assign a PR does not authorize merging it. Prepare an adoption PR limited to governance files using the document/workflow checks in `docs/development/rollout.md`; this does not waive server-required checks or apply the proposed policy to other work before adoption.

Preserve unrelated files and use an isolated work directory. Synchronize against the intended main, inspect the final diff, and verify the candidate. If formatting or generated artifacts change, include them and rerun affected checks. Use normal fast-forward publication or the server's allowed short-PR route. Never force-push main, bypass branch rules, or disable checks.

If main advanced, integrate and rerun affected verification; do not relabel old-SHA results as new proof. Recheck that human approval still covers the B change. Nonsemantic synchronization does not automatically require a fresh full review. Do not rewrite published history merely to retry a push.

One substantive review decision is sufficient. Address concrete blockers; keep optional suggestions separate. Reviewer timeout routes to the named backup, never automatic approval. Do not send review requests or other external messages unless the task authorizes that communication. A new unresolved correctness finding still blocks landing.

After publication, verify the actual remote SHA and report local checks, remote CI and material limits separately. If the result of a write is uncertain, inspect remote state before retrying. After two identical failures without new evidence, change approach or report the concrete blocker; do not loop or widen permissions.

Use DEVELOPMENT section 8 only when branch cleanup is in scope, and section 9 for cross-repository dependencies. Preserve credit and the original-head-to-delivery record. Require a verified recoverable archive reference for unmerged content that must be retained; fully integrated or fully replaced branches with no remaining content or active dependents do not need an extra archive reference. Do not initialize or upgrade a runtime submodule solely to obtain development skills.

## Output

Report classification, what changed, candidate/landed SHA, checks and limits, applicable review, and final remote or local-only state. Keep one concise evidence record. Do not claim merged, pushed, CI-green or experimentally effective without the corresponding result.

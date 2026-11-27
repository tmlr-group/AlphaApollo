# Explicit multi-round hardening

This reference preserves the substantive review/fix method from `review-fix-loop`. Read it only for an explicitly requested iterative hardening task or a requested goal prompt for that task. It is not the ordinary completion gate, and AI rounds never replace the policy's independent human approval or authorize merging.

## Set a bounded acceptance rule

Resolve repository, PR, actual base/head, worktree, remote state, feedback, validation and authorized endpoint. Preserve unrelated work and do not rewrite published history or merge without task authority. Set the requested round count or stopping criterion before starting; if the user specifies three consecutive clean reviews on one HEAD, apply the strict rule below. Do not add that rule to an ordinary review or vaguely careful completion request.

Keep a noncommitted ledger outside the repository with each round's base/head, lens, inspected paths, findings, repairs, checks and remaining criterion. Use [review-checklist.md](review-checklist.md) for review evidence and [write-clear-code.md](write-clear-code.md) for repairs. These are passive references, not recursive skill calls.

## Review, repair and verify

Review the complete relevant base-to-head change, tracing real downstream consumers and tests, not just the newest commit. Useful complementary lenses are:

1. Local correctness, malformed input, invariants, failure, cancellation and resource cleanup.
2. Identity, ordering, retry, partial success, concurrency, persistence, defaults and consumer compatibility.
3. Security, portability, dependencies, maintenance, artifacts and accuracy of the PR's final claims.

Report only reachable, concrete defects introduced or exposed by the change. Do not invent future requirements or expand the task into unrelated refactoring. Distinct lenses are useful; repeated wording or test reruns are not independent substantive reviews.

For an actionable finding, make the smallest authorized correction at the owning boundary, add relevant regression evidence, run affected checks and refresh the candidate/remote state. Commit and push repairs only within scope. A successful repair test is not itself a clean review. If a real blocker cannot be resolved within authority, record the evidence and remaining owner/action rather than hiding it or looping.

## Strict streak when explicitly requested

Count clean reviews only on the same exact final HEAD. Reset the streak on an actionable finding; any code/test/committed documentation/artifact change or new commit; a materially changed base; relevant unresolved feedback/check failure; or unexplained worktree changes. Do not make empty commits to distinguish rounds. Stale PR metadata must be reconciled before final acceptance, but metadata-only corrections do not manufacture a new code revision.

For other bounded hardening requests, preserve valid evidence and recheck changed surfaces; do not silently import the stricter streak rule. If repeated attempts produce the same blocker without new evidence, change approach or report it instead of launching endless rounds.

## Finish honestly

Confirm the final candidate matches the remote PR head, targeted and broad relevant checks cover it, required human approval is current, dependencies/artifacts changed only as intended and the PR description matches the result. Report the rounds actually performed and any unresolved limits. Leave the PR unmerged for a PR-only task; authorized main integration also requires [post-merge-checks.md](post-merge-checks.md).

When asked for a goal prompt instead of execution, express the same state, authority, criterion, ledger and completion checks in the prompt. Writing the prompt does not execute the reviews.

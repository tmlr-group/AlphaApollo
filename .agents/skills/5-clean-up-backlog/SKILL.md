---
name: 5-clean-up-backlog
description: Triage existing issues, PRs, and branches to identify actual blockers, owners, next actions, and authorized closure or integration. Use when unfinished work is accumulating; this is queue maintenance rather than a whole-codebase quality audit.
---

# Clean up the work queue

Read the target repository's [AGENTS.md](../../../AGENTS.md) and [DEVELOPMENT.md](../../../DEVELOPMENT.md), especially review deadlines, branch cleanup, recovery, and cross-repository dependencies. Begin from the requested repositories and time window; state inventory coverage and observation time.

## Find what is actually waiting

Inspect current issue acceptance criteria, PR state and discussions, real review decisions, candidate/check evidence, branch heads, and dependent work. Include older items still blocking current delivery; a recent-activity window alone does not describe the backlog. Inspect only enough code to establish status, patch coverage, and dependencies, rather than expanding into a general architecture review.

Classify each relevant item using concrete evidence:

| State | Next decision |
| --- | --- |
| In progress or waiting for author | What is the next independently deliverable piece? |
| Waiting for review | Who has accepted review responsibility, and which decision is missing? |
| Waiting for validation or environment | Which exact check or resource is unavailable, and who can resolve it? |
| Waiting for dependency | Which provider revision or preceding PR is needed? |
| Approved, ready to land | Does approval and verification cover the final candidate and server requirements? |
| Delivered, not closed | Are all acceptance conditions actually met, including post-merge checks? |
| Paused, superseded, or duplicate | What remains unique, and what must be retained or linked? |

For each item record repository, issue/PR/branch, head SHA where applicable, actual owner or `unassigned`, evidence for the blocker, next action, and agreed deadline or a clearly labeled proposed deadline. PR assignee is not proof of review acceptance. Use actual ready-for-review and decision events to measure waiting; `updated_at` and bot comments are not review start or human response. Apply the policy's working-time deadlines and backup route; timeout is never approval.

## Separate a cleanup proposal from authorized mutations

When asked for an inventory or recommendations, return a compact action list without changing remote state. When cleanup actions are authorized, finish those actions and verify their results; do not seek the same permission again. Preserve unaffected metadata and work. Publishing comments, changing assignment, closing issues, merging PRs, and deleting branches must fall within the task's actual authorization.

For closure, check the issue's full acceptance conditions. An implementation merged while an agreed evaluation is pending is only partial delivery. A duplicate needs compared scope and a linked replacement, not a similar title. Preserve original authorship and the source-head-to-delivery record.

For branch deletion, age and the absence of an open PR are insufficient. Compare actual patch or feature coverage after squash/rebase, inspect unique commits and active stacked/dependent branches, and protect uncommitted work and ongoing experiments. Follow DEVELOPMENT's archive rules: retained unmerged content needs a verified, recoverable reference before deletion; fully integrated or fully replaced content with no remaining dependents does not need a redundant archive. Record original branch, head, owner, replacement or archive, and reason.

## Complete authorized integration

Queue cleanup does not waive landing gates. Before an authorized merge, classify the entire target-main-to-candidate range, check final-candidate evidence using the [local validation matrix](../../../docs/development/validation.md), obtain required independent human approval for class B, and honor current server rules. Recheck changes introduced by synchronization; never force-push main or weaken checks. PR creation or assignment alone does not authorize merge.

After any main publication, follow [post-merge checks](../_shared/post-merge-checks.md) on the actual integration SHA before reporting full completion or closing remaining acceptance work. If integration or a remote mutation has an uncertain result, read current state before retrying. After two identical failures without new evidence, change approach or report the specific blocker rather than looping or expanding permissions.

Report confirmed completed actions separately from pending proposals, including preserved content and unresolved owners. Success is less unexplained waiting and more verified delivery, not the number of branches deleted.

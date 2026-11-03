---
name: 1-raise-issue
description: Turn a chosen idea, bug, design question, or research proposal into a scoped issue with evidence and acceptance criteria. Use to draft, create, or improve an issue; an already clear small fix does not need a new issue.
---

# Raise an actionable issue

Read the target repository's `AGENTS.md`, relevant issue template and the affected code or existing issue. Use [issue-writing.md](../_shared/issue-writing.md) for the applicable writing guidance. Resolve repository paths from the target Git root, even when this skill is supplied by another repository.

Start from the developer's chosen direction. If the input is still a set of unselected proposals, return it for selection rather than treating the first recommendation as accepted. Do not automatically create an issue for every proposal.

## Prepare the task

- Search open and closed issues/PRs for distinctive components, errors and outcomes. Reuse recent relevant search evidence; record inaccessible sources. Compare scope and acceptance before calling something a duplicate.
- For a bug, give actual behavior, a minimal reproduction, expected behavior and known version/environment. For an implementation proposal, give the outcome, owner or `Unassigned`, scope, acceptance and dependencies.
- Add contract, migration and ownership details only when boundaries need them. A research issue also states the hypothesis, comparator, protocol, resources and evidence that could answer the question; a negative result may satisfy acceptance.
- Read existing discussion before rewriting. Preserve accepted decisions and attribution, resolve substantive ambiguity, and distinguish facts from assumptions. Do not manufacture implementation or experiment results.
- Keep implementation and its necessary verification together when they deliver one outcome. Split genuinely independent work, not each workflow stage into a new ticket.

## Deliver at the requested endpoint

For a draft request, return a concise title and Markdown body matching the local template. State only missing facts that affect readiness. Suggested ownership is not accepted ownership.

For an authorized create/update request, verify the repository and target, publish the prepared artifact and requested metadata, then confirm the resulting URL and state. Do not ask again for publication already requested. This does not authorize implementation, experiments, assignment of extra people, or unrelated messages. A task explicitly covering those next actions may continue from the issue's accepted requirements without recursively invoking another skill.

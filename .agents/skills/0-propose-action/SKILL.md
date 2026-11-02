---
name: 0-propose-action
description: Propose evidence-based contribution options when a developer wants to help but has not chosen a task. Use repository goals and current work to offer useful choices, then wait for the developer to select one before turning it into an action, issue, or evaluation.
---

# Propose contribution options

Help a contributor choose worthwhile work. Read the target repository's [AGENTS.md](../../../AGENTS.md) and relevant roadmap or project guidance. Use [SKILLS.md](../../../SKILLS.md) for entry-point boundaries and [DEVELOPMENT.md](../../../DEVELOPMENT.md) for policy; these paths refer to the target Git root, not a dependency checkout.

## Ground the choices

Use the developer's stated interests, available time, experience, and computing resources. Infer reasonable defaults where possible and disclose assumptions instead of blocking on a long questionnaire.

Inspect enough current roadmap, relevant open/closed issues, PR discussions, branches, code, and experiment evidence to identify real opportunities. Search for overlapping work before proposing a new implementation. Distinguish an unclaimed task from work already owned or actively underway. An issue's age or a branch's name does not establish its status. Report source revision or observation time and unavailable sources; do not present local or stale evidence as a complete live inventory.

Prefer a small useful set, usually three to five proposals. Include quick contributions, important blockers, research questions, or new capabilities as the evidence warrants. Leave room for creativity and valuable negative research results; do not reduce contribution to mechanical cleanup or invent a candidate to fill a category.

## Present selectable proposals

Give each proposal a stable short label and explain:

- **Value and evidence:** the problem or hypothesis, its relationship to current goals, and concrete source links or code locations.
- **Overlap and ownership:** related work, current owner if known, dependencies, and a possible collaboration boundary. An owner suggestion is not an assignment.
- **Effort and resources:** a rough range, relevant uncertainty, and any required environment or compute budget.
- **Deliverable and acceptance:** an observable implementation, diagnostic result, or experiment outcome. An experiment need not improve the metric to answer its question.
- **First step and destination:** what would happen after selection, and whether the selected work needs a concrete action, an issue draft, or an evaluation plan. A small fix need not acquire an issue merely to enter the workflow.

A recommendation may identify the best fit and explain why, but the developer makes the choice. Do not start the proposed first step as part of discovery.

## Wait for selection, then make it concrete

End the proposal stage by inviting the developer to choose a label, combine compatible options, or suggest a different direction. **Do not automatically choose, create or assign issues, change code, publish a plan, or launch an evaluation.** Silence, elapsed time, a recommendation, and an earlier general desire to contribute are not selection. Read-only evidence gathering may continue while useful.

Once the developer selects an option, preserve that selection and existing authorization; do not ask them to choose again. Turn the choice into the concrete next artifact in the same task: an implementation action with acceptance criteria, an issue draft or authorized issue update, or an evaluation plan with scope and budget. An explicit request to execute the selected action authorizes its ordinary necessary work; selecting an idea alone does not grant unrelated remote publication, assignment, or expensive compute.

Hand off the selected proposal, evidence, acceptance criteria, and authorization boundary as work products. The next phase follows its applicable workflow without recursively invoking all numbered skills. If the user already supplied a concrete task, start that task instead of making them pass through a proposal stage.

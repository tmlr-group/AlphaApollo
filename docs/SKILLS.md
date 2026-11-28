# Development skills guide

AlphaApollo ships optional development workflow skills for coding agents in the
repository-root `.agents/skills/` directory (`.claude/skills` is a local alias).
They complement [AGENTS.md](../AGENTS.md), [CONTRIBUTING.md](../CONTRIBUTING.md),
the [development guide](DEVELOPMENT.md) and the [installation guide](INSTALL.md);
they do not replace review or validation.

**Choose one primary skill for the task and continue from the existing state.**
A small, well-defined fix can start with skill 2 without first creating an
issue.

## Choose a skill

| What you want to do | Skill | Main outcome |
| --- | --- | --- |
| Contribute, but have not chosen a task | [0-propose-action](../.agents/skills/0-propose-action/SKILL.md) | Evidence-backed proposals for the developer to choose from |
| Clarify a chosen direction or create an issue | [1-raise-issue](../.agents/skills/1-raise-issue/SKILL.md) | A task with a clear goal, scope, acceptance criteria and dependencies |
| Implement, fix, refactor, or finish an existing pull request | [2-implement-and-deliver](../.agents/skills/2-implement-and-deliver/SKILL.md) | Implementation, verification and the requested delivery |
| Review a pull request or local diff | [3-review-pr](../.agents/skills/3-review-pr/SKILL.md) | Evidence-backed findings and merge blockers |
| Inspect source quality, module structure, or test gaps | [4-check-code-quality](../.agents/skills/4-check-code-quality/SKILL.md) | Prioritized findings with code evidence |
| Move existing pull requests, issues and branches toward completion | [5-clean-up-backlog](../.agents/skills/5-clean-up-backlog/SKILL.md) | Confirmed blockers and next actions |
| Run system tests, full benchmarks, replications, or comparisons | [6-run-evaluation](../.agents/skills/6-run-evaluation/SKILL.md) | Reproducible execution evidence and conclusions with clear limits |
| Review a change against both repository standards and requirements | [7-code-review](../.agents/skills/7-code-review/SKILL.md) | Separate Standards and Spec findings for the selected scope |

## Use the workflows

### 0-propose-action: propose options and wait for a choice

Use this when a developer wants to contribute but has no specific task. The
agent inspects the roadmap, relevant issues, pull requests and code, avoids
duplicating active work, and usually offers three to five proposals. Each states
its value and evidence, overlap, estimated effort and resources, deliverable and
first step. **The developer chooses before anything is turned into an action,
issue or evaluation plan.**

Example: `$0-propose-action I have two hours today, know Python, and have no GPU. Suggest worthwhile contributions and wait for me to choose.`

### 1-raise-issue: turn a direction into an actionable task

Include the goal, current facts, scope, acceptance criteria and dependencies.
Research tasks also need a hypothesis, comparator, metrics and result location.
Search related work first. Small fixes do not require an issue, and a request
for a draft does not imply publishing it.

Example: `$1-raise-issue Draft an issue for the selected experiment. Specify the comparator, budget, and evidence that would answer the question. Do not publish it yet.`

### 2-implement-and-deliver: continue through the requested delivery

Use this for implementation, bug fixes, refactoring, CI repairs, review feedback
and cross-repository adaptations. Continue from existing code, issues or pull
requests instead of creating duplicates. The requested endpoint may be local
changes, a commit or a pull request. Classify the complete diff as ordinary or
contract-affecting under the [development guide](DEVELOPMENT.md#change-categories);
even a one-line scorer or default change can be contract-affecting.

Example: `$2-implement-and-deliver Fix the target issue, run the applicable checks, and update the existing PR without merging it.`

### 3-review-pr: review a specific change

Verify the actual base and head, diff, call paths and validation evidence.
Separate blocking defects and missing evidence from non-blocking suggestions. A
review-only request ends with findings: it does not edit code, post comments,
approve or merge.

Example: `$3-review-pr Review the open PR for recovery and resource-cleanup defects. Report only evidence-backed findings.`

### 4-check-code-quality: inspect source and structure

Use this for a focused module check or a broader review. Each finding needs code
evidence, concrete impact, priority and acceptance criteria. The
[systematic review protocol](../.agents/skills/4-check-code-quality/references/systematic-review.md)
covers budgeting, full and incremental coverage, and checkpoints for recurring
reviews. Hand off fixes to skill 2.

Example: `$4-check-code-quality Review alphaapollo/workflows for duplicated authority and missing regression tests. Report findings only.`

### 5-clean-up-backlog: move existing work toward completion

Distinguish work in progress, waiting for the author, review, an environment or
a dependency, ready to land, delivered but not closed, and paused or superseded
work. Record blocker evidence and the next action. Branch age alone is not a
reason to delete a branch.

Example: `$5-clean-up-backlog Inventory my open PRs and branches. Explain what each is waiting for and how it can be completed. Do not change remote state yet.`

### 6-run-evaluation: verify systems and run research experiments

Ordinary affected unit tests remain part of skill 2. Use skill 6 for full
benchmarks, end-to-end checks, cross-repository integration, replications,
baseline comparisons and ablations.

| Mode | Question | What the conclusion must establish |
| --- | --- | --- |
| System verification | Does the system meet its contracts and complete the intended workload correctly? | Coverage, pass/fail/invalid/missing results, environment and contract outcomes |
| Research experiment | Does the method help, and which factors affect the result? | Controlled variables, comparability, repeatability, measured effects and uncertainty; negative results are valid |

Freeze the code revisions, dependency versions, environment, model or service
identities, data and split, configuration, seeds, budget and protocol before
running. A smoke run does not substitute for a full evaluation. Do not change
scoring or thresholds to manufacture an improvement. See the
[evaluation protocol](../.agents/skills/_shared/evaluation-protocol.md).

Example: `$6-run-evaluation Run the full benchmark at the specified revision in system-verification mode within the stated budget, and record coverage, results, and cost.`

### 7-code-review: review standards and spec for a selected change

Use this when the review calls for separate Standards and Spec findings on a pull
request, branch, commit range or working-tree diff. Standards covers repository
conventions and maintainability; Spec covers requested behavior and scope.

Example: `$7-code-review Review only my staged changes against the issue requirements. Report Standards and Spec findings separately.`

## Shared references

`.agents/skills/_shared/` holds references loaded as needed. It has no
`SKILL.md` and adds no discoverable workflow.

| Reference | Purpose |
| --- | --- |
| [issue-writing.md](../.agents/skills/_shared/issue-writing.md) | Requirements, contracts, acceptance criteria and rewriting an issue |
| [pr-writing.md](../.agents/skills/_shared/pr-writing.md) | Reviewable pull request descriptions |
| [review-checklist.md](../.agents/skills/_shared/review-checklist.md) | Concrete defects and supporting evidence |
| [write-clear-code.md](../.agents/skills/_shared/write-clear-code.md) and [code-patterns.md](../.agents/skills/_shared/code-patterns.md) | Implementation and structure guidance with AlphaApollo examples |
| [advanced-review.md](../.agents/skills/_shared/advanced-review.md) | Explicitly requested multi-round hardening |
| [post-merge-checks.md](../.agents/skills/_shared/post-merge-checks.md) | Checks after a change lands on `main` (maintainers) |
| [evaluation-protocol.md](../.agents/skills/_shared/evaluation-protocol.md) | Run manifests and reporting for evaluations |

Handoffs between skills carry requirements, issues, code revisions, pull
requests, review findings and experiment records; skills do not invoke one
another. Loading a skill grants no new review, messaging or publication
authority.

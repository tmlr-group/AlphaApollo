# Development Skills Guide

AlphaApollo stores its complete development workflow skills and shared references directly in the repository-root `.agents/skills/` directory (no external Core redirect manifest). Read this repository's [AGENTS.md](../AGENTS.md), [DEVELOPMENT.md](DEVELOPMENT.md), and [validation commands](development/validation.md) for local policy, authorization, and checks.

**Choose one primary skill for the task and continue from the existing state.** A small, well-defined fix can start with skill 2 without first creating an issue, opening a PR, or arranging an extra human review. The repository's adopted policy and current server requirements still apply.

## Choose a skill

| What you want to do | Skill | Main outcome |
| --- | --- | --- |
| Contribute, but have not chosen a task | [0-propose-action](../.agents/skills/0-propose-action/SKILL.md) | Evidence-backed proposals for the developer to choose from |
| Clarify a chosen direction or create an issue | [1-raise-issue](../.agents/skills/1-raise-issue/SKILL.md) | A task with a clear goal, scope, owner, acceptance criteria, and dependencies |
| Implement, fix, refactor, or finish an existing PR | [2-implement-and-deliver](../.agents/skills/2-implement-and-deliver/SKILL.md) | Implementation, verification, and the requested delivery |
| Review a PR through the repository workflow or assess a change for integration | [3-review-pr](../.agents/skills/3-review-pr/SKILL.md) | Evidence-backed findings, merge blockers, and authorized integration |
| Inspect source quality, module structure, or test gaps | [4-check-code-quality](../.agents/skills/4-check-code-quality/SKILL.md) | Prioritized findings and, for a systematic review, a per-repository coverage record |
| Move existing PRs, issues, and branches toward completion | [5-clean-up-backlog](../.agents/skills/5-clean-up-backlog/SKILL.md) | Confirmed blockers, owners, next actions, and authorized completion |
| Run system tests, full benchmarks, replications, or comparisons | [6-run-evaluation](../.agents/skills/6-run-evaluation/SKILL.md) | Reproducible execution evidence and conclusions with clear limits |
| Review a selected PR, branch, commit range, or working-tree diff against both repository standards and requirements | [7-code-review](../.agents/skills/7-code-review/SKILL.md) | Separate Standards and Spec findings for the selected scope |

## Use the workflows

### 0-propose-action: propose options and wait for a choice

Use this when a developer wants to contribute but has no specific task, has finished their current work, or needs a suitable task for their available time, experience, and equipment.

Inspect the current roadmap, relevant issues, PRs, branches, and experiment results. Avoid duplicate implementations and do not present someone else's active work as unclaimed. Usually offer three to five proposals; offer fewer when evidence is limited. Options can include small fixes, unblocking work, replications, ablations, new capabilities, or new modules. Leave room for creative contributions rather than offering only mechanical cleanup, and do not invent work to fill a category.

Each proposal states its value and evidence, existing ownership and overlap, estimated effort and resources, deliverable and acceptance criteria, and first step. Label estimates and assumptions. A negative research result can be a useful outcome when it answers a clear question.

**Let the developer choose, combine, or revise the proposals before turning a selected proposal into a concrete action, issue, or evaluation plan.** Do not proceed without an explicit choice; silence and elapsed time do not count. Do not automatically claim work, publish an artifact, or launch an experiment. Reuse an existing explicit choice. Choosing a direction alone does not authorize remote writes or additional paid resources. Once the choice and execution authority are clear, continue without requiring another skill invocation or repeated confirmation at every stage.

Example: `$0-propose-action I have two hours today, know Python, and have no GPU. Suggest worthwhile contributions and wait for me to choose.`

### 1-raise-issue: turn a direction into an actionable task

Include the goal, current facts, scope, owner or unassigned status, acceptance criteria, and dependencies. Research tasks also need a hypothesis, comparator, metrics, and result location. Public-contract or cross-repository work needs explicit boundaries and a migration plan. Search related work first and reuse established requirements and existing issues.

Small fixes do not require an issue. Implementation and its necessary verification can stay in one task when they deliver one outcome. Drafting and publishing follow the task's authorization; a request for a draft does not authorize publication.

Example: `$1-raise-issue Draft an issue for the selected experiment. Specify the comparator, budget, and evidence that would answer the question. Do not publish it yet.`

### 2-implement-and-deliver: continue through the requested delivery

Use this for implementation, bug fixes, refactoring, CI repairs, review feedback, cross-repository adaptations, and main recovery. Continue from existing code, issues, or PRs instead of creating duplicates. The requested endpoint may be local changes, a PR, or main.

The author owns verification and integration. Ordinary changes do not default to waiting for human review; high-risk changes require independent human approval. Classify the actual contracts and the complete pending diff: even a one-line scorer or shared-default change can be high risk. AI review does not replace required human approval.

After publishing to main, complete the quick checks below before reporting delivery as complete. A PR-only request stops at the PR. If implementation is delivered but a research experiment remains unfinished, mark only the completed subtask rather than closing the entire research issue.

Example: `$2-implement-and-deliver Fix #123, run the applicable checks, and update the existing PR without merging it.`

### 3-review-pr: review a specific change

Use this for the repository's review workflow when a PR, branch, or local diff needs findings tied to validation evidence, merge blockers, or merge readiness.

Verify the actual base and head, diff, call paths, and validation evidence. Separate blocking defects and missing required evidence from non-blocking suggestions. After a fix, recheck the affected portions; three full review rounds are not the default.

A review-only request ends with findings: do not edit code, publish comments, approve, or merge. When review and integration are both explicitly authorized, satisfy required human approval, final-candidate checks, and server rules, then integrate and verify the actual integrated SHA. Complete already authorized actions without repeated permission requests.

Example: `$3-review-pr Review #456 for recovery and resource-cleanup defects. Report only evidence-backed findings.`

### 4-check-code-quality: inspect source and structure

Use this for a focused module check or a systematic review. Establish the time and resource budget before drafting the review plan. The [systematic review protocol](../.agents/skills/4-check-code-quality/references/systematic-review.md) defines the budget, first full audit, weekly changes since each repository's last completed review, affected consumers, and checkpoint recovery. Each finding needs code evidence, concrete impact, priority, ownership, and acceptance criteria.

When publication is authorized, reuse the standing issue for each repository and write its title, body, and review comments in English. Update the title to the Hong Kong start date of the current run and close the issue when the agreed acceptance is met. Link separately actionable work from the owning repository and hand off fixes or refactors to skill 2.

Example: `$4-check-code-quality Run the four-repository systematic review within 12 hours on this 128 GB Mac. Set the budget before planning. Freeze each default branch, use its last completed checkpoint, and establish a full baseline where one is missing. Update each repository's standing issue and return the four run records by the deadline.`

### 5-clean-up-backlog: move existing work toward completion

Distinguish work in progress, waiting for the author, review, validation environment, or dependencies, approved work awaiting integration, delivered work awaiting closure, and paused or superseded work. Record the actual owner or unassigned status, blocker evidence, next action, and agreed timing. Measure waiting from actual state transitions; `updated_at` and bot comments do not establish when a human accepted review responsibility.

Branch age and the absence of an open PR are not reasons to delete a branch. Before closure or archival, check acceptance criteria, unique patches, actual coverage after squash merges, and active dependencies. Establish and verify a recoverable reference for unmerged content that must be retained. Bulk closure, deletion, reassignment, and messaging must be within the task's authorization. Authorized integration still requires applicable review, validation, and post-merge checks.

Example: `$5-clean-up-backlog Inventory issues, PRs, and branches across the four repositories. Explain who each item is waiting for, what is missing, and how it can be completed. Do not change remote state yet.`

### 6-run-evaluation: verify systems and run research experiments

Ordinary affected unit tests remain part of skill 2. Use skill 6 for full benchmarks, end-to-end checks, cross-repository integration, replications, baseline comparisons, and ablations.

| Mode | Question | What the conclusion must establish |
| --- | --- | --- |
| System verification | Does the system meet its contracts and complete the intended workload correctly? | Coverage, pass/fail/invalid/missing results, environment, and contract outcomes |
| Research experiment | Does the method help, and which factors affect the result? | Controlled variables, comparability, repeatability, measured effects, and uncertainty; negative results are valid |

A full benchmark can serve either mode. If the user requests only a full evaluation under an established protocol, run that protocol and report its metrics without adding an expensive unrequested comparison. If both questions are in scope, assess them separately; completing a run does not establish that a method is effective.

Freeze the actual code SHAs, cross-repository pins, environment, model or service identities, data and split, configuration, seeds, budget, and protocol. Perform the necessary preflight, then execute the agreed full scope. A smoke run cannot substitute for a full evaluation. Reuse the approved resource budget; if required resources or budget are missing, report the blocker rather than silently increasing cost.

Preserve run identities, reproducible commands, raw evidence, failures, invalid and missing results, cost, and elapsed time. Follow existing recovery semantics, keep a running checkout fixed instead of following main, and retain earlier versions' results. Do not change scoring or thresholds to manufacture an improvement. Keep manifests, summaries, and artifact links in the repository; store large artifacts in the agreed experiment storage.

Example: `$6-run-evaluation Run the full benchmark at the specified revision in system-verification mode. Use the approved budget and record coverage, results, and cost.`

### 7-code-review: review standards and spec for a selected change

Use this when the review calls for separate Standards and Spec findings on a PR, branch, commit range, or working-tree diff. Standards covers repository conventions and maintainability. Spec covers requested behavior and scope. For working-tree reviews, use the requested selection of staged, unstaged, or all uncommitted changes.

Example: `$7-code-review Review only my staged changes against the issue requirements. Report Standards and Spec findings separately.`

## Verify every integration into main

The shared procedure is [_shared/post-merge-checks.md](../.agents/skills/_shared/post-merge-checks.md). The workflow performing integration owns these checks: skill 2, or skill 3 or 5 when integration is authorized. No additional skill selection is needed.

- Verify the actual SHA integrated into remote main; a PR head is not a substitute for a squash commit. Use an isolated checkout or CI to protect existing work and experiments.
- Select existing import, CLI, configuration, minimal execution-path, and regression checks according to impact. Contract or pin changes need the affected consumer's minimal integration check; packaging changes need applicable installation checks. Documentation and policy changes need formatting, links, and relevant workflow checks rather than scientific suites.
- Reuse valid evidence from the same integrated SHA and an appropriate environment. If main advances, state the revision actually covered; a claim about the latest main requires checking the intervening changes. Do not invent a universal smoke command.
- Record SHA, environment, commands, results, duration, and limits. Smoke checks establish only the tested minimum path, not all functionality or research effectiveness.
- On failure or missing required evidence, report **merged, validation failed/pending**, identify an owner, and prioritize recovery. Within existing authorization and policy, apply a precise revert or fix and verify again; do not force-push or skip checks. Do not claim the related issue's acceptance is complete. If it was auto-closed prematurely, reopen it or create a linked regression record when authorized.

## Other common scenarios

| Scenario | Primary workflow and handoff |
| --- | --- |
| New contributor onboarding | Use 0 when no task is chosen; start with 2 when a task is already clear |
| Bug, CI, or environment failure | Use 2 to diagnose and fix within scope; use 6 when reproducing a full-evaluation anomaly requires a fixed run environment |
| Main regression | Use 2 to prioritize recovery rather than waiting for the weekly meeting |
| Benchmark score regression | Use 6 to verify versions, protocol, coverage, and reproduction; hand off a concrete repair task when a code defect is confirmed |
| Cross-repository API, schema, or pin migration | Use 2 for provider-first coordination and pinned consumers; 3 assists independent human review; 6 handles necessary system-level verification |
| Long-running drafts or stacked PRs | Use 5 to inspect dependencies and independently deliverable portions; continue implementation with 2 once the task is clear |
| Release or deployment | Use 2 only within explicit authorization and the repository's existing process; merging does not authorize deployment |

Handoffs carry requirements, issues, code SHAs, PRs, review findings, and experiment records. Skills do not have to invoke one another. A natural-language request can cover multiple stages; continue within its scope.

## Shared references and local layout

[AGENTS.md](../AGENTS.md) keeps essential rules and brief routing; this guide explains usage; [DEVELOPMENT.md](DEVELOPMENT.md) defines policy; the [validation matrix](development/validation.md) supplies commands; [rollout.md](development/rollout.md) tracks adoption records. `.agents/skills/_shared/` holds local references loaded as needed. It has no `SKILL.md` and adds no discoverable workflow.

| Previous content | Current local location and purpose |
| --- | --- |
| proposal-issue | 1 and [issue-writing.md](../.agents/skills/_shared/issue-writing.md): requirements, contracts, acceptance criteria, and rewriting lessons |
| prepare-contribution | 1/2 and [issue-writing.md](../.agents/skills/_shared/issue-writing.md), [pr-writing.md](../.agents/skills/_shared/pr-writing.md): templates, related-work searches, and evidence |
| land-change | 2: classification, validation, authorization, and integration |
| review-pr | 3 and [review-checklist.md](../.agents/skills/_shared/review-checklist.md): concrete defects and supporting evidence |
| write-clear-code | [write-clear-code.md](../.agents/skills/_shared/write-clear-code.md) and [code-patterns.md](../.agents/skills/_shared/code-patterns.md): implementation and quality guidance read as needed |
| review-fix-loop | [advanced-review.md](../.agents/skills/_shared/advanced-review.md): explicitly requested multi-round hardening, not a default integration gate |
| New shared procedures | [post-merge-checks.md](../.agents/skills/_shared/post-merge-checks.md), [evaluation-protocol.md](../.agents/skills/_shared/evaluation-protocol.md) |

All eight workflows (`0-propose-action` through `7-code-review`), their `references/` files, and `_shared/` references live directly in `.agents/skills/` in this repository. Development guidance loads independently of scientific submodules, runtime dependency pins, and product agent skills. Class B changes still require independent human review, and loading a skill does not grant new review, messaging, or publication authority.

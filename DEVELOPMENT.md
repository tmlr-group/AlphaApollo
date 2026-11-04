# Shared Development Policy for AlphaApollo, AlphaDiana, and AlphaHebe

Version: 1.0. Established: October 28, 2026. Applies to code, configuration, tests, documentation, and development automation in all three repositories.

**Use trunk-based development by default: ordinary changes enter main after applicable verification; changes affecting public contracts or research conclusions enter main after one time-bounded human review.** Record integration readiness, successful real execution, and demonstrated research effectiveness separately.

This file is the shared policy source for the three repositories. Apollo adopts it when an adoption PR containing this policy, AGENTS, validation guidance, and development skills receives independent human review and merges into main. Diana and Hebe must complete their own adoption; Apollo's adoption does not synchronize them automatically. Current server requirements for PRs, approvals, and checks remain in force. Merging documentation does not change GitHub permissions. See [adoption and rollout](docs/development/rollout.md) for setup and remaining operational work.

## 1 Working agreements and responsibilities

1. `main` is the only routine integration branch. Do not maintain a long-lived `develop` branch or permanent personal development branches. Temporary local branches, separate checkouts, and worktrees are allowed.
2. Aim to integrate ordinary changes on the same day. For a remote task branch older than two working days, the author must identify the next independently mergeable portion and its blockers. Integrate large research tasks in small, verifiable steps; the entire project need not finish in two days.
3. Each change has one human task owner responsible for classification, verification, integration, and any resulting regressions. Using an agent does not transfer this responsibility or permit falsifying commit authorship.
4. Each repository designates an on-call maintainer and a backup. Use existing module ownership or CODEOWNERS to select reviewers. If no reviewer is identified, the on-call maintainer assigns someone familiar with the domain who did not help author the change. Until a rota is published, the repository owner or current maintainer handles routing. Every class B change needs a named reviewer and backup rather than an unowned queue. A PR assignee has not necessarily accepted review responsibility or approved the change.
5. Each concurrent agent uses a separate working directory. Do not modify another task's staging area, uncommitted files, or checkout under test.
6. Local editing, analysis, or review does not automatically authorize pushing, merging, publishing, deleting remote branches, or paid experiments. Existing explicit task authorization remains valid; do not request it again. Authorized delivery to main includes a short PR required by the server unless the user explicitly excludes that path. Authorization only to create a PR does not include merging. This policy governs execution without expanding task scope.

## 2 Class A changes may be pushed directly to main

When a change meets the conditions below and none of the class B conditions in section 3, the author may push after applicable verification without first creating an issue or PR or waiting for human approval. Link an existing related task when one exists.

| Class A change | Required boundaries |
| --- | --- |
| Spelling, links, comments, or explanatory additions | Does not change development rules, acceptance criteria, public-interface meaning, or formal research conclusions; assess behavior-changing code examples as code |
| Local implementation fixes or internal refactoring | Does not affect protected public contracts or shared default behavior; impact can be explained and the change can be independently reverted |
| Independent examples, tools, or experiment modules | Does not alter existing default paths or introduce protected permission or critical dependency changes; unverified capabilities remain disabled by default |
| Private experiment configuration or exploratory result records | Identifies the experiment and its scope; does not change formal benchmark definitions, public defaults, or raw evidence for existing results |
| Additional ordinary tests | Does not remove, skip, or weaken existing checks, replace expected answers, or relax thresholds to conceal failures |

Direct push means no ordinary human-review requirement. It does not permit omitting applicable tests, bypassing server restrictions, or claiming that unrun checks passed. Filenames, extensions, line counts, and AI authorship do not determine classification.

## 3 Class B changes require one human review

A change is class B if it modifies the contracts, semantics, or protections below, or if those effects cannot be determined. Merely touching a relevant directory, fixing a documentation typo, performing a mechanical rename, or adding tests that preserve existing criteria can remain class A when protected behavior is demonstrably unchanged. Experiment-specific configuration is not the same as a public default. Use a short PR for review, with one relevant independent human reviewer; do not add a second approval round just to permit merging.

| Protected area | Examples |
| --- | --- |
| Public interfaces and shared protocols | Public Python APIs, CLI semantics, configuration defaults, cross-module event/record schemas, consumer compatibility |
| Shared execution and resource lifecycle | Runtime, Workflow scheduling, concurrency, process/container cleanup, external tool execution and isolation |
| Research correctness | Scorers, valid/invalid classification, reference answers, data splits and leakage boundaries, candidate admission/promotion, formal benchmark thresholds |
| Budgets and recovery | Token/tool/time budgets, termination, retries, checkpoints, resume, persistent-memory query semantics, persistence and recovery compatibility |
| Reproducibility identities | Artifact digests, lineage, CAS/history, replay identities, model or task-asset identity verification |
| Dependencies and installation behavior | Cross-repository SHAs/pins, critical runtime dependencies, base images, build configuration affecting package contents or installation compatibility |
| Access and publication capabilities | Credential handling, execution permissions, sandbox boundaries, publication entry points, remote-write capabilities |
| Development rules and validation gates | Normative AGENTS, skill, or policy changes; CI gates; test-selection rules; removal/skipping of critical tests or weaker assertions |
| Broad behavior changes | New behavior enabled by default, extensive cross-module migrations, breaking interfaces, or unresolved cross-repository impact |

Classify a mixed diff at its highest applicable level. Split changes only when each part can be independently verified and reverted. Do not fragment protected changes into apparently ordinary commits to evade review. When classification is unclear, prepare the change as class B; the on-call maintainer makes an explicit classification decision at the first response.

Typical class B changes by repository:

- **Apollo:** shared Runtime/Workflow behavior, budget and record recovery, persistent-memory ranking semantics, private-answer projection, public schemas, and default configuration.
- **Diana:** scoring and validity, sampling groups, retry/resume, worker and container lifecycle, result storage, and public CLI/API alias migrations.
- **Hebe:** protected evaluation, candidate promotion, CAS and history, source isolation, artifact identity, and dependency pins such as Diana/Apollo.

## 4 Validation requirements

### 4.1 Select validation by impact

| Level | Applies to | Required before integration |
| --- | --- | --- |
| Documentation checks | Class A prose/comments | Check the diff, links/references, and example accuracy; run existing documentation checks when available. A spelling fix alone does not require the full unit suite |
| Development-workflow validation | Class B policies, contribution templates, and development skills | Check formatting, references, consistency with existing rules, and representative workflow scenarios; execute new scripts. Changes without runtime code or runtime-check implementation do not require scientific runtime suites solely for this purpose; current required server checks still apply |
| Quick code validation | Class A local code, tests, independent configuration/examples | Existing static checks, affected module tests, and relevant entry-point or configuration parsing; add import checks when imports are affected. Fixes need regression evidence covering the original failure; do not duplicate sufficient existing tests |
| Contract validation | Class B public behavior and shared infrastructure | Quick checks plus affected provider/consumer, failure/cleanup, and compatibility tests. Run the full relevant CPU regression suite when impact is broad or test boundaries cannot be reliably established |
| Installation and real-execution validation | Changes to dependencies, packaging, submodule pins, native tools, or GPU/simulator interfaces | Relevant clean installation and identity checks, plus representative real execution covering new behavior. Mocks alone do not establish a claimed real integration |
| Full research experiments | Effectiveness comparisons, repeated experiments, full benchmarks | Run with fixed revisions and experimental conditions. Usually does not block correctly isolated foundation code, but does block effectiveness claims and formal experiment acceptance |

Optimize quick validation toward 5–10 minutes; **this is not a deadline for cutting required checks**. The three repositories do not currently have a confirmed shared `check-fast` script. Use the [verified commands and test paths](docs/development/validation.md) and record the actual selection. Do not claim to have executed a nonexistent command.

### 4.2 Assess code, experiments, and releases separately

- A new capability may be integrated only when its basic contracts, failure handling, and isolation are correct. While full effectiveness experiments are unfinished, keep it explicitly experimental, disabled by default, or behind a separate entry point.
- Missing GPU access does not make required real execution a pass. If real integration cannot yet be verified, split out a foundation change that makes no claim that the integration works; retain explicit acceptance work for the remainder.
- Report null or failed experiments honestly. Do not change scoring, filter failed samples, or relax thresholds to manufacture a pass.
- When packaging, dependency pins, or critical execution behavior changes, recheck installation/consumers and the affected runtime path. Prose-only changes do not automatically trigger these checks.

### 4.3 Bind evidence to the actual code

Keep one lightweight record per delivery in the existing task, PR, or commit description rather than duplicating it across locations. Include at least:

```text
Change: Changed behavior and impact
Class: A or B, with the classification reason
Code: Target repository, base SHA, verified candidate SHA
Checks: Environment, actual commands, results, and necessary logs/artifact locations
Limitations: Unrun/skipped checks and reasons; whether they block this integration
Review: Class B reviewer, approved candidate or permitted mechanical conditions; not required for A
```

Do not include credentials or private data. Reuse results only in the same test environment and for the same code content, or for changes demonstrated not to affect that check; explain why reuse is valid. After a rebase, do not relabel all old-SHA results as passing on the new SHA.

### 4.4 Failures and existing baseline problems

- New failures, unexplained failures, or missing required checks on affected paths cannot use the ordinary direct-push path.
- To attribute a failure to the previous main, reproduce it at an explicit baseline in the same environment and establish that it is unrelated to this change. Integration with that failure requires class B handling, with a maintainer recording the specific exception, follow-up owner, and deadline. Do not disable the entire check suite.
- Correctness problems affected by the change, such as data leakage, incorrect scoring, destructive persistence, or unsafe cleanup, cannot be waived through a process exception.
- Unavailable remote CI is not a pass. Manual evidence is allowed only through a path explicitly permitted by the currently adopted rules; applicable validation and server requirements still apply.

## 5 Integration into main

### 5.1 Direct integration for class A

1. Confirm remote delivery is authorized and the target repository is correct. Read the full diff and classify it as A or B. Classification and evidence cover the complete diff and commit range from current target main to candidate head, not just the worktree, index, or last commit. Any class B change makes the entire candidate class B.
2. Synchronize with target main and prepare a focused, independently revertible candidate. Preserve other tasks' uncommitted work and stage only this task's files.
3. Run the applicable checks from section 4 on the candidate. If checks or formatting change code/generated artifacts, include them and rerun affected checks.
4. Push normally as a fast-forward. If rejected as non-fast-forward, synchronize, integrate, and revalidate affected portions. **Never force-push main.**
5. Confirm the remote result and actual integrated SHA, and report validation and CI status. If a push result is uncertain, read remote state before retrying publication.

Use local main or publish verified commits from a temporary branch to remote main through the normal path. Avoiding long-lived branches does not require concurrent agents to share a checkout.

### 5.2 Integrate class B after one review

The author prepares a short PR and evidence; the relevant reviewer gives a clear decision. Once approval and applicable verification are complete, the author owns prompt integration. Authorized automation may perform it without another request for merge permission.

If server rules still require PRs for all changes, use a short PR and a path that can integrate class A without ordinary human approval. If current rules also require review, continue to satisfy them until a maintainer formally changes those rules. This document does not authorize administrator bypasses, removal of protection, or disabled checks.

### 5.3 Local workflows and enforced gates

Local scripts, hooks, and AGENTS are execution agreements. When multiple people can write main directly, post-push CI can only detect problems after they have entered main. Documentation alone cannot make GitHub branch protection enforce review for selected diffs.

To enforce review of protected changes and passing candidate checks before integration, use a protected automated landing entry point that verifies classification, approval, and the final candidate. Ordinary class A changes still need no human queue. Implementing permissions and automation is a separate repository-administration change, not an implicit result of installing this policy.

### 5.4 Post-integration quick checks and task completion

For every direct push or merge into main, the party performing integration verifies the remote integration SHA and runs quick checks selected by impact in an isolated checkout or CI. The single procedure is [_shared/post-merge-checks.md](.agents/skills/_shared/post-merge-checks.md). Do not substitute the PR head for a squash commit's identity. Valid existing evidence from the same integrated SHA and an appropriate environment may be reused.

For runtime changes, check relevant minimal entry points, execution paths, and regressions. Contracts and cross-repository dependencies need the affected consumer checks; installation/packaging needs applicable installation verification. Prose and policy changes need formatting, links, and applicable workflow scenarios. Use the local validation matrix rather than assuming a shared smoke script exists. If main advances, state the SHA actually verified; a claim about the latest main requires checking the intervening effects.

Record the actual SHA, environment, commands, results, elapsed time, and uncovered paths. Quick checks do not replace full benchmarks or establish research effectiveness. If a required check fails or is unrun, report “merged, validation failed/pending.” Under section 7 and existing authorization, identify an owner, recover, and revalidate. A merged PR does not satisfy every issue's acceptance. Mark only completed subtasks while research experiments remain unfinished; reopen prematurely auto-closed regression issues or create linked follow-up tasks when authorized.

## 6 Review deadlines and blocking conditions

Default working hours are Monday–Friday, 10:00–18:00 Hong Kong time. Use another team rota when one has been published. All SLAs count working time only.

| When | Required action |
| --- | --- |
| Requesting review | The author provides a reviewable candidate, evidence, classification, and a named reviewer; use draft status only for work that is not ready |
| Within 4 working hours | The reviewer gives a substantive first response, accepting responsibility or identifying missing inputs |
| Within 8 working hours | Give approval, concrete blockers, or a decision to split the change. Complex validation must be an explicit blocker with a next action, owner, and estimated time; an estimate alone is not a decision |
| No substantive response after 4 working hours, or the reviewer cannot take it | Route to the named backup. If the backup is also unavailable, the on-call maintainer assigns a replacement. Reassignment does not reset the original deadline |
| Author resolves blockers and requests re-review | Apply the same 4-hour response and 8-hour decision deadlines. Re-review affected portions and retain the total wait from the first request to final integration |
| Approval and necessary checks are complete | The author should integrate within 2 working hours or record the specific blocker |

Timeout is never automatic approval. Authors cannot approve their own class B changes. AI review can assist defect discovery but cannot serve as the required independent human review.

Reviewers should identify actionable blockers together wherever possible. Valid blockers include incorrect behavior, broken public contracts or research correctness, missing applicable validation, and concrete compatibility or resource-lifecycle problems. Preferences, style suggestions without practical impact, and unproven refactoring needs must not block integration.

Three clean reviews are not required by default. After fixes, re-review affected portions. A reviewer may pre-approve explicit mechanical revision conditions, which the author can satisfy with evidence before landing. Public-behavior or critical implementation changes need updated approval. Nonsemantic synchronization and spelling fixes do not automatically restart a full review, but the final diff and affected checks still need verification.

If the same issue remains disputed after one repair, the reviewer and author must clarify the remaining risk and decision rather than sending agents through an endless self-review loop. New correctness problems cannot be ignored just to meet an integration deadline.

## 7 Recovering main

When a new main failure is found, the owner of the recent related change takes responsibility first; if unavailable, the on-call maintainer takes over. Prioritize restoring the affected repository to a working state and pause unrelated integrations that would complicate diagnosis.

A precise revert of a known faulty change may use the direct recovery path: confirm authorization, scope, and the absence of destructive data rollback; verify the affected minimum path; and record the original commit and reason. Reverts involving irreversible schema/data migrations require class B checks. A recovery fix that changes protected contracts still needs one expedited review.

Never erase history with a force-push. Complex root-cause investigation should not delay recovery that can be performed safely; add a permanent regression check and issue record afterward. This rule does not authorize deleting data, discarding others' uncommitted work, or additional deployment.

## 8 Cleaning up old branches

After adoption, perform an initial inventory. At regular team meetings, review active branches older than two working days. Age triggers a handling decision, not automatic deletion.

For each branch, record repository, branch name, full head SHA, owner, related PR/task, dependent branches, completed work, unfinished work, and next action.

| Classification | Action |
| --- | --- |
| Approved with complete validation | Author or maintainer integrates the same day, confirms remote state, then cleans up the task branch |
| Small validation or review gaps | Name each gap and owner; aim to resolve within one working day or provide an executable follow-up plan |
| Large feature/experiment branch | Split out independently usable portions; keep unaccepted capabilities disabled/isolated, and continue experiments at fixed SHAs |
| Duplicate or superseded | Verify actual patch and feature coverage, preserve original author credit and replacement links, then close |
| Paused but must be retained | Create an explicitly recoverable archive reference and verify remote resolution before deleting the old branch within authorization |
| Unresolved critical correctness | Keep isolated; record reproduction, repair conditions, and owner rather than only labeling it “waiting for review” |

`git branch --merged` alone cannot establish integration after squash/rebase. Before deletion, confirm that no active branch depends on the head. For fully integrated or fully replaced branches with no content left to retain, preserve the original head and corresponding delivery record; an extra archive reference is not mandatory. For unmerged content that must be retained, create and verify a recoverable reference first. Do not delete local uncommitted files or the user's other workspaces as incidental cleanup.

An archive record includes at least the original branch, original head, author/owner, archive reference, and closure reason. Verify the reference exists rather than recording only a proposed name. Preserve the merger, original commit author, and actual contributor as distinct roles; cherry-picking or committing on someone else's behalf must not erase credit.

## 9 Cross-repository dependencies

### 9.1 Fixed identities and one shared record

Consumers retain their actual dependency SHAs/pins. Maintain one shared compatibility record for the four repositories at AlphaCore's `docs/development/compatibility.md`, reached through the pinned [Apollo redirect](docs/development/compatibility.md). Apollo, Diana and Hebe link that canonical record from their dependency-change records. Historical Apollo entries remain readable; do not create competing definitions of the latest compatible combination.

Each entry records full Core/Apollo/Diana/Hebe SHAs, actual submodule and dependency identities, image/build-artifact digests, validation date, commands and results, known limits, maintainer, and status (candidate/validated/invalidated). If a consumer uses nested submodules, identify the actual checkout loaded during execution; top-level SHAs do not replace the nested pins.

When adding the record to Core, it need not name a future SHA containing that record. It identifies the code actually tested; the recording commit can come later, avoiding self-reference. Formal experiments use validated code combinations; results and records may be added in later commits.

### 9.2 Migrate the provider first

1. The provider adds compatible capabilities and preserves contracts still in use. For a breaking migration, first document the coordinated switching plan.
2. The provider completes applicable verification and publishes an accessible exact commit.
3. Consumers update calls and fixed pins, receive class B review, and run consumer-contract and necessary real-execution checks.
4. Verify the complete combination and add a validated entry. Retain old combinations for reproduction and rollback.
5. Remove old interfaces only after all supported consumers have migrated. Unpublished experimental modules do not need permanent compatibility layers without actual consumers.

The four main branches cannot be updated atomically. Their individual latest revisions do not establish a verified combination. If a combination fails, restore the previous validated dependencies and configuration; data migrations require their applicable recovery procedure.

### 9.3 Long-running experiments and evidence

Before starting an experiment, fix code, model weights/service identities, data manifest and split, configuration, seeds, budget, and evaluation version. Do not follow main or update dependencies in a running experiment's checkout. Retain failures, invalid and missing results, and actual costs.

Store large raw artifacts in suitable experiment storage. Keep manifests, summaries, accessible locations, and necessary digests in the repository; do not commit secrets or unrelated large snapshots. Exploratory configuration can be class A, but changes to formal budget limits, scoring, or comparability definitions remain class B. Committing a configuration does not authorize starting a paid/GPU task.

## 10 Responsibilities of AGENTS and skills files

Adopting repositories use the same development workflows while retaining their own commands and domain contracts:

```text
AGENTS.md                              Brief, automatically loaded rules and routing
SKILLS.md                              Usage scenarios and selection of the seven workflows
DEVELOPMENT.md                         The same version of this policy
docs/development/validation.md        Local commands and validation scope
docs/development/rollout.md           Adoption and old-branch handling
docs/development/compatibility.md     Canonical record in Core; historical Apollo redirect
.agents/skills/{0..6}-*/SKILL.md        Seven workflows selected by task
.agents/skills/_shared/*.md             Shared references loaded as needed
```

`SKILLS.md` explains when to use each entry. Choose one primary workflow and continue from existing state. Numbers are not mandatory stages; small class A fixes need no preliminary issue or extra review. Workflows hand off issues, PRs, code SHAs, review evidence, and evaluation artifacts rather than recursively invoking one another. `_shared` contains no `SKILL.md` and is not another discoverable skill. Multi-round hardening is used only when explicitly requested, not as the default integration gate.

This policy is the authority for classification, validation, and authorization rules. AGENTS retains essential short rules, and skills describe execution. Policy must not be hidden solely in a skill that might not be selected; shared references must not impose a competing set of gates.

Development skills live in the repository-root `.agents/skills/`. **Do not install them into Diana's `alphadiana/harness/skills/` or Hebe's `alphahebe/skills/`; those are product runtime capabilities.** Installing development workflows does not require scientific submodule initialization or authorize runtime dependency-pin upgrades.

Apollo is the current maintenance source. Diana/Hebe each use a class B adoption change to synchronize pinned versions of the seven entries, shared references, and guide, recording the source commit. Do not copy entry points without their references. During the later refactor, move the shared bundle into AlphaCore with stable names and usage, without a separate tooling repository. Maintain command appendices locally rather than using the wrong environment for textual consistency. Execute the target repository's adopted version, not a machine-specific absolute path or floating online document.

## 11 Adoption and the two-week check

At adoption, replace conflicting old rules, verify actual validation commands and current remote protection requirements, and confirm that agents can discover the new skills. Establish review routing under section 1. Perform the first branch inventory within one to two working days after adoption; unfinished cleanup must not freeze ordinary delivery. Repositories that have not adopted the policy continue under their existing rules.

Two weeks after adoption, compare these measures with the pre-adoption baseline:

- Working time from a merge-ready candidate to integration into main, separately for class A and B.
- Active branches older than two working days without a clear next action.
- Time to the first substantive review response and final decision.
- New main failures, recovery time, and rollback reasons.
- Cross-repository combination failures and research-reproduction problems.

Do not measure success by commit count, PR count, or branches deleted. Aim to reduce waiting and integrate more often while preserving main reliability and research validity.

Initial adoption, later gate changes, and permission-policy changes are class B. Actual server protection takes precedence. Every exception needs a specific subject, owner, and ending condition; it must not become a permanent bypass.

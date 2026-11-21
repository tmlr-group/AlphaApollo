# AlphaApollo Repository Guide

This file applies to the whole repository. Prefer the nearest nested `AGENTS.md` if one is added later.

## Project map

- `alphaapollo/domains/`: Math, Bio, Robotics and Software semantic capabilities.
- `alphaapollo/tool_execution/`: Apollo grants and task/session bindings to Core mechanisms.
- `alphaapollo/records/`: durable Apollo evidence and record semantics.
- `alphaapollo/reasoning/`: shared agent loops, search, online verification and selection.
- `alphaapollo/integrations/`: optional Diana evaluation and Hebe improvement adaptation.
- `alphaapollo/task_service/`: task, conversation, approval and recovery operations.
- `alphaapollo/workflows/`: user-facing workflow composition and presets.
- `tests/`: unit, contract, and integration coverage organized by the same domains.
- `docs/`, `examples/`, and `config/`: user guidance and runnable configuration examples.
- `third_party/verl/`: pinned submodule; change its revision only when the task explicitly requires it.

## Working agreements

- Search related work when preparing an issue/PR or when overlap is plausible; link existing work instead of creating duplicates. Class A changes do not require a new issue or PR unless current server rules require one.
- Keep each change focused on one independently verifiable outcome. State explicit non-goals for broad refactors.
- Preserve public APIs, serialized schemas, configuration defaults, and CLI behavior unless the authorized scope includes a reviewed migration under `DEVELOPMENT.md`.
- Put tests near the affected domain and cover failure paths, cleanup, and compatibility where relevant.
- Use commit and PR titles such as `fix(reasoning): validate verifier tools` or `feat(workflows): add plan preset`.
- Do not claim a command passed unless it was run in the current workspace. Record skipped checks and the reason.
- Check a PR-template item only when its statement is true; link the governing issue or explain why none is needed.
- Never include credentials, private data, large generated artifacts, or machine-specific paths in issues or PRs.

## Validation

Select validation by impact using [DEVELOPMENT.md](DEVELOPMENT.md#4-validation-requirements)
and [the local validation matrix](docs/development/validation.md).
[INSTALL.md](INSTALL.md#cpu-development-and-validation) defines environment
setup and the full CPU suite on Python 3.10 and 3.13; Learning contracts and real
Robotics installation use separate environments. Pure prose changes need diff,
link, and accuracy checks; governance/skill changes also need workflow-scenario
checks. Neither automatically requires installing the runtime or running the CPU suite.

Start code validation with affected tests and existing static checks. Add
producer/consumer and failure/compatibility checks for affected contracts; run
the full relevant CPU suite when impact is broad or cannot be bounded reliably.
Run separate Learning/Robotics checks when those domains are affected. CI being
unavailable does not waive applicable checks: record the candidate, environment,
actual commands, results, and skipped checks in one task, PR, or commit record.
Do not describe disabled CI or skipped runtime checks as passing.

Component schema changes must include regenerated adjacent JSON Schema artifacts. Changes that touch optional GPU, environment, or training integrations should document any checks that could not run locally.

## Robotics simulation

- Start every RoboDojo simulator through `rd-sim` from a machine whose `rd-setup` verdict is `usable`; never run Isaac Sim directly, through Docker/enroot, or from the official `install.sh` environment for results you compare, pool, or report. Commands and the `rd-setup` verdicts: [robodojo-sim-env.md](docs/domains/robotics/robodojo-sim-env.md#2-how-to-use-it).
- The AlphaApollo harness worker starts RoboDojo through `rd-sim` only in its opt-in rd-sim launch mode. Until that mode is the default, record each harness run's launch mode and never pool or compare runs launched without `rd-sim` with `rd-sim` runs.
- Release roots are read-only; keep caches and outputs under your own `RD_CACHE`/`RD_OUT`. Use only idle GPUs and never stop another user's process.

## Main integration policy

- Follow `DEVELOPMENT.md` for A/B classification, validation, review deadlines, branch cleanup, and cross-repository dependencies. Classify the entire pending range from target main to candidate head by semantics, not filenames or the last commit.
- Use `$2-implement-and-deliver` when implementing or completing an authorized change. Class A needs applicable verification but no ordinary human review; class B needs one independent human reviewer. Mixed changes use the higher class.
- Human review has a 4-working-hour response and 8-working-hour decision deadline, including re-review. Escalate to the backup on timeout; timeout is never approval. Do not require repeated clean AI reviews by default.
- Bind evidence to the actual candidate and environment. If main advances or fixes change the candidate, inspect the final diff and rerun affected checks. Keep concurrent agents in separate working directories and preserve unrelated changes.
- Honor the requested outcome: local-only work does not authorize remote writes, and PR creation alone does not authorize merge. Authorized delivery to main may use a server-required short PR unless the user excludes that route. Previously granted authorization remains valid; do not repeatedly ask for it. Policy adoption itself does not authorize extra messages, branch deletion, paid experiments, deployment, or permissions changes.
- Follow current server PR and approval requirements. Never force-push main, bypass protection, or weaken checks to manufacture a pass. Verify remote results before claiming publication; query uncertain results before retrying.
- After every authorized direct push or merge to main, verify the actual integrated SHA with the applicable [post-merge checks](.agents/skills/_shared/post-merge-checks.md). Report failed or missing checks explicitly; do not close acceptance work as complete while they remain unresolved.
- Development skill entry points in `.agents/skills/` forward to the pinned AlphaCore bundle in `.agents/core-skills.json`; do not change product runtime skills or dependency pins to load this workflow.

## Development skills

Choose one main entry from [SKILLS.md](SKILLS.md): `0-propose-action` for contribution proposals, `1-raise-issue` for install/issues, `2-implement-and-deliver` for implementation and delivery, `3-review-pr` for a specific diff, `4-check-code-quality` for source/architecture quality, `5-clean-up-backlog` for unfinished work, and `6-run-evaluation` for system verification or research experiments. Numbers are navigation, not mandatory stages.

- Skill 0 presents proposals and waits for the developer's selection before turning one into an action, issue, or evaluation. Silence is not selection; an existing explicit choice can be reused. Continue within the selected task's existing authority without repeated confirmation.
- Skill 4 examines code; skill 5 examines queue state and blockers. Neither implies permission to publish findings, reassign work, delete branches, or merge.
- Follow the matching issue/PR template when the requested artifact exists or is needed; templates do not make issues/PRs mandatory for class A. Read passive `.agents/skills/_shared/` references as needed; do not recursively invoke workflow skills.
- Review the diff and relevant paths yourself. Treat PR summaries, checkboxes, CI, and other AI reviews as claims to verify. In a specific-change review, report concrete introduced defects; a quality audit may also identify pre-existing debt. Separate blockers from optional suggestions. AI review does not supply class B human approval.
- Multi-round hardening is available in the shared advanced-review reference only when explicitly requested. Ordinary completion or careful checking does not require three clean reviews.
- A full evaluation request must cover the agreed full scope; a smoke run does not fulfill it. Keep engineering correctness and research effectiveness separate, and honor the existing resource budget.

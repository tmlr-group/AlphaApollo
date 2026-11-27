# Verify main after integration

Apply after **every** authorized merge or direct-main push, regardless of the active workflow. This is the procedure for `docs/DEVELOPMENT.md` section 5.4. A PR-only task reports this phase as not applicable yet; it must not merge merely to test this procedure.

## Identify what landed

1. Read the remote write result and current remote state. Record the actual merge, squash or fast-forward integration SHA and verify that it belongs to target main. A PR head is not necessarily the integrated result.
2. Validate that SHA in an isolated checkout or CI; preserve other worktrees, uncommitted work and running experiments. An existing successful run on this exact integration SHA and appropriate environment can supply evidence.
3. If main subsequently advances, report the SHA actually covered. To claim the latest main works, inspect the intervening changes and verify affected paths at that newer SHA; do not relabel older evidence or chase a moving branch indefinitely.

## Select real quick checks

Use the target repository's `docs/development/validation.md` and existing commands. A few minutes is an optimization goal, not a claim that a universal smoke script exists.

| Integration impact | Minimum evidence to select |
| --- | --- |
| Runtime code | Relevant import/CLI/configuration load, a lightweight affected execution path and regression check |
| Shared API/schema/dependency | Above plus the affected consumer's minimal contract/integration check using actual pins |
| Installation/packaging | Relevant clean install or out-of-source package/resource check; reuse applicable exact-SHA evidence |
| Prose/governance/skills | Diff, links/references, formatting and applicable workflow behavior checks; no unrelated simulator/benchmark |

Choose applicable checks rather than invoking every row. Required expensive validation belongs before landing; inspect whether integration changed its assumptions. Do not launch unbudgeted compute to satisfy a nominally quick check. Missing required post-merge evidence remains pending, not passed.

## Record and respond

Record integrated SHA, environment, commands or CI run links, results, elapsed time and uncovered paths. Smoke establishes the tested minimum path; it does not establish full benchmark coverage or research improvement.

On failure, state **merged, validation failed/pending**. Distinguish a code regression from an environment problem, identify an actual owner or unassigned handoff and prioritize restoring the affected main capability. Follow the authorized precise-revert/minimal-fix path in `docs/DEVELOPMENT.md`; never force-push, delete data, weaken a check or assume an irreversible migration can be reverted. Verify the restored state.

Issue acceptance is not complete while required validation fails or remains pending. If an issue auto-closed, reopen it or link a regression task when authorized; otherwise report the specific follow-up needed. A merged PR remains merged. Close only accepted issue scope, and delete branches only with cleanup authorization and verified preservation/dependency checks. Do not infer deployment authority from a successful merge.

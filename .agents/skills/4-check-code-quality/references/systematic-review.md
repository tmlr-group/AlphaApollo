# Systematic code quality review

## Establish the budget before planning

Agree on a wall-clock limit and the machines that may be used before drafting the plan. State the start time and absolute deadline with timezone, the allowed hosts, physical and usable memory, CPU capacity or limits, and any allowed accelerators (GPU count, usable memory per device, permitted usage time). Verify actual host resources where possible, use conservative estimates and record unverified values. Keep the same deadline on retries of the same run unless the user revises the budget. Ask only when a missing allocation materially affects the plan.

## Freeze the run

Resolve each repository in scope independently from the workspace or verified remotes, using its default branch unless requested otherwise. Record the branch and full commit SHA at the start, and read or test the frozen revision. Use a clean snapshot or isolated checkout for commands that could affect an active worktree. Give the run one stable ID and preserve each repository's mode, base and head when retrying it.

For a recurring review, find each repository's last completed systematic review on the same branch in a prior review record. Verify that the record names the repository, branch and full SHA. Distinguish an absent baseline from an inaccessible or ambiguous record. If the range cannot be established, report the gap and retain the previous checkpoint.

## Plan and run within the budget

Estimate wall time and peak resource use for concurrent checks, subprocesses, models and local runners. Leave headroom for the operating system and active workloads, use bounded concurrency and stagger memory-heavy checks. Monitor elapsed time and memory pressure and reduce concurrency when necessary.

Plan coverage across all required subsystems or changes first, then deepen high-risk contracts and failure paths. Record the expected coverage, estimated time and optional checks before starting. If required coverage is unlikely to fit, surface the gap in the plan and prioritize the highest-risk work while retaining the original completion criterion.

Reserve time for cleanup, recording and the final summary. Use timeouts or supported stop and resume behavior for long checks. At the cutoff, stop review work you started, preserve evidence and the remaining coverage, and return the summary by the deadline. Mark any repository with unfinished required coverage as `partial` and retain its previous checkpoint.

## Build and verify coverage

- **Full.** Use the frozen Git tree, for example `git ls-tree -r --name-only <head>`, to inventory first-party code, tests, examples, configuration, installation, build and CI. Group the inventory by subsystem and record coverage by group. Inspect contracts and call paths as well as running applicable checks. For vendored code, submodules and generated outputs, record the boundary, owned patches or generators, pins and integration glue. Use this mode for a requested full review, a repository with no completed baseline, or a history rewrite that invalidates its baseline.
- **Incremental.** Verify ancestry with `git merge-base --is-ancestor <base> <head>` and compare the two snapshots with `git diff --find-renames --name-status <base> <head>` followed by the relevant diffs. Include deletions, renamed paths, merge results, affected callers and tests, unresolved findings, recurring failures and known hotspots.

For each changed public API, schema, default or dependency bound, trace the owning implementation and the affected consumers, including consumers in other repositories whose own head did not move. Record the exact combination tested. Reuse CI evidence only when it covers the frozen SHA and the applicable paths and environment. Record commands or CI links, environments, failures, skips and remaining gaps. A missing check that prevents the required coverage leaves the run partial for that repository.

## Record results and advance checkpoints

Keep one record per repository for the run: run ID, repository, branch, date, mode, full `base_sha` (empty for full) and `head_sha`, coverage by subsystem or change set, checks and gaps, findings with issue or PR links, and status (`completed` or `partial`). Record the agreed budget, actual elapsed time and hosts used once in the run summary. For a partial record include the outstanding coverage and next action.

Advance a repository's checkpoint to its frozen head only when its required scope is covered and the completed record is durably stored. An older retried run cannot replace a newer completed checkpoint. If review or recording is incomplete, continue from that repository's last completed checkpoint in the next run.

When publishing results to an issue tracker is requested, reuse one standing tracking issue per repository across runs rather than opening a new one each time, put the current run ID, decision and remaining work at the top of the body, and add one comment per run with its evidence and scope changes. Read back uncertain writes before retrying.

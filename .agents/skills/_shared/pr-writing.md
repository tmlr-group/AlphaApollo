# PR writing and publication

Read the target repository's PR template, `AGENTS.md`, current title/body/discussion and actual base-to-head diff. This reference is adapted from `prepare-contribution`; it provides artifact guidance, not another workflow or merge authority.

## Prepare a reviewable description

- Search open and closed issues/PRs for distinctive component names, errors or outcomes; reuse current search evidence. Link overlap, compare acceptance before calling something duplicate, and disclose unavailable search access.
- Lead with who or what is affected, what happens today, and what will happen after the change. Use terms a maintainer outside the subsystem can follow. For a subtle behavior change, show one small before-and-after example.
- If approval is required, state the behavior, compatibility concern, or risk the reviewer needs to judge. Point to the smallest useful test or diff hunk.
- Link the governing issue or explain why none is needed. Use `Closes`/`Fixes` only when this delivery is expected to satisfy **all** its acceptance; use `Refs` for partial implementation or still-pending research. Automatic issue closure does not prove post-merge validation succeeded.
- State scope and material non-goals, A/B reason, base/candidate identities, applicable human review, migration or dependency risks, and rollback where relevant. Preserve original author credit when integrating someone else's work.
- Summarize what each important check demonstrates and name the revision and environment it covered. Link commands and results if reviewers can open them. For local-only logs, include the pertinent result in the body. Mark checks that did not run and explain why. Report candidate checks, integrated checks, hosted CI, and human approval with their actual status.
- Follow the local template without irrelevant boilerplate. Mark checklist items only when true. Omit credentials, private data, local absolute paths and large generated artifacts.

Read the opening as a reviewer who only has the PR page. They should be able to explain the problem, expected behavior, and requested decision before opening the diff. Check that evidence, remaining gaps, and approval status match the candidate.

## Draft or publish

A draft request returns the title/body and only material missing information. Creating/updating the PR is authorized when the user requests it or when it is the permitted server-required path for already authorized main delivery. Reuse the existing PR when continuing it. Verify the remote target, apply only requested title/body/metadata changes, and read back the URL/head/state before claiming success.

Creating, assigning or updating a PR alone does not authorize merging it. Prior authorization remains valid; do not ask for the same approval again. Additional messages, deployment or paid experiments are not implied by preparing the PR. Keep PR metadata current after material fixes, without resetting code review merely for an accurate description update.

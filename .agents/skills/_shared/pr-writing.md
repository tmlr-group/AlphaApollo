# PR writing and publication

Read the target repository's PR template, `AGENTS.md`, current title/body/discussion and actual base-to-head diff. This reference is adapted from `prepare-contribution`; it provides artifact guidance, not another workflow or merge authority.

## Prepare a reviewable description

- Search open and closed issues/PRs for distinctive component names, errors or outcomes; reuse current search evidence. Link overlap, compare acceptance before calling something duplicate, and disclose unavailable search access.
- Lead with the concrete problem and resulting behavior. Explain important choices and contracts rather than paraphrasing filenames. Match the final scope, including when it changed during implementation.
- Link the governing issue or explain why none is needed. Use `Closes`/`Fixes` only when this delivery is expected to satisfy **all** its acceptance; use `Refs` for partial implementation or still-pending research. Automatic issue closure does not prove post-merge validation succeeded.
- State scope and material non-goals, A/B reason, base/candidate identities, applicable human review, migration or dependency risks, and rollback where relevant. Preserve original author credit when integrating someone else's work.
- Record exact commands, environment and observed results; write `Not run — <reason>` for absent evidence. Distinguish manual checks, remote CI, pre-merge checks and post-merge checks. Do not imply that an assigned person approved.
- Follow the local template without irrelevant boilerplate. Mark checklist items only when true. Omit credentials, private data, local absolute paths and large generated artifacts.

Keep the description concise enough for a new reviewer. Link detailed evidence when it is long; the reader should still see blockers and verification limits without opening a separate log.

## Draft or publish

A draft request returns the title/body and only material missing information. Creating/updating the PR is authorized when the user requests it or when it is the permitted server-required path for already authorized main delivery. Reuse the existing PR when continuing it. Verify the remote target, apply only requested title/body/metadata changes, and read back the URL/head/state before claiming success.

Creating, assigning or updating a PR alone does not authorize merging it. Prior authorization remains valid; do not ask for the same approval again. Additional messages, deployment or paid experiments are not implied by preparing the PR. Keep PR metadata current after material fixes, without resetting code review merely for an accurate description update.

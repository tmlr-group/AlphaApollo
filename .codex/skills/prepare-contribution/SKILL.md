---
name: prepare-contribution
description: Drafts, improves, and checks GitHub issues and pull requests for AlphaApollo using repository templates and evidence from the codebase. Use when asked to file, write, polish, validate, or prepare a bug report, feature proposal, engineering issue, PR title, PR description, or contribution-readiness check.
---

# Prepare AlphaApollo Contributions

Produce a submission-ready Issue or PR draft grounded in repository evidence. Draft by default; create or publish the GitHub artifact only when the user explicitly requests that external action.

## 1. Load the source of truth

1. Read `AGENTS.md` and any nearer repository guidance.
2. Read the matching file under `.github/ISSUE_TEMPLATE/` or `.github/PULL_REQUEST_TEMPLATE.md`.
3. Inspect the relevant code, documentation, configuration, tests, or branch diff.
4. Read linked issues or PRs when available. State when duplicate or relationship checks could not be performed.

Do not replace missing facts with plausible details. Mark them as missing.

## 2. Choose the contribution type

- Use the bug form for reproducible incorrect behavior.
- Use the feature form for features, refactors, or scoped engineering work.
- Use the PR template for an implemented change or a branch that is ready for review.

If the request mixes unrelated work, recommend separate issues or PRs.

## 3. Gather evidence

For an Issue:

- Identify the affected component and current behavior from code or documentation.
- Reduce bug reports to numbered reproduction steps and record the exact error.
- Turn proposals into an observable outcome, explicit non-goals, and verifiable acceptance criteria.
- Include versions, configuration, logs, or links only when known and sanitized.

For a PR:

- Determine the actual base branch; use `origin/main` only when it is the real base.
- Inspect committed and uncommitted changes, changed tests, and user-facing artifacts.
- Explain the motivation and design rather than paraphrasing filenames.
- Record exact validation commands and their observed results. Write `Not run — <reason>` for skipped checks.
- Link the governing issue with `Closes #...` or explain why no issue is needed.
- Call out API, schema, configuration, dependency, runtime, and migration risks.

Ask before running checks that require GPUs, large downloads, credentials, or long external jobs. Run proportionate local checks when the user asks to make the contribution ready.

## 4. Check readiness

Reject or flag drafts that have any of these gaps:

- no concrete problem or motivation;
- no reproduction for a bug;
- no acceptance criteria for a proposal;
- no linked issue or explanation in a PR;
- test claims without command evidence;
- hidden breaking changes, unclear non-goals, or unrelated changes;
- secrets, private data, or machine-specific paths.

## 5. Return the draft

Return, in order:

1. a concise title;
2. a Markdown body matching the repository template;
3. `Missing information` with only unresolved facts, omitted when empty;
4. `Readiness` as `Ready` or `Not ready`, with short reasons.

When checking an existing draft, list concrete gaps first, then provide a corrected draft. Preserve the author's intent and avoid unnecessary rewriting.

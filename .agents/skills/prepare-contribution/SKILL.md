---
name: prepare-contribution
description: Draft, check, create, or update an AlphaApollo GitHub issue or pull request using repository templates, related-work searches, and codebase evidence. Use when the task calls for an issue/PR artifact; use land-change for ordinary change classification and landing without a required issue/PR.
---

# Prepare AlphaApollo Contributions

Produce a submission-ready Issue or PR grounded in repository evidence. Draft by default. A user request to create or update an artifact is sufficient confirmation. Previously authorized delivery to main also covers creating/updating the short PR required by server rules unless the user explicitly excludes that route. Other artifact mutations need their own task authorization; creating or assigning a PR alone does not authorize merge.

Apply `DEVELOPMENT.md` when classifying changes. Do not turn ordinary class A work into a mandatory issue/PR or review queue. When a PR is requested or required, follow this workflow and current server rules; class B requires one independent human approval before merge, not before opening the PR.

## 1. Load the source of truth

1. Read `AGENTS.md` and any nearer repository guidance.
2. Read the matching file under `.github/ISSUE_TEMPLATE/` or `.github/PULL_REQUEST_TEMPLATE.md`.
3. Inspect the relevant code, documentation, configuration, tests, or branch diff.
4. When updating an existing artifact, read its current title, body, discussion, labels, and linked work before proposing changes.

Do not replace missing facts with plausible details. Mark them as missing.

## 2. Search before writing

Search open and closed issues and PRs using distinctive component names, error text, or intended outcomes. Prefer repository-scoped GitHub search or `gh issue list` and `gh pr list` when available.

- Link likely duplicates or overlapping work.
- Do not call two reports duplicates based on title alone; compare behavior, scope, and acceptance criteria.
- For a PR, find the governing issue or explain why a separate issue is unnecessary.
- Record the query or state when search access is unavailable.

## 3. Choose the contribution type

- Use the bug form for reproducible incorrect behavior.
- Use the feature form for features, refactors, or scoped engineering work.
- Use the PR template for an implemented change or a branch that is ready for review.

If the request mixes unrelated work, recommend separate issues or PRs.

## 4. Build the contribution

For an Issue:

- Identify the affected component and current behavior from code or documentation.
- Reduce bug reports to numbered reproduction steps and record the exact error.
- Turn proposals into an observable outcome, explicit non-goals, and verifiable acceptance criteria.
- Link related issues and PRs found during the search.
- Include versions, configuration, logs, or links only when known and sanitized.

For a PR:

- Determine the actual base branch; use `origin/main` only when it is the real base.
- Inspect committed and uncommitted changes, changed tests, and user-facing artifacts.
- Explain the motivation and design rather than paraphrasing filenames.
- Record exact validation commands and their observed results. Write `Not run — <reason>` for skipped checks.
- Link the governing issue with `Closes #...` or explain why no issue is needed.
- Call out API, schema, configuration, dependency, runtime, and migration risks.
- Follow every PR-template section and mark a checklist item complete only when its statement is true.

Select checks using `docs/development/validation.md`. Before GPU, large-download, credentialed, or long external work, check the existing task scope and budget; ask only if the necessary authorization is missing. Run proportionate local checks when the user asks to make the contribution ready.

## 5. Check readiness

Reject or flag drafts that have any of these gaps:

- no concrete problem or motivation;
- no reproduction for a bug;
- no acceptance criteria for a proposal;
- no linked issue or explanation in a PR;
- no duplicate or related-work search, unless search access was unavailable and this is disclosed;
- test claims without command evidence;
- hidden breaking changes, unclear non-goals, or unrelated changes;
- secrets, private data, or machine-specific paths.

## 6. Return or publish

Return, in order:

1. a concise title;
2. a Markdown body matching the repository template;
3. `Missing information` with only unresolved facts, omitted when empty;
4. `Readiness` as `Ready` or `Not ready`, with short reasons.

When checking an existing draft, list concrete gaps first, then provide a corrected draft. Preserve the author's intent and avoid unnecessary rewriting.

When creation or an update is covered by the task authorization above:

1. verify the repository and target issue or PR;
2. apply only the prepared title/body/metadata changes;
3. return the resulting URL and summarize any fields that remain incomplete.

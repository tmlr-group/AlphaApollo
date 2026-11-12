---
name: 2-implement-and-deliver
description: Implement, repair, refactor, or finish an existing change through its authorized local, PR, or main delivery endpoint. Use for code changes, CI fixes, review feedback, and coordinated migrations; a review-only task does not authorize implementation or publication.
---

# Shared development guidance

This entry is maintained in AlphaCore. Read the complete [canonical SKILL.md](https://github.com/tmlr-group/AlphaCore/blob/5a7bf834463a7199ec4219a0bcae116c4c1101a6/.agents/skills/2-implement-and-deliver/SKILL.md) at revision `5a7bf834463a7199ec4219a0bcae116c4c1101a6` before applying it.

Resolve the bundle from that exact Core revision, locally or through GitHub, including its referenced `_shared` files. The bundle inventory and hashes are in `.agents/core-skills.json`. Do not fall back to an unrelated Core checkout or initialize scientific submodules to load development guidance.

The target remains this repository. Its `AGENTS.md`, `DEVELOPMENT.md`, templates and `docs/development/validation.md` remain authoritative. Existing task authorization and review gates are unchanged; this redirect grants no additional publication or messaging authority.

## Hand off an independent PR review

When handing off a verified PR, recommend one independent review in a fresh chat in the same workspace. A coordinated set of PRs can share a review chat so the reviewer can trace cross-repository contracts. Open the chat only when the user explicitly asks and chat creation is available. Otherwise, give the user a ready-to-paste review prompt.

Point the reviewer to [`3-review-pr`](../3-review-pr/SKILL.md) and include the PR links, current base and head revisions, acceptance criteria, and paths to raw test or runtime evidence. Keep the handoff free of the implementation discussion and the author's conclusions. Ask for a read-only review of the actual diff and evidence, with actionable findings ordered by severity. Bind findings to the reviewed revisions and recheck affected parts after material changes.

This handoff is advisory by default. It adds no publication or merge gate and does not satisfy any required human approval. Record an independent review as completed only when its findings are available.

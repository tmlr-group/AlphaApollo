# Development skills

The seven development skills load the shared AlphaCore bundle pinned in [core-skills.json](../.agents/core-skills.json).

- [0-propose-action](../.agents/skills/0-propose-action/SKILL.md)
- [1-raise-issue](../.agents/skills/1-raise-issue/SKILL.md)
- [2-implement-and-deliver](../.agents/skills/2-implement-and-deliver/SKILL.md)
- [3-review-pr](../.agents/skills/3-review-pr/SKILL.md)
- [4-check-code-quality](../.agents/skills/4-check-code-quality/SKILL.md)
- [5-clean-up-backlog](../.agents/skills/5-clean-up-backlog/SKILL.md)
- [6-run-evaluation](../.agents/skills/6-run-evaluation/SKILL.md)

Apollo retains [DEVELOPMENT.md](DEVELOPMENT.md), [validation commands](development/validation.md), [adoption records](development/rollout.md) and contribution templates. Class B still requires independent human review. The bundle relocation does not adopt Apollo policy in another repository, change runtime dependencies, or affect product agent skills. Shared references at their historical Apollo paths are redirects to the same pinned Core bundle.

## Resolve the pinned Core bundle

Read `.agents/core-skills.json` at the target Git root. Use its `repository` and full commit `revision` with the Core-relative path from the entry you opened or the manifest's `guide` field. A local Core checkout must match the manifest repository and contain the pinned commit. Read the exact file with `git -C <core-checkout> show <revision>:<core-path>`.

With GitHub access, load the same file at `https://github.com/<repository>/blob/<revision>/<core-path>`. Verify file bytes against their SHA-256 entries in `files` where listed. Resolve relative references from the Core file's directory at the same commit. Report an unavailable or mismatched bundle. Apply policy and validation commands from the target repository.

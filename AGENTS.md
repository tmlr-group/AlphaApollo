# AlphaApollo Repository Guide

This file applies to the whole repository. Prefer the nearest nested `AGENTS.md` if one is added later.

## Project map

- `alphaapollo/common/`: shared runtime primitives and cross-cutting infrastructure.
- `alphaapollo/schema/`: shared data contracts and exported JSON schemas.
- `alphaapollo/reasoning/`: reasoning agents, verifiers, environments, and execution logic.
- `alphaapollo/learning/`: training integrations and on/off-policy learning workflows.
- `alphaapollo/evolving/`: evolution-oriented components and policies.
- `alphaapollo/workflows/`: user-facing workflow composition and presets.
- `tests/`: unit, contract, and integration coverage organized by the same domains.
- `docs/`, `examples/`, and `config/`: user guidance and runnable configuration examples.
- `third_party/verl/`: pinned submodule; change its revision only when the task explicitly requires it.

## Working agreements

- Search open and closed issues and PRs before starting work. Link related or overlapping work instead of creating avoidable duplicates.
- Keep each change focused on one issue. State explicit non-goals for broad refactors.
- Preserve public APIs, serialized schemas, configuration defaults, and CLI behavior unless the issue approves a breaking change.
- Put tests near the affected domain and cover failure paths, cleanup, and compatibility where relevant.
- Use commit and PR titles such as `fix(reasoning): validate verifier tools` or `feat(workflows): add plan preset`.
- Do not claim a command passed unless it was run in the current workspace. Record skipped checks and the reason.
- Check a PR-template item only when its statement is true; link the governing issue or explain why none is needed.
- Never include credentials, private data, large generated artifacts, or machine-specific paths in issues or PRs.

## Validation

Install development dependencies:

```bash
python -m pip install -e ".[dev]"
```

Start with targeted tests, then run the relevant repository checks:

```bash
ruff check alphaapollo tests
ruff format --check alphaapollo tests
python -m pytest -q
python -m alphaapollo.schema.export
python -m compileall -q alphaapollo tests
git diff --check
```

Schema changes must include regenerated schema artifacts. Changes that touch optional GPU, environment, or training integrations should document any checks that could not run locally.

## Contribution and review

- Follow the forms under `.github/ISSUE_TEMPLATE/` and `.github/PULL_REQUEST_TEMPLATE.md`.
- Repository skills are under `.agents/skills/`, where Codex discovers project-scoped skills.
- Use `$prepare-contribution` to search for related work and draft, check, create, or update an issue or PR.
- Use `$review-pr` for an evidence-first PR review against the actual base branch.
- Review the diff and relevant code paths yourself; do not rely on the PR summary, checkboxes, CI, or another AI review as evidence.
- Review correctness, contracts, compatibility, and tests before style. Report only actionable findings introduced by the change, with a concrete impact and code location.

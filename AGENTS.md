# AlphaApollo Repository Guide

This file applies to the whole repository. Prefer the nearest nested `AGENTS.md` if one is added later.

## Project map

- `alphaapollo/common/`: shared runtime primitives and cross-cutting infrastructure.
- `alphaapollo/reasoning/`: reasoning agents, verifiers, environments, and execution logic.
- `alphaapollo/learning/`: training integrations and on/off-policy learning workflows.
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

Follow [INSTALL.md](INSTALL.md#cpu-development-and-validation) for environment
setup and validation boundaries. The CPU suite is tested on Python 3.10 and 3.13;
Learning contracts and real Robotics installation use separate environments.

```bash
python -m pip install -e ".[dev,bio]"
git submodule update --init --depth 1 third_party/vla-evaluation-harness
python -m pip install -e third_party/vla-evaluation-harness
python -m pip check
```

Start with targeted tests, then run the CPU checks (Node.js 24 is needed for the
browser and external-agent bridge tests):

```bash
ruff check alphaapollo requirements tests
ruff format --check alphaapollo requirements tests
python -m pytest -q -ra --ignore=tests/learning tests
python -m alphaapollo._schema_export
python -m compileall -q alphaapollo requirements tests
git diff --check
```

Run the separate Learning/Robotics checks when the change affects those domains.
If CI cannot run, record the candidate commit, environment, exact manual commands,
results, and skipped checks in the PR; do not describe disabled CI as passing.

Component schema changes must include regenerated adjacent JSON Schema artifacts. Changes that touch optional GPU, environment, or training integrations should document any checks that could not run locally.

## Contribution and review

- Follow the forms under `.github/ISSUE_TEMPLATE/` and `.github/PULL_REQUEST_TEMPLATE.md`.
- Repository skills are under `.agents/skills/`, where Codex discovers project-scoped skills.
- Use `$write-clear-code` when implementing or refactoring code to keep ownership, reuse, file boundaries, and control flow simple and navigable.
- Use `$prepare-contribution` to search for related work and draft, check, create, or update an issue or PR.
- Use `$review-pr` for an evidence-first PR review against the actual base branch.
- Review the diff and relevant code paths yourself; do not rely on the PR summary, checkboxes, CI, or another AI review as evidence.
- Review correctness, contracts, compatibility, and tests before style. Report only actionable findings introduced by the change, with a concrete impact and code location.

# Refactor Baseline

Captured on 2026-07-16 after `git fetch origin --prune`.

## Git

```text
branch: refactor/architecture-vnext
base:   a3567d83fbd74c7cd994babf745552a1e361229c
source: origin/main
```

At capture time the worktree was clean. `third_party/verl` was intentionally
not initialized because the Group 0 foundation tests do not require GPU/verl.

## Runtime

```text
Python 3.13.13
project support floor: Python >=3.10
```

Python 3.10 compatibility must also be checked before remote review; a local
3.13 pass alone is not sufficient evidence.

## Baseline tests

```text
pytest -q \
  tests/reasoning/test_session_llm.py \
  tests/trajectory/test_store_append.py \
  tests/trajectory/test_store_replay.py

25 passed in 0.66s
```

These tests establish the pre-refactor API-generation seam and trajectory
regression baseline. They do not prove model quality or GPU rollout behavior.

## Local-tool limitations

- `ruff` is not installed in this local Python environment;
- importing `alphaapollo.core.environments` requires the declared `fire`
  dependency, which is also not installed locally;
- dependency-light Common tests therefore load compatibility shim files
  directly, while full legacy-package imports remain a required CI/installed-
  environment regression gate.

An attempted full `pytest -q` collection after the foundation change stopped
with 26 dependency-related collection errors (`adalflow`, `fire`, `torch`, and
the uninitialized `verl` submodule). No test body ran in that command. The
scoped dependency-light suite remains the local evidence; full-suite evidence
must come from the maintained project environment/CI rather than installing a
large training stack into this worktree ad hoc.

# Group Migration Guide

Every group migrates one bounded capability at a time.

## Branch flow

```text
refactor/architecture-vnext
  ├── migrate/execution-tools
  ├── migrate/sandbox-workspace
  ├── migrate/trajectory
  ├── migrate/reasoning
  ├── migrate/learning
  └── migrate/evolving
```

Owner branches start from a reviewed foundation commit and target
`refactor/architecture-vnext`. Do not push directly to the integration branch.
After migration and end-to-end gates, the integration branch can target main.
The branch names above describe the intended flow, not authorization to start:
`execution-tools`, `sandbox-workspace`, and `trajectory` remain blocked until
their RFC ownership decisions close.

## Six-step migration

1. Claim the path in `OWNERSHIP.md` and approve the row in `MIGRATION-MAP.md`.
2. Define or reuse the smallest target contract.
3. Adapt the legacy implementation; do not copy an entire directory.
4. Migrate one consumer and test old/new paths together.
5. Migrate remaining consumers in small reviewable changes.
6. Remove the deprecated path in a later PR after all consumers are gone.

Compatibility shim introduction, consumer migration, and legacy deletion must
remain separate commits/PRs so they can be reverted safely.

## Required PR evidence

- source ref and exact source paths;
- target paths and owner;
- behavior moved and behavior deliberately left behind;
- dependency-direction check;
- compatibility strategy;
- unit/regression/E2E commands and results;
- updated migration-map status;
- OPEN and deferred decisions.

## Prohibited shortcuts

- copying v2 `core/` into `common`;
- cherry-picking Phase 03–05 wholesale;
- moving `DataProto` into Common or Reasoning;
- placing prompts/reward/scheduler policy in Common;
- deleting legacy imports in the same step that introduces the new contract;
- adding unrelated experiment evidence or personal planning files.

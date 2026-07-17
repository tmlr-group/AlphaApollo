# AlphaApollo Architecture Refactor

This directory is the review entry point for the clean architecture branch.

## Branch and sources

- integration branch: `refactor/architecture-vnext`;
- base: `origin/main` at `a3567d83fbd74c7cd994babf745552a1e361229c`;
- AlphaApollo v2 reference: `cb17ca2e2e0878ba3f968993ee3d31d44ef69b8d`;
- Phase 03–05 reference: `5fe306d062fbeb00ec9bb928710244fe4c4b97f2`.

The branch is rebuilt from main and then pruned to the Architecture foundation.
v2, main, and Phase 03–05 are source references, not implementations retained
or cherry-picked wholesale.

## Dependency rule

```text
schema <- common <- reasoning
                 <- learning
                 <- evolving

workflows composes concrete implementations.
```

`common` is policy-free. `DataProto` and GPU rollout remain Learning-owned.
Reasoning owns Solver, Verifier semantics, and loop policy. Evolving owns
memory/skill/evolution policy.

## Documents

- [Canonical Architecture RFC](ARCHITECTURE-RFC.md)
- [Inference capture and DataProto bridge](INFERENCE-CAPTURE.md)
- [Baseline](BASELINE.md)
- [Current implemented tree](CURRENT-TREE.md)
- [Target tree](TARGET-TREE.md)
- [Migration guide](MIGRATION-GUIDE.md)
- [Source-to-target map](MIGRATION-MAP.md)
- [Ownership](OWNERSHIP.md)
- [Deferred work](DEFERRED.md)
- [Validation and review](VALIDATION.md)

## Current foundation scope

Group 0 implements the minimum merge foundation:

1. `alphaapollo/common/environment`: the minimal v2-compatible environment
   contract;
2. `alphaapollo/common/generation`: API transport and safe configurable
   inference capture;
3. `alphaapollo/schema`: minimum compatible persistent contracts, inference
   manifests, and snapshots;
4. `alphaapollo/common/execution`: content-addressed ArtifactStore only;
5. `alphaapollo/common/trajectory`: JSONL persistence and neutral event export.

The initial Learning DataProto restore adapter is present; its GPU rollout,
reward, advantage, and trainer remain owner migrations. Reasoning, Evolving,
Tools, Sandbox/Workspace, and Workflows remain owner migration anchors.

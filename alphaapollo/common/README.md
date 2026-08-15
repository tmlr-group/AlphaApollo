# AlphaApollo Common

`alphaapollo.common` contains policy-free infrastructure shared by Reasoning,
Learning, and Evolving.

## Ownership

- `artifacts/`: serializable artifact references and array descriptors.
- `generation/`: one model generation and backend adapters (Issue #185).
- `environment/`: task action projection and Environment transitions.
- `execution/`: typed tools, isolated backends, sessions, and workspaces.
- `prompts/`: canonical prompt resources and policy-free rendering shared by
  Learning and Reasoning.
- `trajectory/`: complete episode capture, read-back, and persistence.

Persistent records live in the owning component's `schemas.py`; Common has no
global schema package.

## Forbidden

- consumer-specific prompt selection, revise/stop policy, or verifier policy;
- Learning runtime `DataProto`, reward, advantage, or trainer policy;
- Evolving memory, skill-selection, or agent policy;
- scheduler, branch, global-budget, or product workflow policy;
- a universal registry for unrelated extension points.

`common` must not import implementations from `reasoning`, `learning`, or
`evolving`. Product-facing composition belongs in `workflows`.

See the canonical [architecture design](../../docs/design/refactor/ARCHITECTURE.md)
and [group merge guide](../../docs/design/refactor/MERGE-GUIDE.md).

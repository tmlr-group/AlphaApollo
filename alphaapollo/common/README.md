# AlphaApollo Common

`alphaapollo.common` contains policy-free infrastructure shared by Reasoning,
Learning, and Evolving.

## Allowed

- small backend-neutral protocols;
- runtime-neutral request/response records;
- environment lifecycle contracts;
- execution and persistence primitives owned through architecture review.

## Forbidden

- reasoning prompts, revise/stop policy, or verifier policy;
- Learning runtime `DataProto`, reward, advantage, or trainer policy;
- Evolving memory, skill-selection, or agent policy;
- scheduler, branch, global-budget, or product workflow policy;
- a universal registry for unrelated extension points.

`common` must not import implementations from `reasoning`, `learning`, or
`evolving`. Product-facing composition belongs in `workflows`.

See the canonical [architecture design](../../docs/design/refactor/ARCHITECTURE.md)
and [group merge guide](../../docs/design/refactor/MERGE-GUIDE.md).

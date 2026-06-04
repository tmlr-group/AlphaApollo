# verl Version Pins

| Side | verl version | git SHA | Notes |
|------|--------------|---------|-------|
| Fork (pre-migration) | 0.3.1.dev | (embedded fork, no upstream SHA) | was alphaapollo/core/generation/verl/ |
| Target submodule | 0.9.0.dev | 74cebc50d424d91a0de967291cf070907c05a47b | third_party/verl, official verl-project/verl |

The submodule is pinned at the target SHA above. To upgrade verl: bump the
submodule, then run the regression gate (see ref/poc-scaffold/README.md).

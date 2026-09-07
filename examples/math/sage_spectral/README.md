# SageMath spectral Workflow

Each Agent invocation edits `strategy.json` and directly calls the generic
`sage_execute(code, timeout?)` tool. The task-local SageMath script searches
bounded edge swaps and writes a complete 80-node/120-edge candidate. After the
Agent finishes, the custom Verifier independently checks graph identity,
simplicity, connectivity, edge count and maximum degree, recomputes `lambda_2`
with NumPy, and retains only a strict improvement through the existing Workflow.

Set `ALPHAAPOLLO_SAGE_COMMAND` to the deployment's SageMath executable when
`sage` is not on `PATH`. The SageMath process runs under the host account in the
Agent workspace rather than inside AlphaApollo's Podman sandbox.

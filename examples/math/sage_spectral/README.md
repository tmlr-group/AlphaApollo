# SageMath spectral Workflow

An iterative Math Workflow that rewires a fixed-budget simple graph (80 nodes,
120 edges) to increase its algebraic connectivity `lambda_2`.

```bash
python -m examples.math.main sage-spectral --validate-only --no-publish
python -m examples.math.main sage-spectral --no-publish
```

## How it works

1. Each agent invocation edits `strategy.json` and directly calls the generic
   `sage_execute(code, timeout?)` tool.
2. The task-local SageMath script searches bounded edge swaps and writes a
   complete 80-node/120-edge candidate.
3. After the agent finishes, the custom Verifier independently checks graph
   identity, simplicity, connectivity, edge count and maximum degree, and
   recomputes `lambda_2` with NumPy.
4. Only a strict improvement is retained through the existing Workflow.

## Requirements

- SageMath: `sage` on `PATH`, or `ALPHAAPOLLO_SAGE_COMMAND` set to the SageMath
  executable.
- The SageMath process runs under the host account in the agent workspace, not
  inside AlphaApollo's Podman sandbox.

See the [Math README](../README.md#matlab-and-sagemath) for the shared runtime
details.

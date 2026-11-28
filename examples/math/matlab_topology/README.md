# MATLAB topology Workflow

An iterative Math Workflow that tunes a fixed-material, three-load structural
topology (240 by 80 density grid) for lower weighted compliance.

```bash
python -m examples.math.main matlab-topology --validate-only --no-publish
python -m examples.math.main matlab-topology --no-publish
```

## How it works

1. Each agent invocation edits `strategy.json` and directly calls the generic
   `matlab_execute(code, timeout?)` tool.
2. Task-local MATLAB functions read the retained incumbent and write a complete
   240 by 80 candidate density.
3. After the agent finishes, the custom Verifier validates the candidate and uses
   trusted task-local MATLAB code only to recompute its three-load metrics.
4. Only a strict weighted-compliance improvement is retained through the existing
   Math Workflow.

## Requirements

- A licensed MATLAB installation and the matching MATLAB Engine for Python
  package. MATLAB Runtime and a Wolfram account do not satisfy this requirement.
- Run on a machine where `import matlab.engine` works.
- The engine process runs under that host account in the agent workspace; it is
  not inside AlphaApollo's Podman sandbox.

See the [Math README](../README.md#matlab-and-sagemath) for the shared runtime
details.

# AlphaApollo optimization application

This package composes provider-neutral AlphaLoop optimizers with AlphaApollo's
native artifacts. It is integration code, not another optimizer framework.

## Supported artifacts

- `adapters/prompt.py` exposes the prompt-only lifecycle used by text optimizers.
- `adapters/workflow/` owns Workflow serialization, mutation validation,
  materialization, execution, and evidence translation.

`config.py`, `generation_sampling.py`, and `main.py` configure and assemble those
adapters. Optimizer implementations, including AFlow, stay under
`alphaloop.optimizers`.

Tool optimization is not currently supported. AlphaApollo has tool specifications
and Workflow tool grants, but no independent versioned tool artifact with canonical
materialization and evaluation semantics. Add a tool adapter only when that
lifecycle exists; do not use an empty placeholder module.

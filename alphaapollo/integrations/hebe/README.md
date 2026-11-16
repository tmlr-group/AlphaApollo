# AlphaApollo integration with AlphaHebe

This package composes provider-neutral AlphaHebe optimizers with AlphaApollo's
native artifacts. It is integration code, not another optimizer framework.

## Available artifact adapters

- `adapters/prompt.py` exposes prompt projection and Workflow-backed prompt sampling.
- `adapters/workflow/` owns Workflow serialization, mutation validation,
  and materialization. `WorkflowEvidenceCollector` separately binds an artifact to a
  dataset, Environment, runtime, evaluator identity, and output location.

`config.py`, `generation_sampling.py`, and `main.py` configure and assemble those
adapters. Optimizer implementations, including AFlow, live under
`alphahebe.text_opt_methods`. The canonical-only AlphaHebe release removed
the former `alphahebe.methods` import paths.

The public CLI and `main()` currently compose prompt optimization only. The Workflow
adapter and AFlow optimizer are available through the programmatic contracts, but are
not yet selectable from the AlphaHebe YAML recipe. Adapter availability therefore
must not be interpreted as an end-to-end CLI support declaration.

Tool optimization is not currently supported. AlphaApollo has tool specifications
and Workflow tool grants, but no independent versioned tool artifact with canonical
materialization and evidence-collection semantics. Add a tool adapter only when that
lifecycle exists; do not use an empty placeholder module.

## Identity and authority

Workflow content has one digest independent of the selected dataset, Environment,
model backend, evaluator, and output directory. Execution and evaluator digests are
recorded separately. Search and final promotion use different `EvidenceBinding`
objects, so search feedback cannot silently become protected promotion evidence.

Task-specific recipes live with their examples. See
`examples/math/circle_packing/configs/optimization_gepa.yaml`; the application package
contains no benchmark-specific configuration or scoring branch.

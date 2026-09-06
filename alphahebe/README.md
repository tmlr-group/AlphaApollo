# AlphaHebe

AlphaHebe owns provider-neutral optimization contracts, budgets, lineage, comparison,
and retain/rollback. It does not import an execution provider. AlphaApollo's
`applications.optimization` package implements the provider ports for native Workflows.

The programmatic entry point is `alphaapollo.applications.optimization.main.main`.
Version-2 recipes declare common Workflow execution settings and separate public-search
and protected-promotion dataset/evaluator bindings. AlphaApollo's canonical dataset
loader supplies `WorkflowInput` records; AlphaHebe does not define a task schema.

The Circle Packing example recipe runs up to ten GEPA updates with Luna executing
the Workflow and Terra producing optimizer reflections through the ComBEE strategy.
Its one-item reflection minibatch intentionally exercises ComBEE's standard one-call
fallback; larger datasets activate deterministic map/reduce reflection. Build the sandbox image, install
the relevant `alphahebe-*` optimizer extra, and provide the OpenAI-compatible endpoint through environment
variables:

This one-item run is the pre-full-integration fallback example, not an
evaluation of concurrent or adaptive ComBEE. Full fixed/adaptive configuration,
source parity, retry semantics, and the old experiment evidence boundary are in
[`docs/alphahebe/gepa_combee.md`](../docs/alphahebe/gepa_combee.md).

The ownership and dependency map is documented in
[`docs/alphahebe/architecture.md`](../docs/alphahebe/architecture.md).

```bash
podman build -t alphaapollo-circle-packing:py311 \
  -f examples/circle_packing/Containerfile .
python -m pip install -e '.[alphahebe-gepa]'
ALPHAAPOLLO_BASE_URL=http://127.0.0.1:18081/v1 \
ALPHAAPOLLO_API_KEY=... \
python -m alphaapollo.applications.optimization.main \
  examples/circle_packing/configs/optimization_gepa.yaml
```

The command writes `optimization-result.json` beneath the configured output directory.
The API key is read only from the environment and is excluded from Workflow digests.

## Module map

- `artifacts/version.py`: provider-neutral artifact identity, lineage, and mutation records.
- `artifacts/prompt/`: prompt target model, mutation proposal, and materialization port.
- `artifacts/workflow/`: Workflow proposal and provider-owned materialization port.
- `artifacts/tool/`: documented placeholder for a future versioned tool lifecycle.
- `control/`: fixed proposal, materialization, comparison, and promotion lifecycle.
- `evidence/`: immutable search feedback and complete execution evidence.
- `methods/`: concrete TextGrad, GEPA/ComBEE, SkillOpt, and AFlow methods plus the
  cross-artifact OptimizeAnything frontend under `methods/frontends/`.
- `search/`: artifact-neutral model transport, compute budgets, and bounded trial
  contracts.
- `search/prompt/`: prompt-specific metering, sampling, scoring, identity, and recipe runtime.
- `search/workflow/`: documented owner for future shared Workflow-search runtime; AFlow
  remains a method under `methods/aflow`.
- `search/tool/`: documented owner for future shared tool-search runtime.
- `alphaapollo.applications.optimization.adapters.prompt`: AlphaApollo's prompt
  projection and text-search sampling adapter.
- `alphaapollo.applications.optimization.adapters.workflow`: AlphaApollo's native
  Workflow codec and mutation policy plus separately injected evidence collection.
- `alphaapollo.applications.optimization.main`: the CLI composition root.

The current CLI composition root runs prompt optimization. Workflow optimization with
AFlow is programmatic: callers construct `AFlowWorkflowOptimizer`, an artifact adapter,
and the method-neutral Workflow controller explicitly. The method registry advertises
that concrete capability without implying YAML or CLI dispatch.

Workflow methods implement the method-neutral `WorkflowSearchMethod` protocol. Iterative
methods receive a metered trial runner that reuses `WorkflowArtifactAdapter`; candidate methods
cannot replace the dataset, runtimes, verifiers, Environment, output, execution, or scorer.
The controller assigns each trial a monotonic execution ID, so repeated optimizer-provided
candidate labels cannot overwrite an earlier trial's artifacts or execution evidence.
The composition root selects the top-level Workflow fields a mutation family may change and
names any roles whose inline system prompts are mutable. Prompt authority does not grant
authority over a role's model, tools, target, identity, or prompt reference.

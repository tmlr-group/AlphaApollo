# AlphaLoop

AlphaLoop owns provider-neutral optimization contracts, budgets, lineage, comparison,
and retain/rollback. It does not import an execution provider. AlphaApollo's
`applications.optimization` package implements the provider ports for native Workflows.

The programmatic entry point is `alphaapollo.applications.optimization.main.main`. One self-contained version-1
recipe declares the Workflow, TextOpt settings, public tasks, mutable role, and output
directory. AlphaLoop materializes the public task projection beneath that output
directory before calling AlphaApollo's native dataset loader.

The packaged Circle Packing recipe runs up to ten GEPA updates with Luna executing
the Workflow and Terra producing optimizer reflections through the ComBEE strategy.
Its one-item reflection minibatch intentionally exercises ComBEE's standard one-call
fallback; larger datasets activate deterministic map/reduce reflection. Build the sandbox image, install
the relevant `alphaloop-*` optimizer extra, and provide the OpenAI-compatible endpoint through environment
variables:

This packaged one-item run is the pre-full-integration fallback example, not an
evaluation of concurrent or adaptive ComBEE. Full fixed/adaptive configuration,
source parity, retry semantics, and the old experiment evidence boundary are in
[`docs/alphaloop/gepa_combee.md`](../docs/alphaloop/gepa_combee.md).

The ownership and dependency map is documented in
[`docs/alphaloop/architecture.md`](../docs/alphaloop/architecture.md).

```bash
podman build -t alphaapollo-circle-packing:py311 \
  -f examples/circle_packing/Containerfile .
python -m pip install -e '.[alphaloop-gepa]'
ALPHAAPOLLO_BASE_URL=http://127.0.0.1:18081/v1 \
ALPHAAPOLLO_API_KEY=... \
python -m alphaapollo.applications.optimization.main \
  alphaapollo/applications/optimization/configs/circle_packing_gepa.yaml
```

The command writes `optimization-result.json` beneath the configured output directory.
The API key is read only from the environment and is excluded from Workflow digests.

## Module map

- `optimization/contracts.py`: immutable module versions, text-only prompt patches, and evidence.
- `optimization/controller.py`: fixed propose, materialize, evaluate, and retain/rollback flow.
- `optimization/gate.py`: fixed evidence gate for accepting or rejecting a candidate.
- `optimizers/`: provider-neutral TextGrad, GEPA, ComBEE, SkillOpt, OptimizeAnything,
  and AFlow implementations.
- `text_opt/`: the compatibility configuration entry point for text optimization.
- `alphaapollo.applications.optimization.adapters.prompt`: AlphaApollo's prompt
  projection, materialization, and evaluation adapter.
- `alphaapollo.applications.optimization.adapters.workflow`: AlphaApollo's native
  Workflow codec, mutation policy, execution, and evidence translation.
- `alphaapollo.applications.optimization.main`: the CLI composition root.
- `optimization/tracker.py` and `optimization/selection.py`: documented deferred
  boundaries; they intentionally expose no unimplemented behavior.

Workflow optimizers implement the method-neutral `WorkflowOptimizer` protocol. Iterative
methods receive a metered trial evaluator that reuses `WorkflowArtifactAdapter`; candidate methods
cannot replace the dataset, runtimes, verifiers, Environment, output, execution, or scorer.
The controller assigns each trial a monotonic execution ID, so repeated optimizer-provided
candidate labels cannot overwrite an earlier trial's artifacts or evaluation evidence.
The composition root selects the top-level Workflow fields a mutation family may change and
names any roles whose inline system prompts are mutable. Prompt authority does not grant
authority over a role's model, tools, target, identity, or prompt reference.

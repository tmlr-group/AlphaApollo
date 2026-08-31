# AlphaLoop

AlphaLoop owns the outer optimization loop; AlphaApollo owns executable Workflow
configuration, validation, and execution. Dependencies flow one way:
`alphaloop -> alphaapollo`.

The programmatic entry point is `alphaloop.main.main`. One self-contained version-1
recipe declares the Workflow, TextOpt settings, public tasks, mutable role, and output
directory. AlphaLoop materializes the public task projection beneath that output
directory before calling AlphaApollo's native dataset loader.

The packaged Circle Packing recipe runs up to ten GEPA updates with Luna executing
the Workflow and Terra producing optimizer reflections through the ComBEE strategy.
Its one-item reflection minibatch intentionally exercises ComBEE's standard one-call
fallback; larger datasets activate deterministic map/reduce reflection. Build the sandbox image, install
the learning extra, and provide the OpenAI-compatible endpoint through environment
variables:

This packaged one-item run is the pre-full-integration fallback example, not an
evaluation of concurrent or adaptive ComBEE. Full fixed/adaptive configuration,
source parity, retry semantics, and the old experiment evidence boundary are in
[`docs/learning/gepa_combee.md`](../docs/learning/gepa_combee.md).

```bash
podman build -t alphaapollo-circle-packing:py311 \
  -f examples/circle_packing/Containerfile .
python -m pip install -e '.[learning]'
ALPHAAPOLLO_BASE_URL=http://127.0.0.1:18081/v1 \
ALPHAAPOLLO_API_KEY=... \
python -m alphaloop.main alphaloop/configs/circle_packing_gepa.yaml
```

The command writes `optimization-result.json` beneath the configured output directory.
The API key is read only from the environment and is excluded from Workflow digests.

## Module map

- `optimization/contracts.py`: immutable module versions, text-only prompt patches, and evidence.
- `optimization/controller.py`: fixed propose, materialize, evaluate, and retain/rollback flow.
- `optimization/gate.py`: fixed evidence gate for accepting or rejecting a candidate.
- `operators/text.py`: adapter over the existing one-string TextOpt implementation.
- `execution/runner.py`: version artifact resolution and native Workflow execution.
- `config.py`: strict loading and task materialization paths for one-file recipes.
- `configs/circle_packing_gepa.yaml`: the complete runnable Circle Packing + GEPA recipe.
- `main.py`: compose and run one prompt-optimization iteration.
- `optimization/tracker.py`, `optimization/selection.py`, `operators/workflow.py`, and
  `operators/tool.py`: documented deferred
  boundaries; they intentionally expose no unimplemented behavior.

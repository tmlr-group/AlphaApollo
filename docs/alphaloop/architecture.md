# AlphaLoop artifact-optimization architecture

AlphaLoop and AlphaApollo are independent modules. AlphaLoop owns optimization
identity, budgets, search feedback, optimizer state, lineage, comparison, and
retain/rollback. AlphaApollo owns executable Workflow schemas and execution. The
only package allowed to import both is `alphaapollo.applications.optimization`,
which is composition code rather than a third source of domain state.

```text
alphaloop
  artifacts/             provider-neutral identity and payload references
  evaluation/            search feedback and protected promotion evidence
  optimization/          bounded controller and promotion gate
  optimizers/            lazy methods, capabilities, and upstream bridges
  text_opt/              text-optimization configuration entry point

alphaapollo
  learning/              model-weight learning only
  workflows/             executable Workflow schema and validation
  applications/
    optimization/
      adapters/
        prompt.py         prompt projection, materialization, and evaluation
        workflow/         Workflow codec, mutation policy, and execution
      config.py           application configuration
      main.py             composition root
```

The application layer may be replaced by another provider's bridge. No AlphaLoop
module imports AlphaApollo, and AlphaApollo core modules do not import AlphaLoop.
It currently advertises exactly two supported artifact kinds: `prompt` and
`workflow`. AlphaApollo has native tool specifications and tool grants, but it does
not yet have an independent, versioned tool artifact with materialization and
evaluation semantics. Consequently there is no placeholder `tool.py`; tool
optimization remains unsupported until that lifecycle is designed.

## Evaluation authority

Search algorithms see only `SearchTrialFeedback`: candidate identity, artifact
digest, score, bounded cost, and explicitly public diagnostics. Final comparison
uses `ExecutionEvidence` from the protected promotion path. An optimizer's internal
best candidate is therefore a proposal, never a promotion decision.

## Method placement

- GEPA, TextGrad, and SkillOpt implementations live under `alphaloop.optimizers`.
  Shared budgets and run identity live under `orchestration`; fitness and sampling
  contracts live under `evaluation` and `ports`.
- OptimizeAnything is a common frontend under `alphaloop.optimizers`; it records
  both frontend and selected engine and does not own another promotion lifecycle.
- AFlow source loading, bounded upstream mechanics, optimizer, and its
  `AFlowArtifactAdapter` port live under `alphaloop.optimizers.aflow`. The port is
  provider-neutral; AlphaApollo's Workflow adapter implements it structurally.
  AlphaApollo Workflow serialization, mutation validation, materialization, and
  execution remain under application composition.
- Optional dependencies are method-specific and loaded lazily after capability
  matching.

Compatibility exports remain at `alphaloop.optimization` while callers migrate.
New provider integrations should depend on the provider-neutral modules directly.

## Migration map

This reorganization intentionally removes Learning as an artifact-optimization
owner. Repository callers use the following replacements:

| Previous owner or path | Canonical replacement |
| --- | --- |
| `alphaapollo.learning.text_opt` | `alphaloop.text_opt` configuration entry point |
| `alphaloop.text_opt.optimizers.*` | `alphaloop.optimizers.*` |
| `alphaloop.text_opt.budget` | `alphaloop.orchestration.budget` |
| `alphaloop.text_opt.run_state` | `alphaloop.orchestration.run_identity` |
| `alphaloop.text_opt.fitness` | `alphaloop.evaluation.fitness` |
| `alphaloop.text_opt.sampling` | `alphaloop.ports.sampling` |
| `alphaapollo.learning.text_opt.*` YAML | `alphaloop.text_opt.*` YAML |
| broad `learning` optimizer dependencies | method-specific `alphaloop-*` extras |

Persisted runs now use `alphaloop_run_manifest.json`. An old directory containing
only `alphaapollo_run_manifest.json` fails closed and must be restarted or migrated
explicitly; it is not silently resumed under the new ownership contract.

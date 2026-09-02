# AlphaHebe artifact-optimization architecture

AlphaHebe and AlphaApollo are independent modules. AlphaHebe owns optimization
identity, budgets, search feedback, optimizer state, lineage, comparison, and
retain/rollback. AlphaApollo owns executable Workflow schemas and execution. The
only package allowed to import both is `alphaapollo.applications.optimization`,
which is composition code rather than a third source of domain state.

```text
alphahebe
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

The application layer may be replaced by another provider's bridge. No AlphaHebe
module imports AlphaApollo, and AlphaApollo core modules do not import AlphaHebe.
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

- GEPA, TextGrad, and SkillOpt implementations live under `alphahebe.optimizers`.
  Shared budgets and run identity live under `orchestration`; fitness and sampling
  contracts live under `evaluation` and `ports`.
- OptimizeAnything is a common frontend under `alphahebe.optimizers`; it records
  both frontend and selected engine and does not own another promotion lifecycle.
- AFlow source loading, bounded upstream mechanics, optimizer, and its
  `AFlowArtifactAdapter` port live under `alphahebe.optimizers.aflow`. The port is
  provider-neutral; AlphaApollo's Workflow adapter implements it structurally.
  AlphaApollo Workflow serialization, mutation validation, materialization, and
  execution remain under application composition.
- Optional dependencies are method-specific and loaded lazily after capability
  matching.

Public exports live at `alphahebe.optimization`. New provider integrations should
depend on the provider-neutral modules directly.

## Migration map

This reorganization intentionally removes Learning as an artifact-optimization
owner. Repository callers use the following replacements:

| Previous owner or path | Canonical replacement |
| --- | --- |
| `alphaapollo.learning.text_opt` | `alphahebe.text_opt` configuration entry point |
| `alphaapollo.learning.text_opt.optimizers.*` | `alphahebe.optimizers.*` |
| `alphaapollo.learning.text_opt.budget` | `alphahebe.orchestration.budget` |
| `alphaapollo.learning.text_opt.run_state` | `alphahebe.orchestration.run_identity` |
| `alphaapollo.learning.text_opt.fitness` | `alphahebe.evaluation.fitness` |
| `alphaapollo.learning.text_opt.sampling` | `alphahebe.ports.sampling` |
| `alphaapollo.learning.text_opt.*` YAML | `alphahebe.text_opt.*` YAML |
| broad `learning` optimizer dependencies | method-specific `alphahebe-*` extras |

Persisted runs now use `alphahebe_run_manifest.json`. An old directory containing
only `alphaapollo_run_manifest.json` fails closed and must be restarted or migrated
explicitly; it is not silently resumed under the new ownership contract.

This release also changes the product and Python package name to AlphaHebe and
`alphahebe`. The previous package name is intentionally not re-exported: imports,
configuration roots, extras, environment variables, persisted filenames, and
automation must migrate together so a partially renamed run fails visibly.

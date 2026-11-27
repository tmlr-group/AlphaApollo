# Packaged configuration

Shared configuration groups live under `shared/`. Domain-specific groups live
under `math/`, `bio/`, or `robotics/`. Runnable experiments select these resources
from `examples/` or a downstream configuration directory.

```text
configs/
  shared/
    workflow.yaml
    dataset/
    environment/
    preset/
    runtime/
    verifier/
  math/
  bio/
  robotics/
```

`shared/workflow.yaml` combines the common dataset, environment, runtime,
verifier, and workflow-preset groups. An operator recipe selects that root and
supplies its own data, model settings, and output directory.

```yaml
defaults:
  - /shared/workflow
  - override /shared/preset@workflow: vanilla_ensemble
  - _self_
dataset:
  path: questions.jsonl
runtimes:
  solver:
    options:
      model: served-model
output:
  directory: results
```

The shared root declares `# @package _global_`. Its groups explicitly bind to
top-level fields such as `dataset`, `environment`, `runtimes.solver`, and
`workflow`. Operator values merge into those fields. `shared` is a resource path.

A relative `workflow` selection can refer to a local sibling `workflow.yaml`,
as in `examples/basic/local_inference/readonly_stream.yaml`. Use
`/shared/workflow` when selecting the packaged common root. Relative local
inheritance continues to use the primary recipe's search directory.

Select Math search workflows with `math/preset@workflow`, for example
`math/preset@workflow: beam_search`. Hydra resolves these resources from the
installed AlphaApollo package, including for recipes outside the source checkout.

## Configuration path migration

Update downstream defaults lists, group overrides, and direct file references
when upgrading. Package-resource readers use
`files("alphaapollo.configs").joinpath("shared", "workflow.yaml")` for the root.

| Previous selection | Current selection |
| --- | --- |
| `workflow` | `/shared/workflow` |
| `dataset: default` | `/shared/dataset@dataset: default` |
| `environment: default` | `/shared/environment@environment: default` |
| `environment: none` | `/shared/environment@environment: none` |
| `preset@workflow: vanilla_reasoning` | `/shared/preset@workflow: vanilla_reasoning` |
| `runtime@runtimes.solver: alphaapollo` | `/shared/runtime@runtimes.solver: alphaapollo` |
| `verifier@verifiers.verifier: agent` | `/shared/verifier@verifiers.verifier: agent` |

Use the same absolute group paths after `override`. Direct YAML resource paths
gain the `shared/` directory, for example
`configs/shared/runtime/alphaapollo.yaml`.

Earlier domain-specific moves are listed below.

| Previous selection | Current selection |
| --- | --- |
| `preset/math@workflow: beam_search` | `math/preset@workflow: beam_search` |
| `grader@grading: bio_perturb_hd` | `bio/grader@grading: bio_perturb_hd` |
| `environment: circle_packing` | `math/environment@environment: circle_packing` |
| `dataset/perturbhd.yaml` | `bio/dataset/perturbhd.yaml` |

The Math preset group change also applies to `topk`, `best_of_n`,
`openevolve_native`, and `adaevolve`.

## Saved runs and package validation

Generic run identities derive from the resolved configuration. The migration
checks compare complete resolved recipes and their configuration digests.
Robotics resume additionally binds the evaluator's source paths and contents,
so moving packaged resources changes that source identity. Continue an
identity-bound historical run with its recorded verified wheel combination,
or use the new combination for a new run. Keep the historical receipts and
package identities available for readback.

The installed-wheel check in `scripts/check_package.py` composes the shared
root from an external operator recipe, checks preset and model overrides, and
executes the offline workflow. The source regression tests also cover local
`workflow.yaml` inheritance and the top-level field bindings.

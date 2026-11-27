# AlphaApollo configs

`alphaapollo.configs` provides packaged configuration for task runners and
Workflow composition. Shared defaults and domain resources are selected through
Hydra; runnable recipes supply inputs, outputs, models and deployment settings.

## Layout

```text
alphaapollo/configs/
├── shared/
└── domains/
    ├── bio/
    │   ├── dataset/
    │   ├── grader/
    │   └── state/models/
    ├── math/
    │   ├── ale_bench/
    │   ├── environment/
    │   └── preset/
    ├── robotics/
    │   ├── deployment/
    │   ├── environment/
    │   ├── preset/
    │   └── profiles/
    └── software/
        └── flashinfer_bench/
```

## Ownership

| Configuration | Location | Reader |
| --- | --- | --- |
| Cross-domain dataset, environment, runtime, verifier and workflow defaults | `shared/` | Workflow composition |
| Bio task settings, prompts, dataset/grading and STATE model bindings | `domains/bio/` | Bio preparation and task runners |
| Math workflows, search presets and environments | `domains/math/` | Math preparation and Workflow execution |
| Robotics evaluation profiles, deployment settings and environments | `domains/robotics/` | Robotics composition and task runners |
| Software workflows, prompts, backend settings and runtime profiles | `domains/software/` | Software task runners and deployment setup |

## Using configuration

Hydra loads these groups from the installed package. A recipe combines groups
through its `defaults` list, for example:

```yaml
defaults:
  - /shared/runtime@runtimes.solver: alphaapollo
  - /domains/math/environment@environment: circle_packing
  - /domains/math/preset@workflow: topk
  - _self_
```

`@workflow` places the selected preset under the recipe's `workflow` field;
`_self_` applies local overrides last. Relative file paths resolve beside the
runnable recipe. This fragment still needs the remaining run settings; see the
[complete recipe](../../examples/math/circle_packing/configs/topk.yaml).

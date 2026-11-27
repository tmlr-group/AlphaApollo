# Packaged configuration

Shared groups and the `workflow.yaml` composition root live under `shared/`.
Domain-specific groups live under their domain directory. FlashInfer experiments
live under `experiments/flashinfer_bench/`; other runnable recipes select resources
from `examples/` or a downstream configuration directory.

Select Math search workflows with `math/preset@workflow`, for example
`math/preset@workflow: beam_search`. Hydra resolves these resources from the
installed AlphaApollo package, including for recipes outside the source checkout.

## Configuration path migration

Update downstream defaults lists and any direct file references when upgrading.

| Previous selection | Current selection |
| --- | --- |
| `preset/math@workflow: beam_search` | `math/preset@workflow: beam_search` |
| `grader@grading: bio_perturb_hd` | `bio/grader@grading: bio_perturb_hd` |
| `environment: circle_packing` | `math/environment@environment: circle_packing` |
| `dataset/perturbhd.yaml` | `bio/dataset/perturbhd.yaml` |

The Math preset group change also applies to `topk`, `best_of_n`,
`openevolve_native`, and `adaevolve`.

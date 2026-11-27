# Packaged configuration

Shared groups and the `workflow.yaml` composition root live under `shared/`.
Domain-specific groups live under `domains/{bio,math,robotics,software}/`.
Runnable recipes select these resources from `examples/` or downstream configs;
FlashInfer recipes live under `domains/software/flashinfer_bench/`.

Select Math search workflows with `domains/math/preset@workflow`, for example
`domains/math/preset@workflow: beam_search`. Hydra resolves these resources from the
installed AlphaApollo package, including for recipes outside the source checkout.

## Configuration path migration

Update downstream defaults lists and any direct file references when upgrading.

| Previous selection | Current selection |
| --- | --- |
| `math/preset@workflow: beam_search` | `domains/math/preset@workflow: beam_search` |
| `bio/grader@grading: bio_perturb_hd` | `domains/bio/grader@grading: bio_perturb_hd` |
| `math/environment@environment: circle_packing` | `domains/math/environment@environment: circle_packing` |
| `bio/dataset/perturbhd.yaml` | `domains/bio/dataset/perturbhd.yaml` |

Prefix existing domain groups with `domains/<domain>/`. FlashInfer moves from
`experiments/flashinfer_bench/` to `domains/software/flashinfer_bench/`.

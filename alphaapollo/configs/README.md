# Packaged configuration

Shared configuration groups live directly under `configs/`. Domain-specific
groups live under their domain directory. Runnable experiments select these
resources from `examples/` or a downstream configuration directory.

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

The same group change applies to `topk`, `best_of_n`, `openevolve_native`, and
`adaevolve`.

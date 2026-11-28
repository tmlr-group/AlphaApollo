# Upstream provenance

This task was checked on 2026-08-18 against
`algorithmicsuperintelligence/openevolve` commit
`411fb59c886c18704caaffb611e17cf9e7d824d2` (the current `main` at the time):

- `examples/circle_packing/README.md`
- `examples/circle_packing/initial_program.py`
- `examples/circle_packing/evaluator.py`
- `examples/circle_packing/config_phase_1.yaml`
- `examples/circle_packing/config_phase_2.yaml`
- `examples/circle_packing/requirements.txt`

OpenEvolve is licensed under Apache-2.0.

## Preserved benchmark semantics

- 26 variable-radius circles with unit-square and non-overlap constraints, at
  `1e-6` tolerance.
- One deterministic `run_packing()` call, with trusted recomputation of the
  radius sum.
- Target value `2.635`; a valid packing scores
  `combined_score = sum_radii / 2.635`.
- As in the upstream evaluator, the ratio is not capped at `1.0`: a valid
  packing that beats `2.635` scores above `1.0`.
- The 600-second evaluator timeout.

## Intentional differences

AlphaApollo replaces OpenEvolve's temporary-file, raw-subprocess, and pickle
transport with its rootless-Podman execution boundary:

- Candidate code has no network or host mounts.
- Results cross the boundary as JSON, and validation runs in the trusted host
  process.
- The task image bounds common native numerical thread pools to one thread.
  Without that task-owned setting, OpenBLAS can exhaust the default 64-PID
  sandbox while importing NumPy on a high-core host.
- Execution records name the resolved sandbox profile, image tag, and resource
  limits. The tag records what the runtime requested; it is not a
  content-digest verification. Deployments that require immutable image
  identity should configure a digest-pinned image reference.

## Not vendored

The OpenEvolve search loop, model configuration, best program, checkpoints, and
visualization artifacts.

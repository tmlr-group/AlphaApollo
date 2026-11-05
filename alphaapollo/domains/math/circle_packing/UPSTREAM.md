# Upstream provenance

This task was checked on 2026-08-18 against
`algorithmicsuperintelligence/openevolve` commit
`411fb59c886c18704caaffb611e17cf9e7d824d2` (the current `main` at the time):

- `examples/math/circle_packing/README.md`
- `examples/math/circle_packing/initial_program.py`
- `examples/math/circle_packing/evaluator.py`
- `examples/math/circle_packing/config_phase_1.yaml`
- `examples/math/circle_packing/config_phase_2.yaml`
- `examples/math/circle_packing/requirements.txt`

OpenEvolve is licensed under Apache-2.0. AlphaApollo preserves the benchmark's
26 variable-radius circles, unit-square and non-overlap constraints, `1e-6`
tolerance, one deterministic `run_packing()` call, trusted recomputation of the
radius sum, target value `2.635`, and `combined_score = sum_radii / 2.635` for a
valid packing. As in the upstream evaluator, the benchmark ratio is not capped
at `1.0`; a valid packing that beats `2.635` scores above `1.0`.

AlphaApollo intentionally replaces OpenEvolve's temporary-file, raw-subprocess,
and pickle transport with its rootless-Podman execution boundary. Candidate code
has no network or host mounts, results cross the boundary as JSON, and validation
runs in the trusted host process. The 600-second evaluator timeout is retained.
The task image also bounds common native numerical thread pools to one thread;
without that task-owned setting, OpenBLAS can exhaust the default 64-PID sandbox
while importing NumPy on a high-core host.
Execution records name the resolved sandbox profile, image tag, and resource
limits. The tag is provenance for what the runtime requested, not a
content-digest verification;
deployments that require immutable image identity should configure a digest-pinned
image reference.

The OpenEvolve search loop, model configuration, best program, checkpoints, and
visualization artifacts are not vendored.

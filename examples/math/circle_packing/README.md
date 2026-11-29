# Circle Packing Environment

This example evaluates the OpenEvolve-compatible task of packing exactly 26
variable-radius circles in a unit square. The candidate runs once in a rootless
Podman container with no network or host mounts; AlphaApollo recomputes and
validates the score outside that container.

## Run

1. Build the task image once from the repository root:

   ```bash
   podman build -t alphaapollo-circle-packing:py311 \
     -f examples/math/circle_packing/Containerfile .
   ```

2. Evaluate the included valid seed:

   ```bash
   python -m examples.math.circle_packing.run_candidate \
     examples/math/circle_packing/initial_program.py
   ```

   `--image` selects another prebuilt candidate image (default
   `alphaapollo-circle-packing:py311`); `--timeout` sets the candidate limit in
   seconds (default 600).

## Candidate contract

- The candidate must define `run_packing()`, returning centers with shape
  `(26, 2)`, radii with shape `(26,)`, and a reported sum.
- The image provides NumPy, SciPy, and Matplotlib, matching the public
  OpenEvolve example's declared runtime needs, without adding them to
  AlphaApollo's base installation.
- The image fixes the OpenBLAS, OpenMP, MKL, and NumExpr thread pools at one
  thread. This keeps scientific imports deterministic and leaves process
  headroom inside AlphaApollo's default 64-PID sandbox on high-core hosts. An
  alternate image must provide the same bound or otherwise fit that limit.

## Related documents

- [`UPSTREAM.md`](../../../alphaapollo/domains/math/circle_packing/UPSTREAM.md):
  the exact upstream commit and intentional execution-boundary differences.
- [External Agent composition](EXTERNAL_AGENTS.md): MathMemory search through the
  registered Codex, Claude Code, Pi, and Codex-via-Pi sessions, including the
  bounded recipe, capability matrix, offline coverage, and real-run validation.

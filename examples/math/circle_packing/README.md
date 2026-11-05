# Circle Packing Environment

This example evaluates the OpenEvolve-compatible task of packing exactly 26
variable-radius circles in a unit square. The candidate runs once in a rootless
Podman container with no network or host mounts; AlphaApollo recomputes and
validates the score outside that container.

Build the task image once from the repository root:

```bash
podman build -t alphaapollo-circle-packing:py311 \
  -f examples/math/circle_packing/Containerfile .
```

Then evaluate the included valid seed:

```bash
python -m examples.math.circle_packing.run_candidate \
  examples/math/circle_packing/initial_program.py
```

The candidate must define `run_packing()`, returning centers with shape
`(26, 2)`, radii with shape `(26,)`, and a reported sum. NumPy, SciPy, and
Matplotlib match the public OpenEvolve example's declared runtime needs without
adding those scientific packages to AlphaApollo's base installation.
The image fixes the OpenBLAS, OpenMP, MKL, and NumExpr thread pools at one
thread. This keeps scientific imports deterministic and leaves process headroom
inside AlphaApollo's default 64-PID sandbox on high-core hosts. An alternate
candidate image must provide the same bound or otherwise fit that sandbox limit.

See
[`alphaapollo/domains/math/circle_packing/UPSTREAM.md`](../../../alphaapollo/domains/math/circle_packing/UPSTREAM.md)
for the exact upstream commit and intentional execution-boundary differences.

For MathMemory search through the registered Codex, Claude Code, Pi, and
Codex-via-Pi sessions, see [external Agent composition](EXTERNAL_AGENTS.md).
That guide includes the bounded recipe, capability matrix, offline coverage,
and the real-run evidence still required by #439.

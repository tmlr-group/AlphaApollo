# CGAL feature-preserving remeshing Workflow

An iterative `examples/math` feedback loop for CGAL feature-preserving
remeshing. AlphaApollo calls Codex eight times in one reused workspace:

- Codex revises `strategy.json` and directly calls the model-visible
  `cgal_surface_remesh` tool to produce a mesh.
- The registered `math.cgal_remeshing` Verifier independently measures that mesh
  against a protected reference and owns acceptance, rollback and trusted state.

This is an open, reproducible tool-integration demo, not a held-out benchmark.

The execution path is:

```text
examples.math.main
  -> alphaapollo.workflows.run.run(config)
  -> external Codex edits strategy.json
  -> AlphaApollo MCP bridge / cgal_surface_remesh
  -> isolated, networkless CGAL 6.1.1 candidate generation
  -> CgalFeedbackVerifier / protected CGAL measurement
  -> trusted accept-or-rollback feedback
```

## Metrics and acceptance

Every CGAL result reports:

- topology and legality;
- triangle-quality statistics;
- sampled symmetric surface error (an approximation, not a Hausdorff bound);
- detected sharp-feature counts and approximate symmetric feature-line drift;
- mean, p95 and maximum absolute discrete mean curvature.

Acceptance rules:

- A candidate cannot replace the incumbent if its protected feature drift exceeds
  the initialized baseline by more than 5% (with a small absolute numerical
  tolerance).
- Curvature is diagnostic, not an objective; non-finite curvature values make a
  candidate invalid.
- The illustrative `4.8 -> 2.1 mm` error sequence is neither hard-coded nor
  promised.

## Validate and run

Validate Workflow composition without downloading the fixture or starting CGAL:

```bash
python -m examples.math.main cgal-remeshing --validate-only --no-publish
```

Build the isolated executable and start a live Workflow:

```bash
podman build --tag alphaapollo-cgal-remesh:6.1.1 \
  examples/math/cgal_remeshing/tool
python -m examples.math.main cgal-remeshing --no-publish
```

Run the deterministic, network-free real-CGAL boundary smoke without Codex or
the Stanford download:

```bash
python -m examples.math.cgal_remeshing.smoke
```

The smoke generates a closed 432-triangle creased cube, simplifies it to an
exact 300-face baseline, applies one bounded rebalance through the same
`CgalToolSession` and `CgalToolRunner`, and enforces the production invariant
contract. Normal unit tests pin the fixture generation without requiring CGAL;
an optional provisioned CI job can run the smoke against the built image.

Live-run requirements and failure behavior:

- A live run requires an authenticated `codex` CLI and Podman.
- Generated fixture, mesh, trajectory, strategy-version and verification
  artifacts stay under the git-ignored run directory.
- A failed CGAL process, invalid candidate, wrong face count, topology change,
  degenerate triangle or self-intersection is recorded and cannot replace the
  retained incumbent.
- If no real CGAL baseline succeeds, the finalizer fails rather than publishing a
  normal-looking replay.

## Ownership

- `config.yaml` and `workflow.yaml` own the native Workflow recipe.
- `problem.py` owns suite parsing, strategy schema, ranking, and replay shape.
- `verifier.py` owns the reused model workspace and the eight-round state machine.
- `contracts.py` owns the trusted Verifier-session and feedback-token chain.
- `runner.py` owns protected measurement, snapshots, and candidate cleanup.
- `preview.py` builds compact, browser-safe previews from CGAL's PLY snapshots.
- `smoke.py` is the network-free real-CGAL boundary smoke.
- `fixture.py` owns checksum-enforced download and extraction.
- `tool/` owns the GPL CGAL C++ executable and container build.

The model workspace contains:

- the public problem and `strategy.json`;
- the retained `incumbent.ply`;
- the agent-produced `candidate.ply` plus its digest-bound tool receipt;
- Verifier-authored experiment memory.

The original fixture and protected reference remain outside the model workspace.

## Fixture and licensing

`instances/suite.json` pins the Stanford Armadillo archive URL and SHA-256. A
cached or downloaded archive with a different digest is refused.

The Stanford Computer Graphics Laboratory permits research use and free
redistribution with attribution; commercial use requires permission. Review the
[Stanford 3D Scanning Repository terms](https://graphics.stanford.edu/data/3Dscanrep/)
before redistribution or non-research use.

CGAL Polygon Mesh Processing and Surface Mesh Simplification are GPL licensed.
The C++ executable is therefore isolated and GPL-3.0-or-later; see
[`tool/LICENSE.md`](tool/LICENSE.md). Apache-2.0 Python invokes it through a JSON
subprocess boundary and does not link CGAL.

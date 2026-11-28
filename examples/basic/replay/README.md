# AlphaApollo demo Workbench

This directory is the maintained UI for public AlphaApollo demos. MATH, BIO,
and the optional VLA domain use one three-block interface while retaining
domain-owned run lists:

1. task description, workflow, and loop summary;
2. step media or animation synchronized with the LLM trajectory;
3. detailed proposals and measured statistics for every step.

The checked-in bundles are curated, read-only demonstration artifacts. They do
not include model weights, private preparation data, hidden labels, or raw
training outputs.

Each MATH task opens with a real-world use case and compares the retained
AlphaApollo solution with a Verifier-scored reference baseline. Baselines are
identified as references rather than presented as exact global optima.

## Run

From the repository root:

```bash
python examples/basic/replay/serve.py
```

Open <http://127.0.0.1:7862/>. The bundled BIO and MATH data are used by
default; pass `--bio-runs` or `--math-data` to inspect a newer compatible
recording. The VLA demo bundle is not included in this repository; supply a
compatible recording with `--vla-bundle PATH`. The bundled MATH page includes Steiner networks, warehouse MAPF,
mesh repair, job-shop scheduling, and a CGAL 50,000-face remeshing replay. The
CGAL canvas is explicitly a metric-driven diagnostic wireframe; recorded
Verifier values, statuses, and retention decisions remain the authoritative
evidence.

VLA is optional. The server shows it only when a VLA bundle with a
`manifest.json` is available: either the `vla` entry registered in
`bundles/index.json` (skipped when its directory is not checked out) or an
explicit `--vla-bundle` path. Without one, the VLA page and its navigation entry
are hidden and the workbench serves MATH and BIO only. Distributions may omit
the VLA fixture; when present, it is a historical comparison trace whose own
manifest notice describes its status.

For BIO, point `--bio-runs` at a tree containing both `demo_run.json` and
`vc_baseline_run.json`. The adapter compares the Apollo accepted head with the
newest baseline only when dataset, phenotype, split, candidate count, STATE
checkpoint, and PerturbHD revision all match. The UI reports `Apollo − baseline`;
negative values remain visible rather than being described as improvement.
The synchronized BIO media panel renders the active proposal as a gene-perturbation → virtual-cell
→ pathway-response schematic. Gene names and calibrated effect values come from the recorded STATE
evidence; the cell drawing is explicitly marked as a schematic, not microscopy or measured morphology.

## Ownership

- `ui/` owns the HTTP server, shared layout, and browser assets.
- `adapters/` validates and projects each domain's recorded schema.
- `bundles/` contains the public BIO and MATH artifacts used by the viewer.

Producers remain domain-specific. New runs should be normalized into these
contracts instead of adding a second frontend.
